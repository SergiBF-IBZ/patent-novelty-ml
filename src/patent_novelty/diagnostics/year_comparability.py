"""Audit split distinguishability, rejection rates, examination delay and label coverage.

Reproduces the original notebook protocol. Applicant-mix imputation uses block-wide
medians; this diagnostic is not the predictive evaluation pipeline.
"""

from patent_novelty.config import ROOT

def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--plot", action="store_true", help="also write the diagnostic figure")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from patent_novelty.diagnostics.output import display
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from patent_novelty.config import ROOT as root

    FIELDS = ["G06F", "H01L", "A61K"]
    BLOCKS = {"pre": "Pre-AIA", "post": "Post-AIA"}
    SEED = 42

    apps = pd.read_parquet(root / "data" / "processed" / "applications.parquet")
    apps = apps[~apps["parse_flag"]].copy()
    claims = pd.read_parquet(root / "data" / "features" / "claims_basic.parquet",
                             columns=["application_number", "n_claims", "claim_1_words"])
    apps = apps.merge(claims, on="application_number", how="left")

    apps["days_to_first_action"] = (apps["first_action_date"] - apps["filing_date"]).dt.days
    apps["small"] = apps["small_entity"].isin(["SMALL", "MICRO"]).astype(float)
    apps["foreign"] = apps["foreign"].astype(float)
    apps["continuation"] = apps["continuation"].gt(0).astype(float)
    for f in FIELDS:
        apps[f] = apps["field"].eq(f).astype(float)
    for c in ["n_claims", "claim_1_words"]:
        apps[c] = apps[c].astype("float64")

    # Period: filing year, with 2013 split at the AIA date
    apps["period"] = apps["filing_year"].astype(str)
    apps.loc[apps["filing_year"].eq(2013), "period"] = np.where(
        apps.loc[apps["filing_year"].eq(2013), "block"].eq("pre"), "2013 pre", "2013 post")

    print(f"{len(apps):,} labelled applications (main sample)")
    display(apps.groupby(["block", "split"])["filing_date"].agg(["min", "max", "size"]))

    meta = pd.read_feather(root / "data" / "raw" / "hupd_metadata_2022-02-22.feather",
                           columns=["application_number", "filing_date", "main_ipcr_label"])
    meta["filing_date"] = pd.to_datetime(meta["filing_date"])
    meta = meta[meta["main_ipcr_label"].astype(str).str[:4].isin(FIELDS)
                & meta["filing_date"].between("2008-01-01", "2016-12-31")].copy()
    aia = pd.Timestamp("2013-03-16")
    meta["period"] = meta["filing_date"].dt.year.astype(str)
    in_2013 = meta["filing_date"].dt.year.eq(2013)
    meta.loc[in_2013, "period"] = np.where(meta.loc[in_2013, "filing_date"] < aia, "2013 pre", "2013 post")
    coverage = (apps.groupby("period").size() / meta.groupby("period").size() * 100).rename("labelled_pct")

    PERIODS = ["2008", "2009", "2010", "2011", "2012", "2013 pre", "2013 post", "2014", "2015", "2016"]

    table = apps.groupby("period").agg(
        block=("block", "first"), split=("split", "first"), n=("y102", "size"),
        rej_102=("y102", "mean"), rej_103=("y103", "mean"),
        G06F=("G06F", "mean"), H01L=("H01L", "mean"), A61K=("A61K", "mean"),
        small=("small", "mean"), continuation=("continuation", "mean"), foreign=("foreign", "mean"),
        median_days_to_first_action=("days_to_first_action", "median"),
        median_n_claims=("n_claims", "median"), mean_n_claims=("n_claims", "mean"),
        median_claim_1_words=("claim_1_words", "median"),
        claims_unparsed=("n_claims", lambda s: s.isna().mean()),
    ).reindex(PERIODS)
    pct = ["rej_102", "rej_103", "G06F", "H01L", "A61K", "small", "continuation", "foreign", "claims_unparsed"]
    table[pct] = table[pct] * 100
    table = table.join(coverage)
    table["eligible_n"] = meta.groupby("period").size()
    table.to_csv(args.output_dir / "year_comparability_by_period.csv", index_label="period")
    split_summary = apps.groupby(["block", "split"]).agg(
        n=("y102", "size"), rejection_102=("y102", "mean"),
        rejection_103=("y103", "mean"), continuation_share=("continuation", "mean"),
        median_days_to_first_action=("days_to_first_action", "median"))
    split_summary.to_csv(args.output_dir / "year_comparability_by_split.csv")
    # Descriptive standardization: change only continuation mix, keeping rates fixed.
    early = apps.loc[apps.period.eq("2008")]
    late = apps.loc[apps.period.eq("2016")]
    decompositions = []
    for rate_reference_year, reference in [(2008, early), (2016, late)]:
        rates = reference.groupby("continuation")["y102"].mean()
        mix_effect = ((late.continuation.mean() - early.continuation.mean())
                      * (rates.loc[1.0] - rates.loc[0.0]))
        decompositions.append(dict(
            early_year=2008, late_year=2016, rate_reference_year=rate_reference_year,
            continuation_share_early=early.continuation.mean(),
            continuation_share_late=late.continuation.mean(),
            rejection_rate_early=early.y102.mean(), rejection_rate_late=late.y102.mean(),
            fixed_noncontinuation_rejection_rate=rates.loc[0.0],
            fixed_continuation_rejection_rate=rates.loc[1.0],
            observed_change_pp=100 * (late.y102.mean() - early.y102.mean()),
            continuation_mix_change_pp=100 * mix_effect,
        ))
    pd.DataFrame(decompositions).to_csv(
        args.output_dir / "year_comparability_continuation.csv", index=False)
    display(table.round(1))

    COVARIATES = ["G06F", "H01L", "A61K", "small", "continuation", "foreign",
                  "n_claims", "claim_1_words", "days_to_first_action", "y102", "y103"]

    def smd(a: pd.Series, b: pd.Series) -> float:
        a, b = a.dropna(), b.dropna()
        return (b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2)

    smd_table = pd.DataFrame({
        BLOCKS[blk]: {c: smd(d.loc[d["split"] == "train", c], d.loc[d["split"] == "test", c])
                      for c in COVARIATES}
        for blk, d in apps.groupby("block")
    })
    smd_table.to_csv(args.output_dir / "year_comparability_smd.csv", index_label="covariate")
    display(smd_table.round(3))

    MIX = ["H01L", "A61K", "small", "continuation", "foreign",
           "log_n_claims", "log_claim_1_words", "claims_unparsed"]
    FEATURE_SETS = {"applicant mix": MIX, "+ time to first action": MIX + ["days_to_first_action"]}
    PAIRS = [("train", "test"), ("train", "val"), ("val", "test")]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def prepare(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d["claims_unparsed"] = d["n_claims"].isna().astype(float)
        for c, new in [("n_claims", "log_n_claims"), ("claim_1_words", "log_claim_1_words")]:
            d[new] = np.log1p(d[c].fillna(d[c].median()))
        return d.dropna(subset=["days_to_first_action"])

    rows = []
    for blk, block_df in apps.groupby("block"):
        block_df = prepare(block_df)
        for a, b in PAIRS:
            d = block_df[block_df["split"].isin([a, b])]
            y = d["split"].eq(b).to_numpy()
            for set_name, cols in FEATURE_SETS.items():
                X = d[cols].to_numpy()
                models = {
                    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                    "boosted trees": HistGradientBoostingClassifier(max_iter=200, random_state=SEED),
                }
                for model_name, model in models.items():
                    print(f"{blk}: {a} vs {b}; {set_name}; {model_name}", flush=True)
                    p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
                    rows.append({"block": BLOCKS[blk], "comparison": f"{a} vs {b}",
                                 "features": set_name, "model": model_name,
                                 "auc": roc_auc_score(y, p), "n": len(d)})

    auc = pd.DataFrame(rows)
    auc.to_csv(args.output_dir / "year_comparability_auc.csv", index=False)
    display(auc.pivot_table(index=["block", "comparison"], columns=["features", "model"], values="auc")
               .reindex(columns=["applicant mix", "+ time to first action"], level=0).round(3))

    if not args.plot:
        return

    SPLIT_COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}  # reference palette slots 1-3
    TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlecolor": TEXT})

    x = np.arange(len(PERIODS))
    colors = [SPLIT_COLORS[s] for s in table["split"]]
    panels = [
        ("rej_102", "§102 rejection (%)"),
        ("rej_103", "§103 rejection (%)"),
        ("median_days_to_first_action", "Median days to first action"),
        ("mean_n_claims", "Mean number of claims (median is 20 every year)"),
        ("median_claim_1_words", "Median words in claim 1"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), layout="constrained")
    for ax, (col, title) in zip(axes.flat, panels):
        ax.bar(x, table[col], color=colors, width=0.82, edgecolor="white", linewidth=1)
        ax.set_title(title, loc="left", fontsize=9)

    ax = axes.flat[5]
    for f in FIELDS:
        ax.plot(x, table[f], color=TEXT_2, linewidth=2, marker="o", markersize=4)
        ax.annotate(f, (x[-1], table[f].iloc[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.set_title("Field mix (% of applications)", loc="left", fontsize=9)
    ax.set_xlim(-0.6, len(PERIODS) + 0.6)

    for ax in axes.flat:
        ax.axvline(5.5, color=TEXT_2, linestyle="--", linewidth=1)
        ax.set_xticks(x, [p.replace(" ", "\n") for p in PERIODS], fontsize=7)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].annotate("AIA", (5.5, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                          textcoords="offset points", va="top", fontsize=7, color=TEXT_2)

    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=c, label=s) for s, c in SPLIT_COLORS.items()],
               loc="outside lower center", ncol=3, frameon=False)

    out = args.output_dir / "diagnostics" / "year_comparability.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {out}")

if __name__ == "__main__":
    main()
