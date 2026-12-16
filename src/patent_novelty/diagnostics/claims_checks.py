"""05_claim_features audit migrated from notebook code. Requires the original local data inputs."""

from patent_novelty.config import ROOT

def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    (ROOT / "results" / "diagnostics").mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from patent_novelty.diagnostics.output import display

    from patent_novelty.config import ROOT as root

    claims = pd.read_parquet(root / "data/features/claims_basic.parquet")
    features = claims.drop(columns="application_number")
    labels = {
        "n_claims": "Substantive claims",
        "claim_1_words": "Words in claim 1",
        "total_claim_words": "Words in all claims",
    }

    summary = features.quantile([0.05, 0.50, 0.95]).T
    summary.columns = ["5th percentile", "Median", "95th percentile"]
    summary["Missing"] = features.isna().sum()
    summary["Missing (%)"] = features.isna().mean().mul(100).round(2)

    print(f"{len(claims):,} rows · {claims.application_number.nunique():,} unique applications")
    display(summary.rename(index=labels))

    manual = pd.DataFrame.from_dict(
        {
            "11340796": (3, 13, 54),
            "12260855": (5, 11, 58),
            "12779108": (1, None, 18),
            "13896182": (2, 35, 59),
            "15245505": (1, None, 27),
        },
        orient="index",
        columns=features.columns,
    ).astype("Int64")
    manual.index = pd.Index(
        manual.index, dtype=claims.application_number.dtype, name="application_number"
    )

    actual = claims.set_index("application_number").loc[manual.index, manual.columns]
    pd.testing.assert_frame_equal(actual, manual)
    display(actual.rename(columns=labels).assign(Check="Match"))

    import math

    from patent_novelty.diagnostics.citation_age import citation_ages

    citations = citation_ages(root / "data/raw")
    dated = citations.dropna(subset=["age_years"])
    summary_age = citations.groupby("block").agg(
        citing_apps=("app_id", "nunique"),
        references=("app_id", "size"),
        dated=("age_years", "count"),
        median_years=("age_years", "median"),
        p90_years=("age_years", lambda s: s.quantile(0.90)),
    )
    summary_age["dated_pct"] = 100 * summary_age.dated / summary_age.references
    for year in (2006, 2004):
        summary_age[f"on_or_after_{year}_pct"] = (
            100 * dated["cited_filing_date"].ge(f"{year}-01-01").groupby(dated.block).mean()
        )
    display(summary_age.round(2))

    window = math.ceil(summary_age.p90_years.max())
    coverage = 100 * dated["age_years"].le(window).groupby(dated.block).mean()
    print(f"Lookback: {window} years")
    display(coverage.round(2).rename("Dated citations within window (%)"))
    print(f"{citations.cited_filing_date.isna().sum():,} undated · "
          f"{(citations.cited_filing_date.notna() & citations.age_years.isna()).sum():,} same-day or later filings")

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for block, rows in dated.groupby("block"):
        age = np.sort(rows.age_years)
        ax.plot(age, np.arange(1, len(age) + 1) / len(age), label=block)
    ax.axhline(0.90, color="0.55", linestyle=":")
    ax.axvline(window, color="0.35", linestyle="--", label=f"{window}-year lookback")
    ax.set(xlim=(0, max(25, window + 5)), ylim=(0, 1.02), xlabel="Filing age of cited document (years)",
           ylabel="Share of dated citations")
    ax.legend(loc="lower right", frameon=False)
    plt.savefig(root / "results" / "diagnostics" / "claims_checks.png", dpi=160, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    main()
