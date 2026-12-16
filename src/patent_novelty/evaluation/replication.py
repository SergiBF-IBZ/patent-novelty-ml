"""Association of each classic novelty measure with §102 and §103 rejections (issue #18).

For every measure, block and target, two logistic regressions on the training
years of the block (validation and test years are not touched):
  alone     : target ~ measure
  controls  : target ~ measure + field + filing year + small entity + foreign
              + continuation + log(1 + claims) + log(1 + claim 1 words)
              + log(number of IPC subclasses)
The measure is oriented so that higher = more novel (familiarity is negated)
and standardised on the rows used, so the odds ratio is per standard deviation
of novelty. Standard errors come from the inverse Hessian of the
log-likelihood.

A third target, `granted` (not required by issue #18), is the final USPTO
decision from HUPD `decision_as_of_2020`: 1 = ACCEPTED / CONT-ACCEPTED,
0 = REJECTED / CONT-REJECTED, pending applications dropped. It is the outcome
closest to Arts et al. (granted vs rejected at EPO/JPO) and to Tan (2022,
ultimate allowance). For it the output also gives Cohen's d of the measure,
not granted minus granted, as Arts et al. report it. It is an outcome of the
future: used only here, never as a model feature.

Also tests Foster et al.'s Section 4.2 finding that measure distributions
differ across technology areas (Kruskal-Wallis across G06F / H01L / A61K).

Outputs:
  results/results_replication_associations.csv
  results/results_replication_by_field.csv  (same, within each field)
  results/results_replication_field_distributions.csv

Usage (from the repository root):
    python -m patent_novelty.evaluation.replication
    python -m patent_novelty.evaluation.replication --new-words path/to/new_words.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from patent_novelty.config import ROOT
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "results"
FIELDS = ["G06F", "H01L", "A61K"]

# measure -> (source paper, +1 if higher = more novel, -1 if higher = less novel, transform)
MEASURES = {
    "familiarity_mean_log":       ("Fleming (2001)", -1, None),
    "familiarity_min_log":        ("Fleming (2001)", -1, None),
    "familiarity_decay_mean_log": ("Fleming (2001)", -1, None),
    "familiarity_decay_min_log":  ("Fleming (2001)", -1, None),
    "configurational":            ("Foster et al. (2021)", 1, None),
    "structural":                 ("Foster et al. (2021)", 1, None),
    "atypicality":                ("Foster et al. (2021)", 1, None),
    "obscurity":                  ("Foster et al. (2021)", 1, None),
    "peculiarity":                ("Foster et al. (2021)", 1, np.log),
    "new_unigrams":               ("Arts et al. (2021)", 1, np.log1p),
    "new_bigrams":                ("Arts et al. (2021)", 1, np.log1p),
    "new_trigrams":               ("Arts et al. (2021)", 1, np.log1p),
}
TARGETS = ["y102", "y103", "granted"]
GRANTED = {"ACCEPTED": 1.0, "CONT-ACCEPTED": 1.0, "REJECTED": 0.0, "CONT-REJECTED": 0.0}


def logit_fit(X: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Unpenalised logistic regression by Newton-Raphson; return (beta, standard errors)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-X @ beta))
        grad = X.T @ (y - p)
        hess = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = 1.0 / (1.0 + np.exp(-X @ beta))
    hess = (X * (p * (1 - p))[:, None]).T @ X
    return beta, np.sqrt(np.diag(np.linalg.inv(hess)))


def load(new_words: Path) -> pd.DataFrame:
    apps = pd.read_parquet(ROOT / "data" / "processed" / "applications.parquet")
    apps = apps[~apps["parse_flag"] & apps["split"].eq("train")].copy()
    claims = pd.read_parquet(FEATURES / "claims_basic.parquet",
                             columns=["application_number", "n_claims", "claim_1_words"])
    fam = pd.read_parquet(FEATURES / "familiarity.parquet")
    foster = pd.read_parquet(FEATURES / "foster.parquet")
    words = pd.read_parquet(new_words, columns=["application_number", "new_unigrams",
                                                "new_bigrams", "new_trigrams"])
    decision = pd.read_feather(ROOT / "data" / "raw" / "hupd_metadata_2022-02-22.feather",
                               columns=["application_number", "decision_as_of_2020"])
    decision["application_number"] = decision["application_number"].astype(str).str.zfill(8)
    decision["granted"] = decision.pop("decision_as_of_2020").map(GRANTED)  # pending -> NaN
    for df in (claims, fam, foster, words, decision):
        apps = apps.merge(df, on="application_number", how="left")

    apps["small"] = apps["small_entity"].isin(["SMALL", "MICRO"]).astype(float)
    apps["foreign"] = apps["foreign"].astype(float)
    apps["continuation"] = apps["continuation"].gt(0).astype(float)
    for c in ["n_claims", "claim_1_words"]:
        v = apps[c].astype("float64")
        apps[f"log_{c}"] = np.log1p(v.fillna(v.median()))
    apps["claims_unparsed"] = apps["n_claims"].isna().astype(float)
    apps["log_n_subclasses"] = np.log(apps["n_subclasses"].clip(lower=1).astype(float))
    return apps


def control_matrix(d: pd.DataFrame) -> pd.DataFrame:
    dummies = pd.get_dummies(d[["field", "filing_year"]].astype(str), drop_first=True, dtype=float)
    base = d[["small", "foreign", "continuation", "log_n_claims", "log_claim_1_words",
              "claims_unparsed", "log_n_subclasses"]]
    return pd.concat([base, dummies], axis=1)


def associations(apps: pd.DataFrame, by_field: bool = False) -> pd.DataFrame:
    """One row per block x measure x target x spec (x field if by_field)."""
    rows = []
    keys = ["block", "field"] if by_field else ["block"]
    for key, b in apps.groupby(keys):
        block = key[0] if isinstance(key, tuple) else key
        field = key[1] if by_field else "all"
        for measure, (paper, sign, transform) in MEASURES.items():
            for target in TARGETS:
                d = b.dropna(subset=[measure, target])
                if by_field and len(d) < 500:
                    continue
                x = d[measure].astype(float)
                if transform is not None:
                    x = transform(x)
                x = sign * x
                if x.std() == 0:
                    continue
                z = ((x - x.mean()) / x.std()).to_numpy()
                ctrl = control_matrix(d)
                ctrl = ctrl.loc[:, ctrl.std() > 0]
                ctrl = ((ctrl - ctrl.mean()) / ctrl.std()).to_numpy()
                ones = np.ones((len(d), 1))
                y = d[target].to_numpy(dtype=float)
                d_not_granted = np.nan
                if target == "granted":
                    a, g = x[y == 0], x[y == 1]
                    d_not_granted = (a.mean() - g.mean()) / np.sqrt((a.var() + g.var()) / 2)
                for spec, X in [("alone", np.column_stack([ones, z])),
                                ("controls", np.column_stack([ones, z, ctrl]))]:
                    beta, se = logit_fit(X, y)
                    rows.append({
                        "block": block, "field": field, "paper": paper, "measure": measure, "target": target,
                        "spec": spec, "n": len(d), "coverage": len(d) / len(b),
                        "odds_ratio_per_sd": np.exp(beta[1]),
                        "ci_low": np.exp(beta[1] - 1.96 * se[1]),
                        "ci_high": np.exp(beta[1] + 1.96 * se[1]),
                        "p_value": 2 * stats.norm.sf(abs(beta[1] / se[1])),
                        "auc_measure_alone": roc_auc_score(y, z) if spec == "alone" else np.nan,
                        "cohens_d_not_granted": d_not_granted if spec == "alone" else np.nan,
                    })
    return pd.DataFrame(rows)


def field_distributions(apps: pd.DataFrame) -> pd.DataFrame:
    """Foster et al. 4.2: do distributions differ across technology areas?"""
    rows = []
    for block, b in apps.groupby("block"):
        for measure in MEASURES:
            groups = [b.loc[b["field"].eq(f), measure].dropna() for f in FIELDS]
            if min(len(g) for g in groups) < 10:
                continue
            h, p = stats.kruskal(*groups)
            n = sum(len(g) for g in groups)
            rows.append({"block": block, "measure": measure, "kruskal_h": h, "p_value": p,
                         "epsilon_squared": h / (n - 1),
                         **{f"median_{f}": g.median() for f, g in zip(FIELDS, groups)}})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new-words", type=Path, default=FEATURES / "new_words.parquet")
    args = parser.parse_args()

    apps = load(args.new_words)
    print(f"{len(apps):,} training-year applications (main sample)")
    RESULTS.mkdir(exist_ok=True)

    assoc = associations(apps)
    assoc.to_csv(RESULTS / "results_replication_associations.csv", index=False)
    show = assoc[assoc["spec"].eq("controls")].pivot_table(
        index=["paper", "measure"], columns=["block", "target"], values="odds_ratio_per_sd")
    print("\nOdds ratio per SD of novelty, with controls (training years):")
    print(show.round(3).to_string())

    by_field = associations(apps, by_field=True)
    by_field = by_field[by_field["spec"].eq("controls")]
    by_field.to_csv(RESULTS / "results_replication_by_field.csv", index=False)
    print("\nOdds ratio per SD of novelty, with controls, within each field:")
    print(by_field.pivot_table(index=["measure"], columns=["block", "target", "field"],
                               values="odds_ratio_per_sd").round(2).to_string())

    dist = field_distributions(apps)
    dist.to_csv(RESULTS / "results_replication_field_distributions.csv", index=False)
    print("\nDistributions across fields (Kruskal-Wallis):")
    print(dist.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
