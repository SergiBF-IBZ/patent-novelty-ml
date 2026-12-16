"""How reliable is each examiner's rejection rate? (TA question, 14 Dec)

Split-half check: within each block's training + validation years, split every examiner's
applications into two random halves, compute the examiner's rejection rate on each half,
and correlate the two rates across examiners. If rates were mostly noise, the halves
would not agree. Spearman-Brown, 2r / (1 + r), gives the reliability of the rate on all
of the examiner's applications.

Repeated for examiners with at least 20 / 50 / 100 applications, and once for the
art-unit rate as a reference. Also reports how many applications examiners have.

Usage: python -m patent_novelty.evaluation.examiner_reliability
Output: results/results_examiner_reliability.csv
"""
import numpy as np
import pandas as pd

from patent_novelty.evaluation.common import RESULTS, SEED, load_table

MIN_APPS = [20, 50, 100]
TARGETS = ["y102", "y103"]


def split_half(data, group, target, min_apps, rng):
    """Correlation of the group's rate on two random halves of its applications."""
    d = data[[group, target]].copy()
    counts = d[group].map(d[group].value_counts())
    d = d[counts >= min_apps]
    d["half"] = (rng.random(len(d)) < 0.5).astype(int)
    rates = d.groupby([group, "half"])[target].mean().unstack().reindex(columns=[0, 1]).dropna()
    if len(rates) < 3:
        return len(rates), np.nan, np.nan
    r = rates[0].corr(rates[1])
    return len(rates), r, 2 * r / (1 + r)


def main():
    apps, _ = load_table([], all_rows=False)
    apps = apps[apps["split"].isin(["train", "val"]) & (apps["examiner_id"] >= 0)]
    rng = np.random.default_rng(SEED)
    rows = []
    for block in ["pre", "post"]:
        data = apps[apps["block"] == block]
        per_examiner = data["examiner_id"].value_counts()
        print(f"{block}: {len(per_examiner):,} examiners, applications per examiner: "
              f"median {per_examiner.median():.0f}, mean {per_examiner.mean():.0f}; "
              f"{(per_examiner >= 50).sum():,} examiners with 50+ cover "
              f"{per_examiner[per_examiner >= 50].sum() / len(data):.0%} of applications")
        for target in TARGETS:
            for group, thresholds in [("examiner_id", MIN_APPS), ("art_unit", MIN_APPS[:1])]:
                for m in thresholds:
                    n, r, full = split_half(data, group, target, m, rng)
                    rows.append({"block": block, "target": target, "level": group.replace("_id", ""),
                                 "min_apps": m, "n_groups": n, "split_half_r": r, "reliability": full})
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out.round(3).to_csv(RESULTS / "results_examiner_reliability.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
