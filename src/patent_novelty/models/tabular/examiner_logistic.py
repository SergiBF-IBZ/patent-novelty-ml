"""Issue #14: examiner strictness. How much depends on the examiner rather than the invention?

Strictness of an examiner = share of their applications with a rejection (y102 or y103),
shrunk toward the art-unit average when the examiner has few applications (empirical Bayes):

    art_unit_rate = (rejections_in_art_unit + m * block_rate) / (applications_in_art_unit + m)
    examiner_rate = (rejections_of_examiner + m * art_unit_rate) / (applications_of_examiner + m)

m sets how strongly we trust the overall average over few cases (regularisation, lecture 3d);
it is chosen on the validation year.

No leakage:
- validation rows get rates computed on training years; test rows on training + validation years;
- training rows get leave-one-out rates (their own label is removed from their examiner's count).

Models compared on the same test years (logistic regression, same controls as evaluate.py):
    controls + claims          the invention side
    controls + examiner        the examiner side
    controls + claims + examiner
Usage: python -m patent_novelty.models.tabular.examiner_logistic
Output: results/results_examiner.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from patent_novelty.evaluation.common import CATEGORICAL, BINARY, RESULTS, SEED, bootstrap_auc, load_table, make_model

M_GRID = [5, 20, 100]
C = 1.0   # few features: the regularisation strength of the logistic regression matters little here


def strictness(fit, apply, target, m, leave_one_out):
    """Shrunk examiner rejection rate for the rows of `apply`, learned from the rows of `fit`."""
    block_rate = fit[target].mean()
    au = fit.groupby("art_unit")[target].agg(["sum", "count"])
    ex = fit[fit["examiner_id"] >= 0].groupby("examiner_id")[target].agg(["sum", "count"])

    s_au = apply["art_unit"].map(au["sum"]).fillna(0).to_numpy(float)
    n_au = apply["art_unit"].map(au["count"]).fillna(0).to_numpy(float)
    s_ex = apply["examiner_id"].map(ex["sum"]).fillna(0).to_numpy(float)
    n_ex = apply["examiner_id"].map(ex["count"]).fillna(0).to_numpy(float)
    if leave_one_out:   # remove each row's own label
        y = apply[target].to_numpy(float)
        in_au, in_ex = n_au > 0, n_ex > 0          # rows whose art unit / examiner was counted
        s_au, n_au = s_au - y * in_au, n_au - in_au
        s_ex, n_ex = s_ex - y * in_ex, n_ex - in_ex
    au_rate = (s_au + m * block_rate) / (n_au + m)
    return (s_ex + m * au_rate) / (n_ex + m), au_rate


def fit_score(train, test, cols, target):
    model = make_model(cols, C).fit(train[CATEGORICAL + BINARY + cols], train[target])
    return model.predict_proba(test[CATEGORICAL + BINARY + cols])[:, 1]


def main():
    apps, groups = load_table(["claims_basic"], all_rows=False)
    claims = groups["claims_basic"]
    rng = np.random.default_rng(SEED)
    rows = []
    for block in ["pre", "post"]:
        data = apps[apps["block"] == block]
        train, val, test = (data[data["split"] == s].copy() for s in ["train", "val", "test"])
        trainval = pd.concat([train, val])
        for target in ["y102", "y103"]:
            # 1. choose m on the validation year (controls + examiner)
            val_auc_by_m = {}
            for m in M_GRID:
                train["examiner"], _ = strictness(train, train, target, m, leave_one_out=True)
                val["examiner"], _ = strictness(train, val, target, m, leave_one_out=False)
                val_auc_by_m[m] = roc_auc_score(val[target], fit_score(train, val, ["examiner"], target))
            m = max(val_auc_by_m, key=val_auc_by_m.get)

            # 2. final features: train + val (leave-one-out) and test (from train + val)
            trainval["examiner"], trainval["art_unit_rate"] = strictness(trainval, trainval, target, m, leave_one_out=True)
            test["examiner"], test["art_unit_rate"] = strictness(trainval, test, target, m, leave_one_out=False)

            # how different are examiners? (examiners with at least 50 applications)
            counts = trainval["examiner_id"].value_counts()
            big = trainval[trainval["examiner_id"].isin(counts[counts >= 50].index)]
            spread = big.groupby("examiner_id")["examiner"].mean().quantile([0.1, 0.9]).to_numpy()

            for name, cols in [("controls + art unit", ["art_unit_rate"]),
                               ("controls + claims", claims),
                               ("controls + examiner", ["examiner"]),
                               ("controls + claims + examiner", claims + ["examiner"])]:
                p = fit_score(trainval, test, cols, target)
                lo, hi = bootstrap_auc(test[target], p, rng)
                auc = roc_auc_score(test[target], p)
                rows.append({"block": block, "target": target, "model": name, "m": m,
                             "test_auc": auc, "ci_low": lo, "ci_high": hi,
                             "examiner_rate_p10": spread[0], "examiner_rate_p90": spread[1],
                             "n_examiners_50plus": len(counts[counts >= 50])})
                print(f"{block:4s} {target}  {name:30s} test AUC {auc:.3f} [{lo:.3f}, {hi:.3f}]  (m={m})")
            print(f"     examiners with 50+ applications: {len(counts[counts >= 50])}, "
                  f"strictness 10th-90th percentile: {spread[0]:.2f} to {spread[1]:.2f}\n")

    res = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    res.round(4).to_csv(RESULTS / "results_examiner.csv", index=False)
    print(res.pivot_table(index="model", columns=["block", "target"], values="test_auc", sort=False).round(3))


if __name__ == "__main__":
    main()
