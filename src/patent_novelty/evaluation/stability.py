"""Issue #15: are the results stable over time and across the 2013 law change?

1. Cross-regime test: a model trained on pre-AIA applications (filed 2008-2011) is applied to the
   post-AIA test year (2016) and compared with the post-AIA model (trained 2013-2015) on the same
   applications. A clear drop for the pre-AIA model means examiners decide differently after 2013.
2. Walk-forward test: inside each block, train on all earlier filing years and predict the next one,
   year by year (an out-of-time check like a rolling backtest).
Both are run for controls + claims (the invention side) and controls + claims + examiner.
Usage: python -m patent_novelty.evaluation.stability
Outputs: results/results_cross_regime.csv, results/results_walk_forward.csv, results/walk_forward.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from patent_novelty.evaluation.common import RESULTS, SEED, bootstrap_auc, load_table
from patent_novelty.models.tabular.examiner_logistic import fit_score, strictness

M = 5   # shrinkage strength chosen most often on the validation years (issue #14)


def add_examiner(fit, apply, target):
    """Examiner strictness for `fit` (leave-one-out) and `apply` (learned from `fit`)."""
    fit = fit.copy()
    apply = apply.copy()
    fit["examiner"], _ = strictness(fit, fit, target, M, leave_one_out=True)
    apply["examiner"], _ = strictness(fit, apply, target, M, leave_one_out=False)
    return fit, apply


def main():
    apps, groups = load_table(["claims_basic"], all_rows=False)
    claims = groups["claims_basic"]
    models = {"controls + claims": claims, "controls + claims + examiner": claims + ["examiner"]}
    rng = np.random.default_rng(SEED)

    # 1. Cross-regime test on the post-AIA test year
    pre_fit = apps[(apps["block"] == "pre") & apps["split"].isin(["train", "val"])]
    post_fit = apps[(apps["block"] == "post") & apps["split"].isin(["train", "val"])]
    test = apps[(apps["block"] == "post") & (apps["split"] == "test")]
    rows = []
    for target in ["y102", "y103"]:
        for model_name, cols in models.items():
            for trained_on, fit in [("pre-AIA (2008-2011)", pre_fit), ("post-AIA (2013-2015)", post_fit)]:
                f, t = add_examiner(fit, test, target)
                p = fit_score(f, t, cols, target)
                lo, hi = bootstrap_auc(t[target], p, rng)
                rows.append({"target": target, "model": model_name, "trained_on": trained_on,
                             "test_auc": roc_auc_score(t[target], p), "ci_low": lo, "ci_high": hi,
                             "n_train": len(f), "n_test": len(t)})
    cross = pd.DataFrame(rows)
    cross.round(4).to_csv(RESULTS / "results_cross_regime.csv", index=False)
    print("Cross-regime test (all models scored on post-AIA 2016 filings):")
    print(cross.round(3).to_string(index=False))
    print()

    # 2. Walk-forward test inside each block
    rows = []
    for block in ["pre", "post"]:
        data = apps[apps["block"] == block]
        years = sorted(data["filing_year"].unique())
        for year in years[1:]:
            fit, nxt = data[data["filing_year"] < year], data[data["filing_year"] == year]
            for target in ["y102", "y103"]:
                for model_name, cols in models.items():
                    f, t = add_examiner(fit, nxt, target)
                    p = fit_score(f, t, cols, target)
                    rows.append({"block": block, "year": year, "target": target, "model": model_name,
                                 "n_train": len(f), "n_test": len(t), "auc": roc_auc_score(t[target], p)})
                    print(f"{block:4s} {year} {target} {model_name:30s} AUC {rows[-1]['auc']:.3f}")
    wf = pd.DataFrame(rows)
    wf.round(4).to_csv(RESULTS / "results_walk_forward.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, target, title in zip(axes, ["y102", "y103"], ["§102 (novelty)", "§103 (obviousness)"]):
        for model_name, style in zip(models, ["o-", "s--"]):
            for block, color in [("pre", "tab:blue"), ("post", "tab:orange")]:
                d = wf[(wf["target"] == target) & (wf["model"] == model_name) & (wf["block"] == block)]
                label = f"{model_name} ({block}-AIA)"
                ax.plot(d["year"], d["auc"], style, color=color, label=label)
        ax.axvline(2013.2, color="grey", lw=0.8, ls=":")
        ax.text(2013.25, ax.get_ylim()[0], " law change\n (Mar 2013)", fontsize=7, color="grey", va="bottom")
        ax.set_title(title)
        ax.set_xlabel("Predicted filing year (trained on all earlier years of the block)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test AUC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(RESULTS / "walk_forward.png", dpi=200)
    print(f"\nSaved {RESULTS / 'walk_forward.png'}")


if __name__ == "__main__":
    main()
