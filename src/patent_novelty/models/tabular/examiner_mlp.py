"""Issue #16: does a non-linear model use the same inputs better, and how do §102 and §103 depend on each other?

Inputs for every model (same as before): controls, claim features and examiner strictness
(one strictness score for §102 and one for §103, learned from earlier years only, see issue #14).

Part 1. Neural network vs logistic regression                                     [Lectures 7-8]
  - Multitask neural network: shared hidden layer(s), two sigmoid outputs (y102, y103), L2 weight decay.
  - The architecture (hidden layers and units) and the weight decay are hyperparameters: they are
    chosen on the validation year, like C for the logistic regression. Few inputs, so small networks.
  - Compared with two separate logistic regressions on exactly the same inputs.

Part 2. Joint view of the two rejection grounds
  - How often §102 and §103 occur together, per field, compared with what independence would give.
  - Conditional rates: P(§103 | §102) vs P(§103 | no §102).
  - A four-outcome softmax model (neither / only 102 / only 103 / both), multinomial logistic regression.

Usage: python -m patent_novelty.models.tabular.examiner_mlp
Outputs: results/results_neural.csv, results/results_joint.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from patent_novelty.evaluation.common import CATEGORICAL, BINARY, RESULTS, SEED, bootstrap_auc, load_table, make_model
from patent_novelty.models.tabular.examiner_logistic import strictness

M = 5                                   # examiner shrinkage strength (issue #14)
ARCHITECTURES = [(16,), (64,), (32, 16)]
WEIGHT_DECAY = [1e-4, 1e-2]
TARGETS = ["y102", "y103"]
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def add_examiner(fit, apply):
    """Two strictness scores (one per target) for fit (leave-one-out) and apply (learned from fit)."""
    fit, apply = fit.copy(), apply.copy()
    for t in TARGETS:
        fit[f"examiner_{t}"], _ = strictness(fit, fit, t, M, leave_one_out=True)
        apply[f"examiner_{t}"], _ = strictness(fit, apply, t, M, leave_one_out=False)
    return fit, apply


def preprocessor(numeric):
    """Same one-hot / impute / standardise steps as evaluation.common (taken from its pipeline)."""
    return make_model(numeric, 1.0).named_steps["prep"]


def network(numeric, layers, alpha):
    """Build the original scikit-learn MLP and training-only preprocessing."""
    mlp = MLPClassifier(
        hidden_layer_sizes=layers,
        alpha=alpha,
        max_iter=40,
        batch_size=512,
        learning_rate_init=1e-3,
        random_state=SEED,
    )
    return Pipeline([("prep", preprocessor(numeric)), ("mlp", mlp)])


def select_network(train, validation, numeric, cols, block):
    """Choose hidden sizes and weight decay by mean validation AUC."""
    best, best_auc = None, -1
    for layers in ARCHITECTURES:
        for alpha in WEIGHT_DECAY:
            net = network(numeric, layers, alpha).fit(train[cols], train[TARGETS])
            p = net.predict_proba(validation[cols])
            auc = np.mean([roc_auc_score(validation[t], p[:, i]) for i, t in enumerate(TARGETS)])
            print(f"{block:4s} network {str(layers):9s} weight decay {alpha:g}: validation AUC {auc:.3f}")
            if auc > best_auc:
                best, best_auc = (layers, alpha), auc
    return best


def main():
    apps, groups = load_table(["claims_basic"], all_rows=False)
    numeric = groups["claims_basic"] + [f"examiner_{t}" for t in TARGETS]
    cols = CATEGORICAL + BINARY + numeric
    rng = np.random.default_rng(SEED)
    neural_rows, joint_rows = [], []

    for block in ["pre", "post"]:
        data = apps[apps["block"] == block]
        train, val, test = (data[data["split"] == s] for s in ["train", "val", "test"])
        tr, va = add_examiner(train, val)
        trval, te = add_examiner(pd.concat([train, val]), test)

        # Part 1a. choose the network on the validation year (mean AUC of the two outputs)
        best = select_network(tr, va, numeric, cols, block)
        print(f"{block:4s} chosen network: hidden layers {best[0]}, weight decay {best[1]:g}\n")

        # Part 1b. refit on train + val, test once; compare with logistic regression on the same inputs
        net = network(numeric, *best).fit(trval[cols], trval[TARGETS])
        p_net = net.predict_proba(te[cols])
        for i, t in enumerate(TARGETS):
            lr = make_model(numeric, 1.0).fit(trval[cols], trval[t])
            p_lr = lr.predict_proba(te[cols])[:, 1]
            for name, p in [("logistic regression", p_lr), (f"neural network {best[0]}", p_net[:, i])]:
                lo, hi = bootstrap_auc(te[t], p, rng)
                neural_rows.append({"block": block, "target": t, "model": name,
                                    "test_auc": roc_auc_score(te[t], p), "ci_low": lo, "ci_high": hi})

        # Part 2a. how often do the two grounds occur together? (training + validation years)
        for field, d in trval.groupby("field"):
            p102, p103 = d["y102"].mean(), d["y103"].mean()
            both = (d["y102"] & d["y103"]).mean()
            joint_rows.append({"block": block, "field": field, "n": len(d),
                               "p102": p102, "p103": p103, "p_both": both,
                               "p_both_if_independent": p102 * p103,
                               "p103_given_102": d.loc[d["y102"] == 1, "y103"].mean(),
                               "p103_given_no102": d.loc[d["y102"] == 0, "y103"].mean()})

        # Part 2b. four-outcome softmax model
        outcome_tr = trval["y102"] + 2 * trval["y103"]       # 0 neither, 1 only 102, 2 only 103, 3 both
        soft = Pipeline([("prep", preprocessor(numeric)),
                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
        soft.fit(trval[cols], outcome_tr)
        proba = pd.DataFrame(soft.predict_proba(te[cols]), columns=soft.classes_, index=te.index)
        p102_soft = proba.get(1, 0) + proba.get(3, 0)
        p103_soft = proba.get(2, 0) + proba.get(3, 0)
        for t, p in [("y102", p102_soft), ("y103", p103_soft)]:
            lo, hi = bootstrap_auc(te[t], p, rng)
            neural_rows.append({"block": block, "target": t, "model": "four-outcome softmax",
                                "test_auc": roc_auc_score(te[t], p), "ci_low": lo, "ci_high": hi})

    neural = pd.DataFrame(neural_rows)
    joint = pd.DataFrame(joint_rows)
    RESULTS.mkdir(exist_ok=True)
    neural.round(4).to_csv(RESULTS / "results_neural.csv", index=False)
    joint.round(4).to_csv(RESULTS / "results_joint.csv", index=False)
    print("Test AUC (inputs: controls + claims + examiner strictness):")
    print(neural.pivot_table(index="model", columns=["block", "target"], values="test_auc", sort=False).round(3))
    print("\nHow §102 and §103 occur together (training + validation years):")
    print(joint.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
