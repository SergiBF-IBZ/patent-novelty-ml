"""Evaluate the baseline and literature-feature ladder on temporal splits."""

import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from patent_novelty.evaluation.common import BINARY, CATEGORICAL, RESULTS, SEED, bootstrap_auc, load_table, macro_f1, make_model, tune_C, tune_macro_f1_threshold


def evaluate(apps, groups, *, claims_only=False, ablate=None):
    ladder = [("majority", None, False), ("controls", [], True)]
    for name, cols in groups.items():
        if name != ablate:
            ladder.append((f"controls + {name}", cols, True))
    if ablate is not None:
        base = {name: cols for name, cols in groups.items() if name != ablate}
        base_name = " + ".join(["controls", *base])
        base_cols = sum(base.values(), [])
        for column in groups[ablate]:
            score_name = column.removeprefix(f"{ablate}__")
            ladder.append((f"{base_name} + {score_name}", base_cols + [column], True))
        if len(groups) == 1:
            ladder.append((f"controls + {ablate}", groups[ablate], True))
    if len(groups) > 1:
        ladder.append(("controls + all features", sum(groups.values(), []), True))
    if claims_only:
        ladder.append(("claims_basic only", groups["claims_basic"], False))

    rng = np.random.default_rng(SEED)
    claims_rng = np.random.default_rng(SEED)
    rows = []
    for block in ["pre", "post"]:
        data = apps[apps["block"] == block]
        train, val, test = (data[data["split"] == s] for s in ["train", "val", "test"])
        trainval = pd.concat([train, val])
        for target in ["y102", "y103"]:
            for model_name, numeric_cols, controls in ladder:
                row = {"block": block, "target": target, "model": model_name,
                       "n_train": len(train), "n_val": len(val), "n_test": len(test),
                       "test_base_rate": test[target].mean()}
                if numeric_cols is None:   # majority class: a constant score has AUC 0.5
                    majority = int(train[target].mean() >= 0.5)
                    row.update(C=np.nan, cv_auc=0.5, val_auc=0.5, test_auc=0.5, ci_low=0.5, ci_high=0.5,
                               macro_f1_threshold=np.nan,
                               val_macro_f1=macro_f1(val[target], np.full(len(val), majority)),
                               test_macro_f1=macro_f1(test[target], np.full(len(test), majority)))
                else:
                    cols = CATEGORICAL + BINARY + numeric_cols if controls else numeric_cols
                    C, cv_auc = tune_C(train, train[target], numeric_cols, controls=controls)
                    m = make_model(numeric_cols, C, controls=controls).fit(train[cols], train[target])
                    val_scores = m.predict_proba(val[cols])[:, 1]
                    val_auc = roc_auc_score(val[target], val_scores)
                    threshold, val_macro_f1 = tune_macro_f1_threshold(val[target], val_scores)
                    final = make_model(numeric_cols, C, controls=controls).fit(trainval[cols], trainval[target])
                    p = final.predict_proba(test[cols])[:, 1]
                    lo, hi = bootstrap_auc(test[target], p, rng if controls else claims_rng)
                    row.update(C=C, cv_auc=cv_auc, val_auc=val_auc,
                               test_auc=roc_auc_score(test[target], p), ci_low=lo, ci_high=hi,
                               macro_f1_threshold=threshold, val_macro_f1=val_macro_f1,
                               test_macro_f1=macro_f1(test[target], p >= threshold))
                rows.append(row)
                print(f"{block:4s} {target}  {model_name:28s} test AUC {row['test_auc']:.3f} "
                      f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]  val AUC {row['val_auc']:.3f}  "
                      f"test macro F1 {row['test_macro_f1']:.3f}")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", nargs="*", default=[], help="feature file names in data/features/")
    parser.add_argument("--ablate", help="add each column from this feature file separately to the other features")
    parser.add_argument("--claims-only", action="store_true", help="also fit claims_basic without controls")
    parser.add_argument("--all-rows", action="store_true", help="keep letters with a parsing flag (robustness)")
    parser.add_argument("--tag", default=None, help="name for the results file")
    args = parser.parse_args()
    if args.claims_only and "claims_basic" not in args.features:
        parser.error("--claims-only requires --features claims_basic")
    if args.ablate is not None and args.ablate not in args.features:
        parser.error("--ablate must name a file included in --features")

    apps, groups = load_table(args.features, args.all_rows)
    print(f"Applications used: {len(apps):,}" + (" (flagged letters included)" if args.all_rows else
                                                   " (flagged letters excluded)"))
    results = evaluate(apps, groups, claims_only=args.claims_only, ablate=args.ablate)

    RESULTS.mkdir(exist_ok=True)
    tag = args.tag or ("_".join(["controls"] + args.features)
                       + ("_ablation" if args.ablate else "")
                       + ("_claims_only" if args.claims_only else "")
                       + ("_allrows" if args.all_rows else ""))
    out = RESULTS / f"results_{tag}.csv"
    results.round(4).to_csv(out, index=False)
    print(f"\nSaved {out}")
    print(results.pivot_table(index="model", columns=["block", "target"], values="test_auc", sort=False).round(3))


if __name__ == "__main__":
    main()
