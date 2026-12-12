"""Issue #13: shared evaluation framework and baseline models.

Every model in the project goes through this script, so all results are comparable.

For each block (pre / post AIA) and each target (y102, y103):
  1. Tune the regularisation strength C of a logistic regression by cross-validation
     inside the training years, one fold per filing year (no fold mixes years).      [Lecture 4a]
  2. Report validation AUC and choose a decision threshold for macro F1 on validation.
  3. Refit on training + validation years and score the test year once,
     with test macro F1 at the validation threshold and a 95% bootstrap interval for test AUC.

Ladder of models (each row adds information to the one before):
  majority                 always predicts the training base rate (AUC = 0.5)
  controls                 field, applicant size, continuation, foreign applicant
  controls + <feature>     one row per feature file given with --features
  controls + all features  when more than one feature file is given
  claims_basic only        claims without controls when --claims-only is given

Feature files: data/features/<name>.parquet with application_number + numeric score columns.
Missing scores are filled with the training median (plus a "was missing" indicator).

Usage (from the repo root):
  python src/evaluate.py                                # controls only
  python src/evaluate.py --features claims_basic       # + Jules's claim features
  python src/evaluate.py --features claims_basic --claims-only
  python src/evaluate.py --features claims_basic tfidf_svd_distance --ablate tfidf_svd_distance
  python src/evaluate.py --features claims_basic familiarity --all-rows
Output: results/results_<tag>.csv and a printed table.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
APPS = ROOT / "data" / "processed" / "applications.parquet"
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "results"

CATEGORICAL = ["field", "small_entity"]
BINARY = ["continuation", "foreign"]
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
N_BOOT = 1000
SEED = 0


def load_table(feature_names, all_rows):
    """Applications table joined with the requested feature files."""
    apps = pd.read_parquet(APPS)
    if not all_rows:
        apps = apps[~apps["parse_flag"].astype(bool)]
    apps[BINARY] = apps[BINARY].astype(float)
    groups = {}
    for name in feature_names:
        feat = pd.read_parquet(FEATURES / f"{name}.parquet")
        feat["application_number"] = feat["application_number"].astype(str).str.zfill(8)
        cols = [c for c in feat.columns if c != "application_number"]
        feat = feat.rename(columns={c: f"{name}__{c}" for c in cols})
        groups[name] = [f"{name}__{c}" for c in cols]
        apps = apps.merge(feat, on="application_number", how="left", validate="one_to_one")
        share = apps[groups[name]].notna().all(axis=1).mean()
        print(f"Feature file {name}: {len(cols)} columns, available for {share:.1%} of applications")
    return apps, groups


def make_model(numeric_cols, C, *, controls=True):
    """Logistic regression with standardised features and optional controls."""
    categorical = CATEGORICAL if controls else []
    numeric = BINARY + numeric_cols if controls else numeric_cols
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         numeric),
    ])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)   # balanced: classes are not 50/50
    return Pipeline([("prep", prep), ("clf", clf)])


def tune_C(train, y, numeric_cols, *, controls=True):
    """Choose C by cross-validation with one fold per filing year (training years only)."""
    cols = CATEGORICAL + BINARY + numeric_cols if controls else numeric_cols
    folds = list(LeaveOneGroupOut().split(train, groups=train["filing_year"]))
    if len(folds) < 2:          # a single training year: no cross-validation possible
        return 1.0, np.nan
    scores = {}
    for C in C_GRID:
        aucs = []
        for fit_idx, held_idx in folds:
            m = make_model(numeric_cols, C, controls=controls)
            m.fit(train.iloc[fit_idx][cols], y.iloc[fit_idx])
            aucs.append(roc_auc_score(y.iloc[held_idx], m.predict_proba(train.iloc[held_idx][cols])[:, 1]))
        scores[C] = np.mean(aucs)
    best = max(scores, key=scores.get)
    return best, scores[best]


def bootstrap_auc(y, p, rng):
    """95% confidence interval of the AUC by resampling the test set with replacement."""
    y, p = np.asarray(y), np.asarray(p)
    aucs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def macro_f1(y, prediction):
    return f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=0)


def tune_macro_f1_threshold(y, scores):
    """Choose a threshold on validation scores, breaking ties towards 0.50."""
    y = np.asarray(y)
    scores = np.asarray(scores)
    thresholds = np.arange(101) / 100
    positive = np.sort(scores[y == 1])
    negative = np.sort(scores[y == 0])
    fn = np.searchsorted(positive, thresholds)
    tn = np.searchsorted(negative, thresholds)
    tp, fp = len(positive) - fn, len(negative) - tn
    positive_denominator = 2 * tp + fp + fn
    negative_denominator = 2 * tn + fp + fn
    positive_f1 = np.divide(2 * tp, positive_denominator, out=np.zeros_like(thresholds),
                            where=positive_denominator > 0)
    negative_f1 = np.divide(2 * tn, negative_denominator, out=np.zeros_like(thresholds),
                            where=negative_denominator > 0)
    scores_by_threshold = (positive_f1 + negative_f1) / 2
    tied = np.flatnonzero(scores_by_threshold == scores_by_threshold.max())
    best = tied[np.argmin(np.abs(thresholds[tied] - 0.50))]
    return thresholds[best], scores_by_threshold[best]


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
