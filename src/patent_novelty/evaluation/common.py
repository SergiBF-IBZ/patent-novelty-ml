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
  python -m patent_novelty.evaluation.common                                # controls only
  python -m patent_novelty.evaluation.common --features claims_basic       # + Jules's claim features
  python -m patent_novelty.evaluation.common --features claims_basic --claims-only
  python -m patent_novelty.evaluation.common --features claims_basic tfidf_svd_distance --ablate tfidf_svd_distance
  python -m patent_novelty.evaluation.common --features claims_basic familiarity --all-rows
Output: results/results_<tag>.csv and a printed table.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from patent_novelty.config import ROOT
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
