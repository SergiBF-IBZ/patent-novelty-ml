"""Shared data loading, logistic preprocessing, selection and scoring.

The tabular baseline uses these helpers; other experiments reuse the relevant
pieces. Run the baseline with ``python run.py baseline --features claims_basic``.
Numeric inputs are median-imputed (with missingness indicators) and standardized;
categorical controls are one-hot encoded. Fit every transform on training rows.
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


def make_preprocessor(numeric_cols, *, controls=True):
    """Impute and scale numeric inputs, and one-hot encode optional controls."""
    categorical = CATEGORICAL if controls else []
    numeric = BINARY + numeric_cols if controls else numeric_cols
    numeric_transform = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
    )
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", numeric_transform, numeric),
    ])


def make_model(numeric_cols, C, *, controls=True):
    """Logistic regression with standardised features and optional controls."""
    preprocessing = make_preprocessor(numeric_cols, controls=controls)
    classifier = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)

    # Step names are part of the saved-model interface.
    return Pipeline([("prep", preprocessing), ("clf", classifier)])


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
            model = make_model(numeric_cols, C, controls=controls)
            model.fit(train.iloc[fit_idx][cols], y.iloc[fit_idx])
            probabilities = model.predict_proba(train.iloc[held_idx][cols])[:, 1]
            aucs.append(roc_auc_score(y.iloc[held_idx], probabilities))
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
