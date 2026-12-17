"""Evaluate logistic regression on frozen PatentSBERTa and the project splits."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from patent_novelty.evaluation.common import BINARY, CATEGORICAL, RESULTS, ROOT, SEED, bootstrap_auc, load_table, macro_f1, make_preprocessor, tune_macro_f1_threshold

VECTORS = ROOT / "data" / "vectors"
CLAIMS = "claims_basic"
FEATURE_SETS = ("embeddings", "controls_claims_embeddings")
TARGETS = ("y102", "y103")
C_GRID = (0.001, 0.01, 0.1, 1.0)


def load_cohorts():
    apps, groups = load_table([CLAIMS], all_rows=False)
    ids = pd.read_parquet(VECTORS / "patentsberta_ids.parquet")
    vectors = np.load(VECTORS / "patentsberta.npy", mmap_mode="r")
    if vectors.shape != (len(ids), 768):
        raise ValueError(f"Unexpected PatentSBERTa shape {vectors.shape} for {len(ids)} IDs")
    if not apps.application_number.is_unique or not ids.application_number.is_unique:
        raise ValueError("Duplicate application numbers in the cohort or embedding index")
    index = pd.Index(ids.application_number)
    rows = index.get_indexer(apps.application_number)
    if np.any(rows < 0):
        raise ValueError(f"Embeddings missing for {(rows < 0).sum()} eligible applications")
    if not np.array_equal(ids.filing_date.to_numpy()[rows], apps.filing_date.to_numpy()):
        raise ValueError("Filing dates differ between the application table and vector index")
    apps["vector_row"] = rows
    return apps, vectors, groups[CLAIMS]


def split_block(apps, block):
    cohort = apps.loc[apps.block.eq(block)]
    train, val, test = (cohort.loc[cohort.split.eq(split)] for split in ("train", "val", "test"))
    if (
        train.empty or val.empty or test.empty
        or train.filing_date.max() >= val.filing_date.min()
        or val.filing_date.max() >= test.filing_date.min()
    ):
        raise ValueError(f"{block}-AIA splits must be nonempty and chronological")
    for split, frame in zip(("train", "validation", "test"), (train, val, test)):
        print(f"{block} {split}: {len(frame):,} filings, "
              f"{frame.filing_date.min().date()}–{frame.filing_date.max().date()}", flush=True)
    return train, val, test


def design_matrices(fit, holdout, vectors, claim_cols, features):
    """Fit preprocessing on the fit rows and apply it to both matrices."""
    parts = [[], []]
    preprocessing = {}
    if features != "controls_claims":
        inputs = [vectors[frame.vector_row.to_numpy()] for frame in (fit, holdout)]
        scaler = StandardScaler(copy=False).fit(inputs[0])
        for output, values in zip(parts, inputs):
            output.append(scaler.transform(values))
        preprocessing["embedding_scaler"] = scaler
    if features != "embeddings":
        cols = CATEGORICAL + BINARY + claim_cols
        prep = make_preprocessor(claim_cols).fit(fit[cols])
        for output, frame in zip(parts, (fit, holdout)):
            transformed = prep.transform(frame[cols])
            if issparse(transformed):
                transformed = transformed.toarray()
            output.append(transformed.astype(np.float32))
        preprocessing.update(tabular_transformer=prep, tabular_columns=cols)
    matrices = [np.concatenate(columns, axis=1) if len(columns) > 1 else columns[0] for columns in parts]
    return (*matrices, preprocessing)


def measure(block, target, features, train, val, test, val_scores, test_scores, **settings):
    threshold, val_f1 = tune_macro_f1_threshold(val[target], val_scores)
    lo, hi = bootstrap_auc(test[target], test_scores, np.random.default_rng(SEED))
    row = dict(
        block=block, target=target, features=features, n_train=len(train), n_val=len(val),
        n_test=len(test), test_base_rate=test[target].mean(),
        val_auc=roc_auc_score(val[target], val_scores),
        test_auc=roc_auc_score(test[target], test_scores), ci_low=lo, ci_high=hi,
        macro_f1_threshold=threshold, val_macro_f1=val_f1,
        test_macro_f1=macro_f1(test[target], test_scores >= threshold), **settings,
    )
    print(f"{block} {target} {features}: AUC {row['test_auc']:.3f} "
          f"[{lo:.3f}, {hi:.3f}], macro F1 {row['test_macro_f1']:.3f}", flush=True)
    return row


def write_results(rows, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_suffix(".tmp")
    pd.DataFrame(rows).round(4).to_csv(staged, index=False)
    staged.replace(output)


def logistic(C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=500, random_state=SEED)


def select_regularization(x_train, y_train, x_val, y_val, *, grid=None):
    """Fit each C on training rows; keep the first maximum validation AUC."""
    candidates = []
    for C in C_GRID if grid is None else grid:
        model = logistic(C).fit(x_train, y_train)
        probabilities = model.predict_proba(x_val)[:, 1]
        candidates.append((roc_auc_score(y_val, probabilities), C, probabilities))
    _, best_C, best_probabilities = max(candidates, key=lambda result: result[0])
    return best_C, best_probabilities


def fit_logistic(output, model_dir):
    apps, vectors, claim_cols = load_cohorts()
    model_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for block in ("pre", "post"):
        train, val, test = split_block(apps, block)
        trainval = pd.concat([train, val])
        for features in FEATURE_SETS:
            print(f"Tuning {block} {features} logistic regression", flush=True)
            x_train, x_val, _ = design_matrices(train, val, vectors, claim_cols, features)
            selections = {}
            for target in TARGETS:
                C, scores = select_regularization(x_train, train[target], x_val, val[target])
                selections[target] = C, scores
                print(f"{block} {target} {features}: selected C={C}", flush=True)
            del x_train, x_val
            x_trainval, x_test, preprocessing = design_matrices(trainval, test, vectors, claim_cols, features)
            for target, (C, val_scores) in selections.items():
                model = logistic(C).fit(x_trainval, trainval[target])
                test_scores = model.predict_proba(x_test)[:, 1]
                row = measure(block, target, features, train, val, test, val_scores, test_scores, C=C)
                joblib.dump(dict(model=model, preprocessing=preprocessing, threshold=row["macro_f1_threshold"]),
                            model_dir / f"{block}_{target}_{features}.joblib")
                rows.append(row)
                write_results(rows, output)
            del x_trainval, x_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "results_patentsberta_logistic.csv")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "data" / "models" / "patentsberta_logistic")
    args = parser.parse_args()
    fit_logistic(args.output, args.model_dir)


if __name__ == "__main__":
    main()
