"""Fit direct logistic regressions on the TF-IDF and SVD vectors from issue #7."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from evaluate import APPS, RESULTS, ROOT, SEED, bootstrap_auc


VECTORS = ROOT / "data" / "vectors"
REPRESENTATIONS = {"tfidf": ".npz", "tfidf_svd": ".npy"}


def load_block(apps: pd.DataFrame, block: str, representation: str):
    stem = VECTORS / f"{representation}_{block}"
    suffix = REPRESENTATIONS[representation]
    path = stem.with_suffix(suffix)
    vectors = load_npz(path) if suffix == ".npz" else np.load(path, mmap_mode="r")
    ids = pd.read_parquet(stem.with_name(f"{stem.name}_ids.parquet"))
    if len(ids) != vectors.shape[0]:
        raise ValueError(f"Vector and ID row counts differ for {stem.name}")
    lookup = pd.Series(np.arange(len(ids)), index=ids["application_number"])
    if not lookup.index.is_unique:
        raise ValueError(f"Duplicate application IDs in {stem.name}")
    cohort = apps.loc[apps["block"].eq(block), ["application_number", "filing_date", "split", "y102", "y103"]].copy()
    cohort["vector_row"] = cohort["application_number"].map(lookup)
    if cohort["vector_row"].isna().any():
        raise ValueError(f"Some {block}-AIA applications lack {representation} vectors")
    rows = cohort["vector_row"].to_numpy(dtype=int)
    if not np.array_equal(ids["filing_date"].to_numpy()[rows], cohort["filing_date"].to_numpy()):
        raise ValueError(f"Filing dates differ from the applications table for {stem.name}")
    return vectors, cohort


def main() -> None:
    apps = pd.read_parquet(APPS)
    if not apps["application_number"].is_unique:
        raise ValueError("The applications table has duplicate application IDs")
    apps = apps.loc[~apps["parse_flag"].astype(bool)].copy()
    results = []
    for block in ("pre", "post"):
        for representation in REPRESENTATIONS:
            print(f"Loading {block}-AIA {representation} vectors", flush=True)
            vectors, cohort = load_block(apps, block, representation)
            train, val, test = (cohort.loc[cohort["split"].eq(s)] for s in ("train", "val", "test"))
            if (
                train.empty or val.empty or test.empty
                or train.filing_date.max() >= val.filing_date.min()
                or val.filing_date.max() >= test.filing_date.min()
            ):
                raise ValueError(f"{block}-AIA splits must be nonempty and chronological")

            trainval = pd.concat([train, val])
            for target in ("y102", "y103"):
                started = perf_counter()
                print(f"Fitting {block} {target} {representation}", flush=True)
                model = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", max_iter=2000)
                model.fit(vectors[train.vector_row], train[target])
                val_auc = roc_auc_score(val[target], model.predict_proba(vectors[val.vector_row])[:, 1])
                model.fit(vectors[trainval.vector_row], trainval[target])
                scores = model.predict_proba(vectors[test.vector_row])[:, 1]
                test_auc = roc_auc_score(test[target], scores)
                lo, hi = bootstrap_auc(test[target], scores, np.random.default_rng(SEED))
                results.append({
                    "block": block, "target": target, "representation": representation,
                    "n_train": len(train), "n_val": len(val), "n_test": len(test),
                    "val_auc": val_auc, "test_auc": test_auc, "ci_low": lo, "ci_high": hi,
                })
                print(
                    f"{block} {target} {representation}: AUC {test_auc:.3f} "
                    f"[{lo:.3f}, {hi:.3f}], validation {val_auc:.3f}, "
                    f"{perf_counter() - started:.1f}s",
                    flush=True,
                )
            del vectors

    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / "results_text_logistic.csv"
    pd.DataFrame(results).round(4).to_csv(output, index=False)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
