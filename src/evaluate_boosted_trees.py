"""Compare boosted trees on the official AIA splits."""

import argparse
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from evaluate import (
    BINARY, CATEGORICAL, N_BOOT, RESULTS, SEED, load_table, macro_f1, tune_macro_f1_threshold,
)


DEFAULT_TREE = (15, 100, 100)  # leaves, minimum leaf size, boosting rounds


def make_model(settings=DEFAULT_TREE):
    leaves, min_leaf, rounds = settings
    return HistGradientBoostingClassifier(
        max_iter=rounds,
        learning_rate=0.08,
        max_leaf_nodes=leaves,
        min_samples_leaf=min_leaf,
        l2_regularization=1.0,
        categorical_features="from_dtype",
        class_weight="balanced",
        early_stopping=False,
        random_state=SEED,
    )


def tune_tree(train, val, target, columns):
    """Choose tree complexity and then rounds using only the chronological validation year."""
    grid = [DEFAULT_TREE, *(tuple(pair) + (100,) for pair in product((7, 15, 31), (50, 200)))]
    scores = {}

    def measure(settings):
        model = make_model(settings).fit(train[columns], train[target])
        scores[settings] = roc_auc_score(val[target], model.predict_proba(val[columns])[:, 1])

    for settings in grid:
        measure(settings)
    leaves, min_leaf, _ = max(scores, key=scores.get)
    for rounds in (200, 300):
        measure((leaves, min_leaf, rounds))
    return max(scores, key=scores.get), scores


def bootstrap_aucs(y, predictions):
    """Use shared test resamples for every model, with half credit for tied scores."""
    y = np.asarray(y, dtype=np.int64)
    rankings = {}
    for name, p in predictions.items():
        order = np.argsort(p)
        starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
        rankings[name] = (order, starts, y[order])

    rng = np.random.default_rng(SEED)
    results = {name: [] for name in predictions}
    for _ in range(N_BOOT):
        weights = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        positive = weights @ y
        negative = len(y) - positive
        if positive == 0 or negative == 0:
            continue
        for name, (order, starts, labels) in rankings.items():
            ordered_weights = weights[order]
            positive_by_score = np.add.reduceat(ordered_weights * labels, starts)
            negative_by_score = np.add.reduceat(ordered_weights, starts) - positive_by_score
            lower_negatives = np.cumsum(negative_by_score) - 0.5 * negative_by_score
            results[name].append(np.sum(positive_by_score * lower_negatives) / (positive * negative))
    return {name: np.asarray(auc) for name, auc in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--similarity", default="tfidf_svd_distance",
                        help="prior-art score file name in data/features, without .parquet")
    parser.add_argument("--tune", action="store_true", help="select settings and ablate the two similarity scores")
    args = parser.parse_args()
    apps, groups = load_table(["claims_basic", args.similarity], all_rows=False)
    baseline = CATEGORICAL + BINARY + groups["claims_basic"]
    baseline_name = "controls + claims"
    combined_name = "controls + claims + similarity"
    combined = baseline + groups[args.similarity]
    results = []
    validation_grid = []
    for block in ("pre", "post"):
        cohort = apps.loc[apps["block"].eq(block)].copy()
        for column in CATEGORICAL:
            categories = cohort.loc[cohort["split"].eq("train"), column].dropna().unique()
            cohort[column] = pd.Categorical(cohort[column], categories=categories)
        train, val, test = (cohort.loc[cohort["split"].eq(split)] for split in ("train", "val", "test"))
        if (
            train.empty or val.empty or test.empty
            or train.filing_date.max() >= val.filing_date.min()
            or val.filing_date.max() >= test.filing_date.min()
        ):
            raise ValueError(f"{block}-AIA splits must be nonempty and chronological")
        trainval = pd.concat([train, val])
        for target in ("y102", "y103"):
            variants = [(baseline_name, baseline, DEFAULT_TREE), (combined_name, combined, DEFAULT_TREE)]
            references = {}
            if args.tune:
                started = perf_counter()
                settings, scores = tune_tree(train, val, target, baseline)
                for (leaves, min_leaf, rounds), auc in scores.items():
                    validation_grid.append({
                        "block": block, "target": target, "max_leaf_nodes": leaves,
                        "min_samples_leaf": min_leaf, "max_iter": rounds, "val_auc": auc,
                        "selected": (leaves, min_leaf, rounds) == settings,
                    })
                print(f"{block} {target}: selected {settings}, validation AUC {scores[settings]:.4f} "
                      f"({perf_counter() - started:.1f}s)", flush=True)
                variants = [(f"fixed {name}", cols, config) for name, cols, config in variants]
                variants.append((baseline_name, baseline, settings))
                references[baseline_name] = {"tuning": f"fixed {baseline_name}"}
                for score in groups[args.similarity]:
                    name = f"{baseline_name} + {score.split('__', 1)[1]}"
                    variants.append((name, baseline + [score], settings))
                    references[name] = {"similarity": baseline_name}
                variants.append((combined_name, combined, settings))
                references[combined_name] = {
                    "tuning": f"fixed {combined_name}", "similarity": baseline_name,
                }
            predictions, rows = {}, {}
            for name, columns, settings in variants:
                started = perf_counter()
                model = make_model(settings).fit(train[columns], train[target])
                val_scores = model.predict_proba(val[columns])[:, 1]
                threshold, val_f1 = tune_macro_f1_threshold(val[target], val_scores)
                final = make_model(settings).fit(trainval[columns], trainval[target])
                scores = final.predict_proba(test[columns])[:, 1]
                result = {
                    "block": block,
                    "target": target,
                    "model": name,
                    "n_train": len(train),
                    "n_val": len(val),
                    "n_test": len(test),
                    "val_auc": roc_auc_score(val[target], val_scores),
                    "test_auc": roc_auc_score(test[target], scores),
                    "macro_f1_threshold": threshold,
                    "val_macro_f1": val_f1,
                    "test_macro_f1": macro_f1(test[target], scores >= threshold),
                }
                results.append(result)
                rows[name] = result
                predictions[name] = scores
                if args.tune:
                    leaves, min_leaf, rounds = settings
                    result.update(max_leaf_nodes=leaves, min_samples_leaf=min_leaf, max_iter=rounds)
                print(f"{block} {target} {name}: test AUC {result['test_auc']:.4f}, "
                      f"macro F1 {result['test_macro_f1']:.4f} ({perf_counter() - started:.1f}s)",
                      flush=True)
            if args.tune:
                aucs = bootstrap_aucs(test[target], predictions)
                for name, comparisons in references.items():
                    for kind, reference in comparisons.items():
                        lo, hi = np.percentile(aucs[name] - aucs[reference], [2.5, 97.5])
                        rows[name].update({
                            f"{kind}_auc_delta": rows[name]["test_auc"] - rows[reference]["test_auc"],
                            f"{kind}_auc_ci_low": lo,
                            f"{kind}_auc_ci_high": hi,
                        })

    RESULTS.mkdir(exist_ok=True)
    stem = f"results_boosted_trees_{args.similarity}" + ("_tuned" if args.tune else "")
    output = RESULTS / f"{stem}.csv"
    pd.DataFrame(results).round(4).to_csv(output, index=False)
    if validation_grid:
        pd.DataFrame(validation_grid).round(6).to_csv(RESULTS / f"{stem}_validation.csv", index=False)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
