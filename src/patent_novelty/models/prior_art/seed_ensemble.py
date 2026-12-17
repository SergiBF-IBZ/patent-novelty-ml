"""Replicate neural retrieval effects across seeds and score fixed ensembles."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from patent_novelty.evaluation.common import SEED, macro_f1, tune_macro_f1_threshold
from patent_novelty.models.prior_art.corpus_similarity_logistic import TARGETS
from patent_novelty.models.prior_art.compare_models import BLOCKS, OPTIONS, columns, context_data, data, fit_context, split, write
from patent_novelty.models.patentsberta.train_claims_mlp import matrices

SEEDS = (10, 37, 81)
MODELS = (
    "context_no_prior_art",
    "context_hupd_centroid",
    "context_expanded_centroid",
    "context_four_centroids_attention",
)


def replicate(args):
    lane = int(os.environ["SLURM_ARRAY_TASK_ID"])
    block, seed = BLOCKS[lane // len(SEEDS)], SEEDS[lane % len(SEEDS)]
    apps, claims, encoded = data(args, rich=True, neural=True)
    train, val, test = split(apps, block)
    refit = pd.concat([train, val])
    val_results = val[["application_number", *TARGETS]].copy()
    test_results = test[["application_number", *TARGETS]].copy()
    rows = []
    for name in MODELS:
        option = OPTIONS[name]
        numeric = columns(apps, claims, option.features)
        print(f"{block} seed {seed} {name}", flush=True)
        train_x, val_x, _ = matrices(train, val, encoded, numeric)
        val_scores, steps = fit_context(
            train_x, train[list(TARGETS)].to_numpy(), val_x, val[list(TARGETS)].to_numpy(),
            context_data(train, args.output, option.context), context_data(val, args.output, option.context),
            option, None, seed=seed,
        )
        del train_x, val_x
        fit_x, test_x, _ = matrices(refit, test, encoded, numeric)
        test_scores, _ = fit_context(
            fit_x, refit[list(TARGETS)].to_numpy(), test_x, None,
            context_data(refit, args.output, option.context), context_data(test, args.output, option.context),
            option, steps, seed=seed,
        )
        del fit_x, test_x
        for i, target in enumerate(TARGETS):
            key = f"{name}__{target}"
            val_results[key] = val_scores[:, i]
            test_results[key] = test_scores[:, i]
            threshold, val_f1 = tune_macro_f1_threshold(val[target], val_scores[:, i])
            rows.append(dict(block=block, seed=seed, name=name, family="seed-replication", target=target,
                             steps=steps, val_auc=roc_auc_score(val[target], val_scores[:, i]),
                             val_macro_f1=val_f1, test_auc=roc_auc_score(test[target], test_scores[:, i]),
                             test_macro_f1=macro_f1(test[target], test_scores[:, i] >= threshold)))
        write(rows, args.output / f"replicates_{block}_{seed}.csv")
    val_results.to_parquet(args.output / f"replicate_val_{block}_{seed}.parquet", index=False)
    test_results.to_parquet(args.output / f"replicate_test_{block}_{seed}.parquet", index=False)


def paired_ci(labels, baseline, challenger):
    y = np.asarray(labels, dtype=np.bool_)
    rng = np.random.default_rng(SEED)
    ranks = []
    for values in (baseline, challenger):
        order = np.argsort(values, kind="stable")
        sorted_values = np.asarray(values)[order]
        edges = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
        ranks.append((order, edges, y[order]))

    def auc(counts, order, edges, positive):
        weights = counts[order]
        hits = np.add.reduceat(weights * positive, edges)
        misses = np.add.reduceat(weights * ~positive, edges)
        return np.dot(hits, np.cumsum(misses) - misses / 2) / (hits.sum() * misses.sum())

    deltas = []
    for _ in range(700):
        counts = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        deltas.append(auc(counts, *ranks[1]) - auc(counts, *ranks[0]))
    return roc_auc_score(y, challenger) - roc_auc_score(y, baseline), *np.percentile(deltas, [2.5, 97.5])


def average(root, block, split_name):
    frames = [pd.read_parquet(root / f"replicate_{split_name}_{block}_{seed}.parquet")
              .sort_values("application_number").reset_index(drop=True) for seed in SEEDS]
    ids = ["application_number", *TARGETS]
    if any(not frames[0][ids].equals(frame[ids]) for frame in frames[1:]):
        raise ValueError("Replicate predictions are not aligned")
    scores = [key for key in frames[0] if key not in ids]
    result = frames[0][ids].copy()
    result[scores] = np.mean([frame[scores].to_numpy() for frame in frames], axis=0)
    return result


def aggregate(args):
    rows, gains = [], []
    for block in BLOCKS:
        val = average(args.output, block, "val")
        test = average(args.output, block, "test")
        for target in TARGETS:
            for name in MODELS:
                key = f"{name}__{target}"
                threshold, f1 = tune_macro_f1_threshold(val[target], val[key])
                rows.append(dict(block=block, name=name, family="three-seed ensemble", target=target,
                                 val_auc=roc_auc_score(val[target], val[key]), val_macro_f1=f1,
                                 test_auc=roc_auc_score(test[target], test[key]),
                                 test_macro_f1=macro_f1(test[target], test[key] >= threshold),
                                 n_test=len(test)))
            for reference, name in ((MODELS[0], MODELS[3]), (MODELS[1], MODELS[2]), (MODELS[1], MODELS[3])):
                delta, lo, hi = paired_ci(test[target], test[f"{reference}__{target}"], test[f"{name}__{target}"])
                gains.append(dict(block=block, target=target, reference=reference, name=name,
                                  delta_auc=delta, ci_low=lo, ci_high=hi))
    write(rows, args.output / "final_seed_ensembles.csv")
    write(gains, args.output / "seed_paired.csv")
    print(pd.DataFrame(gains).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replicate", "aggregate"))
    for name in ("banks", "claims", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    (replicate if args.stage == "replicate" else aggregate)(args)
