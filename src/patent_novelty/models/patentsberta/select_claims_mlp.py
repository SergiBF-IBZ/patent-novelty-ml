"""Screen 20 candidates on temporal validation and evaluate preselected finalists."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn

from patent_novelty.evaluation.common import SEED
from patent_novelty.models.patentsberta.mlp_configs import CONFIGS
from patent_novelty.models.patentsberta.evaluate_logistic import TARGETS, load_cohorts, measure, split_block, write_results
from patent_novelty.models.patentsberta.train_mlp import choose_device, probabilities
from patent_novelty.models.patentsberta.claims_pipeline import load_encoded_claims
from patent_novelty.models.patentsberta.mlp_architectures import EXPERIMENTS, create
from patent_novelty.models.patentsberta.train_claims_mlp import BLOCK_CONFIG, EMBEDDING_SIZE, matrices
from patent_novelty.models.patentsberta.tune_mlp import paired_deltas

REFERENCE = "00_reference"
COHORTS = ("pre", "post")


def fit_neural(x_fit, y_fit, x_eval, y_eval, block, options, device, fixed=None):
    config = CONFIGS[BLOCK_CONFIG[block]] | options
    torch.manual_seed(SEED)
    model = create(options.get("arch", "reference"), x_fit.shape[1], config["dropout"]).to(device)
    x, target, hold = (
        torch.as_tensor(value, dtype=torch.float32, device=device) for value in (x_fit, y_fit, x_eval)
    )
    positives = target.sum(dim=0)
    loss = nn.BCEWithLogitsLoss(pos_weight=(len(target) - positives) / positives)
    lr = config["learning_rate"] * options.get("lr_multiplier", 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    best_auc, best_epoch, best_scores = -np.inf, 0, None
    for epoch in range(1, (fixed or 30) + 1):
        if options.get("schedule"):
            multiplier = epoch / 2 if epoch <= 2 else 0.1 + 0.9 * (1 + np.cos(np.pi * (epoch - 2) / 28)) / 2
            optimizer.param_groups[0]["lr"] = lr * multiplier
        model.train()
        for batch in torch.randperm(len(x), device=device).split(options.get("batch", 1024)):
            optimizer.zero_grad(set_to_none=True)
            loss(model(x[batch]), target[batch]).backward()
            optimizer.step()
        if fixed is None:
            scores, _ = probabilities(model, hold, False)
            auc = np.mean([roc_auc_score(y_eval[:, i], scores[:, i]) for i in range(len(TARGETS))])
            if auc > best_auc:
                best_auc, best_epoch, best_scores = auc, epoch, scores
            if epoch - best_epoch >= 4:
                break
    if fixed is not None:
        return [fixed], probabilities(model, hold, False)[0]
    return [best_epoch], best_scores


def fit_trees(x_fit, y_fit, x_eval, y_eval, method, fixed=None):
    first = EMBEDDING_SIZE
    tail = x_fit.shape[1] - EMBEDDING_SIZE
    tab_fit, tab_eval = x_fit[:, first:tail], x_eval[:, first:tail]
    blocks = (slice(0, first), slice(tail, None))
    if method == "pca":
        fit_parts, eval_parts = [tab_fit], [tab_eval]
        for block in blocks:
            pca = PCA(n_components=32, svd_solver="randomized", iterated_power=2, random_state=SEED)
            fit_parts.append(pca.fit_transform(x_fit[:, block]))
            eval_parts.append(pca.transform(x_eval[:, block]))
        tab_fit, tab_eval = np.column_stack(fit_parts), np.column_stack(eval_parts)
    iterations, predictions = [], []
    for i in range(len(TARGETS)):
        labels = y_fit[:, i]
        train, hold = tab_fit, tab_eval
        if method == "selected":
            chosen = []
            for block in blocks:
                values, _ = f_classif(x_fit[:, block], labels)
                chosen.append(np.argsort(np.nan_to_num(values))[-48:] + (block.start or 0))
            cols = np.concatenate(chosen)
            train = np.column_stack((tab_fit, x_fit[:, cols]))
            hold = np.column_stack((tab_eval, x_eval[:, cols]))
        estimator = HistGradientBoostingClassifier(max_iter=fixed[i] if fixed else 160, max_leaf_nodes=31,
                                                 learning_rate=0.06, min_samples_leaf=100, l2_regularization=1.0,
                                                 early_stopping=False, random_state=SEED)
        estimator.fit(train, labels, sample_weight=compute_sample_weight("balanced", labels))
        if fixed:
            iterations.append(fixed[i])
            predictions.append(estimator.predict_proba(hold)[:, 1])
        else:
            best = (-np.inf, 0, None)
            for step, p in enumerate(estimator.staged_predict_proba(hold), 1):
                scores = p[:, 1]
                auc = roc_auc_score(y_eval[:, i], scores)
                if auc > best[0]:
                    best = (auc, step, scores)
            iterations.append(best[1])
            predictions.append(best[2])
    return iterations, np.column_stack(predictions)


def evaluate_candidate(candidate, block, matrices_for, options, device, fixed=None):
    x_fit, y_fit, x_eval, y_eval = matrices_for(block, options.get("arch") == "three", fixed is not None)
    if "tree" in options:
        return fit_trees(x_fit, y_fit, x_eval, y_eval, options["tree"], fixed)
    return fit_neural(x_fit, y_fit, x_eval, y_eval, block, options, device, fixed[0] if fixed else None)


def checkpoint(output, block, candidate):
    return output / "validation" / block / f"{candidate}.npz"


def screen(output, matrices_for, worker, workers, device):
    runs = [(block, name) for block in COHORTS for name in EXPERIMENTS]
    for block, candidate in runs[worker::workers]:
        path = checkpoint(output, block, candidate)
        if path.exists():
            continue
        started = perf_counter()
        print(f"{block} {candidate}: validation fit", flush=True)
        options = EXPERIMENTS[candidate]
        steps, scores = evaluate_candidate(candidate, block, matrices_for, options, device)
        y_val = matrices_for(block, options.get("arch") == "three", False)[3]
        aucs = [roc_auc_score(y_val[:, i], scores[:, i]) for i in range(len(TARGETS))]
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix(".tmp.npz")
        np.savez(staged, steps=steps, scores=scores, aucs=aucs, seconds=perf_counter()-started)
        staged.replace(path)
        print(f"{block} {candidate}: validation mean AUC {np.mean(aucs):.4f}", flush=True)


def finalists(output, cohorts, matrices_for, device):
    records, results, paired = [], [], []
    for block in COHORTS:
        best_auc = {}
        for candidate, options in EXPERIMENTS.items():
            with np.load(checkpoint(output, block, candidate), allow_pickle=False) as archive:
                auc102, auc103 = archive["aucs"]
                best_auc[candidate] = (auc102 + auc103) / 2
                records.append(dict(block=block, candidate=candidate, family="tree" if "tree" in options else "neural",
                                    val_y102_auc=auc102, val_y103_auc=auc103, val_mean_auc=best_auc[candidate],
                                    steps="/".join(map(str, archive["steps"])), seconds=round(float(archive["seconds"]), 1)))
    write_results(records, output / "validation_results.csv")
    for block in COHORTS:
        best_auc = {row["candidate"]: row["val_mean_auc"] for row in records if row["block"] == block}
        best = max((key for key in EXPERIMENTS if key != REFERENCE), key=best_auc.get)
        tree = max((key for key, options in EXPERIMENTS.items() if "tree" in options), key=best_auc.get)
        selected = list(dict.fromkeys((REFERENCE, best, tree)))
        (output / f"{block}_selection.json").write_text(json.dumps(selected))
        train, val, test = cohorts[block]
        predictions = {}
        for candidate in selected:
            print(f"{block} {candidate}: selected for held-out refit", flush=True)
            with np.load(checkpoint(output, block, candidate), allow_pickle=False) as archive:
                steps = archive["steps"].tolist()
                val_scores = archive["scores"]
            _, test_scores = evaluate_candidate(candidate, block, matrices_for, EXPERIMENTS[candidate], device, steps)
            predictions[candidate] = test_scores
            for i, target in enumerate(TARGETS):
                results.append(measure(block, target, candidate, train, val, test, val_scores[:, i], test_scores[:, i],
                                       steps="/".join(map(str, steps))))
            write_results(results, output / "test_results.csv")
        for i, target in enumerate(TARGETS):
            challengers = {name: predictions[name][:, i] for name in selected[1:]}
            for row in paired_deltas(test[target], predictions[REFERENCE][:, i], challengers):
                row["reference_auc"] = row.pop("logistic_auc")
                paired.append(dict(block=block, target=target, **row))
        write_results(paired, output / "paired_auc.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "final"))
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = choose_device(args.device)
    apps, base, claim_cols = load_cohorts()
    sample, first, broad = load_encoded_claims(apps, args.embeddings, 4)
    cohorts = {block: split_block(sample, block) for block in COHORTS}

    @lru_cache(maxsize=1)
    def matrices_for(block, third_view, final):
        train, val, test = cohorts[block]
        fit, hold = (pd.concat((train, val)), test) if final else (train, val)
        sources = (first, broad, (base, "vector_row")) if third_view else (first, broad)
        x_fit, x_hold, _ = matrices(fit, hold, sources, claim_cols)
        return x_fit, fit[list(TARGETS)].to_numpy(), x_hold, hold[list(TARGETS)].to_numpy()

    if args.stage == "screen":
        screen(args.output, matrices_for, args.worker, args.workers, device)
    else:
        finalists(args.output, cohorts, matrices_for, device)


if __name__ == "__main__":
    main()
