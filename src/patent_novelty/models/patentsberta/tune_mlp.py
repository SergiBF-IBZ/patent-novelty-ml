"""Tune MLP size and regularization on validation and compare paired test AUCs."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from patent_novelty.evaluation.common import N_BOOT, RESULTS, ROOT, SEED
from patent_novelty.models.patentsberta.evaluate_logistic import TARGETS, design_matrices, load_cohorts, measure, split_block, write_results
from patent_novelty.models.patentsberta.train_mlp import choose_device, create_network, probabilities, train_network

FEATURES = "controls_claims_embeddings"
CONFIGS = {
    "original": dict(widths=(256, 64), dropout=0.2, weight_decay=0.001),
    "compact": dict(widths=(64,), dropout=0.2, weight_decay=0.001),
    "deeper": dict(widths=(512, 256, 64), dropout=0.2, weight_decay=0.001),
    "stronger_regularization": dict(widths=(256, 64), dropout=0.45, weight_decay=0.03),
}


def previous_neural_scores(x_test, block, root):
    scores = {}
    for joint, head in ((False, "two_sigmoids"), (True, "joint_softmax")):
        model = create_network(x_test.shape[1], joint)
        weights = root / f"{block}_{FEATURES}_{head}.pt"
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        scores[head], _ = probabilities(model, torch.from_numpy(x_test), joint)
    return scores


def paired_deltas(labels, baseline, challengers):
    """Resample applications jointly so every model sees the same bootstrap draws."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(SEED)
    rows = []
    sampled_differences = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(labels), len(labels))
        y = labels[idx]
        if y.min() == y.max():
            continue
        reference = roc_auc_score(y, baseline[idx])
        sampled_differences.append([roc_auc_score(y, score[idx]) - reference for score in challengers.values()])
    low, high = np.percentile(sampled_differences, [2.5, 97.5], axis=0)
    reference = roc_auc_score(labels, baseline)
    for (name, score), lo, hi in zip(challengers.items(), low, high):
        auc = roc_auc_score(labels, score)
        rows.append(dict(challenger=name, logistic_auc=reference, challenger_auc=auc,
                         auc_delta=auc - reference, delta_ci_low=lo, delta_ci_high=hi))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--model-root", type=Path, default=ROOT / "data" / "models")
    args = parser.parse_args()
    device = choose_device(args.device)
    print(f"Device: {device}", flush=True)
    apps, vectors, claim_cols = load_cohorts()
    model_dir = args.model_root / "patentsberta_tuned"
    model_dir.mkdir(parents=True, exist_ok=True)
    validation_rows, test_rows, comparison_rows = [], [], []
    for block in ("pre", "post"):
        train, val, test = split_block(apps, block)
        y_train = train[list(TARGETS)].to_numpy()
        y_val = val[list(TARGETS)].to_numpy()
        x_train, x_val, _ = design_matrices(train, val, vectors, claim_cols, FEATURES)
        candidates = {}
        for name, config in CONFIGS.items():
            print(f"{block} candidate {name}", flush=True)
            epochs, scores = train_network(
                x_train, y_train, x_val, y_val, device, False, monitor_train=True, **config,
            )
            y102_auc, y103_auc = [roc_auc_score(y_val[:, i], scores[:, i]) for i in range(len(TARGETS))]
            mean_auc = (y102_auc + y103_auc) / 2
            candidates[name] = (mean_auc, epochs, scores)
            validation_rows.append(dict(block=block, candidate=name, epochs=epochs,
                                        validation_mean_auc=mean_auc, validation_y102_auc=y102_auc,
                                        validation_y103_auc=y103_auc))
            write_results(validation_rows, args.results_dir / "results_patentsberta_tuning_validation.csv")

        best = max(candidates, key=lambda name: candidates[name][0])
        _, epochs, val_scores = candidates[best]
        print(f"{block} selected {best}; refitting for {epochs} epochs", flush=True)
        del x_train, x_val
        trainval = pd.concat([train, val])
        x_trainval, x_test, prep = design_matrices(trainval, test, vectors, claim_cols, FEATURES)
        model, scores, _ = train_network(x_trainval, trainval[list(TARGETS)].to_numpy(), x_test, None,
                                         device, False, fixed_epochs=epochs, **CONFIGS[best])
        thresholds = []
        for i, target in enumerate(TARGETS):
            row = measure(block, target, FEATURES, train, val, test, val_scores[:, i], scores[:, i],
                          candidate=best, epochs=epochs)
            test_rows.append(row)
            thresholds.append(row["macro_f1_threshold"])
        torch.save(model.cpu().state_dict(), model_dir / f"{block}.pt")
        joblib.dump(dict(preprocessing=prep, n_inputs=x_test.shape[1], config=CONFIGS[best], thresholds=thresholds),
                    model_dir / f"{block}_prep.joblib")
        write_results(test_rows, args.results_dir / "results_patentsberta_tuned.csv")

        previous = previous_neural_scores(x_test, block, args.model_root / "patentsberta_mlp")
        for i, target in enumerate(TARGETS):
            anchor = args.model_root / "patentsberta_logistic" / f"{block}_{target}_{FEATURES}.joblib"
            baseline = joblib.load(anchor)["model"].predict_proba(x_test)[:, 1]
            challengers = {head: scores[:, i] for head, scores in previous.items()}
            challengers["tuned"] = scores[:, i]
            for contrast in paired_deltas(test[target], baseline, challengers):
                comparison_rows.append(dict(block=block, target=target, **contrast))
            write_results(comparison_rows, args.results_dir / "results_patentsberta_paired_auc.csv")
        del x_trainval, x_test


if __name__ == "__main__":
    main()
