"""Train two-head and joint-outcome MLPs on frozen PatentSBERTa features."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn

from patent_novelty.evaluation.common import ROOT, RESULTS, SEED
from patent_novelty.models.patentsberta.evaluate_logistic import FEATURE_SETS, TARGETS, design_matrices, load_cohorts, measure, split_block, write_results

BATCH_SIZE = 1024
MAX_EPOCHS = 30
PATIENCE = 4
LR = 1e-3
WEIGHT_DECAY = 1e-3


def choose_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def create_network(n_inputs, joint, widths=None, dropout=0.2):
    if widths is None:
        widths = (256, 64) if n_inputs >= 768 else (64,)
    # Keep the Sequential layout: existing checkpoints use its numeric layer keys.
    layers = []
    for width in widths:
        layers.append(nn.Linear(n_inputs, width))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        n_inputs = width
    output_size = 4 if joint else 2
    layers.append(nn.Linear(n_inputs, output_size))
    return nn.Sequential(*layers)


def joint_labels(labels):
    """Encode (y102, y103): neither=0, only 103=1, only 102=2, both=3."""
    return 2 * labels[:, 0] + labels[:, 1]


def probabilities(model, features, joint):
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in features.split(4096)])
        if joint:
            states = logits.softmax(dim=1)
            margins = torch.stack((states[:, 2] + states[:, 3], states[:, 1] + states[:, 3]), dim=1)
            return margins.cpu().numpy(), states.cpu().numpy()
        return logits.sigmoid().cpu().numpy(), None


def train_epoch(model, optimizer, loss_fn, features, labels):
    """One shuffled epoch: forward pass, loss, backward pass, optimizer update.

    Keep the original device-side permutation and batch size. Replacing this
    with a DataLoader would change the random-number sequence and training.
    """
    model.train()
    batches = torch.randperm(len(features), device=features.device).split(BATCH_SIZE)
    for indices in batches:
        optimizer.zero_grad(set_to_none=True)
        logits = model(features[indices])
        loss = loss_fn(logits, labels[indices])
        loss.backward()
        optimizer.step()


def train_network(x_fit, y_fit, x_eval, y_eval, device, joint, fixed_epochs=None, *,
                  widths=None, dropout=0.2, weight_decay=WEIGHT_DECAY, monitor_train=False,
                  learning_rate=LR, seed=SEED):
    """Select epochs on validation, or refit for a fixed number of epochs.

    Returns (best_epoch, validation_scores) during selection, and
    (model, probabilities, joint_probabilities) during the final refit.
    """
    # 1. Initialize the same network and optimizer from the same seed.
    torch.manual_seed(seed)
    model = create_network(x_fit.shape[1], joint, widths, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # 2. Move inputs to the device without changing their feature dtype.
    x = torch.as_tensor(x_fit, device=device)
    y = torch.as_tensor(y_fit, dtype=torch.float32, device=device)
    x_holdout = torch.as_tensor(x_eval, device=device)
    if monitor_train:
        sample = np.random.default_rng(SEED).choice(len(x_fit), min(8192, len(x_fit)), replace=False)
        x_sample = x[torch.as_tensor(sample, device=device)]
    # 3. Choose the original joint or class-weighted binary loss.
    if joint:
        y = joint_labels(y).long()
        loss_fn = nn.CrossEntropyLoss()
    else:
        positives = y.sum(dim=0)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(y) - positives) / positives)
    best_auc = -np.inf
    best_epoch = 0
    # 4. Train, then use validation AUC for epoch selection (never test AUC).
    for epoch in range(1, (fixed_epochs or MAX_EPOCHS) + 1):
        train_epoch(model, optimizer, loss_fn, x, y)
        if fixed_epochs is None:
            scores, _ = probabilities(model, x_holdout, joint)
            mean_auc = np.mean([roc_auc_score(y_eval[:, i], scores[:, i]) for i in range(len(TARGETS))])
            metrics = f"validation mean AUC {mean_auc:.4f}"
            if monitor_train:
                train_scores, _ = probabilities(model, x_sample, joint)
                train_auc = np.mean([
                    roc_auc_score(y_fit[sample, i], train_scores[:, i]) for i in range(len(TARGETS))
                ])
                metrics += f", training mean AUC {train_auc:.4f}"
            print(f"  epoch {epoch:02d}, {metrics}", flush=True)
            if mean_auc > best_auc:
                best_auc, best_epoch = mean_auc, epoch
                best_scores = scores
            if epoch - best_epoch >= PATIENCE:
                break
    if fixed_epochs is not None:
        scores, states = probabilities(model, x_holdout, joint)
        return model, scores, states
    return best_epoch, best_scores


def run(output, model_dir, device, experiments):
    apps, vectors, claim_cols = load_cohorts()
    rows = []
    cooccurrence = []
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}", flush=True)
    for block in ("pre", "post"):
        train, val, test = split_block(apps, block)
        trainval = pd.concat([train, val])
        for features, joint in experiments:
            head = "joint_softmax" if joint else "two_sigmoids"
            print(f"{block} {features}, {head}", flush=True)
            x_train, x_val, _ = design_matrices(train, val, vectors, claim_cols, features)
            epoch, val_scores = train_network(
                x_train, train[list(TARGETS)].to_numpy(), x_val, val[list(TARGETS)].to_numpy(), device, joint,
            )
            del x_train, x_val
            print(f"  refitting for {epoch} epochs", flush=True)
            x_trainval, x_test, prep = design_matrices(trainval, test, vectors, claim_cols, features)
            model, test_scores, test_states = train_network(
                x_trainval, trainval[list(TARGETS)].to_numpy(), x_test, None, device, joint, fixed_epochs=epoch,
            )
            joint_metrics = {}
            if joint:
                labels = joint_labels(test[list(TARGETS)].to_numpy(dtype=int))
                joint_metrics["test_joint_macro_f1"] = f1_score(
                    labels, test_states.argmax(axis=1), average="macro", labels=[0, 1, 2, 3], zero_division=0,
                )
                fields = test["field"].to_numpy()
                for field in sorted(set(fields)):
                    mask = fields == field
                    cooccurrence.append(dict(block=block, field=field, n=int(mask.sum()),
                                             observed_both=(labels[mask] == 3).mean(),
                                             predicted_both=test_states[mask, 3].mean()))
            for i, target in enumerate(TARGETS):
                rows.append(measure(block, target, features, train, val, test, val_scores[:, i], test_scores[:, i],
                                    head=head, epochs=epoch, **joint_metrics))
            joblib.dump(dict(preprocessing=prep, n_inputs=x_test.shape[1], joint=joint,
                             thresholds=[row["macro_f1_threshold"] for row in rows[-2:]]),
                        model_dir / f"{block}_{features}_{head}_prep.joblib")
            torch.save(model.cpu().state_dict(), model_dir / f"{block}_{features}_{head}.pt")
            write_results(rows, output)
            if cooccurrence:
                write_results(cooccurrence, output.with_name(f"{output.stem}_cooccurrence.csv"))
            del x_trainval, x_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    heads = parser.add_mutually_exclusive_group()
    heads.add_argument("--joint", action="store_true", help="also fit a four-outcome softmax model")
    heads.add_argument("--joint-only", action="store_true", help="fit only the four-outcome softmax model")
    parser.add_argument("--output", type=Path, default=RESULTS / "results_patentsberta_mlp.csv")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "data" / "models" / "patentsberta_mlp")
    args = parser.parse_args()
    experiments = [] if args.joint_only else [(features, False) for features in ("controls_claims", *FEATURE_SETS)]
    if args.joint or args.joint_only:
        experiments.append(("controls_claims_embeddings", True))
    run(args.output, args.model_dir, choose_device(args.device), experiments)


if __name__ == "__main__":
    main()
