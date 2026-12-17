"""Fit and audit one patent classifier at a time across the Slurm workers."""

import joblib
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler

from patent_novelty.evaluation.common import SEED
from patent_novelty.models.patentsberta.mlp_configs import CONFIGS
from patent_novelty.models.patentsberta.evaluate_logistic import TARGETS, design_matrices, measure, write_results
from patent_novelty.models.patentsberta.train_mlp import BATCH_SIZE, MAX_EPOCHS, PATIENCE, create_network, probabilities
from patent_novelty.models.patentsberta.tune_mlp import paired_deltas

BLOCK_CONFIG = {"pre": "higher_dropout", "post": "slower"}
ARCHITECTURES = ("reference", "wide", "separate_branches")
EMBEDDING_SIZE = 768


class SeparateBranches(nn.Module):
    """Keep the first-claim, broad-text, and tabular inputs separate until fusion."""

    def __init__(self, n_inputs, dropout):
        super().__init__()
        tabular = n_inputs - 2 * EMBEDDING_SIZE
        if tabular <= 0:
            raise ValueError("Separate branches require two embedding vectors and tabular controls")
        self.first = nn.Sequential(nn.Linear(EMBEDDING_SIZE, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout))
        self.broad = nn.Sequential(nn.Linear(EMBEDDING_SIZE, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout))
        self.tabular = nn.Sequential(nn.Linear(tabular, 32), nn.ReLU())
        self.fusion = create_network(544, False, widths=(256, 64), dropout=dropout)

    def forward(self, x):
        first = self.first(x[:, :EMBEDDING_SIZE])
        broad = self.broad(x[:, -EMBEDDING_SIZE:])
        tabular = self.tabular(x[:, EMBEDDING_SIZE:-EMBEDDING_SIZE])
        return self.fusion(torch.cat((first, broad, tabular), dim=1))


def make_network(architecture, n_inputs, dropout):
    if architecture == "separate_branches":
        return SeparateBranches(n_inputs, dropout)
    widths = (512, 256, 128) if architecture == "wide" else (256, 64)
    return create_network(n_inputs, False, widths=widths, dropout=dropout)


def matrices(fit, hold, sources, claim_cols):
    parts = [
        design_matrices(fit.assign(vector_row=fit[column]), hold.assign(vector_row=hold[column]),
                        vectors, claim_cols, "controls_claims_embeddings" if i == 0 else "embeddings")
        for i, (vectors, column) in enumerate(sources)
    ]
    if len(parts) == 1:
        x_fit, x_hold, preprocess = parts[0]
        return x_fit, x_hold, [preprocess]
    return (np.concatenate([part[0] for part in parts], axis=1),
            np.concatenate([part[1] for part in parts], axis=1),
            [part[2] for part in parts])


def fit_network(x_fit, y_fit, x_eval, y_eval, device, architecture, config, *, fixed_epochs=None):
    rank, world = dist.get_rank(), dist.get_world_size()
    if BATCH_SIZE % world:
        raise ValueError("Global batch size must be divisible by the number of workers")
    torch.manual_seed(SEED)
    network = make_network(architecture, x_fit.shape[1], config["dropout"]).to(device)
    model = DistributedDataParallel(network, device_ids=[device.index] if device.type == "cuda" else None)
    torch.manual_seed(SEED + rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    x = torch.as_tensor(x_fit, device=device)
    y = torch.as_tensor(y_fit, dtype=torch.float32, device=device)
    x_holdout = torch.as_tensor(x_eval, device=device) if rank == 0 else None
    positives = y.sum(dim=0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(y) - positives) / positives)
    sampler = DistributedSampler(range(len(y)), num_replicas=world, rank=rank, seed=SEED)
    stop = torch.zeros((), device=device, dtype=torch.int64)
    best_auc, best_epoch, best_scores = -np.inf, 0, None
    train_auc = None
    if rank == 0 and fixed_epochs is None:
        sample = np.random.default_rng(SEED).choice(len(y_fit), size=min(8192, len(y_fit)), replace=False)
        x_sample = x[torch.as_tensor(sample, device=device)]
    for epoch in range(1, (fixed_epochs or MAX_EPOCHS) + 1):
        model.train()
        sampler.set_epoch(epoch)
        indices = torch.as_tensor(list(sampler), device=device)
        for batch in indices.split(BATCH_SIZE // world):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[batch])
            loss = loss_fn(logits, y[batch])
            loss.backward()
            optimizer.step()
        if fixed_epochs is None:
            if rank == 0:
                scores, _ = probabilities(network, x_holdout, False)
                auc = float(np.mean([roc_auc_score(y_eval[:, i], scores[:, i]) for i in range(len(TARGETS))]))
                print(f"  epoch {epoch:02d}: mean validation AUC {auc:.4f}", flush=True)
                if auc > best_auc:
                    best_auc, best_epoch, best_scores = auc, epoch, scores
                    sample_scores, _ = probabilities(network, x_sample, False)
                    train_auc = float(np.mean([
                        roc_auc_score(y_fit[sample, i], sample_scores[:, i])
                        for i in range(len(TARGETS))
                    ]))
                stop.fill_(epoch - best_epoch >= PATIENCE)
            dist.broadcast(stop, src=0)
            if stop.item():
                break
    if fixed_epochs is not None:
        scores = probabilities(network, x_holdout, False)[0] if rank == 0 else None
        return network, scores
    return best_epoch, best_auc, best_scores, train_auc


def run_experiment(sample, embeddings, claim_cols, output, device):
    rank = dist.get_rank()
    if rank == 0:
        (output / "models").mkdir(parents=True, exist_ok=True)
    rows, audit, paired = [], [], []
    for block in ("pre", "post"):
        cohort = sample.loc[sample.block.eq(block)]
        train, val, test = (cohort.loc[cohort.split.eq(split)] for split in ("train", "val", "test"))
        if (train.empty or val.empty or test.empty or train.filing_date.max() >= val.filing_date.min()
                or val.filing_date.max() >= test.filing_date.min()):
            raise ValueError(f"Nonempty chronological splits required for {block}")
        trainval = pd.concat([train, val])
        config = CONFIGS[BLOCK_CONFIG[block]]
        predictions = {}
        for feature, sources in embeddings.items():
            if rank == 0:
                print(f"{block} {feature}: {len(train):,}/{len(val):,}/{len(test):,} train/val/test", flush=True)
            x_fit, x_val, _ = matrices(train, val, sources, claim_cols)
            candidates = ARCHITECTURES if feature == "both_vectors" else ARCHITECTURES[:2]
            selected = torch.zeros(2, device=device, dtype=torch.int64)
            best = -np.inf
            for i, architecture in enumerate(candidates):
                if rank == 0:
                    count = sum(p.numel() for p in make_network(architecture, x_fit.shape[1],
                                                               config["dropout"]).parameters())
                    print(f"{architecture}: {x_fit.shape[1]} inputs, {count:,} parameters", flush=True)
                epochs, auc, scores, train_auc = fit_network(x_fit, train[list(TARGETS)].to_numpy(), x_val,
                                                             val[list(TARGETS)].to_numpy(), device,
                                                             architecture, config)
                if rank == 0:
                    audit.append(dict(block=block, features=feature, architecture=architecture, n_inputs=x_fit.shape[1],
                                      n_parameters=count, epochs=epochs, val_mean_auc=auc,
                                      train_sample_mean_auc=train_auc,
                                      **{f"val_{target}_auc": roc_auc_score(val[target], scores[:, j])
                                         for j, target in enumerate(TARGETS)}))
                    write_results(audit, output / "architecture_validation.csv")
                    if auc > best:
                        best, val_scores = auc, scores
                        selected[0], selected[1] = i, epochs
            dist.broadcast(selected, src=0)
            winner, epochs = candidates[selected[0].item()], selected[1].item()
            del x_fit, x_val
            x_full, x_test, preprocess = matrices(trainval, test, sources, claim_cols)
            network, scores = fit_network(x_full, trainval[list(TARGETS)].to_numpy(), x_test, None, device,
                                          winner, config, fixed_epochs=epochs)
            if rank == 0:
                for i, target in enumerate(TARGETS):
                    predictions[feature, target] = scores[:, i]
                    rows.append(measure(block, target, feature, train, val, test, val_scores[:, i], scores[:, i],
                                        architecture=winner, epochs=epochs))
                path = output / "models" / f"{block}_{feature}"
                torch.save(network.cpu().state_dict(), path.with_suffix(".pt"))
                joblib.dump(dict(architecture=winner, n_inputs=x_full.shape[1], config=config,
                                 preprocessing=preprocess, sources=[column for _, column in sources],
                                 thresholds=[row["macro_f1_threshold"] for row in rows[-2:]]),
                            path.with_suffix(".joblib"))
                write_results(rows, output / "test_results.csv")
            del network, x_full, x_test

        if rank == 0:
            for target in TARGETS:
                challengers = {name: predictions[name, target] for name in ("joint_full_text", "both_vectors")}
                for baseline in ("title_abstract", "first_independent_claim"):
                    for contrast in paired_deltas(test[target], predictions[baseline, target], challengers):
                        contrast["baseline_auc"] = contrast.pop("logistic_auc")
                        paired.append(dict(block=block, target=target, baseline=baseline, **contrast))
            write_results(paired, output / "paired_auc.csv")
        dist.barrier()
