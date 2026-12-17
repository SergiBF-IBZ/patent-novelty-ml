"""Predeclared model comparisons for the frozen PatentSBERTa claim embeddings."""

import torch
from torch import nn

from patent_novelty.models.patentsberta.train_claims_mlp import EMBEDDING_SIZE, make_network

# Each challenger changes one main choice relative to the reference where possible.
EXPERIMENTS = {
    "00_reference": {},
    "01_dropout_030": {"dropout": 0.30},
    "02_dropout_070": {"dropout": 0.70},
    "03_decay_0003": {"weight_decay": 0.003},
    "04_decay_010": {"weight_decay": 0.10},
    "05_half_lr": {"lr_multiplier": 0.5},
    "06_double_lr": {"lr_multiplier": 2.0},
    "07_batch_256": {"batch": 256},
    "08_batch_2048": {"batch": 2048},
    "09_cosine_warmup": {"schedule": True},
    "10_gelu": {"arch": "gelu"},
    "11_compact_branches": {"arch": "compact"},
    "12_wide_branches": {"arch": "wide"},
    "13_residual_fusion": {"arch": "residual"},
    "14_target_heads": {"arch": "heads"},
    "15_gated_views": {"arch": "gated"},
    "16_view_interactions": {"arch": "interactions"},
    "17_three_text_views": {"arch": "three"},
    "18_trees_controls": {"tree": "controls"},
    "19_trees_pca": {"tree": "pca"},
    "20_trees_selected_coordinates": {"tree": "selected"},
}


class Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.update = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.ReLU(),
                                    nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x):
        return x + self.update(x)


class AlternativeBranches(nn.Module):
    def __init__(self, arch, n_inputs, dropout):
        super().__init__()
        self.arch = arch
        self.views = 3 if arch == "three" else 2
        self.tabular_end = n_inputs - (self.views - 1) * EMBEDDING_SIZE
        width = {"compact": 128, "wide": 384}.get(arch, 256)
        trunk, neck = {"compact": (128, 32), "wide": (512, 128)}.get(arch, (256, 64))
        self.text = nn.ModuleList(
            nn.Sequential(nn.Linear(EMBEDDING_SIZE, width), nn.LayerNorm(width), nn.ReLU(), nn.Dropout(dropout))
            for _ in range(self.views)
        )
        self.tabular = nn.Sequential(nn.Linear(self.tabular_end - EMBEDDING_SIZE, 32), nn.ReLU())
        joined = self.views * width + 32
        if arch == "gated":
            self.gate = nn.Linear(joined, 2)
        if arch == "interactions":
            joined += 2 * width
        layers = [nn.Linear(joined, trunk), nn.ReLU(), nn.Dropout(dropout)]
        if arch == "residual":
            layers.extend(Residual(trunk, dropout) for _ in range(2))
        layers.extend((nn.Linear(trunk, neck), nn.ReLU(), nn.Dropout(dropout)))
        self.trunk = nn.Sequential(*layers)
        if arch == "heads":
            self.heads = nn.ModuleList(
                nn.Sequential(nn.Linear(neck, 32), nn.ReLU(), nn.Linear(32, 1)) for _ in range(2)
            )
        else:
            self.output = nn.Linear(neck, 2)

    def forward(self, x):
        vectors = (x[:, :EMBEDDING_SIZE], *x[:, self.tabular_end:].split(EMBEDDING_SIZE, dim=1))
        views = [branch(values) for branch, values in zip(self.text, vectors)]
        controls = self.tabular(x[:, EMBEDDING_SIZE:self.tabular_end])
        if self.arch == "gated":
            weight = self.gate(torch.cat((*views, controls), dim=1)).softmax(dim=1)
            views = [values * (2 * weight[:, i:i + 1]) for i, values in enumerate(views)]
        if self.arch == "interactions":
            left, right = views
            views.extend(((left - right).abs(), left * right))
        fused = self.trunk(torch.cat((*views, controls), dim=1))
        if self.arch == "heads":
            return torch.cat([head(fused) for head in self.heads], dim=1)
        return self.output(fused)


def replace_relu(module):
    for name, layer in module.named_children():
        if isinstance(layer, nn.ReLU):
            setattr(module, name, nn.GELU())
        else:
            replace_relu(layer)


def create(arch, n_inputs, dropout):
    if arch in ("reference", "gelu"):
        network = make_network("separate_branches", n_inputs, dropout)
        if arch == "gelu":
            replace_relu(network)
        return network
    return AlternativeBranches(arch, n_inputs, dropout)
