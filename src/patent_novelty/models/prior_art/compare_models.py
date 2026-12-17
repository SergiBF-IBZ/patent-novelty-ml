"""Screen filing-time prior-art features and models, then refit validation finalists."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from patent_novelty.evaluation.common import BINARY, CATEGORICAL, SEED, load_table, macro_f1, make_model, make_preprocessor, tune_macro_f1_threshold
from patent_novelty.models.prior_art.corpus_similarity_logistic import FIELDS, TARGETS

BLOCKS = ("pre", "post")
REFERENCE_MLP = {"pre": "13_residual_fusion", "post": "02_dropout_070"}


@dataclass(frozen=True)
class Option:
    family: str
    features: str
    size: int = 0
    context: str = ""
    fusion: str = ""


FAST = {
    "linear_baseline": Option("linear", "base"),
    "linear_hupd_two": Option("linear", "hupd_two"),
    "linear_expanded_two": Option("linear", "expanded_two"),
    "xgb_baseline": Option("xgb", "base", 4),
    "xgb_hupd_two": Option("xgb", "hupd_two", 4),
    "xgb_expanded_two": Option("xgb", "expanded_two", 4),
    "xgb_expanded_two_deep": Option("xgb", "expanded_two", 7),
    "hist_hupd_two": Option("hist", "hupd_two", 15),
    "hist_expanded_two": Option("hist", "expanded_two", 15),
    "mlp_claims_baseline": Option("mlp", "base"),
    "mlp_claims_hupd_two": Option("mlp", "hupd_two"),
    "mlp_claims_expanded_two": Option("mlp", "expanded_two"),
}
RICH = {
    "linear_hupd_profile": Option("linear", "hupd"),
    "linear_expanded_profile": Option("linear", "expanded"),
    "linear_title_and_claim": Option("linear", "claims"),
    "linear_time_windows": Option("linear", "windows"),
    "linear_added_pool": Option("linear", "added"),
    "linear_all_scores": Option("linear", "all"),
    "xgb_hupd_profile": Option("xgb", "hupd", 4),
    "xgb_expanded_profile": Option("xgb", "expanded", 4),
    "xgb_added_pool": Option("xgb", "added", 4),
    "xgb_title_and_claim": Option("xgb", "claims", 4),
    "xgb_time_windows": Option("xgb", "windows", 4),
    "xgb_neighborhood_structure": Option("xgb", "structure", 4),
    "xgb_all_scores_shallow": Option("xgb", "all", 3),
    "xgb_all_scores": Option("xgb", "all", 4),
    "xgb_all_scores_deep": Option("xgb", "all", 7),
    "hist_all_scores": Option("hist", "all", 31),
    "mlp_claims_expanded_profile": Option("mlp", "expanded"),
    "mlp_claims_full_profile": Option("mlp", "all"),
    "context_no_prior_art": Option("context", "base"),
    "context_hupd_centroid": Option("context", "base", context="hupd", fusion="concat"),
    "context_expanded_centroid": Option("context", "base", context="expanded", fusion="concat"),
    "context_added_centroid": Option("context", "base", context="added", fusion="concat"),
    "context_claim_centroid": Option("context", "base", context="claim", fusion="concat"),
    "context_expanded_interactions": Option("context", "expanded", context="expanded", fusion="interaction"),
    "context_two_centroids_attention": Option("context", "claims", context="both", fusion="attention"),
    "context_four_centroids_attention": Option("context", "all", context="all", fusion="attention"),
}
OPTIONS = {**FAST, **RICH}
CENTROID_GROUPS = {
    "hupd": ("title_hupd",), "expanded": ("title_expanded",), "added": ("title_added",),
    "claim": ("claim_expanded",), "both": ("title_expanded", "claim_expanded"),
    "all": ("title_hupd", "title_expanded", "title_added", "claim_expanded"),
}


def columns(frame, claims, feature_set):
    base = {"base": [], "hupd_two": ["hupd__max_sim", "hupd__top10_sim"],
            "expanded_two": ["expanded__max_sim", "expanded__top10_sim"]}
    if feature_set in base:
        return [*claims, *base[feature_set]]
    prefixes = {
        "hupd": ("title_hupd__",),
        "expanded": ("title_expanded__",),
        "added": ("title_expanded__", "title_added__"),
        "claims": ("title_expanded__", "claim_expanded__"),
        "windows": ("title_expanded__", "title_recent__", "title_long__"),
        "structure": ("title_expanded__", "claim_expanded__"),
        "all": ("title_", "claim_expanded__"),
    }
    additional = [name for name in frame.columns if name.startswith(prefixes[feature_set])]
    if feature_set == "structure":
        additional = [name for name in additional if name.endswith((
            "coherence20", "share", "years", "gap_1_10", "gap_10_100", "above_080", "above_090"))]
    if not additional:
        raise ValueError(f"Missing feature set {feature_set}")
    return [*claims, *additional]


def data(args, rich, neural):
    apps, groups = load_table(["claims_basic"], all_rows=False)
    for name in ("hupd", "expanded"):
        extra = pd.read_parquet(args.banks / f"prior_art_{name}.parquet")
        app_cols = {key: f"{name}__{key}" for key in extra if key != "application_number"}
        apps = apps.merge(extra.rename(columns=app_cols), on="application_number", validate="one_to_one")
    if rich:
        features = []
        for field in FIELDS:
            extra = pd.read_parquet(args.output / field / "features.parquet")
            extra["centroid_row"] = np.arange(len(extra))
            features.append(extra)
        neighborhoods = pd.concat(features, ignore_index=True)
        if set(neighborhoods.application_number) != set(apps.application_number):
            raise ValueError("The neighborhood and labeled application cohorts differ")
        apps = apps.merge(neighborhoods, on="application_number", validate="one_to_one")
    encoded = None
    if neural:
        from patent_novelty.models.patentsberta.claims_pipeline import load_encoded_claims

        apps, first, broad = load_encoded_claims(apps, args.claims, 4)
        encoded = (first, broad)
    return apps, groups["claims_basic"], encoded


def split(apps, block):
    group = apps.loc[apps.block.eq(block)]
    parts = tuple(group.loc[group.split.eq(key)] for key in ("train", "val", "test"))
    for a, b in zip(parts, parts[1:]):
        if a.filing_date.max() >= b.filing_date.min():
            raise ValueError(f"Non-chronological split for {block}")
    return parts


def tabular(fit, hold, cols, target, option, fixed):
    features = CATEGORICAL + BINARY + cols
    balanced = compute_sample_weight("balanced", fit[target])
    if option.family == "linear":
        model = make_model(cols, 0.1).fit(fit[features], fit[target])
        return model.predict_proba(hold[features])[:, 1], 0.1
    prep = make_preprocessor(cols)
    train = prep.fit_transform(fit[features])
    test = prep.transform(hold[features])
    if option.family == "hist":
        from sklearn.ensemble import HistGradientBoostingClassifier
        from scipy.sparse import issparse

        if issparse(train):
            train, test = train.toarray(), test.toarray()
        estimator = HistGradientBoostingClassifier(max_iter=int(fixed or 140), max_leaf_nodes=option.size,
                                                   learning_rate=0.07, min_samples_leaf=100,
                                                   l2_regularization=1, early_stopping=False, random_state=SEED)
        estimator.fit(train, fit[target], sample_weight=balanced)
        return estimator.predict_proba(test)[:, 1], int(fixed or 140)
    from xgboost import XGBClassifier

    estimator = XGBClassifier(
        n_estimators=int(fixed or 500), max_depth=option.size, min_child_weight=20,
        learning_rate=0.045, subsample=0.85, colsample_bytree=0.85, reg_lambda=3,
        tree_method="hist", device="cuda", eval_metric="auc", n_jobs=4, random_state=SEED,
        early_stopping_rounds=None if fixed else 25,
    )
    validation = [] if fixed else [(test, hold[target])]
    estimator.fit(train, fit[target], sample_weight=balanced, eval_set=validation, verbose=False)
    steps = int(fixed or estimator.best_iteration + 1)
    return estimator.predict_proba(test)[:, 1], steps


def context_network(tabular_size, count, fusion, torch):
    nn = torch.nn

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.query = nn.ModuleList([
                nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.35))
                for _ in range(2)
            ])
            self.tabular = nn.Sequential(nn.Linear(tabular_size, 48), nn.GELU())
            if count:
                self.context = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU())
                self.context_type = nn.Parameter(torch.zeros(count, 128))
                if fusion == "attention":
                    self.attention = nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True)
            joined = 304 + (128 if count else 0) + (256 if fusion == "interaction" else 0)
            self.head = nn.Sequential(nn.Linear(joined, 256), nn.GELU(), nn.Dropout(0.35),
                                      nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 2))

        def forward(self, x, neighbors):
            first = self.query[0](x[:, :768])
            broad = self.query[1](x[:, -768:])
            summary = [first, broad, self.tabular(x[:, 768:-768])]
            if count:
                context = self.context(neighbors) + self.context_type
                if fusion == "attention":
                    pooled = self.attention(first[:, None], context, context, need_weights=False)[0][:, 0]
                else:
                    pooled = context.mean(dim=1)
                summary.append(pooled)
                if fusion == "interaction":
                    summary.extend(((first - pooled).abs(), first * pooled))
            return self.head(torch.cat(summary, dim=1))

    return Network()


@lru_cache(maxsize=14)
def centroid_file(output, field, view):
    return np.load(output / field / f"{view}.npy", mmap_mode="r")


def context_data(frame, output, context):
    views = CENTROID_GROUPS.get(context, ())
    result = np.empty((len(frame), len(views), 768), dtype=np.float32)
    if not views:
        return result
    field = frame.field.to_numpy()
    for key in FIELDS:
        mask = field == key
        indexes = frame.loc[mask, "centroid_row"].to_numpy()
        for i, view in enumerate(views):
            result[mask, i, :] = centroid_file(output, key, view)[indexes]
    return result


def fit_context(x_fit, y_fit, x_hold, y_hold, context_fit, context_hold, option, fixed, *, seed=SEED):
    import torch

    torch.manual_seed(seed)
    model = context_network(x_fit.shape[1] - 1536, context_fit.shape[1], option.fusion, torch).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.025)
    x, y, val, cf, ch = [torch.as_tensor(a, dtype=torch.float32, device="cuda")
                        for a in (x_fit, y_fit, x_hold, context_fit, context_hold)]
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=(len(y) - y.sum(0)) / y.sum(0))
    best, best_epoch, best_score = -np.inf, 0, None
    for epoch in range(1, int(fixed or 20) + 1):
        model.train()
        for batch in torch.randperm(len(x), device="cuda").split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss(model(x[batch], cf[batch]), y[batch]).backward()
            optimizer.step()
        if fixed and epoch < fixed:
            continue
        model.eval()
        with torch.inference_mode():
            predictions = torch.cat([model(a, b).sigmoid()
                                     for a, b in zip(val.split(4096), ch.split(4096))]).cpu().numpy()
        if fixed:
            return predictions, int(fixed)
        score = roc_auc_score(y_hold, predictions, average="macro")
        if score > best:
            best, best_epoch, best_score = score, epoch, predictions
        if epoch - best_epoch >= 4:
            break
    return best_score, best_epoch


def fit_candidate(fit, hold, block, numeric, encoded, output, option, fixed=None):
    if option.family not in ("mlp", "context"):
        pairs = [tabular(fit, hold, numeric, target, option, fixed[i] if fixed else None)
                 for i, target in enumerate(TARGETS)]
        return np.column_stack([prediction for prediction, _ in pairs]), [step for _, step in pairs]
    import torch
    from patent_novelty.models.patentsberta.train_claims_mlp import matrices

    x_fit, x_hold, _ = matrices(fit, hold, encoded, numeric)
    y_fit, y_hold = fit[list(TARGETS)].to_numpy(), hold[list(TARGETS)].to_numpy()
    if option.family == "mlp":
        from patent_novelty.models.patentsberta.select_claims_mlp import fit_neural
        from patent_novelty.models.patentsberta.mlp_architectures import EXPERIMENTS

        steps, predictions = fit_neural(x_fit, y_fit, x_hold, y_hold, block, EXPERIMENTS[REFERENCE_MLP[block]],
                                        torch.device("cuda"), int(fixed[0]) if fixed else None)
        return predictions, steps * 2
    cf = context_data(fit, output, option.context)
    ch = context_data(hold, output, option.context)
    predictions, step = fit_context(x_fit, y_fit, x_hold, y_hold, cf, ch, option, fixed[0] if fixed else None)
    return predictions, [step] * 2


def write(rows, path):
    tmp = path.with_suffix(".part")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)


def screen(args):
    fast = args.stage in ("fast", "fast-neural")
    is_neural = args.stage in ("fast-neural", "rich-neural")
    names = [name for name, option in (FAST if fast else RICH).items()
             if (option.family in ("mlp", "context")) == is_neural]
    lane = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    lanes = args.lanes
    block = BLOCKS[lane // lanes]
    candidates = names[lane % lanes::lanes]
    apps, claims, encoded = data(args, not fast, is_neural)
    fit, val, _ = split(apps, block)
    rows = []
    for name in candidates:
        option = OPTIONS[name]
        print(f"{block} {name}: {option}", flush=True)
        numeric = columns(apps, claims, option.features)
        try:
            scores, steps = fit_candidate(fit, val, block, numeric, encoded, args.output, option)
        except (ImportError, RuntimeError, ValueError) as error:
            print(f"{name} failed: {error}", flush=True)
            rows.append(dict(block=block, name=name, family=option.family, error=str(error)))
        else:
            for i, target in enumerate(TARGETS):
                threshold, f1 = tune_macro_f1_threshold(val[target], scores[:, i])
                rows.append(dict(block=block, name=name, family=option.family, target=target, steps=steps[i],
                                 val_auc=roc_auc_score(val[target], scores[:, i]), val_macro_f1=f1,
                                 threshold=threshold, error=""))
            print(pd.DataFrame(rows[-2:]).to_string(index=False), flush=True)
        write(rows, args.output / f"screen_{args.stage}_{lane}.csv")


def finalists(args):
    report = pd.concat([pd.read_csv(path) for path in sorted(args.output.glob("screen_*.csv"))],
                       ignore_index=True)
    report = report.dropna(subset=["val_auc"])
    neural = args.stage == "final-neural"
    lane = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    block = BLOCKS[lane]
    families = ("mlp", "context") if neural else ("linear", "xgb", "hist")
    selected = report.loc[report.block.eq(block) & report.family.isin(families)]
    means = selected.groupby(["family", "name"]).val_auc.mean()
    finalists = list(means.groupby("family").idxmax().map(lambda pair: pair[1]))
    controls = ["mlp_claims_baseline", "context_no_prior_art", "mlp_claims_hupd_two", "mlp_claims_expanded_two"] if neural else [
        "linear_baseline", "xgb_baseline", "xgb_hupd_two", "xgb_expanded_two", "hist_hupd_two"]
    available = set(selected.name)
    chosen = list(dict.fromkeys([name for name in controls if name in available] + finalists))
    for target in TARGETS:
        per_target = selected.loc[selected.target.eq(target)]
        if not per_target.empty:
            chosen.append(per_target.loc[per_target.val_auc.idxmax(), "name"])
    chosen = list(dict.fromkeys(chosen))
    print(f"{block} validation-selected refits: {chosen}", flush=True)
    apps, claims, encoded = data(args, True, neural)
    fit, val, test = split(apps, block)
    training = pd.concat([fit, val])
    rows = []
    predictions = test[["application_number", *TARGETS]].copy()
    for name in chosen:
        option = OPTIONS[name]
        val_rows = selected.loc[selected.name.eq(name)].set_index("target")
        steps = [val_rows.at[target, "steps"] for target in TARGETS]
        numeric = columns(apps, claims, option.features)
        print(f"Refitting {block} {name} for {steps}", flush=True)
        score, _ = fit_candidate(training, test, block, numeric, encoded, args.output, option, steps)
        for i, target in enumerate(TARGETS):
            validation = val_rows.loc[target]
            rows.append(dict(block=block, name=name, family=option.family, target=target, steps=steps[i],
                             n_train=len(fit), n_val=len(val), n_test=len(test),
                             val_auc=validation.val_auc, val_macro_f1=validation.val_macro_f1,
                             test_auc=roc_auc_score(test[target], score[:, i]),
                             test_macro_f1=macro_f1(test[target], score[:, i] >= validation.threshold)))
            predictions[f"{name}__{target}"] = score[:, i]
        write(rows, args.output / f"{args.stage}_{block}.csv")
    predictions.to_parquet(args.output / f"predictions_{args.stage}_{block}.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fast", "fast-neural", "rich", "rich-neural", "final", "final-neural"))
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--banks", required=True, type=Path)
    parser.add_argument("--claims", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.stage.startswith("final"):
        finalists(args)
    else:
        screen(args)


if __name__ == "__main__":
    main()
