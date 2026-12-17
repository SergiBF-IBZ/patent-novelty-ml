"""Train matched, forward-in-time Qwen classifiers with optional published claim passages."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from patent_novelty.evaluation.common import APPS, ROOT, SEED
from patent_novelty.features.claim_text import first_independent_claim
from patent_novelty.features.passage_text import CLAIM_SPLIT, terms
from patent_novelty.models.qwen3.prepare_inputs import inline_references

BASE_TOKENS = 768
MAX_TOKENS = 1536
RANK = 16


def prepare(sweep, output):
    apps = pd.read_parquet(APPS)
    apps = apps.loc[~apps.parse_flag.astype(bool)].copy()
    rank = pd.concat([
        pd.read_parquet(path, columns=["application_number", "fusion"]).assign(field=path.stem.rsplit("_", 1)[1])
        for path in sorted(sweep.glob("passage_queries_*.parquet"))
    ], ignore_index=True)
    for block, group in apps.groupby("block"):
        for split, future in (("train", "val"), ("val", "test")):
            cutoff = group.loc[group.split.eq(future), "filing_date"].min()
            remove = (apps.block.eq(block) & apps.split.eq(split)
                      & ~apps.first_action_date.lt(cutoff))
            print(f"{block} {split}: {int(remove.sum()):,} labels unavailable by {cutoff.date()}", flush=True)
            apps = apps.loc[~remove]
    apps = apps.merge(rank, on=["application_number", "field"], validate="one_to_one")
    text = []
    for year, group in apps.groupby("filing_year"):
        frame = pd.read_parquet(ROOT / f"data/text/text_{year}.parquet",
                                columns=["application_number", "title", "abstract", "claims"])
        text.append(frame.loc[frame.application_number.isin(group.application_number)])
    apps = apps.merge(pd.concat(text, ignore_index=True), on="application_number", validate="one_to_one")
    for column in ("title", "abstract", "claims"):
        apps[column] = apps[column].fillna("")
    refs = pd.concat([pd.read_parquet(path) for path in sorted(sweep.glob("reference_claims_[0-9]*.parquet"))])
    claims = {(row.source, str(row.document_id)): row.claim_text for row in refs.itertuples(index=False)}
    bank = pd.concat([
        pd.read_parquet(path).assign(field=path.stem.rsplit("_", 1)[1])
        for path in sorted(sweep.glob("passage_references_*.parquet"))
    ], ignore_index=True)
    if bank.duplicated(["field", "position"]).any():
        raise ValueError("Retrieval positions must be unique within each technology field")
    positions = {(row.field, row.position): ((row.source, str(row.document_id)), row.public_date)
                 for row in bank.itertuples(index=False)}
    by_id = {}
    for key, date in positions.values():
        if key in claims:
            by_id.setdefault(key[1], {})[key] = date

    @lru_cache(maxsize=40_000)
    def passages(key):
        raw = claims[key]
        pieces = [part.strip() for part in CLAIM_SPLIT.split(raw) if len(part.strip()) >= 25]
        return [(piece, terms(piece)) for piece in pieces or [raw]]

    records = []
    for row in apps.itertuples(index=False):
        claim = first_independent_claim(row.claims) or row.claims[:3600]
        elements = [tokens for item in CLAIM_SPLIT.split(claim) if (tokens := terms(item))]
        selected = {}
        for identifier in inline_references(" ".join((row.title, row.abstract, row.claims))):
            for key, date in by_id.get(identifier, {}).items():
                if pd.notna(date) and date < row.filing_date:
                    selected[key] = True
        for position in row.fusion:
            key, date = positions[row.field, int(position)]
            if key in claims and pd.notna(date) and date < row.filing_date:
                selected.setdefault(key, False)
        snippets = []
        for key, explicit in sorted(selected.items(), key=lambda item: not item[1])[:4]:
            matched = sorted(passages(key), key=lambda item: max(
                (len(tokens & item[1]) / len(tokens) for tokens in elements), default=0
            ), reverse=True)
            passage = " ".join(text for text, _ in matched[:3])[:1300]
            snippets.append(f"US {key[1]} published claim excerpts: {passage}")
        records.append(dict(application_number=row.application_number, block=row.block, split=row.split,
                            y102=row.y102, y103=row.y103, title=row.title, abstract=row.abstract,
                            claim=claim, extra_claims=row.claims[:3000], passages=snippets,
                            reference_count=len(snippets)))
    frame = pd.DataFrame(records)
    print(frame.groupby(["block", "split"]).reference_count.agg(["size", "mean", "min"]), flush=True)
    frame.to_parquet(output / "inputs.part", index=False)
    (output / "inputs.part").replace(output / "inputs.parquet")


def encode(tokenizer, row, mode):
    def tokens(text, limit):
        return tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=limit)

    example = (tokens("Title: " + row.title, 80)
               + tokens("\nAbstract: " + row.abstract, 145)
               + tokens("\nFirst independent claim: " + row.claim, 390)
               + tokens("\nAdditional claim text: " + row.extra_claims, 140))[:BASE_TOKENS]
    if mode == "passages" and len(row.passages):
        for snippet in row.passages:
            example += tokens("\n" + snippet, 185)
    return example[:MAX_TOKENS - 1] + [tokenizer.eos_token_id]


def train(args):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.down = nn.Linear(base.in_features, RANK, bias=False)
            self.up = nn.Linear(RANK, base.out_features, bias=False)
            self.dropout = nn.Dropout(0.05)
            nn.init.zeros_(self.up.weight)

        def forward(self, x):
            return self.base(x) + self.up(self.down(self.dropout(x))) * (32 / RANK)

    class Classifier(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.head = nn.Linear(backbone.config.hidden_size, 2)

        def forward(self, ids, mask):
            hidden = self.backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            length = mask.sum(1) - 1
            return self.head(hidden[torch.arange(len(ids), device=ids.device), length].float())

    run = args.output / f"{args.block}-{args.mode}"
    run.mkdir(exist_ok=True)

    def status(stage, **fields):
        value = dict(stage=stage, block=args.block, mode=args.mode, **fields)
        (run / "status.tmp").write_text(json.dumps(value))
        (run / "status.tmp").replace(run / "status.json")

    status("tokenizing")
    hf_options = dict(local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **hf_options)
    frame = pd.read_parquet(args.output / "inputs.parquet").query("block == @args.block").reset_index(drop=True)
    ids = [encode(tokenizer, row, args.mode) for row in frame.itertuples(index=False)]
    labels = frame[["y102", "y103"]].to_numpy(dtype=np.float32)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(indices):
        width = math.ceil(max(len(ids[i]) for i in indices) / 8) * 8
        batch = np.full((len(indices), width), pad_id, dtype=np.int64)
        mask = np.zeros_like(batch)
        for j, i in enumerate(indices):
            batch[j, :len(ids[i])] = ids[i]
            mask[j, :len(ids[i])] = 1
        return torch.from_numpy(batch), torch.from_numpy(mask), torch.from_numpy(labels[indices])

    def loader(split, shuffle=False):
        subset = np.flatnonzero(frame.split.eq(split))
        return DataLoader(subset, batch_size=args.batch, collate_fn=collate, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(SEED))

    status("loading weights")
    backbone = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                         attn_implementation="sdpa", **hf_options)
    backbone.requires_grad_(False)
    for layer in backbone.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = Classifier(backbone).cuda()
    learnable = dict((name, param) for name, param in model.named_parameters() if param.requires_grad)
    optimizer = torch.optim.AdamW(learnable.values(), lr=2e-4, weight_decay=0.01)
    training = loader("train", True)
    train_counts = frame.split.value_counts().to_dict()
    max_steps = args.epochs * math.ceil(len(training) / args.accumulate)
    warmup = max(1, int(0.05 * max_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup)
        * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, step - warmup) / max(1, max_steps - warmup))))
    )

    @torch.inference_mode()
    def predict(split):
        model.eval()
        scores = []
        for ids_batch, attention, _ in loader(split):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(ids_batch.cuda(), attention.cuda())
            scores.append(result.float().sigmoid().cpu().numpy())
        result = frame.loc[frame.split.eq(split), ["application_number", "y102", "y103"]].copy()
        result[["p102", "p103"]] = np.concatenate(scores)
        return result

    best = -np.inf
    best_epoch = 0
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for index, (ids_batch, attention, y) in enumerate(training):
            accumulation = min(args.accumulate, len(training) - (index // args.accumulate) * args.accumulate)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids_batch.cuda(), attention.cuda())
                loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), y.cuda())
            (loss / accumulation).backward()
            if (index + 1) % args.accumulate == 0 or index + 1 == len(training):
                torch.nn.utils.clip_grad_norm_(learnable.values(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step % 10 == 0:
                    status("training", step=step, steps=max_steps, epoch=epoch, loss=float(loss.detach()),
                           counts=train_counts, best_epoch=best_epoch)
        status("validating", step=step, steps=max_steps, epoch=epoch, counts=train_counts)
        val = predict("val")
        aucs = [roc_auc_score(val["y" + name], val["p" + name]) for name in ("102", "103")]
        print(f"Epoch {epoch} validation AUC {aucs}", flush=True)
        if np.mean(aucs) > best:
            best, best_epoch = np.mean(aucs), epoch
            torch.save({name: param.detach().cpu() for name, param in learnable.items()}, run / "best.pt")
            val.to_parquet(run / "val.parquet", index=False)
    state = torch.load(run / "best.pt", weights_only=True)
    with torch.no_grad():
        for name, param in learnable.items():
            param.copy_(state[name])
    status("testing", step=step, steps=max_steps, epoch=best_epoch, counts=train_counts)
    predict("test").to_parquet(run / "test.parquet", index=False)
    status("complete", step=step, steps=max_steps, epoch=best_epoch, counts=train_counts)


def report(output, baseline):
    from sklearn.metrics import f1_score, roc_auc_score
    from patent_novelty.models.qwen3.evaluate_predictions import threshold, paired_interval

    base = pd.read_parquet(baseline)[["application_number", "p102", "p103"]]
    metrics = []
    for block in ("pre", "post"):
        for split in ("val", "test"):
            names = ("claims", "passages")
            frames = [pd.read_parquet(output / f"{block}-{mode}" / f"{split}.parquet")
                      for mode in names]
            data = frames[0].merge(frames[1], on=["application_number", "y102", "y103"],
                                   suffixes=("_claims", "_passages"), validate="one_to_one")
            data = data.merge(base.add_suffix("_baseline").rename(
                columns={"application_number_baseline": "application_number"}), on="application_number",
                validate="one_to_one")
            if split == "val":
                val = data
                continue
            for section in ("102", "103"):
                label = "y" + section
                row = {"block": block, "target": section, "n": len(data)}
                for mode in (*names, "baseline"):
                    score = f"p{section}_{mode}"
                    cut = threshold(val[label], val[score].to_numpy())
                    row["auc_" + mode] = roc_auc_score(data[label], data[score])
                    row["macro_f1_" + mode] = f1_score(data[label], data[score] >= cut, average="macro")
                row["delta_auc_passages"] = row["auc_passages"] - row["auc_claims"]
                row["delta_auc_ci_low"], row["delta_auc_ci_high"] = paired_interval(
                    data[label], data[f"p{section}_passages"].to_numpy(), data[f"p{section}_claims"].to_numpy()
                )
                metrics.append(row)
    result = pd.DataFrame(metrics)
    result.to_csv(output / "metrics.part", index=False)
    (output / "metrics.part").replace(output / "metrics.csv")
    print(result.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "report"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweep", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--block", choices=["pre", "post"])
    parser.add_argument("--mode", choices=["claims", "passages"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args.sweep, args.output)
    elif args.stage == "train":
        train(args)
    else:
        report(args.output, args.baseline)


if __name__ == "__main__":
    main()
