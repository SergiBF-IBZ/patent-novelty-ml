"""Compare a PatentSBERTa vector for the title, abstract and full claims section."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer

from build_text_vectors import MODEL, REVISION
from evaluate import RESULTS, ROOT, SEED
from evaluate_mlp_forward_cv import CONFIGS
from evaluate_patentsberta import TARGETS, design_matrices, load_cohorts, logistic, measure, write_results
from evaluate_patentsberta_mlp import choose_device, train_network
from tune_patentsberta_mlp import paired_deltas

VECTORS = ROOT / "data" / "vectors"
SAMPLE_COUNTS = {"train": 2000, "val": 750, "test": 1250}
ENCODER_WINDOW = 256
NN_CONFIG = {"pre": "higher_dropout", "post": "slower"}


def prepare(apps):
    previous = VECTORS / "first_claim_pilot"
    ids = pd.read_parquet(previous / "patentsberta_ids.parquet")
    indexed = apps.merge(ids[["application_number"]].assign(claim_row=np.arange(len(ids))),
                         on="application_number", validate="one_to_one")
    selected = pd.concat([
        split.sample(n=min(SAMPLE_COUNTS[name], len(split)), random_state=SEED)
        for (_, name), split in indexed.groupby(["block", "split"])
    ]).sort_values("application_number").reset_index(drop=True)
    text_frames = []
    for year in sorted(selected.filing_year.unique()):
        source = ROOT / "data" / "text" / f"text_{year}.parquet"
        text = pd.read_parquet(source, columns=["application_number", "title", "abstract", "claims"])
        text["application_number"] = text.application_number.astype(str).str.zfill(8)
        text_frames.append(text.loc[text.application_number.isin(selected.application_number)])
    sample = selected.merge(pd.concat(text_frames), on="application_number", how="left", validate="one_to_one")
    if sample.claims.fillna("").str.strip().eq("").any():
        raise ValueError("A sampled application lacks a claims section")
    return sample


def load_encoder(device):
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    local = os.environ.get("PATENT_MODEL_DIR")
    source = local or MODEL
    options = {"local_files_only": True} if local else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModel.from_pretrained(source, dtype=dtype, **options).to(device).eval()
    return tokenizer, model


def joint_text(sample, tokenizer):
    separator = f" {tokenizer.sep_token} "
    text = sample.title.fillna("").str.cat(sample.abstract.fillna(""), sep=separator)
    return text.str.cat(sample.claims, sep=separator)


def encode(texts, device, batch_size, window, tokenizer, model):
    if window > tokenizer.model_max_length:
        raise ValueError("Requested window exceeds the model's supported input length")
    capacity = window - tokenizer.num_special_tokens_to_add(pair=False)
    tokens = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    limits = [(len(row) + capacity - 1) // capacity for row in tokens]
    chunks = [
        (i, [tokenizer.cls_token_id, *row[offset:offset + capacity], tokenizer.sep_token_id])
        for i, row in enumerate(tokens)
        for offset in range(0, len(row), capacity)
    ]
    chunks.sort(key=lambda chunk: len(chunk[1]))
    print(f"Encoding {len(chunks):,} chunks from {len(texts):,} patents, "
          f"median {np.median(limits):.0f} chunks per patent", flush=True)
    partial_sums = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    started = perf_counter()
    reported = started
    with torch.inference_mode():
        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset:offset + batch_size]
            inputs = tokenizer.pad({"input_ids": [row for _, row in batch]}, return_tensors="pt").to(device)
            cls = model(**inputs).last_hidden_state[:, 0].float()
            vectors = torch.nn.functional.normalize(cls).cpu().numpy()
            np.add.at(partial_sums, [index for index, _ in batch], vectors)
            completed = offset + len(batch)
            now = perf_counter()
            if now - reported >= 10 or completed == len(chunks):
                print(f"Encoded {completed:,} / {len(chunks):,} chunks "
                      f"({completed / (now - started):.1f} chunks/s)", flush=True)
                reported = now
    norms = np.linalg.norm(partial_sums, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid pooled embedding")
    return partial_sums / norms, limits


def evaluate(sample, embeddings, claim_cols, device, *, output=RESULTS, blocks=("pre", "post"),
             save_models=False, neural_only=False):
    rows, paired = [], []
    model_dir = output / "models"
    if save_models:
        model_dir.mkdir(parents=True, exist_ok=True)
    for block in blocks:
        cohort = sample.loc[sample.block.eq(block)]
        train, val, test = (cohort.loc[cohort.split.eq(split)] for split in ("train", "val", "test"))
        trainval = pd.concat([train, val])
        predictions = {}
        for feature, sources in embeddings.items():
            print(f"{block} {feature}: fitting {len(train):,} training filings", flush=True)
            def matrices(fit, hold):
                parts = [
                    design_matrices(fit.assign(vector_row=fit[id_column]),
                                    hold.assign(vector_row=hold[id_column]), vectors, claim_cols,
                                    "controls_claims_embeddings" if i == 0 else "embeddings")
                    for i, (vectors, id_column) in enumerate(sources)
                ]
                if len(parts) == 1:
                    x, y, preprocess = parts[0]
                    return x, y, [preprocess]
                return (np.concatenate([part[0] for part in parts], axis=1),
                        np.concatenate([part[1] for part in parts], axis=1),
                        [part[2] for part in parts])

            x_fit, x_val, _ = matrices(train, val)
            x_full, x_test, preprocess = matrices(trainval, test)
            for target in (() if neural_only else TARGETS):
                scores_by_c = []
                for C in (0.001, 0.01, 0.1):
                    pred = logistic(C).fit(x_fit, train[target]).predict_proba(x_val)[:, 1]
                    scores_by_c.append((roc_auc_score(val[target], pred), C, pred))
                _, C, val_scores = max(scores_by_c, key=lambda item: item[0])
                model = logistic(C).fit(x_full, trainval[target])
                scores = model.predict_proba(x_test)[:, 1]
                predictions["logistic", feature, target] = scores
                rows.append(measure(block, target, feature, train, val, test, val_scores, scores,
                                    model="logistic", C=C))
                if save_models:
                    joblib.dump({"model": model, "preprocessing": preprocess,
                                 "threshold": rows[-1]["macro_f1_threshold"]},
                                model_dir / f"{feature}_{target}_logistic.joblib")
            write_results(rows, output / "results_joint_patent_text.csv")
            config = CONFIGS[NN_CONFIG[block]]
            epochs, val_scores = train_network(x_fit, train[list(TARGETS)].to_numpy(), x_val,
                                               val[list(TARGETS)].to_numpy(), device, False, **config)
            model, scores, _ = train_network(x_full, trainval[list(TARGETS)].to_numpy(), x_test, None, device, False,
                                         fixed_epochs=epochs, **config)
            for i, target in enumerate(TARGETS):
                predictions["neural", feature, target] = scores[:, i]
                rows.append(measure(block, target, feature, train, val, test, val_scores[:, i], scores[:, i],
                                    model="neural", epochs=epochs))
            if save_models:
                torch.save(model.cpu().state_dict(), model_dir / f"{feature}_neural.pt")
                joblib.dump({"preprocessing": preprocess, "n_inputs": x_full.shape[1], "config": config,
                             "thresholds": [row["macro_f1_threshold"] for row in rows[-2:]]},
                            model_dir / f"{feature}_neural_prep.joblib")
            write_results(rows, output / "results_joint_patent_text.csv")

        for model in (("neural",) if neural_only else ("logistic", "neural")):
            for target in TARGETS:
                challengers = {
                    name: predictions[model, name, target] for name in ("joint_full_text", "both_vectors")
                    if name in embeddings
                }
                for baseline in ("title_abstract", "first_independent_claim"):
                    reference = predictions[model, baseline, target]
                    for contrast in paired_deltas(test[target], reference, challengers):
                        contrast["baseline_auc"] = contrast.pop("logistic_auc")
                        paired.append(dict(block=block, target=target, model=model, baseline=baseline, **contrast))
        write_results(paired, output / "results_joint_patent_text_paired_auc.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--window", type=int, choices=(256, 512), default=ENCODER_WINDOW)
    parser.add_argument("--output-dir", type=Path, help="save embeddings and reports in this run directory")
    parser.add_argument("--neural-only", action="store_true", help="skip logistic regression")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    device = choose_device(args.device)
    apps, base, claim_cols = load_cohorts()
    sample = prepare(apps)
    sample["joint_row"] = np.arange(len(sample))
    output = args.output_dir or VECTORS / (
        "joint_patent_text_pilot" if args.window == ENCODER_WINDOW else f"joint_patent_text_pilot_{args.window}"
    )
    output.mkdir(parents=True, exist_ok=True)
    vector_path = output / "patentsberta.npy"
    index_path = output / "patentsberta_ids.parquet"
    with FileLock(str(output / ".lock"), timeout=0):
        if not vector_path.is_file() or not index_path.is_file():
            tokenizer, model = load_encoder(device)
            started = perf_counter()
            vectors, chunks = encode(joint_text(sample, tokenizer), device, args.batch_size, args.window, tokenizer, model)
            elapsed = perf_counter() - started
            np.save(output / "vectors.tmp.npy", vectors)
            sample[["application_number", "filing_date", "field"]].assign(chunks=chunks).to_parquet(
                output / "ids.tmp.parquet", index=False
            )
            (output / "vectors.tmp.npy").replace(vector_path)
            (output / "ids.tmp.parquet").replace(index_path)
            (output / "encoding_time.json").write_text(json.dumps({"seconds": elapsed, "chunks": sum(chunks)}))
    ids = pd.read_parquet(index_path)
    if not ids.application_number.equals(sample.application_number):
        raise ValueError("Joint embedding IDs differ from the sample")
    joint = np.load(vector_path, mmap_mode="r")
    if joint.shape != (len(sample), 768):
        raise ValueError("Joint embedding shape differs from the sample")
    print(f"Verified {len(sample):,} joint embeddings from {ids.chunks.sum():,} chunks", flush=True)
    first_claim = np.load(VECTORS / "first_claim_pilot" / "patentsberta.npy", mmap_mode="r")
    report = RESULTS if args.output_dir is None and args.window == ENCODER_WINDOW else output
    evaluate(sample, {"title_abstract": ((base, "vector_row"),),
                      "first_independent_claim": ((first_claim, "claim_row"),),
                      "joint_full_text": ((joint, "joint_row"),)}, claim_cols, device, output=report,
             neural_only=args.neural_only)


if __name__ == "__main__":
    main()
