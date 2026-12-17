"""Encode patent embeddings in restartable shards and train neural classifiers with DDP."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from filelock import FileLock

from patent_novelty.evaluation.common import ROOT
from patent_novelty.features.claim_text import first_independent_claim
from patent_novelty.features.claim_text import encode, joint_text, load_encoder
from patent_novelty.models.patentsberta.evaluate_logistic import load_cohorts
from patent_novelty.models.patentsberta.train_mlp import choose_device
from patent_novelty.models.patentsberta.train_claims_mlp import run_experiment

CHUNK_ROWS = 512


def store_views(path, frame, tokenizer, model, device, window, batch_size):
    if path.is_file():
        with np.load(path, allow_pickle=False) as existing:
            if not np.array_equal(existing["ids"], frame.application_number.to_numpy(dtype=str)):
                raise ValueError(f"Input IDs changed for existing shard {path}")
        return
    if frame.empty:
        return
    first, _ = encode(frame.first_claim, device, batch_size, window, tokenizer, model)
    joint, _ = encode(joint_text(frame, tokenizer), device, batch_size, window, tokenizer, model)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, ids=frame.application_number.to_numpy(dtype=str), first=first, joint=joint)
    temporary.replace(path)


def encode_shard(apps, target, rank, device, window, batch_size, workers):
    apps = apps.loc[apps.application_number.astype(int).mod(workers).eq(rank)]
    tokenizer, model = load_encoder(device)
    target.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target / f"rank-{rank}.lock"), timeout=0):
        for year, eligible in apps.groupby("filing_year"):
            text = pd.read_parquet(ROOT / "data" / "text" / f"text_{year}.parquet",
                                   columns=["application_number", "title", "abstract", "claims"])
            text["application_number"] = text.application_number.astype(str).str.zfill(8)
            text = text.loc[text.application_number.isin(eligible.application_number)].sort_values("application_number")
            text["first_claim"] = text.claims.map(first_independent_claim)
            usable = text.loc[text.first_claim.notna()]
            print(f"{year} rank {rank}: {len(usable):,}/{len(eligible):,} eligible filings parsed", flush=True)
            for offset in range(0, len(usable), CHUNK_ROWS):
                path = target / f"rank-{rank}-{year}-{offset:07d}.npz"
                if (offset // CHUNK_ROWS) % 25 == 0:
                    print(f"{year} rank {rank}: {offset:,}/{len(usable):,} documents", flush=True)
                store_views(path, usable.iloc[offset:offset + CHUNK_ROWS], tokenizer, model,
                            device, window, batch_size)
        ready = target / f"rank-{rank}.complete"
        ready.touch()


def load_encoded_claims(apps, target, workers):
    for rank in range(workers):
        if not (target / f"rank-{rank}.complete").is_file():
            raise RuntimeError(f"Encoder rank {rank} has not finished")
    indexes, first_parts, joint_parts = [], [], []
    eligible = pd.Index(apps.application_number)
    for path in sorted(target.glob("rank-*-*-*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            ids = archive["ids"]
            keep = pd.Index(ids).isin(eligible)
            if keep.any():
                indexes.append(ids[keep])
                first_parts.append(archive["first"][keep])
                joint_parts.append(archive["joint"][keep])
    ids = np.concatenate(indexes)
    sample = apps.merge(pd.DataFrame({"application_number": ids, "claim_row": np.arange(len(ids))}),
                        on="application_number", validate="one_to_one")
    return sample, (np.concatenate(first_parts), "claim_row"), (np.concatenate(joint_parts), "claim_row")


def train_all(apps, base, claim_cols, target, device, workers):
    sample, first, joint = load_encoded_claims(apps, target, workers)
    if dist.get_rank() == 0:
        print(pd.concat({"eligible": apps.groupby(["block", "split"]).size(),
                         "matched": sample.groupby(["block", "split"]).size()}, axis=1).to_string(), flush=True)
    run_experiment(sample, {"title_abstract": ((base, "vector_row"),),
                            "first_independent_claim": (first,),
                            "joint_full_text": (joint,),
                            "both_vectors": (first, joint)}, claim_cols, target / "neural", device)


def select_window(output):
    candidates = []
    for window in (256, 512):
        path = output / f"pilot-{window}"
        scores = pd.read_csv(path / "results_joint_patent_text.csv")
        score = scores.loc[scores.features.eq("joint_full_text") & scores.model.eq("neural")]
        if len(score) != 4 or not score.val_auc.notna().all():
            raise ValueError(f"Incomplete pilot scores for {window}-token windows")
        if set(zip(score.block, score.target)) != {("pre", "y102"), ("pre", "y103"),
                                                   ("post", "y102"), ("post", "y103")}:
            raise ValueError(f"Invalid pilot cohorts or targets for {window}-token windows")
        seconds = json.loads((path / "encoding_time.json").read_text())["seconds"]
        mean_auc = float(score.val_auc.mean())
        print(f"Pilot {window}: mean validation AUC {mean_auc:.6f}, {seconds:.1f} seconds", flush=True)
        candidates.append((mean_auc, -seconds, window))
    return max(candidates)[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "train"))
    parser.add_argument("--window", choices=("256", "512", "auto"), required=True)
    parser.add_argument("--rank", type=int, help="encoding shard index")
    parser.add_argument("--workers", type=int, choices=(2, 4), default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "runs" / "scitas_claims")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.stage == "encode" and (args.rank is None or not 0 <= args.rank < args.workers):
        parser.error("encoding requires --rank within the worker count")
    window = select_window(args.output_dir) if args.window == "auto" else int(args.window)
    output = args.output_dir / f"full-{window}-{args.workers}gpu"
    device = choose_device("cuda")
    if args.stage == "encode":
        apps, _, _ = load_cohorts()
        encode_shard(apps, output, args.rank, device, window, args.batch_size, args.workers)
    else:
        local_rank = int(os.environ["LOCAL_RANK"])
        if int(os.environ["WORLD_SIZE"]) != args.workers or torch.cuda.device_count() != args.workers:
            raise RuntimeError(
                f"Expected {args.workers} ranks and visible GPUs, found "
                f"WORLD_SIZE={os.environ['WORLD_SIZE']}, CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')}, "
                f"device_count={torch.cuda.device_count()}"
            )
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group("nccl", device_id=device)
        try:
            check = torch.ones((), device=device, dtype=torch.int32)
            dist.all_reduce(check)
            if check.item() != args.workers:
                raise RuntimeError("GPU collective returned an unexpected worker count")
            if dist.get_rank() == 0:
                print(f"NCCL collective passed on {args.workers} visible GPUs", flush=True)
            apps, base, cols = load_cohorts()
            train_all(apps, base, cols, output, device, args.workers)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
