"""Build richer, filing-time-safe features from full-cohort patent retrieval."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from patent_novelty.evaluation.common import ROOT
from patent_novelty.models.prior_art.corpus_similarity_logistic import FIELDS, date_codes, search

K = 100
VIEWS = ("title_hupd", "title_expanded", "title_added", "claim_expanded",
         "title_recent", "title_long")
CENTROIDS = VIEWS[:4]


def claim_vectors(queries, titles, folder):
    lookup = pd.Index(queries.application_number)
    matched = np.zeros(len(queries), dtype=bool)
    output = np.array(titles[queries.vector_row.to_numpy()])
    for path in sorted(folder.glob("rank-*-*-*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            rows = lookup.get_indexer(shard["ids"])
            keep = rows >= 0
            if keep.any():
                output[rows[keep]] = shard["first"][keep]
                matched[rows[keep]] = True
    if not matched.any():
        raise ValueError("No claim embeddings matched the query cohort")
    return output, matched


def summarize(scores, ranks, candidates, vectors, queries, name, dest, usable):
    finite = np.isfinite(scores)
    safe_scores = np.where(finite, scores, 0)
    row_counts = finite.sum(axis=1)
    source = candidates.source.to_numpy()
    publication = date_codes(candidates.public_date)
    ranks_safe = np.maximum(ranks, 0)
    age = date_codes(queries.filing_date)[:, None] - publication[ranks_safe]
    result = {}
    for k in (1, 5, 10, 25, 50, 100):
        count = finite[:, :k].sum(axis=1)
        mean = safe_scores[:, :k].sum(axis=1) / np.maximum(count, 1)
        result[f"mean{k}"] = np.where(count >= k, mean, np.nan)
    result["gap_1_10"] = np.where(row_counts >= 10, scores[:, 0] - scores[:, 9], np.nan)
    result["gap_10_100"] = np.where(row_counts >= 100, scores[:, 9] - scores[:, 99], np.nan)
    result["top10_age_years"] = np.where(row_counts >= 10, age[:, :10].mean(axis=1) / 365.25, np.nan)
    result["nearest_age_years"] = np.where(row_counts > 0, age[:, 0] / 365.25, np.nan)
    result["above_080"] = (safe_scores >= 0.80).sum(axis=1)
    result["above_090"] = (safe_scores >= 0.90).sum(axis=1)
    for value in ("grant", "pregrant"):
        result[f"{value}_share"] = ((source[ranks_safe] == value) & finite).sum(axis=1) / np.maximum(row_counts, 1)
    if name in CENTROIDS:
        centroid = np.lib.format.open_memmap(dest / f"{name}.npy", mode="w+", dtype=np.float16,
                                             shape=(len(queries), vectors.shape[1]))
        coherence = np.empty(len(queries), dtype=np.float32)
        for start in range(0, len(queries), 512):
            sl = slice(start, start + 512)
            valid = finite[sl, :20]
            idx = ranks_safe[sl, :20]
            values = np.asarray(vectors[idx], dtype=np.float32)
            values *= valid[..., None]
            average = values.sum(axis=1) / np.maximum(valid.sum(axis=1, keepdims=True), 1)
            coherence[sl] = np.linalg.norm(average, axis=1)
            centroid[sl] = average
        centroid.flush()
        result["coherence20"] = coherence
    return {f"{name}__{column}": np.where(usable & (row_counts > 0), value, np.nan).astype(np.float32)
            for column, value in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", choices=FIELDS, required=True)
    parser.add_argument("--banks", required=True, type=Path)
    parser.add_argument("--claims", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--old-comparators", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    dest = args.output / args.field
    dest.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data"
    title_ids = pd.read_parquet(data / "vectors/patentsberta_ids.parquet", columns=["application_number"])
    titles = np.load(data / "vectors/patentsberta.npy", mmap_mode="r")
    queries = pd.read_parquet(data / "processed/applications.parquet",
                              columns=["application_number", "filing_date", "field", "parse_flag"])
    queries = queries.loc[queries.field.eq(args.field) & ~queries.parse_flag.astype(bool)]
    queries = queries.sort_values(["filing_date", "application_number"]).reset_index(drop=True)
    queries["vector_row"] = pd.Index(title_ids.application_number).get_indexer(queries.application_number)
    if (queries.vector_row < 0).any():
        raise ValueError("Missing title-and-abstract query embeddings")
    candidates = pd.read_parquet(args.banks / f"{args.field}.parquet")
    vectors = np.load(args.banks / f"{args.field}.npy", mmap_mode="r")
    features = {"application_number": queries.application_number}
    title_available = np.any(titles[queries.vector_row.to_numpy()] != 0, axis=1)
    audits = pd.read_parquet(args.banks / "audit_queries.parquet")
    mask = queries.application_number.isin(audits.application_number).to_numpy()
    audit = queries.loc[mask, ["application_number"]].copy()

    def save_views(views, available):
        for name, (scores, ranks) in views.items():
            features.update(summarize(scores, ranks, candidates, vectors, queries, name, dest, available))
            audit[name] = [row[row >= 0].tolist() for row in ranks[mask]]
            print(f"{args.field} {name}: {len(queries):,} queries summarized", flush=True)

    if args.old_comparators:
        old_bank = candidates.loc[candidates.source.eq("hupd")]
        with torch.inference_mode():
            claim, matched = claim_vectors(queries, titles, args.claims)
            found = search(torch, queries.assign(vector_row=np.arange(len(queries))), claim,
                           old_bank, vectors, K)
            save_views({"claim_hupd": found["hupd"]}, matched & np.any(claim != 0, axis=1))
            del found, claim
            for name, years in (("hupd_recent", 5), ("hupd_long", 60)):
                found = search(torch, queries, titles, old_bank, vectors, K,
                               window=pd.DateOffset(years=years))
                save_views({name: found["hupd"]}, title_available)
                del found
        path = dest / "old_comparators.part"
        pd.DataFrame(features).to_parquet(path, index=False)
        path.replace(dest / "old_comparators.parquet")
        return
    with torch.inference_mode():
        print("Title and abstract, 15-year window", flush=True)
        found = search(torch, queries, titles, candidates, vectors, K, include_added=True)
        save_views({f"title_{name}": values for name, values in found.items()}, title_available)
        del found
        print("First independent claim, 15-year window", flush=True)
        claim, matched = claim_vectors(queries, titles, args.claims)
        local = queries.assign(vector_row=np.arange(len(queries)))
        found = search(torch, local, claim, candidates, vectors, K)
        save_views({"claim_expanded": found["expanded"]}, matched & np.any(claim != 0, axis=1))
        del claim, found
        for name, years in (("title_recent", 5), ("title_long", 60)):
            print(f"Title and abstract, {years}-year window", flush=True)
            found = search(torch, queries, titles, candidates, vectors, K,
                           window=pd.DateOffset(years=years))
            save_views({name: found["expanded"]}, title_available)
            del found
    for name, frame in (("features", pd.DataFrame(features)), ("audit", audit)):
        temporary = dest / f"{name}.part"
        frame.to_parquet(temporary, index=False)
        temporary.replace(dest / f"{name}.parquet")
    print(f"{args.field}: verified {len(queries):,} output rows and {len(features) - 1} feature columns", flush=True)


if __name__ == "__main__":
    main()
