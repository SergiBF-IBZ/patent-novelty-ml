"""Issue #9: compute exact closest-document and crowding scores."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SCORE_COLUMNS = ["max_sim", "top10_sim"]
NEIGHBORS = 10


def top_scores(queries, references, lower, upper, reference_batch):
    """Return top cosine similarities among references in each query's index interval."""
    device = queries.device
    best = torch.full((len(queries), NEIGHBORS), -torch.inf, device=device)
    first, last = int(lower.min()), int(upper.max())
    if first >= last:
        return best
    lower = torch.as_tensor(lower, device=device)
    upper = torch.as_tensor(upper, device=device)
    lower_max, upper_min = int(lower.max()), int(upper.min())
    for start in range(first, last, reference_batch):
        stop = min(start + reference_batch, last)
        similarities = queries @ references[start:stop].T
        if start < lower_max or stop > upper_min:
            indices = torch.arange(start, stop, device=device)
            outside = (indices < lower[:, None]) | (indices >= upper[:, None])
            similarities.masked_fill_(outside, -torch.inf)
        local = similarities.topk(min(NEIGHBORS, stop - start), dim=1, sorted=False).values
        best = torch.cat((best, local), dim=1).topk(NEIGHBORS, dim=1, sorted=False).values
    return best


def score_block(applications, vector_dir, stem, device, query_batch, reference_batch):
    ids = pd.read_parquet(vector_dir / f"{stem}_ids.parquet")
    vectors = np.load(vector_dir / f"{stem}.npy", mmap_mode="r")
    if not ids["application_number"].is_unique or len(ids) != len(vectors):
        raise ValueError(f"Expected one unique application ID per vector in {stem}")
    ids["vector_row"] = np.arange(len(ids))
    queries = applications.merge(
        ids[["application_number", "vector_row"]], how="left", on="application_number",
        validate="one_to_one",
    )
    if queries["vector_row"].isna().any():
        raise ValueError(f"Missing query application IDs in {stem}")
    queries["vector_row"] = queries["vector_row"].astype(int)
    query_ids = ids.iloc[queries["vector_row"].to_numpy()]
    for column in ("filing_date", "field"):
        if not np.array_equal(query_ids[column].to_numpy(), queries[column].to_numpy()):
            raise ValueError(f"Query {column} differs from the vector ID file for {stem}")

    scores = []
    for field, field_queries in queries.groupby("field", sort=True):
        started = perf_counter()
        pool = ids.loc[ids["field"].eq(field)].sort_values("filing_date", kind="stable")
        pool_vectors = np.array(vectors[pool["vector_row"].to_numpy()], dtype=np.float32, copy=True)
        squared_norms = np.einsum("ij,ij->i", pool_vectors, pool_vectors)
        valid = squared_norms > 0
        if not np.isfinite(squared_norms).all() or not np.allclose(squared_norms[valid], 1, atol=1e-4):
            raise ValueError(f"Non-finite or non-unit vectors in {stem} for {field}")
        references = torch.from_numpy(pool_vectors[valid]).to(device)
        dates = pool.loc[valid, "filing_date"].to_numpy()
        field_queries = field_queries.sort_values("filing_date", kind="stable")
        query_dates = field_queries["filing_date"]
        lower = np.searchsorted(dates, (query_dates - pd.DateOffset(years=15)).to_numpy())
        # The left insertion point excludes the application and all same-day filings.
        upper = np.searchsorted(dates, query_dates.to_numpy(), side="left")
        query_rows = field_queries["vector_row"].to_numpy()
        features = np.full((len(field_queries), 2), np.nan, dtype=np.float32)
        for start in range(0, len(field_queries), query_batch):
            batch = slice(start, start + query_batch)
            query_vectors = np.array(vectors[query_rows[batch]], dtype=np.float32, copy=True)
            top = top_scores(
                torch.from_numpy(query_vectors).to(device), references,
                lower[batch], upper[batch], reference_batch,
            ).cpu().numpy()
            has_query = np.any(query_vectors != 0, axis=1)
            closest = top.max(axis=1)
            complete = has_query & np.isfinite(top).all(axis=1)
            features[batch, 0] = np.where(has_query & np.isfinite(closest), closest, np.nan)
            features[batch, 1] = np.where(complete, top.mean(axis=1), np.nan)

        result = pd.DataFrame(np.clip(features, -1, 1), columns=SCORE_COLUMNS)
        result.insert(0, "application_number", field_queries["application_number"].to_numpy())
        scores.append(result)
        print(
            f"{stem} {field}: {len(result):,} queries, "
            f"median {np.median(upper - lower):,.0f} eligible earlier documents, "
            f"{perf_counter() - started:.1f}s", flush=True,
        )
    return pd.concat(scores, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=("tfidf_svd", "patentsberta"), default="tfidf_svd")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit-per-block", type=int, help="deterministic pilot query count per block")
    args = parser.parse_args()
    if args.limit_per_block is not None and (args.limit_per_block <= 0 or args.output is None):
        parser.error("a pilot requires a positive limit and a separate --output path")
    torch.set_num_threads(4)
    data = ROOT / "data"
    apps = pd.read_parquet(
        data / "processed/applications.parquet",
        columns=["application_number", "filing_date", "field", "block"],
    )
    scores = []
    with torch.inference_mode():
        for block in ("pre", "post"):
            cohort = apps.loc[apps["block"].eq(block)]
            if args.limit_per_block is not None:
                cohort = cohort.sample(n=args.limit_per_block, random_state=0)
            stem = f"tfidf_svd_{block}" if args.representation == "tfidf_svd" else "patentsberta"
            scores.append(score_block(cohort, data / "vectors", stem, args.device, 512, 32768))
    result = pd.concat(scores, ignore_index=True)
    if not result["application_number"].is_unique:
        raise ValueError("Expected unique application IDs in the score output")
    output = args.output or data / "features" / f"{args.representation}_distance.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        result.to_parquet(staged, index=False)
        staged.replace(output)
    print(f"Saved {len(result):,} applications to {output}", flush=True)


if __name__ == "__main__":
    main()
