"""Build a separate, time-filterable corpus of historical U.S. grant texts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from patent_novelty.features.embeddings import FIELDS, ROOT, build_patentsberta

CHUNK_ROWS = 250_000
FIRST_FILING_YEAR = 1990
LAST_FILING_YEAR = 2005
PUBLIC_CUTOFF = "2017-01-01"
SNAPSHOT = "patentsview_2024-12-31_grants"


def read_matching(path, columns, predicate):
    chunks = pd.read_csv(
        path, sep="\t", usecols=columns, dtype=str, chunksize=CHUNK_ROWS,
        keep_default_na=False,
    )
    return pd.concat([chunk.loc[predicate(chunk)] for chunk in chunks], ignore_index=True)


def prepare(data, archives, output, count):
    raw = data / "raw"
    indexed = pd.read_parquet(
        data / "vectors/patentsberta_ids.parquet", columns=["application_number"]
    ).application_number.astype(str).str.zfill(8)
    metadata = pd.read_feather(
        raw / "hupd_metadata_2022-02-22.feather",
        columns=["application_number", "patent_number"],
    )
    known_grants = metadata.loc[
        metadata.application_number.astype(str).str.zfill(8).isin(indexed), "patent_number"
    ].astype(str).str.extract(r"^(?:US)?([0-9]+)(?:B[0-9])?$", expand=False).str.lstrip("0")

    apps = read_matching(
        raw / "g_application.tsv.zip",
        ["application_id", "patent_id", "filing_date"],
        lambda rows: (
            rows.filing_date.ge(f"{FIRST_FILING_YEAR}-01-01")
            & rows.filing_date.lt(f"{LAST_FILING_YEAR + 1}-01-01")
            & rows.application_id.str.fullmatch(r"\d{8}")
            & ~rows.application_id.isin(indexed)
            & ~rows.patent_id.isin(known_grants.dropna())
        ),
    ).rename(columns={"application_id": "application_number"})
    ipc_columns = ["patent_id", "ipc_sequence", "section", "ipc_class", "subclass"]
    ipc = read_matching(
        raw / "g_ipc_at_issue.tsv.zip", ipc_columns,
        lambda rows: rows.patent_id.isin(apps.patent_id) & rows.ipc_sequence.eq("0"),
    )
    ipc["field"] = ipc.section + ipc.ipc_class.str.zfill(2) + ipc.subclass
    ipc = ipc.loc[ipc.field.isin(FIELDS), ["patent_id", "field"]].drop_duplicates()
    if ipc.patent_id.duplicated().any():
        print("Dropping grants with conflicting primary fields.", flush=True)
        ipc = ipc.loc[~ipc.patent_id.duplicated(keep=False)]
    apps = apps.drop_duplicates()
    apps = apps.loc[~apps.patent_id.duplicated(keep=False)].merge(
        ipc, on="patent_id", validate="one_to_one"
    )
    print(f"{len(apps):,} new applications in the selected years and fields", flush=True)

    grants = read_matching(
        archives / "g_patent.tsv.zip", ["patent_id", "patent_type", "patent_title", "patent_date"],
        lambda rows: (
            rows.patent_id.isin(apps.patent_id)
            & rows.patent_type.eq("utility")
            & rows.patent_date.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
            & rows.patent_date.lt(PUBLIC_CUTOFF)
            & rows.patent_title.str.strip().ne("")
        ),
    ).rename(columns={"patent_title": "title", "patent_date": "public_date"})
    docs = apps.merge(grants.drop(columns="patent_type"), on="patent_id", validate="one_to_one")
    docs = docs.loc[docs.public_date.ge(docs.filing_date)]
    docs = docs.sort_values(["public_date", "patent_id"]).drop_duplicates("application_number")

    abstract_path = archives / "g_patent_abstract.tsv.zip"
    header = pd.read_csv(abstract_path, sep="\t", nrows=0).columns
    abstract_column = "patent_abstract" if "patent_abstract" in header else "abstract"
    abstracts = read_matching(
        abstract_path, ["patent_id", abstract_column],
        lambda rows: rows.patent_id.isin(docs.patent_id) & rows[abstract_column].str.strip().ne(""),
    ).rename(columns={abstract_column: "abstract"}).drop_duplicates()
    docs = docs.merge(abstracts, on="patent_id", validate="one_to_one")
    if len(docs) < count:
        raise ValueError(f"Only {len(docs):,} complete grants available for a {count:,}-document corpus")
    docs["filing_year"] = docs.filing_date.str[:4].astype(int)
    docs = docs.sort_values("patent_id").sample(frac=1, random_state=0)
    # Take one random grant from each year/field in each round until the budget is filled.
    rank = docs.groupby(["filing_year", "field"]).cumcount()
    docs = docs.assign(rank=rank).sort_values("rank", kind="stable").head(count).drop(columns="rank")
    docs["document_id"] = "US" + docs.patent_id
    docs["source"] = SNAPSHOT
    docs = docs.sort_values(["public_date", "document_id"]).reset_index(drop=True)
    print(docs.groupby("field").size().to_string(), flush=True)
    temp = output / "documents.parquet.part"
    docs.to_parquet(temp, index=False)
    temp.replace(output / "documents.parquet")
    print(f"Saved {len(docs):,} grants to {output}", flush=True)


def encode(data, output, batch_size):
    corpus = pd.read_parquet(output / "documents.parquet")
    corpus["text"] = corpus.title.str.cat(corpus.abstract, sep=" ").str.strip()
    stage = output / ".encode"
    stage.mkdir(exist_ok=True)
    build_patentsberta(corpus, stage, "cuda", batch_size, data / "encoders/patentsberta")
    partial = stage / "patentsberta_partial.npy"
    vectors = np.load(partial, mmap_mode="r")
    if vectors.shape != (len(corpus), 768) or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4
    ):
        raise ValueError("The saved vectors have an invalid shape or norm")
    id_columns = ["document_id", "patent_id", "application_number", "filing_date", "public_date", "field"]
    corpus[id_columns].to_parquet(stage / "ids.parquet", index=False)
    (stage / "ids.parquet").replace(output / "patentsberta_ids.parquet")
    partial.replace(output / "patentsberta.npy")
    (stage / "checkpoint.json").unlink()
    (stage / "patentsberta_ids.parquet").unlink()
    stage.rmdir()
    print(f"Verified {len(corpus):,} row-aligned embeddings at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "encode"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.stage == "prepare" and args.archives is None:
        parser.error("--archives is required for prepare")
    if args.count < 1 or args.batch_size < 1:
        parser.error("--count and --batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / ".build.lock", timeout=0):
        if args.stage == "prepare":
            if (args.output / "patentsberta.npy").exists():
                raise ValueError("Use a new output directory to rebuild an encoded corpus")
            prepare(args.data, args.archives, args.output, args.count)
        else:
            encode(args.data, args.output, args.batch_size)


if __name__ == "__main__":
    main()
