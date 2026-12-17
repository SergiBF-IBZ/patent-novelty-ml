"""Assemble the filing-time and applicant-disclosure inputs for the Qwen benchmark."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from patent_novelty.evaluation.common import ROOT, SEED
from patent_novelty.features.claim_text import first_independent_claim
from patent_novelty.models.prior_art.corpus_similarity_logistic import FIELDS

US_ID = re.compile(r"^(?:US)?((?:RE|PP|D)?\d{4,8}|20\d{9})(?:[A-Z]\d{0,2})?$")
INLINE = re.compile(
    r"\b(?:U\.?\s*S\.?\s*(?:(?:patents?|pat\.)\s*(?:application\s*publication|publication)?\s*)?(?:Nos?\.?\s*)?)"
    r"((?:20\d{2}[/ -]?\d{7}|(?:RE|PP|D)?\d{1,3}(?:,\d{3}){1,2}|(?:RE|PP|D)?\d{5,8})(?:[A-Z]\d)?)\b",
    re.IGNORECASE,
)


def document_id(value):
    if not isinstance(value, str):
        return None
    normalized = re.sub(r"[\s/,-]", "", value.upper())
    match = US_ID.fullmatch(normalized)
    return match[1] if match else None


def inline_references(text):
    return list(dict.fromkeys(key for value in INLINE.findall(text)
                              if (key := document_id(value)) is not None))


def applicant_references(app_ids):
    output = {}
    names = ["app_id", "parsed", "citation_pat_pgpub_id", "form1449", "form892", "citation_in_oa"]
    for chunk in pd.read_csv(ROOT / "data/raw/citations.csv.zip", usecols=names, dtype=str, chunksize=350_000):
        ids = chunk.app_id.str.zfill(8)
        valid = ids.isin(app_ids) & chunk.form1449.eq("1") & ~chunk.form892.eq("1") & ~chunk.citation_in_oa.eq("1")
        for app, parsed, raw in zip(ids[valid], chunk.parsed[valid], chunk.citation_pat_pgpub_id[valid]):
            key = document_id(parsed) or document_id(raw)
            if key:
                output.setdefault(app, {}).setdefault(key, None)
    return {app: list(keys) for app, keys in output.items()}


def query_documents(output, val_limit):
    apps = pd.read_parquet(ROOT / "data/processed/applications.parquet",
                           columns=["application_number", "filing_date", "filing_year", "field", "block",
                                    "split", "parse_flag", "y102", "y103"])
    apps = apps.loc[~apps.parse_flag.astype(bool)].copy()
    validation = apps.loc[apps.split.eq("val")]
    if val_limit:
        validation = pd.concat([frame.sample(min(len(frame), val_limit), random_state=SEED)
                                for _, frame in validation.groupby("block")])
    queries = pd.concat([validation, apps.loc[apps.split.eq("test")]])
    tables = []
    for year, group in queries.groupby("filing_year"):
        path = ROOT / "data" / "text" / f"text_{year}.parquet"
        text = pd.read_parquet(path, columns=["application_number", "title", "abstract", "claims"])
        tables.append(text.loc[text.application_number.isin(group.application_number)])
    queries = queries.merge(pd.concat(tables, ignore_index=True), on="application_number",
                            how="left", validate="one_to_one")
    for column in ("title", "abstract", "claims"):
        queries[column] = queries[column].fillna("")
    queries["inline_ids"] = [
        inline_references(" ".join((title, abstract, claims)))
        for title, abstract, claims in zip(queries.title, queries.abstract, queries.claims)
    ]
    applicants = applicant_references(set(queries.application_number))
    queries["applicant_ids"] = [applicants.get(app, []) for app in queries.application_number]
    queries["first_claim"] = [first_independent_claim(claims) or claims[:4200] for claims in queries.claims]
    queries["claim_excerpt"] = queries.claims.str[:7500]
    queries = queries.drop(columns=["claims", "parse_flag"]).sort_values("application_number").reset_index(drop=True)
    queries.to_parquet(output / "queries.parquet", index=False)
    print(f"{len(queries):,} queries. {sum(map(bool, queries.inline_ids)):,} contain explicit U.S. references. "
          f"{sum(map(bool, queries.applicant_ids)):,} have Form 1449 references.", flush=True)
    print(queries.groupby(["block", "split"]).size().to_string(), flush=True)


def add_retrieved(queries, output, sweep, banks):
    tables = [pd.read_parquet(banks / f"{field}.parquet",
                             columns=["source", "document_id", "public_date"]) for field in FIELDS]
    bank = pd.concat(tables, ignore_index=True)
    retrieved = {}
    for field in FIELDS:
        with np.load(sweep / f"pairs_{field}.npz", allow_pickle=False) as ranks:
            take = pd.Index(ranks["applications"]).get_indexer(queries.loc[queries.field.eq(field), "application_number"])
            apps = queries.loc[queries.field.eq(field), "application_number"].to_numpy()
            valid = take >= 0
            for app, rows in zip(apps[valid], ranks["expanded_ids"][take[valid], :3]):
                retrieved[app] = [int(row) for row in rows if row >= 0]
    queries["retrieved_rows"] = [retrieved.get(app, []) for app in queries.application_number]
    queries.to_parquet(output / "context_queries.part", index=False)
    (output / "context_queries.part").replace(output / "context_queries.parquet")
    used = sorted({row for rows in retrieved.values() for row in rows})
    encountered = bank.iloc[used].reset_index(names="row")
    print(f"{len(encountered):,} distinct semantic retrieval candidates", flush=True)
    return encountered


def reference_text(output, corpus, sweep, banks):
    queries = pd.read_parquet(output / "queries.parquet")
    descriptions = sorted(output.glob("description_*.parquet"))
    if descriptions:
        extra = pd.concat([pd.read_parquet(path) for path in descriptions], ignore_index=True)
        queries = queries.merge(extra, on="application_number", how="left", validate="one_to_one")
        queries["inline_ids"] = [list(dict.fromkeys([*left, *(right if isinstance(right, np.ndarray) else [])]))
                                 for left, right in zip(queries.inline_ids, queries.description_ids)]
        queries = queries.drop(columns="description_ids")
        print(f"{int(queries.description_available.eq(True).sum()):,} full filing descriptions; "
              f"{sum(map(bool, queries.inline_ids)):,} applications with identified U.S. references.", flush=True)
    retrieved = add_retrieved(queries, output, sweep, banks)
    keys = {item for column in ("inline_ids", "applicant_ids") for values in queries[column] for item in values}
    if retrieved.shape[0]:
        keys.update(retrieved.loc[retrieved.source.ne("hupd"), "document_id"])
    slices = []
    for source in ("grant", "pregrant"):
        for path in sorted((corpus / source / "text").glob("shard=*/*.parquet")):
            batch = pd.read_parquet(path, columns=["document_id", "public_date", "title", "abstract"])
            chunk = batch.loc[batch.document_id.isin(keys)].copy()
            if not chunk.empty:
                slices.append(chunk.assign(source=source))
        print(f"Read {source} titles and abstracts", flush=True)
    hupd = retrieved.loc[retrieved.source.eq("hupd")].copy()
    hupd_text = []
    for path in sorted((ROOT / "data" / "text").glob("text_*.parquet")):
        batch = pd.read_parquet(path, columns=["application_number", "title", "abstract"])
        hupd_text.append(batch.loc[batch.application_number.isin(hupd.document_id)])
    if not hupd.empty:
        hupd = hupd.merge(pd.concat(hupd_text, ignore_index=True), left_on="document_id",
                          right_on="application_number", how="left", validate="one_to_one")
        slices.append(hupd.drop(columns=["application_number", "row"]))
    texts = pd.concat(slices, ignore_index=True)
    texts["public_date"] = pd.to_datetime(texts.public_date)
    texts = texts.sort_values(["source", "document_id", "public_date"]).drop_duplicates(["source", "document_id"])
    texts.to_parquet(output / "references.part", index=False)
    (output / "references.part").replace(output / "references.parquet")
    retrieved.to_parquet(output / "retrieved_ids.part", index=False)
    (output / "retrieved_ids.part").replace(output / "retrieved_ids.parquet")
    print(f"{len(texts):,} reference records available for prompts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("queries", "references", "all"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--sweep", type=Path)
    parser.add_argument("--banks", type=Path)
    parser.add_argument("--val-limit", type=int, default=2000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("queries", "all"):
        query_documents(args.output, args.val_limit)
    if args.stage in ("references", "all"):
        reference_text(args.output, args.corpus, args.sweep, args.banks)


if __name__ == "__main__":
    main()
