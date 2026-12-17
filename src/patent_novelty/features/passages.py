"""Test complementarity with published claim text and abstract passages on matched references."""

import argparse
from functools import lru_cache
from pathlib import Path
import json
import os
import re
from time import monotonic, sleep

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from patent_novelty.features.neighborhoods import claim_vectors
from patent_novelty.evaluation.common import ROOT, SEED, load_table, macro_f1, tune_macro_f1_threshold
from patent_novelty.features.claim_text import first_independent_claim
from patent_novelty.evaluation.retrieval_rankings import fuse
from patent_novelty.features.passage_text import SENTENCES, terms
from patent_novelty.models.prior_art.corpus_similarity_logistic import FIELDS, search
from patent_novelty.models.prior_art.compare_models import Option, split, tabular, write

SIZES = {"train": 5500, "val": 2000, "test": 2500}
WORKERS = 8
CLAIM_SPLIT = re.compile(r";|\n+|\bwherein\b", re.IGNORECASE)
METRICS = ("single", "gain", "weakest_single", "weakest_pair")
SOURCES = ("grant", "pregrant")


def cohort(apps):
    return pd.concat([
        frame.sort_values("application_number").sample(n=min(len(frame), SIZES[part]), random_state=SEED)
        for (_, part), frame in apps.groupby(["block", "split"])
    ], ignore_index=True)


def retrieve(args):
    import torch

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    field = FIELDS[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    data = ROOT / "data"
    apps = pd.read_parquet(data / "processed/applications.parquet")
    apps = cohort(apps.loc[~apps.parse_flag.astype(bool)])
    queries = apps.loc[apps.field.eq(field)].sort_values("filing_date").reset_index(drop=True)
    ids = pd.read_parquet(data / "vectors/patentsberta_ids.parquet", columns=["application_number"])
    title = np.load(data / "vectors/patentsberta.npy", mmap_mode="r")
    queries["vector_row"] = pd.Index(ids.application_number).get_indexer(queries.application_number)
    if (queries.vector_row < 0).any():
        raise ValueError("The passage pilot is missing title-and-abstract embeddings")
    bank = pd.read_parquet(args.banks / f"{field}.parquet")
    bank["nonempty"] &= bank.public_date.ge("1996-01-01")
    vectors = np.load(args.banks / f"{field}.npy", mmap_mode="r")
    with torch.inference_mode():
        top_title = search(torch, queries, title, bank, vectors, 30, include_added=True)["added"][1]
        claim, matched = claim_vectors(queries, title, args.claims)
        top_claim = search(torch, queries.assign(vector_row=np.arange(len(queries))),
                           claim, bank, vectors, 30, include_added=True)["added"][1]
    audit = queries[["application_number"]].copy()
    audit["title"] = [row[row >= 0][:20].tolist() for row in top_title]
    audit["claim"] = [row[row >= 0][:20].tolist() if use else []
                      for row, use in zip(top_claim, matched)]
    audit["fusion"] = [fuse((title_rank, claim_rank), (0.5, 0.5), 20)[:20]
                       for title_rank, claim_rank in zip(audit.title, audit.claim)]
    needed = set(index for name in ("title", "claim", "fusion") for indices in audit[name] for index in indices)
    table = bank.loc[sorted(needed), ["source", "document_id", "public_date"]].reset_index(names="position")
    table["year"] = table.public_date.dt.year
    write_parquet(audit, args.output / f"passage_queries_{field}.parquet")
    write_parquet(table, args.output / f"passage_references_{field}.parquet")
    print(f"{field}: {len(audit):,} queries and {len(table):,} newly indexed reference publications", flush=True)


def write_parquet(table, path):
    tmp = path.with_suffix(".part")
    table.to_parquet(tmp, index=False)
    tmp.replace(path)


def desired(args):
    return (pd.concat([pd.read_parquet(args.output / f"passage_references_{field}.parquet") for field in FIELDS])
            .drop_duplicates(["source", "document_id"]))


def extract(args):
    wanted = desired(args)
    manifest = json.loads((args.output / "reference_claims/selected.json").read_text())
    items = {item["key"] for item in manifest}
    todo = []
    for (source, year), frame in wanted.groupby(["source", "year"]):
        prefix = "g" if source == "grant" else "pg"
        name = f"{prefix}_claims_{year}.tsv.zip"
        if name in items:
            todo.append((name, source, set(frame.document_id)))
    rank = int(os.environ["SLURM_ARRAY_TASK_ID"])
    pending = todo[rank::WORKERS]
    deadline = monotonic() + 900
    rows = []
    while pending:
        available = [item for item in pending if (args.output / "reference_claims" / item[0]).is_file()]
        if not available:
            if monotonic() >= deadline:
                raise RuntimeError(f"Timed out waiting for {len(pending)} claim archives")
            sleep(8)
            continue
        for name, source, keys in available:
            identifier = "patent_id" if source == "grant" else "pgpub_id"
            chunks = pd.read_csv(args.output / "reference_claims" / name, sep="\t", dtype=str,
                                 usecols=[identifier, "claim_sequence", "claim_text", "dependent"],
                                 chunksize=150_000)
            selected = []
            for chunk in chunks:
                selected.append(chunk.loc[chunk[identifier].isin(keys) &
                                          chunk.dependent.fillna("").isin(["", "0", "-1"])])
            selected = pd.concat(selected, ignore_index=True)
            selected["sequence"] = pd.to_numeric(selected.claim_sequence, errors="coerce")
            selected = selected.dropna(subset=["claim_text"]).sort_values([identifier, "sequence"])
            head = selected.groupby(identifier, sort=False).head(2)
            compact = head.groupby(identifier, sort=False).claim_text.agg("\n".join).reset_index()
            compact = compact.rename(columns={identifier: "document_id"}).assign(source=source)
            print(f"{name}: retained {len(compact):,} of {len(keys):,} requested publications", flush=True)
            rows.append(compact)
        pending = [item for item in pending if item not in available]
    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["document_id", "claim_text", "source"])
    write_parquet(result, args.output / f"reference_claims_{rank}.parquet")


def reference_abstracts(corpus, wanted):
    result = {}
    for source in SOURCES:
        keys = wanted.loc[wanted.source.eq(source), "document_id"].tolist()
        for path in sorted((corpus / source / "text").glob("shard=*/*.parquet")):
            subset = pd.read_parquet(path, columns=["document_id", "title", "abstract"],
                                     filters=[("document_id", "in", keys)])
            for key, title, abstract in subset.itertuples(index=False, name=None):
                result[(source, key)] = " ".join(x for x in (title, abstract) if isinstance(x, str))
    return result


def query_claims(apps):
    parts = []
    for year in sorted(apps.filing_year.unique()):
        text = pd.read_parquet(ROOT / "data/text" / f"text_{year}.parquet",
                               columns=["application_number", "claims"])
        parts.append(text.loc[text.application_number.isin(apps.application_number)])
    claims = pd.concat(parts, ignore_index=True)
    claims["query_claim"] = claims.pop("claims").map(first_independent_claim)
    return claims.dropna(subset="query_claim")


def evidence(segments, references):
    if not references or len(segments) < 2:
        return (np.nan,) * 4
    scores = np.array([[max((len(element & passage) / len(element) for passage in ref), default=0)
                        for element in segments] for ref in references], dtype=np.float32)
    single = float(scores.mean(axis=1).max())
    joint = np.maximum(scores[:, None, :], scores[None, :, :])
    return single, float(joint.mean(axis=2).max()) - single, float(scores.min(axis=1).max()), float(joint.min(axis=2).max())


def score(args, apps):
    wanted = desired(args)
    abstracts = reference_abstracts(args.corpus, wanted)
    refs = pd.concat([pd.read_parquet(args.output / f"reference_claims_{rank}.parquet")
                      for rank in range(WORKERS)], ignore_index=True)
    text = {(row.source, row.document_id): row.claim_text for row in refs.itertuples(index=False)}
    print(f"Loaded {len(abstracts):,} abstracts and {len(text):,} matching published claim records", flush=True)
    all_claims = query_claims(apps)

    @lru_cache(maxsize=40_000)
    def terms_for(key, use_claim):
        text_value = (text if use_claim else abstracts).get(key, "")
        return [terms(part) for part in (CLAIM_SPLIT if use_claim else SENTENCES).split(text_value) if part.strip()]

    rows = []
    for field in FIELDS:
        bank = pd.read_parquet(args.output / f"passage_references_{field}.parquet").set_index("position")
        keys = dict(zip(bank.index, zip(bank.source, bank.document_id)))
        queries = pd.read_parquet(args.output / f"passage_queries_{field}.parquet").merge(
            all_claims, on="application_number", validate="one_to_one")
        for row in queries.itertuples(index=False):
            segments = [tokens for part in CLAIM_SPLIT.split(row.query_claim) if len(tokens := terms(part)) >= 3]
            result = {"application_number": row.application_number}
            for variant in ("title", "claim", "fusion"):
                candidates = [keys[i] for i in getattr(row, variant) if keys[i] in text and keys[i] in abstracts]
                result[f"{variant}_matched"] = len(candidates)
                for kind in ("abstract", "claims"):
                    coverage = evidence(segments, [terms_for(key, kind == "claims") for key in candidates])
                    result.update({f"{variant}_{kind}__{metric}": value for metric, value in zip(METRICS, coverage)})
            rows.append(result)
        print(f"{field}: {len(queries):,} parsed query claims scored", flush=True)
    result = pd.DataFrame(rows)
    write_parquet(result, args.output / "passage_features.parquet")
    return result


def evaluate(args):
    apps, groups = load_table(["claims_basic"], all_rows=False)
    pilot = cohort(apps)
    features = score(args, pilot)
    similarity = pd.read_parquet(args.banks / "prior_art_expanded.parquet")
    apps = pilot.merge(features, on="application_number", validate="one_to_one").merge(
        similarity, on="application_number", validate="one_to_one")
    matched = apps.loc[apps[["title_matched", "claim_matched", "fusion_matched"]].min(axis=1).ge(2)
                       & apps.fusion_claims__single.notna()].copy()
    print(matched.groupby(["block", "split"]).size().to_string(), flush=True)
    base = [*groups["claims_basic"], "max_sim", "top10_sim"]
    setup = {"similarity": base}
    for variant in ("title", "claim", "fusion"):
        for kind in ("abstract", "claims"):
            setup[f"{variant}_{kind}"] = [*base, *[f"{variant}_{kind}__{metric}" for metric in METRICS]]
    setup["fusion_both"] = [*setup["fusion_claims"], *setup["fusion_abstract"][len(base):]]
    validation, testing = [], []
    for block in ("pre", "post"):
        fit, val, test = split(matched, block)
        refit = pd.concat([fit, val])
        for family in ("linear", "xgb"):
            settings = Option(family, "", 3)
            candidates = {}
            for name, columns in setup.items():
                scores, steps = tabular(fit, val, columns, "y103", settings, None)
                threshold, f1 = tune_macro_f1_threshold(val.y103, scores)
                auc = roc_auc_score(val.y103, scores)
                candidates[name] = auc, threshold, steps
                validation.append(dict(block=block, target="y103", family=family, name=name,
                                       val_auc=auc, val_macro_f1=f1, steps=steps))
            best = max(candidates, key=lambda name: candidates[name][0])
            for name in dict.fromkeys(("similarity", "fusion_abstract", "fusion_claims", best)):
                auc, threshold, steps = candidates[name]
                scores, _ = tabular(refit, test, setup[name], "y103", settings, steps)
                testing.append(dict(block=block, target="y103", family=family, name=name, val_auc=auc,
                                    test_auc=roc_auc_score(test.y103, scores),
                                    test_macro_f1=macro_f1(test.y103, scores >= threshold),
                                    n_train=len(fit), n_val=len(val), n_test=len(test), steps=steps))
            write(validation, args.output / "passage_validation.csv")
            write(testing, args.output / "passage_test.csv")
    print(pd.DataFrame(testing).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieve", "extract", "evaluate"))
    for name in ("banks", "corpus", "claims", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    {"retrieve": retrieve, "extract": extract, "evaluate": evaluate}[args.stage](args)
