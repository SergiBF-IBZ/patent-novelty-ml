"""Compare the original and expanded patent pools on fixed temporal splits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from patent_novelty.evaluation.common import BINARY, CATEGORICAL, ROOT, SEED, load_table, macro_f1, make_model, tune_C, tune_macro_f1_threshold

FIELDS = ("A61K", "G06F", "H01L")
BLOCKS = ("pre", "post")
TARGETS = ("y102", "y103")
WINDOW = pd.DateOffset(years=15)
NAMES = ("hupd", "expanded")
METRICS = ("max_sim", "top10_sim")
PUBLIC = ["date_application_published", "earliest_pgpub_date", "patent_issue_date"]


def chunks(path, columns):
    return pd.read_csv(path, sep="\t", usecols=columns, dtype=str, chunksize=250_000)


def dates(values):
    return pd.to_datetime(values, format="%Y-%m-%d", errors="coerce")


def prep_rows(archives, root, raw, source, cutoff, cited):
    grant = source == "grant"
    identifier = "patent_id" if grant else "pgpub_id"
    folder = raw if grant else archives
    prefix = "g" if grant else "pg"
    date_column = "patent_date" if grant else "published_date"
    meta_file = archives / ("g_patent.tsv.zip" if grant else "pg_published_application.tsv.zip")
    primary_sequence = "0" if grant else "1"
    classification = []
    for part in chunks(folder / f"{prefix}_ipc_at_issue.tsv.zip",
                       [identifier, "ipc_sequence", "section", "ipc_class", "subclass"]):
        part = part.loc[part.ipc_sequence.eq(primary_sequence)].copy()
        part["field"] = part.section + part.ipc_class.str.zfill(2) + part.subclass
        classification.append(part.loc[part.field.isin(FIELDS), [identifier, "field"]])
    field = pd.concat(classification).drop_duplicates().drop_duplicates(identifier, keep=False)
    fields = field.set_index(identifier).field
    if fields.empty:
        raise ValueError(f"No primary IPC classifications matched for {source}")
    print(f"{source}: {len(fields):,} publications in the three primary IPC fields", flush=True)
    columns = [identifier, date_column] + ([] if grant else ["application_id", "filing_date"])
    publication_rows = []
    for part in chunks(meta_file, columns):
        mask = part[identifier].isin(cited) | (part[identifier].isin(fields.index) & part[date_column].lt(cutoff))
        publication_rows.append(part.loc[mask])
    publications = pd.concat(publication_rows, ignore_index=True).rename(columns={date_column: "public_date"})
    publications["public_date"] = dates(publications.public_date)
    if grant:
        keys = set(publications[identifier])
        app_rows = [part.loc[part[identifier].isin(keys)] for part in chunks(
            raw / "g_application.tsv.zip", [identifier, "application_id", "filing_date"])]
        app = pd.concat(app_rows).drop_duplicates()
        app = app.drop_duplicates(identifier, keep=False)
        publications = publications.merge(app, on=identifier, how="left", validate="one_to_one")
    publications = publications.rename(columns={identifier: "document_id", "application_id": "application_number"})
    publications["field"] = publications.document_id.map(fields)
    publications["filing_date"] = dates(publications.filing_date)
    publications["source"] = source
    publications = publications.drop_duplicates("document_id", keep=False)
    referenced = publications.loc[publications.document_id.isin(cited),
                                  ["document_id", "application_number", "public_date"]]
    eligible = publications.loc[publications.field.notna() & publications.filing_date.notna()
                                & publications.public_date.lt(cutoff)
                                & publications.filing_date.le(publications.public_date)
                                & publications.application_number.str.fullmatch(r"\d{8}", na=False)]
    records = []
    keys = eligible.set_index("document_id").index
    for shard in (root / source / "vectors").glob("shard=*"):
        if not (shard / "complete.json").is_file():
            raise ValueError(f"Unverified embedding shard {shard}")
        ids = pd.read_parquet(shard / "patentsberta_ids.parquet", columns=["document_id"]).document_id
        mask = ids.isin(keys)
        records.append(pd.DataFrame({"document_id": ids[mask], "path": str(shard / "patentsberta.npy"),
                                     "row": np.flatnonzero(mask)}))
    return eligible.merge(pd.concat(records), on="document_id", validate="one_to_one"), referenced


def prepare(root, archives, output):
    base_path = ROOT / "data/vectors"
    base = pd.read_parquet(base_path / "patentsberta_ids.parquet")
    base["row"] = np.arange(len(base))
    base["path"] = str(base_path / "patentsberta.npy")
    metadata = pd.read_feather(ROOT / "data/raw/hupd_metadata_2022-02-22.feather",
                               columns=["application_number", *PUBLIC])
    metadata = metadata.loc[metadata.application_number.isin(base.application_number)].copy()
    metadata["public_date"] = metadata[PUBLIC].min(axis=1)
    base = base.merge(metadata[["application_number", "public_date"]], on="application_number",
                      how="left", validate="one_to_one")
    base["document_id"] = base.application_number
    base["source"] = "hupd"
    cutoff = "2017-01-01"
    base = base.loc[base.public_date.lt(cutoff)].copy()
    refs = pd.read_parquet(output / "audit_citations.parquet")
    cited = set(refs.document.dropna())
    candidates, crosswalk = zip(*(prep_rows(archives, root, ROOT / "data/raw", source, cutoff, cited)
                                  for source in ("grant", "pregrant")))
    added = (pd.concat(candidates).sort_values(["public_date", "filing_date", "document_id"])
             .drop_duplicates("application_number"))
    added = added.loc[~added.application_number.isin(base.application_number)]
    refs = pd.concat(crosswalk).drop_duplicates("document_id", keep=False)
    refs.to_parquet(output / "citation_crosswalk.parquet", index=False)
    for field in FIELDS:
        frame = pd.concat([base.loc[base.field.eq(field)], added.loc[added.field.eq(field)]])
        frame = frame.sort_values(["source", "public_date", "application_number"]).reset_index(drop=True)
        vector_path = output / f"{field}.npy"
        bank = np.lib.format.open_memmap(vector_path, mode="w+", dtype=np.float32, shape=(len(frame), 768))
        for path, group in frame.groupby("path"):
            source_vectors = np.load(path, mmap_mode="r")
            for first in range(0, len(group), 4096):
                batch = group.iloc[first:first + 4096]
                bank[batch.index] = source_vectors[batch.row.to_numpy()]
        nonempty = np.concatenate([np.any(bank[i:i + 4096] != 0, axis=1) for i in range(0, len(bank), 4096)])
        bank.flush()
        frame.drop(columns=["path", "row"]).assign(nonempty=nonempty).to_parquet(
            output / f"{field}.parquet", index=False)
        print(field, frame.source.value_counts().to_dict(), flush=True)


def date_codes(series):
    return series.to_numpy(dtype="datetime64[D]").astype(np.int64)


def search(torch, queries, query_vectors, candidates, reference_vectors, k, *, window=WINDOW,
           include_added=False):
    def topk(values, indices):
        scores, rank = values.topk(k, dim=1)
        return scores, indices.gather(1, rank)

    result = {}
    for name, pool in (("hupd", candidates.loc[candidates.source.eq("hupd")]),
                       ("added", candidates.loc[candidates.source.ne("hupd")])):
        pool = pool.loc[pool.nonempty].sort_values("public_date", kind="stable")
        pool_rows = pool.index.to_numpy()
        bank = torch.from_numpy(np.asarray(reference_vectors[pool_rows])).cuda()
        public = date_codes(pool.public_date)
        public_gpu = torch.from_numpy(public).cuda()
        filing = torch.from_numpy(date_codes(pool.filing_date)).cuda()
        indexes = torch.from_numpy(pool_rows).cuda()
        scores_cpu, ids_cpu = [], []
        for first in range(0, len(queries), 128):
            batch = queries.iloc[first:first + 128]
            q = torch.from_numpy(np.asarray(query_vectors[batch.vector_row.to_numpy()])).cuda()
            dates_query = date_codes(batch.filing_date)
            window_days = date_codes(batch.filing_date - window)
            lo = np.searchsorted(public, window_days.min(), side="left")
            hi = np.searchsorted(public, dates_query.max(), side="left")
            qday = torch.from_numpy(dates_query).cuda()[:, None]
            lower = torch.from_numpy(window_days).cuda()[:, None]
            best = torch.full((len(batch), k), -torch.inf, device="cuda")
            selections = torch.full_like(best, -1, dtype=torch.long)
            for start in range(lo, hi, 65536):
                stop = min(start + 65536, hi)
                similarity = q @ bank[start:stop].T
                can_use = (filing[start:stop] >= lower) & (filing[start:stop] < qday)
                can_use &= public_gpu[start:stop] < qday
                similarity.masked_fill_(~can_use, -torch.inf)
                local, order = similarity.topk(min(k, stop - start), dim=1)
                best, selections = topk(torch.cat((best, local), 1),
                                        torch.cat((selections, indexes[start:stop][order]), 1))
            selections.masked_fill_(~best.isfinite(), -1)
            scores_cpu.append(best.cpu().numpy())
            ids_cpu.append(selections.cpu().numpy())
            if first % 10240 == 0 and len(queries) > 2000:
                print(f"{name}: {first + len(batch):,}/{len(queries):,} queries", flush=True)
        result[name] = (np.concatenate(scores_cpu), np.concatenate(ids_cpu))
    scores = np.concatenate([result["hupd"][0], result["added"][0]], axis=1)
    ids = np.concatenate([result["hupd"][1], result["added"][1]], axis=1)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    result["expanded"] = (np.take_along_axis(scores, order, axis=1),
                          np.take_along_axis(ids, order, axis=1))
    if not include_added:
        del result["added"]
    return result


def score(output, field):
    import torch

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    candidates = pd.read_parquet(output / f"{field}.parquet")
    ref_vectors = np.load(output / f"{field}.npy", mmap_mode="r")
    root = ROOT / "data/vectors"
    ids = pd.read_parquet(root / "patentsberta_ids.parquet", columns=["application_number"])
    index = pd.Index(ids.application_number)
    q_vectors = np.load(root / "patentsberta.npy", mmap_mode="r")
    sample = pd.read_parquet(output / "audit_queries.parquet")
    apps = pd.read_parquet(ROOT / "data/processed/applications.parquet",
                           columns=["application_number", "filing_date", "field", "parse_flag"])
    for stage, frame, k in (("audit", sample, 100), ("features", apps.loc[~apps.parse_flag.astype(bool)], 10)):
        queries = frame.loc[frame.field.eq(field)].sort_values("filing_date").copy()
        queries["vector_row"] = index.get_indexer(queries.application_number)
        if (queries.vector_row < 0).any():
            raise ValueError(f"Missing query embeddings for {field}")
        with torch.inference_mode():
            found = search(torch, queries, q_vectors, candidates, ref_vectors, k)
        value = queries[["application_number"]].copy()
        if stage == "audit":
            for name, (_, idx) in found.items():
                value[name] = [row[row >= 0].tolist() for row in idx]
        else:
            nonempty = np.any(q_vectors[queries.vector_row.to_numpy()] != 0, axis=1)
            for name, (values, _) in found.items():
                value[f"{name}__max_sim"] = np.where(nonempty & np.isfinite(values[:, 0]), values[:, 0], np.nan)
                value[f"{name}__top10_sim"] = np.where(nonempty & np.isfinite(values[:, -1]),
                                                       values.mean(axis=1), np.nan)
        path = output / f"{stage}_{field}.parquet"
        staged = path.with_suffix(".partial")
        value.to_parquet(staged, index=False)
        staged.replace(path)
        print(f"{stage}: saved {len(value):,} queries for {field}", flush=True)


def audit(output):
    cited = pd.read_parquet(output / "audit_citations.parquet")
    cited = cited.loc[cited.document.notna()].merge(
        pd.read_parquet(output / "citation_crosswalk.parquet"), left_on="document",
        right_on="document_id", how="left", validate="many_to_one")
    rows = []
    for field in FIELDS:
        bank = pd.read_parquet(output / f"{field}.parquet")
        hits = pd.read_parquet(output / f"audit_{field}.parquet").set_index("application_number")
        refs = cited.loc[cited.field.eq(field)].copy()
        refs = refs.merge(bank.reset_index(names="ref_row").drop(columns="field"),
                          on="application_number", how="left", suffixes=("_citation", "_index"),
                          validate="many_to_one")
        available = (refs.nonempty.eq(True) & refs.public_date_citation.lt(refs.filing_date_citation)
                     & refs.public_date_index.lt(refs.filing_date_citation)
                     & refs.filing_date_index.ge(refs.filing_date_citation - WINDOW)
                     & refs.filing_date_index.lt(refs.filing_date_citation))
        for name in NAMES:
            eligible = available & (refs.source.eq("hupd") if name == "hupd" else True)
            ranking = {query: {idx: pos for pos, idx in enumerate(ranks, 1)}
                       for query, ranks in hits[name].items()}
            refs["eligible"] = eligible
            refs["rank"] = [ranking[app].get(int(target), 101) if ok else 101
                            for app, target, ok in zip(refs.app_id, refs.ref_row, eligible)]
            for block, subset in refs.groupby("block"):
                rows.append(dict(pool=name, block=block, references=len(subset), eligible=subset.eligible.sum(),
                                 hits10=int(subset["rank"].le(10).sum()), hits100=int(subset["rank"].le(100).sum())))
    report = pd.DataFrame(rows).groupby(["pool", "block"], as_index=False).sum()
    for k in (10, 100):
        report[f"eligible_recall_at_{k}"] = report[f"hits{k}"] / report.eligible
        report[f"end_to_end_recall_at_{k}"] = report[f"hits{k}"] / report.references
    report.to_csv(output / "retrieval_audit.csv", index=False)
    print(report.to_string(index=False), flush=True)


def train(output):
    from sklearn.metrics import roc_auc_score

    features = pd.concat([pd.read_parquet(output / f"features_{field}.parquet") for field in FIELDS])
    apps, groups = load_table(["claims_basic"], all_rows=False)
    if not features.application_number.is_unique or set(apps.application_number) != set(features.application_number):
        raise ValueError("The similarity features do not align with the labeled application cohort")
    for pool in NAMES:
        columns = {f"{pool}__{metric}": metric for metric in METRICS}
        features[["application_number", *columns]].rename(columns=columns).to_parquet(
            output / f"prior_art_{pool}.parquet", index=False)
    apps = apps.merge(features, on="application_number", validate="one_to_one")
    rows, predicted = [], []
    for block in BLOCKS:
        group = apps.loc[apps.block.eq(block)]
        fit, val, test = [group.loc[group.split.eq(split)] for split in ("train", "val", "test")]
        if not fit.filing_date.max() < val.filing_date.min() <= val.filing_date.max() < test.filing_date.min():
            raise ValueError(f"Invalid chronological split for {block}")
        fit_val = pd.concat([fit, val])
        for target in TARGETS:
            predictions = pd.DataFrame({"application_number": test.application_number, "block": block,
                                        "target": target, "label": test[target]})
            for name in ("baseline", *NAMES):
                numeric = list(groups["claims_basic"])
                if name != "baseline":
                    numeric.extend(f"{name}__{score}" for score in METRICS)
                cols = CATEGORICAL + BINARY + numeric
                c, cv = tune_C(fit, fit[target], numeric)
                initial = make_model(numeric, c).fit(fit[cols], fit[target])
                validation = initial.predict_proba(val[cols])[:, 1]
                threshold, val_f1 = tune_macro_f1_threshold(val[target], validation)
                final = make_model(numeric, c).fit(fit_val[cols], fit_val[target])
                score = final.predict_proba(test[cols])[:, 1]
                predictions[name] = score
                row = dict(model=name, block=block, target=target, C=c, cv_auc=cv,
                           n_train=len(fit), n_val=len(val), n_test=len(test),
                           val_auc=roc_auc_score(val[target], validation), val_macro_f1=val_f1,
                           macro_f1_threshold=threshold, test_auc=roc_auc_score(test[target], score),
                           test_macro_f1=macro_f1(test[target], score >= threshold))
                rows.append(row)
                print(row, flush=True)
            predicted.append(predictions)
    pd.DataFrame(rows).to_csv(output / "logistic_results.csv", index=False)
    pd.concat(predicted, ignore_index=True).to_parquet(output / "test_predictions.parquet", index=False)
    rng = np.random.default_rng(SEED)
    paired = []
    for predictions in predicted:
        y = predictions.label.to_numpy()
        for reference in ("baseline", "hupd"):
            old, new = predictions[reference].to_numpy(), predictions.expanded.to_numpy()
            differences = []
            for _ in range(500):
                selected = rng.integers(len(y), size=len(y))
                labels = y[selected]
                if labels.min() != labels.max():
                    differences.append(roc_auc_score(labels, new[selected]) - roc_auc_score(labels, old[selected]))
            lo, hi = np.percentile(differences, [2.5, 97.5])
            paired.append(dict(reference=reference, block=predictions.block.iloc[0], target=predictions.target.iloc[0],
                               auc_gain=roc_auc_score(y, new) - roc_auc_score(y, old), ci_low=lo, ci_high=hi))
    pd.DataFrame(paired).to_csv(output / "paired_auc.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score", "audit", "train"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--field", choices=FIELDS)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.embeddings, args.archives, args.output)
    elif args.stage == "score":
        score(args.output, args.field)
    elif args.stage == "audit":
        audit(args.output)
    else:
        if not (args.output / "retrieval_audit.csv").exists():
            audit(args.output)
        train(args.output)


if __name__ == "__main__":
    main()
