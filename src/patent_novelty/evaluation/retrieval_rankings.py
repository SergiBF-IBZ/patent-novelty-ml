"""Compare temporal retrieval rules and rank fusion on the fixed citation audit."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from patent_novelty.models.prior_art.corpus_similarity_logistic import FIELDS


def fuse(rankings, weights, constant):
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for num, row in enumerate(ranking, 1):
            scores[row] += weight / (constant + num)
    return sorted(scores, key=lambda row: (-scores[row], row))[:100]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refs = pd.read_parquet(args.banks / "audit_citations.parquet")
    refs = refs.loc[refs.document.notna()].merge(
        pd.read_parquet(args.banks / "citation_crosswalk.parquet"), left_on="document",
        right_on="document_id", how="left", validate="many_to_one")
    rows = []
    for field in FIELDS:
        bank = pd.read_parquet(args.banks / f"{field}.parquet")
        audit = pd.read_parquet(args.output / field / "audit.parquet")
        for name, weights, constant in (
            ("fusion_title75", (0.75, 0.25), 60), ("fusion_equal", (0.5, 0.5), 60),
            ("fusion_claim75", (0.25, 0.75), 60), ("fusion_top_heavy", (0.5, 0.5), 10),
        ):
            audit[name] = [fuse((title, claim), weights, constant)
                           for title, claim in zip(audit.title_expanded, audit.claim_expanded)]
        joined = refs.loc[refs.field.eq(field)].merge(
            bank.reset_index(names="ref_row").drop(columns="field"), on="application_number",
            how="left", suffixes=("_citation", "_index"), validate="many_to_one")
        query_date = joined.filing_date_citation
        candidate = (joined.nonempty.eq(True) & joined.public_date_citation.lt(query_date)
                     & joined.public_date_index.lt(query_date) & joined.filing_date_index.lt(query_date))
        for name in audit.columns[1:]:
            years = 5 if name == "title_recent" else 60 if name == "title_long" else 15
            eligible = candidate & joined.filing_date_index.ge(query_date - pd.DateOffset(years=years))
            if name in ("title_hupd", "title_added"):
                eligible &= joined.source.eq("hupd") if name == "title_hupd" else joined.source.ne("hupd")
            rank = {app: {row: pos for pos, row in enumerate(indices, 1)}
                    for app, indices in zip(audit.application_number, audit[name])}
            found = np.array([rank[app].get(int(ref), 101) if ok else 101
                              for app, ref, ok in zip(joined.app_id, joined.ref_row, eligible)])
            for block in ("pre", "post"):
                use = joined.block.eq(block).to_numpy()
                rows.append(dict(method=name, block=block, cited=int(use.sum()), eligible=int((eligible & use).sum()),
                                 hits10=int((found[use] <= 10).sum()), hits100=int((found[use] <= 100).sum())))
    report = pd.DataFrame(rows).groupby(["method", "block"], as_index=False).sum()
    for k in (10, 100):
        report[f"recall{k}"] = report[f"hits{k}"] / report.cited
        report[f"eligible_recall{k}"] = report[f"hits{k}"] / report.eligible
    report.to_csv(args.output / "neighborhood_audit.csv", index=False)
    print(report.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
