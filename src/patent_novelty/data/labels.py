"""Issue #1: build the post-AIA label table from the USPTO Office Action Rejection API download.

Input : data/api/rows_*.parquet   (one row per claim group of each examiner letter)
        data/api_targets.csv      (post-AIA applications in scope, with filing date and field)
Output: data/processed/labels_post_aia.parquet
        one row per application with a first non-final office action:
        application_number, first_action_date, y102, y103, parse_flag, label_source

Label rules (see patent_novelty.diagnostics.data_checks):
- first action = earliest non-final letter (document code CTNF) of each application
- y102 = at least one row in that letter with section 102 AND category "rejected"
  (the API's overall has_rej_102 flag also counts letters that only quote the 102 law text)
- y103 = same rule for section 103
- parse_flag = the API marked a reading problem in that letter (header, form paragraph or closing missing,
  or rejection / form paragraph mismatch)
"""

import pandas as pd

from patent_novelty.config import ROOT
API = ROOT / "data" / "api"
OUT = ROOT / "data" / "processed"
FLAGS = ["header_missing", "form_paragraph_missing", "reject_form_missmatch", "closing_missing"]

# 1. Read all downloaded batches into one table

def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pd.concat((pd.read_parquet(f) for f in sorted(API.glob("rows_*.parquet"))), ignore_index=True)
    rows["app"] = rows["app"].astype(str).str.zfill(8)
    print(f"API rows: {len(rows):,} for {rows['app'].nunique():,} applications")

    # 2. Keep only non-final letters (CTNF)
    ctnf = rows[rows["legacy_document_code_identifier"] == "CTNF"].copy()
    ctnf["date"] = pd.to_datetime(ctnf["submission_date"], utc=True).dt.tz_localize(None).dt.normalize()

    # 3. Keep only the rows of each application's first non-final letter
    first_date = ctnf.groupby("app")["date"].transform("min")
    first = ctnf[ctnf["date"] == first_date].copy()

    # 4. Row-level indicators, then one row per application
    section = first["legal_section_code"].astype(str)
    rejected = first["action_type_category"].astype(str) == "rejected"
    first["is102"] = section.str.startswith("102") & rejected
    first["is103"] = section.str.startswith("103") & rejected
    first["flag"] = first[FLAGS].fillna(0).astype(int).astype(bool).any(axis=1)

    labels = (first.groupby("app")
                   .agg(first_action_date=("date", "first"),
                        y102=("is102", "max"),
                        y103=("is103", "max"),
                        parse_flag=("flag", "max"))
                   .reset_index()
                   .rename(columns={"app": "application_number"}))
    labels[["y102", "y103"]] = labels[["y102", "y103"]].astype(int)
    labels["label_source"] = "api"

    labels.to_parquet(OUT / "labels_post_aia.parquet", index=False)
    print(f"Saved {len(labels):,} applications to {OUT / 'labels_post_aia.parquet'}")

    # 5. Checks for issue #1
    targets = pd.read_csv(ROOT / "data" / "api_targets.csv", dtype={"application_number": str})
    targets["application_number"] = targets["application_number"].str.zfill(8)
    targets["filing_year"] = pd.to_datetime(targets["filing_date"]).dt.year
    check = targets.merge(labels, on="application_number", how="left")

    print(f"\nApplications in scope: {len(targets):,}")
    print(f"With a first non-final action: {check['y102'].notna().sum():,}")
    print(f"Without one (no CTNF letter in the API): {check['y102'].isna().sum():,}")

    has = check[check["y102"].notna()]
    print("\nLabel rates by filing year:")
    print(has.groupby("filing_year")[["y102", "y103", "parse_flag"]].mean().round(3)
             .assign(n=has.groupby("filing_year").size()))
    print("\nLabel rates by field:")
    print(has.groupby("field")[["y102", "y103"]].mean().round(3).assign(n=has.groupby("field").size()))
    print("\nTime from filing to first action (months, median):",
          round(((has["first_action_date"] - pd.to_datetime(has["filing_date"])).dt.days / 30.4).median(), 1))


if __name__ == "__main__":
    main()
