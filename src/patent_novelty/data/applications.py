"""Issue #2: build the shared applications table that every model reads.

Inputs : data/raw/hupd_metadata_2022-02-22.feather   (facts about each application)
         data/raw/office_actions.csv.zip             (pre-AIA labels, Research Dataset)
         data/processed/labels_post_aia.parquet      (post-AIA labels, USPTO API, issue #1)
Output : data/processed/applications.parquet
         one row per labelled application in our fields (G06F, H01L, A61K):
         application_number, filing_date, filing_year, field, block, split,
         y102, y103, parse_flag, label_source, first_action_date,
         examiner_id, art_unit, small_entity, continuation, foreign

Design (docs/decisions.md):
- block "pre" : filed 2008-01-01 to 2013-03-15 -> labels from the Research Dataset
  train 2008-2010, val 2011, test 2012-01-01 to 2013-03-15
- block "post": filed 2013-03-16 to 2016-12-31 -> labels from the API
  train 2013-03-16 to 2014-12-31, val 2015, test 2016
- first action = first non-final office action (CTNF) of each application
- examiner names are replaced by anonymous IDs (never saved)
"""

import numpy as np
import pandas as pd

from patent_novelty.config import ROOT
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIELDS = ["G06F", "H01L", "A61K"]
AIA_DATE = pd.Timestamp("2013-03-16")
RD_FLAGS = ["header_missing", "fp_missing", "rejection_fp_mismatch", "closing_missing"]

# 1. Facts about each application (HUPD metadata), only our fields and years
cols = ["application_number", "filing_date", "main_ipcr_label", "examiner_full_name",
        "examiner_art_unit", "small_entity_indicator", "continuation", "foreign"]

def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    meta = pd.read_feather(RAW / "hupd_metadata_2022-02-22.feather", columns=cols)
    meta["application_number"] = meta["application_number"].astype(str).str.zfill(8)
    meta["filing_date"] = pd.to_datetime(meta["filing_date"])
    meta["field"] = meta["main_ipcr_label"].str[:4]
    meta = meta[meta["field"].isin(FIELDS)
                & meta["filing_date"].between("2008-01-01", "2016-12-31")].copy()
    meta["block"] = np.where(meta["filing_date"] < AIA_DATE, "pre", "post")
    print(f"Applications in our fields, filed 2008-2016: {len(meta):,}")

    # 2. Pre-AIA labels: first non-final letter in the Research Dataset
    oa = pd.read_csv(RAW / "office_actions.csv.zip",
                     usecols=["app_id", "ifw_number", "document_cd", "mail_dt",
                              "rejection_102", "rejection_103"] + RD_FLAGS,
                     dtype={"app_id": str, "ifw_number": str, "document_cd": str})
    oa["app_id"] = oa["app_id"].str.zfill(8)
    oa["mail_dt"] = pd.to_datetime(oa["mail_dt"], errors="coerce")
    pre_apps = set(meta.loc[meta["block"] == "pre", "application_number"])
    first_rd = (oa[(oa["document_cd"] == "CTNF") & oa["app_id"].isin(pre_apps) & oa["mail_dt"].notna()]
                .sort_values(["mail_dt", "ifw_number"])
                .drop_duplicates("app_id"))
    pre_labels = pd.DataFrame({
        "application_number": first_rd["app_id"],
        "first_action_date": first_rd["mail_dt"],
        "y102": (first_rd["rejection_102"].fillna(0).astype(float) > 0).astype(int),
        "y103": (first_rd["rejection_103"].fillna(0).astype(float) > 0).astype(int),
        "parse_flag": first_rd[RD_FLAGS].fillna(0).astype(float).gt(0).any(axis=1),
        "label_source": "research_dataset",
    })

    # 3. Post-AIA labels from issue #1 (only applications filed on or after 16 March 2013)
    post_labels = pd.read_parquet(PROCESSED / "labels_post_aia.parquet")
    post_apps = set(meta.loc[meta["block"] == "post", "application_number"])
    post_labels = post_labels[post_labels["application_number"].isin(post_apps)]

    labels = pd.concat([pre_labels, post_labels], ignore_index=True)
    apps = meta.merge(labels, on="application_number", how="inner", validate="one_to_one")

    # 4. Splits by filing date
    d = apps["filing_date"]
    apps["split"] = np.select(
        [
            (apps["block"] == "pre") & (d < "2011-01-01"),
            (apps["block"] == "pre") & (d < "2012-01-01"),
            (apps["block"] == "pre"),
            (apps["block"] == "post") & (d < "2015-01-01"),
            (apps["block"] == "post") & (d < "2016-01-01"),
            (apps["block"] == "post"),
        ],
        ["train", "val", "test", "train", "val", "test"],
        default="none",
    )
    apps["filing_year"] = d.dt.year

    # 5. Controls, with examiner names replaced by anonymous IDs
    apps["examiner_id"] = pd.factorize(apps["examiner_full_name"])[0]   # -1 = examiner unknown
    apps = apps.rename(columns={"examiner_art_unit": "art_unit", "small_entity_indicator": "small_entity"})

    keep = ["application_number", "filing_date", "filing_year", "field", "block", "split",
            "y102", "y103", "parse_flag", "label_source", "first_action_date",
            "examiner_id", "art_unit", "small_entity", "continuation", "foreign"]
    apps = apps[keep].sort_values("filing_date").reset_index(drop=True)
    apps.to_parquet(PROCESSED / "applications.parquet", index=False)
    print(f"Saved {len(apps):,} labelled applications to {PROCESSED / 'applications.parquet'}")

    # 6. Checks for issue #2
    print("\nLabelled share by block (labelled / in scope):")
    print((apps.groupby("block").size() / meta.groupby("block").size()).round(3))
    print("\nApplications by block, split and field:")
    print(pd.crosstab([apps["block"], apps["split"]], apps["field"], margins=True))
    print("\nLabel rates by block and split:")
    print(apps.groupby(["block", "split"])[["y102", "y103", "parse_flag"]].mean().round(3))
    print("\nExaminers:", apps["examiner_id"].nunique(), "| unknown examiner:", (apps["examiner_id"] == -1).sum())
    print("Controls:", apps["small_entity"].value_counts().to_dict(), "| continuation share:",
          round(apps["continuation"].astype(float).mean(), 3), "| foreign share:", round(apps["foreign"].astype(float).mean(), 3))


if __name__ == "__main__":
    main()
