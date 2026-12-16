"""02_data_checks audit migrated from notebook code. Requires the original local data inputs."""

from patent_novelty.config import ROOT

def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    (ROOT / "results" / "diagnostics").mkdir(parents=True, exist_ok=True)
    import pandas as pd
    m = pd.read_feather((ROOT / "data/raw/hupd_metadata_2022-02-22.feather"), columns=["filing_date"])
    d = pd.to_datetime(m["filing_date"])
    print(d.dt.year.value_counts().sort_index())
    print(d[d.dt.year == 2018].dt.month.value_counts().sort_index())

    print(d[d.dt.year == 2017].dt.month.value_counts().sort_index())
    print(d[d.dt.year == 2016].dt.month.value_counts().sort_index())

    cols = ["filing_date", "main_ipcr_label", "small_entity_indicator", "continuation", "foreign"]
    m2 = pd.read_feather((ROOT / "data/raw/hupd_metadata_2022-02-22.feather"), columns=cols)
    m2["year"] = pd.to_datetime(m2["filing_date"]).dt.year
    m2["field"] = m2["main_ipcr_label"].str[:4]
    s = m2[m2["year"].isin([2015, 2016, 2017])]

    ours = s[s["field"].isin(["G06F", "H01L", "A61K"])]
    print(pd.crosstab(ours["field"], ours["year"]))                                     # counts in our fields
    print(pd.crosstab(s["year"], s["small_entity_indicator"], normalize="index").round(3))
    print(pd.crosstab(s["year"], s["continuation"], normalize="index").round(3))
    print(pd.crosstab(s["year"], s["foreign"], normalize="index").round(3))

    import os
    from pyUSPTO import OARejectionsClient, USPTOConfig

    config = USPTOConfig(api_key=os.environ["USPTO_API_KEY"])
    client = OARejectionsClient(config=config)

    r = client.search(patent_application_number_q="12190351", rows=5)
    print(r.count)
    print(r)

    from functools import lru_cache
    import time
    import pandas as pd

    @lru_cache(maxsize=None)
    def api_actions(app):
        """API rejection data for one application: one row per office action letter."""
        r = client.search(patent_application_number_q=app, rows=500)
        if not r.docs:
            return pd.DataFrame(columns=["date", "doc", "has_rej_102", "has_rej_103"])
        df = pd.DataFrame([vars(d) for d in r.docs])
        df["date"] = pd.to_datetime(df["submission_date"]).dt.tz_localize(None).dt.normalize()
        df["doc"] = df["legacy_document_code_identifier"]
        return df.groupby(["date", "doc"])[["has_rej_102", "has_rej_103"]].max().reset_index()

    print(api_actions("12190351"))

    oa = pd.read_csv((ROOT / "data/raw/office_actions.csv.zip"),
                     usecols=["app_id", "mail_dt", "document_cd", "rejection_102", "rejection_103"])
    oa["app_id"] = oa["app_id"].astype(str).str.zfill(8)
    oa["mail_dt"] = pd.to_datetime(oa["mail_dt"], errors="coerce")
    print("Latest letter in research dataset:", oa["mail_dt"].max())

    sample = oa[(oa["document_cd"] == "CTNF") & oa["mail_dt"].dt.year.between(2014, 2016)].sample(30, random_state=0)

    rows, t0 = [], time.time()
    for _, a in sample.iterrows():
        api = api_actions(a["app_id"])
        close = api[(api["date"] - a["mail_dt"]).abs() <= pd.Timedelta(days=3)]   # same letter, allow small date differences
        rows.append({"found": len(close) > 0,
                     "ds_102": bool(a["rejection_102"]), "ds_103": bool(a["rejection_103"]),
                     "api_102": bool(close["has_rej_102"].max()) if len(close) else None,
                     "api_103": bool(close["has_rej_103"].max()) if len(close) else None})
    res = pd.DataFrame(rows)
    print(f"Speed: {(time.time() - t0) / len(sample):.2f} s per application")
    print("Letters found in API:", res["found"].mean())
    ok = res[res["found"]]
    print("Agreement 102:", (ok["ds_102"] == ok["api_102"]).mean())
    print("Agreement 103:", (ok["ds_103"] == ok["api_103"]).mean())

    meta = pd.read_feather((ROOT / "data/raw/hupd_metadata_2022-02-22.feather"),
                           columns=["application_number", "filing_date", "main_ipcr_label"])
    meta["application_number"] = meta["application_number"].astype(str).str.zfill(8)
    meta["year"] = pd.to_datetime(meta["filing_date"]).dt.year
    meta["field"] = meta["main_ipcr_label"].str[:4]

    cand = meta[(meta["year"] == 2016) & meta["field"].isin(["G06F", "H01L", "A61K"])
                & ~meta["application_number"].isin(oa["app_id"])].sample(30, random_state=0)

    first = []
    for app in cand["application_number"]:
        api = api_actions(app)
        ctnf = api[api["doc"] == "CTNF"]
        first.append(ctnf["date"].min() if len(ctnf) else pd.NaT)
    first = pd.Series(first)
    print("Found:", first.notna().sum(), "of 30")
    print(first.dt.to_period("M").value_counts().sort_index())

    def api_letter_detail(app):
        r = client.search(patent_application_number_q=app, rows=500)
        if not r.docs:
            return pd.DataFrame()
        df = pd.DataFrame([vars(d) for d in r.docs])
        df["date"] = pd.to_datetime(df["submission_date"]).dt.tz_localize(None).dt.normalize()
        df["sec102_row"] = df["legal_section_code"].astype(str).str.startswith("102")
        return df.groupby("date").agg(api_102=("has_rej_102", "max"),
                                      api_103=("has_rej_103", "max"),
                                      api_102_rows=("sec102_row", "max")).reset_index()

    flags = ["header_missing", "fp_missing", "rejection_fp_mismatch", "closing_missing"]
    oa_f = pd.read_csv((ROOT / "data/raw/office_actions.csv.zip"),
                       usecols=["app_id", "mail_dt", "document_cd", "rejection_102", "rejection_103"] + flags)
    oa_f["app_id"] = oa_f["app_id"].astype(str).str.zfill(8)
    oa_f["mail_dt"] = pd.to_datetime(oa_f["mail_dt"], errors="coerce")
    oa_f["any_flag"] = oa_f[flags].fillna(0).astype(bool).any(axis=1)

    big = oa_f[(oa_f["document_cd"] == "CTNF") & oa_f["mail_dt"].dt.year.between(2014, 2016)].sample(300, random_state=1)

    rows = []
    for _, a in big.iterrows():
        api = api_letter_detail(a["app_id"])
        if len(api) == 0:
            continue
        close = api[(api["date"] - a["mail_dt"]).abs() <= pd.Timedelta(days=3)]
        if len(close) == 0:
            continue
        rows.append({"ds_102": bool(a["rejection_102"]), "ds_103": bool(a["rejection_103"]),
                     "api_102": bool(close["api_102"].max()), "api_103": bool(close["api_103"].max()),
                     "api_102_rows": bool(close["api_102_rows"].max()), "flag": a["any_flag"]})
    cmp = pd.DataFrame(rows)

    print("Matched letters:", len(cmp))
    print("\n§102: research dataset (rows) vs API flag (columns)")
    print(pd.crosstab(cmp["ds_102"], cmp["api_102"]))
    print("\nAgreement 102 (flag):", (cmp["ds_102"] == cmp["api_102"]).mean().round(3))
    print("Agreement 102 (claim rows):", (cmp["ds_102"] == cmp["api_102_rows"]).mean().round(3))
    print("Agreement 103:", (cmp["ds_103"] == cmp["api_103"]).mean().round(3))
    print("\nAgreement 102 by parsing flag:")
    print(cmp.groupby("flag").apply(lambda g: (g["ds_102"] == g["api_102"]).mean()).round(3))

    @lru_cache(maxsize=None)
    def api_rows(app):
        r = client.search(patent_application_number_q=app, rows=500)
        if not r.docs:
            return pd.DataFrame()
        df = pd.DataFrame([vars(d) for d in r.docs])
        df["date"] = pd.to_datetime(df["submission_date"]).dt.tz_localize(None).dt.normalize()
        return df

    rows, examples = [], []
    for _, a in big.iterrows():
        df = api_rows(a["app_id"])
        if len(df) == 0:
            continue
        close = df[(df["date"] - a["mail_dt"]).abs() <= pd.Timedelta(days=3)]
        if len(close) == 0:
            continue
        is102 = close["legal_section_code"].astype(str).str.startswith("102")
        rejected102 = (is102 & (close["action_type_category"] == "rejected")).any()
        rows.append({"ds_102": bool(a["rejection_102"]),
                     "api_102_flag": bool(close["has_rej_102"].max()),
                     "api_102_rejected": bool(rejected102)})
        if bool(close["has_rej_102"].max()) and not a["rejection_102"]:
            examples.append(close[["legal_section_code", "action_type_category", "paragraph_number"]])

    cmp2 = pd.DataFrame(rows)
    print("Agreement 102 (API flag):          ", (cmp2["ds_102"] == cmp2["api_102_flag"]).mean().round(3))
    print("Agreement 102 (API, rejected only):", (cmp2["ds_102"] == cmp2["api_102_rejected"]).mean().round(3))
    print(pd.crosstab(cmp2["ds_102"], cmp2["api_102_rejected"]))

    ex = pd.concat(examples, ignore_index=True)
    print("\nIn the disagreeing letters, rows by section and type:")
    print(pd.crosstab(ex["legal_section_code"].astype(str), ex["action_type_category"].astype(str)))

    api_yes, ds_yes = [], []
    for _, a in big.iterrows():
        df = api_rows(a["app_id"])
        if len(df) == 0:
            continue
        close = df[(df["date"] - a["mail_dt"]).abs() <= pd.Timedelta(days=3)]
        if len(close) == 0:
            continue
        is102 = close["legal_section_code"].astype(str).str.startswith("102")
        rej = (is102 & (close["action_type_category"] == "rejected")).any()
        sub = close.loc[is102, ["legal_section_code", "action_type_category"]]
        if rej and not a["rejection_102"]:
            api_yes.append(sub)
        if a["rejection_102"] and not rej:
            ds_yes.append(close[["legal_section_code", "action_type_category"]])

    print("API says 102, dataset says no:")
    print(pd.concat(api_yes, ignore_index=True).value_counts())
    print("\nDataset says 102, API (rejected only) says no:")
    print(pd.concat(ds_yes, ignore_index=True).value_counts().head(15))

if __name__ == "__main__":
    main()
