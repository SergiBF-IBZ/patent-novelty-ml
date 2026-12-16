"""04_patentsview_validation audit migrated from notebook code. Requires the original local data inputs."""

from patent_novelty.config import ROOT

def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    (ROOT / "results" / "diagnostics").mkdir(parents=True, exist_ok=True)
    import zipfile

    import pandas as pd
    from patent_novelty.diagnostics.output import display

    from patent_novelty.config import ROOT as root

    RAW = root / "data" / "raw"

    # Columns: app_id, citation_pat_pgpub_id, parsed, ifw_number, action_type,
    #          action_subtype, form892, form1449, citation_in_oa
    citations = pd.read_csv(RAW / "citations.csv", dtype=str)

    print(f"{len(citations):,} rows")
    display(citations.head(3))

    # Columns: application_id, patent_id, patent_application_type, filing_date,
    #          series_code, rule_47_flag
    with zipfile.ZipFile(RAW / "g_application.tsv.zip") as z:
        with z.open(z.namelist()[0]) as f:
            g_app = pd.read_csv(f, sep="\t", dtype=str, low_memory=False)

    g_app["filing_date"] = pd.to_datetime(g_app["filing_date"], errors="coerce")
    g_app["filing_year"] = g_app["filing_date"].dt.year

    # Some older records have malformed dates (e.g. "1074-08-14" parsed as year 1074
    # instead of 1974). All downstream use filters to 1976–2016.
    g_app_valid = g_app[(g_app["filing_year"] >= 1976) & (g_app["filing_year"] <= 2016)]

    summary_app = pd.DataFrame({
        "Total rows": [len(g_app)],
        "Valid rows (1976–2016)": [len(g_app_valid)],
        "Filing year min (valid)": [int(g_app_valid["filing_year"].min())],
        "Filing year max (valid)": [int(g_app_valid["filing_year"].max())],
    }, index=["g_application"])
    display(summary_app)

    # Columns: patent_id, ipc_sequence, classification_level, section, ipc_class,
    #          subclass, main_group, subgroup, classification_value,
    #          classification_status, classification_data_source,
    #          action_date, ipc_version_indicator
    with zipfile.ZipFile(RAW / "g_ipc_at_issue.tsv.zip") as z:
        with z.open(z.namelist()[0]) as f:
            g_ipc = pd.read_csv(f, sep="\t", dtype=str, low_memory=False)

    summary_ipc = pd.DataFrame({
        "Total rows": [len(g_ipc)],
        "Unique patents": [g_ipc["patent_id"].nunique()],
    }, index=["g_ipc_at_issue"])
    display(summary_ipc)

    merged = g_ipc.merge(g_app[["patent_id", "filing_year"]], on="patent_id", how="left")
    matched = merged["filing_year"].notna().sum()
    matched_valid = merged[(merged["filing_year"] >= 1976) & (merged["filing_year"] <= 2016)]

    summary_join = pd.DataFrame({
        "IPC rows": [len(merged)],
        "Rows with filing date": [matched],
        "Match rate (%)": [round(100 * matched / len(merged), 1)],
        "Valid rows (1976–2016)": [len(matched_valid)],
    }, index=["IPC ↔ applications"])
    display(summary_join)

if __name__ == "__main__":
    main()
