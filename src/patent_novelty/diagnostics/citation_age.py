"""Measure filing-to-filing citation ages in the team's training cohorts."""

from pathlib import Path

import pandas as pd


FIELDS = {"A61K", "G06F", "H01L"}
TRAINING_END = "2015-01-01"
AIA_BOUNDARY = "2013-03-16"
CHUNK_ROWS = 500_000


def training_citations(raw: Path, metadata: pd.DataFrame) -> pd.DataFrame:
    dates = metadata["filing_date"]
    training = metadata.loc[
        metadata["main_ipcr_label"].str[:4].isin(FIELDS)
        & dates.between("2008-01-01", TRAINING_END, inclusive="left"),
        ["application_number", "filing_date"],
    ].rename(columns={"application_number": "app_id"})
    training["app_id"] = training["app_id"].str.zfill(8)
    actions = pd.read_csv(
        raw / "office_actions.csv.zip",
        usecols=["app_id", "ifw_number", "document_cd", "mail_dt"],
        dtype=str,
    )
    actions["app_id"] = actions["app_id"].str.zfill(8)
    first = (
        actions.loc[
            actions["document_cd"].eq("CTNF")
            & actions["app_id"].isin(training["app_id"])
            & actions["mail_dt"].notna()
        ]
        .sort_values(["mail_dt", "ifw_number"])
        .drop_duplicates("app_id")[["app_id", "ifw_number"]]
        .merge(training, on="app_id", validate="one_to_one")
    )
    # The pre-AIA test includes the early-2013 filings.
    first = first.loc[
        first["filing_date"].lt("2011-01-01") | first["filing_date"].ge(AIA_BOUNDARY)
    ].copy()
    first["block"] = first["filing_date"].lt(AIA_BOUNDARY).map(
        {True: "Pre-AIA", False: "Post-AIA (research dataset)"}
    )
    chunks = pd.read_csv(
        raw / "citations.csv.zip",
        usecols=["app_id", "ifw_number", "citation_in_oa", "parsed", "citation_pat_pgpub_id"],
        dtype=str,
        chunksize=CHUNK_ROWS,
    )
    records = []
    for chunk in chunks:
        selected = chunk.loc[chunk["citation_in_oa"].eq("1")].copy()
        selected["app_id"] = selected["app_id"].str.zfill(8)
        records.append(selected.merge(first, on=["app_id", "ifw_number"], validate="many_to_one"))
    citations = pd.concat(records, ignore_index=True)
    parsed = citations["parsed"].str.strip().str.upper()
    # The USPTO parsed field keeps country prefixes for foreign references.
    citations["document"] = parsed.str.extract(
        r"^((?:(?:D|RE|PP)?[0-9]{4,8}|20[0-9]{9}))(?:[A-Z][0-9])?$", expand=False
    )
    key = citations["document"].fillna(parsed).fillna(
        citations["citation_pat_pgpub_id"].str.strip().str.upper()
    )
    # Repeated citations to a document in the same letter count once.
    return citations.loc[~citations.assign(reference=key).duplicated(["app_id", "reference"])].copy()


def unique_dates(rows: pd.DataFrame) -> pd.Series:
    """Keep only identifiers with a single plausible filing date."""
    dates = rows.dropna().drop_duplicates()
    dates = dates.loc[dates["filing_date"].ge("1790-01-01")]
    return dates.drop_duplicates("document", keep=False).set_index("document")["filing_date"]


def citation_ages(raw: Path) -> pd.DataFrame:
    """Return one row per citation, with missing ages kept for the coverage audit."""
    metadata = pd.read_feather(
        raw / "hupd_metadata_2022-02-22.feather",
        columns=["application_number", "filing_date", "main_ipcr_label",
                 "publication_number", "earliest_pgpub_number", "patent_number"],
    )
    citations = training_citations(raw, metadata)
    documents = citations["document"].dropna().unique()

    publication_rows = []
    for column in ("publication_number", "earliest_pgpub_number"):
        ids = metadata[column].str.extract(r"^US(20[0-9]{9})(?:[A-Z][0-9])?(?:-\d{8})?$", expand=False)
        matches = ids.isin(documents)
        publication_rows.append(metadata.loc[matches, ["filing_date"]].assign(document=ids[matches]))
    publication_dates = unique_dates(pd.concat(publication_rows))

    grant_chunks = pd.read_csv(
        raw / "g_application.tsv.zip", sep="\t", usecols=["patent_id", "filing_date"],
        dtype=str, chunksize=CHUNK_ROWS,
    )
    grants = pd.concat(
        chunk.loc[chunk["patent_id"].isin(documents)] for chunk in grant_chunks
    ).rename(columns={"patent_id": "document"})
    grants["filing_date"] = pd.to_datetime(grants["filing_date"], format="%Y-%m-%d", errors="coerce")
    grant_dates = unique_dates(grants)
    hupd_grants = metadata.loc[
        metadata["patent_number"].isin(documents), ["patent_number", "filing_date"]
    ].rename(columns={"patent_number": "document"})
    grant_dates = grant_dates.combine_first(unique_dates(hupd_grants))
    citations["cited_filing_date"] = citations["document"].map(publication_dates.combine_first(grant_dates))
    days = (citations["filing_date"] - citations["cited_filing_date"]).dt.days
    citations["age_years"] = days.where(days.gt(0)) / 365.2425
    return citations[["app_id", "block", "document", "cited_filing_date", "age_years"]]
