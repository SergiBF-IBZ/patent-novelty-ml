"""Build the pre-AIA table or add post-AIA labels for a pooled baseline."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIELDS = {"G06F", "H01L", "A61K"}
AIA_CUTOFF = "2013-03-16"
PARSE_FLAGS = [
    "header_missing",
    "fp_missing",
    "rejection_fp_mismatch",
    "closing_missing",
]
REJECTION_COLUMNS = {"rejection_102": "y102", "rejection_103": "y103"}


def load_metadata(raw: Path, include_post: bool = False) -> pd.DataFrame:
    metadata = pd.read_feather(
        raw / "hupd_metadata_2022-02-22.feather",
        columns=[
            "application_number", "filing_date", "main_ipcr_label", "small_entity_indicator",
            "continuation", "foreign", "examiner_art_unit", "examiner_full_name",
        ],
    )
    metadata["field"] = metadata.pop("main_ipcr_label").str[:4]
    end = "2017-01-01" if include_post else AIA_CUTOFF
    in_period = metadata["filing_date"].between("2008-01-01", end, inclusive="left")
    cohort = metadata.loc[in_period & metadata["field"].isin(FIELDS)].copy()
    cohort["application_number"] = cohort["application_number"].astype("string").str.zfill(8)
    cohort["small_entity"] = cohort.pop("small_entity_indicator").map(
        {"SMALL": True, "MICRO": True, "UNDISCOUNTED": False}
    ).astype("boolean")

    names = cohort.pop("examiner_full_name").astype("string").str.strip()
    codes, _ = pd.factorize(names.replace("", pd.NA), sort=True)
    cohort["examiner_id"] = pd.Series(codes, dtype="Int64", index=cohort.index).replace(-1, pd.NA)
    post = cohort["filing_date"].ge(AIA_CUTOFF)
    year = cohort["filing_date"].dt.year
    cohort["block"] = "pre"
    cohort.loc[post, "block"] = "post"
    cohort["split"] = year.map(
        {2008: "train", 2009: "train", 2010: "train", 2011: "val", 2012: "test",
         2013: "test", 2014: "train", 2015: "val", 2016: "test"}
    )
    cohort.loc[post & year.eq(2013), "split"] = "train"
    return cohort


def load_first_actions(raw: Path, application_numbers: pd.Series) -> pd.DataFrame:
    flags = [*REJECTION_COLUMNS, *PARSE_FLAGS]
    fields = ["app_id", "ifw_number", "document_cd", "mail_dt"]
    dtypes = {**dict.fromkeys(fields, "string"), **dict.fromkeys(flags, "Int8")}
    chunks = pd.read_csv(
        raw / "office_actions.csv.zip",
        usecols=fields + flags,
        dtype=dtypes,
        chunksize=500_000,
    )
    candidates = []
    for chunk in chunks:
        ids = chunk["app_id"].str.zfill(8)
        mask = chunk["document_cd"].eq("CTNF") & ids.isin(application_numbers)
        candidates.append(chunk.loc[mask].assign(app_id=ids[mask]))

    actions = pd.concat(candidates, ignore_index=True)
    actions["mail_dt"] = pd.to_datetime(actions["mail_dt"], format="%Y-%m-%d")
    if actions["mail_dt"].isna().any():
        raise ValueError("A qualifying CTNF is missing its mailing date")
    first = (
        actions.sort_values(["mail_dt", "ifw_number"], kind="stable")
        .drop_duplicates("app_id")
        .copy()
    )
    if not first[flags].isin([0, 1]).all().all():
        raise ValueError("First CTNF rejection or parsing flags contain non-binary values")
    first["parse_flag"] = first[PARSE_FLAGS].eq(1).any(axis=1)
    first["label_source"] = "research_dataset"
    return first.rename(
        columns={"app_id": "application_number", "mail_dt": "first_action_date", **REJECTION_COLUMNS}
    )[["application_number", "first_action_date", "y102", "y103", "parse_flag", "label_source"]]


def load_api_labels(path: Path) -> pd.DataFrame:
    columns = ["application_number", "first_action_date", "y102", "y103", "parse_flag"]
    labels = pd.read_parquet(path, columns=columns)
    ids = labels["application_number"].astype("string").str.zfill(8)
    if not ids.str.fullmatch(r"[0-9]{8}").fillna(False).all() or not ids.is_unique:
        raise ValueError("Post-AIA labels must have unique, valid application numbers")
    if not labels[["y102", "y103", "parse_flag"]].isin([0, 1]).all().all():
        raise ValueError("Post-AIA targets and parsing flags must be binary")
    labels["application_number"] = ids
    labels["first_action_date"] = pd.to_datetime(labels["first_action_date"])
    if labels["first_action_date"].isna().any():
        raise ValueError("Post-AIA labels are missing first action dates")
    labels["parse_flag"] = labels["parse_flag"].astype(bool)
    return labels.assign(label_source="api")


def build_applications(
    raw: Path, output: Path, *, provisional_post: bool = False, api_labels: Path | None = None
) -> None:
    cohort = load_metadata(raw, include_post=provisional_post or api_labels is not None)
    research = cohort if api_labels is None else cohort.loc[cohort["block"].eq("pre")]
    labels = load_first_actions(raw, research["application_number"])
    if api_labels is not None:
        post_ids = cohort.loc[cohort["block"].eq("post"), "application_number"]
        api = load_api_labels(api_labels)
        post = api.loc[api["application_number"].isin(post_ids)]
        if post.empty:
            raise ValueError("The API labels do not match any post-AIA applications")
        labels = pd.concat([labels, post], ignore_index=True)

    matched = cohort.merge(labels, on="application_number", validate="one_to_one")
    # An earlier letter cannot be valid for this filing. Keep the label unknown
    # for these applications rather than substituting a later office action.
    invalid_date = matched["first_action_date"].lt(matched["filing_date"])
    applications = matched.loc[~invalid_date]
    if applications.empty:
        raise ValueError("No applications have a valid first non-final action")

    summary = applications.groupby(["block", "split", "field"]).agg(
        n=("application_number", "size"),
        y102_rate=("y102", "mean"),
        y103_rate=("y103", "mean"),
        parse_flag_rate=("parse_flag", "mean"),
    )
    print(summary.round(4).to_string())
    eligible = cohort.groupby(["block", cohort["filing_date"].dt.year.rename("filing_year")]).size()
    labeled = applications.groupby(
        ["block", applications["filing_date"].dt.year.rename("filing_year")]
    ).size()
    coverage = eligible.rename("eligible").to_frame().join(labeled.rename("labeled")).fillna(0)
    coverage["labeled_pct"] = (100 * coverage["labeled"] / coverage["eligible"]).round(2)
    print("\nCoverage by filing year")
    print(coverage.to_string())
    print(f"{len(cohort) - len(matched):,} applications had no observed first non-final action.")
    print(f"{invalid_date.sum():,} first actions dated before filing were excluded.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        applications.to_parquet(staged, index=False)
        staged.replace(output)
    print(f"Wrote {len(applications):,} applications to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--provisional-post", action="store_true", help="use the Research Dataset in both periods")
    source.add_argument("--api-labels", type=Path, help="use the supplied post-AIA API labels")
    args = parser.parse_args()
    name = "applications_pre_aia.parquet"
    if args.provisional_post:
        name = "applications_pooled_provisional.parquet"
    if args.api_labels:
        name = "applications.parquet"
    output = args.output or ROOT / "data" / "processed" / name
    build_applications(args.raw, output, provisional_post=args.provisional_post, api_labels=args.api_labels)


if __name__ == "__main__":
    main()
