"""Build Fleming (2001) familiarity scores for patent applications.

Familiarity measures how often each pair of an application's IPC subclasses
has previously co-occurred in granted patents. High familiarity means the
combination is well-trodden; low familiarity signals novelty.

For each application with subclasses {s1, s2, ...}, and every unordered
pair (a, b) of them, using PatentsView granted patents filed *strictly before*
the application whose IPC subclasses include both a and b:

  - count       = number of such prior patents (undecayed)
  - decay_count = sum over those patents of exp(-(t_app - t_prior) / 5 years),
                  Fleming's (2001, eq. 4) knowledge-loss weighting

Scores (all on log(x + 1)):
  - familiarity_mean_log       = mean over pairs of log(count + 1)
  - familiarity_min_log        = min  over pairs of log(count + 1)
  - familiarity_decay_mean_log = mean over pairs of log(decay_count + 1)
  - familiarity_decay_min_log  = min  over pairs of log(decay_count + 1)
  - n_subclasses               = number of distinct 4-character IPC subclasses

Applications with fewer than 2 subclasses get NaN for the log scores.
See docs/decisions.md for every difference from Fleming (2001).

Comparison pool: PatentsView granted US patents with IPC classifications at
grant and filing dates 1976-2016; only patents filed strictly before the
application's filing date count.

Usage (from the repository root):
    python src/build_familiarity.py
    python src/build_familiarity.py --limit 500   # test on first 500 applications
    python src/build_familiarity.py --output data/features/familiarity.parquet
"""

import argparse
import math
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# Fleming (2001): "I set the time constant of knowledge loss at five years."
DECAY_YEARS = 5.0
DAYS_PER_YEAR = 365.25
TAU_DAYS = DECAY_YEARS * DAYS_PER_YEAR
EPOCH = np.datetime64("1976-01-01", "D")  # reference day; start of the pool

SUBCLASS_PATTERN = r"[A-H][0-9]{2}[A-Z]"


# ── PatentsView helpers ───────────────────────────────────────────────────────

def load_patentsview_pool(raw: Path) -> pd.DataFrame:
    """Return (patent_id, filing_date, subclass_code) for granted patents 1976-2016.

    subclass_code is the 4-character IPC code (section + 2-digit class +
    subclass letter), e.g. 'G06F'. PatentsView stores about 28% of ipc_class
    values without the leading zero ('6' instead of '06'), so the class is
    zero-padded before concatenation. Codes that are still not valid IPC
    subclasses are dropped. One row per (patent_id, subclass_code).
    """
    with zipfile.ZipFile(raw / "g_ipc_at_issue.tsv.zip") as z:
        with z.open(z.namelist()[0]) as f:
            ipc = pd.read_csv(
                f, sep="\t",
                usecols=["patent_id", "section", "ipc_class", "subclass"],
                dtype=str, low_memory=False,
            )
    ipc = ipc.dropna(subset=["section", "ipc_class", "subclass"])
    ipc["subclass_code"] = (
        ipc["section"].str.strip().str.upper()
        + ipc["ipc_class"].str.strip().str.zfill(2)
        + ipc["subclass"].str.strip().str.upper()
    )
    valid = ipc["subclass_code"].str.fullmatch(SUBCLASS_PATTERN)
    print(f"IPC rows: {len(ipc):,}; dropped {(~valid).sum():,} with invalid subclass codes")
    ipc = ipc.loc[valid, ["patent_id", "subclass_code"]].drop_duplicates()

    with zipfile.ZipFile(raw / "g_application.tsv.zip") as z:
        with z.open(z.namelist()[0]) as f:
            app = pd.read_csv(
                f, sep="\t",
                usecols=["patent_id", "filing_date"],
                dtype=str, low_memory=False,
            )
    app["filing_date"] = pd.to_datetime(app["filing_date"], errors="coerce")
    app = app.dropna(subset=["filing_date"])
    app = app[app["filing_date"].dt.year.between(1976, 2016)]
    # One filing date per patent, so each patent is one event per pair.
    app = app.sort_values("filing_date").drop_duplicates("patent_id")

    pool = ipc.merge(app, on="patent_id", how="inner")
    print(f"PatentsView pool: {pool['patent_id'].nunique():,} granted patents, "
          f"{pool['subclass_code'].nunique():,} unique subclasses")
    return pool[["patent_id", "filing_date", "subclass_code"]]


def build_pair_history(pool: pd.DataFrame) -> dict:
    """Return {(sub_a, sub_b): (days, cum_weight)}.

    days       : sorted int32 array of filing days (since EPOCH), one entry per
                 prior patent carrying both subclasses (one event per patent).
    cum_weight : cumulative sum of exp(days / TAU_DAYS), aligned with days.

    For an application filed on day d, with k = searchsorted(days, d, 'left')
    patents filed strictly before d:
        count       = k
        decay_count = exp(-d / TAU_DAYS) * cum_weight[k - 1]   (0 if k == 0)
    """
    left = pool.rename(columns={"subclass_code": "sub_a"})
    right = pool[["patent_id", "subclass_code"]].rename(columns={"subclass_code": "sub_b"})
    pairs = left.merge(right, on="patent_id")
    pairs = pairs[pairs["sub_a"] < pairs["sub_b"]]
    # pool is unique on (patent_id, subclass) and patent_id has one filing date,
    # so (patent_id, sub_a, sub_b) is already unique: one event per patent per pair.
    pairs["day"] = (
        pairs["filing_date"].values.astype("datetime64[D]") - EPOCH
    ).astype(np.int32)
    pairs = pairs[["sub_a", "sub_b", "day"]].sort_values(["sub_a", "sub_b", "day"])

    sub_a = pairs["sub_a"].to_numpy()
    sub_b = pairs["sub_b"].to_numpy()
    days = pairs["day"].to_numpy()
    weights = np.exp(days / TAU_DAYS)

    starts = np.flatnonzero(
        np.r_[True, (sub_a[1:] != sub_a[:-1]) | (sub_b[1:] != sub_b[:-1])]
    )
    ends = np.r_[starts[1:], len(days)]

    history = {}
    for s, e in zip(starts, ends):
        history[(sub_a[s], sub_b[s])] = (days[s:e], np.cumsum(weights[s:e]))

    print(f"Pair history: {len(history):,} unique subclass pairs, "
          f"{len(days):,} pair events")
    return history


# ── Application-level scoring ─────────────────────────────────────────────────

def _subclasses_from_ipcr(raw_labels) -> list[str]:
    """Extract 4-character IPC subclass codes from an ipcr_labels value.

    Accepts a Python list of strings or a single string (comma- or pipe-separated).
    Returns a deduplicated list of 4-character codes like ['G06F', 'H01L'].
    """
    if isinstance(raw_labels, (list, tuple, np.ndarray)):
        tokens = list(raw_labels)
    elif isinstance(raw_labels, str):
        # HUPD ipcr_labels uses ", " as separator (e.g. "C07D21378, A61K314415")
        tokens = [t.strip() for t in raw_labels.replace("|", ",").split(",")]
    else:
        return []
    codes = []
    for token in tokens:
        code = str(token).strip()[:4].upper()
        if len(code) == 4 and code[0].isalpha() and code[1:3].isdigit() and code[3].isalpha():
            codes.append(code)
    return list(dict.fromkeys(codes))  # deduplicate, preserve order


def score_application(subclasses: list[str], filing_date, pair_history: dict) -> tuple:
    """Return (mean_log, min_log, decay_mean_log, decay_min_log, n_subclasses)."""
    subs = sorted(set(subclasses))
    n = len(subs)
    if n < 2:
        return None, None, None, None, n

    d = int((np.datetime64(filing_date, "D") - EPOCH).astype(np.int64))
    scale = math.exp(-d / TAU_DAYS)

    log_counts, log_decay = [], []
    for i in range(n):
        for j in range(i + 1, n):
            entry = pair_history.get((subs[i], subs[j]))
            count, decay = 0, 0.0
            if entry is not None:
                days, cum_weight = entry
                count = int(np.searchsorted(days, d, side="left"))
                if count > 0:
                    decay = scale * float(cum_weight[count - 1])
            log_counts.append(math.log(count + 1))
            log_decay.append(math.log(decay + 1))

    return (
        float(np.mean(log_counts)), float(min(log_counts)),
        float(np.mean(log_decay)), float(min(log_decay)),
        n,
    )


# ── Main pipeline ─────────────────────────────────────────────────────────────

def load_applications(root: Path) -> pd.DataFrame:
    """Load application_number, filing_date, and subclasses.

    Tries data/processed/applications.parquet first. Falls back to the HUPD
    metadata feather if the parquet is missing or lacks ipcr_labels.
    """
    processed = root / "data" / "processed" / "applications.parquet"
    if processed.exists():
        apps = pd.read_parquet(processed, columns=None)
        if "ipcr_labels" in apps.columns:
            apps["filing_date"] = pd.to_datetime(apps["filing_date"])
            apps["subclasses"] = apps["ipcr_labels"].apply(_subclasses_from_ipcr)
            print(f"Loaded {len(apps):,} applications from processed table (ipcr_labels).")
            return apps[["application_number", "filing_date", "subclasses"]]

    # Fallback: HUPD metadata feather. Use ipcr_labels (all subclasses per app).
    feather = root / "data" / "raw" / "hupd_metadata_2022-02-22.feather"
    apps = pd.read_feather(
        feather,
        columns=["application_number", "filing_date", "ipcr_labels"],
    )
    apps["filing_date"] = pd.to_datetime(apps["filing_date"])
    apps["subclasses"] = apps["ipcr_labels"].apply(_subclasses_from_ipcr)
    print(f"Loaded {len(apps):,} applications from HUPD metadata feather (ipcr_labels).")
    return apps[["application_number", "filing_date", "subclasses"]]


SCORE_COLUMNS = [
    "familiarity_mean_log",
    "familiarity_min_log",
    "familiarity_decay_mean_log",
    "familiarity_decay_min_log",
]


def build_familiarity(root: Path, raw: Path, output: Path, limit: int | None = None) -> None:
    print("Loading PatentsView comparison pool …")
    pool = load_patentsview_pool(raw)

    print("Building pair co-occurrence history …")
    pair_history = build_pair_history(pool)
    del pool

    print("Loading applications …")
    apps = load_applications(root)
    apps["application_number"] = apps["application_number"].astype(str).str.zfill(8)
    apps = apps.dropna(subset=["filing_date"])
    apps = apps.sort_values("filing_date").reset_index(drop=True)

    if limit is not None:
        apps = apps.head(limit)
        print(f"Running on first {limit} applications (--limit).")

    print(f"Scoring {len(apps):,} applications …")
    records = []
    for i, row in enumerate(apps.itertuples(index=False)):
        mean_log, min_log, dmean_log, dmin_log, n_sub = score_application(
            row.subclasses, row.filing_date, pair_history
        )
        records.append({
            "application_number": row.application_number,
            "familiarity_mean_log": mean_log,
            "familiarity_min_log": min_log,
            "familiarity_decay_mean_log": dmean_log,
            "familiarity_decay_min_log": dmin_log,
            "n_subclasses": n_sub,
        })
        if (i + 1) % 100_000 == 0:
            print(f"  {i + 1:,} / {len(apps):,}")

    result = pd.DataFrame(records)
    result["application_number"] = result["application_number"].astype("string")
    for col in SCORE_COLUMNS:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    result["n_subclasses"] = result["n_subclasses"].astype("Int64")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        result.to_parquet(staged, index=False)
        staged.replace(output)

    n_scored = result["familiarity_mean_log"].notna().sum()
    print(
        f"Done: {len(result):,} applications, {n_scored:,} with ≥2 subclasses scored "
        f"→ {output}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "data" / "features" / "familiarity.parquet",
    )
    parser.add_argument("--limit", type=int, default=None,
                        help="score only the first N applications (quick test)")
    args = parser.parse_args()
    build_familiarity(ROOT, args.raw, args.output, args.limit)


if __name__ == "__main__":
    main()
