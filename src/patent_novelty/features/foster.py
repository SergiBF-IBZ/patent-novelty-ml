"""Build the five Foster, Shi and Evans (2021) novelty measures.

Definitions follow Section 4.1 of Foster, Shi & Evans, "Surprise! Measuring
Novelty as Expectation Violation" (draft April 2021), with 4-character IPC
subclasses as components instead of USPC subclasses.

Prior knowledge for an application filed in year Y is the co-occurrence
network of IPC subclasses over PatentsView granted patents filed strictly
before 1 January of Y (one snapshot per filing year, so no later document
leaks in). Two subclasses are linked if they appear together in a patent; the
link weight w_kl is the number of such patents.

Measures (one column each in the output), for an application X with n_X
distinct subclasses:

  configurational  Median Hamming distance between X's binary subclass vector
                   and those of all prior patents whose main subclass equals
                   X's main subclass.
  structural       Number of X's subclass pairs whose two subclasses lie in
                   different Louvain communities of the network, divided by
                   n_X (paper eq. 2). 0 when n_X = 1.
  atypicality      Minus the 10th percentile of the z-scores of X's subclass
                   pairs, z_kl = (w_kl - E[w_kl]) / sigma(w_kl), with the
                   configuration-model approximation E[w_kl] = s_k s_l / m and
                   sigma(w_kl) = (s_k s_l / m) / (1 - 2 s_k s_l / m^2),
                   exactly as printed in the paper's footnote 17 (no square
                   root, so z is a relative deviation bounded below by -1).
                   (s_k = strength of k, m = total strength). NaN when n_X = 1.
  obscurity        -(1/n_X) * sum_k log(s_k + 1).
  peculiarity      n_X / sum_k (d_k / p_k), d_k = unweighted degree of k,
                   p_k = number of prior patents carrying k (Fleming &
                   Sorenson 2004).

Scope: applications whose main IPC subclass is G06F, H01L or A61K, filed
2008-2016 (the project scope). All choices are documented in docs/decisions.md.

Usage (from the repository root):
    python -m patent_novelty.features.foster
    python -m patent_novelty.features.foster --limit 500   # quick test
    python -m patent_novelty.features.foster --output data/features/foster.parquet
    python -m patent_novelty.features.foster --no-structural   # skip community detection
"""

import argparse
import math
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import louvain_communities
from scipy import sparse

from patent_novelty.config import ROOT
RAW = ROOT / "data" / "raw"
FIELDS = ("G06F", "H01L", "A61K")
YEARS = (2008, 2016)
POOL_YEARS = (1976, 2016)
SUBCLASS_PATTERN = r"[A-H][0-9]{2}[A-Z]"
LOUVAIN_SEED = 42
SCORE_COLUMNS = ["configurational", "structural", "atypicality", "obscurity", "peculiarity"]


# ── Data loading ──────────────────────────────────────────────────────────────

def parse_ipcr_labels(raw) -> list[str]:
    """Return deduplicated 4-char IPC subclass codes from an ipcr_labels value.

    Format: 'C07D21378, A61K314415' (comma-separated; first 4 chars = subclass).
    """
    if isinstance(raw, (list, tuple, np.ndarray)):
        tokens = [str(t) for t in raw]
    elif isinstance(raw, str):
        tokens = raw.replace("|", ",").split(",")
    else:
        return []
    codes = []
    for token in tokens:
        code = token.strip()[:4].upper()
        if (len(code) == 4 and code[0].isalpha()
                and code[1:3].isdigit() and code[3].isalpha()):
            codes.append(code)
    return list(dict.fromkeys(codes))


def load_patentsview_pool(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (rows, patents) for PatentsView granted patents filed 1976-2016.

    rows    : one row per (patent_id, subclass_code) with filing year.
    patents : one row per patent_id with filing year, main subclass (the
              ipc_sequence 0 entry) and key (its sorted subclasses joined by
              spaces).

    PatentsView stores about 28% of ipc_class values without the leading zero
    ('6' instead of '06'); the class is zero-padded before building the
    4-character code, and codes that are still not valid are dropped.
    """
    with zipfile.ZipFile(raw / "g_ipc_at_issue.tsv.zip") as z:
        with z.open(z.namelist()[0]) as f:
            ipc = pd.read_csv(
                f, sep="\t",
                usecols=["patent_id", "ipc_sequence", "section", "ipc_class", "subclass"],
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
    ipc = ipc.loc[valid, ["patent_id", "ipc_sequence", "subclass_code"]]
    ipc["ipc_sequence"] = pd.to_numeric(ipc["ipc_sequence"], errors="coerce")

    main = (ipc.sort_values("ipc_sequence")
               .drop_duplicates("patent_id")[["patent_id", "subclass_code"]]
               .rename(columns={"subclass_code": "main"}))
    rows = ipc[["patent_id", "subclass_code"]].drop_duplicates()
    del ipc

    with zipfile.ZipFile(raw / "g_application.tsv.zip") as z:
        with z.open(z.namelist()[0]) as f:
            app = pd.read_csv(f, sep="\t", usecols=["patent_id", "filing_date"],
                              dtype=str, low_memory=False)
    app["filing_date"] = pd.to_datetime(app["filing_date"], errors="coerce")
    app = app.dropna(subset=["filing_date"])
    app["year"] = app["filing_date"].dt.year.astype(np.int16)
    app = app[app["year"].between(*POOL_YEARS)]
    app = app.sort_values("filing_date").drop_duplicates("patent_id")[["patent_id", "year"]]

    rows = rows.merge(app, on="patent_id", how="inner")
    rows["subclass_code"] = rows["subclass_code"].astype("category")

    keys = (rows.sort_values("subclass_code")
                .groupby("patent_id", sort=False, observed=True)["subclass_code"]
                .agg(lambda s: " ".join(s.astype(str))))
    patents = (main.merge(app, on="patent_id", how="inner")
                   .merge(keys.rename("key"), left_on="patent_id", right_index=True))
    print(f"PatentsView pool: {len(patents):,} patents, "
          f"{rows['subclass_code'].nunique():,} unique subclasses")
    return rows, patents


def build_pair_events(rows: pd.DataFrame) -> pd.DataFrame:
    """Return (a, b, year): one row per patent per unordered subclass pair."""
    r = rows[["patent_id", "subclass_code", "year"]].copy()
    r["subclass_code"] = r["subclass_code"].astype(str)
    pairs = r.merge(r[["patent_id", "subclass_code"]], on="patent_id", suffixes=("_a", "_b"))
    pairs = pairs[pairs["subclass_code_a"] < pairs["subclass_code_b"]]
    pairs = pairs.rename(columns={"subclass_code_a": "a", "subclass_code_b": "b"})
    print(f"Pair events: {len(pairs):,}")
    return pairs[["a", "b", "year"]].reset_index(drop=True)


def load_applications(root: Path) -> pd.DataFrame:
    """Return in-scope applications: application_number, year, main, subclasses."""
    apps = pd.read_feather(
        root / "data" / "raw" / "hupd_metadata_2022-02-22.feather",
        columns=["application_number", "filing_date", "ipcr_labels", "main_ipcr_label"],
    )
    apps["year"] = pd.to_datetime(apps["filing_date"]).dt.year
    apps["main"] = apps["main_ipcr_label"].astype(str).str[:4].str.upper()
    apps = apps[apps["main"].isin(FIELDS) & apps["year"].between(*YEARS)].copy()
    apps["year"] = apps["year"].astype(int)
    apps["subclasses"] = [
        tuple(sorted(set(parse_ipcr_labels(labels)) | {main}))
        for labels, main in zip(apps["ipcr_labels"], apps["main"])
    ]
    apps["application_number"] = apps["application_number"].astype(str).str.zfill(8)
    print(f"Applications in scope ({'/'.join(FIELDS)}, {YEARS[0]}–{YEARS[1]}): {len(apps):,}")
    return apps[["application_number", "year", "main", "subclasses"]].reset_index(drop=True)


# ── Network snapshot ──────────────────────────────────────────────────────────

def build_snapshot(rows: pd.DataFrame, patents: pd.DataFrame, pair_events: pd.DataFrame,
                   year: int, mains: set[str], structural: bool) -> dict:
    """Network statistics from patents filed strictly before 1 January of `year`."""
    p_k = rows.loc[rows["year"] < year, "subclass_code"].astype(str).value_counts()

    w = pair_events[pair_events["year"] < year].groupby(["a", "b"]).size()
    a = w.index.get_level_values("a")
    b = w.index.get_level_values("b")
    strength = (pd.Series(w.values, index=a).groupby(level=0).sum()
                .add(pd.Series(w.values, index=b).groupby(level=0).sum(), fill_value=0))
    degree = (pd.Series(1, index=a).groupby(level=0).sum()
              .add(pd.Series(1, index=b).groupby(level=0).sum(), fill_value=0))
    m = float(strength.sum())  # total strength = 2 * total link weight

    communities: dict[str, int] = {}
    if structural:
        G = nx.Graph()
        G.add_weighted_edges_from(zip(a, b, w.values.astype(float)))
        for cid, comm in enumerate(louvain_communities(G, weight="weight", seed=LOUVAIN_SEED)):
            for node in comm:
                communities[node] = cid

    # Configurational: distinct subclass sets of prior patents per main subclass.
    config = {}
    prior = patents[patents["year"] < year]
    for main in mains:
        counts = prior.loc[prior["main"] == main, "key"].value_counts()
        sets = [k.split(" ") for k in counts.index]
        vocab = {s: i for i, s in enumerate(sorted({s for ss in sets for s in ss}))}
        indptr = np.cumsum([0] + [len(ss) for ss in sets])
        indices = np.fromiter((vocab[s] for ss in sets for s in ss), dtype=np.int32,
                              count=int(indptr[-1]))
        M = sparse.csr_matrix((np.ones(len(indices), dtype=np.int16), indices, indptr),
                              shape=(len(sets), len(vocab))).tocsc()
        config[main] = {
            "vocab": vocab,
            "M": M,
            "sizes": np.diff(indptr).astype(np.int32),
            "weights": counts.to_numpy(dtype=np.int64),
        }

    print(f"  {year}: {len(w):,} links, {len(strength):,} nodes, "
          f"{len(set(communities.values())) if structural else 0} communities, "
          + ", ".join(f"{k}: {v['M'].shape[0]:,} distinct sets" for k, v in config.items()))
    return {
        "w": w.to_dict(),
        "strength": strength.to_dict(),
        "degree": degree.to_dict(),
        "p_k": p_k.to_dict(),
        "m": m,
        "communities": communities,
        "config": config,
    }


# ── Scoring ───────────────────────────────────────────────────────────────────

def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of `values` repeated `weights` times (same convention as np.median)."""
    order = np.argsort(values, kind="stable")
    v, cum = values[order], np.cumsum(weights[order])
    total = cum[-1]
    lo = v[np.searchsorted(cum, (total - 1) // 2, side="right")]
    hi = v[np.searchsorted(cum, total // 2, side="right")]
    return (float(lo) + float(hi)) / 2.0


def configurational(subs: tuple, cfg: dict | None) -> float | None:
    """Median Hamming distance to prior patents with the same main subclass."""
    if cfg is None or cfg["M"].shape[0] == 0:
        return None
    cols = [cfg["vocab"][s] for s in subs if s in cfg["vocab"]]
    if cols:
        inter = np.asarray(cfg["M"][:, cols].sum(axis=1)).ravel()
    else:
        inter = np.zeros(cfg["M"].shape[0])
    dist = len(subs) + cfg["sizes"] - 2 * inter
    return weighted_median(dist, cfg["weights"])


def score_application(subs: tuple, main: str, state: dict, config_cache: dict,
                      year: int, structural: bool) -> dict:
    """Return the five Foster measures for one application."""
    n = len(subs)
    out = dict.fromkeys(SCORE_COLUMNS)
    if n == 0:
        return out

    key = (year, main, subs)
    if key not in config_cache:
        config_cache[key] = configurational(subs, state["config"].get(main))
    out["configurational"] = config_cache[key]

    strength, degree, p_k = state["strength"], state["degree"], state["p_k"]
    out["obscurity"] = -float(np.mean([math.log(strength.get(s, 0.0) + 1.0) for s in subs]))

    comb = sum(degree.get(s, 0) / p_k[s] for s in subs if p_k.get(s, 0) > 0)
    out["peculiarity"] = n / comb if comb > 0 else None

    pairs = [(subs[i], subs[j]) for i in range(n) for j in range(i + 1, n)]
    if structural:
        comm = state["communities"]
        cross = sum(comm.get(a, ("unseen", a)) != comm.get(b, ("unseen", b)) for a, b in pairs)
        out["structural"] = cross / n

    m, w = state["m"], state["w"]
    z = []
    for a, b in pairs:
        sa, sb = strength.get(a, 0.0), strength.get(b, 0.0)
        if sa <= 0 or sb <= 0 or m <= 0:
            continue
        expected = sa * sb / m
        # Footnote 17, as printed: sigma = (s_k s_l / m) / (1 - 2 s_k s_l / m^2).
        sigma = expected / (1.0 - 2.0 * sa * sb / m ** 2)
        z.append((w.get((a, b), 0) - expected) / sigma)
    if z:
        out["atypicality"] = -float(np.percentile(z, 10))
    return out


# ── Main pipeline ─────────────────────────────────────────────────────────────

def build_foster(root: Path, raw: Path, output: Path, limit: int | None = None,
                 structural: bool = True) -> None:
    print("Loading PatentsView pool …")
    rows, patents = load_patentsview_pool(raw)
    pair_events = build_pair_events(rows)

    print("Loading applications …")
    apps = load_applications(root)
    apps = apps.sort_values(["year", "application_number"]).reset_index(drop=True)
    if limit is not None:
        apps = apps.head(limit)
        print(f"Limiting to first {limit} applications.")

    records = []
    for year, group in apps.groupby("year", sort=True):
        state = build_snapshot(rows, patents, pair_events, int(year),
                               set(group["main"]), structural)
        config_cache: dict = {}
        for row in group.itertuples(index=False):
            scores = score_application(row.subclasses, row.main, state,
                                       config_cache, int(year), structural)
            scores["application_number"] = row.application_number
            records.append(scores)
        print(f"    scored {len(group):,} applications filed in {year}")

    result = pd.DataFrame(records)
    result["application_number"] = result["application_number"].astype("string")
    for col in SCORE_COLUMNS:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    columns = ["application_number"] + [c for c in SCORE_COLUMNS
                                        if structural or c != "structural"]
    result = result[columns]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        result.to_parquet(staged, index=False)
        staged.replace(output)

    print(f"Done: {len(result):,} applications → {output}")
    print(result[columns[1:]].describe().T.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data" / "features" / "foster.parquet")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-structural", action="store_true",
                        help="skip Louvain community detection and the structural column")
    args = parser.parse_args()
    build_foster(ROOT, args.raw, args.output, args.limit, structural=not args.no_structural)


if __name__ == "__main__":
    main()
