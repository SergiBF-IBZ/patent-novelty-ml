"""Build Arts, Hou and Gomez (2021) new-words novelty measures.

Definitions follow Section 2.2 of Arts, Hou & Gomez, "Natural language
processing to identify the creation and impact of new technologies in patent
text", Research Policy 50 (2021) 104144.

For each application X filed in year Y:
  new_unigrams / new_bigrams / new_trigrams
      Number of unique n-grams of X (title + abstract + claims) that appear in
      no document of the corpus filed before year Y (paper: new_word,
      new_bigram, new_trigram). N-grams first seen in year Y count as new for
      every application of year Y that uses them (paper footnote 10).
  reuse_unigrams / reuse_bigrams / reuse_trigrams   (validation only)
      Sum over X's new n-grams of (1 + u_i), u_i = number of documents filed
      in a later year that contain n-gram i (paper: new_word_reuse etc.).
      These use future documents, so they are written to a separate
      validation file, never to the feature file. NaN for the last corpus
      year, which has no later documents.

Preprocessing follows Section 2.1 of the paper:
  - concatenate title, abstract and claims; lowercase
  - tokenize with [a-z0-9][a-z0-9-]*[a-z0-9]+|[a-z0-9]  (keeps digits and
    hyphens, e.g. "lifepo4", "hiv-2")
  - drop number-only tokens, one-character tokens and NLTK English stopwords
  - Snowball (English) stemming from NLTK
  - n-grams are consecutive tokens after cleaning
Not replicated: the paper's manual list of 32,255 common words (not
published with the scores) and the removal of words that appear in only one
patent (it needs future documents). See docs/decisions.md.

Comparison pool: HUPD applications with extracted text (data/text/text_YYYY.parquet,
produced by src/patent_novelty/data/text.py).

Outputs:
  data/features/new_words.parquet
      application_number + new_unigrams, new_bigrams, new_trigrams
  data/validation/new_words_reuse.parquet
      application_number + reuse_unigrams, reuse_bigrams, reuse_trigrams
  data/validation/new_words_zenodo_corr.csv
      Spearman and Pearson (on log(1+x)) correlations with the published
      scores of Arts et al. (Zenodo 3515985) on granted patents we share.

Usage (from repository root):
    python -m patent_novelty.features.new_words
    python -m patent_novelty.features.new_words --limit 500   # score only the first 500 applications
    python -m patent_novelty.features.new_words --zenodo data/raw/arts_zenodo.csv
"""

import argparse
import re
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer

from patent_novelty.config import ROOT
TEXT_DIR = ROOT / "data" / "text"
VALIDATION_DIR = ROOT / "data" / "validation"
SCORE_YEARS = (2008, 2016)
NGRAM_NAMES = {1: "unigrams", 2: "bigrams", 3: "trigrams"}
NEW_COLUMNS = [f"new_{name}" for name in NGRAM_NAMES.values()]
REUSE_COLUMNS = [f"reuse_{name}" for name in NGRAM_NAMES.values()]
# Our column -> column in the Arts et al. Zenodo file.
ZENODO_COLUMNS = {
    "new_unigrams": "new_word", "new_bigrams": "new_bigram", "new_trigrams": "new_trigram",
    "reuse_unigrams": "new_word_reuse", "reuse_bigrams": "new_bigram_reuse",
    "reuse_trigrams": "new_trigram_reuse",
}

# Fails loudly if NLTK or its stopword corpus is missing: a silent fallback
# would change the measure without anyone noticing.
_STOPWORDS = frozenset(stopwords.words("english"))
_stem = lru_cache(maxsize=2_000_000)(SnowballStemmer("english").stem)

# ── Text preprocessing ────────────────────────────────────────────────────────

_TOKEN = re.compile(r"[a-z0-9][a-z0-9-]*[a-z0-9]+|[a-z0-9]")
_NUMBER_ONLY = re.compile(r"[0-9-]+")


def document_text(title, abstract, claims) -> str:
    """Concatenate title, abstract and claims, skipping missing parts."""
    return " ".join(p for p in (title, abstract, claims) if isinstance(p, str))


def preprocess(text: str) -> list[str]:
    """Return cleaned, stemmed tokens following Arts et al. Section 2.1."""
    if not text:
        return []
    return [
        _stem(t)
        for t in _TOKEN.findall(text.lower())
        if len(t) > 1 and t not in _STOPWORDS and not _NUMBER_ONLY.fullmatch(t)
    ]


def ngrams(tokens: list[str], n: int) -> set[str]:
    """Return the set of unique n-grams (space-joined) from a token list."""
    if n == 1:
        return set(tokens)
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_text_corpus(text_dir: Path) -> pd.DataFrame:
    """Load all text_YYYY.parquet files; return application_number + text."""
    files = sorted(text_dir.glob("text_*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No text_YYYY.parquet files found in {text_dir}.\n"
            "Run  python run.py extract-text <YEAR>  for each year first."
        )
    frames = [pd.read_parquet(f, columns=["application_number", "title", "abstract", "claims"])
              for f in files]
    corpus = pd.concat(frames, ignore_index=True)
    corpus["application_number"] = corpus["application_number"].astype(str).str.zfill(8)
    corpus = corpus.drop_duplicates("application_number")
    corpus["text"] = [document_text(t, a, c) for t, a, c
                      in zip(corpus["title"], corpus["abstract"], corpus["claims"])]
    corpus = corpus.loc[corpus["text"].str.strip() != "", ["application_number", "text"]]
    print(f"Text corpus: {len(corpus):,} documents from {len(files)} year file(s)")
    return corpus


def load_applications(root: Path) -> pd.DataFrame:
    """Return application_number, filing_year, patent_number for all HUPD applications."""
    apps = pd.read_feather(
        root / "data" / "raw" / "hupd_metadata_2022-02-22.feather",
        columns=["application_number", "filing_date", "patent_number"],
    )
    apps["filing_year"] = pd.to_datetime(apps["filing_date"]).dt.year
    apps["application_number"] = apps["application_number"].astype(str).str.zfill(8)
    apps["patent_number"] = normalise_patent_number(apps["patent_number"])
    return apps[["application_number", "filing_year", "patent_number"]]


def normalise_patent_number(s: pd.Series) -> pd.Series:
    """Digits only, no leading zeros; NA when there is no patent number."""
    digits = s.astype("string").str.replace(r"\D", "", regex=True).str.lstrip("0")
    return digits.where(digits.str.len() > 0)


# ── N-gram statistics ─────────────────────────────────────────────────────────

# One packed int per n-gram keeps memory at a single dict per n:
#   bits 0-5   first year - YEAR_BASE   (earliest filing year with the n-gram)
#   bits 6-25  n_first                  (documents of that year with it)
#   bits 26+   total                    (all documents with it)
YEAR_BASE = 1970
_N_FIRST_ONE = 1 << 6
_TOTAL_ONE = 1 << 26
_N_FIRST_MASK = (1 << 20) - 1


def unpack(value: int) -> tuple[int, int, int]:
    """Return (first year, n_first, total) from a packed value."""
    return (YEAR_BASE + (value & 63), (value >> 6) & _N_FIRST_MASK, value >> 26)


def build_ngram_stats(corpus: pd.DataFrame) -> dict[int, dict[str, int]]:
    """For each n, return a dict n-gram -> packed (first year, n_first, total).

    Documents are visited in filing-year order, so the first visit of an
    n-gram fixes its first year; documents filed in a later year than that
    number total - n_first.
    """
    stats: dict[int, dict[str, int]] = {n: {} for n in NGRAM_NAMES}
    years = corpus["filing_year"].to_numpy()
    if years.min() < YEAR_BASE or years.max() >= YEAR_BASE + 64:
        raise ValueError("filing years outside the packed range")
    order = np.argsort(years, kind="stable")
    texts = corpus["text"].to_numpy()
    for i, idx in enumerate(order):
        if (i + 1) % 50_000 == 0:
            print(f"  vocabulary pass: {i + 1:,} / {len(order):,}")
        year = int(years[idx])
        new_value = (year - YEAR_BASE) | _N_FIRST_ONE | _TOTAL_ONE
        tokens = preprocess(texts[idx])
        for n, table in stats.items():
            for g in ngrams(tokens, n):
                v = table.get(g)
                if v is None:
                    table[g] = new_value
                elif YEAR_BASE + (v & 63) == year:
                    table[g] = v + _N_FIRST_ONE + _TOTAL_ONE
                else:
                    table[g] = v + _TOTAL_ONE
    print("Vocabulary: " + ", ".join(f"{len(t):,} {NGRAM_NAMES[n]}" for n, t in stats.items()))
    return stats


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_application(text: str, year: int, stats: dict, last_year: int) -> dict:
    """Return new_* counts and reuse_* scores for one application."""
    tokens = preprocess(text)
    out = {}
    for n, table in stats.items():
        name = NGRAM_NAMES[n]
        # Every n-gram of X is in the table (X is part of the corpus); it is
        # new if no document of an earlier year contains it.
        new = [unpack(table[g]) for g in ngrams(tokens, n)]
        new = [(n_first, total) for first, n_first, total in new if first >= year]
        out[f"new_{name}"] = len(new)
        out[f"reuse_{name}"] = (
            float("nan") if year >= last_year
            else float(sum(1 + total - n_first for n_first, total in new))
        )
    return out


# ── Correlation with Zenodo ───────────────────────────────────────────────────

def correlate_zenodo(result: pd.DataFrame, apps_meta: pd.DataFrame,
                     zenodo_path: Path, out_path: Path) -> pd.DataFrame | None:
    """Correlate our scores with Arts et al.'s published scores on shared patents."""
    zen = pd.read_csv(zenodo_path, dtype=str)
    zen.columns = [c.strip().lower() for c in zen.columns]
    zen = zen.rename(columns={"patent": "patent_number"})
    if "patent_number" not in zen.columns:
        print(f"{zenodo_path} has no patent_number column; skipping correlation.")
        return None
    zen["patent_number"] = normalise_patent_number(zen["patent_number"])
    zen = zen.dropna(subset=["patent_number"]).drop_duplicates("patent_number")
    wanted = [c for c in ZENODO_COLUMNS.values() if c in zen.columns]
    zen[wanted] = zen[wanted].apply(pd.to_numeric, errors="coerce")

    merged = (result.merge(apps_meta[["application_number", "patent_number"]],
                           on="application_number", how="left")
                    .dropna(subset=["patent_number"])
                    .merge(zen[["patent_number"] + wanted], on="patent_number",
                           how="inner", suffixes=("", "_arts")))

    rows = []
    for ours, theirs in ZENODO_COLUMNS.items():
        if ours not in merged.columns or theirs not in merged.columns:
            continue
        pair = merged[[ours, theirs]].dropna()
        if len(pair) < 3:
            continue
        rows.append({
            "ours": ours, "arts": theirs, "n": len(pair),
            "spearman": pair[ours].corr(pair[theirs], method="spearman"),
            "pearson_log1p": np.log1p(pair[ours]).corr(np.log1p(pair[theirs])),
            "mean_ours": pair[ours].mean(), "mean_arts": pair[theirs].mean(),
        })
    corr = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    corr.to_csv(out_path, index=False)
    print(f"\nZenodo correlation ({len(merged):,} shared granted patents) → {out_path}")
    print(corr.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return corr


# ── Main pipeline ─────────────────────────────────────────────────────────────

def write_parquet(df: pd.DataFrame, output: Path) -> None:
    """Write atomically (stage in the target folder, then rename)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        df.to_parquet(staged, index=False)
        staged.replace(output)


def build_new_words(root: Path, text_dir: Path, output: Path, reuse_output: Path,
                    corr_output: Path, zenodo_path: Path | None = None,
                    limit: int | None = None) -> None:
    print("Loading text corpus …")
    corpus = load_text_corpus(text_dir)

    print("Loading application metadata …")
    apps_meta = load_applications(root)
    corpus = corpus.merge(apps_meta[["application_number", "filing_year"]],
                          on="application_number", how="inner")
    corpus = corpus[corpus["filing_year"] <= SCORE_YEARS[1]]
    last_year = int(corpus["filing_year"].max())
    print(f"Corpus after joining metadata: {len(corpus):,} documents "
          f"({int(corpus['filing_year'].min())}–{last_year})")

    print("Building n-gram statistics …")
    stats = build_ngram_stats(corpus)

    to_score = corpus[corpus["filing_year"].between(*SCORE_YEARS)]
    to_score = to_score.sort_values(["filing_year", "application_number"]).reset_index(drop=True)
    if limit is not None:
        to_score = to_score.head(limit)
        print(f"Limiting to first {limit} applications.")

    print(f"Scoring {len(to_score):,} applications …")
    records = []
    for i, row in enumerate(to_score.itertuples(index=False)):
        scores = score_application(row.text, int(row.filing_year), stats, last_year)
        scores["application_number"] = row.application_number
        records.append(scores)
        if (i + 1) % 50_000 == 0:
            print(f"  {i + 1:,} / {len(to_score):,}")

    result = pd.DataFrame(records)
    result["application_number"] = result["application_number"].astype("string")
    for col in NEW_COLUMNS:
        result[col] = result[col].astype("int32")
    for col in REUSE_COLUMNS:
        result[col] = result[col].astype("float64")

    write_parquet(result[["application_number"] + NEW_COLUMNS], output)
    write_parquet(result[["application_number"] + REUSE_COLUMNS], reuse_output)
    print(f"Done: {len(result):,} applications → {output}")
    print(f"Reuse scores (validation only, use future documents) → {reuse_output}")
    print(result[NEW_COLUMNS + REUSE_COLUMNS].describe().T.to_string())

    if zenodo_path is not None:
        if zenodo_path.exists():
            correlate_zenodo(result, apps_meta, zenodo_path, corr_output)
        else:
            print(f"Zenodo file {zenodo_path} not found; skipping correlation.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text-dir", type=Path, default=TEXT_DIR)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data" / "features" / "new_words.parquet")
    parser.add_argument("--reuse-output", type=Path,
                        default=VALIDATION_DIR / "new_words_reuse.parquet")
    parser.add_argument("--corr-output", type=Path,
                        default=VALIDATION_DIR / "new_words_zenodo_corr.csv")
    parser.add_argument("--zenodo", type=Path, default=ROOT / "data" / "raw" / "arts_zenodo.csv",
                        help="Arts et al. Zenodo CSV for the correlation check")
    parser.add_argument("--limit", type=int, default=None,
                        help="score only the first N applications (quick test)")
    args = parser.parse_args()
    build_new_words(ROOT, args.text_dir, args.output, args.reuse_output,
                    args.corr_output, args.zenodo, args.limit)


if __name__ == "__main__":
    main()
