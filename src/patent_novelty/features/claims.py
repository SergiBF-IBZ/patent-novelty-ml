"""Build application-level claim breadth controls from the yearly HUPD text files.

Run from the repository root with python -m patent_novelty.features.claims.
"""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


from patent_novelty.config import ROOT
CLAIM_MARKER = re.compile(
    r"(?<!\S)([1-9][0-9]*)(?:\.?\s*[-–]\s*([1-9][0-9]*))?"
    r"[.):](?=\s+(?:[A-Z(]|\[))"
)
CANCELLED = re.compile(r"\(\s*cancel(?:l?ed)?\s*\)", re.IGNORECASE)
WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
FEATURE_COLUMNS = ["n_claims", "claim_1_words", "total_claim_words"]


def word_count(text: str) -> int:
    """Count tokens containing letters, including hyphenated and alphanumeric terms."""
    return sum(
        word.isalpha() or any(char.isalpha() for char in word)
        for word in WORD.findall(text)
    )


def claim_features(claims: str | None) -> tuple[int | None, int | None, int | None]:
    """Return the number of substantive claims, claim 1 words, and total words."""
    if not isinstance(claims, str) or not claims.strip():
        return None, None, None

    claims = claims.strip()
    total_words = word_count(CANCELLED.sub("", claims))
    markers = list(CLAIM_MARKER.finditer(claims))
    if not markers or markers[0].start() != 0:
        return None, None, total_words

    expected = 1
    n_claims = 0
    claim_1_words = None
    for index, marker in enumerate(markers):
        first = int(marker[1])
        last = int(marker[2] or marker[1])
        end = markers[index + 1].start() if index + 1 < len(markers) else len(claims)
        body = claims[marker.end():end].strip()
        cancelled = CANCELLED.fullmatch(body) is not None

        # Sequential numbering helps distinguish claim starts from numbers in prose.
        if first != expected or last < first or (marker[2] and not cancelled) or not body:
            return None, None, total_words
        expected = last + 1
        if cancelled:
            continue

        if not any(char.isalpha() for char in body):
            return None, None, total_words
        n_claims += 1
        if first == 1:
            claim_1_words = word_count(body)

    return n_claims, claim_1_words, total_words


def build_features(text_dir: Path, output: Path) -> None:
    frames = []
    for source in sorted(text_dir.glob("text_[0-9][0-9][0-9][0-9].parquet")):
        text = pd.read_parquet(source, columns=["application_number", "claims"])
        ids = text["application_number"].astype("string").str.strip()
        valid_ids = ids.str.fullmatch(r"[0-9]{1,8}").fillna(False)
        if not valid_ids.all():
            raise ValueError(f"{source.name}: {(~valid_ids).sum()} invalid application numbers")

        features = pd.DataFrame.from_records(
            (claim_features(claims) for claims in text["claims"]),
            columns=FEATURE_COLUMNS,
        ).astype("Int64")
        features.insert(0, "application_number", ids.str.zfill(8))
        frames.append(features)

        missing = features["total_claim_words"].isna()
        unparsed = features["n_claims"].isna() & ~missing
        print(
            f"{source.name}: {len(features):,} applications, "
            f"{missing.sum():,} missing claims, {unparsed.sum():,} unclear claim boundaries"
        )

    if not frames:
        raise ValueError(f"No yearly text Parquet files found in {text_dir}")
    combined = pd.concat(frames, ignore_index=True)
    duplicates = combined["application_number"].duplicated()
    if duplicates.any():
        raise ValueError(f"{duplicates.sum():,} duplicate application numbers across inputs")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        combined.to_parquet(staged, index=False)
        staged.replace(output)
    print(f"Wrote {len(combined):,} applications to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-dir", type=Path, default=ROOT / "data" / "text")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data" / "features" / "claims_basic.parquet"
    )
    args = parser.parse_args()
    try:
        build_features(args.text_dir, args.output)
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
