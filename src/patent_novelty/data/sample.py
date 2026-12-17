"""Make a small random sample of the processed data, so the models can be run without the full data.

Takes a random share of the labelled applications (default 2%, about 10,000) and keeps, for
those applications only, every file the evaluation scripts read:
  data/processed/applications.parquet
  data/features/*.parquet            (one row per application)
  data/vectors/*.npy + *_ids.parquet (text vectors, row-aligned with their ID file)
The sample has the same folder layout as data/, so the scripts run on it unchanged:
rename data_sample/ to data/ (or copy its content into data/).

The raw data and the scripts that build features from the full corpus (text extraction,
similarity to all earlier documents) still need the full data; see the README.
Results on the sample are noisier than in the report, because it has 50 times fewer rows.

Usage: python -m patent_novelty.data.sample [--share 0.02]
Output: data_sample/ and data_sample.zip
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from patent_novelty.config import ROOT
DATA = ROOT / "data"
OUT = ROOT / "data_sample"
SEED = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", type=float, default=0.02, help="share of applications to keep")
    args = parser.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "processed").mkdir(parents=True)

    apps = pd.read_parquet(DATA / "processed" / "applications.parquet")
    sample = apps.sample(frac=args.share, random_state=SEED)
    sample.to_parquet(OUT / "processed" / "applications.parquet", index=False)
    keep = set(sample["application_number"].astype(str).str.zfill(8))
    print(f"applications: {len(sample):,} of {len(apps):,}")
    print(sample.groupby(["block", "split"]).size().rename("n").to_string())

    # Feature files: one row per application.
    features = sorted((DATA / "features").glob("*.parquet"))
    if features:
        (OUT / "features").mkdir()
    for path in features:
        feat = pd.read_parquet(path)
        ids = feat["application_number"].astype(str).str.zfill(8)
        feat[ids.isin(keep).to_numpy()].to_parquet(OUT / "features" / path.name, index=False)
        print(f"features/{path.name}: {ids.isin(keep).sum():,} rows")

    # Text vectors: keep the sampled rows and a matching ID file.
    vectors = sorted((DATA / "vectors").glob("*.npy")) if (DATA / "vectors").is_dir() else []
    if vectors:
        (OUT / "vectors").mkdir()
    for path in vectors:
        ids_path = path.with_name(f"{path.stem}_ids.parquet")
        if not ids_path.is_file():
            print(f"vectors/{path.name}: skipped, no {ids_path.name}")
            continue
        ids = pd.read_parquet(ids_path)
        rows = np.flatnonzero(ids["application_number"].astype(str).str.zfill(8).isin(keep).to_numpy())
        np.save(OUT / "vectors" / path.name, np.load(path, mmap_mode="r")[rows])
        ids.iloc[rows].to_parquet(OUT / "vectors" / ids_path.name, index=False)
        print(f"vectors/{path.name}: {len(rows):,} rows")

    archive = shutil.make_archive(str(OUT), "zip", root_dir=OUT)
    size = Path(archive).stat().st_size / 1e6
    print(f"wrote {OUT.name}/ and {Path(archive).name} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
