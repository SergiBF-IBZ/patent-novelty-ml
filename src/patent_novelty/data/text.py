"""Extract the title, abstract and claims of selected applications from one HUPD year archive.

The archive is read as a stream, so nothing is unpacked to disk. Only applications listed
in data/target_apps.csv are kept, and only their title, abstract and claims.

Usage (from the repo folder):
    python -m patent_novelty.data.text 2013              # process the whole year
    python -m patent_novelty.data.text 2013 --limit 500  # stop after 500 kept applications (quick test)
    python -m patent_novelty.data.text 2013 --peek       # show the first files in the archive and stop
"""
import argparse
import json
import tarfile
import time
from pathlib import Path

import pandas as pd

from patent_novelty.config import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("year")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many kept applications")
    parser.add_argument("--peek", action="store_true", help="print the first archive entries and stop")
    args = parser.parse_args()

    archive = ROOT / "data" / "raw" / f"{args.year}.tar.gz"
    start = time.time()

    if args.peek:
        with tarfile.open(archive, "r|gz") as tar:
            for i, member in enumerate(tar):
                print(member.name)
                if member.isfile() and member.name.endswith(".json"):
                    record = json.load(tar.extractfile(member))
                    print("fields:", list(record.keys()))
                    print("application_number:", record.get("application_number"))
                    break
        raise SystemExit

    keep = set(pd.read_csv(ROOT / "data" / "target_apps.csv", dtype=str)["application_number"])
    print(f"Looking for {len(keep)} target applications in {archive.name}")

    rows, seen = [], 0
    with tarfile.open(archive, "r|gz") as tar:          # "r|gz" = read as a stream
        for member in tar:
            if not (member.isfile() and member.name.endswith(".json")):
                continue
            seen += 1
            if Path(member.name).stem not in keep:      # file name = application number
                continue
            record = json.load(tar.extractfile(member))
            rows.append({
                "application_number": str(record.get("application_number", Path(member.name).stem)),
                "title": record.get("title"),
                "abstract": record.get("abstract"),
                "claims": record.get("claims"),
            })
            if len(rows) % 5000 == 0:
                print(f"  {len(rows)} kept, {seen} read, {time.time() - start:.0f} s")
            if args.limit and len(rows) >= args.limit:
                break

    out = ROOT / "data" / "text" / f"text_{args.year}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"Done: {len(rows)} applications kept out of {seen} read, in {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
