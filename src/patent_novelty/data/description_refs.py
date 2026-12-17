"""Extract identifiers in HUPD filing descriptions without retaining the bulk tarballs."""

import argparse
import json
from pathlib import Path
import subprocess
import tarfile

import pandas as pd

from patent_novelty.models.qwen3.prepare_inputs import inline_references

HUPD = "https://huggingface.co/datasets/HUPD/hupd/resolve/f570a84b03663180b6034c1f7f4c15864f94385e/data"


def extract(stream, identifiers):
    records = []
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            app = Path(member.name).stem
            if app not in identifiers:
                continue
            document = json.load(archive.extractfile(member))
            fields = [document.get(field) for field in ("background", "summary", "full_description")]
            refs = inline_references(" ".join(value for value in fields if isinstance(value, str)))
            records.append((app, refs, any(bool(value) for value in fields)))
    return records


def main(args):
    data = pd.read_parquet(args.output / "queries.parquet", columns=["application_number", "filing_year"])
    wanted = set(data.loc[data.filing_year.eq(args.year), "application_number"])
    if args.archive:
        with args.archive.open("rb") as stream:
            rows = extract(stream, wanted)
    else:
        url = f"{HUPD}/{args.year}.tar.gz"
        with subprocess.Popen(["curl", "--fail", "--location", "--silent", "--show-error",
                               "--connect-timeout", "15", "--max-time", "2200", url],
                              stdout=subprocess.PIPE) as request:
            rows = extract(request.stdout, wanted)
            request.stdout.close()
            if request.wait() != 0:
                raise RuntimeError(f"HUPD archive stream failed for {args.year}")
    result = pd.DataFrame(rows, columns=["application_number", "description_ids", "description_available"])
    target = args.output / f"description_{args.year}.parquet"
    temp = target.with_suffix(".part")
    result.to_parquet(temp, index=False)
    temp.replace(target)
    print(f"{args.year}: {len(result):,}/{len(wanted):,} descriptions read; "
          f"{sum(map(bool, result.description_ids)):,} with identifiable references", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
