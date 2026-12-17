"""Fetch a bounded set of the 2024 PatentsView claim archives directly on Kuma."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess

RECORD = "https://zenodo.org/records/15062183/files"


def fetch(item, output):
    name = item["key"]
    dest = output / name
    part = dest.with_suffix(".zip.part")
    if dest.is_file():
        return
    subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "12",
                    "--max-time", "600", "--continue-at", "-", "--silent", "--show-error",
                    "--output", str(part), f"{RECORD}/{name}"], check=True)
    with part.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "md5").hexdigest()
    if "md5:" + checksum != item["checksum"]:
        raise ValueError(f"Checksum mismatch for {name}")
    part.replace(dest)
    print(f"Verified {name} · {item['size']:,} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-year", type=int, default=1996)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = []
    for item in json.loads(args.manifest.read_text())["files"]:
        match = re.fullmatch(r"(?:g|pg)_claims_(\d{4})\.tsv\.zip", item["key"])
        if match and args.first_year <= int(match[1]) <= 2016:
            selected.append(item)
    if not selected:
        raise ValueError("The PatentsView record has no matching claim archives")
    selected.sort(key=lambda item: item["key"], reverse=True)
    (args.output / "selected.json").write_text(json.dumps(selected))
    print(f"{len(selected)} files · {sum(item['size'] for item in selected):,} bytes", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        future = [pool.submit(fetch, item, args.output) for item in selected]
        for call in future:
            call.result()


if __name__ == "__main__":
    main()
