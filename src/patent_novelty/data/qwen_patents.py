"""Download and verify a pinned open-weight Qwen checkpoint on the cluster."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
BASE = "https://huggingface.co"
EXTENSIONS = (".safetensors", ".json", ".txt", ".jinja")


def download(item, directory):
    name = item["rfilename"]
    path = directory / name
    if path.is_file() and path.stat().st_size == item["size"]:
        return
    part = path.with_name(path.name + ".part")
    url = f"{BASE}/{MODEL}/resolve/{REVISION}/{name}"
    subprocess.run(["curl", "--fail", "--location", "--retry", "4", "--connect-timeout", "12",
                    "--max-time", "1800", "--continue-at", "-", "--silent", "--show-error",
                    "--output", str(part), url], check=True)
    if part.stat().st_size != item["size"]:
        raise ValueError(f"Download size mismatch for {name}")
    sha256 = item.get("lfs", {}).get("sha256")
    if sha256:
        with part.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != sha256:
                raise ValueError(f"Checkpoint hash mismatch for {name}")
    part.replace(path)
    print(f"Verified {name} ({item['size']:,} bytes)", flush=True)


def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "download.failed").unlink(missing_ok=True)
    try:
        with urlopen(f"{BASE}/api/models/{MODEL}/revision/{REVISION}?blobs=true", timeout=30) as handle:
            snapshot = json.load(handle)
        files = [item for item in snapshot["siblings"] if item["rfilename"].endswith(EXTENSIONS)]
        if snapshot["sha"] != REVISION or not any(item["rfilename"].endswith(".safetensors") for item in files):
            raise ValueError("Unexpected Qwen checkpoint manifest")
        (directory / "files.json").write_text(json.dumps(files), encoding="utf-8")
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(download, item, directory) for item in files]
            for job in jobs:
                job.result()
        (directory / "download.complete").write_text(REVISION + "\n", encoding="utf-8")
    except Exception as exc:
        (directory / "download.failed").write_text(str(exc) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main(Path(sys.argv[1]))
