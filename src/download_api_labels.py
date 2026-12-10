"""Download USPTO office action rejection rows for the post-AIA applications.
Saves every BATCH applications to data/api/, so it can be stopped and restarted."""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from pyUSPTO import OARejectionsClient, USPTOConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/api"
OUT.mkdir(parents=True, exist_ok=True)
BATCH, WORKERS = 2000, 4
KEEP = ["submission_date", "legacy_document_code_identifier", "legal_section_code",
        "action_type_category", "has_rej_102", "has_rej_103", "header_missing",
        "form_paragraph_missing", "reject_form_missmatch", "closing_missing"]

client = OARejectionsClient(config=USPTOConfig(api_key=os.environ["USPTO_API_KEY"]))

def fetch(app):
    """All rejection rows for one application, with up to 5 tries."""
    err = None
    for attempt in range(5):
        try:
            r = client.search(patent_application_number_q=app, rows=500)
            return app, [{k: getattr(d, k, None) for k in KEEP} for d in r.docs], None
        except Exception as e:
            err = str(e)
            time.sleep(2 ** attempt)
    return app, [], err

apps = pd.read_csv(ROOT / "data/api_targets.csv", dtype=str)["application_number"].tolist()
done = set()
for f in OUT.glob("done_*.csv"):
    d = pd.read_csv(f, dtype=str)
    done |= set(d.loc[d["error"].isna(), "app"])
todo = [a for a in apps if a not in done]
print(f"{len(done)} already done, {len(todo)} to go", flush=True)

first = len(list(OUT.glob("done_*.csv")))
t0 = time.time()
with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    for b in range(0, len(todo), BATCH):
        results = list(pool.map(fetch, todo[b:b + BATCH]))
        n = first + b // BATCH
        rows = [dict(r, app=app) for app, rs, _ in results for r in rs]
        if rows:
            pd.DataFrame(rows).to_parquet(OUT / f"rows_{n:04d}.parquet", index=False)
        pd.DataFrame([{"app": a, "n_rows": len(rs), "error": e} for a, rs, e in results]) \
          .to_csv(OUT / f"done_{n:04d}.csv", index=False)
        errors = sum(e is not None for _, _, e in results)
        print(f"{b + len(results)}/{len(todo)} apps | errors in batch: {errors} | "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)