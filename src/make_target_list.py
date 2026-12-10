"""List the applications in scope: our three fields, filed 2006-2016."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/raw/hupd_metadata_2022-02-22.feather"
FIELDS = ["G06F", "H01L", "A61K"]

m = pd.read_feather(META, columns=["application_number", "filing_date", "main_ipcr_label"])
m["application_number"] = m["application_number"].astype(str).str.zfill(8)
m["filing_date"] = pd.to_datetime(m["filing_date"])
m["field"] = m["main_ipcr_label"].str[:4]

scope = m[m["field"].isin(FIELDS) & m["filing_date"].between("2006-01-01", "2016-12-31")]
scope[["application_number"]].to_csv(ROOT / "data/target_apps.csv", index=False)

# Post-AIA applications for the API, most recent first (test year 2016 is downloaded first)
post = scope[scope["filing_date"] >= "2013-03-16"].sort_values("filing_date", ascending=False)
post[["application_number", "filing_date", "field"]].to_csv(ROOT / "data/api_targets.csv", index=False)

print("Applications in scope (2006-2016):", len(scope))
print("Post-AIA applications for the API:", len(post))
print(scope.groupby(scope["filing_date"].dt.year).size())