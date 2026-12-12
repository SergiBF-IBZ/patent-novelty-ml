# Get the patent training data locally

For the frozen text vectors and their training commands, see the [PatentSBERTa guide](patentsberta.md).

Use the **2017 USPTO Office Action Research Dataset** for §102 and §103 labels and the **Harvard USPTO Patent Dataset (HUPD)** for application metadata and text as filed. These sources support the project's pre-AIA baseline. The USPTO release covers office actions *mailed* from 2008 to mid-2017, while HUPD's annual archives are organized by application *filing* year. [USPTO release](https://www.uspto.gov/ip-policy/economic-research/research-datasets/office-action-research-dataset-patents) · [HUPD dataset card](https://huggingface.co/datasets/HUPD/hupd)

## Start with the team drive

Download these files from the team's `patent-novelty-data` SharePoint folder into the same paths in your checkout. Keep dataset files under the Git-ignored `data/` directory. Keep the original archives intact and regenerate cleaned tables with the scripts below. [Team data handoff](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/3)

| Local path | Used for |
|---|---|
| `data/raw/office_actions.csv.zip` | Pre-AIA labels and the source audit. Keep it zipped. |
| `data/raw/hupd_metadata_2022-02-22.feather` | Filing dates, technology fields, controls, and the denominator for label coverage. |
| `data/text/text_2006.parquet` through `text_2016.parquet` | Prepared HUPD text for the three project fields. For pre-AIA claim features alone, the 2008–2013 files are enough. |
| `data/processed/labels_post_aia.parquet` | Official post-AIA labels, once shared. Required to build and audit the official combined table. |

If the cleaned applications table and `claims_basic.parquet` are already shared, copy them into `data/processed/` and `data/features/` respectively and go straight to the join example below.

### Build the cleaned tables

From the repository root, with Python 3.10 or newer:

```sh
python -m pip install pandas pyarrow
python src/build_pre_aia_applications.py
python src/build_claim_features.py
```

The commands create `data/processed/applications_pre_aia.parquet` and `data/features/claims_basic.parquet`. Add one of the following modes to build a combined table:

```sh
# Exploratory combined table from the office-action archive
python src/build_pre_aia_applications.py --provisional-post

# Official combined table once the API labels are available
python src/build_pre_aia_applications.py --api-labels data/processed/labels_post_aia.parquet
```

The first mode writes `data/processed/applications_pooled_provisional.parquet`. Its 2016 examples come from filings with a qualifying action in the archive, which stops on 11 July 2017. The second mode writes the team schema to `data/processed/applications.parquet`. [Shared applications table](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/2) · [Post-AIA labels](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/1)

### Reuse the tables in a model

Each applications table contains one row per labeled filing, with the eight-digit string `application_number`, label columns `y102` and `y103`, and split columns `block` and `split`. Join any feature table on `application_number`. For the claims-only training input:

```python
import pandas as pd

apps = pd.read_parquet("data/processed/applications_pre_aia.parquet")
claims = pd.read_parquet("data/features/claims_basic.parquet")
rows = apps.merge(claims, on="application_number", how="left", validate="one_to_one")
train = rows.loc[rows["split"].eq("train") & ~rows["parse_flag"].astype(bool)]
x_train = train[["n_claims", "claim_1_words", "total_claim_words"]]
y_train = train[["y102", "y103"]]
```

Keep parsing warnings in the table. The baseline filters them for its main fit. Preserve the supplied splits and fit preprocessing on training rows. Applications with no valid first action have unknown labels and stay out of the labeled table.

### Reproduce the label audit

Open [02_data_quality.ipynb](../notebooks/02_data_quality.ipynb) and run all cells. It chooses the official combined table if present, then the provisional combined table, then the pre-AIA table. It reconstructs the eligible cohort and observed actions from the source files, checks the prepared labels, and compares coverage and warning exclusions across fields and splits. It also reruns a deterministic sample of first-action checks against the raw USPTO archive. To execute it from the repository root:

```sh
python -m pip install nbconvert ipykernel
jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_quality.ipynb
```

## Download the raw files if you need to rebuild

Run the commands from the repository root.

```sh
mkdir -p data/raw
```

### 1. USPTO office actions

Open the USPTO release page. Under **Download individual data files**, choose **CSV** in the **office_actions** row. If the portal displays a temporary signed URL, open it in your browser to download the ZIP. Save the archive as `data/raw/office_actions.csv.zip` (about 80 MB). This file contains the document-level §102 and §103 flags used by the baseline. [USPTO download page](https://www.uspto.gov/ip-policy/economic-research/research-datasets/office-action-research-dataset-patents) · [USPTO column definitions](https://www.uspto.gov/sites/default/files/documents/Variable%20tables_v20171120.pdf)

```sh
unzip -t data/raw/office_actions.csv.zip
```

### 2. HUPD application metadata

Save the metadata as `data/raw/hupd_metadata_2022-02-22.feather`. The upstream file is about 988 MB and bundles all years, including 2018 metadata. The table builders filter filings to the selected project cohort. [HUPD metadata file listing](https://huggingface.co/datasets/HUPD/hupd/tree/main)

```sh
curl --fail --location --retry 3 \
  'https://huggingface.co/datasets/HUPD/hupd/resolve/main/hupd_metadata_2022-02-22.feather?download=true' \
  --output data/raw/hupd_metadata_2022-02-22.feather
```

### 3. HUPD application text

The pre-AIA run uses filing years 2008–2013 and the project's starting text comparison pool goes back to 2006. Download the 2006–2013 archives individually (about 34 GB compressed in total). The 2013 archive contains the whole year. Keep it compressed and use the pre-AIA split to select labeled applications filed through 15 March. [HUPD yearly files](https://huggingface.co/datasets/HUPD/hupd/tree/main/data)

```sh
for year in 2006 2007 2008 2009 2010 2011 2012 2013; do
  curl --fail --location --retry 3 \
    "https://huggingface.co/datasets/HUPD/hupd/resolve/main/data/${year}.tar.gz?download=true" \
    --output "data/raw/${year}.tar.gz" || break
done
```

For a pre-AIA training rebuild without the team's text Parquets, generate `data/target_apps.csv` from HUPD metadata, then extract 2008–2013. Use `include_post=True` and add the 2014–2016 archives to rebuild text for the combined training table. The shared 2006–2007 files are useful for earlier-document comparisons. [Text extractor](../src/extract_text.py)

```sh
python - <<'PY'
from pathlib import Path
from src.build_pre_aia_applications import load_metadata

load_metadata(Path("data/raw"))[["application_number"]].to_csv(
    "data/target_apps.csv", index=False
)
PY
for year in 2008 2009 2010 2011 2012 2013; do
  python src/extract_text.py "$year" || break
done
```

## Download the raw files for classic measures

Please stay in the folder `data/raw/` created above.


### 1. USPTO office actions

Open the USPTO release page. Under **Download individual data files**, choose **CSV** in the **citations** row. If the portal displays a temporary signed URL, open it in your browser to download the ZIP. Save the archive as `data/raw/citations.csv.zip` (about 623 MB). This file lists the prior art cited by examiners during examination. [USPTO download page](https://www.uspto.gov/ip-policy/economic-research/research-datasets/office-action-research-dataset-patents) · [USPTO column definitions](https://www.uspto.gov/sites/default/files/documents/Variable%20tables_v20171120.pdf)

```sh
unzip -t data/raw/citations.csv.zip
```

### 2. PatentsView – IPC classifications at grant

The `g_ipc_at_issue` table contains IPC codes assigned to granted patents from 1976 onwards. We use IPC rather than CPC because CPC is incomplete before 2012 in HUPD. Prefer classifications assigned at grant time over subsequently reclassified codes to reduce look-ahead bias. [PatentsView bulk data](https://www.uspto.gov/ip-policy/economic-research/patentsview/data)

Save the file as `data/raw/g_ipc_at_issue.tsv.zip` and verify it loads:

```sh
python3 -c "import zipfile, pandas as pd; z=zipfile.ZipFile('data/raw/g_ipc_at_issue.tsv.zip'); print(pd.read_csv(z.open(z.namelist()[0]), sep='\t', nrows=3))"
```

### 3. PatentsView – patent applications

The `g_application` table provides filing dates for granted patents, used to place each granted patent in the correct year window for the comparison pool. [PatentsView bulk data](https://www.uspto.gov/ip-policy/economic-research/patentsview/data)

Save the file as `data/raw/g_application.tsv.zip`. Note that some older records carry malformed filing dates (e.g. `1074-08-14` instead of `1974-08-14`). All downstream scripts filter to filing years 1976–2016, which removes these records.

```sh
python3 -c "import zipfile, pandas as pd; z=zipfile.ZipFile('data/raw/g_application.tsv.zip'); print(pd.read_csv(z.open(z.namelist()[0]), sep='\t', nrows=3))"
```

## Labels and filing splits

| Cohort | Train | Validation | Test | Label source |
|---|---|---|---|---|
| Pre-AIA | 2008–2010 | 2011 | 2012 through 15 March 2013 | Office Action Research Dataset |
| Post-AIA | 16 March 2013 through 2014 | 2015 | 2016 | USPTO API |

Use the earliest non-final office action (`CTNF`) for each application. Join the USPTO `app_id` to the HUPD `application_number` as an eight-digit string. For API labels, count §102 and §103 only when the API categorizes them as actual rejections. Use the anonymized `examiner_id` if a model requires examiner information. [Application table and splits](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/2) · [Post-AIA labels](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/1) · [USPTO column definitions](https://www.uspto.gov/sites/default/files/documents/Variable%20tables_v20171120.pdf)

Use examiner citations only for training-period analyses such as choosing the lookback window. Estimate text similarity using documents filed strictly before the application being scored. Keep the label and feature tables separate and document modeling choices in [docs/decisions.md](decisions.md). [Citation age](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/6) · [Text similarity measures](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/9)
