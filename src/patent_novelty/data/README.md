# Data acquisition and preparation

After downloading the raw inputs listed below, use this order. Post-AIA label
acquisition needs a free USPTO API key in `USPTO_API_KEY`.

```sh
python run.py targets
# Repeat for each required filing year (2004–2016 for the text corpus):
python run.py extract-text 2004
python run.py download-labels
python run.py labels
python run.py applications
python run.py claims
```

For TF-IDF features use `python run.py embeddings --method tfidf`, then
`python run.py text-tfidf`. For frozen title/abstract vectors use
`python run.py embeddings --method patentsberta`. Reproduce the literature
association analyses with `python run.py replication`. Use each command's
`--help` for configurable inputs and output paths.

<a id="raw-data-and-preparation"></a>
<details>
<summary>Raw data and preparation</summary>

| Local path | Used for |
|---|---|
| `data/raw/office_actions.csv.zip` | Pre-AIA labels and the source audit. Keep it zipped. |
| `data/raw/hupd_metadata_2022-02-22.feather` | Filing dates, technology fields, controls, and the denominator for label coverage. |
| `data/text/text_2006.parquet` through `text_2016.parquet` | Prepared HUPD text for the three project fields. For pre-AIA claim features alone, the 2008–2013 files are enough. |
| `data/processed/labels_post_aia.parquet` | Official post-AIA labels. Required to build and audit the combined table. |

For a prepared-data handoff, include `data/processed/applications.parquet` and
`data/features/claims_basic.parquet`. Literature models additionally need
`data/features/familiarity.parquet`, `foster.parquet` and `new_words.parquet`, or
the raw inputs needed to regenerate them. See [the literature-tree guide](../models/README.md#literature-feature-tree-check).
Text, retrieval and Qwen workflows have further inputs listed in the
[model index](../models/README.md) and linked guides; the basic
files above do not cover every model. With the prepared applications and claim
features in place, go straight to the join example below.

### Build the cleaned tables

Install the training environment and package as described in the root README.
With the raw archives and official post-AIA labels available:

```sh
python run.py applications
python run.py claims
```

These write `data/processed/applications.parquet` and
`data/features/claims_basic.parquet`. The old provisional pre-AIA-only builder
was removed; the canonical table contains both cohorts and their supplied splits.

### Reuse the tables in a model

Each applications table contains one row per labeled filing, with the eight-digit string `application_number`, label columns `y102` and `y103`, and split columns `block` and `split`. Join any feature table on `application_number`. For the claims-only training input:

```python
import pandas as pd

apps = pd.read_parquet("data/processed/applications.parquet")
claims = pd.read_parquet("data/features/claims_basic.parquet")
rows = apps.merge(claims, on="application_number", how="left", validate="one_to_one")
train = rows.loc[rows["split"].eq("train") & ~rows["parse_flag"].astype(bool)]
x_train = train[["n_claims", "claim_1_words", "total_claim_words"]]
y_train = train[["y102", "y103"]]
```

Keep parsing warnings in the table. The baseline filters them for its main fit. Preserve the supplied splits and fit preprocessing on training rows. Applications with no valid first action have unknown labels and stay out of the labeled table.

### Reproduce the label audit

Run the [data audit](../diagnostics/data_checks.py) to inspect
filing-year coverage and compare sampled research-dataset labels against USPTO
API rows. It requires the original raw files, `pyUSPTO`, network access and
`USPTO_API_KEY`. It performs API requests, so it is not part of the quick tests.

```sh
python run.py audit-data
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

Generate the target list with the current data command, then extract each required
archive. `targets` selects the three fields for 2004–2016 and writes
`data/target_apps.csv` plus `data/api_targets.csv`; it does not require labels.
The extractor keeps only applications on that list.

```sh
python run.py targets
for year in 2008 2009 2010 2011 2012 2013; do
  python run.py extract-text "$year" || break
done
```

These years cover pre-AIA claim features. Add 2014–2016 for the combined modelling
cohort. Historical new-word and same-field text comparisons also require
2004–2007: download and extract those archives with the same commands. The full
project text pool is therefore 2004–2016; the 2006–2013 download example above
is only a subset. See the [target selector](targets.py)
and [text extractor](text.py).

## Generate the literature features

Once the historical inputs below are available:

```sh
python -m nltk.downloader stopwords
python run.py familiarity
python run.py foster
python run.py new-words
```

These generate the three feature Parquets under `data/features/`. Historical
corpora are required; a small labelled sample cannot replace them.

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

Use examiner citations only for training-period analyses such as choosing the lookback window. Estimate text similarity using documents filed strictly before the application being scored. Keep the label and feature tables separate and document modeling choices in [experimental protocol](README.md#experimental-protocol). [Citation age](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/6) · [Text similarity measures](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/9)

</details>

<a id="experimental-protocol"></a>
<details>
<summary>Experimental protocol</summary>

Pre-AIA models train on 2008–2010 filings, validate on 2011, and test on
2012–15 March 2013. Post-AIA models train on 16 March 2013–2014, validate on
2015, and test on 2016. Preserve the supplied cohort and split columns and
exclude parse-flagged applications for the main comparisons. Fit preprocessing
on training data; selected models refit on training plus validation before test
scoring. Exploratory experiments reused the test periods.

Literature logistic regression selects regularization using training-year
cross-validation. PatentSBERTa logistic regression selects it on validation AUC;
examiner and TF-IDF logistic regression fix C=1. Neural and tree selection uses
validation scores. See the report appendix for model-specific settings.

TF-IDF vocabulary and SVD are fitted separately in each legal block using its
training filings. Frozen PatentSBERTa uses title and abstract, a 256-token cap,
CLS pooling and L2 normalization. Claims workflows also encode first-claim and
full-text views, with windowed pooling. Pretraining may have included test patents.

The original similarity comparison uses a 15-year filing-date lookback and
strictly earlier filings; the available HUPD comparison text starts in 2004.
These retrospective chronological experiments are not a complete simulation of
what text and examination outcomes were available at each historical date.
Qwen's passage pilot additionally requires references to have been published
before filing. Examiner citations are excluded from its predictive inputs.

Literature features adapt the published definitions to the available patent
corpus. The report's replication appendix defines the measures and historical
coverage; feature-builder docstrings record implementation details. Future reuse
of new words is used for validation of the measure, never as a predictor.

Examiner names are excluded from processed analysis outputs; raw metadata may
contain names. Examiner history is constructed within training, without using
test labels. Leave-one-out training features exclude the row from examiner and
art-unit counts, but retain it in the overall shrinkage mean.

</details>
