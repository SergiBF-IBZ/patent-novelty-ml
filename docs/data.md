# Download the basic patent training data

Use the **2017 USPTO Office Action Research Dataset** for §102 and §103 labels and the **Harvard USPTO Patent Dataset (HUPD)** for application metadata and text as filed. These sources support the project's pre-AIA baseline. The USPTO release covers office actions *mailed* from 2008 to mid-2017, while HUPD's annual archives are organized by application *filing* year. [USPTO release](https://www.uspto.gov/ip-policy/economic-research/research-datasets/office-action-research-dataset-patents) · [HUPD dataset card](https://huggingface.co/datasets/HUPD/hupd)

## Start with the team drive

Use a pre-AIA export of the shared `data/processed/applications.parquet` table and copy the annual text files `data/text/text_2006.parquet` through `data/text/text_2013.parquet` into the matching paths in your checkout. If the drive only has the combined applications table, ask Sergi for a pre-AIA export to keep the download within this scope. The text years 2006–2007 supply earlier documents for text comparisons. Keep all dataset files under the Git-ignored `data/` directory. [Team data handoff](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/3) · [Application table and splits](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/2)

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

Save the metadata as `data/raw/hupd_metadata_2022-02-22.feather`. The upstream file is about 988 MB and bundles all years, including 2018 metadata. If you want to avoid transferring even those metadata rows, use the team-drive pre-AIA application table above. For a raw rebuild with the bundled file, select only the pre-AIA filing dates when constructing the baseline table. [HUPD metadata file listing](https://huggingface.co/datasets/HUPD/hupd/tree/main)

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

Check one archive using the repository's extractor. This command reads a sample from the archive without writing an output file. For full extraction, the script also needs `data/target_apps.csv`, with an `application_number` column listing the target applications and earlier comparison documents to keep. The extractor writes `data/text/text_<year>.parquet` with the application number, title, abstract, and claims. [Text extractor](../src/extract_text.py)

```sh
python src/extract_text.py 2013 --peek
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

## Baseline training inputs

The model reads the prepared application table for labels and splits. When rebuilding it, join the USPTO `app_id` to HUPD's `application_number` as an eight-digit string. Use the first `CTNF` office action per application to derive the two labels. The agreed pre-AIA split is training on 2008–2010 filings, validation on 2011 filings, and testing on 2012 filings plus filings from 1 January through 15 March 2013. Treat applications without an observed qualifying action as missing labels. [Application table and splits](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/2) · [USPTO column definitions](https://www.uspto.gov/sites/default/files/documents/Variable%20tables_v20171120.pdf)

The full post-AIA evaluation uses a separate label source. The citation file and PatentsView class history are inputs for later feature work. [Post-AIA labels](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/1) · [Citations and class history](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/4)
