# PatentSBERTa embeddings and training

Run these commands from the repository root. This guide uses the frozen PatentSBERTa title-and-abstract vectors for the 2004–2016 HUPD corpus in A61K, G06F, and H01L.

## Get the two embedding files

| Path under the repository | Contents | Size |
|---|---|---:|
| `data/vectors/patentsberta.npy` | 816,983 rows × 768 dimensions, NumPy `float32` | 2,509,771,904 bytes |
| `data/vectors/patentsberta_ids.parquet` | Row-aligned `application_number`, `filing_date`, and `field` | 4,231,348 bytes |

Together they take **2.514 GB** (2.341 GiB). The finished pair exists in Jules's checkout and in `/home/jsilvest/patent-novelty-ml/data/vectors/` on SCITAS Kuma. Jules's Kuma folder is private. Ask Jules for an authorized team copy, or regenerate the pair below from the inputs in the [data guide](data.md). Keep both files together under the Git-ignored `data/` directory.

To copy from a SCITAS directory that your own account can read, substitute your Gaspar username and the path to that copy:

```sh
mkdir -p data/vectors
for file in patentsberta.npy patentsberta_ids.parquet; do
  rsync -rt --partial --progress \
    "YOUR_GASPAR@kuma.hpc.epfl.ch:/ACCESSIBLE/PATH/data/vectors/$file" data/vectors/ || break
done
```

To verify the copied original, run `shasum -a 256 data/vectors/patentsberta.npy data/vectors/patentsberta_ids.parquet` (or `sha256sum` on Linux) and compare:

```text
1ef2094e0b616d47fb44e60dfa0250eca612d910ddaec81e64670891b0433fd7  data/vectors/patentsberta.npy
6b677c43505410f9584694407470a3c7c16e3f04be3d8fe17344e2c55e2113bd  data/vectors/patentsberta_ids.parquet
```

## Regenerate the embeddings

Use Python 3.12 and install the numerical dependencies in a virtual environment. For a CUDA cluster, use an environment with a CUDA-enabled PyTorch build.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas pyarrow scipy scikit-learn
python -m pip install 'torch>=2.6' 'transformers==5.3.0' filelock
```

Copy `data/raw/hupd_metadata_2022-02-22.feather` and all 13 yearly Parquets from `data/text/text_2004.parquet` through `data/text/text_2016.parquet` into the checkout. The builder downloads the pinned PatentSBERTa checkpoint on first use. It encodes title plus abstract with a 256-token cap, takes the CLS vector, and L2-normalizes it. Each row in the array corresponds to the same row in the ID Parquet. The build checkpoints under `data/vectors/.patentsberta_work/`. To resume an interrupted build, rerun with the same inputs and device precision. A regenerated array can differ slightly across devices or library versions.

Start encoding and open its progress page:

```sh
python src/run_patentsberta.py --stages encode --device auto --open
```

## Train with the live dashboard

You need the two embedding files plus `data/processed/applications.parquet` and `data/features/claims_basic.parquet`. See the [data guide](data.md) for those tables. The training scripts use the official application labels and separate chronological splits for pre-AIA and post-AIA.

Logistic regression uses the CPU. Install PyTorch for the neural stages. On a laptop use `--device auto` or `--device mps` for Apple Silicon. In an allocated GPU job on Kuma, use `--device cuda`.

```sh
# Train logistic regression first and open the progress page.
python src/run_patentsberta.py --stages logistic --open

# Run both neural model families on the existing embeddings.
python src/run_patentsberta.py --stages neural joint --device auto --open

# Reproduce logistic, both neural families, and validation-selected tuning.
python src/run_patentsberta.py --stages logistic neural joint tune --device auto --open
```

The launcher prints the dashboard address, normally **http://127.0.0.1:8765/**. It shows encoding counts or training epochs, stage status, and held-out ROC-AUC and macro F1 as they become available. Use `--port 0` for another free port. The page is local to the machine running the command. In a headless run, leave out `--open` and use `--exit-when-done` so the job exits after training. Follow the printed log files from the shell on that machine.

Each invocation saves its own logs, CSV reports, and model checkpoints under `data/runs/patentsberta-*/`. The embeddings themselves live in the shared `data/vectors/` location across runs. Keep the launcher terminal open while training. After completion, press Ctrl-C to close the dashboard.

## Load the vectors in another model

Use the application ID to map labeled rows to vector rows. Preserve leading zeros and use the official `block` and `split` columns for evaluation.

```python
import numpy as np
import pandas as pd

vectors = np.load("data/vectors/patentsberta.npy", mmap_mode="r")
ids = pd.read_parquet("data/vectors/patentsberta_ids.parquet")
apps = pd.read_parquet("data/processed/applications.parquet")

assert vectors.shape == (len(ids), 768) and vectors.dtype == np.float32
assert ids["application_number"].is_unique
train = apps.loc[
    apps["block"].eq("pre") & apps["split"].eq("train") & ~apps["parse_flag"].astype(bool)
]
index = pd.Index(ids["application_number"].astype(str).str.zfill(8))
rows = index.get_indexer(train["application_number"].astype(str).str.zfill(8))
assert (rows >= 0).all()
x_train = vectors[rows]
y_train = train[["y102", "y103"]].to_numpy()
```

The memory map lets you select rows before materializing a training matrix. Keep the patent-level train, validation, and test split intact when fitting preprocessing or model parameters.
