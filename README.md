# Can Patent Text Predict Novelty and Obviousness Rejections?

CS-433 Machine Learning for Science, EPFL, Fall 2026.
Daniela Hu · Sergi Boned Ferrer · Jules Silvestre. Supervisor: Davide Bavato.

We predict novelty (§102) and obviousness (§103) rejection flags in the first
non-final office action for US patent applications in computing, semiconductors
and pharmaceuticals. We reimplement literature novelty measures and compare
logistic regression, boosted trees, text neural networks and examiner-history
models using chronological splits before and after the 2013 AIA reform.

**[Report](report/report.pdf)** · **[Model guide](src/patent_novelty/models/README.md)** · **[Results and evidence](results/README.md)**

## Install

Use Python 3.12 and run commands from the repository root:

```sh
python3.12 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For prepared-data CPU models, `requirements-cpu.txt` is a smaller alternative.
We used EPFL's SCITAS Kuma cluster for demanding text and Qwen experiments;
full encoding and large-model training need a compatible CUDA/PyTorch environment.

## Get the data

Download the required inputs from the shared **[OneDrive folder](https://epflch-my.sharepoint.com/:f:/g/personal/sergi_bonedferrer_epfl_ch/IgBDHEBScrPQT7NonhVsXIcRAWxsVUaQHu_CPfBDpm-9zjc?e=MhUT3h)**
and place them under `data/` at the repository root. Request access from the
authors if needed. Large data files are excluded from Git.

| Local path | Needed for |
|---|---|
| `data/processed/applications.parquet` | All models: labels, controls, examiner IDs and fixed splits |
| `data/features/claims_basic.parquet` | Claim statistics for the reported models |
| `data/features/familiarity.parquet` | Literature-feature comparisons |
| `data/features/foster.parquet` | Literature-feature comparisons |
| `data/features/new_words.parquet` | Literature-feature comparisons |
| `data/vectors/patentsberta.npy` | Frozen title/abstract embeddings |
| `data/vectors/patentsberta_ids.parquet` | Matching embedding row IDs; keep aligned with the array |

Preserve leading zeros in application IDs and the supplied `block` and `split`
columns. Claims/context ensembles and Qwen require additional caches and
checkpoints described in the [model guide](src/patent_novelty/models/README.md).
Shared-folder permissions and full input coverage have not been independently verified.

If prepared inputs are missing, the [data guide](src/patent_novelty/data/README.md)
gives public sources, acquisition commands and feature-generation inputs.

## Train the reported models

```sh
# Controls and claim statistics: logistic regression
python run.py baseline --features claims_basic

# Literature features: logistic regression and matched boosted trees
python run.py baseline --features claims_basic familiarity foster new_words
python run.py literature-trees
python run.py field-results

# Examiner history: logistic regression and MLP
python run.py examiner
python run.py examiner-neural

# Frozen title/abstract embeddings: run all three in this order
python run.py text-logistic
python run.py text-mlp --device cpu
python run.py text-tune --device cpu
```

`text-tune` selects the MLP reported in Table I and uses checkpoints from the
preceding commands for paired comparisons. `text-mlp` alone trains the original
MLP. With a compatible GPU environment, replace `--device cpu` with `--device cuda`.
`field-results` evaluates the fitted trees by field; it does not train new models.

For **claims/context ensembles**, follow the [prepared-input recipe](src/patent_novelty/models/README.md#ensemble-reproduction).
For **Qwen**, see [preparation and training](src/patent_novelty/models/README.md#qwen-training).
The [reproduction map](src/patent_novelty/models/README.md#main-table-reproduction-map)
links every main-table model to its inputs, command and result file.
Use `python run.py <COMMAND> --help` for options.

Training writes metrics to `results/` and may save models/predictions under
`data/`; rerunning can overwrite outputs. The [results index](results/README.md)
identifies source CSVs and contains uncertainty, seed-variability and coverage summaries.

## Code organisation

- `src/patent_novelty/data/`: acquisition and dataset construction.
- `src/patent_novelty/features/`: literature, text and retrieval features.
- `src/patent_novelty/models/`: model definitions, selection and training.
- `src/patent_novelty/evaluation/`: metrics, replication and robustness analyses.
- `tests/`: regression checks; no notebooks are required to run the models.

## Verification scope

```sh
python -m pip check
python -B -m unittest discover -s tests -v
```

The clean CPU environment passed all 18 tests and representative training runs.
A full-cohort baseline rerun matched saved scores at their recorded precision;
see [verification details](results/README.md#cpu-verification-details).
Full GPU retraining remains unverified. Qwen values were checked against saved
metrics exports, not independently rescored from raw predictions.
