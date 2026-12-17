# Implemented models

Folders identify the representation or information used by a model. Filenames
identify the classifier or the workflow. Familiarity, Foster and new-word measures
are **features**, implemented in `../features/`; they enter the tabular classifiers.

| Family | Models implemented | Start here |
|---|---|---|
| Tabular patent features | Majority baseline; logistic regression on controls, claim statistics and literature measures | [`tabular/literature_logistic.py`](tabular/literature_logistic.py) |
| Tabular examiner features | Logistic regression; MLPs with separate binary or joint outcomes | [`tabular/examiner_logistic.py`](tabular/examiner_logistic.py), [`tabular/examiner_mlp.py`](tabular/examiner_mlp.py) |
| TF-IDF / SVD text | Logistic regression on sparse TF-IDF or reduced text vectors | [`tfidf_logistic.py`](tfidf_logistic.py) |
| Frozen PatentSBERTa text | Logistic regression; MLPs with two rejection heads or four joint outcomes; residual and separate-branch variants | [`patentsberta/evaluate_logistic.py`](patentsberta/evaluate_logistic.py), [`patentsberta/train_mlp.py`](patentsberta/train_mlp.py), [`patentsberta/mlp_architectures.py`](patentsberta/mlp_architectures.py) |
| Historical patent similarity and context | Similarity-feature logistic regression; boosted trees; MLPs; context networks using concatenation, interaction or attention; seed ensembles | [`prior_art/corpus_similarity_logistic.py`](prior_art/corpus_similarity_logistic.py), [`prior_art/compare_models.py`](prior_art/compare_models.py), [`prior_art/seed_ensemble.py`](prior_art/seed_ensemble.py) |
| Qwen3 | Frozen prompt classifier; LoRA-adapted model with a two-output classification head | [`qwen3/prompt_classifier.py`](qwen3/prompt_classifier.py), [`qwen3/lora_classifier.py`](qwen3/lora_classifier.py) |

These are implementations retained for the experiments, not equally successful
models or directly comparable scores. See the report for cohorts and comparisons.
PatentSBERTa is a frozen encoder here; its downstream classifiers are trained.
Qwen3 has both a frozen-prompt experiment and a fine-tuned LoRA experiment.

## Supporting workflows

Within `patentsberta/`:

- `train_mlp.py`: basic text MLP definitions, fitting and evaluation.
- `mlp_architectures.py`: residual and alternative branch definitions.
- `train_claims_mlp.py`: reference/wider/separate-branch networks and shared fitting.
- `tune_mlp.py`, `select_claims_mlp.py`: validation-based configuration selection.
- `mlp_configs.py`: shared hyperparameter settings.
- `claims_pipeline.py`: claim-view encoding and distributed training orchestration.
- `pilot_claim_representation.py`, `pilot_encoder_window.py`: representation and window comparisons.

Within `qwen3/`, `prepare_inputs.py` assembles inputs and
`evaluate_predictions.py` scores saved predictions. They are not extra models.
`prior_art/compare_models.py` contains both the candidate definitions and their
selection workflow; `seed_ensemble.py` repeats selected networks across seeds.

## Run a model

Use the existing command interface from the repository root; command names and
saved output filenames are unchanged. For example:

```sh
python run.py baseline --help
python run.py text-logistic --help
python run.py text-mlp --help
python run.py retrieval-train --help
python run.py qwen-lora --help
```

`python run.py --help` lists all workflows. Training requires the data and
CPU/GPU dependencies documented in the root README.

For the course references, library responsibilities, AI assistance and numerical
checks, see [implementation notes](#implementation-notes).

## Literature-feature tree check

`python -B run.py literature-trees --bootstrap 400` compares gradient-boosted
trees on controls plus claim statistics against the same inputs plus familiarity,
Foster and new-word features. It requires all four feature Parquets. Each arm
selects 15 or 31 leaves using validation AUC, refits on training plus validation,
and uses identical test applications. Results, validation scores, paired bootstrap
intervals and input hashes are saved under `results/*literature_trees*`; per-row
predictions stay in ignored `data/predictions/`. This is an exploratory comparison
on previously used test periods, not a fresh confirmatory test.

If the literature Parquets are missing, regenerate them first with
`python -B run.py familiarity`, `python -B run.py foster`, and
`python -B run.py new-words`. These need the raw PatentsView archives, HUPD
metadata and extracted historical text. The new-word builder also needs
NLTK English stopwords (`python -B -m nltk.downloader stopwords`).

<a id="patentsberta-inputs"></a>
<details>
<summary>PatentSBERTa inputs and regeneration</summary>

# PatentSBERTa embeddings and training

Run these commands from the repository root. This guide uses the frozen PatentSBERTa title-and-abstract vectors for the 2004–2016 HUPD corpus in A61K, G06F, and H01L.

## Get the two embedding files

| Path under the repository | Contents | Size |
|---|---|---:|
| `data/vectors/patentsberta.npy` | 816,983 rows × 768 dimensions, NumPy `float32` | 2,509,771,904 bytes |
| `data/vectors/patentsberta_ids.parquet` | Row-aligned `application_number`, `filing_date`, and `field` | 4,231,348 bytes |

Together they take **2.514 GB** (2.341 GiB). The finished pair exists in Jules's checkout and in `/home/jsilvest/patent-novelty-ml/data/vectors/` on SCITAS Kuma. Jules's Kuma folder is private. Ask Jules for an authorized team copy, or regenerate the pair below from the inputs in the [data guide](../data/README.md#raw-data-and-preparation). Keep both files together under the Git-ignored `data/` directory.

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

Run the package workflows directly (use `--help` for their arguments):

```sh
python run.py embeddings --help
python run.py text-logistic --help
python run.py text-mlp --help
python run.py text-tune --help
```

Training requires the prepared application and claim-feature tables. The obsolete
live dashboard was removed; each workflow reports progress to the terminal and
writes its configured outputs. Choose output locations before starting a run.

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

</details>

<a id="claims-training"></a>
<details>
<summary>Claims encoding and training</summary>

# PatentSBERTa claims experiments on SCITAS Kuma

These experiments originally ran on SCITAS Kuma. The scheduler launch scripts
have been archived outside the repository; model, encoding and training code
remain in `src/patent_novelty/models/patentsberta/`. The stages below describe the
original experiment protocol. GPU allocation and scheduling are environment-specific.

## Stage 1. Compare encoder windows

Use the same 8,000 filings as the local claims pilot. One GPU runs 256-token windows and the other runs 512-token windows. Encode title, abstract, and all claims with frozen PatentSBERTa in FP16, 32 windows per batch. Normalize each 768-coordinate CLS vector, then pool the windows into one normalized 768-coordinate vector per filing. Record each configuration's time and validation ROC-AUC before choosing the full-cohort window size. Compare using the same reference neural classifier. Each GPU handles one window size independently.

## Stage 2. Encode the full labeled cohort

Split the eligible pre- and post-AIA applications across the allocated GPUs by application ID. Each worker encodes two separate vectors for each filing:

- The first independent claim, including all its windows.
- The title, abstract, and entire claims section, including all its windows.

Use the window chosen in stage 1, batch size 32, the same frozen encoder and pooling, and atomic checkpoints every 512 filings per worker and year. An interrupted run resumes by reading completed shards. Report the matched counts by split so the four feature comparisons use the same filings with usable claim text.

## Stage 3. Audit and train the neural networks

Train pre-AIA first and post-AIA second. All allocated GPUs train **one network at a time** with Distributed Data Parallel. The global batch is 1,024 filings (256 per GPU with four GPUs or 512 with two). For each cohort use the chronological training, validation, and test splits. Keep the controls and claim counts and lengths fixed.

| Order | Input | Architecture candidates |
|---|---|---|
| 1 | Title and abstract, 768 coordinates | Reference, wider MLP |
| 2 | First independent claim, 768 coordinates | Reference, wider MLP |
| 3 | Title, abstract, and all claims, 768 coordinates | Reference, wider MLP |
| 4 | First claim plus broad text, 1,536 coordinates | Reference, wider MLP, separate branches |

The reference MLP uses ReLU layers of 256 and 64 units. The wider MLP uses 512, 256, and 128 units. The separate-branch model projects the two embeddings to 256 units each with layer normalization and ReLU, and the tabular inputs to 32 units. It concatenates those representations and uses a 256 → 64 trunk. Every architecture produces two sigmoid scores for §102 and §103.

All models use positive-class-weighted binary cross-entropy, AdamW with weight decay 0.03, and seed 0. Pre-AIA uses dropout 0.60 and LR 0.001. Post-AIA uses dropout 0.45 and LR 0.0003. Train up to 30 epochs with patience four on mean validation AUC. Choose the architecture separately for each input using that same validation criterion. Set F1 thresholds on validation and refit each winner on training plus validation for the selected number of epochs.

The run evaluates nine architecture and input combinations per cohort. It writes parameter counts, per-target validation AUC, and AUC on a fixed training sample to diagnose overfitting. It also saves the four selected models per cohort, their preprocessing, test ROC-AUC and macro F1, and paired test AUC comparisons. The architecture selection uses validation only.

## Python entry points

See the [PatentSBERTa guide](#patentsberta-inputs) for inputs and dependencies. Pilot
runs also require the saved vectors and ID index in `data/vectors/first_claim_pilot/`.
Use a CUDA-enabled environment for the original GPU workflow. Inspect arguments
from the repository root:

```sh
python run.py window-pilot --help
python run.py claims-encode --help
```

The claims entry point implements encoding and distributed training. Full
training uses PyTorch Distributed Data Parallel and needs a suitable distributed
launcher. Select the same encoder window by mean pilot validation AUC across
both cohorts and targets; faster encoding breaks exact ties. Set
`PATENT_MODEL_DIR` to a local copy of the pinned checkpoint for offline runs.
Use the same output directory when resuming. These commands do not submit jobs
or allocate GPUs.

</details>

<a id="qwen-training"></a>
<details>
<summary>Qwen preparation and training</summary>

# Qwen LoRA for first-office-action rejections

For the completed pilot snapshot and its limitations, see the
[short results handoff](../../../report/report.pdf) and
[Qwen snapshot CSV](../../../results/results_qwen_snapshot.csv). The CSV has been checked against local full-precision metrics exports; see
[the evidence note](../../../results/README.md#qwen-verification). Raw predictions remain unavailable for rescoring.

The experiment fits Qwen3-4B Instruct with one output per rejection label. It
uses the chronological pre-AIA and post-AIA cohorts independently. Each cohort
has a claims-only run and a run with identical application text plus up to four
earlier US publications' claim excerpts. Both arms include the title and abstract.
The training inputs use the existing passage retrieval cohort, sampled before
the comparison. The training label must be available by the first validation
filing, and each validation label by the first test filing.

For each filing, the preparation job looks up prior publications using the
existing combined claim and title/abstract retrieval rankings. If the current
text names a US publication whose claims are in the cached corpus, it gets
priority. The earlier publication must have been publicly available before the
filing date. The job selects published claim passages by their overlap with
elements of the first independent claim and passes both the identifier and text
to Qwen. It uses available cached US claims and may miss earlier or non-US
references. Examiner citations and applicant disclosure records are excluded
from the inputs. The corpus date rule also excludes later-published references
that may qualify legally as prior art.

Each model uses rank-16 adapters on the attention query and value projections
and a trainable two-output linear classifier. It trains for two epochs with
AdamW, a peak learning rate of 0.0002, and an effective batch size of 32. The
epoch is selected by mean validation ROC-AUC across the two labels. The report
uses the same held-out filings for each model and sets macro F1 thresholds on
validation. It includes a paired bootstrap interval for the AUC difference
between the two Qwen runs. The existing PatentSBERTa ensemble is a matched
prediction benchmark. Its original training cohort and label availability
rules differ from the Qwen experiment.

## Python entry points

The original run directory, `data/runs/qwen-patent-lora-v1`, contains prepared
inputs, predictions, adapters and `metrics.csv`. A local copy of `metrics.csv` is now preserved and checked against the report.
The prepared inputs and predictions would still be needed for independent rescoring. Scheduler launch scripts have
been archived outside the repository.

The retained Python implementation exposes preparation, training and reporting:

```sh
python run.py qwen-lora prepare --help
python run.py qwen-lora train --help
python run.py qwen-lora report --help
```

Supply the output directory, cached retrieval inputs, checkpoint and benchmark
predictions through the command arguments. Train each combination of cohort
(`pre`, `post`) and input mode (`claims`, `passages`) before generating the report.
The original benchmark inputs were under `data/runs/qwen-patent-eval-v1`; the
retrieval cache was under `/scratch/$USER/patent-novelty-ml/prior-art-sweep-v1`.
These are historical locations, not bundled dependencies. GPU resources and
scheduling must be configured for the environment where training runs.

</details>

<a id="implementation-notes"></a>
<details>
<summary>Implementation and course references</summary>

# Model implementation and AI assistance

## Reading the code

The model family index is in [models/README.md]().
The basic classifiers follow a small sequence: prepare inputs, construct a model,
fit on training data, select on validation data, refit, and predict.

| Implementation | What the project code does | Library implementation |
|---|---|---|
| Tabular logistic regression | Builds preprocessing, compares regularization by filing year, evaluates predictions | scikit-learn `LogisticRegression` and preprocessing |
| PatentSBERTa logistic regression | Constructs embedding/tabular matrices and selects regularization on validation | scikit-learn `LogisticRegression`; pretrained PatentSBERTa embeddings |
| Examiner MLP | Builds the preprocessing/network pipeline and selects hidden sizes and regularization | scikit-learn `MLPClassifier` |
| PatentSBERTa MLP | Specifies layers, weighted or joint loss, mini-batch loop, early stopping and refitting | PyTorch layers, autograd, losses and AdamW |
| Claims MLP | Specifies reference, wider and separate-branch networks, with distributed fitting | PyTorch and DistributedDataParallel |

The logistic solvers and scikit-learn MLP optimizer are not handwritten project
implementations. MLP means multilayer perceptron: it is a neural network, not a
separate algorithm category.

## Course references

The official [CS-433 course page](https://www.epfl.ch/labs/mlo/machine-learning-cs-433/)
links to `epfml/ML_course`. The following solution notebooks were downloaded and
read at commit `77e8ded23f505f6e88290935a94f52f34ad315ea`:

- [Lab 5: logistic regression](https://github.com/epfml/ML_course/blob/77e8ded23f505f6e88290935a94f52f34ad315ea/labs/ex05/solution/ex05.ipynb): separate preprocessing, fitting and prediction steps.
- [Lab 7: neural networks](https://github.com/epfml/ML_course/blob/77e8ded23f505f6e88290935a94f52f34ad315ea/labs/ex07/solution/ex07.ipynb): distinguish model construction, one training epoch and validation.
- [Lab 8: neural-network training](https://github.com/epfml/ML_course/blob/77e8ded23f505f6e88290935a94f52f34ad315ea/labs/ex08/solution/ex08.ipynb): make the forward pass, loss, backward pass and optimizer step explicit.

These are organizational references, not replacement algorithms. The project
retains its original solvers, loss weighting, optimizer, batching, random draws,
layer order, checkpoint keys, stopping rules and validation criteria. No course
notebooks were added to this repository. No learning-rate scheduler or course
DataLoader was substituted into the existing training loop.

## Verification and limits

`python -B -m unittest discover -s tests -v` checks fixed pre-refactor outputs in
`tests/fixtures/model_outputs.json`, including missing numeric values, an unseen
category, filing-year CV, all six examiner-MLP candidates, and both PyTorch output
heads. The PyTorch fixture includes two batches per epoch, dropout, epoch selection,
fixed-epoch refitting, predictions and final weights. Fixtures were captured before
editing the implementations, not regenerated to accept the new implementation.

A separate old-versus-new execution on 800 sampled real filings produced identical
baseline, examiner-MLP and joint-outcome result CSVs. All 10 locally available
MLP checkpoints loaded with the same layer keys and produced identical predictions
on fixed inputs. A separate embedding-logistic selection/refit check produced
identical result CSVs and eight byte-identical serialized models. A single-worker
CPU DistributedDataParallel run also matched in epoch selection, scores and
weights. The saved research result files were left unchanged.

These checks used Python 3.12, NumPy 1.26.4, scikit-learn 1.6.1 and PyTorch 2.5.1
on CPU. The fixtures use a numerical tolerance for portability. They do not prove
that another library version or a full
multi-GPU rerun will recover the published scores. The original data, preprocessing,
GPU environment and run settings are still needed for that claim.

</details>

## Ensemble reproduction

The main-table claims ensemble is `context_no_prior_art` in the three-seed
workflow. It is not the earlier `claims-select` architecture pilot.
All four variants use seeds 10, 37 and 81 and the same chronological cohorts.

Prepare these directories before running (substitute their real paths):

- `--claims`: encoder output containing `rank-0.complete` through
  `rank-3.complete` and the corresponding `rank-*-*-*.npz` shards. The retrieval
  loader expects the original four-worker encoding layout.
- `--banks`: `prior_art_hupd.parquet` and `prior_art_expanded.parquet`.
- `--output`: existing `A61K/`, `G06F/`, `H01L/` neighborhood directories,
  each containing `features.parquet` and the `.npy` context arrays consumed by
  `context_data` in `prior_art/compare_models.py`. This is both an input-cache
  directory and the destination for new predictions and metrics.

Using a compatible GPU environment, run sequentially or schedule each lane:

```sh
for lane in 0 1 2 3 4 5; do
  SLURM_ARRAY_TASK_ID="$lane" python run.py retrieval-ensemble replicate \
    --banks /path/to/banks --claims /path/to/claims --output /path/to/neighborhoods || break
done
python run.py retrieval-ensemble aggregate \
  --banks /path/to/banks --claims /path/to/claims --output /path/to/neighborhoods
```

The lane selects the cohort and seed; it does not allocate GPUs. Aggregate only
once all six runs succeed. The aggregate writes `final_seed_ensembles.csv` and
`seed_paired.csv` in the output directory. Match these to the archived rows in
`results/results_prior_art_sweep_test.csv` and
`results/results_additional_paired.csv`. The compact report export uses the
no-context ensemble and validation-selected context, separately per target and
period. `results/results_report_table.csv` records the compact source selection.
Existing archived CSVs are not automatically replaced by this training recipe.

This documents the retained workflow, not a newly verified GPU rerun. Full cache
regeneration uses the corpus, neighborhoods and claims encoding commands; these
large prepared dependencies are not bundled in Git.

## Main-table reproduction map

All commands run from the repository root. Every model needs
`data/processed/applications.parquet`. The source-row selectors and exact test
cohorts are recorded in [results_report_table.csv](../../../results/results_report_table.csv).

| Report rows | Command or sequence | Additional inputs under `data/` | Saved result in `results/` |
|---|---|---|---|
| Constant, controls, controls + claims | `python run.py baseline --features claims_basic` | `features/claims_basic.parquet` | `results_controls_claims_basic.csv` |
| Individual literature families and combined features | `python run.py baseline --features claims_basic familiarity foster new_words` | All four feature Parquets | `results_controls_claims_basic_familiarity_foster_new_words.csv` |
| Both boosted-tree arms | `python run.py literature-trees` | All four feature Parquets | `results_literature_trees.csv` |
| Title/abstract logistic regression | `python run.py text-logistic` | Claim features and both `vectors/patentsberta*` files | `results_patentsberta_logistic.csv` |
| Tuned title/abstract MLP | `text-logistic`, then `text-mlp --device cpu`, then `text-tune --device cpu` (each via `python run.py`) | Same inputs; first two stages create comparison checkpoints | `results_patentsberta_tuned.csv` |
| Examiner logistic regression | `python run.py examiner` | Claim features; examiner/art-unit columns in applications | `results_examiner.csv` |
| Examiner MLP | `python run.py examiner-neural` | Same examiner inputs | `results_neural.csv` |
| Claims and context ensembles | `retrieval-ensemble replicate` for six cohort/seed combinations, then `retrieval-ensemble aggregate`; see [prepared-input recipe](README.md#ensemble-reproduction) | Four-worker claims shards, prior-art banks and per-field neighborhood caches | Run-directory `final_seed_ensembles.csv` and `seed_paired.csv`; report exports: `results_additional_summary.csv` |

The ensemble recipe requires prepared caches, not just the basic OneDrive files.
Their presence in the shared folder and full GPU execution have not been verified.
The [results index](../../../results/README.md#evaluation-evidence) presents saved paired
uncertainty, seed variability, literature-feature coverage and learning curves.
CPU installation and fitting checks are described [below](../../../README.md#verification-scope).
