# Can Patent Text Predict Novelty and Obviousness Rejections?

**Novelty Measures, Claim Text and Examiner History**

CS-433 Machine Learning for Science, EPFL, Fall 2026.
Daniela Hu · Sergi Boned Ferrer · Jules Silvestre.
Supervisor: Davide Bavato (ENTC).

We predict whether the first non-final US patent office action raises a novelty
(§102) or obviousness (§103) rejection. We study applications filed in 2008–2016
in computing, semiconductors and pharmaceuticals, using chronological splits
and separate cohorts before and after the 2013 America Invents Act reform.
An application can receive both rejection labels.

Our experiments start by reimplementing familiarity, Foster's measures and
new-word counts from the literature. We then compare these features with patent
text, retrieved prior art and examiner history using logistic regression,
gradient-boosted trees, neural networks and an exploratory Qwen experiment.
The target is an observed examination decision, not the final grant outcome.
See the **[report](report/report.pdf)** for methods, results and limitations.

## Installation

Run all commands from the repository root, using Python 3.12:

```sh
python3.12 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For training on prepared tabular data only, `requirements-cpu.txt` provides the
smaller environment. We used EPFL's **SCITAS cluster** for some of the more
computationally demanding text-model and Qwen experiments. Tabular models can
run locally on CPU; full text encoding and large-model training require more
memory and, in practice, GPU resources. For those workflows, use the relevant
model guide and a compatible CUDA/PyTorch environment.

## Data access and folder layout

Download the project inputs from the shared [OneDrive/SharePoint folder](https://epflch-my.sharepoint.com/:f:/g/personal/sergi_bonedferrer_epfl_ch/IgBDHEBScrPQT7NonhVsXIcRAWxsVUaQHu_CPfBDpm-9zjc?e=MhUT3h),
`patent-novelty-data`, the primary data source for reproducing the experiments.
If the shared folder is inaccessible, request access from the authors.
The [data guide](docs/data.md) also documents the public HUPD, USPTO and
PatentsView sources and how to prepare their files.

Download the inputs for the model you want to run into the following layout.
These paths are relative to the repository root; large data files are not stored
in Git.

```text
data/
├── processed/
│   └── applications.parquet
├── features/
│   ├── claims_basic.parquet
│   ├── familiarity.parquet
│   ├── foster.parquet
│   └── new_words.parquet
├── vectors/
│   ├── patentsberta.npy
│   └── patentsberta_ids.parquet
├── text/
│   └── text_2004.parquet ... text_2016.parquet
└── raw/
    └── original source files described in docs/data.md
```

| Files | Required for |
|---|---|
| `processed/applications.parquet` | Labels, controls, examiner identifiers and fixed train/validation/test splits for the models |
| `features/claims_basic.parquet` | Claim counts and lengths used by the tabular and PatentSBERTa models |
| `features/familiarity.parquet`, `foster.parquet`, `new_words.parquet` | Literature-feature comparisons |
| Both `vectors/patentsberta*` files | Title/abstract PatentSBERTa classifiers; vector rows must remain aligned with the ID file |
| `text/` and `raw/` | Regenerating features and embeddings rather than using prepared inputs |

For the basic tabular and examiner models, only the applications and claim-feature
files are needed. Add the three literature-feature files for the combined
comparison. Claims-text, retrieval and Qwen experiments require further prepared
inputs and checkpoints; their paths are given in the [model guides](src/patent_novelty/models/README.md).
The layout above is not a complete input list for those larger workflows.

Preserve application IDs, including leading zeros, and the supplied `block` and
`split` columns. The code uses chronological training, validation and test sets;
randomly splitting the data would change the experiment.

## Train the models

### Tabular models and literature measures

With the prepared applications and feature files in place:

```sh
# Logistic regression on controls and claim statistics
python run.py baseline --features claims_basic

# Add familiarity, Foster measures and new-word counts
python run.py baseline --features claims_basic familiarity foster new_words

# Matched boosted trees with and without the literature features
python run.py literature-trees

# Evaluate the saved tree predictions separately within each field
python run.py field-results
```

The baseline workflow compares feature sets and selects logistic regularization
using training-year cross-validation. The tree workflow selects its configuration
on validation data. Both evaluate on the held-out chronological test set.
`field-results` evaluates the pooled tree models within each field; it does not
train separate models for computing, semiconductors and pharmaceuticals.

If the literature-feature files are missing, regenerate them after obtaining
the raw inputs and historical text listed in the [data guide](docs/data.md):

```sh
python -m nltk.downloader stopwords
python run.py familiarity
python run.py foster
python run.py new-words
```

For rebuilding the applications, claim statistics and other features, follow the
[pipeline guide](docs/pipeline.md). Feature generation uses the historical corpus,
so a small labelled sample is not a substitute for those inputs.

### Examiner-history models

```sh
python run.py examiner
python run.py examiner-neural
```

These train logistic regression and MLP models using controls, claim statistics
and examiner-history features. Historical rejection rates are constructed within
the training procedure; they should not be computed from test labels.

### Text and large-language-model experiments

For title/abstract models, place the two PatentSBERTa vector files under
`data/vectors/`, alongside the prepared applications and claim features:

```sh
python run.py text-logistic
python run.py text-mlp --device cpu
```

The encoder is frozen; these commands train the downstream classifiers. With a
compatible GPU environment, use `--device cuda` for the MLP. To obtain or regenerate
the embeddings, follow the [PatentSBERTa guide](docs/patentsberta.md).

The [model index](src/patent_novelty/models/README.md) documents the additional
TF-IDF, claims-text and retrieval workflows. The [Qwen guide](docs/qwen-patent-lora.md)
explains its input preparation, checkpoint paths and LoRA training stages.
Use `python run.py --help` to list workflows and
`python run.py <COMMAND> --help` for arguments.

## Outputs and checks

Training writes metrics to `results/`; some workflows also save models or
predictions under `data/`. Running an experiment can replace its existing outputs.
For a separate baseline result, pass a tag, for example
`python run.py baseline --features claims_basic --tag my_baseline`.
The [results guide](results/README.md) maps saved outputs to report comparisons.
The [results notebook](notebooks/results.ipynb) displays saved results; training
code lives in `src/patent_novelty/`.

```sh
python -m pip check
python -B -m unittest discover -s tests -v
```

The CPU environment and representative training commands have been checked;
see [verification details](docs/training-environment.md). Full GPU retraining
has not been independently verified. Qwen's reported values were checked against
saved metrics exports, not rescored from raw predictions; see [Qwen evidence](docs/qwen-evidence.md).
