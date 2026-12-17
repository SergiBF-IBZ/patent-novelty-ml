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
checks, see [implementation notes](../../../docs/model-code.md).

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
