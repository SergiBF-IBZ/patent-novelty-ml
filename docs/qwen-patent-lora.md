# Qwen LoRA for first-office-action rejections

For the completed pilot snapshot and its limitations, see the
[short results handoff](additional-experiments.md) and
[Qwen snapshot CSV](../results/results_qwen_snapshot.csv). The CSV has been checked against local full-precision metrics exports; see
[the evidence note](qwen-evidence.md). Raw predictions remain unavailable for rescoring.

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
