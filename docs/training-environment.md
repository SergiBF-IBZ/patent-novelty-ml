# Training-environment verification

Verified locally on 17 December 2026 with Python 3.12.7 on macOS arm64 in a new
virtual environment, without access to system site-packages.

## Install

```sh
python3.12 -m venv .venv-training
.venv-training/bin/python -m pip install -r requirements.txt
.venv-training/bin/python -m pip install -e . --no-deps
.venv-training/bin/python -m pip check
.venv-training/bin/python -B -m unittest discover -s tests -v
```

For only prepared-data CPU models and their checks, install `requirements-cpu.txt`
instead. It pins the scientific libraries used for the local literature-tree
experiment and PyTorch 2.5.1 for the downstream MLP checks. The larger requirements
file additionally installs feature/data utilities, Transformers and notebook tools.

The previous requirements installed newer scientific packages than the local
experiment used. That installation resolved successfully, but scikit-learn 1.9.0
rejected empty inputs in an existing metric edge-case check. We restored the
known experiment versions rather than changing model behavior or weakening the
check. The corrected environment passes `pip check` and all 18 repository tests,
including logistic regression, scikit-learn MLP and PyTorch training/refit
comparisons against saved reference outputs.

## Training checks

In an isolated data directory, we selected 2% of applications within each
period/split/field group using seed 0 (10,209 rows before parsing-flag exclusion),
and retained their prepared feature rows. These commands completed:

```sh
python -B run.py baseline --features claims_basic familiarity foster new_words
python -B run.py literature-trees --bootstrap 20 --threads 2
python -B run.py examiner-neural
```

The sample check used 20 bootstrap draws to test execution, not to estimate report
uncertainty. The published literature-tree run used 400. `PATENT_PROJECT_ROOT`
pointed to an isolated directory with `data/` and `results/`, so these checks did
not replace report inputs or reported metrics. The tree runner also expects
`src/` there when hashing its feature builders; the audit linked the current
source directory. Sample scores do not reproduce full-cohort report scores.

## Full-cohort baseline comparison

We also reran `python -B run.py baseline --features claims_basic` on the complete
prepared dataset in the clean CPU environment, with results written outside the
project's report inputs. All 12 model/period/target rows match the existing
`results/results_controls_claims_basic.csv` in CV, validation and test AUC,
confidence bounds (at four-decimal stored precision), cohort counts and base rates.
The verification output is `results/provenance/cpu_baseline_verification.csv`.

One selected hyperparameter differs: pre-AIA §103 controls-only logistic
regression selects C=0.1 instead of the saved C=1.0, despite identical recorded
AUCs. We therefore claim agreement of reported scores at stored precision, not
identical fitted parameters or predictions.

## Limits

This verifies local CPU installation and representative fitting, selection and
evaluation paths. It does not verify CUDA, distributed training, full
PatentSBERTa encoding, or Qwen/LoRA retraining. The cluster is under maintenance;
its original GPU environment remains to be checked. Installing Transformers on
this machine is not evidence that a full GPU workflow has been reproduced.

`results/provenance/training_environment.json` records the environment, commands
and verification scope. The broad `training_environment_verified` submission
flag remains false until the GPU scope is resolved; CPU verification is recorded
separately. Author approval is also separate from successful technical checks.
