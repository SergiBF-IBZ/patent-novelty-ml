# Predicting patent rejections from novelty measures, claim text and examiner history

CS-433 Machine Learning for Science, EPFL, Fall 2026. Daniela Hu, Sergi Boned
Ferrer and Jules Silvestre; supervised by Davide Bavato (ENTC).

We predict novelty (§102) and obviousness (§103) rejections in the first non-final
US office action. The study connects established novelty measures, claim-text
representations, retrieved prior art and examiner history. Predicting a recorded
decision is not the same as measuring an invention's intrinsic novelty.

## Read the report

- **[Report PDF](report/report.pdf)** — four-page main text, then ethics, references and appendices.
- **[Report source and completion steps](report/README.md)** — Daniela's missing results are blank pending her exports.
- **[Reproducibility audit](docs/reproducibility.md)** — what is verified and what remains incomplete.

Claims-text ensembles reach approximately 0.67–0.69 AUC. Retrieved context adds
modest gains; corpus expansion alone adds little. Examiner-conditioned models
reach approximately 0.77 for §103 under a different information setting. The
comparison against all literature measures is still pending; no improvement over
those measures is claimed yet.

## Rebuild the report without patent data

```sh
python -m venv .venv-report
.venv-report/bin/python -m pip install -r requirements-report.txt
# Install Tectonic separately (macOS: brew install tectonic)
.venv-report/bin/python run.py report
```

The first Tectonic build downloads TeX resources. For compact tables only,
`python run.py report --tables-only` needs only Python's standard library.
Run `python run.py check` to list unfinished submission items.
The lightweight report environment is separate from the unverified full training
pins in `requirements.txt`.

## Find the evidence and code

| Location | Read it for |
|---|---|
| [results/](results/README.md) | Saved metrics, compact report inputs and source mapping |
| [src/](src/README.md) | Pipeline and experiment implementations |
| [Model index](src/patent_novelty/models/README.md) | Implemented classifiers and their training workflows |
| [notebooks/](notebooks/README.md) | Read-only presentation of saved results |
| [docs/pipeline.md](docs/pipeline.md) | Full data → features → evaluation workflow |
| [docs/decisions.md](docs/decisions.md) | Splits, labels and method choices |
| [docs/additional-experiments.md](docs/additional-experiments.md) | Detailed interpretation of Jules's extra experiments |

## Reproduce models

Full retraining needs the data described in [docs/data.md](docs/data.md), feature
Parquets, pretrained checkpoints and the relevant CPU/GPU environment. The shared
data snapshot and sample download link are not yet finalized; see
[the audit](docs/reproducibility.md). Data stays under the Git-ignored `data/` directory.
Do not expect a fresh clone to train the full pipeline without those inputs.

Install the training dependencies from `requirements.txt` in your training environment,
then run `python -m pip install -e . --no-deps`. The `run.py` entry point also works
without installing the package. Use `python run.py --help` to list workflows.

With the prepared applications and feature files available:

```sh
python run.py baseline --features claims_basic
python run.py baseline --features claims_basic familiarity foster new_words
python -m patent_novelty.models.tabular.examiner_logistic
```

These commands write evaluation CSVs in `results/`; use `--tag` for an exploratory
baseline run to avoid replacing its report input. A small data sample can test
execution but will not reproduce the full-cohort scores. The existing
`src/patent_novelty/data/sample.py` builds a sample for sharing; its final download location must
be supplied before submission.

## Check changes

```sh
python -m unittest discover -s tests -v
python run.py check
```

Tests guard shared parsing/metrics and the package/notebook boundaries. Submission
checks list missing exports and metadata separately from code errors. The
[architecture guide](src/README.md) explains the retained workflows.

## Sources and privacy

HUPD, USPTO office-action datasets/APIs and PatentsView supply the research data.
Models include PatentSBERTa and Qwen; libraries include scikit-learn, PyTorch and
Transformers. Citations are in the report, with acquisition details in the data
guide. Examiner names are excluded from analysis outputs; reported results are
aggregates. Anonymous identifiers are not a guarantee against reidentification.
