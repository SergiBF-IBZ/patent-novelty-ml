# Reproducibility audit and submission plan

Audit date: 16 December 2026. The repository contains substantial experiments,
but a reproducible report is not the same as a reproducible training pipeline.

## What a reader can reproduce now

- The compact summary and its source mapping use only Python's standard library.
- The complete report was built in a fresh Python 3.12.7 virtual environment with
  `run.py report`, `requirements-report.txt` and Tectonic. The report
  requirements capture the installed direct and transitive dependencies. This path does not require training data.
- Original experiment CSVs remain intact. Report selection uses saved validation
  AUC, and paired comparisons retain their reference/model identities.

## What remains incomplete

| Finding | Consequence | Required resolution |
|---|---|---|
| Daniela's current feature Parquets and replication exports are absent locally | The central literature comparison cannot yet be reported | Integrate her exports and interpret them before claiming improvement over literature baselines |
| `requirements.txt` describes an unverified full environment | A successful report build does not validate full retraining | Export the actual CPU/GPU environments and test representative commands in fresh environments |
| The old Transformers placeholder was invalid | Installation previously failed before resolution | Replaced with 5.3.0 from the documented encoder setup; other training pins remain unverified |
| Shared data has no stable public/team download URL and checksum in the submission metadata | Another reader cannot acquire identical inputs from the README alone | Publish an authorized timestamped data bundle; record URL, schema and SHA-256 |
| Scheduler launch scripts were removed from the repository | Python training code remains, but cluster submission is no longer included | Configure resources and scheduling for your environment before full retraining |
| Qwen's final metrics are notebook snapshots locally | Numbers can be transcribed but not independently recomputed | Retrieve original metrics and matched predictions, or remove the numerical Qwen comparison |
| Filing-time language overstates some timing guarantees | Earlier filing dates are not necessarily public-text or label-availability dates | Describe historical pool and outcome timing accurately; use separate strict-date diagnostics |
| Many exploratory experiments reused the test periods | Best observed test scores are optimistic summaries of a search | Keep test-selected blends out of headline results and disclose reuse |

The implementation now lives in `src/patent_novelty`, grouped by data, features,
models, evaluation, diagnostics and reporting. Shared parsing and metrics were
extracted before deleting obsolete exploratory runners and monitoring dashboards.
The only notebook presents saved results. See [the architecture](../src/README.md)
for the retained workflows.

Saved experiment CSVs were retained, including historical experiments whose
runners were removed. Those historical outputs are not promises of rerunnability.
Qwen's transcribed notebook tables are preserved in
`results/provenance/qwen_notebook_snapshots.json`; they still need verification
against the original cluster predictions. Full GPU retraining remains unverified.

## Supervisor and course expectations

Davide Bavato's **AI 4 Science brief**, 12 November 2026, asks for a short
CS/social-science literature review, a specific discussion of patentability and
§102/§103, critical dataset assessment, replication of established measures, and
reasoned improvements. Insight into expert assessment matters more than model
complexity. The report therefore starts with the literature measures, distinguishes
adaptation from exact replication, and reserves their missing results rather than
inventing a successful comparison. This is a paraphrase of the briefing, not a
claim that the supervisor has reviewed this draft.

The [course project specification](https://github.com/epfml/ML_course/blob/main/projects/project2/project2_description.pdf)
requires a four-page LaTeX PDF, an ethical-risks section of 200–400 words outside
that limit, an AI-use appendix, documented reproducible Python code, and a GitHub
URL pinned to the final commit. References and appendices may be additional pages;
appendices may not be graded. The stated deadline is 17 December 2026 at 16:00.
The [course page](https://www.epfl.ch/labs/mlo/machine-learning-cs-433/) confirms the date.

Run `python run.py check --data` to see missing local inputs;
use `--strict` only when checking readiness for final submission. Confirmation
flags in `report/submission.json` require actual review, not just a file's presence.

## Package migration checks

The cleanup was checked with `python -m unittest discover -s tests -v` (five
passing tests), Pyflakes (no findings), package installation, internal-import and
symbol checks, shell syntax checks, and execution of every results-notebook cell.
The report rebuilt successfully in the separate report environment. All 52 saved
CSV files present before cleanup retained identical scientific fields and rows;
only Qwen provenance column names changed. At that stage, the six shared evaluation functions and first-independent-claim
parser matched their original function bodies exactly. A subsequent readability
refactor of logistic and neural training code is documented with numerical
checks in [model implementation notes](model-code.md).

These checks cover the refactor and saved-output workflow, not full GPU training,
live API audits or Slurm execution. The original working files were backed up
outside the repository before removal, along with the temporary migration inventory.
Uncommitted source files are not recoverable from Git history alone.
