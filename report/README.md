# Report

Read **[report.pdf](report.pdf)**. Edit **[main.tex](main.tex)**.
The main text is limited to four pages; ethics, references and appendices follow.
Daniela's missing numerical results are intentionally blank. This is a draft for
team review, not a completed submission.

## Build from saved results

```sh
python -m venv .venv-report
.venv-report/bin/python -m pip install -r requirements-report.txt
# Install Tectonic separately, for example: brew install tectonic
.venv-report/bin/python run.py report
```

Run from the repository root. No patent data, model weights or GPU are required.
The first Tectonic run downloads its TeX resources; subsequent builds use its cache.
`vendor/IEEEtran.cls` is the unmodified course-template class, retaining its
original license. Source: the course's `projects/project1/latex-example-paper`.

For CSV/LaTeX tables alone, Python's standard library is sufficient:

```sh
python run.py report --tables-only
python run.py check
```

The build updates report figures/tables, compact result exports and `report.pdf`.
It does not alter training results. Compiler logs and previews belong in ignored
`.build/`. The final table's source rows are recorded in
`results/results_report_table.csv`; unavailable values have `status=pending`.

## Complete Daniela's part

Once her files arrive, put the three `results_replication_*.csv` exports in
`results/`. With the feature Parquets available, the requested predictive run is:

```sh
python run.py baseline --features claims_basic familiarity foster new_words
```

The report builder reads the default output
`results_controls_claims_basic_familiarity_foster_new_words.csv` automatically.
It fills the per-family rows and the combined row; missing files leave blank cells,
while duplicate or malformed selections fail loudly. The individual family rows
include controls but not claim statistics. For matched incremental effects of each
family beyond claims, run explicit ablations separately and document their samples.

The association results need scientific review, not automatic prose generation:
check signs, effect sizes, uncertainty, field differences and adaptation choices.
Then replace the reserved appendix cells and the pending-results prose in `main.tex`,
and revise the abstract and conclusion if the new evidence changes them. Do not
reuse the old `11_new_words.ipynb` correlations for the current implementation.

## Before submission

1. Integrate and interpret Daniela's exports.
2. Verify the Qwen snapshots against original cluster metrics, or omit those numbers.
3. Supply a data-snapshot URL and checksum; test the core pipeline in its documented environment.
4. Have all authors review the scientific claims, author details and AI-use disclosure.
5. Freeze the approved repository commit and fill `submission.json` with its URL.
6. Run `python run.py check --strict`, rebuild and inspect the final PDF.

The course requires the submission URL to identify an exact commit, not `main`.
No changes have been committed or pushed by the report-generation workflow.
