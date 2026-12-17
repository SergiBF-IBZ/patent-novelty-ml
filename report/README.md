# Report

Read **[report.pdf](report.pdf)**. Edit **[main.tex](main.tex)**.
The main text is limited to four pages; ethics, references and appendices follow.
The literature-measure results, matched boosted-tree comparison and within-field
analysis are included.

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

## Literature-measure evidence

The three `results/results_replication_*.csv` exports contain the association
and field-distribution results discussed in the report. The combined logistic
comparison is saved in
`results/results_controls_claims_basic_familiarity_foster_new_words.csv`.
With the required feature Parquets available, reproduce these analyses with:

```sh
python run.py replication
python run.py baseline --features claims_basic familiarity foster new_words
```

The report builder reads the individual-family and combined logistic outputs.
Individual-family rows include controls but not claim statistics; they are not
matched ablations of each family beyond claims. The main table also includes
matched boosted trees with and without all literature measures. Their saved
outputs, regeneration commands and within-field evaluation are documented in
[the literature-tree guide](../src/patent_novelty/models/README.md#literature-feature-tree-check).

Association estimates and predictive AUC answer different questions. Interpret
signs, effect sizes, uncertainty and field differences alongside the adaptations
of the original measures. Combined predictive gains cannot be assigned to a
single measure family without additional ablations.

The course requires the submission URL to identify an exact commit, not `main`.
