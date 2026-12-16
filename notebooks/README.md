# Results notebook

`results.ipynb` reads saved CSVs and figures. It does not train models, build
features, define functions, or download data. Run it from the repository's
notebooks directory with pandas and matplotlib available.

Implementation and data audits live in `src/patent_novelty/`. Rebuild displayed
report tables with `python run.py report --tables-only` from the repository root.
Outputs are deliberately cleared so Git stores a small, readable notebook.
