# Python architecture

All implementation lives in `patent_novelty/`. From the repository root use
`python run.py --help`; after an editable installation, `patent-novelty` and
`python -m patent_novelty` expose the same commands.
Use `python run.py COMMAND --help` for a workflow's options. Arguments after
the command are passed directly to that workflow.

| Package | Responsibility |
|---|---|
| `data` | Acquisition, labels, application tables and historical corpora |
| `features` | Literature measures, claim parsing, embeddings and retrieval inputs |
| `models/tfidf_logistic.py` | Logistic regression on TF-IDF / SVD text |
| `models/patentsberta` | Logistic regression and MLPs on frozen PatentSBERTa embeddings |
| `models/prior_art` | Similarity-feature classifiers, context networks and seed ensembles |
| `models/tabular` | Literature-feature and examiner-history logistic / MLP models |
| `models/qwen3` | Frozen-prompt and LoRA Qwen3 classifiers |
| `evaluation` | Shared preprocessing, validation selection, metrics, deciles and robustness |
| `diagnostics` | Explicitly invoked data and submission audits |
| `reporting` | Tables, plots and PDF generation from saved outputs |

See the [model index](patent_novelty/models/README.md) for the implemented classifiers
and the distinction between model code and supporting workflows.

Shared helpers are imported from their owning module, never from notebooks.
`config.py` resolves the repository root independently of the working directory;
`PATENT_PROJECT_ROOT` can override it. Keep data and model checkpoints out of Git.
Use a separate output directory or tag for exploratory runs.

Removed exploratory implementations are not required by retained workflows;
their saved CSVs remain historical evidence, not independently reproducible runs.
