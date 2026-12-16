# Python architecture

All implementation lives in `patent_novelty/`. From the repository root use
`python run.py --help`; after an editable installation, `patent-novelty` and
`python -m patent_novelty` expose the same commands.

| Package | Responsibility |
|---|---|
| `data` | Acquisition, labels, application tables and historical corpora |
| `features` | Literature measures, claim parsing, embeddings and retrieval inputs |
| `models/baseline.py` | Controls and the literature-feature ladder |
| `models/text` | TF-IDF, frozen encoders, MLPs and claims experiments |
| `models/retrieval` | Corpus expansion and neighborhood models |
| `models/examiner` | Examiner-history models |
| `models/qwen` | Prompt preparation, inference, LoRA and metrics |
| `evaluation` | Shared preprocessing, validation selection, metrics and robustness |
| `diagnostics` | Explicitly invoked data and submission audits |
| `reporting` | Tables, plots and PDF generation from saved outputs |

Shared helpers are imported from their owning module, never from notebooks.
`config.py` resolves the repository root independently of the working directory;
`PATENT_PROJECT_ROOT` can override it. Keep data and model checkpoints out of Git.
Use a separate output directory or tag for exploratory runs.

Removed exploratory implementations are not required by retained workflows;
their saved CSVs remain historical evidence, not independently reproducible runs.
