# Full research pipeline


Run from the repository root, in this order. Every workflow's docstring explains its inputs and outputs.
Design choices (splits, label definitions, leakage rules, hyperparameters) are explained in
[docs/decisions.md](decisions.md).

**1. Data** — download instructions in [docs/data.md](data.md) (HUPD, USPTO Office Action
Research Dataset, PatentsView). Post-AIA labels come from the USPTO Office Action Rejection API and
need a free API key in the environment variable `USPTO_API_KEY` (never in the code).

| Step | Script |
|---|---|
| Applications in scope (3 fields, 2004–2016) | `python run.py targets` |
| Text of each application (one HUPD year at a time) | `python run.py extract-text <YEAR>` |
| Post-AIA labels from the API | `python run.py download-labels`, then `python run.py labels` |
| Shared applications table (labels, splits, controls, examiner) | `python run.py applications` |

**2. Features** (written to `data/features/` and `data/vectors/`)

| Feature | Script |
|---|---|
| Claim structure | `python run.py claims` |
| Fleming familiarity | `python run.py familiarity` |
| Foster, Shi and Evans measures | `python run.py foster` |
| Arts et al. new words | `python run.py new-words` |
| TF-IDF / SVD and PatentSBERTa vectors | `python run.py embeddings --method tfidf` or `--method patentsberta` |
| Similarity to earlier documents | `python run.py similarity` |
| Citation lookback (choice of the 15-year window) | `python run.py audit-claims` (see workflow options) |

**3. Models and analyses** (written to `results/`)

| Analysis | Script |
|---|---|
| Baseline ladder, logistic regression, C tuned by leave-one-year-out CV | `python run.py baseline --features ...` |
| Classic measures: association with rejections | `python run.py replication` |
| Text models (TF-IDF, PatentSBERTa, MLPs) | `python run.py text-tfidf`, `text-logistic`, `text-mlp`, `text-tune` (see [docs/patentsberta.md](patentsberta.md)) |
| Matched literature trees and field breakdown | `python run.py literature-trees`, then `python run.py field-results` (see [experiment notes](literature-trees.md)) |
| Examiner strictness | `python run.py examiner` |
| Reliability of examiner rates | `python run.py reliability` |
| Stability over time and across the 2013 law change | `python run.py stability` |
| Examiner MLP and joint §102/§103 | `python run.py examiner-neural` |
| Decile table | `python run.py deciles` |
| Report tables and figures | `python run.py report` |

Use `python run.py <COMMAND> --help` for arguments. Additional claims, retrieval
and Qwen workflows are listed in the [model index](../src/patent_novelty/models/README.md).

## Data and privacy

No data is stored in the repository. Examiner names are never saved: examiners are anonymous integer
IDs, and only aggregates are reported.

## External libraries, models and data

scikit-learn, pandas, NumPy, SciPy, PyTorch, Hugging Face Transformers, NLTK, NetworkX, matplotlib;
the PatentSBERTa model (AI-Growth-Lab/PatentSBERTa); HUPD (Suzgun et al.); USPTO Office Action
Research Dataset and Office Action Rejection API; PatentsView. Versions in `requirements.txt`.
