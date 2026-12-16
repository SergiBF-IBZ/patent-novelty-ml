# Full research pipeline


Run from the repository root, in this order. Every script's docstring explains its inputs and outputs.
Design choices (splits, label definitions, leakage rules, hyperparameters) are explained in
[docs/decisions.md](decisions.md).

**1. Data** — download instructions in [docs/data.md](data.md) (HUPD, USPTO Office Action
Research Dataset, PatentsView). Post-AIA labels come from the USPTO Office Action Rejection API and
need a free API key in the environment variable `USPTO_API_KEY` (never in the code).

| Step | Script |
|---|---|
| Applications in scope (3 fields, 2004–2016) | `make_target_list.py` |
| Text of each application (one HUPD year at a time) | `extract_text.py <YEAR>` |
| Post-AIA labels from the API | `download_api_labels.py`, `make_labels_post_aia.py` |
| Shared applications table (labels, splits, controls, examiner) | `make_applications.py` |

**2. Features** (written to `data/features/` and `data/vectors/`)

| Feature | Script |
|---|---|
| Claim structure | `build_claim_features.py` |
| Fleming familiarity | `build_familiarity.py` |
| Foster, Shi and Evans measures | `build_foster.py` |
| Arts et al. new words | `build_new_words.py` |
| TF-IDF / SVD and PatentSBERTa vectors | `build_text_vectors.py --method tfidf`, `--method patentsberta` |
| Similarity to earlier documents | `build_similarity_features.py` |
| Citation lookback (choice of the 15-year window) | `citation_age.py` |

**3. Models and analyses** (written to `results/`)

| Analysis | Script |
|---|---|
| Baseline ladder, logistic regression, C tuned by leave-one-year-out CV | `evaluate.py --features ...` |
| Classic measures: association with rejections | `replication_associations.py` |
| Text models (TF-IDF, PatentSBERTa, boosted trees, MLPs) | `evaluate_text_vectors.py`, `evaluate_boosted_trees.py`, `evaluate_patentsberta.py`, `evaluate_patentsberta_mlp.py`, `tune_patentsberta_mlp.py` (see [docs/patentsberta.md](patentsberta.md)) |
| Examiner strictness | `examiner_strictness.py` |
| Reliability of examiner rates | `examiner_reliability.py` |
| Stability over time and across the 2013 law change | `stability.py` |
| Neural network and joint §102/§103 | `neural_and_joint.py` |
| Decile table | `deciles.py` |
| Report tables and figures | `make_figures.py` |

## Data and privacy

No data is stored in the repository. Examiner names are never saved: examiners are anonymous integer
IDs, and only aggregates are reported.

## External libraries, models and data

scikit-learn, pandas, NumPy, SciPy, PyTorch, Hugging Face Transformers, NLTK, NetworkX, matplotlib;
the PatentSBERTa model (AI-Growth-Lab/PatentSBERTa); HUPD (Suzgun et al.); USPTO Office Action
Research Dataset and Office Action Rejection API; PatentsView. Versions in `requirements.txt`.
