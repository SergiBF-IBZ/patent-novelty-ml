# Who decides novelty? Predicting patent rejections from text and examiners

CS-433 Machine Learning (EPFL, Fall 2026), Project 2, ML4Science track, hosted by Davide Bavato (ENTC lab).
Team: Sergi Boned Ferrer, Jules Silvestre, Daniela Hu.

We predict whether a US patent application receives a **novelty (§102)** or **obviousness (§103)**
rejection in the examiner's first office action, and use the results to study how examiners judge
novelty. About 510,000 applications from three fields (G06F computing, H01L semiconductors,
A61K pharma), filed 2008–2016, with text from HUPD and labels from USPTO office-action data.

**Main findings** (test AUC, out-of-time):
- From the application alone (claim structure and text embeddings): about 0.65–0.67.
- Adding the examiner's past strictness: up to 0.73 (§102) and 0.78 (§103). Who examines matters
  more than the text, especially for obviousness.
- Flexible models (boosted trees, neural networks) add at most 0.02: the limit is the information in
  the inputs, not the model.
- In computing and semiconductors, §102 and §103 partly replace each other.

## Quick start: reproduce the report's tables and figures (no data needed)

```bash
pip install -r requirements.txt
python src/make_figures.py      # reads results/*.csv, writes report/tables/*.tex and report/figures/*.pdf
```

## Run the models on the data sample (no full data needed)

The full data is about 40 GB. `data_sample.zip` holds a 2% random sample (about 10,000 applications)
of every processed file the evaluation scripts read, in the same folder layout.
Download link: **ADD LINK**

```bash
# unzip data_sample.zip into data/  (so you get data/processed/, data/features/, data/vectors/)
python src/evaluate.py --features claims_basic   # baseline ladder
python src/examiner_strictness.py                # examiner models
python src/neural_and_joint.py                   # neural network and joint §102/§103 analysis
```

These scripts overwrite the CSVs in `results/`. Results on the sample are noisier than in the
report because it has 50 times fewer applications. Building features from scratch (text extraction,
similarity to all earlier documents, classic measures) needs the full corpus, see below.

## Repository structure

```
src/          all pipeline scripts (one step each, run from the repository root)
notebooks/    data checks and exploratory analysis
results/      every result as CSV (what the report reports)
report/       tables and figures generated for the report
docs/         data.md (get the data), patentsberta.md (embeddings), decisions.md (every method decision and why)
```

## Full pipeline

Run from the repository root, in this order. Every script's docstring explains its inputs and outputs.
Design choices (splits, label definitions, leakage rules, hyperparameters) are explained in
[docs/decisions.md](docs/decisions.md).

**1. Data** — download instructions in [docs/data.md](docs/data.md) (HUPD, USPTO Office Action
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
| Text models (TF-IDF, PatentSBERTa, boosted trees, MLPs) | `evaluate_text_vectors.py`, `evaluate_boosted_trees.py`, `evaluate_patentsberta.py`, `evaluate_patentsberta_mlp.py`, `tune_patentsberta_mlp.py` (see [docs/patentsberta.md](docs/patentsberta.md)) |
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