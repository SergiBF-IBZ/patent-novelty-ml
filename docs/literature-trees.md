# Boosted trees with literature features

This exploratory comparison regenerates the literature features and asks whether
adding them helps a nonlinear classifier. It uses the original chronological
splits, excludes parsing-flagged applications, and keeps identical applications
in both arms.

| Period / target | Basic inputs | + literature features | AUC gain | Paired 95% interval |
|---|---:|---:|---:|---:|
| Pre-AIA §102 | 0.63075 | 0.63442 | +0.00366 | [0.00223, 0.00511] |
| Pre-AIA §103 | 0.62315 | 0.63372 | +0.01057 | [0.00754, 0.01378] |
| Post-AIA §102 | 0.64591 | 0.65157 | +0.00566 | [0.00434, 0.00701] |
| Post-AIA §103 | 0.62611 | 0.63547 | +0.00936 | [0.00686, 0.01168] |

Basic inputs are controls and claim statistics. The second arm adds familiarity
(including subclass count), the five Foster measures, and new-word counts.
These gains cannot be attributed to any one measure family without further
ablation. Missing features are median-imputed with missingness indicators;
categorical controls are one-hot encoded. Transformations are fitted on the
fitting partition only.

Each arm chooses 15 or 31 leaves by validation AUC; all selected 15. The common
settings are 100 boosting iterations, learning rate 0.1, minimum leaf size 100,
class-balanced training weights, seed 0 and no internal early stopping. Final
models are refitted on training plus validation. Test sizes are 66,803 pre-AIA
and 58,522 post-AIA. Intervals use 400 paired application-level bootstrap draws;
they condition on the fitted models and do not account for the project's wider
experiment search. These test periods have been used before.

## Reproduce

With the raw PatentsView archives, HUPD metadata and historical text available:

```sh
python -B -m nltk.downloader stopwords
python -B run.py familiarity
python -B run.py foster
python -B run.py new-words
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python -B run.py literature-trees --bootstrap 400 --threads 4
```

The new-word file contains no future-reuse features. The optional correlation
with Arts' published scores was skipped because `data/raw/arts_zenodo.csv` was
unavailable. Foster's loader converts subclass codes to strings once before
aggregation; this preserves the sorted patent subclass sets and avoids repeated
per-patent conversion. Equivalence was checked on synthetic grouped data.

Outputs:

- `results/results_literature_trees.csv`: model results.
- `results/results_literature_trees_validation.csv`: all selection candidates.
- `results/results_literature_trees_paired.csv`: matched differences and intervals.
- `results/literature_trees_metadata.json`: versions, settings and SHA-256 hashes.
- `data/predictions/literature_trees.parquet`: per-application predictions (ignored by Git).

Use the two matched rows from this run together when reporting the gain; the
older boosted-tree row used a different tuning grid. The result supports modest
incremental signal from the combined measures, rather than a claim that the
measures are uniformly unhelpful. It does not establish a Foster-only benefit.

## Within-field evaluation

Run `python -B run.py field-results` to score the saved test predictions within
each technological field, using 400 paired bootstrap draws. This does not train
new field-specific models. The source data are the same saved predictions and
the field column in the applications table. Output:
`results/results_literature_trees_by_field.csv`. The report figure can then be
rebuilt from this CSV without the raw inputs. Subgroup comparisons are
exploratory and are not adjusted for multiple comparisons.
