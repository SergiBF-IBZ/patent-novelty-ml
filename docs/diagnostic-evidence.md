# Verified decile and year-comparability evidence

The checks below were run on the local full application and claim-feature tables,
not the small regression-test fixtures. Data files remain external to Git.
Input checksums, software versions and output hashes are recorded in
[diagnostic_run_metadata.json](../results/diagnostic_run_metadata.json).

## Reproduce

```sh
python -B run.py deciles
python -B run.py audit-years
```

The decile command accepts `--output PATH` for a comparison run. The year audit
accepts `--output-dir DIRECTORY` and optionally `--plot`. It requires the HUPD
metadata Feather file as well as the shared applications and claims Parquets.
There are no network requests or pretrained-model downloads in these commands.

## Deciles

The original `src/deciles.py` was restored from commit `bebe0eb` into
`evaluation/deciles.py`, with package imports and a configurable output path.
Its fitting and grouping rules are unchanged: C=1 logistic regression fitted on
train+validation, ten test-risk groups, and ties ordered by input row order.
Examiner strictness is derived from the fit sample. This is a descriptive risk
ranking check, not a calibrated-probability or causal-effect estimate.

All **80 rows** match the saved `results_deciles.csv` exactly at four decimals.
The report's post-AIA examples are supported:

| Target and model | Lowest-risk decile | Highest-risk decile |
|---|---:|---:|
| §102, controls + claims | 23.00% | 64.36% |
| §103, controls + claims + examiner | 29.90% | 95.46% |

## Year comparability

The migrated notebook's model settings and preprocessing are preserved: five
stratified shuffled folds (seed 42); standardized logistic regression (maximum
1,000 iterations); histogram gradient boosting (200 iterations, seed 42).
The classifier predicts which split a row belongs to, not patent rejection.
Claim-count imputation uses block-wide medians, as in the original diagnostic;
this is not a strictly fold-isolated preprocessing estimate. Both feature sets
use rows with an observed first-action delay. Delay is an examination outcome,
used only to diagnose temporal differences, not as a filing-time predictor.

| Claim | Verified result | CSV |
|---|---|---|
| Applicant characteristics weakly distinguish splits | AUC 0.51917–0.59002 across 12 comparisons | `year_comparability_auc.csv` |
| Delay makes pre-AIA train/test easier to distinguish | AUC 0.75541 logistic; 0.77018 boosted trees | `year_comparability_auc.csv` |
| Median delay falls from 2008 to 2016 | 857 → 463 days | `year_comparability_by_period.csv` |
| Pre-AIA §102 rate declines | 57.09% in 2008 → 51.34% in the pooled test period | period and split CSVs |
| Post-AIA §102 rate declines | 48.12% in training → 43.96% in test | `year_comparability_by_split.csv` |
| Usable-label coverage differs across cohorts | 52.29–72.11% pre-AIA; 86.13–86.95% post-AIA | `year_comparability_by_period.csv` |

The pre-AIA 57%→51% summary compares the first filing year with the pooled test
period; it is not train→test (56.00%→51.34%) or first→last partial filing year
(57.09%→52.14%). Coverage counts unflagged labeled applications over all in-scope
HUPD applications; it is usable-label coverage, not simply API response coverage.
Low split-classifier AUC does not establish that populations are identical.

Continuation share rises from **22.63% to 34.45%**, while §102 rejection falls
**13.13 percentage points** between 2008 and 2016. Holding the within-continuation
and noncontinuation rejection rates at their **2016** values, changing only the
continuation share accounts for **1.70 points** of that decline, matching Daniela's
message. Using **2008** rates instead gives **1.32 points**. Both reference choices
are exported in `year_comparability_continuation.csv`; neither is a causal estimate.
The calculation is `(share_2016 - share_2008) * (rate_continuation - rate_other)`.

The main report's rounded claims are supported, so its numerical results were
not changed. Exact yearly summaries and standardized differences are exported
alongside the AUCs so readers can inspect the underlying shifts.
