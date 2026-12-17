# Results index

For Jules's additional experiments, start with the
[short interpretation and report guidance](../report/report.pdf).

| File | Use |
|---|---|
| `results_additional_summary.csv` | Two report rows: claims-text ensemble and validation-selected context, four cohort/target pairs each |
| `results_additional_paired.csv` | All twelve saved ensemble paired comparisons; retain reference/model columns when filtering |
| `results_qwen_snapshot.csv` | Eight Qwen comparisons checked against full-precision local metrics exports; historical filename retained |
| `results_prior_art_sweep_{test,validation,paired,retrieval}.csv` | Full experiment archive; filter by `source_file`, cohort, model and target before comparing |
| `results_scitas_sweep_*.csv` | Claims architecture selection and paired comparisons |
| `results_expanded_prior_art_*.csv` | Corpus-expansion logistic comparison, citation audit and abstract pilot |
| `results_first_claim_pilot*.csv`, `results_joint_patent_text*.csv` | Earlier smaller-sample pilots |
| `results_learning_curves*.csv`, `results_patentsberta_forward_cv*.csv`, `results_tfidf_normalization*.csv` | Supporting diagnostics |

Existing baseline, examiner and replication CSVs retain their original roles in
`src/patent_novelty/reporting/figures.py`. Not every CSV belongs in the report. The sweep exports mix
protocols and sample sizes, and contain exploratory test scores; do not select
headline models by sorting the combined test AUC column.

Regenerate only the compact exports with
`python -m patent_novelty.reporting.summary`. Input precision is preserved;
blank Qwen metrics mean not included in the compact export, not zero. LoRA
`delta_auc` and its interval compare references minus filing-only. Original
source CSVs and notebook snapshots remain the audit trail. The checked Qwen
metrics are in `provenance/qwen_zero_shot_metrics.csv` and
`provenance/qwen_lora_metrics.csv`; see [verification scope](#qwen-verification).

## Deciles and year comparability

`python run.py deciles` reproduces `results_deciles.csv`: observed test rejection
rates in ten equally sized predicted-risk groups. The restored implementation
matches all 80 previously saved rows at their stored precision.

`python run.py audit-years` reproduces the `year_comparability_*.csv` files:

| File suffix | Evidence |
|---|---|
| `auc` | All 24 split-classification comparisons, from five-fold predictions |
| `by_period` | Yearly characteristics, rejection rates, delay and usable-label coverage |
| `by_split` | Cohort/split counts and rejection rates |
| `smd` | Standardized differences between training and test populations |
| `continuation` | Descriptive contribution of continuation mix, using fixed 2008 or 2016 rates |

See [verification and interpretation](#diagnostic-verification) for the
exact report claims, methodological limits and run provenance.

<a id="qwen-verification"></a>
<details>
<summary>Qwen verification</summary>

# Qwen evidence verification

On 17 December 2026, the eight compact report comparisons were checked against
full-precision local exports from the previous cluster runs. All sample counts
and available historical AUC, F1 and paired-interval values agreed within the
four-decimal rounding tolerance (0.000051).

## Retained sources

- `results/provenance/qwen_zero_shot_metrics.csv`: eight rows covering two input
  modes, two periods and two labels. All rows are marked complete. The export
  was fetched on 14 December 2026 at 20:25:59 UTC. An earlier incomplete context
  export was excluded.
- `results/provenance/qwen_lora_metrics.csv`: four period/label comparisons,
  with filing-only, passage and matched PatentSBERTa scores, F1 and paired intervals.
- `results/provenance/qwen_metrics_manifest.json`: original local source paths,
  source hashes, export timestamp and verification limits.

`python run.py summary` checks these sources against the preserved notebook
values before regenerating `results/results_qwen_snapshot.csv` at full precision.
That filename is retained for compatibility; its provenance columns identify the
metrics exports and the historical notebook source separately.

This is verification against saved metrics, not independent recomputation from
application-level predictions. Those predictions were not found locally, and the
cluster was under maintenance. The submission metadata's
`qwen_cluster_metrics_verified` flag means the reported numbers agree with these
local exports; it does not certify a new cluster run or prediction-level audit.

The reported ranges remain unchanged: zero-shot AUC 0.485–0.525 across both prompt
settings; filing-only LoRA AUC 0.551–0.600 versus 0.678–0.693 for matched
PatentSBERTa. Different training protocols, smaller LoRA cohorts and the changed
text budget in zero-shot reference prompts still limit interpretation.

</details>

<a id="diagnostic-verification"></a>
<details>
<summary>Diagnostic verification</summary>

# Verified decile and year-comparability evidence

The checks below were run on the local full application and claim-feature tables,
not the small regression-test fixtures. Data files remain external to Git.
Input checksums, software versions and output hashes are recorded in
[diagnostic_run_metadata.json](diagnostic_run_metadata.json).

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

</details>
