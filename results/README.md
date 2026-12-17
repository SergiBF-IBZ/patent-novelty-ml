# Results index

For Jules's additional experiments, start with the
[short interpretation and report guidance](../docs/additional-experiments.md).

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
`provenance/qwen_lora_metrics.csv`; see [verification scope](../docs/qwen-evidence.md).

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

See [verification and interpretation](../docs/diagnostic-evidence.md) for the
exact report claims, methodological limits and run provenance.
