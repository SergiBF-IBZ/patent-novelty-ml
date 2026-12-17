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
