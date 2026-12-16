# Additional experiments: claims text, prior-art context and Qwen

This is the short handoff for Jules's experiments. Use two rows for the claims-text
comparison and one short paragraph each for corpus expansion and the LLM check.
The [saved results](../results/README.md) preserves the full
search, including unsuccessful runs. The selection below is based on relevance,
matched comparisons and validation selection, rather than the highest test score.

## Recommended report table

All rows use controls, claim statistics and frozen PatentSBERTa embeddings of the
first independent claim and title + abstract + all claims. Each model averages
three seeds (10, 37, 81). No examiner-history features are used.

| Model | Pre §102 | Pre §103 | Post §102 | Post §103 |
|---|---:|---:|---:|---:|
| Claims-text ensemble | 0.6681 | 0.6785 | 0.6861 | 0.6812 |
| + validation-selected prior-art context | 0.6691 | 0.6834 | 0.6882 | 0.6871 |

Test ROC-AUC; **66,720 pre-AIA and 58,382 post-AIA filings**, matched across these
rows. The selected options are expanded centroid, four-centroid attention, HUPD
centroid and four-centroid attention, respectively. Selection uses validation
AUC separately for each target, including the no-context option as a candidate.
Thresholds for macro F1 also come from validation.

The four-centroid option adds **both context vectors and richer retrieval
features**. This comparison does not isolate the attention mechanism. On the
fixed four-centroid-versus-no-context comparison, §103 gains are +0.00494
[0.00359, 0.00632] pre-AIA and +0.00594 [0.00407, 0.00787] post-AIA (paired 95%
bootstrap intervals). These intervals are for that fixed comparison, not for
all four validation-selected cells, and do not account for the full experiment
search or uncertainty across training seeds.

Sources: [compact results](../results/results_additional_summary.csv),
[paired comparisons](../results/results_additional_paired.csv),
[LaTeX table](../report/tables/additional_text_results.tex).
The compact CSV also includes validation AUC, macro F1, exact model names and
source filenames. Do not substitute these values into an existing baseline row:
its test cohort and model differ. Add the two rows together with the cohort note.

## Corpus expansion: retain the negative result briefly

Use “expanded US prior-art corpus”, not “all patents”: the available data,
publication dates, field restrictions and retrieval procedure limit coverage.
Replacing the HUPD centroid with the expanded centroid changes ensemble AUC by
less than **0.0002** in all four comparisons; every paired interval includes
zero. In the simpler logistic comparison, expanded similarities change AUC
relative to controls + claim statistics by −0.00022 to +0.00150, and do not
improve on HUPD similarities in any of the four point estimates.

This is useful evidence that corpus size alone did not solve the task under
this retrieval setup. It is not evidence that prior art is intrinsically
uninformative. In the saved citation audit, expanding the pool improves
end-to-end recall@100 from 4.7% to 7.5% pre-AIA and 7.0% to 8.2% post-AIA;
retrieval still misses most audited references.

Sources: [logistic comparison](../results/results_expanded_prior_art_logistic.csv),
[paired logistic differences](../results/results_expanded_prior_art_paired_auc.csv),
[citation audit](../results/results_expanded_prior_art_audit.csv).
The audit and logistic comparison are separate from the neural ensemble cohort.

## Qwen: a short exploratory check

| Experiment | Test filings pre / post | Filing-only AUC range | With references AUC range | Matched PatentSBERTa range |
|---|---:|---:|---:|---:|
| Frozen Qwen3-4B, zero-shot | 66,720 / 58,382 | 0.4863–0.5251 | 0.4853–0.5062 | 0.6696–0.6877 |
| Qwen3-4B LoRA pilot | 2,498 / 2,495 | 0.5514–0.6003 | 0.5126–0.5585 | 0.6778–0.6934 |

Ranges cover the four period/target combinations. PatentSBERTa outperforms both
Qwen arms in each matched comparison. The LoRA pilot is small: only 1,594 / 1,229
training and 126 / 243 validation filings after label-availability filtering.
Adding passages lowers LoRA AUC in all four point estimates; the paired interval
includes zero for pre-AIA §103. This is a result about this model, training budget
and retrieval setup, not a general conclusion about LLMs.

The zero-shot reference prompt uses fewer application-claim tokens than the
filing-only prompt, so it is not a clean test of adding references. The LoRA arms
use identical filing text. Do not compare zero-shot and LoRA AUC as a matched
fine-tuning effect: their cohorts and protocols differ. The matched PatentSBERTa
benchmark uses four-centroid attention and has different training and
label-availability rules from Qwen; it is not the per-target selected row above.

**Provenance:** [Qwen CSV](../results/results_qwen_snapshot.csv) is an explicit
transcription of rounded tables in the two notebooks. Raw Qwen predictions and
the original cluster metrics were not available in the local run directory for
this cleanup, so the scores were not recomputed. The history's earlier zero-shot
context snapshot is incomplete; the export uses the later final recap. Retrieve
the original cluster metrics before treating this as an independently verified
report result. The CSV retains the source notebook, section and snapshot label.
See the [LoRA protocol](qwen-patent-lora.md) for the cluster output locations.

## Suggested report prose

> Frozen PatentSBERTa ensembles using claim text achieved test AUCs of
> 0.668–0.686. Adding validation-selected prior-art context and, for the
> four-centroid model, retrieval features yielded 0.669–0.688. The fixed
> four-centroid comparison improved §103 AUC by approximately 0.005–0.006.
> Enlarging the retrieval corpus alone produced negligible gains. An exploratory
> Qwen3-4B check was near chance without fine-tuning; a small LoRA pilot remained
> below PatentSBERTa on matched test filings. These findings concern the tested
> retrieval and training procedures rather than the general value of prior art
> or large language models.

The Qwen sentence is supported by notebook snapshots and should be checked
against the cluster export before final submission. Historical pretrained
encoders may have seen patents from the test years. Chronological filing splits
also do not guarantee that every training outcome was available at the start of
the validation period; strict label-date diagnostics remain in the archive.

## What to leave out of the main report

| Material | Placement | Reason |
|---|---|---|
| Early first-claim and joint-text pilots | Archive | Smaller cohorts; full-cohort ensembles are the more relevant result |
| Individual architecture, loss, normalization and neighbor sweeps | Archive | Explain model development, but do not need separate report rows |
| Highest observed probability blends | Archive, explicitly exploratory | Winners were identified after inspecting test results |
| Coverage, placebo, temporal and learning-curve diagnostics | Appendix if space permits | Useful limitations and checks, not new headline models |
| Applicant-disclosure Qwen diagnostic | Archive | Timing ambiguity and no verified local final export |
| Expanded-corpus null result | One sentence in main text | Answers the corpus-expansion question without hiding an unsuccessful result |

Obsolete experiment runners and dashboards were removed. Source CSVs remain
as historical evidence; retained workflows use the Python package.

## Rebuild and trace the results

```sh
python -m patent_novelty.reporting.summary
```

Uses only the Python standard library and saved CSV/notebook snapshots. Writes
three compact CSVs and `report/tables/additional_text_results.tex`; does not train
models, download data or overwrite the team's `main_results.tex`.

For retraining: [claims guide](scitas-claims.md),
[source map](../src/README.md). Full retraining requires the private data caches
and GPU environment; `requirements.txt` has not been validated as a complete training environment.
Use `requirements-report.txt` for the tested report-only workflow.
