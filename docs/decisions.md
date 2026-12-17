# Method decisions

## Citation lookback for text comparisons

Use **15 years** as the target lookback for issue #9. The filing-to-filing age reaches its 90th percentile at **13.82 years** for the pre-AIA training cohort and **14.39 years** for the post-AIA check. Rounding up the larger value covers **92.18%** and **91.07%** of dated references, respectively. Apply the window relative to each application's filing date and require comparison documents to have been filed strictly earlier. [Issue #6](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/6) · [claim audit](../src/patent_novelty/diagnostics/claims_checks.py)

Use only references named in each training application's first non-final office action in the Research Dataset, counting each reference once per application. The filing cohorts are 2008–2010 and 16 March 2013 through 2014. The latter is a check on the available Research Dataset subset of the post-AIA cohort. Match US pre-grant publication identifiers to HUPD and grant identifiers to PatentsView or HUPD. We obtained strictly earlier filing dates for **230,675 of 307,288** pre-AIA references (75.07%) and **187,025 of 221,780** post-AIA references (84.33%). The age percentiles apply to that dated subset, which leaves out foreign, non-patent and other unmatched references, as well as same-day or later filings. [USPTO variable tables](https://www.uspto.gov/sites/default/files/documents/Variable%20tables_v20171120.pdf) · [PatentsView data](https://www.uspto.gov/ip-policy/economic-research/patentsview/data)

The current 2006 text cutoff retains at most **36.46%** of dated pre-AIA references and **72.03%** of dated post-AIA references by filing date alone. Starting in 2004 would raise these upper bounds to **59.90%** and **83.98%**. A comparison pool that meets the target needs older text, such as USPTO grant text with filing dates joined from PatentsView. With the current corpus, issue #9 can report results for the available portion of the 15-year window and show pool size by filing year. [Issue #9](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/9)

## Text representations

Use the title and abstract for both encoders so the comparison uses the same text. Fit TF-IDF vocabulary and weights and the 256-component truncated SVD separately on each AIA block's labeled training filings. Then transform the full 2004–2016 text corpus in each block's vector space. TF-IDF uses up to 50,000 terms and is saved as a sparse `.npz` to avoid writing mostly zeros. SVD and PatentSBERTa use dense `.npy` arrays. Each array has a companion ID Parquet in the same row order.

Run `python -m patent_novelty.features.embeddings --method tfidf` from the repo root to build both TF-IDF versions. For the neural pilot, use `python -m patent_novelty.features.embeddings --method patentsberta --limit 1000` in an environment with PyTorch 2.6 or later and Transformers 5.3. The frozen checkpoint produces 768-dimensional vectors using the CLS token and a 256-token input cap. It may have seen patents from our test years during its original training, so report the TF-IDF and PatentSBERTa results separately. [Issue #7](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/7) · [PatentSBERTa model card](https://huggingface.co/AI-Growth-Lab/PatentSBERTa)

For a direct text baseline, run `python -m patent_novelty.models.tfidf_logistic` after building the TF-IDF vectors. Compare sparse TF-IDF and its SVD projection using the same class-balanced logistic regression with fixed `C=1` on both normalized representations. Use the official AIA splits, exclude parse-flagged letters, refit on train and validation, and use the team's bootstrap procedure for test AUC intervals. Issue #9 uses separate novelty features from earlier-document similarity.

## Closest-document and crowding scores

Build `tfidf_svd_distance.parquet` with `python -m patent_novelty.features.similarity`. Score the labeled applications against the full text pool with exact cosine search, using the corresponding AIA block's SVD vectors. Candidates come from the same field, were filed strictly before the query, and fall within 15 years of its filing date. The available pool begins in 2004. Use the highest score for `max_sim` and the mean of the ten highest for `top10_sim`. Fewer than ten eligible documents leave the latter missing.

Run `python run.py baseline --features claims_basic tfidf_svd_distance --ablate tfidf_svd_distance` to compare the scores individually and together on the shared splits. [Issue #9](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/9)

The historical boosted-tree check is exploratory; its runner was removed during cleanup. Saved results are retained for provenance, outside the main reproducible workflow.

## Two legal blocks and the splits

The America Invents Act changed what counts as prior art for applications filed from 16 March 2013, so we analyse two blocks separately. Pre-AIA (filed 2008 to 15 March 2013): train 2008–2010, validation 2011, test 2012 to 15 March 2013. Post-AIA (filed 16 March 2013 to 2016): train to 2014, validation 2015, test 2016. Hyperparameters are tuned by cross-validation inside the training years with folds grouped by filing year; the validation year is used to choose between models; the selected model is refit on training and validation years. Exploratory analyses reused the test periods; headline selection uses validation scores, and test-selected blends are reported only as exploratory. [Issue #2](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/2)

## No 2017–2018 filings

HUPD has about 32,000 filings in 2018 (almost all January–April) and 2017 is about 20% short in every month, not at random: G06F drops 39% against 2016, continuations rise from 29% to 37% and foreign applicants from 41% to 48%. A 2017 test set would over-represent some kinds of applications, so the post-AIA test year is 2016. [data audit](../src/patent_novelty/diagnostics/data_checks.py)

## Label sources and the §102 definition

Pre-AIA labels come from the Office Action Research Dataset (letters up to 11 July 2017); post-AIA labels from the USPTO Office Action Rejection API, which has no 2017 gap and covers applications missing from the research dataset. The label is the first non-final office action (CTNF). In the API, §102 counts only rows with section 102 and category "rejected": the overall has_rej_102 flag also counts letters that only quote the §102 text. On 300 letters from 2014–2016, the two sources agree on 99% of §103 labels and 93% of §102 labels; with this definition the API finds §102 about 3 points less often, a caveat for comparisons across blocks. [data audit](../src/patent_novelty/diagnostics/data_checks.py) · [Issue #1](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/1)

## Applications table

`data/processed/applications.parquet` has 510,413 labelled applications (78% of pre-AIA and 88% of post-AIA applications in scope have a first non-final letter). Letters with a parsing flag (17.5% pre-AIA, 1.2% post-AIA) are excluded from the main results and included as a robustness check. Examiner names are replaced by anonymous IDs (8,537 examiners). [Issue #2](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/2)

## Examiner strictness

Examiner strictness is each examiner's rejection rate, shrunk toward the art-unit average when the examiner has few applications (shrinkage strength chosen on the validation year). Training rows use leave-one-out rates within the training sample; validation rates use training cases and test rates use training plus validation cases. This does not ensure strictly earlier outcomes for every training row, and action-date availability requires a separate audit. Examiner IDs are anonymous; only aggregates are reported. Result: the examiner predicts the first decision better than the claims, especially for §103 (test AUC 0.76 vs 0.62), and adds 0.06 (§102) and 0.09 (§103) beyond the art unit alone. Examiners may specialise within art units, so part of this effect can reflect narrower technology niches. [Issue #14](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/14)

## Stability over time and across the law change

Three checks (issue #15). Cross-regime: a controls + claims model trained before the 2013 law change scores within 0.01 AUC of the post-AIA model on 2016 filings, so the link between claim breadth and rejections did not change with the law. With examiner strictness the pre-AIA model loses 0.06–0.07 AUC; its examiner rates are five years old, and new examiners have no history, so this mostly reflects examiner turnover and drift rather than the law itself. Walk-forward (train on all earlier years of the block, predict the next): the claims models are stable at 0.61–0.64, the examiner models improve as more history accumulates, and §103 with the examiner stays at 0.75–0.78 every year. The pre-AIA 2013 point covers only 1 January to 15 March 2013. Robustness: including letters with parsing flags changes test AUC by at most 0.007. [Issue #15](https://github.com/SergiBF-IBZ/patent-novelty-ml/issues/15) · [Figure](../results/walk_forward.png)

## Neural network and joint view of §102 / §103 (#16)

- Inputs are the same as the best logistic model: controls + claim features + examiner strictness (M = 5).
- Multitask network (sklearn MLPClassifier, one network with two sigmoid outputs for y102 and y103).
  Hidden layers and weight decay are hyperparameters, chosen on the validation year like C:
  (16), (64), (32, 16) x weight decay 1e-4, 1e-2. All six scored within 0.001 on validation, so the
  architecture hardly matters with this few inputs; (64) with 1e-2 was chosen in both blocks.
- Result: the network beats logistic regression by +0.018 / +0.010 AUC for §102 (pre / post) and by
  +0.004 / +0.007 for §103. Some interactions exist, but the linear model captures most of the signal,
  so we keep logistic regression as the main, interpretable model.
- Four-outcome softmax (neither / only 102 / only 103 / both) gives the same AUC as separate models:
  modelling the grounds jointly does not help prediction.
- Co-occurrence (train + validation years): in G06F and H01L, §103 is less likely when §102 is raised
  (G06F pre: 0.63 vs 0.86), and both together occur less often than under independence. The grounds
  act partly as alternatives. In A61K they are close to independent. Correlation only, first action only.

## Reliability of examiner strictness (TA question, 14 Dec)

- Split-half test (`src/patent_novelty/evaluation/examiner_reliability.py`): two random halves of each examiner's
  train + validation applications, correlation of the two rates, Spearman-Brown corrected.
- Median examiner has only 6-7 applications, but the ~1,300 examiners with 50+ handle ~70%
  of applications. Their reliability is 0.90-0.92 (§102) and 0.95-0.96 (§103).
- Conclusion: differences between examiners are real, not noise. For examiners with few
  cases the shrinkage toward the art unit does most of the work; listed as a limitation.