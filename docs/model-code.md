# Model implementation and AI assistance

## Reading the code

The model family index is in [models/README.md](../src/patent_novelty/models/README.md).
The basic classifiers follow a small sequence: prepare inputs, construct a model,
fit on training data, select on validation data, refit, and predict.

| Implementation | What the project code does | Library implementation |
|---|---|---|
| Tabular logistic regression | Builds preprocessing, compares regularization by filing year, evaluates predictions | scikit-learn `LogisticRegression` and preprocessing |
| PatentSBERTa logistic regression | Constructs embedding/tabular matrices and selects regularization on validation | scikit-learn `LogisticRegression`; pretrained PatentSBERTa embeddings |
| Examiner MLP | Builds the preprocessing/network pipeline and selects hidden sizes and regularization | scikit-learn `MLPClassifier` |
| PatentSBERTa MLP | Specifies layers, weighted or joint loss, mini-batch loop, early stopping and refitting | PyTorch layers, autograd, losses and AdamW |
| Claims MLP | Specifies reference, wider and separate-branch networks, with distributed fitting | PyTorch and DistributedDataParallel |

The logistic solvers and scikit-learn MLP optimizer are not handwritten project
implementations. MLP means multilayer perceptron: it is a neural network, not a
separate algorithm category.

## Course references

The official [CS-433 course page](https://www.epfl.ch/labs/mlo/machine-learning-cs-433/)
links to `epfml/ML_course`. The following solution notebooks were downloaded and
read at commit `77e8ded23f505f6e88290935a94f52f34ad315ea`:

- [Lab 5: logistic regression](https://github.com/epfml/ML_course/blob/77e8ded23f505f6e88290935a94f52f34ad315ea/labs/ex05/solution/ex05.ipynb): separate preprocessing, fitting and prediction steps.
- [Lab 7: neural networks](https://github.com/epfml/ML_course/blob/77e8ded23f505f6e88290935a94f52f34ad315ea/labs/ex07/solution/ex07.ipynb): distinguish model construction, one training epoch and validation.
- [Lab 8: neural-network training](https://github.com/epfml/ML_course/blob/77e8ded23f505f6e88290935a94f52f34ad315ea/labs/ex08/solution/ex08.ipynb): make the forward pass, loss, backward pass and optimizer step explicit.

These are organizational references, not replacement algorithms. The project
retains its original solvers, loss weighting, optimizer, batching, random draws,
layer order, checkpoint keys, stopping rules and validation criteria. No course
notebooks were added to this repository. No learning-rate scheduler or course
DataLoader was substituted into the existing training loop.

## Verification and limits

`python -B -m unittest discover -s tests -v` checks fixed pre-refactor outputs in
`tests/fixtures/model_outputs.json`, including missing numeric values, an unseen
category, filing-year CV, all six examiner-MLP candidates, and both PyTorch output
heads. The PyTorch fixture includes two batches per epoch, dropout, epoch selection,
fixed-epoch refitting, predictions and final weights. Fixtures were captured before
editing the implementations, not regenerated to accept the new implementation.

A separate old-versus-new execution on 800 sampled real filings produced identical
baseline, examiner-MLP and joint-outcome result CSVs. All 10 locally available
MLP checkpoints loaded with the same layer keys and produced identical predictions
on fixed inputs. A separate embedding-logistic selection/refit check produced
identical result CSVs and eight byte-identical serialized models. A single-worker
CPU DistributedDataParallel run also matched in epoch selection, scores and
weights. The saved research result files were left unchanged.

These checks used Python 3.12, NumPy 1.26.4, scikit-learn 1.6.1 and PyTorch 2.5.1
on CPU. The fixtures use a numerical tolerance for portability. They do not prove
that the unverified pins in `requirements.txt`, another library version, or a full
multi-GPU rerun will recover the published scores. The original data, preprocessing,
GPU environment and run settings are still needed for that claim.

## Disclosure for author review

Accurate wording for this refactor is:

> An OpenAI coding assistant reorganized the model code, simplified the logistic
> regression and MLP workflows, and wrote regression checks. Official CS-433 labs
> were consulted as structural references. Logistic regression and the examiner
> MLP use scikit-learn; the text and claims neural networks use PyTorch. The
> refactor retained the original training procedures and was compared with the
> preceding implementation on CPU fixtures and sampled data.

This describes the assistance in this session. Original implementation authorship
and any earlier AI assistance must also be recorded by the team before submission.
It does not support a claim that these implementations were independently written
by an author who did not write them. Only claim human review, verification or
experimental decisions once the named authors have actually done that work.
