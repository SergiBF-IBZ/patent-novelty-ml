# PatentSBERTa claims experiments on SCITAS Kuma

These experiments originally ran on SCITAS Kuma. The scheduler launch scripts
have been archived outside the repository; model, encoding and training code
remain in `src/patent_novelty/models/patentsberta/`. The stages below describe the
original experiment protocol. GPU allocation and scheduling are environment-specific.

## Stage 1. Compare encoder windows

Use the same 8,000 filings as the local claims pilot. One GPU runs 256-token windows and the other runs 512-token windows. Encode title, abstract, and all claims with frozen PatentSBERTa in FP16, 32 windows per batch. Normalize each 768-coordinate CLS vector, then pool the windows into one normalized 768-coordinate vector per filing. Record each configuration's time and validation ROC-AUC before choosing the full-cohort window size. Compare using the same reference neural classifier. Each GPU handles one window size independently.

## Stage 2. Encode the full labeled cohort

Split the eligible pre- and post-AIA applications across the allocated GPUs by application ID. Each worker encodes two separate vectors for each filing:

- The first independent claim, including all its windows.
- The title, abstract, and entire claims section, including all its windows.

Use the window chosen in stage 1, batch size 32, the same frozen encoder and pooling, and atomic checkpoints every 512 filings per worker and year. An interrupted run resumes by reading completed shards. Report the matched counts by split so the four feature comparisons use the same filings with usable claim text.

## Stage 3. Audit and train the neural networks

Train pre-AIA first and post-AIA second. All allocated GPUs train **one network at a time** with Distributed Data Parallel. The global batch is 1,024 filings (256 per GPU with four GPUs or 512 with two). For each cohort use the chronological training, validation, and test splits. Keep the controls and claim counts and lengths fixed.

| Order | Input | Architecture candidates |
|---|---|---|
| 1 | Title and abstract, 768 coordinates | Reference, wider MLP |
| 2 | First independent claim, 768 coordinates | Reference, wider MLP |
| 3 | Title, abstract, and all claims, 768 coordinates | Reference, wider MLP |
| 4 | First claim plus broad text, 1,536 coordinates | Reference, wider MLP, separate branches |

The reference MLP uses ReLU layers of 256 and 64 units. The wider MLP uses 512, 256, and 128 units. The separate-branch model projects the two embeddings to 256 units each with layer normalization and ReLU, and the tabular inputs to 32 units. It concatenates those representations and uses a 256 → 64 trunk. Every architecture produces two sigmoid scores for §102 and §103.

All models use positive-class-weighted binary cross-entropy, AdamW with weight decay 0.03, and seed 0. Pre-AIA uses dropout 0.60 and LR 0.001. Post-AIA uses dropout 0.45 and LR 0.0003. Train up to 30 epochs with patience four on mean validation AUC. Choose the architecture separately for each input using that same validation criterion. Set F1 thresholds on validation and refit each winner on training plus validation for the selected number of epochs.

The run evaluates nine architecture and input combinations per cohort. It writes parameter counts, per-target validation AUC, and AUC on a fixed training sample to diagnose overfitting. It also saves the four selected models per cohort, their preprocessing, test ROC-AUC and macro F1, and paired test AUC comparisons. The architecture selection uses validation only.

## Python entry points

See the [PatentSBERTa guide](patentsberta.md) for inputs and dependencies. Pilot
runs also require the saved vectors and ID index in `data/vectors/first_claim_pilot/`.
Use a CUDA-enabled environment for the original GPU workflow. Inspect arguments
from the repository root:

```sh
python run.py window-pilot --help
python run.py claims-encode --help
```

The claims entry point implements encoding and distributed training. Full
training uses PyTorch Distributed Data Parallel and needs a suitable distributed
launcher. Select the same encoder window by mean pilot validation AUC across
both cohorts and targets; faster encoding breaks exact ties. Set
`PATENT_MODEL_DIR` to a local copy of the pinned checkpoint for offline runs.
Use the same output directory when resuming. These commands do not submit jobs
or allocate GPUs.
