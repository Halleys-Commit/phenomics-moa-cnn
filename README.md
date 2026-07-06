# phenomics-moa-cnn

**Reading a drug's mechanism of action off a cell.** A convolutional neural network that
classifies the **mechanism of action (MoA)** of a compound from fluorescent microscopy
images of treated cells — built as a rigorous, pre-registered, step-by-step study.

## What this is
Given three-channel fluorescence images of MCF-7 cells (DNA / F-actin / β-tubulin) treated
with a compound, predict which of **12 mechanism-of-action classes** the compound belongs to
— using only the cell morphology. This is *image-based phenotypic profiling* ("phenomics"),
a core technique in modern drug discovery.

Dataset: [BBBC021](https://bbbc.broadinstitute.org/BBBC021) (Broad Bioimage Benchmark
Collection) — the standard labeled benchmark for this task, so results are comparable to
published literature.

## Why it's built this way
This repo is deliberately structured as a **taught study**, not a race to a number. The
experimental plan — evaluation metric, data splits, model, and the exact sequence of
experiments — is **pre-registered in [`PROTOCOL.md`](PROTOCOL.md) before any modeling**, so
every result is honest and every design choice is justified. The notebooks (`NB0`→`NB3`) teach
the biology and the computer-vision mechanics as they build.

## Results
**E2 baseline — pretrained ResNet-50, compound-grouped CV, not-same-compound (NSC) evaluation:
90.3% NSC treatment accuracy** (chance = 8.3%), matching the published BBBC021 benchmark.
Per-field image accuracy is 67.4%; aggregating noisy fields into treatment-level profiles lifts
it to 90.3%. The hardest class is *Cholesterol-lowering*, and the confusions are biologically
sensible (e.g. *DNA damage* ↔ *DNA replication*). Full breakdown in
[`notebooks/NB3_honest_evaluation.ipynb`](notebooks/NB3_honest_evaluation.ipynb). Next steps are
the pre-registered ablation ladder in [`PROTOCOL.md`](PROTOCOL.md) §5.

## How to run
1. Create the GPU virtual environment (Anaconda Python 3.10, torch cu121):
   ```powershell
   & "$env:USERPROFILE\anaconda3\python.exe" -m venv .venv
   & ".venv\Scripts\python.exe" -m pip install -r requirements.txt
   ```
2. Get the data: `.venv\Scripts\python.exe src\download_data.py` (55 plates, ~45 GB) then
   `.venv\Scripts\python.exe src\cache_dataset.py`.
3. Train + evaluate: `.venv\Scripts\python.exe src\train_baseline.py --epochs 12 --splits 5`.
4. Or open the notebooks in order (`notebooks/NB0_*` … `NB3_*`) — each teaches the concept
   before using it.

## Data (local-only, disposable)
The BBBC021 images live under `data/` and are **gitignored** (never committed). They are fully
re-downloadable via `src/download_data.py`, so when the project wraps you can simply delete
`data/images/` to reclaim the ~80 GB — the code, notebooks, and saved `results/` stay intact and
re-runnable.

## Structure
```
phenomics-moa-cnn/
├─ PROTOCOL.md      # pre-registered experimental plan (READ FIRST)
├─ notebooks/       # the taught study, NB0 → NB3
├─ src/             # download, cache, and training scripts
├─ data/            # BBBC021 images + metadata (gitignored, local-only)
└─ results/         # metrics, confusion matrix, predictions (gitignored)
```
