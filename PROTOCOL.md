# PROTOCOL — pre-registered experimental plan

**Status: locked before any modeling.** This document fixes the objective, the evaluation,
the model, and the *exact sequence of experiments* up front. Nothing here is tuned on the
test result. Every experiment changes **one** variable versus the previous one, on the same
data / splits / seeds / metric, so any change in the score is attributable to that one thing.

Why this exists: the discipline of deciding the ruler before measuring, and adding methods
one-at-a-time against a fixed baseline, is the difference between a study and poking around.

---

## 1. Objective & hypothesis
**Objective:** Classify a compound's **mechanism of action (MoA)** — 12 classes — from
three-channel fluorescence microscopy of treated cells, using morphology alone.

**Primary hypothesis:** A transfer-learned CNN produces cell representations from which MoA
is recoverable at accuracy competitive with the published BBBC021 benchmark (~90%+
not-same-compound accuracy), *without* leaking compound identity into the evaluation.

---

## 2. Dataset (BBBC021, verified)
- ~45 GB, 55 per-plate ZIPs across 10 weeks; 39,600 TIFFs = 13,200 fields × 3 channels.
- Channels: **DAPI (DNA), β-tubulin, F-actin**. (3 channels → maps directly to an RGB
  ImageNet backbone; no channel-inflation needed.)
- Metadata: `image.csv` (plate/well/compound/concentration), `moa.csv` (MoA ground truth),
  `compound.csv` (SMILES).
- Labeled MoA subset: **103 treatments (compound×concentration), 38 unique compounds,
  12 MoA classes.**
- **Acquisition:** metadata-first; compute which plates hold the 38 labeled compounds; pull
  only those ZIPs (resumable). Full set fits on disk if needed.

---

## 3. Locked decisions (frozen for the whole study)
| Decision | Locked choice | Rationale |
|---|---|---|
| Task | 12-class MoA classification | field-standard labeled benchmark |
| Unit of analysis (start) | field/site-level image | avoids segmentation for the baseline; single-cell is a *controlled rung*, not the start |
| Primary metric | **Not-Same-Compound (NSC) MoA accuracy**, treatment-level | MoA judged only from *other* compounds → no compound-memorization leakage |
| Secondary metrics | Not-Same-Compound-**Batch** (NSCB) accuracy; 12×12 confusion matrix; per-class recall | exposes batch shortcuts and *which* mechanisms confuse |
| Split | leave-one-compound-out cross-validation | the anti-leakage guardrail, baked in |
| Backbone | **ResNet-50, ImageNet-pretrained**, held constant | standard, well-understood, fits 11 GB VRAM; swapped only as an explicit final rung |
| Seeds / reporting | fixed seeds; **mean ± std across folds/seeds**, never a single run | kills the single-stochastic-run trap |

---

## 4. Evaluation protocol (frozen before modeling)
- **NSC accuracy:** build a treatment-level profile, assign its MoA by nearest labeled
  neighbor drawn from treatments of *different compounds only*. This is the published
  BBBC021 metric — our results are directly comparable to literature.
- **Splits:** leave-one-compound-out; every fold must contain all 12 classes.
- **No peeking:** the evaluation code is written and frozen in NB1, before any model is
  trained. We never tune hyperparameters on NSC.
- **Truth-check:** published methods reach **~90%+ NSC**. If the baseline lands near chance
  (~8%) or ~60%, that is a **bug to fix**, not a result to report.

---

## 5. Pre-registered experiment ladder
Run in order. A rung is **kept only if it improves NSC beyond the fold-to-fold variance**
(non-overlapping mean±std); otherwise it is recorded as "no effect" and dropped. This mirrors
the EEG study's two-sided structure: an **input/preprocessing axis** (analogous to
whitening → covariance → tangent-space) and a **model/representation axis** (analogous to
transfer-learning → Reptile meta-learning).

### Baselines
| Exp | What | Purpose |
|---|---|---|
| **E0** | majority-class / random | sanity floor |
| **E1** | classical features (CellProfiler-style) + kNN | "do we beat classical?" anchor |
| **E2** | **Baseline CNN** — pretrained ResNet-50, whole-field, minimal preprocessing, 12-way softmax | THE anchor result everything else is measured against |

### Axis A — input / preprocessing (added one at a time)
| Exp | Adds (one thing) | EEG analogue |
|---|---|---|
| **P1** | illumination / flat-field correction | artifact removal |
| **P2** | per-plate normalization to DMSO controls (typical-variation normalization) | whitening / per-subject alignment |
| **P3** | single-cell segmentation & crops (vs whole field) | choosing the right signal unit |
| **P4** | orientation augmentation (rotation/flip — cells have no canonical orientation) | data-aware augmentation |

### Axis B — model / representation (added one at a time)
| Exp | Adds (one thing) | EEG analogue |
|---|---|---|
| **M1** | fine-tuning strategy: frozen features → progressive unfreeze → full fine-tune | transfer-learning exploration |
| **M2** | embedding + NSC nearest-neighbor (penultimate features as a profile, vs softmax) | tangent-space vector + classifier |
| **M3** | metric learning (ArcFace / contrastive) to shape the embedding so same-MoA cells cluster | Reptile representation shaping |
| **M4** | multiple-instance (attention) aggregation: cell → well → treatment | principled pooling of instances |

**Out of scope for v1 (→ Series 2):** batch-effect correction as the *hero* problem
(domain-adversarial training, sphering), and scaling to RxRx / Cell Painting.

---

## 6. Anti-sloppiness rules
- Evaluation frozen before modeling; test protocol never tuned on.
- **One variable per experiment.** Backbone / data / splits / seeds constant across a rung.
- Every run logged in an experiments table (config → NSC ± std). Nothing improvised.
- Every number reproducible from a saved config + seed.
- No model-swapping to chase a number; the backbone is a controlled variable.

---

## 7. Notebook / teaching plan
Each notebook teaches the concept (science **and** CNN/computer-vision mechanics) before
using it — so it doubles as Substack source material.

| NB | Teaches | CV/ML concepts made explicit |
|---|---|---|
| **NB0** | what BBBC021 is; the biology of the 3 stains; acquire data; **view 1–2 raw images**; load channels | image = HxWxC tensor; what a "channel" is; dtype/bit-depth |
| **NB1** | pixels → dataset: labels, the leakage trap, compound-grouped splits, `Dataset`/`DataLoader`; **preprocessing & how it changes the image** (before/after visuals) | normalization, per-channel stats, why splits matter, batching |
| **NB2** | the **baseline CNN**: transfer learning, **the architecture visualized layer-by-layer**, training loop, GPU use | conv/pool/residual blocks; **12-way softmax + cross-entropy** (not 0/1); receptive fields; overfitting |
| **NB3** | **honest evaluation**: NSC accuracy, **12×12 confusion matrix**, per-class recall, error analysis | what "accuracy" hides in multiclass; leakage-aware metrics |
| **NB4+** | walk the P/M ladder, one rung per notebook | isolated ablation, effect sizes with variance |

---

## 8. Success / stop criteria
- **Sanity gate:** E2 must clearly beat E0/E1, else debug before proceeding.
- **Target:** NSC in the neighborhood of the published benchmark (~90%+). A weak baseline is
  a bug hunt, not a finding.
- **Ladder discipline:** keep a rung only if it beats fold variance; honestly report the
  ones that don't — "this technique added nothing here" is a valid, publishable result.
