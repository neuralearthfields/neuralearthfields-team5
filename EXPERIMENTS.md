# Experiments

Model: logits = head(Emb), Emb = NN(PE(x)). PE stays spherical harmonics (SH) unless an
experiment says otherwise.

**Focus: Interpolator** (held-out accuracy). Avoid approaches that become too
grid-like (dense/hash grids as the main representation); from some papers only the
idea is adopted.

## Protocol

- **Baseline:** `sh39_siren_h512x3`, i.e. `--degree 39 --net siren` with all other
  flags at their defaults (3×512 SIREN, w0 = 1, 20k steps, batch 16384, lr 1e-3, CE).
- **One effect at a time:** each experiment changes exactly one thing against the
  baseline. Tuning comes after an effect has shown promise.
- **Sparse:** few variants per experiment, always a single seed (no seed repeats).
- **Evaluation splits** (fixed, `--split-seed 0`, independent of the training seed),
  both removed from training:
  - **val:** random 15 % of all points (825,741), the main interpolation metric
    (≈ ±0.05 pp standard error);
  - **holdout:** `blocks:2:0.1` = a random 10 % of all 2°×2° tiles (581,541 points,
    10.6 %): interpolation across gaps (median 31 km to the nearest training point,
    vs. 5 km for val). Continents (`--holdout australia`) are possible but every
    coordinate-only model was at chance level there.
  - test: the official 2,655-point file (noisy, ±0.9 pp). These points are off the
    training grid: median 2.0 km to the nearest training point, so val (5 km) is a
    slightly harder, conservative proxy.
  - Baselines: majority class and k-NN (k = 1, 5, 15) from the training split.
  - E is still counted on all 5.5M points. Final submissions: `--val-frac 0 --holdout none`.
- **Also reported:** E, P, S = P + E² (Overfitter).

Run an experiment:

```sh
f=sweeps/<name>.txt; sbatch --array=1-$(grep -cvE '^\s*(#|$)' $f) slurm/sweep.sbatch $f
sbatch --dependency=afterany:<jobid> slurm/evaluate.sbatch --runs '<pattern>' --out outputs/eval_<name>
```

## Queue

| # | Effect | Source | Where | Status |
|--:|---|---|---|---|
| 1 | ReSIREN: residual between pre-activations | Dollinger 2025 (Climplicit), code ecovision-uzh/climplicit | `--net resiren`, `sweeps/resiren.txt` | done: no effect at depth 3 |
| 1b | ReSIREN vs. SIREN at depth 3/6/10/16 (Australia holdout) | same | `sweeps/resiren_depth.txt` | done: depth 6 best (+0.3 pp); ReSIREN = SIREN up to 10 layers, only less degradation at 16 |
| 2 | SASNet idea on SH: high SH bands (10-17/18-24/25-32/33-39) + 8 neuron groups per sine layer gated by masks from a Linear-ReLU(48)-Linear-sigmoid decoder on SH degrees <= 9 (no hash grid) | Feng 2026, code github.com/Fengyee/SASNet_inr | `--net sasnet`, `sweeps/sasnet.txt` | done: val +0.06 pp, holdout -1.7 pp, 2x slower |
| 3 | F-INR: per-axis subnetworks combined by tensor decomposition | Vemuri 2025 | needs lat/lon-separated SH, for this test only | |
| 4 | Matryoshka training | paper still missing (not in `paper/Corley_2026.pdf`) | `--method` | |
| 1c | Depth 3 vs. 6 on the block split | – | `sweeps/depth.txt` | done: mixed, baseline stays 3×512 |
| 5 | Image pretraining: frozen SSL4EO-S12 ResNet50 on S2-100K (10 shards = 10k images), CLIP loss with location jitter inside the patch, then fine-tune | SatCLIP idea | `pretrain.py`, `slurm/pretrain.sbatch`, `train.py --init-from` | done: no effect, the init is washed out |
| 6 | Gabor activation sin(z)·exp(-(s0 z)²): localised neurons instead of global sines, against the fine-vs-coarse conflict (s0 = 0.3 mild, 1.0 strong) | WIRE idea, Saragadam 2023 | `--gabor S0`, `sweeps/gabor.txt` | done: val +0.25/+0.34 pp, holdout -0.3/-2.0 pp; same trade-off |
| 7 | Nested scale groups: 4×128 neurons per layer, group g sees SH degree <= 9/19/29/39 and only coarser groups below (structure only, then + CE averaged over prefixes 128/256/384/512) | Matryoshka idea (Kusupati 2022) along spatial scale, BACON-like band split | `--net nested`, `--method matryoshka`, `sweeps/nested.txt` | done: full model slightly worse; coarse prefixes best in gaps (holdout 68.0 %) |
| 8 | Nested + Matryoshka + learned data-support gate: a SIREN 3×256 learns training vs. uniform sphere points (density-ratio NCE), s(x) = sigmoid(4·logit) scales all groups but the coarsest (detached from the class loss) | own idea | `--support-gate`, `sweeps/support.txt` | done: gate detects gaps (s 0.99 val / 0.02 holdout), holdout +0.1 pp, val -0.1 pp; switches too hard to the coarsest scale |
| 9 | Val sweep (score): Gabor s0=1 with depth 6 / 40k steps / 6×768 + 40k | – | `sweeps/bigger.txt` | done: bigger/longer overfit, val ceiling ~72.5 %; but E falls to 0.92M (overfitter lever) |
| 10 | Image pretraining on all 100k S2-100K images, encoder *frozen* as a second branch next to the trainable baseline: CLIP vs. SIGReg objective (LeJEPA-style: MSE to PCA-whitened image embedding + SIGReg isotropy, lambda 0.05); best monitor step kept | SatCLIP idea; LeJEPA (Balestriero & LeCun 2025) | `pretrain.py --objective`, `train.py --frozen-from`, `LINK=--frozen-from slurm/pretrain.sbatch` | done: no effect (val +0.06 pp); SIGReg features carry more info than CLIP (probe +2 pp), but no more than raw SH |
| 11 | Regional test bed: Rhineland 300 km box (3,611 labels, 5-fold CV), dense Major TOM SSL4EO embeddings (20,166 fragments of 2.24 km), local PE + SIREN; CE vs. multitask (CE + whitened-embedding regression with SIGReg), w0_initial 3/10/30 | Major TOM (Czerkawski 2024) | `region.py`, `--method multitask`, `--pe local`, `sweeps/region.txt` | done: nothing beats 15-NN; embedding adds <= 0.5 pp on top of the labels |
| 12 | Regional test bed, western/central Europe (lon -10..20, lat 40..56; 103,628 labels, 929,974 Major TOM fragments), probes split by neighbourhood purity; CE vs. multitask | – | `region.py --region europe_wc`, `sweeps/region_europe*.txt` | done: image adds +0.6 pp on top of labels (probe), +1.3 pp in mosaics; multitask INR peak = CE peak (54.2 vs 54.3), only overfits more slowly |
| 13 | Europe: 3× bigger INR (3×448) with CE / multitask / image-only pretraining (3000 steps) then multitask; compare peaks | user idea: bigger + pretraining on denser data | `--mt-pre-steps`, `sweeps/region_europe_big.txt` | done: no gain; all peaks 53.9-54.2 % (= small model); bigger overfits faster |
| 14 | Ensemble estimate from the 14 models already trained on the default split (probability average; members picked on val half A, reported on half B) | – | offline | +0.3-0.4 pp over the best single model, +0.75 pp over the baseline |
| 15 | Seed ensemble: Gabor s0=1 3×512, seeds 0-4, probability average | – | `sweeps/ensemble_seeds.txt`, `ensemble.py` | done: val 72.73 % (+0.2 pp over single), holdout 68.4 % (+3 pp); diverse 14 still better (72.86 %) |
| 16 | One-vs-rest ensemble: 11 binary SIREN 3×512 (Gabor 1.0, BCE class c vs. rest), stacked logits, argmax | user idea | `--method ovr --ovr-class C`, `sweeps/ovr.txt`, `ensemble.py` | done: val 72.45 % (= single), holdout 63.0 % (-2.3 pp); 11× parameters for nothing |
| 17 | PSD/variogram pretest (offline): Gaussian kernel smoother with global h vs. local h from the local indicator variogram (correlation length = inverse PSD bandwidth), from local LOO, from density; vs. 15-NN and the INR | user idea | offline (`/lustre/mlnvme/data/jhecht_hpc-nef/scripts/psd_pretest.py`) | done: local h +0.1 pp over the best global h (6.3 km); spectral prior is no lever |
| 18 | Scale-diverse ensemble: Gabor s0=1 3×512 with SH degree L 20/30/39/50/60 and w0 0.5/2 (L 39); each member aims at another spatial scale | user idea | `sweeps/scales.txt`, `ensemble.py` | done: 5 scales 72.84 % vs. 5 seeds 72.73 % (+0.11 pp) despite weaker members; 7 scales = diverse 14 (72.86 %); everything saturates at ~72.9 % |
| – | H-SIREN first layer, sin(w0 sinh(2x)) | Dollinger 2025 | `--h-siren` (implemented) | later, separate effect |
| – | SIGReg regulariser on the embedding | LeJEPA (Balestriero & LeCun 2025), implemented after the paper's reference listing | in `pretrain.py --objective sigreg` (no. 10); as `--method` later | in use for pretraining |
| – | Steering / conditioning | Ruthardt 2026 | – | parked |

## Results

Filled in as experiments finish. Rows before the split change were trained on all
points and report only the noisy test accuracy (±0.9 pp) and E.

| Experiment | Test accuracy | Train errors E | P | Time | Verdict |
|---|--:|--:|--:|--:|---|
| Baseline SIREN 3×512, L=39 | 73.65 ± 0.18 % | 1,465,965 ± 404 | 1,357,114 | 171 s | – |
| ReSIREN 3×512, L=39 | 73.82 ± 0.11 % | 1,464,461 ± 912 | 1,357,115 | 184 s | no real effect (−0.1 % E, test within noise); paper expects gains only for deeper nets |

### Split with Australia holdout (15 % val), 1 seed

| Run | Val | Holdout | Test | E (all) | P | Time |
|---|--:|--:|--:|--:|--:|--:|
| 15-NN (reference) | 72.30 % | 6.6 % | 70.9 % | | | |
| SIREN 3×512 (baseline) | 72.39 % | 15.0 % | 71.1 % | 1,642,405 | 1.36M | 182 s |
| ReSIREN 3×512 | 72.39 % | 14.5 % | 70.7 % | 1,643,639 | 1.36M | 195 s |
| SIREN 6×512 | **72.73 %** | 17.1 % | 71.8 % | 1,566,996 | 2.15M | 231 s |
| ReSIREN 6×512 | 72.70 % | 17.1 % | 71.5 % | 1,567,553 | 2.15M | 265 s |
| SIREN 10×512 | 72.61 % | 16.7 % | 71.2 % | 1,475,194 | 3.20M | 296 s |
| ReSIREN 10×512 | 72.53 % | 19.5 % | 71.4 % | 1,475,142 | 3.20M | 357 s |
| SIREN 16×512 | 71.35 % | 14.9 % | 69.6 % | 1,312,703 | 4.77M | 393 s |
| ReSIREN 16×512 | 71.76 % | 17.9 % | 70.6 % | 1,370,513 | 4.77M | 494 s |

Takeaways: the SH+SIREN baseline is only ~0.1–0.4 pp above 15-NN on val. Depth beyond
6 fits the training data better (E falls) but generalises worse. ReSIREN brings nothing
at useful depths. Every model is near or below the majority class (19.6 %) on the
Australia holdout, so a continent holdout says little about coordinate-only models.

### Block-holdout split (15 % val, blocks:2:0.1), 1 seed

| Run | Val | Holdout (blocks) | Test | E (all) | P |
|---|--:|--:|--:|--:|--:|
| 15-NN (reference) | 72.04 % | 67.49 % | 73.30 % | | |
| SIREN 3×512 (baseline) | 72.17 % | 67.33 % | 73.15 % | 1,504,226 | 1.36M |
| SIREN 6×512 | 72.54 % | 66.91 % | 72.96 % | 1,438,116 | 2.15M |

Takeaway: 6 layers gain +0.37 pp on val but lose 0.42 pp across the 2° gaps, so finer
detail comes at the cost of worse interpolation over gaps. The baseline stays 3×512. Both
are still at the 15-NN level.
| SIREN 3×512 + image pretraining (10k S2 images, 2000 CLIP steps) | 72.18 % | 66.77 % | 72.58 % | 1,507,652 | 1.36M |

Image pretraining: Stage 0 took ~1 min on the GPU and stage 1 10 s. Monitor retrieval peaked
at step 400 (top1 11.9 %, chance 0.11 %) and then fell to 8.9 % while train top1 went to
98 %, so the 8k images are overfitted. After fine-tuning, the val/holdout curves are almost
the same as the baseline: 20k supervised steps on 4.1M labels wash out the initialisation.

Holdout vs. val during training (all runs): holdout peaks around step 8k (≈ 68.5 %) and
then falls to ≈ 67.3 %, while val keeps rising (69.2 → 72.2 %). Late, low-LR training learns
local detail that helps at 5 km (val) but hurts across 2° gaps. The official test points
are 2 km from the nearest training point, so val is the metric closer to the competition.
| SASNet idea on SH (masks from SH l <= 9), 3×512 | 72.23 % | 65.67 % | 73.03 % | 1,496,632 | 1.37M |

SASNet: led the baseline on val by ~0.3 pp mid-training, but the lead was gone by the end
(+0.06 pp). It is clearly worse across gaps (-1.7 pp) and trains about 2× slower. The
multiplicative gates make the field more flexible, which costs interpolation over gaps;
masks driven by SH degree <= 9 (~2,000 km scale) cannot pick the frequency locally.
| Gabor activation s0 = 0.3, 3×512 | 72.42 % | 66.99 % | 73.15 % | 1,478,953 | 1.36M |
| Gabor activation s0 = 1.0, 3×512 | 72.51 % | 65.34 % | 73.94 % | 1,438,892 | 1.36M |

Gabor (WIRE idea): a stronger window means more detail (E -25k / -65k, val +0.25 / +0.34 pp) and
worse gaps (holdout -0.3 / -2.0 pp). This is the same trade-off as depth and SASNet. With s0 = 1 the
holdout peaks at step 1k and then falls steadily. Holdout accuracy by distance to the block edge
(0-0.25° / 0.25-0.5° / 0.5-0.75° / 0.75-1°): baseline 69.8 / 66.1 / 65.0 / 64.4, s0 = 1
69.0 / 64.1 / 60.7 / 60.1. The loss grows towards the middle of the gaps, but confidence (0.74)
and the majority-class share stay the same as the baseline. The model does not fall back to a
default in gaps; it confidently invents structure there. Reason: the window makes a neuron
local in pre-activation space, but z = w·SH(x) + b is a global function on the sphere. Its band
around z = 0 is a curve that runs across the whole globe, so the neuron is not spatially local.
Test +0.8 pp is within the test noise (±0.9 pp).
| Nested scale groups 4×128, plain CE | 72.00 % | 67.10 % | 72.13 % | 1,517,418 | 2.70M* |
| Nested scale groups 4×128 + Matryoshka loss | 72.14 % | 66.65 % | 72.88 % | 1,494,160 | 2.70M* |

\* The ONNX export stores the weights and the masks separately. Folding the masks in would give 1.36M.

Prefix diagnostic (150k-point subsamples, so slightly different from the full numbers). Prefix =
the first k neurons of Emb with the head cut to them. Columns: val, holdout, then holdout by
distance to the block edge (0-0.25 / 0.25-0.5 / 0.5-0.75 / 0.75-1°):

| Model, prefix (SH degree) | Val | Holdout | by depth into gap |
|---|--:|--:|---|
| Baseline, 512 | 72.15 | 67.18 | 69.6 / 65.6 / 64.9 / 64.4 |
| Nested + Matryoshka, 128 (l <= 9) | 66.68 | 67.17 | 68.3 / 66.4 / 66.2 / 66.4 |
| Nested + Matryoshka, 256 (l <= 19) | 69.79 | **68.01** | 69.7 / 66.8 / 66.5 / 66.6 |
| Nested + Matryoshka, 384 (l <= 29) | 71.32 | 67.77 | 70.0 / 66.4 / 65.6 / 65.4 |
| Nested + Matryoshka, 512 (l <= 39) | 72.03 | 66.52 | 69.3 / 65.0 / 63.6 / 63.1 |
| Nested, plain CE, 128 / 256 / 384 | 36.5 / 36.9 / 60.3 | 39.7 / 40.8 / 63.1 | prefixes not trained to predict alone |

Takeaways: the structure alone costs a little (-0.2 pp val, -0.2 pp holdout). With the Matryoshka
loss, the scales separate cleanly. The coarse prefixes are nearly independent of depth into the
gap (128: 68.3 -> 66.4). Prefix 256 is the best gap model so far (68.0 %, above 15-NN and the
baseline's mid-training peak). The full model gets worse in gaps because the fine groups learn
only residual detail, and that detail is invented in gaps. So one model now holds the whole
trade-off curve, ordered by scale. Oracle (full prefix near data, prefix 256 in gaps): val 72.0 %,
holdout 68.0 %. What is missing is knowing *where* to use which scale.
| Nested + Matryoshka + support gate | 72.04 % | 67.45 % | 72.54 % | 1,492,133 | 3.24M* |

Support gate: the density net finds the gaps cleanly. Mean s(x) is 0.99 on val and 0.02 on the holdout
(0.05 in the first 0.25° from the edge, 0.00 further in). The holdout no longer falls late in training;
it rises steadily to 67.5 %. But the gate is practically binary and falls back to the *coarsest*
group (prefix 128). By depth into the gap it gives 68.6 / 66.4 / 66.3 / 66.5. That is +2 pp vs. the
baseline in the middle of the gaps but -1 pp at the edges, where finer scales would still be right
(ungated prefix 384: 70.0 at the edge). Net effect: holdout +0.12 pp, val -0.13 pp vs. the baseline,
well below the oracle (prefix 256 in gaps: 68.0 %). Next step if the line is continued: graded gates,
one per scale group, so fine scales fade out with distance to the data instead of switching off at
once. Training takes 422 s (NCE doubles the PE work). The run changes nothing near data, so it has no
effect on the competition score.

### Val sweep: bigger / longer with Gabor s0 = 1 (no. 9)

| Run | Val | Holdout | Test | E (all) | P | Time |
|---|--:|--:|--:|--:|--:|--:|
| Baseline SIREN 3×512, 20k | 72.17 % | 67.33 % | 73.15 % | 1,504,226 | 1.36M | 184 s |
| Gabor 3×512, 20k (no. 6) | 72.51 % | 65.34 % | 73.94 % | 1,438,892 | 1.36M | 324 s |
| Gabor 6×512, 20k | 72.41 % | 64.67 % | 72.50 % | 1,364,919 | 2.15M | 515 s |
| Gabor 3×512, 40k | 72.11 % | 62.30 % | 72.62 % | 1,377,502 | 1.36M | 641 s |
| Gabor 6×768, 40k | 69.20 % | 59.04 % | 70.77 % | **923,561** | 4.20M | 1414 s |

Bigger and longer overfit. E falls, but val does not rise; with 6×768 for 40k steps val drops 3 pp.
The val ceiling of coordinate-only models stays at ~72.5 % (depth 6 or Gabor 3×512 at 20k steps).
Side finding for the *overfitter* score S = P + E²: 6×768 Gabor for 40k steps gives E = 923,561 vs.
1,504,226, i.e. S 0.85e12 vs. 2.26e12 (-62 %). It was trained on only 74 % of the points, so
training on all points should push E lower still.

### Image pretraining, frozen second branch (no. 10), 100k S2 images

| Run | Val | Holdout | Test | E (all) |
|---|--:|--:|--:|--:|
| Baseline SIREN 3×512 | 72.17 % | 67.33 % | 73.15 % | 1,504,226 |
| + frozen CLIP encoder | 72.24 % | 67.33 % | 72.96 % | 1,498,394 |
| + frozen SIGReg encoder | 72.23 % | 66.92 % | 73.18 % | 1,500,129 |

Pretraining (80k train / 9k monitor images, 4000 steps, ~20 s): CLIP monitor top1 8.5 % (best step
2600; train top1 71 %, so it overfits); SIGReg monitor top1 4.8 % (best step 3200; train top1 10 %,
so it barely overfits). Linear probe on the frozen 512-d features alone (200k train / 50k val points):

| Features | Effective rank | Linear-probe val acc |
|---|--:|--:|
| SH features (1600-d) | 498 | 64.45 % |
| Random untrained SIREN | 127 | 61.83 % |
| CLIP encoder | 285 | 62.07 % |
| SIGReg encoder | 301 | 64.02 % |

Takeaway: SIGReg does what it should. Its features are richer than CLIP's (+2 pp probe, higher
rank); CLIP barely beats a random SIREN. But even SIGReg features carry no more land-cover
information than a linear model on the raw SH features, and nothing beyond the trained baseline. With
one image per ~40 km of land, the image-derived location field is a re-encoding of coarse location
information that 5.5M labels already give. This confirms the information limit for the score.

### Regional test bed: Rhineland 300 km, dense Major TOM embeddings (no. 11)

Setup: all 3,611 labels in the box, 5-fold CV (pooled accuracy over all labels, about ±0.8 pp).
The classes are tree cover 45 %, grassland 24 %, cropland 22 % and built-up 7 %. This is a
fine-grained mosaic: the majority class alone gives 45.3 %. Embeddings: Major TOM Core-S2L1C-SSL4EO,
20,166 fragments (2016-2023). The nearest fragment centre is 0.86 km from a label (median).

| Method | CV accuracy |
|---|--:|
| Majority class | 45.3 % |
| 1-NN / 5-NN / 15-NN (labels) | 38.6 / 45.3 / 48.6 % |
| Linear probe on the fragment embedding at the point (8-128 PCA comps, best L2) | 46.3-46.6 % |
| Probe on the 15-NN label histogram (leave-one-out) | 48.6-49.0 % |
| Probe on 15-NN histogram + embedding | 48.9-49.3 % |
| INR CE, w0_initial 3 / 10 / 30 (2000 steps) | 40.8 / 38.3 / 38.8 % (peaks 48.8 / 46.0 / 39.8) |
| INR multitask, w0_initial 3 / 10 / 30 (2000 steps) | 47.3 / 40.7 / 36.8 % (peaks 48.1 / 48.3 / 45.2) |

Takeaways: (1) With about 3k labels the coordinate SIREN memorises the training points (100 % train)
and falls to 1-NN level unless it is smooth and stopped early. (2) Multitask acts as a regulariser
(train acc stays ~54 %, so no late collapse), but its peak equals the CE peak and 15-NN (~48 %).
(3) Decisive: the 2.24 km image embedding at the point knows only +1 pp more than the majority
class, and only +0.3-0.7 pp on top of the neighbour labels (within noise). At fragment scale,
dense embeddings repeat what the labels ~5 km away already say ("mixed landscape: 45 % trees,
24 % grass, ..."). The pixel class inside such a mosaic would need ~10-100 m information. That is
pixel-level imagery, which a coordinate model would have to store for the whole globe.
(The first probe runs used float32 distances. Below ~1.5 km these collapse to 0, so the nearest
fragment was partly wrong. region.py now uses float64; the numbers above are the corrected ones.)

### Regional test bed: western/central Europe (no. 12)

Box lon -10..20, lat 40..56: 103,628 labels (5-fold CV, about ±0.2 pp) and 929,974 Major TOM SSL4EO
fragments (2016-2024; nearest fragment 0.83 km from a label, median). Purity = share of the most
frequent class among the 15 nearest training labels.

| Method | All | Mosaic (<0.5) | Mixed (0.5-0.8) | Homogeneous (>=0.8) |
|---|--:|--:|--:|--:|
| Majority class | 37.55 | 32.10 | 39.83 | 45.22 |
| 1-NN / 15-NN | 45.29 / 53.67 | 35.55 / 41.08 | 46.96 / 57.69 | 69.23 / 76.79 |
| Probe: image embedding at the point | 42.11 | 35.74 | 44.20 | 53.59 |
| Probe: 15-NN label histogram | 53.95 | 41.75 | 57.73 | 76.79 |
| Probe: labels + image | **54.53** | **43.05** | 57.92 | 76.79 |
| INR CE, w0 10 / 30 (2000 steps) | 53.75 / 53.56 | 42.51 / 41.52 | 56.80 / 57.16 | 76.66 / 76.67 |
| INR multitask, w0 10 / 30 (2000 steps) | 51.57 / 54.01 | 40.05 / 42.75 | 54.58 / 57.14 | 75.57 / 76.63 |
| (points per bin) | 103,628 | 39,208 | 52,116 | 12,304 |

Takeaways: at this scale the image effect can be measured. The embedding at the point adds +0.6 pp on
top of the neighbour labels, almost all of it in mosaics (+1.3 pp) and nothing in homogeneous areas.
On its own the image is far weaker than the labels (42 % vs. 54 %). This probe is an upper bound for
what an INR can get from the embedding field. INR at 2000 steps: CE w0 30 peaks at 54.3 % (step 750)
and then overfits; multitask learns more slowly and is still rising (54.0 %). See the long runs below
for a peak-to-peak comparison.

Long runs (w0 30, 6000 steps, val every 500): CE peaks at 54.3 % (step 1000) and then overfits steadily
to 49.9 %. Multitask peaks at 54.2 % (step 2500) and stays at 53.5-54.1 % until the end. So the
peaks are equal: multitask does **not** carry the image information into the INR. It only acts as a
regulariser (much slower overfitting). Both peaks are +0.6 pp above 15-NN (peak picked on val, so
slightly optimistic) and below the labels + image probe (54.5 %). Conclusion for the data line:
dense 2 km embeddings hold at most +0.6 pp in Europe (+1.3 pp in mosaics), and the coordinate INR
gets none of it through multitask. Not worth scaling for the score.

### Europe: 3× bigger INR + pretraining on the dense embeddings (no. 13)

3×448 (3× the parameters of 3×256), w0 30, val every 500 steps; peaks compared (picked on val).

| Run | Peak (step) | End |
|---|--:|--:|
| Small 3×256: CE / multitask (no. 12) | 54.3 % (1000) / 54.2 % (2500) | 49.9 / 53.5 % |
| Big 3×448, CE | 54.0 % (500) | 47.4 % (6000) |
| Big 3×448, multitask | 54.2 % (2000) | 52.5 % (6000) |
| Big 3×448, 3000 image-only pretraining steps, then multitask | 53.9 % (3500) | 51.6 % (9000) |
| 15-NN / probe labels + image (upper bound) | 53.67 / 54.53 % | |

Takeaways: a bigger model and pretraining on the dense 2 km embeddings bring nothing. Every peak is in
53.9-54.3 %, within noise of the small model. The bigger model only overfits faster (CE: train 78 %,
val 47 % at 6000 steps). Pretraining is washed out right after the switch to labels (500 steps later:
53.9 %), as it was for the global S2-100K pretraining (no. 5). This is consistent with the probe ceiling:
2 km embeddings contain at most +0.6 pp beyond the labels, and none of it reaches the INR.

### Offline ensemble estimate (no. 14)

Fourteen models trained on the default split: baseline, Gabor 0.3/1.0, Gabor 40k, depth 6, Gabor depth 6,
6×768, nested CE/Matryoshka/gate, SASNet, two frozen encoders, pretrained. The models' softmax
probabilities are averaged. Val subsample of 200k points: members are picked on half A (100k)
and accuracy is reported on half B (100k, about ±0.14 pp).

| Ensemble | Val B | Test |
|---|--:|--:|
| Baseline SIREN 3×512 (single) | 72.02 % | 73.15 % |
| Best single (Gabor s0 = 1) | 72.35 % | 73.94 % |
| Top-3 / top-5 / top-8 by val A | 72.56 / 72.64 / 72.56 % | 73.63 / 73.71 / 73.75 % |
| All 14 (including the overfitted 6×768) | **72.78 %** | 73.94 % |
| Greedy on A (Gabor 1.0 + Gabor depth 6 + Gabor 0.3) | 72.69 % | 74.09 % |

Takeaway: averaging gives +0.3-0.4 pp over the best single model (+0.75 pp over the baseline). Diversity
counts: all 14 different architectures beat the top-5. This is the first gain above the ~72.5 % val
ceiling of single models. It works globally and within the rules (several networks in one ONNX, no
data points, no size penalty).

### Ensembles from ensemble.py (no. 15, 16)

Full default split (825,741 val points, about ±0.05 pp), one ONNX file per ensemble, no data points stored.

| Ensemble | Members | Val | Holdout | Test |
|---|--:|--:|--:|--:|
| Gabor s0 = 1, single (seeds 0-4) | 1 | 72.50-72.55 % | 65.1-65.8 % | 72.96-73.94 % |
| Seeds 0-4 of Gabor s0 = 1 | 5 | 72.73 % | 68.37 % | 73.63 % |
| One-vs-rest, 11 binary Gabor s0 = 1 | 11 | 72.45 % | 63.00 % | 73.22 % |
| Diverse 14 (no. 14 runs) | 14 | **72.86 %** | 69.16 % | 73.94 % |
| Diverse 14 + 4 seeds | 18 | **72.86 %** | 69.23 % | 74.05 % |

Takeaways: averaging seeds gives +0.2 pp val and a large holdout gain (+3 pp): single models
extrapolate wildly in the gaps, and they do so differently. Averaging cancels that. Architectural
diversity is worth more than seeds (+0.13 pp at 14 vs. 5 members). Adding seeds to the diverse set adds
nothing to val. One-vs-rest does not help: each binary member learns its own features, the 11 sigmoids
are not calibrated against each other, and the argmax is no better than one softmax model. Gaps get
much worse.

### PSD/variogram pretest (no. 17)

The question: does a locally adapted kernel bandwidth beat a global one? The local bandwidth is
estimated from the local spectral content of the labels, i.e. their correlation length. If it did, a
spectral prior would be worth building into the INR. Setup: 200k val points (half A for selection, half B for reporting,
about ±0.14 pp), 128 nearest train points each, float64 on the sphere. Table methods: quantile bins of a local feature, with the
best h per bin chosen on A.

| Method | Val A | Val B | Test |
|---|--:|--:|--:|
| 15-NN | 72.07 % | 72.10 % | 73.41 % |
| Gaussian kernel, global h = 6.3 km (best on A) | 72.49 % | 72.45 % | 72.88 % |
| Local h by density (d15) | 72.58 % | 72.36 % | 72.69 % |
| Local h by variogram (correlation length × nugget share) | 72.69 % | 72.50 % | 72.96 % |
| Local h by leave-one-out among 64 neighbours (table) | 72.63 % | **72.57 %** | 72.54 % |
| Oracle: right if any h is right (not achievable) | 81.80 % | 81.72 % | 83.47 % |
| INR Gabor s0 = 1 (single) | 72.62 % | 72.35 % | 73.94 % |
| Offline ensemble, all 14 (no. 14) | | 72.78 % | 73.94 % |

Takeaways:
- The single INR does about as well as the best global Gaussian kernel (72.35 vs. 72.45 % on B).
  It behaves like a kernel smoother with one bandwidth of about 6 km.
- Adapting the bandwidth locally adds at most +0.1 pp, and only the LOO and variogram tables manage
  even that. The density table gets worse on B because the training density is almost uniform
  (d15 = 10.8-13.2 km for 80 % of points) and the table overfits A.
- The local variogram is poorly determined: the correlation length hits the grid ends (0.5 / 100 km)
  for about 20 % of points.
- The oracle shows a large spread between bandwidths (81.7 %), but no local label statistic can
  predict which bandwidth is right.
- Every smoother stays below the ensemble (72.78 % on B). A local spectral prior in the INR would
  gain at most what the variogram table gains (~+0.1 pp).

### Scale-diverse ensemble (no. 18)

Same model as the seed ensemble (Gabor s0 = 1, 3×512, seed 0), each member at another spatial scale.

| Member | Val | Holdout | Test |
|---|--:|--:|--:|
| L = 20 | 71.92 % | 68.07 % | 72.32 % |
| L = 30 | 72.37 % | 67.99 % | 73.22 % |
| L = 39 (= no. 6) | 72.51 % | 65.34 % | 73.94 % |
| L = 50 | 72.33 % | 59.75 % | 71.90 % |
| L = 60 | 71.69 % | 55.58 % | 72.32 % |
| L = 39, w0 = 0.5 | 72.48 % | 66.05 % | 72.88 % |
| L = 39, w0 = 2 | 72.41 % | 63.92 % | 72.69 % |

| Ensemble | Members | Val | Holdout | Test |
|---|--:|--:|--:|--:|
| 5 seeds, L = 39 (no. 15) | 5 | 72.73 % | 68.37 % | 73.63 % |
| Scales L 20/30/39/50/60 | 5 | 72.84 % | 68.53 % | 73.79 % |
| Scales L 30/39/50 + w0 0.5/2 (only the strong members) | 5 | 72.80 % | 68.33 % | 73.71 % |
| All 7 scales | 7 | 72.86 % | 68.73 % | 73.67 % |
| Diverse 14 + 6 scale members | 20 | 72.88 % | 69.27 % | 73.82 % |
| Everything (diverse 14 + 4 seeds + 6 scales) | 24 | **72.89 %** | 69.29 % | 73.97 % |

Takeaways: scale diversity is worth more than seed diversity. Five scale members beat five seeds by
+0.11 pp, although they are weaker on their own (mean 72.16 vs. 72.53 %). The weak extremes L 20/60
help more than strong mid-scale members (72.84 vs. 72.80 %). Seven scale members match the 14 diverse
architectures. Exported: `outputs/ens_scales7/submission.zip` (one ONNX file, 42.7 MB, ONNX output
matches PyTorch, same argmax). Rebuild spec in English: `ENSEMBLE.md`. Fine members (L >= 50) fall apart in the gaps (holdout 56-60 %); coarse ones are best
there (L 20: 68.1 %). Everything saturates at ~72.9 % val, +0.4 pp over the best single model and
+0.7 pp over the baseline.

Training longer does not help (no. 9). The val curve of the 40k run (same schedule, twice as long)
peaks at 72.19 % (32k), below the 20k run (72.51 %). For the final global training, the training set
grows from 4.10M to 5.50M points (×1.34). Keeping the number of epochs equal means ~27k steps instead
of 20k.
