# Does a proper 4-bit model still break the inherited threshold? (Dec 4)

Answers review point C2 / S4: the paper's W4A8 is naive post-training rounding (max-abs scale per
channel, round to nearest). Here two stronger 4-bit models are added next to it.

## Setup

- `w4a8-mse` (post-training): per output channel, the clipping range of the 16-level grid is searched
  (71 ratios, 0.30-1.00 x max-abs) to minimize weight MSE.
- `w4a8-qat` (quantization-aware fine-tuning): a COPY of the trained FP32 model is fine-tuned for
  10 epochs (Adam, lr 1e-4 = training lr / 10, batch 256) on the fit data, with every kernel
  fake-quantized to the 4-bit per-channel grid in the forward pass (straight-through estimator).
  Export: same grid, same TFLite INT8-activation path as `w4a8`. Activations are not fake-quantized.
- Same grid, bit width, activations and export for all three 4-bit variants; only the choice of
  weights differs. tfmot was not used (no Keras 3 support); the STE loop is in `coda.quantize.qat_finetune`.
- **Host threshold tau and all host scores come from the ORIGINAL FP32 model.** The QAT copy only
  produces the device model. This is the deployment setting of the paper: the host calibrates
  once, the device maker may quantize (and fine-tune) as it likes.
- SMD, block split, conv AE, 28 machines x seeds 0-4 = 140 runs, TFLite back end only,
  `int8-pc` and naive `w4a8` recomputed in the same files. delta = 0.01, m = 500 in-domain probes,
  20 probe draws per run (`e4_methods.py --repeats 20`).
- Check: in all 140 files the fp32, int8-pc and w4a8 arrays (all 5 pools) are bit-identical to
  `results/scores_blocks`. (CODA numbers for w4a8 differ from the paper in the 2nd decimal,
  -2.87 vs -2.89 pp, only because the probe draws follow a different variant list.)
- The QAT recipe was fixed by convention, not tuned on the results. A pilot on machine-1-1 seed 0
  showed that the result depends on the recipe: longer / faster fine-tuning (20 epochs, lr 3e-4)
  keeps improving the model beyond the FP32 one and pushes the shift to zero or below.

Data: `results/scores_blocks_w4better/`, `results/e4_scores_blocks_w4better.csv`.
Tables: `python experiments/summarize_w4better.py`.

## Ranking and shift

| back end | AUC FP32 | AUC device | max abs dAUC per run | mean abs shift (1e-4) | shift vs naive w4a8 |
|---|---|---|---|---|---|
| int8-pc | 0.818 | 0.817 | 0.047 | 0.10 | 0.01 |
| w4a8 (naive) | 0.818 | 0.801 | 0.260 | 11.56 | 1.00 |
| w4a8-mse | 0.818 | 0.801 | 0.223 | 9.21 | 0.80 |
| w4a8-qat | 0.818 | 0.819 | 0.084 | 1.25 | 0.11 |

Shift = device minus FP32 score on held-out normal windows. QAT shifts are still one-sided:
in 94 % of runs the mean shift is positive (90 % of windows score higher on the device).

## alpha = 0.05 (host FAR 4.8 %)

| back end | B1 excess (pp) [95 % CI] | B1 runs > delta | machines > delta | CODA excess | CODA draws > delta | recall B2 | recall CODA | CODA - B2 |
|---|---|---|---|---|---|---|---|---|
| int8-pc | +0.10 [0.05, 0.15] | 2.1 % | 0/28 | -0.34 | 0.82 % | 0.710 | 0.701 | -0.9 pp |
| w4a8 | +41.55 [31.2, 52.4] | 90.0 % | 28/28 | -2.87 | 2.21 % | 0.682 | 0.611 | -7.1 pp |
| w4a8-mse | +35.32 [25.2, 46.4] | 85.7 % | 28/28 | -2.67 | 3.04 % | 0.687 | 0.607 | -8.0 pp |
| w4a8-qat | +2.21 [0.93, 3.61] | 41.4 % | 15/28 | -1.66 | 0.14 % | 0.712 | 0.675 | -3.6 pp |

## alpha = 0.01 (host FAR 1.7 %)

| back end | B1 excess (pp) [95 % CI] | B1 runs > delta | machines > delta | CODA excess | CODA draws > delta | recall B2 | recall CODA | CODA - B2 |
|---|---|---|---|---|---|---|---|---|
| int8-pc | +0.03 [0.02, 0.05] | 0.0 % | 0/28 | -0.08 | 0.29 % | 0.578 | 0.574 | -0.4 pp |
| w4a8 | +27.10 [16.4, 38.9] | 62.1 % | 24/28 | -0.83 | 1.43 % | 0.568 | 0.522 | -4.6 pp |
| w4a8-mse | +22.63 [13.1, 33.2] | 60.7 % | 21/28 | -0.72 | 1.14 % | 0.564 | 0.525 | -3.9 pp |
| w4a8-qat | +0.43 [0.04, 0.99] | 14.3 % | 3/28 | -0.43 | 0.07 % | 0.581 | 0.559 | -2.2 pp |

CI: bootstrap over the 28 machines (per-machine means over seeds). "machines > delta": per-machine
mean B1 excess above delta. For scale, recalibration on the full device set (B2) is above delta in
12.9 % (alpha 0.05) / 2.9 % (alpha 0.01) of QAT runs: that much is calibration/test noise.
Other corrections at QAT, alpha 0.05 (mean excess / share of draws above delta): CODA-conv -0.60 / 6.8 %,
CODA-J +0.65 / 29.4 %, B2m -0.03 / 16.5 %, CODA with synthetic AR(1) probes -2.27 / 0.0 %.

## Verdict

- **MSE clipping does not fix it.** It lowers weight error but the score shift only by 20 %;
  B1 still +35 pp at alpha 0.05, all 28 machines above delta.
- **QAT shrinks the problem about 19x but does not remove it.** At alpha 0.05 the inherited threshold
  still adds +2.2 pp on average (more than delta = 1 pp; CI lower end 0.93 pp, so "above delta on
  average" is borderline), 41 % of runs and 15 of 28 machines are above delta (vs 13 % for B2 = noise).
  At alpha 0.01 the mean (+0.4 pp) is within delta, but 14 % of runs still exceed it (B2: 3 %).
  AUC is unchanged (0.819 vs 0.818): a ranking check would pass, the threshold still moves.
- **CODA holds on every 4-bit model**: mean excess negative, at most 3.0 % of draws above delta
  (0.14 % with QAT). With QAT its recall cost drops to 3.6 pp (alpha 0.05) and 2.2 pp (alpha 0.01),
  i.e. inside the 5 pp target that naive W4A8 missed (7.1 pp).
- Paper wording suggestion: "With quantization-aware fine-tuning the excess falls from 41.6 to
  2.2 pp (41 % of runs above delta); CODA keeps it below delta with a 3.6 pp recall cost."
