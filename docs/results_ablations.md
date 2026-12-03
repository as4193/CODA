# Ablations and generality (Dec 3, 2026)

Question: does the main result (inherited threshold breaks after quantization, CODA repairs it)
depend on the score definition, the detector, the window length or the model width?

Everything below uses the blocks protocol, alpha = 0.05, delta = 0.01, and CODA = host threshold
plus the conformal (1 - delta) quantile of the score shift on m in-domain probes (20 probe draws
per run). "Excess" = device false-alarm rate minus host false-alarm rate. "viol" = share with
excess > delta (B1: of runs; CODA: of runs x probe draws). B1 = inherited threshold, B2 = device
recalibrated on the full calibration set.

## What was run

| Study | Option | Data | New runs |
|---|---|---|---|
| A. Score channels | `--score telemetry` (error on column 0 only) | SMAP 48 channels x seeds 0-4; MSL 18 channels x seeds 0-4 | 240 + 90 |
| B. Detector | `--model dense` (2432-64-16-64-2432) | SMD 28 machines x seeds 0-4 | 140 |
| | `--model gru` (encoder-decoder, 32 units, unrolled) | SMD 28 machines x seeds 0-2 | 84 |
| | `--model lstm` (same, LSTM cells) | SMD 28 machines x seeds 0-1 | 56 |
| C. Window | `--window 32` (block 128), `--window 128` (block 256) | SMD 28 machines x seeds 0-1 | 56 + 56 |
| D. Width | `--width 16`, `--width 64` (default 32) | SMD 28 machines x seeds 0-1 | 56 + 56 |

- 834 new runs, none failed. Each run trains one model and scores it in FP32 and on 7 back ends
  (TFLite INT8 per-channel, per-tensor, 4-bit; ONNX Runtime x2; ESP-DL S3, P4). GRU and LSTM:
  the 3 TFLite back ends only (reasons below).
- Baseline rows ("default", "all channels") are the existing caches (140 SMD, 240 SMAP, 90 MSL
  runs), analysed again with the same `e3_correction.py`; for C and D only their seeds 0-1.
- Window 128 needs block = 2 x window = 256 steps (block must be >= 2 windows); windows 32 and
  64 keep block 128. So window 128 has half as many blocks and its host numbers are not
  strictly comparable.
- Recurrent choice: an encoder-decoder autoencoder, so the score (reconstruction error of the
  window) and all scoring code stay the same. GRU is the main recurrent model because its state
  stays in (-1, 1), which suits 8-bit activations; LSTM (unbounded cell state) is the hard case.
- All runs use 3 TensorFlow intra-op threads. Training is bit-reproducible only for a fixed
  thread count, so `cache_scores.py` now always sets 3 (before, only with `--workers` > 1).
  The default SMD path reproduces `results/scores_blocks/machine-3-11_seed0.npz` byte for byte
  (all 42 arrays; `tests/test_ablation_options.py`).

## Results

Tables are written by `experiments/summarize_ablations.py` from the e3 CSVs and score caches
(`results/ablation_summary.csv`). Size = deployed model file (median over runs); the 4-bit model
is stored in an INT8 file here, so its size equals INT8.

<!-- tables:begin -->
### A. Score channels on NASA (conv, window 64, blocks)

alpha = 0.05, delta = 0.01, in-domain probes, m = 100 (largest m every run has, per configuration).

| Configuration | Runs | Params | Back end | Size kB | Host FAR | AUC FP32 | AUC quant. | B1 excess pp (viol %) | CODA excess pp (viol %) | Recall CODA | Recall B2 | CODA - B2 pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SMAP, all channels | 240 | 12,673 | TFLite INT8 | 26 | 0.098 | 0.591 | 0.594 | +3.9 (7) | -0.4 (4) | 0.31 | 0.31 | -0.7 |
|  |  |  | TFLite 4-bit | 26 | 0.098 | 0.591 | 0.596 | +9.5 (32) | -0.7 (3) | 0.29 | 0.30 | -0.9 |
|  |  |  | ESP-DL S3 | 42 | 0.098 | 0.591 | 0.583 | +11.2 (32) | -0.9 (3) | 0.28 | 0.30 | -1.1 |
| SMAP, telemetry only | 240 | 12,673 | TFLite INT8 | 26 | 0.089 | 0.682 | 0.686 | +2.8 (9) | -0.9 (5) | 0.46 | 0.46 | -0.6 |
|  |  |  | TFLite 4-bit | 26 | 0.089 | 0.682 | 0.687 | +7.8 (35) | -1.9 (4) | 0.44 | 0.46 | -1.4 |
|  |  |  | ESP-DL S3 | 42 | 0.089 | 0.682 | 0.673 | +15.1 (30) | -3.1 (4) | 0.43 | 0.45 | -1.9 |
| MSL, all channels | 90 | 20,383 | TFLite INT8 | 35 | 0.164 | 0.653 | 0.653 | +0.1 (2) | -0.6 (6) | 0.47 | 0.47 | -0.5 |
|  |  |  | TFLite 4-bit | 35 | 0.164 | 0.653 | 0.652 | +2.1 (42) | -1.1 (7) | 0.47 | 0.47 | -0.9 |
|  |  |  | ESP-DL S3 | 49 | 0.164 | 0.653 | 0.656 | +1.2 (13) | -1.4 (6) | 0.46 | 0.47 | -1.0 |
| MSL, telemetry only | 90 | 20,383 | TFLite INT8 | 35 | 0.163 | 0.690 | 0.689 | +1.5 (6) | -1.2 (4) | 0.57 | 0.58 | -0.7 |
|  |  |  | TFLite 4-bit | 35 | 0.163 | 0.690 | 0.689 | +6.4 (28) | -2.0 (5) | 0.57 | 0.58 | -1.2 |
|  |  |  | ESP-DL S3 | 49 | 0.163 | 0.690 | 0.696 | +7.1 (21) | -2.3 (5) | 0.57 | 0.58 | -1.8 |

FP32 AUC per run, all-channel score vs telemetry score (same models, same windows):

| Dataset | Runs | Median AUC all / telemetry | Runs with AUC < 0.5, all / telemetry (%) | Runs where telemetry AUC is higher (%) |
|---|---|---|---|---|
| SMAP | 240 | 0.659 / 0.735 | 35 / 20 | 82 |
| MSL | 90 | 0.688 / 0.782 | 22 / 18 | 51 |

### B. Detector type on SMD (window 64, blocks)

alpha = 0.05, delta = 0.01, in-domain probes, m = 500.

| Configuration | Runs | Params | Back end | Size kB | Host FAR | AUC FP32 | AUC quant. | B1 excess pp (viol %) | CODA excess pp (viol %) | Recall CODA | Recall B2 | CODA - B2 pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| conv (default) | 140 | 16,014 | TFLite INT8 | 30 | 0.048 | 0.818 | 0.817 | +0.1 (2) | -0.3 (1) | 0.70 | 0.71 | -1.0 |
|  |  |  | TFLite 4-bit | 30 | 0.048 | 0.818 | 0.801 | +41.6 (90) | -2.9 (2) | 0.61 | 0.68 | -7.2 |
|  |  |  | ESP-DL S3 | 44 | 0.048 | 0.818 | 0.816 | +3.3 (41) | -1.4 (1) | 0.66 | 0.70 | -4.1 |
| dense | 140 | 315,920 | TFLite INT8 | 390 | 0.047 | 0.820 | 0.816 | +0.0 (0) | -0.2 (2) | 0.65 | 0.66 | -0.9 |
|  |  |  | TFLite 4-bit | 390 | 0.047 | 0.820 | 0.809 | +20.6 (78) | -1.9 (2) | 0.60 | 0.66 | -6.3 |
|  |  |  | ESP-DL S3 | 329 | 0.047 | 0.820 | 0.811 | +4.1 (35) | -1.3 (4) | 0.61 | 0.66 | -4.8 |
| GRU | 84 | 14,502 | TFLite INT8 | 1215 | 0.049 | 0.818 | 0.812 | +1.2 (31) | -0.9 (0) | 0.61 | 0.64 | -2.8 |
|  |  |  | TFLite 4-bit | 1215 | 0.049 | 0.818 | 0.805 | +19.1 (86) | -1.8 (1) | 0.58 | 0.64 | -5.4 |
| LSTM | 56 | 18,662 | TFLite INT8 | 820 | 0.058 | 0.808 | 0.797 | +10.2 (55) | -2.2 (1) | 0.56 | 0.61 | -5.1 |
|  |  |  | TFLite 4-bit | 820 | 0.058 | 0.808 | 0.784 | +31.0 (89) | -3.2 (2) | 0.53 | 0.61 | -8.3 |

### C. Window length on SMD (conv, blocks)

alpha = 0.05, delta = 0.01, in-domain probes, m = 500.

| Configuration | Runs | Params | Back end | Size kB | Host FAR | AUC FP32 | AUC quant. | B1 excess pp (viol %) | CODA excess pp (viol %) | Recall CODA | Recall B2 | CODA - B2 pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| window 32, block 128 | 56 | 16,014 | TFLite INT8 | 30 | 0.053 | 0.830 | 0.829 | +0.1 (0) | -0.5 (0) | 0.71 | 0.73 | -2.3 |
|  |  |  | TFLite 4-bit | 30 | 0.053 | 0.830 | 0.811 | +47.8 (95) | -3.5 (3) | 0.60 | 0.69 | -9.7 |
|  |  |  | ESP-DL S3 | 45 | 0.053 | 0.830 | 0.827 | +3.0 (45) | -1.6 (3) | 0.66 | 0.72 | -6.2 |
| window 64, block 128 (default) | 56 | 16,014 | TFLite INT8 | 30 | 0.054 | 0.815 | 0.815 | +0.1 (2) | -0.5 (1) | 0.69 | 0.71 | -1.8 |
|  |  |  | TFLite 4-bit | 30 | 0.054 | 0.815 | 0.795 | +42.7 (91) | -3.0 (4) | 0.60 | 0.69 | -8.6 |
|  |  |  | ESP-DL S3 | 44 | 0.054 | 0.815 | 0.812 | +2.8 (43) | -1.5 (1) | 0.65 | 0.70 | -4.4 |
| window 128, block 256 | 56 | 16,014 | TFLite INT8 | 30 | 0.066 | 0.790 | 0.790 | +0.2 (5) | -0.3 (2) | 0.68 | 0.68 | -0.2 |
|  |  |  | TFLite 4-bit | 30 | 0.066 | 0.790 | 0.765 | +46.7 (77) | -4.2 (2) | 0.57 | 0.63 | -6.8 |
|  |  |  | ESP-DL S3 | 44 | 0.066 | 0.790 | 0.786 | +4.2 (55) | -1.7 (3) | 0.66 | 0.68 | -1.3 |

### D. Width on SMD (conv, window 64, blocks)

alpha = 0.05, delta = 0.01, in-domain probes, m = 500.

| Configuration | Runs | Params | Back end | Size kB | Host FAR | AUC FP32 | AUC quant. | B1 excess pp (viol %) | CODA excess pp (viol %) | Recall CODA | Recall B2 | CODA - B2 pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| width 16 (bottleneck 4) | 56 | 6,490 | TFLite INT8 | 19 | 0.061 | 0.802 | 0.802 | +0.1 (0) | -0.3 (1) | 0.68 | 0.69 | -0.7 |
|  |  |  | TFLite 4-bit | 19 | 0.061 | 0.802 | 0.793 | +29.3 (79) | -3.1 (4) | 0.60 | 0.67 | -7.3 |
|  |  |  | ESP-DL S3 | 35 | 0.061 | 0.802 | 0.798 | +3.0 (36) | -1.0 (2) | 0.65 | 0.68 | -3.6 |
| width 32 (bottleneck 8, default) | 56 | 16,014 | TFLite INT8 | 30 | 0.054 | 0.815 | 0.815 | +0.1 (2) | -0.5 (1) | 0.69 | 0.71 | -1.8 |
|  |  |  | TFLite 4-bit | 30 | 0.054 | 0.815 | 0.795 | +42.7 (91) | -3.0 (4) | 0.60 | 0.69 | -8.6 |
|  |  |  | ESP-DL S3 | 44 | 0.054 | 0.815 | 0.812 | +2.8 (43) | -1.5 (1) | 0.65 | 0.70 | -4.4 |
| width 64 (bottleneck 16) | 56 | 44,278 | TFLite INT8 | 61 | 0.051 | 0.831 | 0.831 | +0.2 (4) | -0.3 (2) | 0.73 | 0.74 | -0.9 |
|  |  |  | TFLite 4-bit | 61 | 0.051 | 0.831 | 0.814 | +47.4 (95) | -3.1 (2) | 0.61 | 0.70 | -9.3 |
|  |  |  | ESP-DL S3 | 73 | 0.051 | 0.831 | 0.827 | +4.8 (46) | -1.3 (2) | 0.67 | 0.73 | -6.0 |

### Recurrent models on each toolchain (machine-3-11, seed 0, 200 calibration windows)

Shift = mean |device score - FP32 score| / mean FP32 score; r = Pearson correlation with the FP32 score.

| Model | Toolchain | Result | Size kB | Shift | r |
|---|---|---|---|---|---|
| GRU, not unrolled | TFLite INT8 | conversion fails: 'tf.TensorListReserve' op requires element_shape to be static during TF Lite transformation pass | n/a | n/a | n/a |
| GRU, unrolled | TFLite INT8 | full integer (tensors: 2584 int8, 285 int32) | 1161 | 0.12 | 0.82 |
| GRU, unrolled | ONNX Runtime static INT8 | mixed: 1668 integer kernels, float32 for 128 Tanh, 128 Sub | 2824 | 0.07 | 0.90 |
| GRU, unrolled | ESP-DL S3 (esp-ppq) | quantizes in 154 s; simulator batch 1, 0.18 s per window = 1.8 h per cached run | 2777 | 53.25 | 0.57 |
| LSTM, not unrolled | TFLite INT8 | conversion fails: 'tf.TensorListReserve' op requires element_shape to be static during TF Lite transformation pass | n/a | n/a | n/a |
| LSTM, unrolled | TFLite INT8 | full integer (tensors: 2327 int8, 24 int32) | 796 | 0.65 | -0.02 |
| LSTM, unrolled | ONNX Runtime static INT8 | mixed: 1412 integer kernels, float32 for 256 Tanh | 2449 | 0.77 | 0.46 |
| LSTM, unrolled | ESP-DL S3 (esp-ppq) | quantizes in 114 s; simulator batch 1, 0.13 s per window = 1.3 h per cached run | 2408 | 0.20 | -0.12 |
<!-- tables:end -->

## Conclusions

- **Telemetry score fixes detection on NASA, not the threshold problem.** SMAP mean AUC goes
  from 0.591 to 0.682 and recall (CODA, INT8) from 0.31 to 0.46; MSL from 0.653 to 0.690 and
  0.47 to 0.57. SMAP runs with AUC < 0.5 drop from 35 % to 20 %. The inherited threshold still
  breaks (SMAP +2.8 / +7.8 / +15.1 pp for INT8 / 4-bit / ESP-DL; MSL +1.5 / +6.4 / +7.1) and CODA
  still repairs it (mean excess -0.9 to -3.1 pp, 4-5 % over delta, recall within 2 pp of B2).
- **The failure is not specific to the conv autoencoder.** With 4-bit weights B1 is +41.6 pp
  (conv), +20.6 (dense), +19.1 (GRU), +31.0 (LSTM). On ESP-DL: +3.3 (conv), +4.1 (dense).
- **Recurrent models break already at standard INT8.** GRU +1.2 pp (31 % of runs over delta),
  LSTM +10.2 pp (55 %), while conv and dense stay at +0.1 and +0.0.
- **Ranking survives, the threshold does not.** In every configuration the quantized AUC is
  within 0.03 of FP32 (largest gap 0.026), yet B1 is far off. This is the paper's premise, now
  on four detectors.
- **CODA holds everywhere.** Mean excess is negative in all 40 table rows (-0.2 to -4.2 pp) and
  at most 5.4 % of draws exceed delta in the new configurations (6.7 % on the MSL all-channel
  baseline). The cost is recall against B2. On SMD: -0.2 to -5.1 pp at INT8, -1.3 to -6.2 pp
  on ESP-DL, -5.4 to -9.7 pp at 4-bit. On NASA: within 2 pp.
- **Window and width do not change the picture.** 4-bit B1 is +29 to +48 pp and ESP-DL +2.8 to
  +4.8 pp for windows 32-128 and widths 16-64; INT8 stays <= +0.2 pp. The narrow model shifts
  least at 4-bit (+29.3 pp at width 16, +47.4 at width 64).

## What did not work, and why

- **Keras LSTM/GRU without unrolling does not convert** to full-integer TFLite (Keras 3 emits
  TensorList ops; error in the last table). Fix used: `unroll=True`.
- **RepeatVector** became an INT8 TILE op that the TFLite reference resolver rejected ("Didn't
  find op for builtin opcode 'TILE' version '3'", seen once while building the model). Fix
  used: Concatenate of 64 copies.
- **Unrolled models are large files.** GRU 1.2 MB and LSTM 0.8 MB for 14,502 and 18,662
  parameters: the file is mostly per-step graph structure. They are a stress test for the
  method here, not a deployment proposal. Dense is 390 kB (13 x the conv model's 30 kB).
- **ONNX Runtime cannot run the recurrent models in full integer.** Static quantization leaves
  Tanh (and Sub for GRU) in float32; see the last table. Skipped, because a mixed model is not
  a stand-in for a microcontroller.
- **ESP-DL (esp-ppq) on recurrent models was skipped for cost.** It quantizes them, but the
  simulator then runs one window at a time: 1.3-1.8 h per cached run and target. On the probe
  machine the GRU scores were also far off (shift 53 x the mean score).
- **ESP-DL simulator and the dense model.** The exported graph has batch 1 and its Reshape ops
  rejected batches. Fix: after export, the Reshape batch dimension is set to -1 in the
  simulator graph only, and batched output is checked against one window at a time.
- **LSTM at INT8 is costly for CODA.** On the probe machine the INT8 score of normal windows is
  uncorrelated with the FP32 score (r = -0.02 on 200 windows). CODA still controls the rate,
  but with the largest INT8 recall loss (-5.1 pp).
- **NASA: m = 500 is impossible.** Calibration pools hold 130-260 windows, so the tables use
  m = 100. Host FAR is above alpha (0.089 SMAP, 0.163 MSL), so only the excess is meaningful.
- **Baseline caveat.** Per the main session, `scores_blocks/machine-1-1_seed0.npz` and
  possibly six NASA seed-0 files in the old caches were made with TensorFlow's default thread
  count. They are in the baseline rows (at most 1 of 140, 3 of 240, 3 of 90 runs).
- **Not done:** time protocol for the ablations; dense or recurrent models on NASA; firmware
  support for the telemetry score (the board code averages the error over all channels).

## Reproduce

```sh
scripts/run_ablations.sh all        # 4 shards, 3 TF threads each; about 4.5 h on an M2 Pro
python experiments/summarize_ablations.py --update docs/results_ablations.md
```
Folders (under `results/`): `scores_smap_blocks_tel`, `scores_msl_blocks_tel`,
`scores_blocks_dense`, `_gru`, `_lstm`, `_w32`, `_w128`, `_width16`, `_width64`, each with
`e3_<folder>.csv`; baselines in `ablation_base/`; `probe_recurrent_backends.json`.
