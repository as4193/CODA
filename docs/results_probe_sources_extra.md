# E6 extra: synthetic probes under drift and on SMAP / MSL

Dec 4, 2026. Script: `experiments/e6_probe_sources.py` (options `--protocol time`,
`--dataset smap|msl --score telemetry`). Follows `docs/results_probe_sources.md` (SMD, block split).
All numbers are computed from the three `e6_methods.csv` files listed under "Files".

## Short answers

1. **Drift (SMD, time split): yes, VAR(1) probes keep CODA valid.** Mean excess -14.6 pp at W4A8
   and -8.1 pp on ESP-DL; 4.4 % / 3.6 % of draws above delta. This is between the two kinds of
   real probes (calibration windows 1.6 % / 0.0 %, reserve windows 13.2 % / 11.1 %) and far better
   than AR(1) (25.7 % / 15.4 %). Decoder sampling behaves like VAR(1).
2. **MSL: yes on average.** VAR(1): W4A8 -1.5 pp, ESP-DL -2.6 pp, 4.5 % / 2.4 % of draws above
   delta (real probes 5.7 % / 5.5 %). One entity (D-14) pushes INT8 to +0.6 pp.
3. **SMAP: plain VAR(1) is NOT reliable at W4A8.** Mean excess +1.2 pp (above delta), 11.6 % of
   draws above delta (real probes 4.0 %), 10 of 48 entities above delta. Reason: most SMAP
   channels are binary commands and Gaussian probes are not binary.
4. **Fix: binarize the command channels of the VAR(1) draws (`var1_bin`).** Then SMAP W4A8 is
   -2.5 pp with 1.5 % of draws above delta, and the mean excess is negative on all back ends of
   both NASA datasets. Still weaker than real probes on SMAP ESP-DL (6.6 % vs 4.2 % of draws).
5. **Decoder sampling fails at W4A8 on SMAP (+4.1 pp) and MSL (+2.0 pp).** It is fine on SMD.
6. Uniform noise fails everywhere. Raw other-machine probes fail under drift and on ESP-DL (NASA).

## Setup

Same conventions as the block-split E6: delta = 0.01, 20 probe draws per run, back ends
`int8-pc`, `w4a8`, `espdl-s3`, methods CODA (union), CODA-conv, MeanShift, Affine.
excess = device FAR - host FAR on normal test windows. Tables below are for alpha = 0.05.

| setting | runs | m | host FAR (alpha 0.05) | cache check |
|---|---|---|---|---|
| SMD, time split (drift) | 28 machines x 5 seeds = 140 | 500 | 37.1 % | 140 / 140 equal to `results/scores_time` |
| SMAP, blocks, telemetry score | 48 entities x 5 seeds = 240 | 100 | 8.9 % (median 4.3 %) | 240 / 240 equal to `results/scores_smap_blocks_tel` |
| MSL, blocks, telemetry score | 18 entities x 5 seeds = 90 | 100 | 16.3 % (median 6.9 %) | 90 / 90 equal to `results/scores_msl_blocks_tel` |

"Cache check" = the retrained host model gives bit-identical scores to the cache for all four
scorers on cal, test, AR(1) and other-machine windows.

Probe pools (2000 windows each for the synthetic ones):

- `cal`: real calibration windows. `held`: real windows of the unused 10 % split (time split: the
  segment between fit and calibration data).
- `var1`: Gaussian VAR(1) fitted on the fit data, as in E6. `ar1`: the cached AR(1) pool
  (phi = 0.9). `dec_gauss`: decoder sampling. `other`, `other_resc`: next machine / entity, raw and
  rescaled to the target mean and std. `unif`: uniform noise.
- `var1_bin` (NASA only): the same VAR(1) draws, but every non-constant command channel is set to
  0 or 1 by thresholding the Gaussian value so that the rate of ones equals the rate in the fit
  data. It needs no extra statistic (for a 0/1 channel the rate of ones is its mean).
- On NASA all synthetic pools are clipped to the per-channel range of the fit data; constant
  channels stay constant.

CIs are 95 % cluster-bootstrap intervals over machines / entities (2000 resamples, seed 0, the
same procedure as `boot_ci` in `make_final.py`).

## 1. SMD, time split (drift), alpha = 0.05, m = 500

Reference: B1 (copied threshold) +0.63 / +40.74 / +8.67 pp (int8-pc / w4a8 / espdl-s3);
B2 recall 0.62 / 0.69 (w4a8 / espdl-s3).

CODA (union):

| probes | excess int8-pc | excess w4a8 | excess espdl-s3 | draws > delta % (int8 / w4a8 / espdl) | runs > delta % (w4a8 / espdl) | recall (w4a8 / espdl) |
|---|---|---|---|---|---|---|
| cal (real, in-domain) | -0.99 | -13.60 | -5.99 | 0.0 / 1.6 / 0.0 | 1.4 / 0.0 | 0.54 / 0.65 |
| held (real, reserve) | -0.58 | -11.43 | -4.70 | 0.7 / 13.2 / 11.1 | 13.6 / 11.4 | 0.57 / 0.66 |
| **var1** | -2.28 | -14.55 | -8.10 | 0.8 / 4.4 / 3.6 | 4.3 / 3.6 | 0.53 / 0.63 |
| ar1 | -2.36 | -5.94 | -3.44 | 0.7 / 25.7 / 15.4 | 26.4 / 15.0 | 0.60 / 0.68 |
| dec_gauss | -2.48 | -15.47 | -8.66 | 0.7 / 4.2 / 3.6 | 4.3 / 3.6 | 0.52 / 0.62 |
| other_resc | -2.65 | -11.18 | -7.64 | 0.0 / 6.8 / 3.0 | 6.4 / 2.9 | 0.55 / 0.64 |
| other | -7.96 | -4.29 | -9.97 | 5.5 / 34.0 / 19.1 | 33.6 / 19.3 | 0.56 / 0.61 |
| unif | +2.73 | -3.13 | +3.30 | 34.8 / 31.7 / 37.1 | 32.1 / 36.4 | 0.51 / 0.57 |

Headline cells (VAR(1), CODA):

| back end | mean excess (95 % CI) | draws > delta (95 % CI) | machines above delta |
|---|---|---|---|
| w4a8 | -14.55 pp [-21.21, -8.58] | 4.4 % [1.0, 9.4] | 1 of 28 (machine-2-8) |
| espdl-s3 | -8.10 pp [-11.98, -4.63] | 3.6 % [0.0, 10.5] | 1 of 28 (machine-2-8) |

Other methods, mean excess in pp (share of draws above delta, %):

| probes | CODA-conv w4a8 | CODA-conv espdl-s3 | MeanShift w4a8 | MeanShift espdl-s3 | Affine w4a8 | Affine espdl-s3 |
|---|---|---|---|---|---|---|
| cal | -6.19 (22) | -0.70 (15) | +9.02 (75) | +1.89 (42) | -8.60 (20) | -1.03 (15) |
| held | -3.87 (35) | +0.15 (33) | +11.60 (74) | +2.46 (44) | -6.42 (19) | -0.58 (26) |
| **var1** | -5.49 (30) | -1.20 (23) | +12.29 (72) | +2.44 (43) | +2.45 (42) | -0.11 (32) |
| ar1 | +4.08 (53) | +1.99 (35) | +13.89 (76) | +4.76 (50) | +25.78 (84) | +5.57 (55) |
| dec_gauss | -6.87 (26) | -1.73 (21) | +11.72 (70) | +2.17 (40) | -28.74 (1) | -15.86 (7) |
| other_resc | -1.91 (37) | -0.25 (25) | +12.98 (72) | +3.05 (39) | +14.78 (71) | +5.34 (52) |
| other | +5.40 (45) | -0.72 (37) | +17.58 (58) | +10.15 (49) | +31.31 (74) | +4.80 (41) |
| unif | +4.36 (39) | +11.75 (50) | +18.37 (56) | +21.88 (62) | +0.66 (38) | -18.52 (15) |

Verdict:

- **Valid on average? Yes.** VAR(1) CODA is negative on all back ends, also at alpha = 0.01
  (-0.9 / -8.0 / -4.4 pp) and at m = 100 (-3.1 / -15.3 / -9.3 pp at alpha = 0.05).
- **Share unsafe vs real probes?** 4.4 % / 3.6 % of draws: more than calibration-window probes
  (1.6 % / 0.0 %), less than real reserve probes (13.2 % / 11.1 %), six and four times less than
  AR(1). At alpha = 0.01: 11.3 % / 8.8 % (cal 4.4 % / 5.0 %, held 21.7 % / 19.8 %, ar1 30.1 % / 22.8 %).
- **Where does it fail?** One machine (2-8), which is also unsafe with real reserve probes.
- Recall cost: 0.53 / 0.63 against 0.54 / 0.65 with real calibration probes.
- CODA-conv with VAR(1) is valid on average only (30 % / 23 % of draws above delta; with real
  probes 22 % / 15 %). MeanShift fails with every source. Affine with VAR(1) fails at W4A8 (+2.5 pp).

## 2. SMAP, alpha = 0.05, m = 100

Reference: B1 +2.76 / +7.84 / +15.11 pp; B2 recall 0.46 / 0.45 (w4a8 / espdl-s3).

CODA (union):

| probes | excess int8-pc | excess w4a8 | excess espdl-s3 | draws > delta % (int8 / w4a8 / espdl) | runs > delta % (w4a8 / espdl) | recall (w4a8 / espdl) | runs |
|---|---|---|---|---|---|---|---|
| cal (real, in-domain) | -0.95 | -1.91 | -3.14 | 4.5 / 4.0 / 4.2 | 2.9 / 2.1 | 0.44 / 0.43 | 240 |
| held (real, reserve) | -0.60 | -1.79 | -2.51 | 0.0 / 3.2 / 4.1 | 3.2 / 4.1 | 0.42 / 0.41 | 220 |
| **var1** | -0.83 | +1.22 | -2.40 | 0.5 / 11.6 / 7.5 | 12.1 / 8.8 | 0.45 / 0.43 | 240 |
| **var1_bin** | -0.86 | -2.47 | -2.59 | 0.0 / 1.5 / 6.6 | 0.4 / 7.5 | 0.44 / 0.43 | 240 |
| ar1 | -0.91 | -0.21 | -2.28 | 0.5 / 9.5 / 8.2 | 10.4 / 8.8 | 0.44 / 0.43 | 240 |
| dec_gauss | -0.64 | +4.08 | -0.80 | 1.1 / 25.2 / 13.0 | 25.8 / 13.3 | 0.47 / 0.45 | 240 |
| other_resc | -0.68 | -2.01 | -2.75 | 0.2 / 4.4 / 3.6 | 3.8 / 3.3 | 0.44 / 0.42 | 240 |
| other | -1.45 | -1.77 | +3.55 | 2.1 / 5.6 / 11.7 | 5.8 / 11.7 | 0.41 / 0.44 | 240 |
| unif | +15.29 | +10.94 | +46.52 | 28.1 / 20.5 / 58.5 | 20.8 / 59.2 | 0.42 / 0.63 | 240 |

Headline cells (CODA):

| probes | back end | mean excess (95 % CI) | draws > delta (95 % CI) | entities above delta |
|---|---|---|---|---|
| var1 | w4a8 | +1.22 pp [-0.77, +3.66] | 11.6 % [7.0, 16.3] | 10 of 48 |
| var1 | espdl-s3 | -2.40 pp [-3.86, -0.91] | 7.5 % [3.0, 12.7] | 6 of 48 |
| var1_bin | w4a8 | -2.47 pp [-3.17, -1.83] | 1.5 % [0.6, 2.7] | 0 of 48 |
| var1_bin | espdl-s3 | -2.59 pp [-4.23, -0.84] | 6.6 % [2.1, 11.6] | 6 of 48 |

Other methods, mean excess in pp (share of draws above delta, %):

| probes | CODA-conv w4a8 | CODA-conv espdl-s3 | MeanShift w4a8 | MeanShift espdl-s3 | Affine w4a8 | Affine espdl-s3 |
|---|---|---|---|---|---|---|
| cal | -0.39 (13) | -2.52 (7) | +0.78 (22) | -0.91 (18) | +2.02 (16) | -0.05 (18) |
| held | -0.23 (11) | -1.67 (7) | +1.72 (23) | +0.47 (16) | +2.42 (11) | +1.16 (16) |
| **var1** | +4.94 (28) | +0.82 (13) | +7.36 (36) | +3.70 (18) | +5.99 (31) | +2.84 (18) |
| **var1_bin** | +0.33 (20) | +0.83 (13) | +4.91 (33) | +4.39 (19) | +3.77 (24) | +2.14 (18) |
| ar1 | +4.67 (28) | +0.41 (13) | +7.76 (36) | +3.73 (17) | +6.89 (33) | +3.15 (18) |
| dec_gauss | +5.50 (31) | +1.30 (14) | +6.71 (35) | +4.40 (19) | +6.99 (42) | +0.37 (20) |
| other_resc | -0.12 (17) | -0.39 (11) | +5.12 (33) | +3.05 (22) | +4.59 (21) | +1.07 (16) |
| other | +0.18 (12) | +5.85 (17) | +6.52 (25) | +18.30 (39) | +11.07 (28) | +6.21 (22) |
| unif | +15.28 (32) | +51.30 (66) | +20.90 (38) | +53.81 (70) | +21.79 (40) | +42.50 (57) |

Verdict:

- **Plain VAR(1): not valid at W4A8** (+1.22 pp; +1.97 pp at alpha = 0.01). The CI includes values
  below delta, but 10 of 48 entities are above delta and four are far above (R-1 +33, D-8 +31,
  G-4 +20, B-1 +20 pp). The median entity is fine (-0.65 pp). INT8 and ESP-DL means are negative.
- **Binarized VAR(1): valid on average on all back ends** (worst mean over all alpha and back
  ends -0.39 pp). At W4A8 it is safer than real probes (1.5 % vs 4.0 % of draws). On ESP-DL it
  is weaker than real probes (6.6 % vs 4.2 % of draws; 6 entities above delta, worst G-7 +18 pp,
  then E-1, E-5, E-10 with +6 to +9 pp).
- AR(1) is valid on average (worst +0.84 pp) but has 8-10 % of draws above delta.
- Rescaled other-entity windows work as well as real probes here (-2.0 / -2.8 pp, 4.4 % / 3.6 %).
- CODA-conv: with `var1_bin` +0.3 / +0.8 pp on average, but 20 % / 13 % of draws above delta and a
  wide CI on ESP-DL (up to +4.0 pp). Not a safe choice on SMAP. Affine and MeanShift fail.

## 3. MSL, alpha = 0.05, m = 100

Reference: B1 +1.51 / +6.41 / +7.12 pp; B2 recall 0.58 / 0.58 (w4a8 / espdl-s3).

CODA (union):

| probes | excess int8-pc | excess w4a8 | excess espdl-s3 | draws > delta % (int8 / w4a8 / espdl) | runs > delta % (w4a8 / espdl) | recall (w4a8 / espdl) | runs |
|---|---|---|---|---|---|---|---|
| cal (real, in-domain) | -1.24 | -2.01 | -2.18 | 3.8 / 5.7 / 5.5 | 3.3 / 4.4 | 0.57 / 0.57 | 90 |
| held (real, reserve) | -0.87 | -1.56 | -2.06 | 0.3 / 12.9 / 7.7 | 11.4 / 8.6 | 0.71 / 0.71 | 35 |
| **var1** | +0.64 | -1.45 | -2.63 | 3.3 / 4.5 / 2.4 | 4.4 / 2.2 | 0.57 / 0.56 | 90 |
| **var1_bin** | -0.06 | -1.87 | -5.07 | 2.3 / 2.4 / 0.2 | 3.3 / 0.0 | 0.57 / 0.56 | 90 |
| ar1 | +0.66 | -2.13 | -4.47 | 3.3 / 2.3 / 1.4 | 3.3 / 1.1 | 0.56 / 0.56 | 90 |
| dec_gauss | +1.00 | +1.99 | -3.93 | 3.6 / 17.3 / 0.3 | 17.8 / 0.0 | 0.58 / 0.57 | 90 |
| other_resc | +0.34 | -1.15 | -3.92 | 2.7 / 8.1 / 2.4 | 7.8 / 2.2 | 0.57 / 0.57 | 90 |
| other | -1.79 | -1.79 | +1.77 | 1.3 / 7.7 / 7.8 | 7.8 / 7.8 | 0.57 / 0.57 | 90 |
| unif | +31.86 | +31.83 | +36.28 | 50.1 / 48.9 / 56.4 | 51.1 / 57.8 | 0.64 / 0.66 | 90 |

(`held` exists with more than 100 windows for 7 of 18 entities only; its recall is not comparable.)

Headline cells (CODA):

| probes | back end | mean excess (95 % CI) | draws > delta (95 % CI) | entities above delta |
|---|---|---|---|---|
| var1 | w4a8 | -1.45 pp [-2.70, -0.31] | 4.5 % [0.0, 10.1] | 2 of 18 |
| var1 | espdl-s3 | -2.63 pp [-7.39, +1.91] | 2.4 % [0.0, 5.8] | 2 of 18 |
| var1_bin | w4a8 | -1.87 pp [-3.15, -0.79] | 2.4 % [0.0, 6.2] | 1 of 18 |
| var1_bin | espdl-s3 | -5.07 pp [-9.05, -2.35] | 0.2 % [0.0, 0.7] | 0 of 18 |

Other methods, mean excess in pp (share of draws above delta, %):

| probes | CODA-conv w4a8 | CODA-conv espdl-s3 | MeanShift w4a8 | MeanShift espdl-s3 | Affine w4a8 | Affine espdl-s3 |
|---|---|---|---|---|---|---|
| cal | -1.15 (12) | -1.20 (9) | +0.21 (21) | +2.20 (24) | +1.04 (22) | +0.80 (21) |
| held | -0.22 (26) | -0.66 (14) | +2.49 (32) | +4.30 (29) | +2.13 (31) | +3.63 (30) |
| **var1** | -0.01 (9) | +0.66 (11) | +1.99 (17) | +5.31 (27) | +1.59 (16) | +6.12 (25) |
| **var1_bin** | -0.66 (9) | -3.02 (2) | +1.13 (22) | +1.38 (16) | +1.41 (21) | +1.50 (19) |
| ar1 | -0.65 (7) | -1.11 (8) | +2.96 (22) | +8.68 (32) | +1.61 (19) | +10.96 (36) |
| dec_gauss | +2.63 (19) | -1.90 (5) | +4.08 (23) | -0.31 (12) | +1.97 (22) | -4.60 (9) |
| other_resc | +0.55 (11) | -2.92 (7) | +2.15 (17) | +0.02 (12) | +1.10 (15) | -0.69 (14) |
| other | -0.26 (15) | +3.50 (12) | +3.96 (24) | +7.74 (24) | +3.56 (26) | +7.79 (25) |
| unif | +39.20 (62) | +41.06 (67) | +42.94 (72) | +45.93 (76) | +32.43 (57) | +33.48 (60) |

Verdict:

- **Plain VAR(1): valid on average** (all means at or below delta; worst +0.64 pp at INT8), with
  2-5 % of draws above delta, the level of real probes (4-6 %). The margin is thin: the INT8
  mean comes from one entity (D-14, +25 pp) and the ESP-DL CI reaches +1.9 pp because of two
  entities (P-10, P-14, +17 pp each).
- **Binarized VAR(1): valid on all back ends** (worst mean -0.06 pp), 0.2-2.4 % of draws above
  delta, and it removes the two ESP-DL outliers.
- AR(1) behaves like VAR(1) here (worst +0.66 pp). Decoder sampling fails at W4A8 (+2.0 pp, 17 %).

## Caveats

- **NASA pools are small.** Each run has 195-455 normal test windows (one window = 0.2-0.5 pp of
  FAR) and 130-260 calibration windows. In the in-domain (`cal`) row only 30-95 windows are left
  for the host threshold after removing 100 probes, so that row is a weak reference.
- **NASA host FAR is far above alpha** (mean 8.9 % SMAP, 16.3 % MSL; some runs above 50 %).
  Only the relative criterion (excess over the host) is tested there.
- **alpha = 0.01 on NASA is not usable** for `cal` probes and for CODA-conv (thresholds are
  infinite with so few windows). CODA with synthetic probes is still finite there:
  VAR(1) worst +1.97 pp (SMAP W4A8), `var1_bin` worst -0.39 pp.
- **Few real channels on NASA.** One telemetry channel plus binary command channels, many of
  them constant (non-constant channels: median 17 of 25 on SMAP, 12 of 55 on MSL; one SMAP
  entity has only the telemetry channel). The score uses the telemetry channel only.
- **`var1_bin` is a new generator.** It was defined before the NASA results were analyzed (every
  file contains it from the first run) and it was not tuned, but it was tested on SMAP and MSL
  only, not on SMD. The probes show which channels are binary, in addition to the VAR(1)
  statistics.
- **Drift result is an empirical margin**, as for real probes: the host FAR is 37 % and CODA's
  threshold removes many host alarms. No theorem covers synthetic probes.
- VAR(1) under drift is fitted on the oldest data (fit split) and still works; this was tested
  on SMD only, with one detector and delta = 0.01.
- Probes are re-drawn here, so the `cal` and `ar1` rows differ slightly from the paper's drift
  numbers (e.g. AR(1) draws above delta 25.7 % here, 25 % in the paper; CODA W4A8 -13.60 vs -13.7 pp).
- The Frechet diagnostic of E6 was not computed for these settings.
- ESP-DL scores are from the esp-ppq simulator in batch mode.

## Paper-ready sentences

(a) Drift subsection. Replace the last sentence of the paragraph "Are the assumptions of
Theorem 2 met?" ("The margin depends on the probes: with AR(1) probes under drift ... and VAR(1)
probes were not run under drift.") by:

> The margin depends on the probes. With VAR(1) probes under drift, the mean excess of CODA is
> -14.6 pp at W4A8 (CI [-21.2, -8.6]) and -8.1 pp on ESP-DL (CI [-12.0, -4.6]), and 4.4% and 3.6%
> of draws are above delta, against 1.6% and 0.0% with in-domain probes and 13.2% and 11.1% with
> reserve-pool probes. With AR(1) probes, 25% (W4A8) and 15% (ESP-DL) of draws are above delta.

(Keep the existing macros `\nDriftArFour`, `\nDriftArEsp` for the AR(1) numbers.)

(b) Subsection "Synthetic and Other-Machine Probes". Replace the last sentence ("All of this is
for SMD, the block split, and the convolutional detector.") by:

> These results are for SMD, the block split, and the convolutional detector. On SMAP and MSL
> (m = 100), where most channels are binary commands, Gaussian VAR(1) probes remain valid on
> average on MSL (at most +0.6 pp) but not on SMAP at W4A8 (+1.2 pp, CI [-0.8, +3.7]; 11.6% of
> draws above delta against 4.0% with in-domain probes). Thresholding the command channels of
> the VAR(1) draws to their training rate of ones restores the control: the mean excess of CODA
> is negative on every back end of both datasets (SMAP at W4A8: -2.5 pp, CI [-3.2, -1.8], 1.5% of
> draws above delta), although on SMAP with ESP-DL 6.6% of draws stay above delta (4.2% with
> in-domain probes). Decoder sampling fails at W4A8 on both datasets (+4.1 and +2.0 pp).

(c) "Which fix to use". Replace "Under drift only the relative bound applies; with in-domain
probes CODA kept single draws within delta, and synthetic probes are untested (VAR(1)) or weaker
(AR(1)) there." by:

> Under drift only the relative bound applies; CODA kept at least 98.5% of draws within delta
> with in-domain probes and at least 95.6% with VAR(1) probes, whereas AR(1) probes left up to
> 25% of draws above delta.

In the same paragraph, "VAR(1) probes with CODA were valid on average on SMD" can become
"VAR(1) probes with CODA were valid on average on SMD and MSL, and on SMAP once binary channels
were binarized".

(d) Limitations. Replace "the validity of VAR(1) probes is an empirical average over 140 runs on
one dataset" by:

> the validity of VAR(1) probes is an empirical average over runs on three datasets, and on SMAP
> it required binarized command channels

## Slices for `experiments/make_final.py`

All from `e6_methods.csv` (columns: run, variant, alpha, pool, m, method, host_far, excess, xviol,
recall). Common filter: `method == "CODA"`, `alpha == 0.05`. Mean excess = `100 * excess.mean()`,
draws above delta = `100 * xviol.mean()`, CI = `boot_ci(run, 100 * excess)`. This is the existing
`s6()` pattern; in `extract()` add three tables with the columns of `t["e6"]`
(run, variant, pool, method, excess, xviol, recall).

| number | file | filter (besides the common one) | value |
|---|---|---|---|
| drift VAR(1) excess W4A8, CI | `results/probes_extra_time/e6_methods.csv` | m 500, pool var1, variant w4a8 | -14.55, [-21.21, -8.58] |
| drift VAR(1) excess ESP-DL, CI | same | m 500, pool var1, variant espdl-s3 | -8.10, [-11.98, -4.63] |
| drift VAR(1) draws above delta | same | m 500, pool var1, w4a8 / espdl-s3, column xviol | 4.4 / 3.6 |
| drift VAR(1) draws within delta, min over 3 back ends | same | m 500, pool var1, `100 - max xviol` over int8-pc, w4a8, espdl-s3 | 95.6 |
| drift in-domain draws above delta | same | m 500, pool cal, w4a8 / espdl-s3, xviol | 1.6 / 0.0 |
| drift reserve draws above delta | same | m 500, pool held, w4a8 / espdl-s3, xviol | 13.2 / 11.1 |
| MSL VAR(1) worst mean excess | `results/probes_extra_nasa/msl/e6_methods.csv` | m 100, pool var1, max over the 3 variants | +0.64 |
| SMAP VAR(1) excess W4A8, CI | `results/probes_extra_nasa/smap/e6_methods.csv` | m 100, pool var1, variant w4a8 | +1.22, [-0.77, +3.66] |
| SMAP VAR(1) / in-domain draws above delta W4A8 | same | m 100, pool var1 / cal, variant w4a8, xviol | 11.6 / 4.0 |
| SMAP binarized excess W4A8, CI, draws | same | m 100, pool var1_bin, variant w4a8 | -2.47, [-3.17, -1.83], 1.5 |
| SMAP binarized / in-domain draws above delta ESP-DL | same | m 100, pool var1_bin / cal, variant espdl-s3, xviol | 6.6 / 4.2 |
| binarized worst mean excess, both datasets | smap and msl files | m 100, pool var1_bin, max over 3 variants x 2 files (assert < 0) | -0.06 |
| decoder sampling excess W4A8 | smap / msl files | m 100, pool dec_gauss, variant w4a8 | +4.08 / +1.99 |

Suggested assertions: all three `e6_cache_match.csv` files have `all_match == True` in every row;
run counts 140 / 240 / 90.

## Files and how to reproduce

```
python experiments/e6_probe_sources.py gen --protocol time --seeds 0 1 2 3 4 --worker i --workers 2
python experiments/e6_probe_sources.py gen --dataset smap --score telemetry --seeds 0 1 2 3 4
python experiments/e6_probe_sources.py gen --dataset msl  --score telemetry --seeds 0 1 2 3 4
python experiments/e6_probe_sources.py analyze <same options>      # e6_methods.csv, e6_dist.csv, e6_cache_match.csv
python experiments/e6_probe_sources.py tables  <same options>      # e6_tables.md
```

`gen` skips runs whose file exists (files are written atomically), so it can be restarted.
Without the new options the script runs the original block-split study unchanged.

- `results/probes_extra_time/` (140 runs), `results/probes_extra_nasa/smap/` (240 runs),
  `results/probes_extra_nasa/msl/` (90 runs): one `.npz` per run, the three CSVs, `e6_tables.md`.
- Logs: `results/probes_extra_time/logs/`, `results/probes_extra_nasa/logs/`.

AI use: this study (code, runs, text) was produced with an AI assistant (Claude); numbers are
computed from the script outputs listed above.
