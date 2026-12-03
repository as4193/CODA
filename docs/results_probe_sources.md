# E6: which probe windows can CODA use?

Dec 3, 2026. Script: `experiments/e6_probe_sources.py` (+ `experiments/probe_generators.py`).
All numbers below are copied from `results/probes_extra/e6_tables.md` (140 runs).

## Short answers

1. **Which generators keep CODA valid?** 16 of 22 (mean excess <= delta on all back ends). The
   clean ones copy the *cross-channel* structure of the data: VAR(1) (`var1`), decoder sampling
   (`dec_gauss`), and phase / block-shuffle surrogates of real windows. With them CODA behaves as
   with real probes: mean excess below zero on every back end and only 1-5 % of runs above delta
   (real probes: 1-5 %).
2. **The current AR(1) generator is valid on average but shaky**: about 11 % of runs end above
   delta on W4A8 and ESP-DL. Replace it by `var1` (3.6 % / 2.1 %).
3. **What fails?** Uniform noise, white noise (`iid`), raw other-machine windows, model
   reconstructions of noise or of other-machine data, and AR(1) noise tuned to have the right
   host scores (`match_ar1`). So "right host scores" is not enough.
4. **Least conservative while valid?** All valid generators cost about the same recall as real
   probes (the cost comes from the union bound, not from the generator). `var1` is within 1 pp
   (W4A8) and 3 pp (ESP-DL) of real calibration probes.
5. **Do the tighter methods become valid?** CODA-conv: yes, with `var1`, `chol_ar`, `dec_gauss` and
   three surrogates (worst mean excess +0.5 to +0.8 pp, recall = per-device recalibration).
   Affine and MeanShift: no (they fail in some settings even with real probes).
6. **A host-side check?** Comparing host scores of probes and real windows does not work (AUROC
   0.4-0.6). What works best is a Frechet distance between the bottleneck activations of probes
   and of real windows (AUROC 0.7; all generators with a small distance are valid).

## Setup

- 28 SMD machines x seeds 0-4 = 140 runs, blocks protocol. Host models are retrained exactly as
  in `cache_scores.py`; 139 of 140 runs reproduce `results/scores_blocks` bit for bit on all four
  scorers (the exception is machine-1-1_seed0, whose cache file was made with another thread
  count; this study uses its own self-consistent scores for that run).
- Back ends: TFLite `int8-pc`, 4-bit weights `w4a8`, ESP-DL simulator `espdl-s3` (all runs, batch
  simulation as in the cache).
- 2000 probe windows per generator. Analysis as in `e4_methods.py`: alpha in {0.01, 0.05, 0.1},
  delta = 0.01, m in {100, 500}, 20 probe draws per run.
- excess = device FAR - host FAR on held-out normal windows, mean over runs, in pp.
  **valid** = mean excess <= 1 pp in all 18 settings (3 back ends x 3 alpha x 2 m).
  "unsafe runs" = share of runs whose excess (mean over 20 draws) is above delta.

## Generators and what leaves the host

All probes are generated on the host and clipped to [0, 1]. F = 38 channels.

| pool | how it is built | private information used | privacy statement |
|---|---|---|---|
| `cal`, `held` | real calibration windows / real windows of the unused 10 % split | raw windows | none: reference only |
| `unif` | uniform noise in [0, 1] | nothing | reveals nothing |
| `iid` | white Gaussian noise | per-channel mean, std | 2F numbers |
| `ar1` (current) | AR(1), phi = 0.9 | per-channel mean, std | 2F numbers |
| `ar1_acf` | AR(1), phi per channel | mean, std, lag-1 autocorrelation | 3F numbers |
| `ar1_sweep` | AR(1), random amplitude and phi per window | mean, std | 2F numbers |
| `chol_ar` | correlated innovations + per-channel AR(1) | mean, std, lag-1 autocorrelation, channel correlation matrix | second-order statistics only |
| `var1` | Gaussian VAR(1) fitted on the fit data | mean, std, channel correlation, VAR matrix, innovation covariance | second-order statistics only (lag 0 and lag 1; at most 2F + 3F^2 numbers), no window |
| `var1_sweep` | `var1` with random amplitude per window | as `var1` | as `var1` |
| `match_ar1`, `match_var1` | AR(1) / VAR(1) noise; amplitude tuned on the host until the host score follows the real host-score distribution | as `ar1` / `var1`, plus host scores of real windows (used on the host only) | statistics + weak leak of the host-score quantiles |
| `ae_unif`, `ae_ar1`, `ae_var1` | host autoencoder output for a noise pool | what the noise pool uses; the model itself | same as the noise pool (the model is on the device anyway) |
| `ae_other` | autoencoder output for other-machine windows | none (public data + model) | reveals nothing beyond the model |
| `dec_gauss` | sample bottleneck activations from a Gaussian fitted on fit data, decode | mean and covariance of the 128 bottleneck activations | statistics of model activations only, no window |
| `phase`, `phase_ind` | real windows with random Fourier phases (shared / per channel) | raw windows | weak: keeps each window's mean and spectrum |
| `blockshuf` | real windows, 8-step segments shuffled | raw windows | none in practice: real segments are released |
| `chanboot` | each channel from a different real window | raw windows | none in practice: real single-channel traces are released |
| `mixup` | weighted average of two real windows | raw windows | weak |
| `other` | raw windows of the next SMD machine | nothing | reveals nothing, but needs public data |
| `other_resc` | `other`, rescaled per channel to the target mean, std | mean, std | 2F numbers |

"Statistics only" is not a formal privacy guarantee (no differential privacy was applied).

## Result 1: CODA (union bound), alpha = 0.05, m = 500

Mean excess in pp per back end; "worst" = largest mean excess over all 18 settings.
Reference: copying the host threshold gives +0.10 / +41.55 / +3.33 pp (int8-pc / w4a8 / espdl-s3);
per-device recalibration (B2) reaches recall 0.68 / 0.70 (w4a8 / espdl-s3).

| pool | int8-pc | w4a8 | espdl-s3 | worst | unsafe runs % (w4a8 / espdl) | recall (w4a8 / espdl) | valid |
|---|---|---|---|---|---|---|---|
| cal | -0.33 | -2.88 | -1.45 | -0.07 | 2.1 / 1.4 | 0.61 / 0.66 | yes |
| held | -0.28 | -2.74 | -1.19 | -0.08 | 5.0 / 2.9 | 0.62 / 0.68 | yes |
| unif | +21.78 | +19.72 | +23.78 | +23.78 | 35.7 / 34.3 | 0.53 / 0.56 | NO |
| iid | -0.38 | +1.52 | +1.25 | +1.52 | 31.4 / 17.9 | 0.70 / 0.71 | NO |
| ar1 | -0.57 | -2.22 | -0.37 | +0.11 | 10.7 / 11.4 | 0.64 / 0.70 | yes |
| ar1_acf | -0.72 | -2.98 | -0.94 | -0.09 | 7.1 / 7.1 | 0.60 / 0.68 | yes |
| ar1_sweep | -0.56 | -2.00 | -0.36 | +0.13 | 11.4 / 10.7 | 0.65 / 0.70 | yes |
| chol_ar | -0.57 | -2.72 | -1.53 | -0.12 | 7.1 / 2.1 | 0.62 / 0.63 | yes |
| **var1** | -0.45 | -2.97 | -1.62 | -0.10 | 3.6 / 2.1 | 0.60 / 0.63 | yes |
| var1_sweep | -1.41 | -3.67 | -2.94 | -0.34 | 1.4 / 0.0 | 0.53 / 0.52 | yes |
| match_ar1 | -0.26 | +1.84 | +1.16 | +2.29 | 33.6 / 18.6 | 0.70 / 0.71 | NO |
| match_var1 | -0.59 | -2.69 | -1.88 | -0.12 | 7.9 / 2.9 | 0.61 / 0.62 | yes |
| ae_unif | -2.30 | -1.05 | -3.07 | -0.59 | 9.3 / 2.1 | 0.45 / 0.43 | yes |
| ae_ar1 | -0.17 | +0.87 | +0.41 | +1.00 | 35.7 / 14.3 | 0.70 / 0.71 | NO (+1.005) |
| ae_var1 | -0.32 | -2.67 | -1.46 | -0.06 | 5.0 / 2.9 | 0.62 / 0.64 | yes |
| ae_other | -0.71 | +7.84 | +0.08 | +8.64 | 40.7 / 14.3 | 0.66 / 0.65 | NO |
| **dec_gauss** | -0.48 | -2.94 | -1.78 | -0.10 | 4.3 / 1.4 | 0.60 / 0.62 | yes |
| phase | -0.30 | -2.71 | -1.12 | -0.09 | 4.3 / 3.6 | 0.62 / 0.68 | yes |
| phase_ind | -0.29 | -2.66 | -1.00 | -0.09 | 6.4 / 3.6 | 0.62 / 0.68 | yes |
| blockshuf | -0.32 | -2.74 | -1.18 | -0.10 | 5.0 / 2.9 | 0.62 / 0.68 | yes |
| chanboot | -0.80 | -3.61 | -1.14 | -0.18 | 2.1 / 6.4 | 0.57 / 0.68 | yes |
| mixup | -0.23 | -2.23 | -0.85 | -0.07 | 7.9 / 6.4 | 0.63 / 0.69 | yes |
| other | -1.43 | +11.48 | -0.44 | +11.58 | 30.0 / 15.7 | 0.62 / 0.63 | NO |
| other_resc | -0.71 | -2.94 | -1.54 | -0.21 | 5.7 / 4.3 | 0.60 / 0.64 | yes |

Reading: `ar1` matches E4 (w4a8 -2.2 pp), but one run in nine is unsafe. `var1` and `dec_gauss`
have the same excess, the same share of unsafe runs and almost the same recall as real probes.
`var1_sweep` is the safest (0-1.4 % unsafe runs) but loses 7-11 pp recall against `var1`. Rescaling other-machine
windows to the target mean and std repairs them (+11.6 -> -0.2 pp worst).
The same picture holds at alpha = 0.01 and at m = 100 (full tables in `e6_tables.md`).

## Result 2: tighter methods

Worst mean excess (pp) over all 18 settings; CODA-conv detail at alpha = 0.05, m = 500, w4a8.

| pool | CODA-conv worst | CODA-conv w4a8 excess / recall | Affine worst | MeanShift worst |
|---|---|---|---|---|
| cal | +0.56 | +0.25 / 0.69 | +2.22 | +8.91 |
| held | +0.62 | +0.52 / 0.70 | +1.21 | +9.49 |
| ar1 | +3.22 | +2.05 / 0.72 | +29.29 | +12.94 |
| ar1_acf | +1.25 | +0.19 / 0.69 | +26.05 | +12.67 |
| chol_ar | +0.58 | +0.50 / 0.71 | +13.77 | +10.40 |
| **var1** | +0.55 | +0.30 / 0.70 | +4.53 | +10.49 |
| var1_sweep | -0.29 | -0.82 / 0.68 | +9.47 | +9.63 |
| match_var1 | +1.69 | +1.13 / 0.71 | +2.19 | +11.10 |
| ae_var1 | +1.66 | +1.03 / 0.70 | -0.17 | +10.58 |
| **dec_gauss** | +0.48 | +0.33 / 0.69 | -0.03 | +9.97 |
| phase | +0.63 | +0.49 / 0.70 | +2.13 | +9.41 |
| phase_ind | +0.77 | +0.61 / 0.70 | +10.11 | +9.68 |
| blockshuf | +0.63 | +0.53 / 0.70 | +6.38 | +9.65 |
| chanboot | +1.34 | -0.57 / 0.67 | +21.33 | +12.49 |
| mixup | +2.64 | +1.69 / 0.71 | +0.41 | +10.72 |
| other_resc | +1.44 | +0.95 / 0.69 | +16.53 | +12.38 |

(Pools not shown fail for every method: unif, iid, ar1_sweep, match_ar1, ae_unif, ae_ar1, ae_other, other.)

- **CODA-conv is valid with `var1`, `chol_ar`, `var1_sweep`, `dec_gauss`, `phase`, `phase_ind`,
  `blockshuf`** (as with real probes), and its recall equals per-device recalibration (0.70 vs
  0.68 at w4a8). It is valid on average only: 31 % of draws are above delta at w4a8, the same as
  per-device recalibration itself (29 %). At alpha = 0.01 with m = 100 it returns no finite
  threshold (it needs more probes there).
- **Affine**: below +1 pp only with `mixup` (built from real windows) and with three model-based
  pools where it is far too conservative (w4a8 recall 0.20-0.37). It exceeds +1 pp in some
  setting even with real probes (+2.2 pp).
- **MeanShift**: never valid, not even with real probes (+8.9 pp).

## Result 3: how close are the probes to real windows?

Medians over runs. KS shift = KS distance between probe shifts and calibration-window shifts.
q99 ratio = 99th percentile of probe shifts / that of calibration shifts (>= 1 is the safe side).
Host score ratio = median probe host score / median calibration host score.
Frechet distance = distance between Gaussians fitted to the bottleneck activations of probes and
of calibration windows, divided by the total variance of the latter (host only, FP32 model only).

| pool | KS shift w4a8 | KS shift espdl-s3 | q99 ratio w4a8 | q99 ratio espdl-s3 | KS host score | host score ratio | Frechet distance |
|---|---|---|---|---|---|---|---|
| cal | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 |
| held | 0.18 | 0.14 | 0.98 | 0.98 | 0.18 | 0.99 | 0.17 |
| unif | 0.96 | 0.99 | 1.19 | 1.11 | 1.00 | 385.55 | 8.84 |
| iid | 0.35 | 0.32 | 0.69 | 0.62 | 1.00 | 8.46 | 0.85 |
| ar1 | 0.24 | 0.33 | 0.97 | 1.02 | 0.99 | 6.63 | 0.61 |
| ar1_acf | 0.23 | 0.35 | 1.17 | 1.39 | 0.97 | 5.89 | 0.41 |
| ar1_sweep | 0.30 | 0.28 | 0.93 | 0.88 | 0.71 | 7.73 | 0.70 |
| chol_ar | 0.18 | 0.20 | 1.06 | 1.25 | 0.69 | 1.78 | 0.18 |
| var1 | 0.16 | 0.18 | 1.05 | 1.14 | 0.45 | 1.24 | 0.12 |
| var1_sweep | 0.20 | 0.20 | 1.29 | 3.05 | 0.34 | 1.25 | 0.12 |
| match_ar1 | 0.39 | 0.25 | 0.66 | 0.62 | 0.18 | 0.99 | 0.78 |
| match_var1 | 0.18 | 0.19 | 1.06 | 1.23 | 0.18 | 0.99 | 0.14 |
| ae_unif | 0.96 | 0.97 | 1.37 | 6.03 | 0.92 | 3.35 | 6.97 |
| ae_ar1 | 0.38 | 0.28 | 0.67 | 0.51 | 1.00 | 0.16 | 0.59 |
| ae_var1 | 0.18 | 0.21 | 0.98 | 0.95 | 1.00 | 0.06 | 0.13 |
| ae_other | 0.60 | 0.57 | 0.64 | 0.68 | 0.88 | 0.52 | 2.12 |
| dec_gauss | 0.17 | 0.20 | 1.02 | 1.21 | 0.98 | 0.09 | 0.08 |
| phase | 0.19 | 0.16 | 0.99 | 0.95 | 0.21 | 1.00 | 0.18 |
| phase_ind | 0.19 | 0.16 | 0.98 | 0.92 | 0.28 | 1.27 | 0.20 |
| blockshuf | 0.19 | 0.15 | 0.99 | 0.98 | 0.22 | 1.12 | 0.20 |
| chanboot | 0.26 | 0.35 | 1.30 | 1.49 | 0.96 | 5.63 | 0.39 |
| mixup | 0.21 | 0.17 | 0.92 | 0.87 | 0.38 | 0.71 | 0.18 |
| other | 0.63 | 0.74 | 0.99 | 1.40 | 1.00 | 32.90 | 2.76 |
| other_resc | 0.22 | 0.26 | 1.07 | 1.22 | 0.63 | 2.00 | 0.26 |

- The shift distribution of `var1` and `dec_gauss` is as close to the calibration one (KS 0.16-0.20)
  as that of real held-out windows (0.14-0.18), with a slightly larger q99 (safe side).
- Host scores tell little: `match_ar1` has exactly the real host-score distribution and fails;
  `dec_gauss` and `ae_var1` have host scores 11-17 times too small and work.
- The Frechet distance orders the pools well: every pool at or below 0.26 is valid for CODA
  (11 pools; real-vs-real level is 0.17); of the 9 pools at or above 0.59, 6 fail.

## Diagnostics: can the host tell when a probe pool is unsafe?

Unit = one (run, synthetic pool); "unsafe" = CODA excess above delta (alpha = 0.05, m = 500).
AUROC 0.5 = useless, 1 = perfect.

| diagnostic | needs | AUROC w4a8 | AUROC espdl-s3 |
|---|---|---|---|
| probe host scores lower than calibration host scores | host | 0.45 | 0.40 |
| KS distance between host-score distributions | host | 0.64 | 0.62 |
| abs Kendall tau between host score and shift on the probes | host + device probe scores | 0.55 | 0.58 |
| probe q99 vs q99 after matching probes to calibration host scores | host + device probe scores | 0.58 | 0.59 |
| q99 ratio under a host-simulated TFLite INT8 model | host | 0.60 | 0.62 |
| q99 ratio under the two other back ends | host simulators | 0.66 | 0.67 |
| **Frechet distance of bottleneck activations** | host, FP32 model only | **0.72** | **0.71** |
| q99 ratio on the device itself (oracle) | private data on the device | 0.89 | 0.89 |

Rule "use a pool only if its Frechet distance is <= 0.5": accepts 56 % of (run, pool) cases;
unsafe among accepted 5.7 % (w4a8) / 3.8 % (espdl-s3), i.e. the level of real held-out probes
(5.0 % / 2.9 %); unsafe among rejected 24.5 % / 14.4 %. A relative version (distance <= 2 x the
real-vs-real distance of the same run) gives 6.6 % / 3.5 % vs 21.9 % / 13.7 %. Across the 22
synthetic pools the median distance and the share of unsafe runs have Spearman correlation 0.78.
The threshold 0.5 was chosen after looking at these results.

So: no check predicts single unsafe runs reliably, but the Frechet distance is a usable screen
for a *generator*: if synthetic probes sit as close to real windows in the model's bottleneck as
real windows do to each other, CODA behaves as with real probes.

## What the paper should recommend

1. **Default: VAR(1) probes + CODA (union bound).** Only second-order statistics leave the host
   (no window), validity and stability equal real probes, recall within 1-3 pp of real probes.
2. **Alternative: decoder sampling (`dec_gauss`)** when only statistics of model activations may
   be used. Same validity; recall 1-4 pp below real probes.
3. **For recall equal to per-device recalibration: CODA-conv with VAR(1) or decoder-sampled probes**
   (worst mean excess +0.55 / +0.48 pp). State clearly that this holds on average, without a
   distribution-free guarantee.
4. **Do not use** uniform or white noise, raw public windows of another machine, or model
   reconstructions of noise. Per-channel AR(1) (the generator used so far) is acceptable only for
   the mean claim; it has 2-4 times more unsafe runs than real held-out probes.
5. **Screen any new generator on the host** with the Frechet distance in the bottleneck
   (target: the real-vs-real level).
6. Update the E4 claim: "with synthetic probes only CODA (union) is valid" was true for the crude
   AR(1) generator. With VAR(1) probes CODA-conv is valid too; Affine and MeanShift still are not.
7. Privacy wording: "the device receives synthetic windows drawn from a Gaussian process fitted
   to the mean and the lag-0 / lag-1 covariance of the training data; no recorded window leaves
   the host". Do not call this differential privacy. Surrogates of real windows (phase
   randomization, block shuffling, channel bootstrap, mixup) work equally well but release
   transformed real data, so they should not be advertised as private.

## Limitations

- SMD only, blocks protocol only (no drift), one autoencoder architecture, delta = 0.01 only.
  The time protocol and NASA data were not run.
- "Valid" is an average over 140 runs. The conformal guarantee holds for windows from the
  generator; that it carries over to real windows is an empirical finding, not a theorem.
- Real probes themselves give 1-5 % unsafe runs (calibration / test sampling noise), so
  differences of a few percent between generators are within noise.
- ESP-DL scores come from the esp-ppq simulator in batch mode (not the chip); no real board.
- VAR(1) is Gaussian, while SMD has many values exactly at 0 or 1 (about a third on one machine
  checked); clipping to [0, 1] changes the matched statistics somewhat. It still works.
- Surrogates were built from the unused 10 % split, not from the calibration windows, so that
  they stay independent of the host threshold.
- The Frechet threshold (0.5) was chosen post hoc on the same data; the diagnostic was tested on
  22 hand-made generators, not on an independent set.
- `other` means the next SMD machine only; one public source per target.
- Privacy statements are qualitative; no attack or formal analysis was done.

## Reproduce

```
python experiments/e6_probe_sources.py gen  --seeds 0 1 2 3 4 --worker i --workers 3   # ~2.2 min per run
python experiments/e6_probe_sources.py feat --seeds 0 1 2 3 4 --worker i --workers 3   # activations, ~20 s per run
python experiments/e6_probe_sources.py analyze --workers 3
python experiments/e6_probe_sources.py tables                                           # -> results/probes_extra/e6_tables.md
```

Outputs: `results/probes_extra/<machine>_seed<k>.npz` (scores), `e6_methods.csv`, `e6_dist.csv`,
`e6_cache_match.csv`, `feat/*.csv`, `e6_tables.md` (all tables, 140 runs), `e6_tables_s012.md`
(seeds 0-2 only, 84 runs; same conclusions).

AI use: this study (code, runs, text) was produced with an AI assistant (Claude); numbers are
copied from the script outputs listed above.
