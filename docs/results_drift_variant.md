# E8: CODA+online, a drift-handling variant (Dec 4, 2026)

Script: `experiments/e8_drift.py results/scores_time` -> `results/e8_drift.csv` (38,640 rows = 140 runs x 3 back ends x 92 method/alpha/level rows; `--summary` reprints all tables). Theory: `docs/theory/drift_variant.tex` (+ pdf).

**Setting.** SMD time protocol, 140 runs (28 machines x 5 seeds), back ends int8-pc, w4a8, espdl-s3, alpha in {0.01, 0.05}, delta = 0.01, m = 500 in-domain probes (same 10 probe draws as E4/E5; CODA-based rows are means over the 10 draws). Cached scores only, no training.

## The variant

Device threshold for window t: **t_t = max(tau_d, u_t)**. tau_d is the fixed CODA threshold. u_t is a label-free online threshold computed from the device's own past scores:

- **SQ**: (1 - alpha) quantile of the last W scores (W = 2000 unless noted; 16 kB of RAM).
- **Tracker**: one float, `u <- u * exp(0.005 * (alarm - alpha))` (ACI on the log threshold).
- **Gated SQ**: scores are not added to the buffer while the device is inside an alarm run of length in (R, H] (main setting R = 64, H = 500).
- **Capped SQ**: u_t is clipped at k * tau_d.

## What is guaranteed (proved in drift_variant.tex)

1. **Inheritance.** An alarm needs `s > tau_d` AND `s > u_t`. So the alarms of CODA+online are a subset of CODA's alarms, window by window, for any online component. On every stretch of the stream, FAR <= CODA's FAR, and excess over the host <= CODA's excess. Every CODA bound carries over unchanged: FAR <= alpha + delta under exchangeability; device <= host + delta under the dominance condition (on average, or with probability 1 - gamma with the PAC rank). The script asserts the subset property for every run, draw, and variant; it never failed.
2. **Cap.** tau_d <= t_t <= k * tau_d, so the capped rule also detects everything the static threshold k * tau_d detects. This is the only guarantee on the detection side.
3. **Tracker.** For any score sequence, the overall alarm rate (anomalies included) is at most alpha + (log(b/a)/g + 1)/T, with scores in [a, b]. On SMD the extra term is about 0.04 (median), so this is loose, and it bounds recall by the same budget.

## What is NOT guaranteed

- **Recall.** The detections are the intersection of CODA's and the online rule's. Recall is at most the smaller of the two. There is no lower bound on recall and no bound on missed anomalies: once an anomaly fills the buffer, it looks like the new normal.
- **No absolute alpha under drift.** Online adaptation only removes alarms; "FAR near alpha" under drift is an empirical result. The relative bound itself rests on CODA's dominance condition, which is not met on SMD under drift (finding 21b), so there it is an inherited empirical margin, not a theorem.
- **Gating** has no guarantee of its own. Its worst case is CODA (the floor), so it cannot break point 1.

## Table 1: alpha = 0.05, mean over 140 runs, in %

FAR = alarms on normal windows. Rec-e = share of anomaly segments with at least one alarm. Rec-w = share of anomaly windows flagged. >delta = share of runs (draws for CODA-based rows) with FAR above host FAR + delta. Host FAR is 37.1%.

| Method | int8-pc FAR | rec-e | rec-w | >delta | w4a8 FAR | rec-e | rec-w | >delta | espdl-s3 FAR | rec-e | rec-w | >delta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Host (FP32, own threshold) | 37.1 | 79.0 | 70.6 | 0.0 | 37.1 | 79.0 | 70.6 | 0.0 | 37.1 | 79.0 | 70.6 | 0.0 |
| B1 inherited | 37.7 | 79.0 | 70.9 | 23.6 | 77.8 | 90.8 | 88.9 | 97.9 | 45.8 | 80.4 | 73.6 | 70.7 |
| CODA | 36.1 | 78.8 | 70.2 | 0.0 | 23.5 | 65.0 | 54.3 | 1.7 | 31.2 | 73.8 | 65.6 | 0.1 |
| B3 sliding quantile (SQ) | 5.4 | 71.7 | 41.4 | 13.6 | 6.1 | 61.7 | 35.3 | 14.3 | 5.5 | 68.9 | 40.1 | 13.6 |
| B3 tracker | 4.3 | 71.5 | 42.6 | 8.6 | 5.3 | 65.5 | 35.3 | 12.9 | 4.6 | 68.7 | 40.5 | 10.7 |
| CODA+SQ | 4.0 | 61.7 | 35.7 | 0.0 | 3.0 | 51.8 | 30.1 | 1.4 | 3.5 | 56.3 | 33.3 | 0.0 |
| **CODA+tracker** | 3.5 | 64.3 | 38.9 | 0.0 | 2.3 | 54.8 | 31.5 | 1.4 | 3.0 | 58.8 | 35.9 | 0.0 |
| CODA+SQ, gated (R 64, H 500) | 7.6 | 67.4 | 49.4 | 0.0 | 5.9 | 55.4 | 40.7 | 1.4 | 6.9 | 61.7 | 46.1 | 0.0 |
| CODA+SQ, capped (k = 3) | 17.6 | 70.9 | 55.0 | 0.0 | 7.6 | 54.2 | 38.1 | 1.4 | 13.6 | 64.0 | 48.3 | 0.0 |

Bootstrap 95% CIs over the 28 machines (int8-pc / w4a8 / espdl-s3):

- CODA+tracker FAR: 3.5 [2.8, 4.1] / 2.3 [1.8, 2.8] / 3.0 [2.4, 3.6]. CODA FAR: 36.1 [25.8, 46.2] / 23.5 [14.8, 32.8] / 31.2 [21.4, 40.9].
- CODA+tracker event recall: 64.3 [53.1, 74.7] / 54.8 [42.6, 65.8] / 58.8 [47.5, 69.4]; window recall: 38.9 [29.9, 48.5] / 31.5 [23.4, 40.3] / 35.9 [27.2, 45.2].
- CODA+tracker minus B3 tracker (paired): FAR -0.9 [-1.2, -0.6] / -3.0 [-3.4, -2.6] / -1.6 [-2.0, -1.1]; window recall -3.6 [-6.5, -1.3] / -3.9 [-6.0, -2.1] / -4.6 [-7.6, -2.1]; event recall -7.2 [-12.7, -2.6] / -10.7 [-16.1, -6.0] / -10.0 [-16.3, -4.6].
- CODA+tracker minus CODA (paired): window recall -31.3 [-41.2, -21.7] / -22.8 [-31.4, -14.5] / -29.7 [-39.6, -20.3]; event recall -14.5 [-20.2, -8.7] / -10.2 [-15.7, -5.5] / -15.1 [-21.4, -8.8].
- Share of runs with FAR <= alpha + delta: CODA 23 / 36 / 26%; B3 tracker 86 / 75 / 84%; CODA+tracker 92 / 100 / 96%.
- FAR stability (sd over 10 chunks, pp): CODA 22.8 / 19.2 / 22.1; B3 tracker 3.6 / 4.0 / 3.7; CODA+tracker 3.3 / 2.3 / 3.1; gated 7.8 / 6.8 / 7.5.
- Precision: CODA 24.0 / 25.8 / 25.3; B3 tracker 36.8 / 26.6 / 34.2; CODA+tracker 41.0 / 43.6 / 41.5.

## Table 2: where the floor costs recall (int8-pc, alpha = 0.05)

109 runs where the host drifts (host FAR > alpha + delta) and 31 where the host is fine.

| Method | FAR, drifted | rec-w | rec-e | FAR, host fine | rec-w | rec-e |
|---|---|---|---|---|---|---|
| Host | 47.1 | 83.2 | 90.2 | 1.9 | 26.2 | 39.4 |
| CODA | 45.8 | 82.8 | 90.1 | 1.8 | 26.0 | 39.3 |
| B3 tracker | 4.8 | 43.9 | 74.4 | 2.6 | 38.0 | 61.5 |
| CODA+tracker | 4.2 | 43.4 | 71.7 | 1.0 | 23.3 | 38.5 |
| CODA+SQ, gated | 9.4 | 56.4 | 75.5 | 1.4 | 24.7 | 38.9 |

In drifted runs CODA+tracker is the B3 tracker (same recall, slightly lower FAR). In runs where the host is fine it is CODA: B3 spends its whole alpha budget there and finds anomalies the host never flagged, at a FAR above the host's. The floor forbids that. This is the entire recall gap to B3, and it is the price of the relative guarantee.

## Matched FAR (alpha = 0.05; online level swept, CODA floor fixed)

Window / event recall (%) interpolated at the same mean FAR:

| | int8-pc, FAR 5% | FAR 8% | w4a8, FAR 5% | FAR 8% | espdl-s3, FAR 5% | FAR 8% |
|---|---|---|---|---|---|---|
| B3 SQ alone | 39.2 / 70.3 | 50.9 / 77.9 | 30.4 / 58.3 | 41.0 / 65.4 | 37.3 / 67.1 | 48.9 / 74.7 |
| CODA+SQ | 40.0 / 64.3 | 49.2 / 69.1 | 38.1 / 56.0 | 43.7 / 59.5 | 40.1 / 60.4 | 47.4 / 64.9 |
| CODA+SQ, gated | 39.9 / 62.3 | 50.1 / 67.8 | 38.7 / 54.4 | 44.2 / 58.3 | 39.6 / 58.2 | 48.1 / 63.1 |

At the same FAR the gate gives the same recall as the plain max rule. Its higher recall in Table 1 comes with a higher FAR; it is a different point on the same curve, not a better curve. (The tracker was not swept.)

## Design choices that did not pay off

- **Gating is fragile.** On int8-pc the FAR goes 10.2 -> 15.0 -> 22.7 -> 26.7% as R goes 64 -> 32 -> 8 -> 0 at H = 2000 (R = 0 withholds every alarm, the buffer is censored, and the rule slides back to CODA). At alpha = 0.01 the gate with R = 64 does nothing (FAR 1.5% vs 1.2% ungated) because R must be below alpha * W = 20; with R = 8 the FAR is 10.1%. It does repair recall late in long anomalies (after 200 windows: 42% vs 16% ungated, host 66%), but not for free.
- **Cap.** k = 3 leaves FAR at 8-18%; even k = 10 gives 6.9% FAR and 42.8% window recall on int8-pc, below the plain max rule at the same FAR (about 46%). Its recall floor is real but too weak to matter here.
- **Short buffer (W = 500).** Higher event recall (71% int8-pc) but window recall 30% and FAR 6.1%.

## alpha = 0.01 (host FAR 27.8%)

CODA+tracker: FAR 1.1 / 0.6 / 1.0%, event recall 44.4 / 38.3 / 41.4%, window recall 28.2 / 23.2 / 26.6%, 0% of draws above delta (CODA 3.5 / 4.2 / 4.5%; B3 SQ 12.1 / 18.6 / 12.9% of runs). CODA: FAR 27.6 / 19.9 / 24.8%, event recall 70.6 / 59.2 / 66.6%. Same pattern.

## Verdict

- **Better than CODA alone under drift? Yes for false alarms, no for recall.** FAR falls from 24-36% to 2-4% (below alpha), it becomes stable over time, and precision rises from about 25% to about 42%. Window recall falls from 54-70% to 32-39% and event recall from 65-79% to 55-64%. It is a different operating point, not a dominating one.
- **Better than B3 alone? Only through the guarantee.** No run exceeds host FAR + delta on INT8 and ESP-DL (1.4% of draws at W4A8, inherited from CODA) against 9-14% of runs for B3. FAR is 1-3 pp lower. Recall is 4-5 pp (windows) and 7-11 pp (events) lower, all in runs where the host did not drift.
- **Recall is not closer to the host's.** No variant gets FAR near alpha with recall near the host. Gating and capping move along the same trade-off curve and add tuning risk.
- **Recommended variant: CODA+tracker**, t_t = max(tau_d, u_t) with the one-float tracker. It costs one float and one multiply per window on top of CODA, beats CODA+SQ (W = 2000) on FAR and event recall on all three back ends at alpha = 0.05, and has the cleanest statement: never an alarm that CODA would not raise. Use it when drift dominates and catching anomaly onsets is enough; keep plain CODA when anomalies are long and recall matters.

## Paper-ready text (Drift subsection, replaces the last sentence of the B3 paragraph)

Table (alpha = 0.05; FAR / event recall / window recall / share above delta, in %): rows CODA, B3 tracker, CODA+tracker from Table 1 (optionally B3 SQ and CODA+SQ); host 37.1 / 79.0 / 70.6 in the caption.

> *CODA with an online floor.* The back end can combine both ideas with the threshold $\max(\tau_d,u_t)$, where $u_t$ is any label-free online threshold. An alarm then requires $s_d>\tau_d$, so the alarms are a subset of CODA's on every stretch of the stream, and every bound on CODA's false-alarm rate, including Theorem~\ref{thm:rel}, holds unchanged for any choice of $u_t$. With a one-parameter tracker for $u_t$, the false-alarm rate under drift falls from 36.1\%, 23.5\%, and 31.2\% (CODA on INT8, W4A8, ESP-DL) to 3.5\%, 2.3\%, and 3.0\%, and no run on INT8 or ESP-DL exceeds the host rate plus $\delta$ (1.4\% of draws at W4A8, against 9--13\% of runs for the tracker alone). Recall is not protected: the detections are the intersection of the two rules, and event recall falls from 78.8\%, 65.0\%, and 73.8\% to 64.3\%, 54.8\%, and 58.8\% (window recall from 70.2\%, 54.3\%, and 65.6\% to 38.9\%, 31.5\%, and 35.9\%). Withholding alarmed scores from the update or capping $u_t$ recovered recall only at a proportionally higher false-alarm rate, so the floor makes online adaptation safe relative to the host but does not remove its recall cost.

## CSV slice for `experiments/make_final.py`

- File: `results/e8_drift.csv` (make_final.py runs from tracked aggregates, so copy the slice to `reports/final/data/e8_drift.csv` the same way the e5 slice is handled).
- Filters: `alpha == 0.05`, `variant in ("int8-pc", "w4a8", "espdl-s3")`, `method in ("Host", "CODA", "Track", "MAX-Track")` (add `"SQ-W2000"`, `"MAX-W2000"`, `"GATE-W2000-r64-h500"` if those rows are shown). These methods have no `SWEEP-` prefix, so no filter on `level` is needed (for them `level == alpha`).
- Columns: `run, machine, variant, alpha, method, far, host_far, excess, xviol, recall_win, recall_evt, precision, far_chunk_sd`. 140 rows per (variant, method).
- Macros = `100 * mean` over the 140 runs of `far`, `recall_evt`, `recall_win`, `xviol` per (variant, method): e.g. FloorFar{Int,Four,Esp} = 3.5 / 2.3 / 3.0, FloorRecE = 64.3 / 54.8 / 58.8, FloorRecW = 38.9 / 31.5 / 35.9, FloorOver = 0.0 / 1.4 / 0.0, TrackOverMin--Max = 9--13 (8.6, 12.9, 10.7), CODA FAR 36.1 / 23.5 / 31.2, CODA rec-e 78.8 / 65.0 / 73.8, CODA rec-w 70.2 / 54.3 / 65.6. `xviol` is already the share of the 10 probe draws for CODA-based rows and a 0/1 flag for Host/Track. CIs: bootstrap over `machine` (mean per machine, 2000 resamples, seed 0), as in `boot_ci` of e8_drift.py.
- Suggested asserts: `far[MAX-Track] <= far[CODA]` and `xviol[MAX-Track] <= xviol[CODA]` for every run and variant (Proposition 1); mean FAR of MAX-Track <= alpha on all three back ends.

## Notes

- Consistency with E5: SQ-W2000 and Track rows equal those of `results/e5_online.csv`; CODA+SQ differs in the first decimal because E5 used probe draw 0 and E8 averages 10 draws.
- The previous CSV (19,320 rows, written before the level sweep and the tracker rows were added to the script) was complete for its version but did not match the script; the whole experiment was rerun (a few minutes, 4 processes).
- Streaming rules were replayed on cached scores in Python, not on a board.
- AI assistance: Claude (Anthropic) wrote the script, the notes, and this summary; the student should check them before use.
