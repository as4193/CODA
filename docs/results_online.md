# E5: baseline B3, on-device streaming recalibration (Dec 3, 2026)

Script: `experiments/e5_online.py results/scores_time` -> `results/e5_online.csv` (all numbers below; add `--summary` to reprint the tables). Tests: `tests/test_online.py`.

**Setting.** SMD time protocol, 140 runs (28 machines x 5 seeds), alpha = 0.05, delta = 0.01. Each device replays its own scores of the test period in time order (about 25,000 windows per run, anomalies included). The device has **no labels**. The threshold for window t uses only scores before t.

**Streaming methods (B3).**
- **Sliding quantile (W)**: the (1 - alpha) conformal quantile of the device's last W scores (ring buffer, in the spirit of TCUQ). First 100 windows use the inherited threshold.
- **Tracker**: one number. Multiply the threshold by a little more than 1 after an alarm, a little less than 1 otherwise (step 0.005).
- **ACI-host**: adaptive conformal inference (Gibbs and Candes 2021) on the host calibration scores, step 0.005.
- **ACI-device**: same, but the calibration set is the device's last 2000 scores.
- **Important:** ACI needs to know after each step whether it made an error. On the device the truth is unknown, so the only possible "error" signal is the alarm itself. Label-free ACI therefore drives the **alarm rate on all windows** (anomalies included) to alpha. It does not control the false-alarm rate on normal windows.
- **With CODA**: (a) ACI-host on host scores shifted by CODA's correction; (b) sliding quantile that is never allowed below the CODA threshold ("CODA floor").

## Table 1: alpha = 0.05, mean over 140 runs, in %

FAR = alarms on normal windows. Excess = FAR minus host FAR (pp). Rec-w = share of anomaly windows flagged. Rec-e = share of anomaly segments with at least one alarm.

| Method | int8-pc FAR | excess | rec-w | rec-e | w4a8 FAR | excess | rec-w | rec-e | espdl-s3 FAR | excess | rec-w | rec-e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Host (fp32, own threshold) | 37.1 | 0.0 | 70.6 | 79.0 | 37.1 | 0.0 | 70.6 | 79.0 | 37.1 | 0.0 | 70.6 | 79.0 |
| B1 inherited | 37.7 | 0.6 | 70.9 | 79.0 | 77.8 | 40.7 | 88.9 | 90.8 | 45.8 | 8.7 | 73.6 | 80.4 |
| B2 recalibrated | 37.2 | 0.1 | 70.7 | 79.0 | 29.8 | -7.3 | 62.2 | 72.1 | 35.8 | -1.3 | 69.0 | 76.9 |
| CODA (m = 500) | 36.1 | -1.0 | 70.2 | 78.8 | 23.5 | -13.6 | 54.3 | 65.0 | 31.2 | -5.9 | 65.6 | 73.8 |
| B3 sliding quantile, W = 500 | 10.3 | -26.8 | 37.4 | 84.7 | 13.1 | -24.0 | 33.0 | 75.2 | 10.9 | -26.2 | 36.7 | 81.8 |
| B3 sliding quantile, W = 2000 | 5.4 | -31.7 | 41.4 | 71.7 | 6.1 | -31.0 | 35.3 | 61.7 | 5.5 | -31.6 | 40.1 | 68.9 |
| B3 tracker | 4.3 | -32.8 | 42.6 | 71.5 | 5.3 | -31.8 | 35.3 | 65.5 | 4.6 | -32.5 | 40.5 | 68.7 |
| B3 ACI-host | 4.4 | -32.7 | 12.8 | 92.2 | 4.9 | -32.2 | 6.9 | 97.1 | 4.5 | -32.6 | 11.1 | 92.4 |
| B3 ACI-device, W = 2000 | 4.2 | -32.9 | 15.7 | 84.6 | 4.7 | -32.4 | 13.4 | 76.1 | 4.3 | -32.8 | 15.2 | 82.3 |
| ACI-host + CODA shift | 4.4 | -32.7 | 14.5 | 91.7 | 4.3 | -32.8 | 19.2 | 78.1 | 4.3 | -32.8 | 18.3 | 89.4 |
| Sliding quantile W = 2000 + CODA floor | 4.0 | -33.1 | 35.6 | 61.5 | 3.0 | -34.1 | 30.2 | 51.8 | 3.5 | -33.6 | 33.2 | 56.4 |

## Table 2: what happens inside anomalies (int8-pc, alpha = 0.05)

Recall by position = share of anomaly windows flagged, by how far the window is into its anomaly segment. Precision = share of alarms that are on anomaly windows. Chunk sd = spread of FAR over 10 consecutive parts of the test period.

| Method | Alarm rate % | Precision % | Recall, first 64 | Recall, 64-200 | Recall, after 200 | Chunk FAR sd (pp) | Threshold on anomaly vs normal windows |
|---|---|---|---|---|---|---|---|
| Host | 39.2 | 23.7 | 70.1 | 76.1 | 66.2 | 22.6 | 1.0x |
| CODA | 38.2 | 24.0 | 69.8 | 75.6 | 65.8 | 22.8 | 1.0x |
| Sliding quantile, W = 500 | 11.9 | 20.9 | 58.1 | 25.9 | 8.5 | 4.2 | 2.2x |
| Sliding quantile, W = 2000 | 7.3 | 32.3 | 46.0 | 45.3 | 17.0 | 4.5 | 1.4x |
| Tracker | 6.3 | 36.8 | 42.7 | 47.7 | 29.0 | 3.6 | 1.2x |
| ACI-host | 5.0 | 17.6 | 20.7 | 7.0 | 4.1 | 1.1 | infinite (no alarm possible in 27% of windows) |
| ACI-device, W = 2000 | 4.9 | 20.8 | 28.0 | 6.2 | 3.2 | 1.4 | 2.5x |

## Conclusions

- **Online recalibration fixes the drift; CODA does not try to.** The host's own FAR is 37%. The streaming methods bring it to 4-13% and make it stable over time (chunk sd 1-5 pp instead of 23 pp). CODA stays at the host's level (36%) by design: it only promises device FAR <= host FAR + delta.
- **It also absorbs quantization with no probes and no host.** On 4-bit weights the inherited threshold gives 78% FAR; the streaming methods give 5-6% (13% with the short W = 500 buffer), almost the same as on INT8 (4-5%, and 10%). This is an honest win for B3.
- **The price is recall, and it is the known failure mode.** A threshold that targets a fixed alarm rate climbs during an anomaly. Window recall falls from 71% to 33-43% (quantile, tracker) or 7-16% (ACI). With W = 500, recall is 58% in the first 64 windows of an anomaly, then 8% after 200 windows, and the threshold on anomaly windows is 2.2x the one on normal windows. Anomaly windows are 7.2% of the test period on average (more than alpha in 90 of 140 runs), so an alarm rate fixed at 5% cannot flag them all.
- **Onsets are still caught.** Segment-level recall stays at 62-85% (host 79%). But ACI-host's 92-97% is misleading: its threshold switches on and off (infinite in 27% of windows on int8-pc), and its precision (18%) is below the host's (24%). The W = 2000 quantile and the tracker have better precision than the host (32-37% on int8-pc).
- **No guarantee relative to the host.** In the 31 runs where the host is fine (FAR 1.9%), the streaming methods raise FAR to 2.6-8.4% because they always spend the whole alpha budget (for the quantile and the tracker, recall there rises from 26% to 38-45%). Overall they exceed host FAR + delta in 9-28% of runs (int8-pc); CODA in 0% (1.4% on w4a8).
- **Combining helps.** A sliding quantile with a CODA floor keeps CODA's bound by construction (0-1.4% of runs over delta), has the lowest FAR (3-4%) and the best precision (39-41%), at recall 30-36%. CODA's shift also repairs ACI-host on 4-bit devices (recall 6.9% -> 19.2%, threshold infinite in 61% -> 19% of windows). **Rule of thumb:** use CODA when the host's operating point must be kept or anomalies last long; add online recalibration on top when drift dominates and catching the start of an anomaly is enough.

## Cost on a microcontroller (state per device)

- **B1 / B2 / CODA**: 1 float (the threshold), nothing at run time. CODA needs m = 500 probe inferences once; B2 needs the full calibration set on the device once.
- **Sliding quantile**: W scores in arrival order plus a sorted copy, 8 bytes per score as float32: about 4 kB (W = 500) or 16 kB (W = 2000); one sorted insert and one delete per window, O(W).
- **Tracker**: 1 float; one compare and one multiply per window.
- **ACI-host**: 1 float of state, plus the sorted host calibration scores in flash (about 5,000 floats = 20 kB here); one table lookup per window.
- **ACI-device**: the sliding-quantile buffer plus 1 float.
- **CODA floor**: the sliding-quantile buffer plus 1 float.

## Notes

- One window = 64 time steps, stride 1, so W = 500 is about 8 hours and W = 2000 about 33 hours of SMD data.
- CODA row: mean over 10 probe draws. CODA-anchored streaming rows use the first draw.
- Other alphas (0.01, 0.1), step sizes (0.001, 0.005, 0.02), all 7 back ends and fp32 are in the CSV; the pattern is the same.
- The streaming methods were replayed on cached scores in Python, not run on a board. The memory figures are computed from the data structures, not measured.
- AI assistance: Claude (Anthropic) wrote the script and this summary; the student should check them before use.
