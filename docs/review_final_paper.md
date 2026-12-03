# Independent review of the final paper draft (CODA)

Date: Dec 3, 2026. Reviewed: `reports/final/paper.tex` (8 pages, commit `2e925dc`), `reports/final/gen/*`,
`experiments/make_final.py`, theory notes, result notes, and the raw result files.
Stance: strict program-committee reviewer plus course grader. No existing file was changed.

How the numbers were checked: every number was recomputed with pandas from `results/e4_*.csv`,
`results/probes_extra/e6_methods.csv`, `results/e5_online.csv`, `results/boards/*.json`, and (for AUC, split
sizes and the dominance check in 1.4) from the score caches `results/scores_*/*.npz`. No training was run.
Two sources were checked online: Bysani (NeurIPS 2026 RoboPAD page) and Doula (arXiv 2609.10737 abstract).

Short verdict: the generated tables and macros are correct to the last digit. The problems are in the
sentences around them. Four are serious: (a) the "AUC changes by at most 0.017" claim is a difference of
means, per model the change is up to 0.26; (b) the paper says Theorem 2 "predicts" the drift result, but the
assumption of Theorem 2 is measurably false in that experiment; (c) one results sentence about drift is
wrong for CODA-J; (d) the in-domain probes are not what the setup section says they are. Details and
exact rewrites below.

---

## 1. Numeric audit

### 1.1 Generated macros and tables: all reproduce

All 53 macros in `gen/numbers.tex` and every cell of Tables II, IV, V, VI, VII and III were recomputed and
match (largest difference: rounding in the last printed digit). Examples:

| Paper | Recomputed | Source |
|---|---|---|
| B1 W4A8 SMD +41.6 pp, 90.0 % of runs | +41.55, 90.0 % | e4_scores_blocks, 140 runs |
| B1 ESP-DL S3 +3.3 | +3.33 | same |
| INT8 max +0.3 | +0.276 (ONNX RT per-tensor) | same |
| SMAP INT8 / W4A8 / ESP-DL +2.8 / +7.8 / +15.1 | +2.76 / +7.84 / +15.11 | e4_scores_smap_blocks_tel, 240 runs |
| Recall loss 7.2 pp (B2 0.68, CODA 0.61, CODA-J 0.68) | 7.19 (0.682, 0.610, 0.679) | e4_scores_blocks |
| CODA max share of draws above delta 2.3 % | 2.25 % (W4A8) | same |
| B2 above delta in 11.4-29.3 % of runs | 11.4 / 13.6 / 29.3 | same |
| VAR(1): CODA W4A8 -3.0 pp, 3.9 % of draws; in-domain -2.9 | -2.97, 3.86 %; -2.88 | e6_methods |
| CODA-conv VAR(1) recall 0.70 | 0.698 | e6_methods |
| MeanShift VAR(1) +6.5; Affine AR(1) +19.2; other machine +11.5; uniform +19.7; AR(1) up to 11.4 % | 6.48; 19.18; 11.48; 19.72; 11.36 | e6_methods |
| Drift: host FAR 37.1 %; B1 +40.7 / +8.7; CODA at least 98.5 %; B2m 17.5-20.1 %; CODA-J 13.6-52.0 % | 37.10; 40.74 / 8.67; 98.5 (worst back end W4A8 1.5 %); 17.5 / 19.0 / 20.1; 13.6 / 30.5 / 52.0 | e4_scores_time |
| LSTM INT8 +10.2 (55.4 %), GRU +1.2 (31.0 %) | 10.15 (55.4), 1.22 (31.0) | e4_scores_blocks_lstm / _gru |
| Table III: 4500/4500, 4500/4500, 1500/1500; 183 / 393 / 1244; 14.9 / 16.0 / 49.9; 1.52 / 10.05 / 0.36 | same | results/boards/*.json; flash hard-coded in make_final.py |

### 1.2 Hard-coded numbers in the text

| Paper text | Check | Status |
|---|---|---|
| "all 4500 probe scores ... bit for bit", "all 1500 scores" | 9 + 9 JSON files x 500; 3 x 500 | OK |
| "at most 6 x 10^-6" | docs/emulation.md: 5.65e-6 | OK |
| "4 to 14 times that of TFLite INT8" | 4.4, 3.9, 13.7 vs INT8 **per-channel**; vs per-tensor it is 4.0, 2.0, 7.0 | OK only for per-channel; say so |
| "from 37% to about 5%" (sliding quantile, W = 2000) | 5.4 / 6.1 / 5.5 % | Say "5-6%" |
| "from 71% to 35-41%" | host 70.6; 41.4 / 35.3 / 40.1 | OK |
| "to 7-16% with adaptive conformal inference" | ACI-host 12.8 / 6.9 / 11.1, ACI-device 15.7 / 13.4 / 15.2 | OK |
| "exceed the host rate plus delta in 9-28% of runs" | 9 % is the tracker and 28 % is the W = 500 quantile, neither is described in the paper. For the two methods the paper names (W = 2000 quantile, ACI): 12-16 % | Mismatch with the described methods |
| "CODA and CODA-J need m >= 99" | finite from m = 100 on the grid; formula gives 99 | OK |
| "CODA-PAC needs 500" | Grid artifact. With gamma = 0.1 the rank is finite from m = 230 (0.99^230 < 0.1); with gamma = 0.05 from m = 299. The grid has no point between 200 and 500 | Imprecise |
| "share of draws above delta stays near 2%" | 2.1 / 2.3 / 2.2 % at m = 100 / 200 / 500 | OK |
| "against 20-40% for the tight methods" | B2m 23-31, CODA-J 22-24, CODA-conv 26-34 (m >= 100), Affine 21-23: range 21-34 | Say "21-34%" |
| "rank 499", "rank in (1) is 496" | ceil(501 x 0.99) = 496; k_PAC(500, 0.01, gamma) = 499 for gamma = 0.05 and for 0.1 | OK |
| "gamma ~ 0.44" | P(Bin(500, 0.99) >= 496) = 0.4396 | OK |
| "1 pp for alpha = 0.05 and 500 independent windows" | sqrt(0.05 x 0.95 / 500) = 0.97 pp | OK, but see 3.7 |
| Doula: "sum to 0.12" for m = 500, eta = 0.1 | 2 x sqrt(ln 40 / 1000) = 0.1215 | Arithmetic OK. theory.tex and CLAUDE.md use eta = 0.05 (0.13). The DKW formula itself is not in the arXiv abstract; I could not verify it against the paper body |
| Bysani "0.77 to 0.41" | Verified on the NeurIPS page: coverage 0.77 to 0.41, **target 0.90**, AUC 0.766 to 0.765 | OK; add the target, otherwise 0.77 reads as the nominal level |
| "16 of 22 generators" | 16 of 22 have mean excess <= 1 pp in all 18 settings (3 back ends x 3 alpha x 2 m); ae_ar1 fails at +1.005; 14 are below zero everywhere | OK; the definition of "valid" is missing in the paper |
| "279 of 279 files" | docs/emulation.md (script output, not re-run) | Accepted |
| "16,014 parameters", "30 KB", "315,920" | n_params in caches; model_bytes 29,872 | OK |
| "15-16 KB" arena | 15,220 and 16,428 bytes | OK (KiB) |
| "SMAP and MSL contribute 48 and 18 channels" | 240 / 5 and 90 / 5 runs | OK |
| "140 runs" (limitations) | OK for SMD conv | OK |

### 1.3 Numeric claims that are wrong or unsupported as worded

**N1. "AUC changes by at most 0.017" (abstract, introduction, Section VII-A). Wrong as worded.**
0.017 is the largest difference between the *mean* AUC over 140 runs (0.818 vs 0.801). Per run, |AUC change|
is: W4A8 median 0.020, 95th percentile 0.149, max 0.26; ESP-DL max 0.11; INT8 max 0.05. "A check of ranking
quality would pass every back end" is therefore not supported per model. The premise survives in a
stronger and correct form, which I computed from the caches:
- W4A8: in the 43 runs where AUC changes by less than 0.01, the inherited threshold still adds 51 pp on
  average (93 % of these runs above delta). Spearman correlation between AUC change and excess: 0.09.
- ESP-DL: in the 102 runs with AUC change below 0.01, excess +2.1 pp, 31 % above delta.
Also, over all configurations the largest change of the mean AUC is 0.026 (docs/results_ablations.md), not
0.017; the abstract sentence is unscoped.

**N2. "The mean excess of the other corrections is also below delta" (Section VII-E). False for CODA-J.**
Table VI itself shows CODA-J at +1.5 pp on TFLite INT8 (recomputed +1.52, cluster-bootstrap 95 % CI
[1.07, 2.03]; also +1.15, +1.45, +1.12 on the three INT8 back ends that the table omits). It also contradicts
Section V-B ("drift breaks this").

**N3. "as Theorem 2 predicts" (Section VII-E). Not supported; the assumption of the theorem fails here.**
See 1.4.

**N4. "CODA-PAC needs 500".** See table: 230 probes for gamma = 0.1.

**N5. "9-28% of runs".** See table.

**N6. Seeds.** "five training seeds per entity" (Section VI) is false for four of the ten rows of Table VII:
GRU 3 seeds (84 runs), LSTM 2 seeds (56 runs), window 32 / 128 and width 16 / 64 2 seeds (56 runs each).
The LSTM number is in the abstract.

**N7. NASA uses m = 100, not 500.** Section VI says "m = 500 unless stated"; Table VII does not state it.
SMAP calibration pools hold 130-195 windows (2-3 blocks), MSL 130-260 (2-4 blocks). After removing 100
probes the host threshold is set on as few as 30 windows.

### 1.4 A check the paper does not report: is shift dominance (condition (4)) true in the experiments?

The proofs of Theorems 1 and 2 bound the excess by the share of normal test windows whose shift exceeds
q_hat, and need that share to be at most delta on average. I measured it directly from the score caches
(SMD, 140 runs, 20 draws of m = 500 in-domain probes, delta = 0.01; same draws reproduce the paper's excess
values -0.3 / -2.9 / -1.4 and -1.0 / -13.6 / -5.9 pp):

| Split | Back end | P_test(shift > q_hat) | of which host score <= tau | Runs where the latter is above 1 % | Excess (paper) |
|---|---|---|---|---|---|
| block | TFLite INT8 | 1.47 % | 0.99 % | 33 % | -0.3 pp |
| block | W4A8 | 2.54 % | 2.21 % | 43 % | -2.9 pp |
| block | ESP-DL S3 | 2.05 % | 1.48 % | 42 % | -1.4 pp |
| time | TFLite INT8 | 14.1 % | 2.06 % | 38 % | -1.0 pp |
| time | W4A8 | 12.4 % | 2.25 % | 36 % | -13.7 pp |
| time | ESP-DL S3 | 11.4 % | 1.29 % | 31 % | -5.9 pp |

Reading:
- Under drift, test shifts exceed the probe quantile 11-14 times more often than delta. Condition (4) is
  false in the time split. The paper even names the reason in Section V-B ("drift moves the inputs to regions
  where the quantization error is larger") and then claims the theorem predicts the result.
- Even in the block split the shift-exceedance term is 1.5 to 2.5 times delta. (A2) does not hold at window
  level because the windows come from 27-33 blocks. The theory notes say this (remark after the block
  theorem: "observed 1.5-2.3 % exceedances"); the paper does not.
- CODA's excess is still negative because raising the threshold removes more host alarms than these
  exceedances add. That slack is not part of any theorem.

So the empirical result is real, but it is robustness from slack, not confirmation of the theorems. The
paper must say so. Two cheap repairs: (i) report this table (three lines of code per cell, snippet at the
end); (ii) state Theorem 2 with the weaker condition that the notes already use,
P_test(shift > c, s <= tau) <= P_probe(shift > c). The data are much closer to it (1.3-2.3 % vs delta = 1 %),
though it is still not met on average.

### 1.5 Captions versus cell contents

- Table IV and Table VI: caption says "share of draws above delta". For B1 and B2 there are no draws; the
  number is the share of runs. Text uses "runs" for B2 and "draws" for the others, correctly, but the
  caption does not.
- Table IV, V, VI: "in-domain probes" are drawn from the *calibration windows* and removed from the host
  calibration set (`e4_methods.py`: `rng.choice(len(fp_pool))` on the `cal` pool, then `np.delete`). Section VI
  says the block split assigns 10 % to "the probe pool", and Section IV-B says in-domain probes are "held out
  of the calibration set". The 10 % split is not used in Tables IV, VI, VII or Fig. 2 (the caches do not even
  score it). It is used only in E6 as pool `held`, where CODA at W4A8 has -2.74 pp and 5.1 % of draws above
  delta (vs 2.2 % for calibration-drawn probes). Probes and remaining calibration windows share blocks and
  overlap by up to 63 of 64 steps, which matters for CODA-J (3.3).
- Table V and Table IV give different numbers for the same setting (in-domain, W4A8: Affine -0.4 (22) vs
  -0.5 (21), MeanShift +5.7 vs +5.6, CODA-conv +0.3 vs +0.2; ESP-DL CODA -1.5 vs -1.4). Cause: different
  probe draws in E4 and E6. Needs one clause in the caption.
- Table V: "INT8" is TFLite INT8 per-channel and "ESP-DL" is the ESP32-S3 variant; not stated.
- Table VII: "largest over the back ends" is over the three listed back ends, not seven (LSTM per-tensor is
  -2.1, larger than the printed -2.2); m = 100 for SMAP / MSL not stated; number of runs and seeds per row not
  stated; the SMAP and MSL rows repeat Table II.
- Table III: "KB" is KiB, while "30 KB" in the text is decimal. "Mem." is the tensor arena for TFLM but the
  heap peak for ESP-DL. Flash for the ESP32 rows includes ESP-IDF. The flash numbers are typed into
  `make_final.py`, not read from build output.
- `make_final.py`, Pico row: it will print a latency in ms under the column "Work" (millions of
  instructions) and `\todo{flash}`. Add a latency column before the board run. Macros `\nHwQemu*` print
  "4500.0" and are unused.
- Fig. 2: methods without a finite threshold are drawn at recall 0 and at 0 % of draws above delta. In the
  right panel this makes them look best. Do not draw these points. The CODA-PAC curve does not state
  gamma = 0.1.

---

## 2. Claim audit

| # | Claim (location) | Verdict |
|---|---|---|
| C1 | "copying this threshold to quantized models breaks the bound while the area under the ROC curve changes by at most 0.017" (abstract) | Overclaim twice. (i) See N1. (ii) "breaks the bound" is not true for the setting of the proposal: standard TFLite INT8, conv detector, SMD gives +0.1 pp (FAR 4.9 % vs bound 6 %), 2 % of runs. The break needs 4-bit weights, ESP-DL, a recurrent model, or SMAP. |
| C2 | "false-alarm rate rises by 41.6 pp with 4-bit weights" (abstract) | Number correct. Missing caveat: W4A8 is naive post-training rounding of weights to 16 levels with max-abs scales, no quantization-aware training, stored in an INT8 file (`quantize.py`). A reviewer will call it a strawman unless the paper says what it is. |
| C3 | "by 3.3 points with the Espressif ESP-DL toolchain" | Mean correct; median over runs is 0.5 pp, 41 % of runs above delta. On SMAP the median excess is 0.0 on every back end, including ESP-DL (+15.1 mean, 30 % of runs). The means are driven by a minority of runs. Report the share of runs next to each headline mean. |
| C4 | "a recurrent detector loses 10.2 points at standard 8-bit precision" | "loses" is the wrong verb (its false-alarm rate rises). 56 runs, 2 seeds, unrolled LSTM, median excess 1.1 pp; on the probe machine the INT8 score is uncorrelated with FP32 (r = -0.02, results_ablations.md). This is a broken quantization rather than a subtle threshold effect. Needs the caveat. |
| C5 | "Real firmware under emulation reproduces the host integer scores bit for bit on two processor families, so the differences come from quantizers and toolchains" | Supported for TFLite on 3 machines, seed 0, 500 probes, three TFLite variants. Not tested: ESP32-P4, ONNX Runtime on any microcontroller (it has none), real silicon. "so" should be "which suggests". |
| C6 | "The device false-alarm rate is then at most alpha + delta, and at most delta above the host rate when calibration and test data drift apart" | Missing the conditions: exchangeability of probe and test shifts, respectively shift dominance; and "on average". With 1.4, the condition is not met in the paper's own drift experiment. |
| C7 | "The union bound is the best possible from marginal information" (abstract); "the bound is the best possible from marginal information" (conclusion); "this cost cannot be removed without information on the joint law" (discussion) | Stronger than Proposition 1. The proposition says: for known marginals, the smallest threshold valid for every coupling is the best sum of two quantiles over all splits (alpha', delta'). CODA's fixed split (alpha, delta) is one of these, not the best (the notes report a 14 % smaller gap with (0.04, 0.02)). It is a population statement, not finite-sample, and it is about a worst-case coupling, not the coupling in the data. |
| C8 | "two tighter variants use paired probes or a checkable assumption" | "Checkable" is too strong: Kendall's tau on the probes tests monotone dependence on the probe domain only; Theorem 4 needs conditional dominance on the test domain. And the check is not applied in any reported number (see 3.4). |
| C9 | "Across seven integer back ends, three datasets, and four detectors, the mean excess false-alarm rate of CODA stays below delta" | True in the CSVs, and in fact below zero in every configuration, with in-domain probes at alpha = 0.05. Missing: "with in-domain probes". Recurrent models ran on 3 back ends; SMAP / MSL with m = 100 and 2-4 calibration blocks; it is a mean over entities (per machine: 0 of 28 SMD machines above delta in the block split, 1 of 28 at W4A8 in the time split, which is a good number to report). |
| C10 | "Synthetic probes generated from second-order statistics of the data work as well as recorded windows" | Tested on SMD only, block split only, conv detector only, three back ends, no drift. VAR(1) vs in-domain at W4A8: 3.9 % vs 2.2 % of draws above delta; ESP-DL recall 0.63 vs 0.66. Under drift only the crude AR(1) generator was run: 25 % (W4A8) and 15 % (ESP-DL) of draws above delta. Say "nearly as well, on SMD without drift". |
| C11 | "while realignment heuristics fail with them" | Not supported by Table V. MeanShift fails with any probe source, including in-domain (+5.6 pp), so its failure is not about synthetic probes. Affine with VAR(1) at the tabulated setting is +0.96 / -0.74 / -0.22 pp, inside delta; it fails with AR(1) (+19.2) and at alpha = 0.1 (+4.5 with VAR(1), but also +2.2 with in-domain probes). |
| C12 | "When in-domain probes can be scored by the device, recalibrating on them is as good" | Understated: B2m is better (same excess, +7 pp recall at W4A8). The conclusion says it correctly ("remains the better choice"). Make the abstract match. |
| C13 | "Chips that run the same back end give identical scores" (contribution 1); "Chips that run the same back end thus do not differ" (VII-B) | Evidence is emulation, where integer arithmetic is deterministic by construction. Add "under instruction-level emulation". |
| C14 | "We prove finite-sample bounds ... and show that the union bound is sharp" | Fine, with the wording of C7. |
| C15 | "a Frechet distance ... separates most safe generators from unsafe ones" | AUROC 0.72 per (run, pool); threshold chosen after seeing the data (disclosed in limitations). Give the AUROC. |
| C16 | "Recalibration ... gives no bound when the data drift after calibration" (introduction) | True, but by 1.4 CODA's bound also has an unmet condition under the drift tested. Keep the claim, add the caveat to CODA. |
| C17 | "The union-bound CODA keeps the excess at or below delta in at least 98.5% of draws on every back end, as Theorem 2 predicts" | First half correct. Second half wrong twice: Theorem 2 bounds the mean, not the share of draws (the paper itself says the rank gives only gamma = 0.44), and its assumption fails here (1.4). |
| C18 | "The inherited threshold breaks at W4A8 for every detector, window length, and width. ... since the quantization error accumulates over 64 time steps" | First sentence supported. The causal clause has no evidence in the paper. |
| C19 | "the recall cost of the union bound does not shrink with m, in line with Proposition 1" | The observation is right; Proposition 1 does not imply it (it is about worst-case couplings). The reason is simply that q_hat converges to a fixed quantile. |
| C20 | "If the test data have drifted ... the union-bound CODA is the method that keeps single runs within it" (discussion) | With in-domain probes only. With AR(1) synthetic probes under drift, 25 % of draws are above delta at W4A8. The party "without raw data" and the drift case are never tested together with VAR(1). |
| C21 | "If each back end must be reliable on its own, the union-bound CODA with the PAC rank is the choice" | Theory only. The only PAC result shown is one curve in Fig. 2 (2.0 % vs 2.2 % of draws, recall 0.603 vs 0.610). |
| C22 | "The differences between deployments come from toolchains, bit widths, and model families, so one correction per back end is enough" (conclusion) | "is enough" rests on emulation of two chips. Say "in emulation". |
| C23 | "The share of runs above delta mostly reflects calibration noise" (limitations, VII-C) | Plausible, not shown. It is noise of the difference between two realized rates on 29-35 test blocks. B2 exceeds delta on 8 of 28 machines at W4A8 on average over seeds, so it is not only draw noise. |
| C24 | Anything about the Pico 2 W | No claim is made yet; all six places are marked TODO. If the run does not happen, the title word "Microcontrollers" rests on emulation only, and contribution 1, Section VI and the limitations must be reworded, not just emptied. |
| C25 | "ONNX Runtime static INT8" counted among "seven integer back ends" on "microcontrollers" | ONNX Runtime does not run on microcontrollers. It is a stand-in for a second quantizer. Say so once. |

Internal contradictions: N2 (Table VI vs text); Section V-B vs VII-E on drift and CODA-J; "five seeds" vs
Table VII; "m = 500 unless stated" vs NASA; "probe pool" vs actual probe source; CODA-PAC gamma = 0.05 in
Section IV-C vs gamma = 0.1 in Section VI (harmless: rank 499 in both, but it reads as an error).

---

## 3. Theory audit

All four statements are mathematically correct as stated; I re-derived each. The issues are in hidden
conditions and in how the text uses them.

3.1 **Theorem 1.** Correct. It is marginal over calibration and probes. (A2) is window-level exchangeability
of probe and test shifts; with 27-33 blocks of overlapping windows it does not hold, and the measured
exceedance is 1.5-2.5 % (1.4). The paper never reports the absolute rate that goal (G1) is about. Numbers
to add (alpha = 0.05, block split): host 4.8 %; CODA 4.5 / 4.4 / 1.9 / 4.4 / 4.4 / 3.4 / 3.4 % on the seven back
ends; all below alpha + delta = 6 %. At alpha = 0.01: host 1.7 % (above alpha), CODA 1.7 / 0.9 / 1.4 %
(INT8 / W4A8 / ESP-DL), below 2 %; B1 +27.1 pp at W4A8.

3.2 **Proposition 1.** The identity is Makarov's and is correct for continuous marginals. The sentence after
it has an ambiguous quantifier: "is at least the sum of a (1 - alpha') quantile of S and a (1 - delta')
quantile of D with alpha' + delta' = alpha + delta" must read "at least the smallest such sum over all
splits". The proposition does not make (1) optimal (C7). "which gained little in our simulations" refers to
simulations that are not in the paper; cite the notes or drop it.

3.3 **Theorem 3 (CODA-J).** Proof correct. Hidden condition: "given the calibration data, the probe pairs and
the test pair are exchangeable". In the experiments the probes are random calibration windows; the
remaining calibration windows overlap with them by up to 63 steps, test windows do not. So the probes are
not exchangeable with the test window given the calibration data. The condition is violated by design in
every CODA-J number in the paper. Either draw CODA-J probes from the unused 10 % split, or say that the
condition holds only approximately. Second point: CODA-J is built to sit at alpha + delta. Its mean excess of
+0.9 pp on INT8 and its recall of 0.73 (above B2's 0.71) are the delta being spent, not a better method.
The fair comparison is recalibration at alpha + delta (in the CSV as B2+ / B2m+): excess +0.90 / +0.87,
recall 0.726 / 0.729 on INT8, identical to CODA-J. Per machine, CODA-J is above delta on 10 of 28 machines
(INT8, block split) and 17 of 28 (INT8, time split).

3.4 **Theorem 4 (CODA-conv).** Statement and proof (notes) correct; the "+infinity if k > nm" case is missing
in the paper. Three issues:
- "valid when the shift does not tend to grow with the score" is not the assumption. With in-domain probes
  (probe shift law = test shift law) the assumption is equivalent to independence of shift and score; a
  shift that shrinks with the score also violates it as stated.
- "We test this on the probes with Kendall's rank correlation ... and use (1) when the correlation is clearly
  positive." The reported CODA-conv numbers do not apply this rule. The rule exists in the code as a
  different method (`CODA-auto`: |tau| <= 0.1, and CODA-conv at level alpha + delta), which is not in the
  paper. On W4A8 the mean Kendall tau is 0.10 and it is above 0.1 in 51 % of runs, so by the paper's own
  rule half of the W4A8 runs should fall back to the union bound. CODA-auto at W4A8: excess -1.9 pp,
  11.8 % of draws above delta, recall 0.64.
- CODA-conv claims FAR <= alpha, i.e. excess <= 0. Observed +0.2 to +0.3 pp at W4A8 (CI [-0.4, +0.8]) and
  above delta on 11 of 28 machines. It passes the paper's lenient test (<= delta) but not its own level.
  "Valid on average" should be "within delta on average".

3.5 **Theorem 2.** Correct. Independence of the probes from tau is not needed (the bound after the first
step does not involve tau); harmless. The PAC part is correct (k-th order statistic vs the (1 - delta)
quantile, binomial tail). Eq. (3) needs "+infinity if no k <= m exists". The PAC statement inherits
condition (4), which fails (1.4), so "only the PAC rank guarantees per-device reliability" also needs "if
(4) holds".

3.6 **PAC numbers.** 499, 496, 0.44 all correct. Minimum m: 230 (gamma = 0.1), 299 (gamma = 0.05).

3.7 **"Valid on average".** Used in three different senses: (a) expectation over calibration and probe draws
for one data law (theorems); (b) mean over 140 runs from 28 different machines (results); (c) "mean excess
<= delta" even for methods whose level is alpha (B2, B2m, Affine, CODA-conv). (b) can hide machines that
violate (a). Per-machine means (5 seeds x 20 draws) at W4A8, block split, number of machines above delta:
CODA 0 / 28, CODA-J 5, CODA-conv 11, B2m 8, B2 8. Define the term once and add this count.
Section V-D: the sqrt(alpha (1 - alpha) / m_eff) argument is about the rate, while the metric is a
difference of two rates on the same test windows; m_eff is undefined and is about 30 blocks here, not 500.

3.8 **Dependent windows.** The paragraph says the block version needs at least 99 probe blocks. The
experiments have 27-33 calibration blocks in total and use window-level quantiles. So no configuration in
the paper has a guarantee under the block assumption. One honest sentence is needed.

---

## 4. Experimental design against the rubric

What a grader would mark down:

**Novelty and formulation (20 %)**
- The research question and the hypothesis of the proposal are never restated or answered. Outcome, from
  the data: (i) "corrected threshold keeps FAR within alpha + 0.01": yes on average, block split, both
  alpha values; (ii) "the inherited threshold exceeds it": **no** for the proposal's own setting (TFLite
  INT8, conv, SMD: 4.9 % < 6 %), yes for W4A8, ESP-DL (8.2 %), LSTM, SMAP; (iii) "recall within 5 pp of
  per-device recalibration": **not met** by the union bound at W4A8 (7.2 pp, CI [5.0, 9.7], 43 % of runs
  lose more than 5 pp), borderline on ESP-DL (4.1 pp, CI [2.7, 5.6]), met on INT8 (0.9 pp) and met by
  CODA-J and CODA-conv. The paper reports 7.2 pp but never says it misses the target.
- Practical weight of the problem: standard INT8 on a conv model is fine. Say it plainly and motivate with
  the cases that do break.

**Methodology (20 %)**
- Assumptions of the theorems are not verified and are in fact not met (1.4, 3.3, 3.8).
- Method described differs from method evaluated: CODA-conv without the Kendall rule (3.4); in-domain
  probes from the calibration windows (1.5).
- W4A8 construction not described (C2).

**Experimental design (25 %)**
- No confidence intervals and no significance statement anywhere. The proposal promised 95 % CIs. Cluster
  bootstrap over the 28 machines (2000 resamples), ready to paste: B1 W4A8 +41.6 [30.6, 52.7]; B1 ESP-DL
  +3.3 [1.6, 5.6]; B1 INT8 +0.10 [0.05, 0.16]; CODA W4A8 -2.9 [-3.6, -2.3]; CODA ESP-DL -1.4 [-1.8, -1.1];
  CODA INT8 -0.31 [-0.44, -0.21]; drift: CODA W4A8 -13.7 [-19.5, -8.9], CODA-J INT8 +1.5 [1.1, 2.0].
- Only alpha = 0.05 is reported; the proposal named 0.01, 0.05 and 0.1 and the CSVs contain all three.
  One sentence: at alpha = 0.01, B1 adds +27.1 pp at W4A8 and +1.4 pp on ESP-DL; CODA's mean excess is
  -0.08 / -0.83 / -0.32 pp with at most 1.5 % of draws above delta. Only delta = 0.01 was run.
- Recall comparisons are not budget-matched: CODA may use alpha + delta, B2 uses alpha. Against B2+ the
  union bound loses 9.4 pp at W4A8, not 7.2.
- Recall is measured on the labeled test series, false alarms on held-out training blocks (block split).
  Not stated. Under drift the recall of the corrections is not shown at all: CODA at W4A8 has recall 0.54
  vs 0.62 for B2 and 0.71 for the host.
- Split sizes are missing: SMD calibration 1755-2145 windows (27-33 blocks), held-out normal 1885-2275
  windows (29-35 blocks); SMAP / MSL see N7.
- Ablation rows mix 5-seed and 2-seed results (N6).
- Missing baselines a reviewer would ask for: quantization-aware 4-bit model; block conformal quantile
  (the paper's own theory); CODA with the best fixed split; recalibration at alpha + delta. B3 and B4 of
  the proposal are present (good).
- Synthetic probes: no drift, no NASA, one detector.

**Analysis and systems insight (20 %)**
- No latency, no energy, no measured RAM on hardware; instruction counts only. The proposal promised
  latency per window, peak SRAM and flash on three boards.
- Means without medians hide that most SMAP and ESP-DL runs are unaffected (C3).
- "Toolchains differ, chips do not" is a good insight; it is emulation-only so far.
- The online baseline is honest and useful, but compares recall at a 37 % false-alarm rate with recall at
  5 %; say so.

**Writing and disclosure (15 %)**
- Six TODOs. AI disclosure present but unconfirmed. Deviations from the proposal are not disclosed.

**Silently dropped from the proposal** (add one "Deviations from the proposal" sentence group):
STM32 Nucleo (firmware folder exists, not mentioned); real ESP32-S3 and Pico 2 (emulated instead; the
ESP32-S3 never arrived); SWaT (replaced by the backup SMAP / MSL); INT4 (became W4A8: 4-bit weights, 8-bit
activations); 95 % CIs; latency / SRAM on boards; Dockerfile (not in the repository); alpha = 0.01 and 0.1;
the "tampered probe set" risk; the hypothesis itself.

**Reproducibility gaps**
- `results/` is git-ignored. "Every table and figure is generated by make_final.py" is true only after
  re-training more than 1,100 models. Ship the aggregated inputs (a few MB: per-cell summaries of the e4 / e6 /
  e5 CSVs, plus `results/boards/*.json`) or a release archive with a checksum.
- Flash sizes typed into `make_final.py`; hard-coded numbers in the text listed in 1.2 are not generated.
- The E6 probes for machine-1-1_seed0 use different scores than the E4 cache (results_probe_sources.md).
- Commit hash TODO. No Dockerfile, although the proposal promised one.

---

## 5. Writing audit

**Unclear or wrong sentences**
- "a recurrent detector loses 10.2 points" / "an LSTM detector on SMD loses 10.2 pp": loses what? Use "the
  false-alarm rate of an LSTM detector rises by 10.2 pp".
- "On SMAP the same INT8 model adds 2.8 pp": it is not the same model. "TFLite INT8 per-channel adds".
- "On SMAP and MSL the pattern of Table II holds with a different score.": both tables use the telemetry
  score; the rows are the same numbers. Delete or rewrite.
- "MeanShift fails at W4A8 because ... its mean covers only half of them": fine, but it is the reason
  MeanShift is not a fair stand-in for Bysani's repair; say "our simplified implementation".
- "so in our setting it would never raise an alarm" (about Doula): a claim about someone else's method that
  was not run. Soften to "its KS variant is vacuous for alpha <= 0.12 at m = 500". Also it compares a
  high-probability bound with CODA's in-expectation bound; the like-for-like comparison is CODA-PAC.
- "We also asked which deployments differ from each other." Reads as a diary. "We also measured which
  deployments differ."

**Undefined or inconsistent terms**
- "run" (one entity and seed) and "draw" (one random probe subset) are never defined; "single runs" is used
  for draws in VII-E and VIII.
- "device" vs "back end" vs "chip" vs "target" vs "deployment target": FAR_d is called the device rate but d
  is a back end; "per-device rank", "per-device spread", "per back end". Pick "back end" for d and "chip" for
  hardware.
- "entity" is undefined. "channels" means 38 sensor features for SMD and 48 / 18 entities for SMAP / MSL in
  consecutive sentences.
- Undefined: PAC, m_eff, TFLM (Table III), "Kendall check passes" (no threshold), "valid" for generators,
  "4 bits" (weights only).
- "host" vs "FP32 model": fine.

**Figures and tables in grayscale**
- Fig. 2: six curves at 6.5 pt legend and 3 pt markers; CODA and CODA-PAC share one color; blue, orange and
  green map to similar grays. Four curves overlap at recall 0.68 in the left panel. Suggested: drop Affine
  and CODA-PAC from the figure (state them in text), use black / dark gray / light gray with distinct
  markers, do not plot infinite thresholds.
- Table IV: three numbers per cell in scriptsize across eight methods is hard to read. Drop the ESP32-P4
  and the two per-tensor rows (they repeat their neighbors) or move recall to its own row block.
- Fig. 1 is fine in grayscale.

**References**
- arXiv items ([14]-[16], [19], [21], [22], [25], [30], [31]) print as `2026. [Online]. Available: ...`
  without "arXiv preprint arXiv:...". Use one format.
- Missing pages: [1], [3], [12], [35], [36]; [11] has an article number but no pages.
- [18] is a workshop poster and [14]-[16], [19], [21] are preprints: acceptable, but the closest-work
  argument rests on them; keep the "workshop" label.
- `\usepackage{balance}` is loaded but `\balance` is never called; the last page is unbalanced.
- 36 cited, 60 in refs.bib: fine.

**AI-sounding phrasing and dashes**
- No em dashes in the source (only en dashes in ranges). No stock AI vocabulary. The prose is plain.
- Mild tells to fix: the four-item contribution list with bold-style italic lead-ins; "The failure is silent";
  "which fix to use when"; several three-item lists in a row in the abstract.

**Page budget**
- The PDF is exactly 8 pages. Free space on page 8: about 12 reference lines in the left column and 18 in
  the right, roughly 20 lines of body text. The Pico items need about 12 body lines plus one table row. The
  fixes below need about 30 more. To stay at 8 pages: delete the SMAP / MSL rows of Table VII (duplicates),
  the ESP32-P4 and per-tensor rows of Table IV, the sentence listing TCUQ / HDUQ / SNAP-UQ details, and
  shorten the Doula paragraph to two sentences. That frees about 25-30 lines.

---

## 6. Prioritized fixes

### MUST FIX (wrong or unsupported)

M1. **AUC claim** (abstract, introduction, VII-A). Replace "the area under the ROC curve changes by at most
0.017" with: "the mean area under the ROC curve changes by at most 0.017". In VII-A replace "AUC moves by at
most 0.017, so a check of ranking quality would pass every back end" with: "The mean AUC moves by at most
0.017, and the AUC change of a model does not predict its failure: in the 43 W4A8 runs whose AUC changes by
less than 0.01, the false-alarm rate still rises by 51 pp on average."

M2. **Drift sentence** (VII-E). Replace "as Theorem 2 predicts. The mean excess of the other corrections is
also below delta, but they exceed it in single runs far more often" with: "The mean excess of B2m and Affine
is also below delta, but CODA-J exceeds it on INT8 (+1.5 pp), as expected since drift breaks its
assumption, and all three exceed delta in single draws far more often".

M3. **Dominance is not met; say so** (VII-E and limitations, optionally a 3-row table from 1.4). Add: "Condition
(4) does not hold in this experiment: 11-14 % of normal test windows have a shift above q_hat (1-2 % among
windows that the host accepts), against delta = 1 %. In the block split the share is 1.5-2.5 %, because the
windows come from about 30 blocks. CODA's excess stays negative because the raised threshold removes more
host alarms than these windows add. The observed control is therefore an empirical margin, not a
consequence of Theorem 2." And restate Theorem 2 with the weaker condition
P_test(shift > c, s <= tau) <= P_probe(shift > c).

M4. **In-domain probe source** (VI Splits, IV-B, captions). Replace "assigns 60/10/15/15% to model fitting, the
probe pool, calibration, and held-out normal data" by "... to model fitting, a reserve pool, calibration, and
held-out normal data. In-domain probes are m calibration windows drawn at random and removed from the host
calibration set; the reserve pool is used as an independent probe source in Table V." (Then add the `held`
row to Table V: CODA -0.3 / -2.7 / -1.2 pp, 0 / 5 / 3 % of draws.) Or re-run E4 with the reserve pool.

M5. **Seeds and m** (VI Protocol, Table VII caption). "five training seeds per entity (three for the GRU, two for
the LSTM and for the window and width variants)"; caption: "m = 500 (m = 100 on SMAP and MSL, whose
calibration pools hold 130-260 windows); CODA: largest value over the three back ends shown".

M6. **CODA-conv and the Kendall rule** (IV-C, V-C, VIII). Either report CODA-auto, or replace "We test this on
the probes with Kendall's rank correlation ... and use (1) when the correlation is clearly positive" with
"Kendall's rank correlation between s(Z_j) and D_j on the probes is a partial diagnostic; the results below
use CODA-conv without it (at W4A8 the correlation exceeds 0.1 in 51 % of runs)", and in VIII replace "when the
Kendall check passes" with "at the price of an untestable assumption". Change "valid on average" for
CODA-conv to "within delta on average (+0.3 pp against its own level alpha)".

M7. **Sharpness wording** (abstract, conclusion, VIII Cost). Abstract: "No rule that uses only the two marginal
laws can do better than a union bound with the best split of the budget; two tighter variants use paired
probes or an extra assumption." Conclusion: "... and a marginal-only rule cannot improve on it beyond the
choice of the split." VIII: "... this cost cannot be removed, beyond re-splitting the budget, without
information on the joint law".

M8. **Realignment claim** (abstract, VII-D). Abstract: "while realignment heuristics are unreliable." VII-D:
"The realignment baselines are unreliable: MeanShift fails at W4A8 with every probe source (+5.6 to +8.4 pp),
and Affine, which is within delta with in-domain and VAR(1) probes at alpha = 0.05, reaches +19.2 pp with
AR(1) probes."

M9. **Scope the abstract claims.** "breaks the bound" -> "can break the bound"; add after the LSTM clause
"while standard 8-bit convolutional models on SMD are unaffected (+0.1 pp)"; "stays below delta" -> "stays
below zero with in-domain probes"; "work as well as recorded windows" -> "work nearly as well as recorded
windows on SMD"; "at most delta above the host rate when ... drift apart" -> add "if probe shifts dominate
test shifts"; "a recurrent detector loses 10.2 points" -> "the false-alarm rate of a recurrent
detector rises by 10.2 points".

M10. **Hypothesis outcome and deviations** (end of introduction or start of VIII, 4 sentences). "The proposal
hypothesised a false-alarm rate within alpha + 0.01 on three boards and a recall within 5 pp of per-device
recalibration. The rate target is met on average on every back end. The recall target is met at INT8
(0.9 pp) and on ESP-DL (4.1 pp) but not at W4A8 (7.2 pp) by the union bound; CODA-J and CODA-conv meet it.
Deviations: the STM32 and ESP32-S3 boards and SWaT were replaced by emulation and by SMAP / MSL; 4-bit means
4-bit weights with 8-bit activations."

M11. **All six TODOs**, the commit hash and the confirmed AI disclosure. If the Pico run fails: reword
contribution 1, VI Hardware, VII-H and limitations to "emulation only", and fix the Pico row of
`make_final.py` (latency column) either way.

### SHOULD FIX (weakens the grade)

S1. Confidence intervals: add "(95 % CI, bootstrap over machines)" to the headline numbers in the text
(values in section 4) and one sentence on the method in VI.
S2. Report goal (G1) in absolute terms once: "host 4.8 %, CODA 1.9-4.5 %, bound 6 %; B1 46.4 % at W4A8,
8.2 % on ESP-DL".
S3. One sentence on alpha = 0.01 (numbers in section 4).
S4. Describe W4A8: "weights rounded after training to a 16-level per-channel grid, no quantization-aware
training, stored in an INT8 model"; add quantization-aware 4-bit training to future work.
S5. Medians / shares next to means: "ESP-DL adds 3.3 pp on average (median 0.5 pp; 41 % of runs above
delta)"; "on SMAP the median excess is zero on every back end; the means come from 7-35 % of runs".
S6. Split sizes and blocks (VI): "about 30 calibration blocks (1755-2145 windows) and 30 held-out blocks on
SMD; 2-4 blocks on SMAP and MSL"; and in V-D: "our runs have fewer than 99 blocks, so we use window-level
quantiles and the block theorem does not apply to them".
S7. Per-machine validity: "the mean excess of CODA is above delta on 0 of 28 machines (block split) and 1 of
28 (W4A8, time split); for CODA-J, CODA-conv, B2m and B2 at W4A8 it is 5, 11, 8 and 8".
S8. Budget-matched recall: add "(9.4 pp against recalibration at alpha + delta)" and note that CODA-J's
INT8 recall of 0.73 equals recalibration at alpha + delta.
S9. Drift with synthetic probes: add "with AR(1) probes under drift, 25 % (W4A8) and 15 % (ESP-DL) of draws
are above delta; VAR(1) probes were not run under drift" and fix the guidance paragraph (C20).
S10. Online baseline: "5-6 %"; "12-16 % of runs" (or name the tracker and W = 500); note that recall is
compared at different false-alarm rates.
S11. CODA-PAC: "needs m >= 230 for gamma = 0.1 (500 on our grid)"; use one gamma in IV-C and VI; add
"+infinity if no such k <= m" to Eq. (3).
S12. Captions: "share of runs for B1 and B2, of draws otherwise"; Table V "probes re-drawn, so in-domain rows
differ from Table IV by at most 0.1 pp; INT8 = TFLite per-channel, ESP-DL = ESP32-S3"; Table III units and
what "Mem." is.
S13. Emulation scope: "under emulation" in contribution 1, VII-B and the conclusion; "ONNX Runtime stands in
for a second quantizer; it does not run on microcontrollers"; "4 to 14 times that of TFLite INT8
per-channel".
S14. Terminology: define run, draw, entity; use "back end" for d everywhere; expand PAC; define m_eff or
drop it.
S15. Proposition 1 follow-up sentence: "at least the smallest sum, over all splits alpha' + delta' =
alpha + delta, of ..."; cite the notes for the simulation; drop "in line with Proposition 1" in VII-F.
S16. Bysani: add "(target 0.90)". Doula: soften as in section 5 and align eta with the notes.
S17. Reproducibility: ship aggregated result files and board JSONs; remove the Dockerfile promise or add
one; generate the hard-coded numbers of 1.2 as macros.
S18. Fig. 2: grayscale-safe styles, fewer curves, no points for infinite thresholds.
S19. Remove the unsupported causal clause "since the quantization error accumulates over 64 time steps" or
write "plausibly because".

### NICE TO HAVE

N1. Call `\balance` before the bibliography. N2. Consistent arXiv and page formatting in refs. N3. Recall
column in Table VI. N4. Give the Frechet AUROC (0.72). N5. One sentence on probe-set integrity (the
proposal's "tampered probe set" risk). N6. Block conformal quantile as an extra row, to show what the paper's own block theorem gives with about
30 blocks (expected: an infinite correction at delta = 0.01, which is itself worth one sentence). N7. Drop unused macros; format counts as integers. N8. A delta sensitivity
run (0.02, 0.05) from the caches: minutes of CPU.

---

## 7. Predicted rubric score (draft as it stands, TODOs unfilled)

| Category | Weight | Predicted | One-line reason |
|---|---|---|---|
| Novelty and formulation | 20 | 15 | Real gap and clean formulation; hypothesis never closed; headline effect needs naive 4-bit or special cases |
| Methodology | 20 | 15 | Correct theorems and honest variants; assumptions unverified and unmet in the data; method described differs from method run |
| Experimental design | 25 | 17 | Wide coverage and proper baselines; no CIs, no hardware, mixed seeds, one alpha, tiny NASA pools |
| Analysis and systems insight | 20 | 14 | Good "toolchain, not chip" finding and usable guidance; no latency or energy; overread of AUC and of Theorem 2 |
| Writing and disclosure | 15 | 11 | Clear and plain; TODOs, overclaims in the abstract, undisclosed deviations |
| Total | 100 | **72** | |

With all MUST and SHOULD fixes and a successful Pico 2 W run: about 85-88 (16 / 17 / 22 / 17 / 13). The
fixes cost no new training; M3, S1, S2, S3, S5, S7 use numbers already in this review.

---

## 8. Five hardest defense questions, with model answers

**Q1. Is your shift-dominance assumption true in your own drift experiment?**
No. Measured directly, 11-14 % of normal test windows have a shift above the probe quantile, against a
budget of 1 %. Among windows the host accepts it is 1-2 %. The excess stays negative because raising the
threshold removes more host alarms than those windows add. So the theorem states what is sufficient; the
experiment shows a margin that the theorem does not explain. A weaker condition restricted to
host-accepted windows is closer to the data, and testing it is future work.

**Q2. Standard INT8 on your main model changes the false-alarm rate by 0.1 pp. Where is the problem?**
For a small conv model with TFLite INT8 on SMD there is none, and the paper says so. The problem appears
when the quantizer is coarser or different: ESP-DL (+3.3 pp on average, 41 % of runs above delta), recurrent
models at INT8 (+1.2 to +10 pp), SMAP (7-35 % of runs), and 4-bit weights (+42 pp, naive post-training
rounding). AUC does not flag any of these. The contribution is knowing when the copy is unsafe and having
a correction with a stated condition.

**Q3. If I have in-domain probes I can just recalibrate on them. Why CODA?**
You should recalibrate; the paper recommends it, and it gives 7 pp more recall at 4 bits. CODA is for three
cases: the party that provisions devices has no recorded data (synthetic VAR(1) probes; recalibration on
synthetic scores is meaningless because it needs the score distribution, CODA needs only the shift); the
host operating point must be kept under drift; and stability, since recalibration on 500 windows is above
delta in 8-30 % of draws, depending on the back end, against at most 2 % for CODA.

**Q4. You claim the union bound is optimal, yet CODA-J and CODA-conv beat it. Explain.**
The claim is narrower: if only the two marginal laws are known, no threshold that is safe for every joint
law is lower than a sum of two quantiles (Makarov). CODA-J sees the joint law through paired in-domain
probes, and CODA-conv assumes independence, so neither is "marginal only". Also the optimum is over splits
of the budget; the split (alpha, delta) is one choice, and re-splitting gains about 14 % of the gap in
simulation.

**Q5. None of this ran on a chip. Why should I believe the numbers for real microcontrollers?**
The firmware is the real one: the Cortex-M33 object code is identical to the Pico 2 build (279 of 279
files), and the ESP32-S3 image is the flashable image. Scores depend only on integer arithmetic, which the
emulator executes instruction by instruction; 9,000 scores equal the host reference bit for bit. What
emulation cannot give is time and energy; those come only from the Pico 2 W run [fill in]. The ESP32-P4 and
the STM32 of the proposal were not run at all, and that is stated.

Other likely questions: why 4-bit without quantization-aware training; why only delta = 0.01; why NASA with
two to four calibration blocks counts as evidence; what "valid on average" means for one machine; why the
block quantile of your own theory is not used.

---

## Appendix: snippet for the dominance check (section 1.4)

```python
# per run (npz in results/scores_blocks or scores_time), back end v, 20 draws
s_t, s_c = z["fp32/test_normal"], z["fp32/cal"]
dt = z[f"{v}/test_normal"] - s_t                 # test shifts
dp = z[f"{v}/cal"] - s_c                         # probe shifts
idx = rng.choice(len(dp), 500, replace=False)
tau = conformal_quantile(np.delete(s_c, idx), 0.95)
q = conformal_quantile(dp[idx], 0.99)
full = np.mean(dt > q)                           # P_test(shift > q_hat)
pi = np.mean((dt > q) & (s_t <= tau))            # the term the proof needs
```

AI use: this review was produced by an AI assistant (Claude). All numbers were recomputed from the result
files listed at the top; the student should spot-check them before acting on the review.
