# Second independent review of the final paper (CODA)

Date: Dec 4, 2026 (night). Reviewed: `reports/final/paper.tex` and `paper.pdf` as of commit `4ea3cef`
(8 pages), `gen/*.tex`, `experiments/make_final.py`, `experiments/make_hero.py`, `reports/final/data/*`,
`docs/theory/*.tex`, the proposal, the first review. Nothing was edited except this file.

How it was checked: every page rendered at 110 dpi and read; the paper recompiled into a scratch folder
(8 pages, no undefined reference, citation or macro; three underfull boxes); about 60 numbers recomputed
from `reports/final/data/*.csv.gz` with an independent script, and CODA's excess recomputed from the raw
score caches in `results/scores_blocks` and `results/scores_time`.

Short verdict: the numbers are right. Every macro I recomputed matches. The paper is honest to an unusual
degree. What costs points now is (a) a handful of wording problems left by today's trimming, (b) one wrong
hardware number (flash size), (c) thin systems evidence (one board, no energy), (d) density: a
non-specialist grader will get lost in Sections V and VII-E, and (e) two red TODOs in the PDF.

---

## 1. Reading the PDF as a reader

| Page | What I saw |
|---|---|
| 1 | Fig. 1 works in 5 seconds: "100% false alarms" against "1.5% false alarms". Good in grayscale (hatched host, solid back end). Weak points: the label "tau" in panel (b) is tiny; "FP32" is used in the figure before it is defined (Section III); the figure says "target <= 6%" and the caption says "bound alpha+delta = 6%" (pick one word, see S8). |
| 2 | Clean. Related work is dense but readable. |
| 3 | Fig. 2 is fine and near its first reference. The first line of Theorem 1 is stretched (underfull box, badness 10000, `paper.tex` line 155): large gaps between "(Marginal validity). Assume that (A1)". |
| 4 | Text only, two full columns of theory and setup. This is the page where a TinyML grader stops reading. |
| 5 | Tables I and II sit above their first references. Good. Table II: only one row has a latency; the "Instr." and "Lat." columns are half empty. That is honest, and it also shows how thin the systems part is. |
| 6 | Table III has three numbers per cell in script size ("+41.6 (90) 0.84"). Readable on screen, hard on paper. Tables IV and V are fine. |
| 7 | One stranded line: "to the host but keeps its recall cost." sits alone under Table VI, cut off from its paragraph on page 6. Fig. 3 is legible in grayscale. The label "B2" in the left panel touches the legend entry "B2m". |
| 8 | Two red TODO lines. Reference [22] has stretched word spacing. References are balanced. |

Free space: the paper is not at zero free lines. I added filler before "Reproducibility" in a scratch
copy: 3 extra body lines still give 8 pages, 5 lines give 9. So there are about 3 free lines. Use them
for the MUST fixes below; every other addition needs a cut.

No overfull lines. No em dashes in the source. All floats are within one page of their first reference.

---

## 2. Claim check against the data

### 2.1 Numbers recomputed and found correct

All of these match the text, the right subset, and the right denominator (runs for B1 and B2, draws for
probe methods; B1 `xviol` is 0/1 per run, CODA `xviol` is a share of 20 draws per run).

| Where | Claim | Recomputed |
|---|---|---|
| Abstract, I, VII-A | W4A8 B1 +41.6 pp, rate 46.4%, 90% of runs | 41.55, 46.38, 90.0 |
| Abstract, VII-A | ESP-DL +3.3 pp, rate 8.2%, median 0.5, 41% of runs | 3.33, 8.16, 0.53, 41.4 |
| Abstract | mean AUC change at most 0.017 | max over 7 back ends 0.0174 (W4A8); the MSE model 0.0168, QAT 0.0014 |
| VII-A | 43 W4A8 runs with AUC change < 0.01, rate still +51 pp | 43, 51.1 |
| VII-A | host 4.8%, INT8 4.9%, INT8 back ends at most +0.3 | 4.83, 4.93, 0.3 |
| VII-A (new) | MSE clipping +35.3; QAT +2.2, 41% of runs, 15 of 28 machines, B2 13% | 35.32; 2.21, 41.4, 15, 12.9 |
| VII-A (new) | factor 19; QAT AUC 0.819 against 0.818; CODA at most 3.0% of draws | 41.55/2.21 = 18.8; 0.8194, 0.8180; 3.0 and 0.1 |
| VII-A | SMAP: median 0.0 on every back end, 7 to 35% of runs | 0.00 on all 7; 7 to 35 |
| VII-C | CODA rate 1.9 to 4.5%; excess -0.3, -2.9, -1.4; at most 2.3% of draws | 1.94 to 4.51; -0.31, -2.89, -1.44; 2.3 |
| VII-C | recall gap 7.2 pp (0.61 against 0.68); 9.4 against B2 at alpha+delta | 7.19; 9.42 |
| VII-C | CODA-J INT8 +0.9, 0.73 equals B2+ +0.9, 0.73 | 0.87, 0.727; 0.90, 0.726 |
| VII-C | alpha = 0.01: host 1.7%, B1 +27.1 and +1.4, CODA 0.9 to 1.6%, at most 1.5% | 1.73, 27.10, 1.37, 0.90 to 1.65, 1.50 |
| VII-D | VAR(1) at W4A8 -3.0 pp, 3.9%; recall 0.63 against 0.66 on ESP-DL | -2.97, 3.9; 0.630, 0.655 |
| VII-D | other machine +11.5; uniform +19.7; AR(1) up to 11% | 11.48; 19.72; 10.4 and 11.4 |
| VII-D | 16 of 22 valid in 18 settings | 16 of 22 pools, 18 cells each |
| VII-D (new) | MSL VAR(1) at most +0.6; SMAP W4A8 +1.2, 12% against 4% | +0.64 (INT8); +1.22, 11.6, 4.0 |
| VII-D (new) | binarized: negative everywhere; SMAP W4A8 1.5%; ESP-DL 7% against 4% | max -0.06 (MSL INT8); 1.54; 6.6 and 4.2 |
| VII-E | host 37.1%; B1 +40.7 and +8.7; CODA at least 98.5% of draws; -13.7 pp | 37.10; 40.74, 8.67; 100 - 1.46; -13.66 |
| VII-E | CODA-J INT8 +1.5, 17 machines; recall 0.54 against 0.62 | 1.52; 0.542, 0.622 |
| VII-E | dominance: 11 to 14% and 1.3 to 2.3% (time); 1.5 to 2.5% and 1.0 to 2.2% (block) | 11.4 to 14.1, 1.29 to 2.25; 1.47 to 2.54, 0.99 to 2.21 |
| VII-E (new) | drift, VAR(1): 4.4% and 3.6%; reserve pool 13% and 11%; AR(1) 25% and 15% | 4.43, 3.61; 13.2, 11.1; 25.3, 15.3 |
| VII-E | online: 5 to 6%; recall 71% to 35 to 41%; ACI 7 to 16%; 12 to 16% of runs | 5.4 to 6.1; 70.6, 35.3 to 41.4; 7.0 to 15.7; 12.1 to 15.7 |
| VII-E (new) | floor: 23 to 36% to 2.3 to 3.5%; at most 1.4% of draws; tracker 9 to 13% of runs; recall 31 to 39%, 4 to 5 pp lost | 23.5 to 36.1, 2.26 to 3.46; 1.43; 8.6 to 12.9; 31.5 to 38.9; 3.6 to 4.7 |
| VII-F | delta 0.5% to 5%: recall 0.60 to 0.64, excess negative | 0.603 to 0.644; all negative |
| VII-G | LSTM +10.2, median 1.1, 55% of 56 runs; GRU +1.2, 31% | 10.15, 1.14, 55, 56; 1.22, 31 |
| VII-G | SMAP and MSL: CODA at most -0.9 pp, up to 6% of draws | -0.93; 6.2 |
| Fig. 1 | machine-3-11: 100% copied, 1.5% CODA, m = 500 | 1.000, 0.0154, 500 (host itself 3.3%) |
| IV-C, V-B | rank 499 against 496; gamma about 0.44; m at least 230 | by hand with the binomial: correct |
| II | Doula slack 0.13 | 2 sqrt(log 80 / 1000) = 0.132 |
| VII-B, VII-H | 4500 and 1500 identical scores; Pico 11.2 ms at 150 MHz; arena 15 to 16 KiB | 9 x 500 per target, 3 x 500; 11.20; 14.9 and 16.0 |

I also recomputed CODA from the raw score caches with my own random draws: block split -0.35 / -2.88 /
-1.44 pp, time split -1.01 / -13.62 / -5.92 pp. Same as the paper.

Dockerfile and CI statement: `Dockerfile`, `scripts/reproduce.sh` and `.github/workflows/ci.yml` exist.
The CI job regenerates `gen/` from `reports/final/data` and runs `git diff --exit-code` on it (the budget
figure is excluded because of fonts). The sentence in the paper says "compare the tables and numbers byte
for byte", which is exactly what the scripts do. Correct as worded.

### 2.2 Mismatches, ambiguous wording, overclaims

**F1. Flash size of the Pico 2 W is from a different build (wrong number).**
Table II, row "Pico 2 W (real)", Flash 202, and Section VII-H "The firmware occupies 202 KB of flash."
`make_final.py: flash_sizes()` reads this from the row "Pico 2 build, for comparison: 206,432 B" of
`docs/emulation.md`. That is the plain Pico 2 build. The board was flashed with the `pico2w_debug` build
(`docs/emulation.md`, "Real Pico 2 W run"). Its image on disk,
`firmware/rp2350/.pio/build/pico2w_debug/firmware.bin`, is 247,104 bytes, about 241 KiB. So the number in
the paper is about 16% too low for the firmware that actually ran. Also the unit: the table says KiB, the
text says KB.

**F2. CODA-PAC is defined, listed as run, recommended, and never reported.**
Section VI: "From the CODA family we run CODA, CODA-PAC, CODA-J, and CODA-conv." No table, figure or
sentence gives a CODA-PAC result. The macros exist and are unused: `\nPacViol` = 2.0% of draws above
delta and `\nPacRec` = 0.60 (W4A8, m = 500; CODA: 2.3% and 0.61). This is a dangling item from the trim.

**F3. The online floor: recall is compared with the wrong partner.**
"the rate under drift falls from 23 to 36% (CODA) to 2.3 to 3.5% ... Recall is not protected: window
recall is 31 to 39%, 4 to 5 pp below the tracker alone." The false-alarm rate is compared with CODA, the
recall with the tracker. Against CODA the recall falls from 54 to 70% to 31 to 39% (macros
`\nFloorCodaRecMin`, `\nFloorCodaRecMax` exist and are unused). A reader must be told this in the same
sentence, or the paragraph reads as a free 10-fold cut in false alarms.

**F4. "In-domain" probes under drift: the discussion sentence is too broad.**
Section VIII: "CODA kept at least 95% of draws within delta with in-domain or VAR(1) probes, and AR(1)
probes were weaker." Section VII-E of the same paper says reserve-pool probes, which are real windows of
the same machine, leave 13% and 11% of draws above delta. So with independent real probes the share
within delta is 87 to 89%, not 95%. The 98.5% holds only for probes drawn from the calibration windows.
Related: Section VII-D says reserve-pool probes "behave like probes drawn from the calibration windows".
In Table IV the mean is similar (-2.7 against -2.9 pp), but the share of draws above delta is double (5%
against 2% at W4A8, 3% against 1% on ESP-DL).

**F5. Recall target: the same evidence gets two verdicts.**
Section VIII: "is borderline on ESP-DL (4.1 pp, CI [2.7, 5.7]) ... it is met after fine-tuning (3.6 pp,
CI [2.1, 5.6])". Both intervals cross 5 pp. Either both are "met on the point estimate" or both are
"borderline".

**F6. The dominance condition in the paper is not the one in the notes.**
Paper, Eq. (4): P_test(shift > c, s <= tau) <= P_probe(shift > c). Notes, `docs/theory/theory.tex`,
Eq. (dom): P_test(shift > c) <= P_probe(shift > c), the stronger, unconditional form. The proof in the
notes goes through word for word with the paper's weaker condition (the only step that uses dominance is
"pi(q) <= P_probe(shift > q)", and pi(q) is exactly the left side of the paper's Eq. (4)). So the paper's
theorem is correct and slightly stronger than what the notes state. But the paper says "Proofs ... are in
the theory notes", and the notes do not state this version. `drift_variant.tex` already uses the paper's
wording ("host-accepted windows"). Fix the notes, not the paper.

**F7. Small factual nits.**
- Section V-D: "a finite block-level correction needs delta >= 2.9%". With 33 blocks the condition is
  delta >= 1/34 = 2.94%. A delta of 2.9% is not enough. Write "about 3%".
- Abstract: "standard 8-bit convolutional models are unaffected (+0.1 points)". The plural covers four
  INT8 back ends; their largest mean excess is +0.3 pp (`\nBintMax`). +0.1 is TFLite per-channel only.
- Section VII-E: "In the block split the two shares are ..., since the probes come from only 27 to 33
  blocks." This cause was not tested. Write "plausibly because".
- Section VII-D: "makes the mean excess negative on every back end of both datasets". The binarized
  probes were run on three back ends (INT8 per-channel, W4A8, ESP-DL S3), not seven.
- Section VII-D: "Of 22 generators". The 22 pools include raw and rescaled other-machine windows and two
  parameter sweeps. "22 probe sources" is more accurate.
- Section VII-E: "lowers the false-alarm rate under drift from 37.1% to 5 to 6%". 37.1% is the host
  rate. The back end with the copied threshold is at 37.7 to 77.8%. Say "from 37.1% (host)".
- Table VI caption: "largest mean excess over the three back ends". For the GRU and LSTM rows the code
  uses two (INT8 per-channel and W4A8). With per-tensor INT8 included the LSTM cell would read -2.1, not
  -2.2. Harmless, but the caption should say "over the back ends shown".
- Metric definition: the "excess" of every probe method subtracts the host rate at the threshold from
  the full calibration set, while CODA's own tau comes from the calibration set minus the probes. I
  recomputed with the same tau on both sides: the mean changes by at most 0.04 pp and the share of draws
  by at most 0.7 points. No effect on any claim. One clause in Section VI would close the gap (optional).
- `PicoSame == PicoTotal` and `PicoEmuSame == PicoEmuTotal` are not asserted in `make_final.py`, while
  the text says "all 4500". True today (4500 of 4500); add the two asserts so it cannot go stale.

### 2.3 Theory check

- Lemma 1, Theorem 1 and its proof: correct and identical to the notes.
- Proposition 1 (Makarov): correct for continuous marginals; the follow-up sentence ("at least the
  smallest sum over all splits") is the right reading. The notes back "gained little" (14% of the gap in
  simulation T5).
- Theorem 2: correct. See F6 for the notes. The PAC rank formula and the binomial argument are right.
- Theorem 3 (CODA-J): matches the notes, including "tau_J <= tau + q for the same probes".
- Theorem 4 (CODA-conv): matches the notes. I re-derived the rank argument (separate permutations of the
  score index and the shift index); it is sound.
- "The threshold max(tau_d, u_t) ... raises an alarm only where CODA does, so every bound on CODA's
  false-alarm rate carries over": exactly right, and it is Proposition "Inheritance" plus the corollary
  in `drift_variant.tex`. It holds pointwise for any u_t, so it covers (G1), (G2) and the PAC version.
  Two precision points: it covers upper bounds only (write "every upper bound"), and it says nothing
  about recall, which the paper states.

### 2.4 References

All 28 citations resolve. Plausibility flags only: [28] (Wu and Keogh) has no page range; [22] is badly
spaced; six key related works are 2026 arXiv preprints or a workshop poster ([11], [12], [14], [15],
[16]), which is fine but expect the question "is the closest prior work peer reviewed?". [10] and [13]
are.

---

## 3. Internal consistency after the trim

Fixed since the first review (do not touch): M1 to M10 of `docs/review_final_paper.md` are all in the
text; S1 to S10 and S12 to S19 are done; the Pico run filled the hardware TODOs; the Dockerfile exists.
S11 (CODA-PAC) is only half done, see F2.

Left over from the trim:
1. CODA-PAC without results (F2).
2. Kendall: Section IV-C introduces "Kendall's rank correlation" as "only a partial diagnostic" that is
   not used, and Section VII-C then quotes it. It costs four lines for something the paper does not use.
   Shorten (see cut C1).
3. The multiplicative quantile tracker appears in Section VII-E without a definition. Section VI
   (Methods) describes only the sliding quantile and ACI.
4. Table VI is titled "Other detectors and settings" and Section VII-G "Other Detectors, Settings, and
   Datasets", but the table now has detectors only.
5. Source comments are stale: line 7 of `paper.tex` ("the real Pico 2 W run (6 places)") and the comment
   block in VII-H. Not visible in the PDF. Delete before making the submission zip.
6. Abstract against Section VIII: the abstract gives the 7.2 pp recall cost; Section VIII adds that it is
   3.6 pp after fine-tuning. Consistent.
7. Abstract against VII-E: the abstract promises "at most delta above the host rate under drift if probe
   shifts dominate"; VII-E says the condition is not met. Consistent and honest.
8. Proposal against paper: the deviations list covers boards, SWaT, INT4. Not listed: alpha = 0.1 was
   promised and appears only inside the generator study; "three model sizes" were run but are one
   sentence. Minor.

---

## 4. Grade

Graded as the instructor of an edge AI / TinyML course would, on the PDF as it stands tonight.

| Rubric item | Weight | Score | Why |
|---|---|---|---|
| Novelty and formulation | 20 | 17 | A real, well-posed gap with two formal goals (G1, G2) and a clear closest-work comparison. The method itself is a union bound plus one conformal quantile, and the sharpness result is a classical theorem, so the novelty is in the problem and the measurement more than in the mathematics. The hypothesis is closed honestly. |
| Methodology | 20 | 17 | Four correct theorems, proofs in the notes, honest variants and a PAC option. The assumptions are measured and not met, which the paper says; the notes state a different dominance condition than the paper (F6); CODA-PAC is defined and not evaluated (F2). |
| Experimental design | 25 | 21 | Seven back ends, three datasets, four detectors, four baselines, 22 probe sources, a budget and a delta study, bootstrap intervals, stronger 4-bit models. Weak points: one physical board, 2 to 3 seeds for some settings, 2 to 4 calibration blocks on SMAP and MSL, one fine-tuning recipe, a post hoc repair for SMAP. |
| Analysis and systems insight | 20 | 16 | "Toolchain, not chip" is a real systems finding, and the "which fix to use" paragraph is useful. For this course the systems side is thin: latency on one board, no energy, no latency comparison between runtimes, a wrong flash number (F1), and two free systems numbers left unused (33 s to measure a correction, 1.11 cycles per emulated instruction). |
| Writing and disclosure | 15 | 12 | Plain, careful English and a full disclosure section. Two red TODOs are still in the PDF, the text is very dense (Sections V and VII-E), several terms are used without definition, and Table III is hard to read. |
| **Total** | 100 | **83** | |

Predicted band: A- (low). With the MUST list below and the two TODOs filled: about 87. With a clean
ESP32-S3 run (two runtimes, measured latency, an energy estimate) and the top SHOULD items: 91 to 93.
Above 95 needs all of that plus a paper that a non-specialist can follow in one read; the remaining gap
is density and the single-recipe, post hoc items, which cannot be fully removed by Dec 15.

---

## 5. What stands between this paper and 95

### MUST fixes

**M1. Remove the two red TODOs.** Put the commit hash in "Reproducibility" and delete "[TODO: Student to
confirm before submission.]" once you have read and agree with the disclosure. Delete the stale comments
(line 7, the VII-H comment block).

**M2. Correct the Pico flash size (F1).** Run
`arm-none-eabi-size firmware/rp2350/.pio/build/pico2w_debug/firmware.elf`, add a row "Pico 2 W build
(flashed)" with text + data to the size table in `docs/emulation.md`, point `flash_sizes()` at that row,
regenerate. In VII-H replace
> The firmware occupies \nPicoFlash\,KB of flash.

with
> The flashed image occupies \nPicoFlash\,KiB.

(Expect about 241 KiB instead of 202.) Zero extra lines.

**M3. Report CODA-PAC or stop saying it was run (F2).** In VII-F replace
> CODA and CODA-J need $m\ge\nMinM$, and CODA-PAC needs $m\ge\nMinMPac$.

with
> CODA and CODA-J need $m\ge\nMinM$, and CODA-PAC needs $m\ge\nMinMPac$; at $m=\nMMain$ it has \nPacViol\% of draws above $\delta$ and a recall of \nPacRec, close to CODA.

Plus one line. Paid by cut C1.

**M4. Give the recall of the floor against CODA (F3).** Replace
> Recall is not protected: window recall is \nFloorRecMin--\nFloorRecMax\%, \nFloorLostMin--\nFloorLostMax\pp{} below the tracker alone.

with
> Recall is not protected: window recall falls from \nFloorCodaRecMin--\nFloorCodaRecMax\% (CODA) to \nFloorRecMin--\nFloorRecMax\%, \nFloorLostMin--\nFloorLostMax\pp{} below the tracker alone.

Half a line; fits in the free space.

**M5. Fix the drift sentence in "Which fix to use" (F4).** Replace
> CODA kept at least \nDriftVarOK\% of draws within $\delta$ with in-domain or VAR(1) probes, and AR(1) probes were weaker.

with
> CODA kept at least \nDriftVarOK\% of draws within $\delta$ with probes drawn from the calibration windows or from VAR(1); reserve-pool and AR(1) probes were weaker (Section~\ref{sec:results}).

Same length.

**M6. One verdict for the recall target (F5).** Replace
> it is met after fine-tuning (\nQatRecall\pp, CI \nQatRecallCI) and by CODA-J and CODA-conv.

with
> after fine-tuning it is \nQatRecall\pp{} (CI \nQatRecallCI), again borderline; CODA-J and CODA-conv meet it.

Same length.

**M7. Make the notes state the theorem the paper states (F6).** In `docs/theory/theory.tex`, Theorem
"Device matches host", replace the dominance display by
`P_{\mathrm{test}}(\Delta(X)>c,\ s(X)\le\tau)\le P_{\mathrm{probe}}(\Delta(Z)>c)\quad\forall c,` and the
words "which holds with equality if P_probe = P_test" by "which holds if P_probe = P_test". The proof needs
no change. Rebuild `theory.pdf`. No paper lines.

**M8. The ESP32-S3 run tomorrow must show four things, and the text must follow.**
1. Scores on the real chip equal the reference bit for bit: TFLM with ESP-NN against host TFLite (4500 of
   4500) and ESP-DL against the esp-ppq simulator, one window at a time (1500 of 1500). If they are not
   identical, report the count and the change in the correction; do not hide it.
2. Measured latency in ms for both runtimes on the same chip. The emulator predicts a large gap (10.05 M
   against 0.36 M instructions). A measured "ESP-DL is N times faster than TFLM on the same board, and it
   is the back end whose threshold breaks" is the single best systems sentence the paper can gain.
3. Flash and memory of the flashed images (same care as M2).
4. An energy number per inference, labeled as an estimate (datasheet current times measured latency).
Then update: Table II (two rows), the abstract ("on a Raspberry Pi Pico 2 W and an ESP32-S3"), contribution
(i), Section VI "Hardware targets", VII-B ("Under emulation" becomes "on both boards and under
emulation"), the deviations sentence ("of the three planned boards the STM32 was replaced by emulation"),
the last limitation ("latency on two boards; energy is an estimate"), and the conclusion. Budget: about 4
lines. Paid by cuts C2 and C3.

### SHOULD fixes (ranked by expected gain per line)

**S1. Use the two free systems numbers (plus 1.5 lines, cut C2).** In VII-H, after the latency sentence,
add
> This is \nPicoCyclesPerInstr{} clock cycles per emulated instruction, so the instruction counts of Table~\ref{tab:hw} are a fair proxy for time on this core. Measuring one correction (\nHwProbes{} probes over USB serial) takes \nPicoProbeSeconds\,s per back end.

Both macros exist and are unused. This is the provisioning cost of the method, which is the systems
question the instructor will ask.

**S2. Define the tracker and untangle the B3 sentence (zero net lines).** Replace
> As a label-free online baseline (B3), the back end uses the $(1-\alpha)$ quantile of its own last \nOnlineWindow{} scores, or ACI~\cite{gibbs2021} driven by its own alarms, on the host calibration scores or on its own last \nOnlineWindow{} scores.

with
> The label-free online baselines (B3) run on the back end: a sliding $(1-\alpha)$ quantile of its last \nOnlineWindow{} scores; ACI~\cite{gibbs2021}, which moves the level after each alarm; and a tracker that multiplies the threshold by $e^{g(a_t-\alpha)}$, where $a_t$ is 1 after an alarm and 0 otherwise.

**S3. Reserve pool wording (zero net lines).** Replace
> Reserve-pool probes, which share no block with the calibration windows, behave like probes drawn from the calibration windows.

with
> Reserve-pool probes, which share no block with the calibration windows, give the same mean excess but about twice the share of draws above $\delta$.

**S4. Abstract precision (zero net lines).** Replace "while standard 8-bit convolutional models are
unaffected ($+$\nBint{} points)" with "while standard 8-bit convolutional models are unaffected (at most
$+$\nBintMax{} points)".

**S5. Two honest words in VII-E and V-D (zero net lines).** "since the probes come from only" becomes
"plausibly because the probes come from only". "needs $\delta\ge\nBlockDeltaMin\%$" becomes "needs
$\delta$ of about 3\%" (or format the macro with a ceiling).

**S6. Say that the SMAP repair came after the failure (zero net lines).** In Limitations replace
> the validity of VAR(1) probes is an empirical average on three datasets and needed binarized channels on SMAP, a repair tested on SMAP and MSL only.

with
> The validity of VAR(1) probes is an empirical average on three datasets. On SMAP it needed binarized channels, a repair that we chose after seeing the failure and tested on SMAP and MSL only.

In VII-D replace "on every back end of both datasets" with "on the three back ends tested, on both
datasets".

**S7. Plain-language definitions at first use (plus 1 line, cut C3).** In the introduction replace
> bounds the false-alarm rate at a chosen level $\alpha$ when calibration and test data are exchangeable

with
> bounds the false-alarm rate at a chosen level $\alpha$ when calibration and test data are exchangeable (their order carries no information, as for independent draws from one distribution)

and replace "A union bound gives a false-alarm rate of at most $\alpha+\delta$." with "The two error
budgets add up (a union bound), so the false-alarm rate is at most $\alpha+\delta$."

**S8. Fig. 1 and its caption use one word (zero lines).** Caption: "(bound $\alpha+\delta=6\%$)" becomes
"(target on average: $\alpha+\delta=6\%$)". The 6% is a bound on the average over calibration sets and
probe draws, not for this one machine and draw. Also enlarge the "tau" label in panel (b).

**S9. Table VI and Section VII-G titles (zero lines).** Caption: "Other detectors, SMD, block split ...
CODA: largest mean excess over the back ends shown". Section title: "Other Detectors and Datasets".

**S10. "every upper bound" (zero lines).** "so every bound on CODA's false-alarm rate carries over"
becomes "so every upper bound on CODA's false-alarm rate carries over".

**S11. Units and one underfull line (zero lines).** Use KiB in VII-H (done by M2). Theorem 1: write
"Assume (A1): $(S_1,\dots,S_n,S)$ is exchangeable, and (A2): ..." or allow a break so the first line is
not stretched.

**S12. Readability of Table III (zero lines).** Put the recall in italics or after a slash, and say so in
the caption ("excess (share) / recall"). Three bare numbers per cell are hard to scan.

**S13. Deviations (plus half a line, only if space).** Add "and $\alpha=0.1$ is reported only in the
generator study" to the deviations sentence.

**S14. Asserts (no paper lines).** Add `assert same == tot` for the Pico row and for
`PicoEmuSame == PicoEmuTotal` in `make_final.py`.

### Named cuts

- **C1 (saves about 2 lines).** Section IV-C: replace "Kendall's rank correlation between $s(Z_j)$ and
  $D_j$ on the probes is only a partial diagnostic, and our results use CODA-conv without it." with "This
  assumption cannot be tested without in-domain data." In VII-C replace "where Kendall's correlation
  exceeds \nKendallMax{} in \nKendallFourShare\% of runs" with "where the rank correlation between probe
  score and shift exceeds \nKendallMax{} in \nKendallFourShare\% of runs".
- **C2 (saves about 1.5 lines).** Section VII-G: delete ", plausibly because the quantization error
  accumulates over the unrolled time steps". It is a guess and the sentence is complete without it.
- **C3 (saves about 1.5 lines).** Section VII-A: delete the last sentence "The failure thus depends on the
  data as well as on the back end." and in VII-B delete "The correction can therefore be measured on any
  chip of a back end or on an exact simulator." only if the ESP32 text needs the room; the same point is
  made in Section IV-A.
- **C4 (saves 1 line, if needed).** Related work: delete "(target 0.90)" and "TinyML uncertainty
  methods~\cite{lamaakal2025tcuq} also calibrate on the deployed model." Do this last; it drops a
  reference.

### Fine as it is; do not touch

- The abstract's structure and its hedges ("can break", "suggests", "on SMD", "if probe shifts dominate").
- Fig. 1 as the opening, including "one SMD machine with a large shift ... the mean excess over all
  machines is 41.6 pp". This is the honest way to show an extreme case.
- The paragraph "Are the assumptions of Theorem 2 met? No." It is the strongest paragraph in the paper.
- The limitations paragraph (simulator caveat, trusted probe source, privacy of second-order statistics,
  pilot on the fine-tuning recipe, 30 windows on SMAP).
- "Which fix to use": recommending recalibration when it applies makes the paper credible.
- The stronger 4-bit models paragraph: numbers correct, the host-keeps-its-model design is stated.
- Theorems 1 to 4 and the proof sketch of Theorem 2.
- The Dockerfile and CI sentence.
- Table I, Table IV, Table V, Fig. 2, Fig. 3.
- The related-work comparison with Doula ("As we read [10]").

---

## 6. Oral defense: the 8 hardest questions

**Q1. Your own paper says the assumptions of your theorems are not met. Then what do the theorems give
me?**
They say what is sufficient, and they tell me what to measure. I measured it: under drift 11 to 14% of
normal windows have a shift larger than my correction, where the budget is 1%; among windows the host
accepts it is 1.3 to 2.3%. The false-alarm excess still stays negative because raising the threshold
removes more host alarms than those windows add. So on real data the control is an empirical margin. I
say this in the paper instead of claiming the theorem explains it. Point at: Section VII-E, the paragraph
"Are the assumptions of Theorem 2 met?", and Table V.

**Q2. Standard INT8 changes the rate by 0.1 points, and proper 4-bit training cuts your 41.6 points to
2.2. Is there a problem left?**
For a small convolutional model with TFLite INT8 on SMD there is none, and I say so. The problem remains
in four places: ESP-DL (+3.3 points, 41% of runs above the budget), recurrent models at INT8 (+10.2 for
the LSTM), SMAP (up to 35% of runs), and even fine-tuned 4-bit weights (41% of runs, 15 of 28 machines
above the budget, three times the share of full recalibration). AUC flags none of them. The contribution
is knowing when the copy is unsafe and a one-number fix. Point at: Table I and Section VII-A.

**Q3. If I have normal data, I recalibrate on the device scores. Why would I use CODA?**
You should recalibrate, and the paper recommends it: it has 7 points more recall at 4 bits. CODA is for
three cases. First, the party that programs the chips has no recorded data: recalibration needs scores
that follow the test distribution, CODA only needs the shift, so synthetic VAR(1) probes work. Second,
drift: recalibration has no bound relative to the host, CODA has one under a stated condition. Third,
stability: recalibration on 500 windows is above the budget in 8 to 30% of draws depending on the back end, CODA in at most 2.3%.
Point at: Table III, Table IV, "Which fix to use".

**Q4. You have one real board. Why should I believe anything about microcontrollers, and where are
latency and energy?**
The scores depend only on integer arithmetic. The Pico 2 W gives the same 4500 scores as the emulated
Cortex-M33 and as the host, bit for bit. So the false-alarm results are properties of the model and the
toolchain, not of the chip. What emulation cannot give is time and energy. Latency is measured on the
Pico: 11.2 ms per window at 150 MHz, 1.11 clock cycles per emulated instruction. Energy is not measured;
I have no power meter. [After tomorrow: add the ESP32-S3 latency for both runtimes and the datasheet
energy estimate.] The STM32 and the ESP32-P4 were not run, and that is stated. Point at: Table II.

**Q5. With synthetic probes you have no guarantee, and on SMAP you changed the generator after it failed.
Is that not tuning on the test set?**
Yes, it is post hoc, and the limitations say the repair was tested on SMAP and MSL only. The honest
summary: VAR(1) probes worked on SMD (3.9% of draws above the budget against 2.2% with real windows),
worked on MSL, and failed on SMAP at 4 bits because most channels are 0/1 commands and Gaussian probes
are not. Making the probes binary on those channels fixed it. The lesson is that probes must match the
type of the inputs. A guarantee for synthetic probes is future work, and the dominance condition cannot
be checked without real data. Point at: Table IV and the end of Section VII-D.

**Q6. Under drift your real reserve-pool probes fail in 13% of draws but synthetic VAR(1) probes in 4%.
How can fake data beat real data?**
I did not analyze the cause, so I only state what I see. VAR(1) probes give a larger correction (mean
excess -14.6 points against -11.4 for the reserve pool), so they are more conservative. The reserve pool
is also the smallest pool (10% of the blocks), so 500 probes come from fewer blocks and the correction
varies more between draws. Probes drawn from the calibration windows are the best (1.5%). The message is
that the margin depends on the probe source, which the paper says in that paragraph. Point at: Section
VII-E, last sentence of the assumptions paragraph.

**Q7. You say the union bound cannot be improved, and then CODA-J and CODA-conv improve on it. And what
does "valid on average" mean for one machine?**
The claim is narrow. If a rule only knows the distribution of scores and the distribution of shifts
separately, no safe threshold is lower than a sum of two quantiles (Makarov's theorem). CODA-J sees the
two together through paired real probes, and CODA-conv assumes they are independent, so neither is in
that class. "Valid on average" means the mean over calibration sets and probe draws is within the budget;
a single machine can be above it. For a statement about one back end I need the PAC rank: rank 499
instead of 496 of 500, which holds with probability 90% over the probes if dominance holds. Point at:
Proposition 1, Theorem 2, Section V-D.

**Q8. Your windows overlap, you have about 30 calibration blocks, 2 to 4 on SMAP, and 2 seeds for the
LSTM. How solid are the statistics? And is the online floor worth anything if recall drops to 31 to 39%?**
The windows are dependent, so the i.i.d. assumption fails; a block-level quantile would need about 99
blocks for a 1% budget and I have 33, so I use window-level quantiles and say that the block theorem does
not cover them. The intervals are a bootstrap over the 28 machines, which is the honest unit. SMAP and
MSL are weak evidence (as few as 30 windows set the threshold), and I label them so. On the floor: it is
a different operating point, not a better one. It cuts false alarms under drift from 23 to 36% to 2 to
4% and stays tied to the host, but recall falls from 54 to 70% to 31 to 39%. I would use it only where a
false alarm is much more costly than a miss. Point at: Section V-D, Section VI "Protocol", Section VII-E
last paragraph.

---

## 7. Writing: hard sentences and plainer versions

No em dashes found. Jargon that is never defined: exchangeable, union bound, marginal law and joint law,
"vacuous", esp-ppq, straight-through estimator, QEMU. "FP32" is used in Fig. 1 before Section III defines
it. "INT8" is used in Section II before Section VI.

| Where | Hard sentence | Plainer |
|---|---|---|
| Abstract | "On average, the false-alarm rate is then at most alpha+delta under exchangeability, and at most delta above the host rate under drift if probe shifts dominate test shifts; no rule that uses only the two marginal laws improves on this beyond the split of the budget." | "If calibration, probe and test data follow the same distribution, the average false-alarm rate is at most alpha+delta. If the data drift, it is at most delta above the host rate, provided the probes shift at least as much as the test windows. A rule that sees scores and shifts only separately cannot do better, except by dividing the budget differently." |
| II | "so the variant is vacuous for alpha <= 0.13 at our probe budget" | "so this variant gives no usable bound for alpha <= 0.13 with 500 probes" |
| III | "which exceeds alpha as soon as the shift is positive on windows whose score lies just below tau" | "which can exceed alpha when the back end raises the scores of windows that were just below tau" (the original "as soon as" is also too strong: the rate can stay at or below alpha if the host rate has slack) |
| IV-A | "Adding the quantile is enough because an alarm of the back end requires s > tau or Delta_d > q_d." | "This works because the back end can only raise an alarm at tau_d if the host score is above tau or the shift is above q_d." |
| V-A | "A method that knows only the two marginal laws, as with out-of-domain probes, can therefore improve on (1) only through the split" | "With out-of-domain probes we learn the distribution of scores and the distribution of shifts, but not how they go together. Then the only possible gain over (1) is a different division of alpha+delta between the two." |
| V-B | "where both rates are taken under P_test, given tau and the probes" | "where both rates are probabilities over the test window, for fixed tau and probes, and the expectation is over the probes" |
| V-D | "We call a method valid on average when its mean excess over all runs and probe draws (Section VI) is at most delta, also when its own level is alpha." | "We call a method valid on average when its mean excess over all runs and probe draws is at most delta. We use the same test for methods that aim at alpha." |
| VI Methods | the B3 sentence | see S2 |
| VII-E | "under i.i.d. probes and condition (4) the latter share would be at most delta = 1% on average" | "if the probes were independent and condition (4) held, this second share would be at most 1% on average" |
| VII-E | "The floor makes online adaptation safe relative to the host but keeps its recall cost." | "With the floor, online adaptation can never raise more false alarms than CODA, but it still misses long anomalies." |
| VIII | "Condition (4) cannot be verified without in-domain data, the validity of VAR(1) probes is an empirical average on three datasets and needed binarized channels on SMAP, a repair tested on SMAP and MSL only." (three statements joined by commas) | "Condition (4) cannot be verified without in-domain data." then the two sentences of S6 |
| VIII | "For a bound on a single back end the PAC rank is the choice in theory." | "If the bound must hold for one given back end, not only on average, use the PAC rank; we did not need it in practice." |
| IX | "by the host rate plus delta under shift dominance" | "by the host rate plus delta when the probe shifts are at least as large as the test shifts" |

Where a non-specialist gets lost:
1. Section V as a whole. Four theorems in one and a half columns with no plain summary. Add nothing;
   instead make sure the first sentence under each theorem says in words what it buys (Theorem 1 and 2
   already do; Theorem 4 does not: "CODA-conv keeps level alpha without spending delta, if the shift does
   not grow with the score").
2. Section VII-E, last paragraph. Five ranges in six lines. After M4 it is correct; read it aloud once and
   check that each range has its method named next to it.
3. "Runs" against "draws". Defined once in Section VI and used correctly everywhere I checked. Keep the
   table captions as they are.
4. Table III. See S12.
