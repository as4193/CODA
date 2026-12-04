# Paper vs. deck consistency check (Dec 4, 2026)

Paper: `reports/final/paper.tex` (after the second review) with `gen/numbers.tex`, `gen/hero_numbers.tex`, `gen/tab_*.tex`.
Deck: `themes2/startup/make_slides.py` -> `CODA_startup.pptx`, copied to `CODA_final.pptx` (14 slides, design unchanged).
The full per-macro list (slide, where, text, macro, value) is the generated `numbers_used.md`; this file adds the verdicts.

## Summary

- Numbers checked: 175 (160 macro uses + 15 values read from the generated tables), plus 3 hand-typed results/settings found in strings.
- Value mismatches against `numbers.tex`: 0. Every result is read at build time, so the rebuild picks up the current values (the Pico flash size already shows 241).
- Quantity mismatch (right number, wrong quantity): 1 (slide 13), fixed.
- Claims the paper no longer supports or contradicts: 3 (trained 4-bit "met" on slides 12 and 14; "other allowances are future work" on slide 11), fixed.
- Wording stronger or looser than the paper: 11, fixed.
- Hand-typed numbers converted to macro lookups: 3 (slide 11: "500 probes", "5%", "1% allowance").
- Paper results missing from the deck, added to the Q&A bank: 4.
- Not changed (reported only): 5 items, see "Left as is".

## Step 2: numbers

Verdict key: OK = value equals the macro/table and the wording describes the same quantity. All values equal the macros (they are read by the generator); the verdict column is about wording.

| Slide | Where | Number(s) | Source | Paper quantity | Verdict |
|---|---|---|---|---|---|
| 2 | slide, notes | 64 min, 38 sensors | `WindowLen`, `Channels` | 64 time steps, 38 channels | OK (the paper says "time steps"; SMD is sampled once a minute, which the paper does not state) |
| 2 | slide, notes | 5% | `BoundPct` − δ | α = 0.05 | OK |
| 2 | notes | 30 KB | `ModelKb` | INT8 model size | OK |
| 3 | slide, notes | 100% | `HeroFarCopied` | one machine (machine-3-11), W4A8, copied τ | WORDING: slide did not say "this machine". Fixed |
| 3 | slide, notes | ≤ 0.017 | `AUC` | change of the MEAN AUC | WORDING: "mean" was missing. Fixed |
| 3 | notes | 46.4% over 28 machines | `BfourbitFar`, `Machines` | mean rate at W4A8 | OK |
| 3 | notes | 43 runs, 0.01, 51 points | `AucSmallRuns`, `AucSmall`, `AucSmallExcess` | W4A8 runs, rise "on average" | WORDING: "4-bit" and "on average" were missing. Fixed |
| 4 | chart | +0.1, +2.2, +2.8, +3.3, +10.2, +41.6 | `Bint`, `QatB`, `Bsmap`, `Bespdl`, `LstmInt`, `Bfourbit` | mean excess of B1 in pp | OK |
| 4 | slide, notes | 15 of 28 machines | `QatBMach`, `Machines` | machines with mean excess above δ after fine-tuning | OK |
| 4 | notes | 41% of runs (ESP-DL); +1.2 to +10.2 | `BespdlViol`, `GruInt`, `LstmInt` | runs above δ; GRU and LSTM at INT8 | OK |
| 4 | notes | 35.3; 19 times; 2.2 (1.0 to 3.6); 41% of runs | `MseB`, `QatFactor`, `QatB`, `QatBCI`, `QatBViol` | stronger 4-bit models | OK |
| 4 | notes | 0.819 vs 0.818 | `QatAuc`, `QatAucHost` | mean AUC | OK |
| 4 | notes | at most 3.0% of probe picks | `WfourCodaViolMax` | draws above δ, both models | OK |
| 4 | notes | 3.6 points | `QatRecall` | mean recall gap, CI reaches 5.6 | WORDING: "only 3.6" -> "3.6 on average". Fixed |
| 4 | notes (new) | 7 to 35% of runs | `BsmapViolMin/Max` | SMAP: share of runs above δ (median excess 0) | added |
| 5 | slide, notes | 5%, 1%, 6% | `BoundPct`, δ | settings | OK |
| 6 | slide, notes | 4500 / 4500 | `HwArmSame`, `PicoEmuSame/Total` | bit-identical scores | OK |
| 6 | slide, notes | 4–14× | `ShiftRatioMin/Max` | mean shift ESP-DL vs TFLite INT8, on the 3 hardware machines | OK |
| 6 | notes | 279 of 279 files; 1500 of 1500 | `PicoObjects`, `HwEspDlSame` | object files; ESP-DL vs simulator | OK (279 is a macro but is not quoted in the paper text) |
| 7 | slide, notes | 500 probes; at least 99 | `MMain`, `MinM` | m; smallest m for δ = 0.01 | OK |
| 7 | notes | 100% -> 1.5%; 500; 6% | `HeroFarCopied`, `HeroFarCoda`, `HeroM`, `HeroTarget` | Fig. 1 | OK |
| 7 | notes | +5.6 | `MeanShiftFour` | MeanShift at W4A8 | OK |
| 7 | slide, notes | 99% | 1 − δ | setting | OK |
| 8 | slide | 5% + 1% = 6% | `BoundPct`, δ | Theorem 1 | OK |
| 8 | notes | 230 probes | `MinMPac` | PAC rank | OK |
| 8 | notes | +1.5; 17 of 28 | `DriftJInt`, `MachJIntDrift` | CODA-J under drift, TFLite INT8 | OK |
| 8 | notes | 51% of runs; +0.2 | `KendallFourShare`, `ConvFour` | runs with Kendall correlation above 0.1; CODA-conv excess (CI includes 0) | WORDING: said "assumption fails in 51% of runs". Fixed |
| 9 | chart | −2.9/−0.4, −3.0/+1.0, −2.2/+19.2 | `tab_probes.tex`, W4A8 | CODA / Affine mean excess | OK |
| 9 | slide, notes | ≤ 4.4% | `DriftVarFourViol`, `DriftVarEspViol` | share of DRAWS above δ, VAR(1), drift | WORDING: pill had no denominator. Fixed ("of picks") |
| 9 | notes | −3.0, −2.9, +19.2, +11.5, +19.7 | `VarFour`, table, `AffineAr`, `OtherFourbit`, `UnifFourbit` | W4A8 | OK |
| 9 | notes | 22, 16, 18 | `Generators`, `GeneratorsValid`, `GeneratorSettings` | probe SOURCES; mean excess at or below δ | WORDING: said "recipes" and "kept CODA within". Fixed |
| 9 | notes | +0.6; +1.2, 12%; 1.5% | `MslVarMax`, `SmapVarFour`, `SmapVarFourViol`, `SmapBinFourViol` | MSL / SMAP | OK |
| 9 | notes | 4.4%, 3.6%; 25%, 15% | `DriftVar*Viol`, `DriftAr*` | drift, draws above δ | OK |
| 9 | notes (new) | 95%; 13%, 11%; 5.1% vs 2.2% | `DriftVarOK`, `DriftHeld*Viol`, `HeldFourViol`, `CalFourViol` | reserve-pool probes | added |
| 10 | slide, notes | 4500/4500; 11.2 ms; 150 MHz; 14.9; 241 | `PicoSame/Total`, `PicoMs`, `PicoMhz`, `PicoArena`, `PicoFlash` | real Pico 2 W | OK (deck says "KB", paper "KiB") |
| 10 | notes | 500; 33 s; 1.11; 4500/4500, 14.9 | `HwProbes`, `PicoProbeSeconds`, `PicoCyclesPerInstr`, `tab_hw.tex` | | OK (33 s is a macro, not quoted in the paper) |
| 11 | slide, notes | 140; 28 × 5; 20 | `Runs`, `Machines`, `SeedsMain`, `Draws` | SMD runs, seeds, draws per run | OK |
| 11 | slide, notes | 7 back ends; 3 datasets; 4 model types | rows/columns of `tab_break.tex`, `tab_ablate.tex` | | OK |
| 11 | notes | 48, 18; 2000 | `SmapEntities`, `MslEntities`, `Boot` | | OK |
| 11 | notes | "the same 500 probes"; "above 5%" | hand-typed | m; α | (c) converted to `MMain` and α |
| 11 | notes | "Why only a 1% allowance? ... future work" | hand-typed | the paper reports δ from 0.5% to 5% | MISMATCH. Fixed (`DeltaHalfRecFour`, `DeltaFiveRecFour`) |
| 12 | chart | +0.1/−0.3, +41.6/−2.9, +3.3/−1.4 | `tab_main.tex` | B1 / CODA mean excess | OK |
| 12 | slide, notes | ≤ 2.3% of probe picks | `CodaViolMax` | draws above δ | OK |
| 12 | slide, notes | 0.61 vs 0.68; −7.2; 5 | `RecallCoda`, `RecallBtwo`, `Recall`, `RecallTarget` | W4A8 recall, CODA vs B2 | OK |
| 12 | slide, notes | −3.6 "met" | `QatRecall` (`QatRecallCI` 2.1 to 5.6) | paper: "again borderline" | MISMATCH. Fixed |
| 12 | notes | 11 to 29% of runs | `BtwoViolMin/Max` | B2, W4A8 and ESP-DL | OK |
| 12 | notes | 0.9; 5.0 to 9.6; 0.68 (CODA-J) | `RecallInt`, `RecallCI`, `tab_main.tex` | | OK |
| 12 | notes | 27.1; 0.9–1.6%; 2% | `LowBfour`, `LowCodaFarMin/Max`, `BoundLowPct` | α = 0.01 | OK |
| 12 | notes | 10 configurations; −0.9 | `Configs`, `NasaCodaMax` | | OK |
| 13 | chart | +0.6/−1.0, +40.7/−13.7, +8.7/−5.9 | `tab_drift.tex` | B1 / CODA | OK |
| 13 | slide, notes | ≥ 98.5% of probe picks | `DriftOK` | draws within δ, in-domain probes | OK |
| 13 | slide | "11–14% of windows break the proof's assumption (budget: 1%)" | `DomDriftFullMin/Max` | 11–14% = all test windows with shift above q; the 1% budget applies to the windows the host accepts: 1.3–2.3% | MISMATCH of quantity. Fixed (slide now shows `DomDriftPiMin/Max`; notes give both) |
| 13 | slide, notes | 23–36% -> 2.3–3.5%; 31–39% | `FloorCodaFar*`, `FloorFar*`, `FloorRec*` | online floor | OK |
| 13 | notes | "31 to 39% ... against 71% on the computer" | `OnlineHostRec` | paper now compares with CODA: 54–70% | WORDING. Fixed (`FloorCodaRecMin/Max`) |
| 13 | notes | 37.1%; 40.7; −13.7; +1.5 | `HostFarDrift`, `DriftBfour`, `DriftCodaFour`, `DriftJInt` | | OK |
| 13 | notes | 71% -> 35–41%; 9–13% of runs; 1.4% of picks; 4–5 points | `OnlineHostRec`, `OnlineSqRec*`, `FloorTrackOver*`, `FloorOverMax`, `FloorLost*` | | OK |
| 13 | notes | 0.54 vs 0.62 | `DriftRecCoda`, `DriftRecBtwo` | | OK |
| 14 | slide, notes | ≤ 6%; 1.9–4.5% | `BoundPct`, `CodaFarMin/Max` | rates on seven back ends, on average | OK |
| 14 | slide, notes | +0.1; 0.9; 4.1 (2.7 to 5.7); 7.2 | `Bint`, `RecallInt`, `RecallEsp`, `RecallEspCI`, `Recall` | | OK |
| 14 | slide, notes | 3.6 "met when trained" | `QatRecall` | paper: borderline | MISMATCH. Fixed |
| 14 | notes | 2–4 calibration blocks | `NasaBlocksMin/Max` | | OK |

Intentional illustrations and settings (not results): the scale (97, 102, 100 -> 106 kg, "about 5 kilos", +4.8 … +6 kg, q ≈ 6 kg), 3.14159 -> 3, slide timings, "n / 14", δ = 1 point and its derived 99%, the 95% level of the intervals, α = 1% as a second setting, "0.5% to 5%" (range of δ, typed as in the paper), Makarov 1982, Dec 10, 2026, counts of things drawn on a slide (three chips, two tools, four steps).

## Step 3: claims

| Slide | Claim in the deck (before) | Paper | Verdict / action |
|---|---|---|---|
| 3 | "100% of normal windows ring" (visible text had no qualifier) | Fig. 1: one machine, "an extreme case" | Fixed: "of this machine's normal windows" |
| 3 | "AUC moves ≤ 0.017" | "the mean AUC changes by at most 0.017" | Fixed: "on average" on the slide and in the script |
| 3 | "the order stays"; score "grows for every window" | "mostly keeps the order"; the shift varies between windows | Fixed: "mostly stays"; "for most windows" |
| 4 | Satellite +2.8 without caveat | SMAP means come from a minority of runs (median 0) | Added one sentence to the Q&A |
| 6 | "The chips agree. The tools don't." | "suggests that the differences come from quantizers and toolchains"; under emulation plus one board | OK: the slide shows "emulated / real board" and the script says which is which |
| 8 | Card: "Best possible when score and error are known only separately" | "improve ... only through the split of the budget" | Fixed: "Best possible, up to the budget split, ..." |
| 8 | "the chip cannot check that assumption" (CODA-conv) | "cannot be tested without in-domain data" | Fixed |
| 8 | "CODA-J ... fails when data drift" | exceeds δ on TFLite INT8 only | Fixed: "can fail" |
| 8 | "CODA-conv's assumption fails at 4 bits in 51% of runs (+0.2 points)" | rank correlation above 0.1 in 51% of runs; +0.2 pp is above its own level α, within δ on average, CI includes 0 | Fixed |
| 9 | Title "Fake probes work too"; chart without dataset | "work nearly as well on SMD"; SMAP needed a repair | Caption now ends with "Servers."; script says "On the server data, yes"; title kept (SMAP failure and the post hoc repair are in the Q&A) |
| 9 | "fake probes also hold when the data drift" | measured: at least 95% of draws within δ | Fixed: "held" (past, measured) and the Q&A gives 95% |
| 9 | "How many recipes did you try? 22" | "22 probe sources" | Fixed |
| 9 | Binarized VAR(1): "it works again" | "makes the mean excess negative"; chosen after seeing the failure | Fixed wording; "found after seeing the failure, tested only on NASA data" was already there |
| 9 | Frechet diagnostic | removed from the paper | OK: the deck does not mention it ("Can you tell good probes from bad? Not reliably yet") |
| 11 | "Why only a 1% allowance? Time. Other values are future work." | Sec. VII-F: δ from 0.5% to 5%, mean excess stays negative, W4A8 recall 0.60 to 0.64 | Fixed |
| 12, 14 | Trained 4-bit recall target "met" | "3.6 pp (CI [2.1, 5.6]), again borderline" | Fixed on both slides, in both scripts and in the Q&A |
| 13 | "11–14% of windows break the proof's assumption (budget: 1%)" | the condition concerns windows the host accepts: 1.3–2.3% against 1% | Fixed (see step 2) |
| 13 | Adapting line: recall compared with the computer (71%) | compared with CODA (54–70% -> 31–39%) | Fixed in the script |
| 13 | Title "CODA still holds" | "an empirical margin, not a consequence of the theorems" | OK: the "Observed, not proven" card is on the same slide |
| 14 | "False alarms ≤ 6% ... on average" | "valid on average" | OK |
| 12 | Window/width ablation rows | removed from the table | OK: not in the deck |

Reverse check (abstract and conclusion of the paper -> deck): all headline results are in the deck (slide or notes): AUC ≤ 0.017 with broken bound (3), +41.6 / +3.3 / +10.2 and INT8 unaffected (4), bit-for-bit firmware and Pico (6, 10), the method and both bounds (7, 8), sharpness up to the split (8), negative mean excess across back ends, datasets and detectors (12), synthetic probes (9), 7.2 points of recall and "recalibrate when you have real probes" (12), margin explained only in part (13), future work (14). Added to the Q&A because they were missing: reserve-pool probes (block split and drift), the 95% drift figure for VAR(1) probes, the δ sweep, the SMAP "minority of runs" caveat. Still not in the deck (minor, not headline): the comparison with Conformal Calibration Transfer (vacuous at m = 500), "more probes do not shrink the recall cost", and "probe scores must come from a trusted source".

## Fixes made in `make_slides.py`

Visible slide text (8 strings, same boxes, same sizes):
1. Slide 3 hero: "of this machine's normal windows ring with the copied τ. Target: 5%."
2. Slide 3 line: "The usual check, AUC, moves ≤ 0.017 on average. It can't see this."
3. Slide 8 card: "Best possible, up to the budget split, when score and error are known only separately (Makarov, 1982)."
4. Slide 9 caption: "... extra false alarms at 4-bit. Servers."
5. Slide 9 pill: "Drift: ≤ 4.4% of picks over the limit"
6. Slide 12 card: "Trained 4-bit: −3.6 pts, borderline"
7. Slide 13 card: "1.3–2.3% of windows break the proof's assumption (budget: 1%)."
8. Slide 14 row 3: "8-bit: met. 4-bit: missed (7.2); trained: borderline (3.6)."

Speaker scripts (CLICK text) changed on slides 3, 9, 12, 13, 14 to say the same as the slides. Q&A changed on slides 3, 4, 8, 9, 11, 12; new Q&A on slide 9 (reserve pool).
Hand-typed numbers converted: slide 11 "500 probes" -> `MMain`, "above 5%" -> α, "1% allowance" -> δ.

Rendered with LibreOffice and checked slides 3, 4, 8, 9, 11, 12, 13, 14: no overflow or overlap. On slide 12 the trained 4-bit line wraps to two lines inside the card.

## Left as is (for the student to decide)

- Slide 2 says "64 min"; the paper says "64 time steps" (true for SMD, one sample per minute).
- Slide 10 says "KB" where the paper's table says "KiB".
- Slide 9 title "Fake probes work too" is stronger than the abstract ("nearly as well on SMD"); the caption and script now limit it to the server data.
- Slide 13 title "CODA still holds" stands next to the "Observed, not proven" card.
- Notes of slides 6, 10 and 14 say the ESP32-S3 board "never arrived". This matches the paper today. If the real ESP32-S3 run is integrated, these three answers and the paper's deviation sentence must change together (slide 10 already has a conditional second-board card).
- The example chart of slide 3 recomputes its own threshold (host rate 3.8% on that machine, against 3.3% in `HeroFarHost`); the host value is not shown or spoken, and the copied value (100%) is asserted equal to the macro.

## Spoken length

Words of the script per slide, without the header line, the timing plan, stage directions ("Before clicking", "Point at ...", "CLICK n (...)"), the "IF ASKED" lines and the Q&A bank. 140 words per minute.

| Slide | Planned | Words | Time at 140 wpm | Against plan | IF ASKED words (optional) |
|---|---|---|---|---|---|
| 1 | 0:45 | 125 | 0:53 | +0:08 | 0 |
| 2 | 0:45 | 197 | 1:24 | +0:39 | 0 |
| 3 | 0:50 | 240 | 1:42 | +0:52 | 0 |
| 4 | 0:55 | 209 | 1:29 | +0:34 | 0 |
| 5 | 0:40 | 96 | 0:41 | +0:01 | 0 |
| 6 | 1:20 | 202 | 1:26 | +0:06 | 0 |
| 7 | 2:00 | 242 | 1:43 | −0:16 | 0 |
| 8 | 0:50 | 222 | 1:35 | +0:45 | 56 |
| 9 | 1:50 | 245 | 1:45 | −0:05 | 0 |
| 10 | 1:10 | 173 | 1:14 | +0:04 | 0 |
| 11 | 0:50 | 231 | 1:39 | +0:49 | 0 |
| 12 | 1:10 | 198 | 1:24 | +0:14 | 17 |
| 13 | 1:10 | 264 | 1:53 | +0:43 | 38 |
| 14 | 0:45 | 174 | 1:14 | +0:29 | 0 |
| Total | 15:00 | 2818 | 20:07 | +5:07 | 111 |

The script is about 5 minutes longer than the 15-minute plan, before pauses for clicks and pointing. Most over plan: slide 3 (+0:52), slide 11 (+0:49), slide 8 (+0:45), slide 13 (+0:43), slide 2 (+0:39), slide 4 (+0:34), slide 14 (+0:29). The fixes of this check added about 60 words in total (mostly slides 12 and 13). Nothing was cut.

## Update, Dec 4 (after the check): talk length is 10 minutes

The student confirmed a 10-minute talk followed by questions. The spoken lines (the "(Before clicking)" and CLICK lines) were cut from 2,818 to about 1,320 words = 9:20 at 140 wpm. The slides did not change. No number was dropped: every detail removed from the spoken lines moved to an "IF ASKED" line on the same slide. The timing table above describes the old 15-minute scripts. New plan: Intro 0:25, Problem 2:20, Approach 3:50, Evaluation 2:10, Conclusion 0:35. The notes of slide 1 hold the checkpoints and the three lines to shorten first when late.
