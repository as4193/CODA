# CLAUDE.md - Project context

## Who and what
- Student: Abdelaziz Saud (PhD, Computer Science), University of Sharjah. ID/email: U25200513 / U25200513@sharjah.ac.ae
- Course: 1501830 Topics in Artificial Intelligence, Dr. Hamza Ouarnoughi, Fall 2026/2027.
- Goal: a term project that becomes a publishable IEEE/ACM conference paper.
- Professor's lab focus: Edge AI/TinyML (STM32, ESP32, Jetson), hardware-aware NAS, temporal AI for CPS (anomaly detection, MoE, SDN).

## Working with this student
- Keep responses SHORT and simple. Long answers confuse him. Plain language, few bullets, one clear next step.
- He has no time to consult the professor; make reasonable decisions and explain them briefly.
- AI use must be disclosed in every deliverable (see docs/course_guidelines.md). Never fabricate references or author names; leave \todo{} instead.

## The project (decided)
**Name:** CODA. **Title:** CODA: Calibrate Once, Deploy Anywhere - Reliable False-Alarm Control for Quantized Anomaly Detectors on Heterogeneous Microcontrollers.

**Problem:** A conformal anomaly-detection threshold calibrated at full precision is copied to INT8 microcontrollers. Quantization shifts scores (keeps ranking), so the false-alarm guarantee silently breaks. Recalibrating each device is impractical (data size, privacy, fleet cost).

**Idea:** Calibrate τ once on the GPU host. For each board d, measure the score shift Δ_d = s_d(x) − s(x) on m unlabeled probe windows, set τ_d = τ + q̂_d (conformal (1−δ) quantile of Δ_d). Union bound ⇒ false-alarm rate ≤ α + δ (under exchangeability). Extend to time series via block calibration (Barber et al. 2023).

**Research question / hypothesis:** see proposal Sec. I. Target: FAR within α+δ (δ=0.01, α∈{0.01,0.05}) on all boards; recall within 5 pp of per-device recalibration.

See docs/project_plan.md for method details, experiments, baselines, risks.
See docs/literature_notes.md for related work, the gap, and the novelty check.

## Status (as of Oct 29, 2026)
- [x] Topic chosen after novelty check (other 5 candidate ideas were already published - see literature_notes.md)
- [x] Proposal written in the professor's IEEEtran template: proposal/Research_Proposal_IEEE.tex (3 pages)
- [x] Filled \todo{}s: last name, ref authors [10]–[15] (verified online), AI disclosure. [10] is a NeurIPS *workshop* paper.
- [x] Compiled locally with Tectonic (`cd proposal && tectonic Research_Proposal_IEEE.tex`): 3 pages, no overfull boxes. Output: proposal/Research_Proposal_IEEE.pdf
- [x] Proposal submitted (Week 6) as proposal_abdelaziz.zip
- [x] Public GitHub repo: https://github.com/as4193/CODA (local folder: topics_ai/coda)
- [ ] Buy boards (student works solo, no labmates): NUCLEO-F446RE, ESP32-S3-DevKitC-1, Pico 2, about 50-55 USD with cables. See docs/hardware.md.
- [x] Firmware for all 3 boards compiles (PlatformIO in firmware/.pio-venv); tested against a virtual board on the Mac, bit-identical to host TFLite. See firmware/README.md.

## Host pipeline (started Oct 27, 2026)
- Env: `.venv` (Python 3.11, TF 2.18). ~/.cache is root-owned on this Mac, so run uv with `UV_CACHE_DIR=~/Library/Caches/uv`.
- TensorFlow only (no PyTorch): Keras -> TFLite INT8 -> TFLite Micro.
- Code: src/coda/{data,model,conformal,quantize}.py; experiments/e1_host.py; tests/.
- Findings so far:
  1. SMD drifts: with a time-ordered split, even FP32 FAR is far above alpha (e.g. 0.59 at alpha=0.01 on machine-1-1). Not a quantization effect.
     Decision: main metric = excess FAR (device minus host); the "blocks" protocol (shuffled 640-step blocks of train) checks the absolute alpha+delta bound; "time" protocol = realistic stress test.
  2. TFLite reference and optimized INT8 kernels are bit-identical on the host, and TFLM/CMSIS-NN/ESP-NN aim to be bit-exact too. So boards running the same TFLM model may show no per-device difference; heterogeneity likely comes from different vendor toolchains (STM32Cube.AI, ESP-DL) and quantization settings.
  3. INT8 PTQ of the small AE shifts scores only slightly: inherited-threshold excess FAR 0 to +1.6 pp on 3 machines. Need INT4 / per-tensor / vendor toolchains to see larger effects (bring E4 forward).

  4. Full E1 (28 machines x 5 seeds, blocks protocol, block=128, probes from cal): see docs/results_e1.md. INT8 harmless (<=0.5 pp excess); W4A8 breaks inherited tau (FAR 0.46 @ alpha 0.05), CODA holds (excess <= delta in 99% of runs) but costs 4-10 pp recall vs B2 (target <= 5 pp). Next: tighter correction (PR2), time protocol run, real boards/vendor toolchains.

  5. Oct 27: training was NOT reproducible (weights initialized before seeding). Fixed in coda.model.train (clone_model after set_random_seed). Pre-fix results archived in results/_old_nondeterministic/. All numbers are being regenerated via experiments/cache_scores.py (scores for every variant + runtime) -> experiments/e3_correction.py.
  6. Other toolchains (src/coda/runtimes.py): ONNX Runtime INT8 and ESP-DL (esp-ppq simulator, S3/P4) are NOT bit-identical to TFLite; ESP-DL shift ~8x TFLite's; a shared TFLite correction fails on ESP-DL, per-runtime CODA holds. TFLite's default XNNPACK delegate is also not bit-identical to reference kernels.
  7. Strategic: with in-domain normal probes, plain recalibration on the m probes (B2m) matches or beats CODA. CODA's distinct value = works with public/synthetic probes (no private data on devices) and small m. Check on full cache.

  8. Oct 29 theory (docs/theory/theory.pdf, experiments/sim_theory.py): union bound is sharp given only marginals (Makarov). Tighter: CODA-J (paired in-domain probes, alpha+delta, ties B2m) and CODA-conv (rank k=ceil((1-a)(n+1)(m+1)); FAR<=alpha if shift not growing with score; check Kendall tau on probes). Block conformal quantile needs >=99 probe BLOCKS for delta=0.01. Doula CCT (ICML 2026) is vacuous at our alpha (KS/DKW slack ~0.13 at m=500 (two terms of ~0.066; corrected Dec 3)).
     All 11 refs in theory.tex verified Oct 29 (Makarov is 1982, SIAM translation).
  9. CODA's real edge over B2m (recalibrate on m probes): per-device stability at small alpha/m (alpha=0.01, m=100: excess sd 0.001 vs 0.017 int8; xviol 0-3% vs ~10%). Probes from another SMD machine FAIL at 4-bit (shift is input-dependent) -> "public probes" claim must be limited.
  10. NASA SMAP/MSL added (scripts/get_nasa.sh). Host FAR far above alpha on several channels even with blocks -> report only excess on NASA. CONFIRMED Oct 29: all-channel MSE gives SMAP AUC < 0.5 (A-1 0.42, A-2 0.31); telemetry-only (column 0) error gives 0.70/0.64 and much higher recall (telemanom also scores telemetry only). TODO for Report 2: telemetry-only score for NASA (needs a score-channel option through model/quantize/runtimes/firmware). MSL C-1 unaffected (~0.48 either way).
  11. Progress Report 1: syllabus says Week 9, guidelines say Week 10 -> plan for Week 9. Draft in docs/literature_review.md (+refs.bib, 56 verified refs).

  12. Full SMD results (Oct 29; docs/results_e3_blocks.txt, docs/results_e3_time*.txt): B1 fails for W4A8 (+41.6 pp) and ESP-DL (+3.3 pp); all corrections keep mean excess <= delta; CODA union: <=2% runs over delta, -7 pp recall at 4 bits; CODA-J/conv: recall = B2, 11-34% runs over delta. Time split (drift, host FAR 0.37 @ alpha .05): CODA keeps excess <= delta in >=98.5% runs; CODA-J fails (14-53%).
  13. Progress Report 1 DONE (Oct 29): reports/progress1/progress1.tex, 4 pages, SMD blocks+time and NASA results. Self-contained submission zip at topics_ai/submission/progress1/progress1_abdelaziz.zip (tables and bibliography inlined). Student must confirm AI disclosure, then submit (Week 9).
  14. NASA results (docs/results_e3_nasa.txt): SMAP B1 +3.9 pp even at INT8, +9.5 W4A8, +11.2 ESP-DL; CODA mean excess < 0, >delta in 3-4% runs. MSL CODA >delta in 7-18% (small pools).
  Next (Report 2, Week 12-13): buy boards and run on hardware; telemetry-only NASA score; block-level probe quantile; baseline B4 (Bysani realignment); PAC rank for per-device guarantee.

  15. Dec 3 E4 (experiments/e4_methods.py, docs/results_e4.txt): budget-matched comparison + realignment baselines + small m.
      In-domain probes: B2m, Affine realignment, CODA-conv, CODA-J all reach ~0 mean excess with B2-level recall; CODA (union) is conservative (-7 pp recall at 4-bit) but the only one with <=2% of runs over delta (B2 itself: 12-33%, so "xviol" mostly reflects cal/test noise).
      SYNTHETIC probes (no private data): only CODA (union) keeps mean excess <= delta on all back ends (w4a8 -2.2 pp); Affine +19.3, MeanShift +8.5, CODA-conv +2.0 fail. Other-machine probes: everything fails at 4-bit (CODA +11.5).
      Small m: B2m works from m>=20 at alpha=.05; CODA-conv does not beat it there. => Paper framing: (1) measurement study, (2) guaranteed corrections (CODA union: distribution-free + drift-robust + works with synthetic probes; CODA-J: paired, B2-level recall), (3) guidance on which fix to use when.

  16. Dec 3 EMULATION (docs/emulation.md, firmware/emu/, results/boards/): real firmware under QEMU. Cortex-M33 (mps2-an505; object code identical to the Pico 2 build, CMSIS-NN DSP kernels): 4500/4500 scores bit-identical to host TFLite. ESP32-S3 (Espressif QEMU, TFLM + ESP-NN with PIE kernels): 4500/4500 bit-identical. ESP-DL 3.3.15 on emulated ESP32-S3: bit-identical to esp-ppq simulator when simulated one window at a time (cached espdl scores were batch-simulated; differences <= 5.7e-6, q changes <= 2%). Instruction counts per inference (NOT latency): M33 ~1.52M, ESP32-S3 TFLM ~10.05M, ESP-DL ~0.37M.
      Real Pico 2 W run still to do: firmware/flash.sh pico2, board_probe.py for 9 combos, then firmware/emu/compare_targets.py pico2 qemu-cortex-m33.
      Training is bit-reproducible only for a fixed TF intra-op thread count (3). cache_scores.py must always set 3 threads; scores_blocks/machine-1-1_seed0.npz (and maybe the 6 NASA smoke files) were made with default threads and should be regenerated before final numbers.

  17. Dec 3 B3 ONLINE baseline (experiments/e5_online.py, docs/results_online.md; SMD time protocol, 140 runs, alpha .05): label-free streaming quantile / ACI on the device's own scores cuts FAR from 37% (host under drift) to 4-13% and absorbs quantization without probes (w4a8 5-6% vs 78% for B1), BUT window recall falls from 71% to 33-43% (quantile/tracker) or 7-16% (ACI): the threshold rises during long anomalies (recall 58% in first 64 windows of an anomaly, 8.5% after 200). No guarantee relative to host (exceeds host FAR + delta in 9-28% of runs vs 0-1.4% for CODA). Combination max(CODA threshold, sliding quantile) keeps CODA's bound and has best precision.

  18. Dec 3 E6 SYNTHETIC PROBES (experiments/e6_probe_sources.py, probe_generators.py, docs/results_probe_sources.md; 140 SMD runs, 22 generators, int8-pc/w4a8/espdl-s3): VAR(1) probes (only lag-0/lag-1 second-order statistics of the data) make CODA (union) behave like real probes (w4a8 excess -2.97 pp, 3.6% unsafe runs vs 2.1% real; recall 0.60 vs 0.61) and make CODA-conv valid on average with B2-level recall (0.70). Decoder sampling also works. Crude AR(1) phi=.9 is valid on average but ~11% unsafe runs. Invalid: uniform noise (+23.8 pp), raw other-machine (+11.6), white noise (+1.5). Affine/MeanShift never valid with synthetic probes. Host-only diagnostic: Frechet distance between bottleneck activations of probes vs real windows (AUROC ~0.72; pools with distance <= 0.26 all valid). This CORRECTS finding 15: with good synthetic probes both CODA and CODA-conv hold; realignment heuristics do not.
  19. Framing caveat (from paper-draft agent): if the party holding the calibration data also has a bit-exact simulator of the target (true for TFLite, ESP-DL), it can recalibrate on the host. CODA's use case = the deploying party (integrator / device maker) has NO access to raw sensor data: synthetic (VAR(1)) probes + guarantee. Paper states this as a limitation and frames the provisioning scenario accordingly.

  20. Dec 3 ABLATIONS merged (docs/results_ablations.md; 834 runs; cache_scores.py options --score --model --window --width; always 3 TF threads now). NASA telemetry score: SMAP AUC 0.59 -> 0.68, MSL 0.65 -> 0.69; B1 still breaks (SMAP +2.8/+7.8/+15.1 pp INT8/4-bit/ESP-DL); CODA excess -0.9..-3.1. Detectors: dense AE (390 kB) B1 4-bit +20.6, ESP-DL +4.1; GRU (TFLite only) INT8 +1.2 (31% runs over delta), 4-bit +19.1; LSTM INT8 +10.2 (55%), 4-bit +31.0 -> recurrent models break even at INT8. CODA mean excess negative in all 40 configurations. Window 32/64/128 and width 16/32/64: same pattern (4-bit B1 +29..+48 pp).
      Final-number sources: results/e4_<folder>.csv from experiments/e4_methods.py on every scores_* folder (being regenerated after re-making scores_blocks/machine-1-1_seed0 with 3 threads).
  21. Dec 3-4 REVIEW + REVISION: docs/review_final_paper.md (independent audit: all generated numbers correct; prose overclaims fixed). Key honest points now in the paper: (a) "mean AUC changes by <= 0.017" (per run up to 0.26; in the 43 W4A8 runs with AUC change < 0.01 FAR still rises 51 pp); (b) shift-dominance assumption of Thm 2 measured and NOT met (11-14% of test windows exceed q under drift; 1-2% among host-accepted windows), CODA's control under drift is an empirical margin; (c) union bound optimal only up to the split of the budget; (d) hypothesis outcome: FAR target met on average; recall-within-5pp met at INT8 (0.9) and ESP-DL (4.1) but NOT at W4A8 (7.2, CI [5.0, 9.6]) by union CODA (CODA-J/conv meet it); (e) deviations from proposal stated (emulation instead of STM32/ESP32 boards, SMAP/MSL instead of SWaT, W4A8 = naive post-training 4-bit weights, no Dockerfile); (f) bootstrap 95% CIs over 28 machines; (g) standard INT8 conv on SMD is unaffected (+0.1 pp): the problem appears with ESP-DL, recurrent models, SMAP, 4-bit.
      make_final.py now generates ~165 macros + tables + figure, asserts ~25 claims, and runs from tracked aggregates in reports/final/data/ (fresh-clone reproducible). The review's section 8 has the 5 hardest defense questions with model answers: use them when coaching the student.
  STATUS Dec 4: paper at reports/final/paper.pdf, 8 pages, layout is tight (recompile after any edit; ~8-12 free lines). Remaining \todo: real Pico 2 W run (fills automatically from results/boards/pico2*_*.json), commit hash, AI-disclosure confirmation. Next: final slides for Dec 10, defense coaching + study guide, Pico run, submission zip for Dec 15 (flatten tex like progress1).

  22. Dec 4 FINAL DECK = "startup" design, exactly as built (student's choice after 8 rejected variants): generator reports/final/slides/themes2/startup/make_slides.py -> CODA_startup.pptx, copied to reports/final/slides/CODA_final.pptx. 14 slides, 10-min talk, scripts in notes. Rejected variants archived in results/_slide_variants/; the Ink & Oxblood grid version stays in reports/final/slides/deck/. Student's taste: dislikes busy slides and floating text; likes organized cards, clear flows, big numbers.
  23. Dec 4 proper 4-bit (docs/results_w4better.md, 140 runs): B1 excess naive w4a8 +41.6, MSE clipping +35.3, QAT +2.2 pp (CI [0.9, 3.6]; 41% of runs > delta; AUC unchanged). CODA holds on all; with QAT CODA's recall gap 3.6 pp (meets the 5 pp target). Not yet in paper/slides.
  24. Dec 4 (evening) paper additions, all via make_final.py macros (tables w4, w4_auc, e8, e6x, hero.npz in reports/final/data): (a) stronger 4-bit models in Sec. VII-A; (b) page-1 hero figure (experiments/make_hero.py, called by make_final; machine-3-11 is an extreme case and the caption says so); (c) Dockerfile + scripts/reproduce.sh + GitHub Actions CI (jobs paper and docker, both green; tables/numbers byte-identical on Linux, figures differ by font only); (d) "CODA with an online floor" (experiments/e8_drift.py, docs/results_drift_variant.md, docs/theory/drift_variant.tex): threshold max(tau_d, online tracker) raises alarms only where CODA does, so CODA's bounds carry over; under drift FAR 23-36% -> 2.3-3.5%, <=1.4% of draws above delta (tracker alone 9-13% of runs), but window recall 31-39% (4-5 pp below the tracker alone). Gating/capping did not pay off. Honest: a different operating point, not a dominating one.
  25. Dec 4 E6 extension (docs/results_probe_sources_extra.md): VAR(1) probes under drift keep CODA valid (W4A8 4.4%, ESP-DL 3.6% of draws above delta; reserve-pool real probes 13/11%; AR(1) 25/15%). MSL: valid on average (max +0.6 pp). SMAP at W4A8: Gaussian VAR(1) FAILS (+1.2 pp, 12% of draws) because most channels are binary commands; binarized VAR(1) (var1_bin) repairs it (negative mean excess on every back end of SMAP and MSL), tested on NASA only (possibly post hoc: say so if asked).
  26. Paper trimmed to exactly 8 pages (no free lines): shorter abstract, CODA-J proof moved to notes, Frechet diagnostic and window/width table rows removed (one sentence instead), 28 references, textfloatsep 12pt. Any addition needs an equal cut.
  27. ESP32-S3 real board ordered Dec 4 (arrives Dec 5). Ready: firmware/run_esp32s3_real.sh (one command; plug into the port labelled UART/COM), docs/esp32s3_real.md, firmware/emu/make_final_esp32s3_real.patch (make_final rows/macros, apply after the run). Rehearsed on QEMU only. No power meter (too expensive): energy = datasheet current x measured latency, labelled as an estimate.
  28. machine-1-1 seed 0 board/emulator runs use the model built with default TF threads (scores cache was regenerated with 3 threads later); bit-identity checks are unaffected; do not run firmware/emu/run_*.sh for machine-1-1 without noting that it rebuilds the model.
  STATUS Dec 4 night: remaining = slides update with new results, second independent review, paper-slides number check, real ESP32-S3 run + integration, energy estimate, commit hash, AI-disclosure confirmation, submission zip, defense coaching.
  29. Dec 4 night: second independent review (docs/review_final_paper_2.md): 83/100 before fixes; ~60 numbers recomputed, all correct; projection ~87 after fixes + TODOs, 91-93 with a clean real ESP32-S3 run (identical scores, measured latency of TFLM vs ESP-DL on the same chip, flash/memory, energy estimate); >=95 is a stretch (density, one QAT recipe, post hoc SMAP repair). All MUST/SHOULD fixes applied except M1 (commit hash, AI-disclosure confirmation) and M8 (ESP32 run). Its section on defense has 8 hard questions with model answers.
      Deck audited against the paper (reports/final/slides/consistency_check.md): 175 numbers, 0 value mismatches, 16 wording fixes applied. Talk length confirmed by the student (Dec 4): 10 minutes, then professor questions. Spoken lines ("(Before clicking)" + CLICK) cut to about 1,320 words = 9:20 at 140 wpm; cut details moved to IF ASKED lines; slides unchanged; checkpoints in the notes of slide 1. Not yet rehearsed with a timer. When the ESP32 run is integrated, the notes on slides 6, 10, 14 ("never arrived") and the paper's deviations sentence must change together.

  30. Dec 6 REAL ESP32-S3 RUN DONE (ESP32-S3-DevKitC-1 clone, N16R8, CH343 bridge on /dev/cu.usbmodem5D160916811; docs/results_esp32s3_real.md). The QEMU-validated images did not answer on the real chip: with CONFIG_ESP_CONSOLE_NONE nothing routes UART0 to GPIO43/44; fixed with one uart_set_pin call in firmware/esp32/src/main.cpp and firmware/emu/espdl/src/main.cpp (run with USE_BUILD=1 so the rebuilt images are flashed). Results: TFLM+ESP-NN 4500/4500 identical to host TFLite and to QEMU, 70.2 ms per inference, arena 16.0 KiB; ESP-DL 1500/1500 identical to the esp-ppq simulator (one window at a time) and to QEMU, 3.0 ms (23x faster), heap 50 KiB; ESP-DL shift 4-14x TFLite's on the same chip; clock check 240.0 MHz. Integrated: make_final patch applied (macros \nEspReal*, \nEspDlReal*, \nRealShiftRatio*, two rows in Table II), paper text (still 8 pages), slides 6/10/14 and notes. The TFLM build on the S3 needs ~10M instructions per inference vs 1.5M on the Cortex-M33: its 70 ms is not a tuned number (say so if asked). Energy still not measured (no datasheet estimate added). The rebuilt images were not re-run under QEMU.
      This supersedes "the ESP32-S3 never arrived" below and in findings 16, 21(e), 27.

## Deadlines (professor's announcement, seen Dec 3, 2026)
- Final presentation: Thu Dec 10, 2026, 4-6 PM. Final report (6-8 page IEEE paper): Tue Dec 15, 2026.
- Progress reports are skipped: the professor only cares about the final paper and final presentation now.
- Professor allows SIMULATED hardware. Student has ONE real board (Raspberry Pi Pico 2 W); the ESP32-S3 never arrived.
  Plan: real Pico 2 W (scores, latency, memory) + emulated ESP32-S3 (Espressif QEMU) + emulated Cortex-M (QEMU/Renode) + ESP-DL simulator.
- Presentation format the professor wants: Intro 5%, Gap/Problem as a question 20%, Approach 50%, Evaluation 20%, Conclusion 5%;
  explain plot axes, slide numbers n/N, little text, animations, nothing unexplained. Progress-1 deck: reports/progress1/slides/ (9 slides, scripts in notes).
- Student wants to understand everything deeply (see my_guide/, not committed) and work carefully, not rushed.

## Milestones (from guidelines)
Proposal W6 · Progress Report 1 W10 (literature, baseline, data pipeline) · Progress Report 2 W13 (core method, ablations) · Final 6–8 page IEEE paper + artifact + oral defense/demo W16.

## Folder map
- proposal/ - submitted proposal source + preview
- docs/ - plan, literature notes, course rules
- course_materials/ - template, guidelines, week-1 slides and syllabus
- src/ - Python: data loading, training, calibration, quantization, evaluation
- firmware/ - per-board inference + UART score streaming
- experiments/ - configs for E1–E4; results/ - outputs (gitignored)
