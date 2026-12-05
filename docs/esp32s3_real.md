# Real ESP32-S3 board: plug in, one command

**Update Dec 6, 2026: the run is done (results in `docs/results_esp32s3_real.md`).** The images validated in QEMU did not answer on the real chip (UART0 was not routed to its pins); after adding one `uart_set_pin` call and rebuilding, run with `USE_BUILD=1 firmware/run_esp32s3_real.sh`.

Written Dec 4, 2026, the day before the board arrived.
Everything was rehearsed against the emulated chip (see "What was tested").

## 1. Plug in

The ESP32-S3-DevKitC-1 (and its clones) has **two USB-C sockets**:

| Socket label | What it is | Use it? |
|---|---|---|
| **UART** or **COM** | USB-to-UART bridge chip (CH343, CH340 or CP2102N on clones), wired to the chip's UART0 | **Yes, this one** |
| **USB** | the ESP32-S3's own USB port | No. Our firmware does not listen there |

Use a USB-C **data** cable (many cables only charge). No driver is needed: macOS 26 has built-in
drivers for all three bridge chips (see "Drivers and tools").

If you pick the wrong socket, the script says so and tells you to move the cable.

## 2. Run

From the `coda` folder:

```sh
firmware/run_esp32s3_real.sh
```

That is all. The script finds the port itself. To give the port by hand:
`firmware/run_esp32s3_real.sh /dev/cu.usbserial-XXXX` (list ports with `ls /dev/cu.*`).

It should take about 20-25 minutes (an estimate: real inference time is not known yet) and does this:

1. Flashes the **TFLite Micro + ESP-NN** firmware and runs 3 machines x 3 TFLite variants x 500 probes.
   Result files: `results/boards/esp32s3_<machine>_seed0_<variant>.json` (9 files).
2. Flashes the **ESP-DL** firmware and runs the 3 machines with the `.espdl` model.
   Result files: `results/boards/esp32s3-espdl_<machine>_seed0_espdl-s3.json` (3 files).
3. Prints the summary and saves it to `results/boards/esp32s3_summary.md`.

You can run it again at any time. Finished runs are skipped, and the firmware is flashed only if it
is not already on the board. Logs are in `results/boards/esp32s3_logs/` (`chip.log` shows the chip,
flash size and PSRAM of your board).

Other ways to call it:

| Command | What it does |
|---|---|
| `firmware/run_esp32s3_real.sh --dry-run` | prints every command, touches nothing |
| `firmware/run_esp32s3_real.sh --rehearse` | the whole run against QEMU instead of a board (3 min, results in a temporary folder) |
| `firmware/run_esp32s3_real.sh --compare-only` | only the summary |
| `firmware/run_esp32s3_real.sh --only tflm` (or `espdl`) | only one of the two firmwares |
| `firmware/run_esp32s3_real.sh --force` | redo finished runs |
| `BAUD=115200 firmware/run_esp32s3_real.sh` | slower serial speed (see Troubleshooting) |
| `M=50 MACHINES=machine-1-1 firmware/run_esp32s3_real.sh` | quick check with fewer probes (redo with the default afterwards) |

## 3. What you should see

```
== to do: 9 TFLite Micro run(s), 3 ESP-DL run(s) (M=500 probes each; finished runs are skipped)
   machine-1-1: same model as the QEMU run; note: differs from results/scores_blocks (...)
   machine-2-1: same model as the QEMU run; matches the score cache
   machine-3-11: same model as the QEMU run; matches the score cache
found: /dev/cu.usbmodemXXXX  [1A86:55D3] WCH CH340/CH343
== board on /dev/cu.usbmodemXXXX
== firmware 1 of 2: TFLite Micro + ESP-NN
== flashing the tflm firmware to /dev/cu.usbmodemXXXX
   ... esptool output: "Chip is ESP32-S3 ...", "Writing at 0x000... (100 %)", "Hard resetting via RTS pin..."
   firmware is running: esp32s3-devkitc esp-nn
-- esp32s3 machine-1-1 int8-pc (try 1)
board: esp32s3-devkitc (esp-nn, 240 MHz)
esp32s3  machine-1-1 seed 0 int8-pc  (..s, m=500)
  bit-identical to host TFLite: 500/500; max |device - host| = 0
  latency: median ... cycles = ... ms (Invoke); arena used 16428 B; model 29872 B
...
== firmware 2 of 2: ESP-DL runtime
...
  vs esp-ppq simulator (one window at a time): scores bit-identical 500/500, ...
  clock check: ... cycles in 2.000 s on the Mac's clock = 240.0 MHz (firmware says 240 MHz; ratio 1.000)
== summary
```

The summary has three tables: one row per TFLite run, one row per ESP-DL run, and totals.
**What we expect** (it is what the emulated chip gave; the board has to confirm it):

| Check | Expected |
|---|---|
| TFLite Micro + ESP-NN: identical to host TFLite | 4500/4500 |
| TFLite Micro + ESP-NN: identical to QEMU | 4500/4500 |
| ESP-DL: identical to the esp-ppq simulator, one window at a time | 1500/1500 |
| ESP-DL: identical to QEMU | 1500/1500 |
| ESP-DL: identical to the batch-simulated score cache | 579/1500 (285 + 84 + 210), differences up to 5.7e-06 |
| ESP-DL mean shift / TFLite int8-pc mean shift | 4.4x, 3.9x, 13.7x |
| Tensor arena (TFLM) | 16,428 B |
| Heap used by ESP-DL | about 51 KB per machine (see note below) |
| Clock check | 240 MHz, ratio 1.00 (within 3%) |
| Latency | **unknown: this is what the board is for.** Emulation only counted instructions (about 10.05 M for TFLM, 0.36 M for ESP-DL) |

Note on ESP-DL heap: the script resets the board before each run, so each model is the first one
loaded after boot. In the QEMU run the three models were loaded one after another, which gave 51,088 /
46,512 / 45,876 B. As the first model after boot, they took 51,088 / 51,308 / 50,672 B under QEMU.

If a number is **not** as expected, that is a result, not a failure of the script. Do not "fix" it.
Keep the JSON files and the logs, and report it.

## 4. What is flashed

Two images, both built on Dec 3 and run in Espressif's QEMU for `docs/emulation.md`. The script
flashes copies of **those exact files** (kept in `~/Library/Caches/coda-firmware/validated-qemu-2026-12-03/`)
and writes their SHA-256 to `results/boards/esp32s3_logs/flashed_*.sha256`.

| Image | Source | `firmware.bin` | SHA-256 (first 16) |
|---|---|---|---|
| TFLite Micro + ESP-NN | `firmware/esp32`, env `esp32s3` | 402,608 B | `c499ad0fbb6c3f52` |
| ESP-DL 3.3.15 | `firmware/emu/espdl`, env `esp32s3` | 1,273,888 B | `9e78eef7ce6998c3` |

(`docs/emulation.md` quotes PlatformIO's "Flash used" numbers, 402,187 B and 1,273,471 B; the `.bin` files
are a few hundred bytes larger because of the image header and padding.)

There is **no separate "QEMU build"**. The emulated run and the real run use the same files. The only
differences on the real board come from the flashing tool and the hardware:

| Setting | Value in the image | On the real board |
|---|---|---|
| Serial link | UART0, 921600 baud 8N1, driver `uart`; console off (`CONFIG_ESP_CONSOLE_NONE`), logs off | same; the ROM prints a short boot text at 115200 after reset, which the host skips |
| USB-Serial-JTAG (socket USB) | not used by the firmware | usable for flashing only |
| CPU clock | `CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240`, no power management, main task pinned to core 0 | real 240 MHz. QEMU's counter ran at 40 MHz of virtual time, hence the x25 scale there; on the board the scale is 1 |
| Optimisation | `CONFIG_COMPILER_OPTIMIZATION_PERF` (-O2), TFLM kernels -O3, `-ffp-contract=off` | same |
| ESP-NN | `CONFIG_NN_OPTIMIZED=y`: 32 `*_esp32s3` assembly (PIE/SIMD) functions linked | same code, now on real silicon |
| PSRAM | off (`# CONFIG_SPIRAM is not set`) | not needed: works on N8R2, N8R8, N16R8 and on boards without PSRAM |
| Flash size | app config 2 MB; partition table ends at 1.06 MB (TFLM) / 1.53 MB (ESP-DL); image header says 8 MB | `esptool --flash_size detect` rewrites the header to the real size, so 4, 8 and 16 MB modules all work |
| Flash mode / speed | DIO, 80 MHz | fine for every WROOM-1 N8/N16 module |
| Watchdogs | task watchdog off; interrupt watchdog on | QEMU ran with the timer-group watchdog disabled; on the board the interrupt watchdog is live (inference keeps interrupts on, so it should not fire) |

### Fallback images (115200 baud)

Same sources, built with `-DCODA_BAUD=115200` (PlatformIO env `esp32s3_115k` in both projects), in
`~/Library/Caches/coda-firmware/{esp32,espdl}/esp32s3_115k/`. Used by `BAUD=115200 firmware/run_esp32s3_real.sh`.
A full run then takes about 1.5 hours instead of 25 minutes, because each probe window is 9.7 KB.

To make this possible, the baud rate in the two `main.cpp` files is now inside `#ifndef CODA_BAUD`.
A rebuild of the default images after this edit gives the same code: the ESP-DL image is identical in
every code and data section, the TFLM image has the same symbols and sizes with a few read-only objects in
a different link order. The default run still flashes the Dec 3 files, not the rebuild
(`USE_BUILD=1` forces the rebuild).

## 5. How latency and memory are measured

- **Latency**: the firmware reads the CPU cycle counter (CCOUNT) right before and after `Invoke()`
  (TFLM) or `run()` (ESP-DL). `ms = cycles / 240,000,000 * 1000`. Serial transfer, quantisation and the
  score are outside. Fields: `latency.cycles_invoke` (mean, p50, p99, ...), `latency.ms_invoke_median`,
  `cycles_invoke` (all 500 values). Same fields as the Pico 2 W files.
- **Clock check** (ESP-DL runs, field `clock_check`): the board runs a counting loop for about 2 s and the
  Mac times it. Cycles divided by the Mac's seconds must give 240 MHz. This checks that "cycles / 240 MHz"
  is real time, with a clock that is not on the board.
- **Memory**: TFLM `arena_used_bytes` = tensor arena in use. ESP-DL `arena_used_bytes` = internal heap
  taken when the model is loaded (parameters and tensors). Flash = size of the image.

## 6. Models

The board must run the **same models** as the emulated runs it is compared with, so the script uses
the files in `models/` as they are and never rebuilds them (it only builds a model that is missing).

One thing to know: for **machine-1-1** the model in `models/` (and in all existing board results:
QEMU and Pico 2 W) is the one trained with TensorFlow's default thread count. The score cache
`results/scores_blocks/machine-1-1_seed0.npz` was later regenerated with 3 threads. So machine-1-1 board
results have `"model_matches_score_cache": false`. This does not affect any bit-identity check (each
run compares the chip with the host reference of the model it actually ran).
`firmware/emu/run_*.sh` call `scripts/coda_models.py`, which **would rebuild machine-1-1 with 3 threads**
and so change the model under the existing results. If you want all machine-1-1 board results on the
3-thread model, redo the QEMU runs, the Pico run and this run for machine-1-1 together. Otherwise do not
run the `firmware/emu/run_*.sh` scripts before the paper is final.

## 7. Drivers and tools

- **Drivers**: none to install. macOS 26.5 ships Apple drivers for CH340 (USB id 1A86:7523) and CH9102
  (1A86:55D4), CP210x (10C4:EA60, EA70) and FTDI. The CH343 (1A86:55D3) is a standard USB serial device
  and uses the built-in CDC driver. Port names: `/dev/cu.usbserial-XXXX` (CH340, CP210x, FTDI) or
  `/dev/cu.usbmodemXXXX` (CH343). `/dev/cu.wchusbserialXXXX` appears only if WCH's own driver was installed.
- **esptool**: already on this Mac inside PlatformIO (`~/.platformio/packages/tool-esptoolpy`, v4.11.0). The
  script calls it directly; nothing to install.

## 8. Troubleshooting

| Problem | What to do |
|---|---|
| `no ESP32-S3 board found on USB` | Other cable (must be a data cable), other Mac port, check `ls /dev/cu.*` before and after plugging in |
| `the cable is in the ESP32-S3's own USB socket` | Move the cable to the socket labelled UART / COM |
| `more than one possible board` | Unplug the Pico, or give the port as argument |
| esptool: `Failed to connect ... No serial data received` | Automatic reset did not work. **Hold BOOT, tap RESET (RST/EN), release BOOT.** The script asks for this and waits for Enter. It also retries at 115200 baud first |
| `flashed, but the firmware does not answer` | Tap RESET once and run again. Still nothing: `BAUD=115200 firmware/run_esp32s3_real.sh` |
| A run fails in the middle (`timeout: got 0 of ...`) | The script retries each run 3 times. If it gives up, run the same command again. Repeated timeouts: use `BAUD=115200`, or another cable / a direct Mac port instead of a hub |
| `Resource busy` | Close serial monitors (Arduino IDE, `screen`, PlatformIO monitor) |
| `WARNING: the cycle counter does not run at cpu_hz` | Keep the files; scores are still valid, but do not use the ms values. Report it |
| Scores are not bit-identical | That is a finding. Keep `results/boards/esp32s3*` and the logs |
| Start over | `firmware/run_esp32s3_real.sh --force` |

How the script resets the board: on the UART socket, the bridge's RTS line is wired to the chip's reset
pin and DTR to the BOOT pin. Before each run the script pulses RTS with DTR idle, so the chip restarts
into our firmware (never into download mode). This is the `--esp-reset` option of
`scripts/board_probe.py` and `firmware/emu/espdl/probe_espdl.py`.

## 9. What was tested without the board

- Both default images and both 115200 images build (PlatformIO `espressif32@7.1.3`, ESP-IDF 6.1.0).
- `--rehearse`: the script ran end to end against Espressif's QEMU with the same images ("flash" = boot
  the image in QEMU): 9 + 3 runs with 20 probes each, 180/180 and 60/60 scores identical to the references
  and to the Dec 3 QEMU results. Also with `BAUD=115200` (the fallback images boot and answer).
- The summary step on the 12 existing QEMU result files relabelled as real ones (in a temporary folder):
  4500/4500, 1500/1500, and the restart logic (two files deleted, only those two are redone).
- `--dry-run`, `--help`, wrong arguments, missing port, port that does not exist.
- The esptool command line is accepted by esptool (it stops at "port not found").
- The clock-check code ran against QEMU (its numbers mean nothing there).

**Only the board can verify:** port detection by USB id, flashing (automatic reset, baud rate), the RTS
reset, 921600 baud on this bridge chip, real latency, the clock check, and of course the scores from
real silicon.

## 10. After the run: paper integration (proposal, not applied)

`firmware/emu/make_final_esp32s3_real.patch` changes `experiments/make_final.py` (checked on a copy with
relabelled QEMU files: it runs through, all existing assertions hold). Apply with
`git apply --3way firmware/emu/make_final_esp32s3_real.patch`, then
`.venv/bin/python experiments/make_final.py --export`. It follows the Pico code:

- `extract()` also reads `results/boards/esp32s3*.json`; `_board_summary()` adds, for real ESP32-S3 runs,
  `n_identical_to_qemu`, `m_vs_qemu`, `qemu_instr_p50` (same image under QEMU) and `clock_check_hz`, and
  refuses files that came from an emulator port.
- Two new rows in `tab_hw.tex` after the Pico row (red `--` until the files exist):
  `ESP32-S3 (real), ESP-NN & identical & flash & arena & -- & ms` and
  `ESP32-S3 (real), ESP-DL & identical & flash & heap & -- & ms`. Flash is that of the QEMU rows (same image).
- New macros: `\nEspRealSame \nEspRealTotal \nEspRealMs \nEspRealMem \nEspRealFlash \nEspRealMhz
  \nEspRealProbeSeconds \nEspRealEmuSame \nEspRealEmuTotal \nEspRealCyclesPerInstr \nEspRealClockMhz`,
  `\nEspDlRealSame \nEspDlRealTotal \nEspDlRealMs \nEspDlRealMem \nEspDlRealFlash \nEspDlRealEmuSame
  \nEspDlRealEmuTotal \nEspDlRealCyclesPerInstr \nEspDlRealBatchSame \nEspDlRealBatchDiff`,
  `\nRealShiftRatioMin \nRealShiftRatioMax \nEspDlRealSpeedup` (TFLM ms / ESP-DL ms).
- No assertion is added for the real rows: write the sentences after you have seen the numbers.

Sentences for `paper.tex`, to adapt to the outcome (the table grows by two rows; the page budget is tight):

- Hardware targets: "We also flash the two ESP32-S3 images, unchanged, on an ESP32-S3-DevKitC-1
  (Xtensa LX7 at \nEspRealMhz\,MHz)."
- Results: "On the physical ESP32-S3, all \nEspRealSame{} TFLM scores equal the host TFLite scores and all
  \nEspDlRealSame{} ESP-DL scores equal the esp-ppq simulator run one window at a time; both equal the
  emulated chip (\nEspRealEmuSame{} and \nEspDlRealEmuSame{} scores). The mean ESP-DL shift is
  \nRealShiftRatioMin{} to \nRealShiftRatioMax{} times that of TFLite INT8 per-channel on the same chip."
- Cost: "On the ESP32-S3 one inference takes \nEspRealMs\,ms with TFLM and ESP-NN and \nEspDlRealMs\,ms with ESP-DL."
- Abstract, contributions, deviations, conclusion: "under emulation" can become "under emulation and on
  two physical boards"; the deviation "emulation instead of STM32/ESP32 boards" becomes "no STM32 board".
- Also update `docs/emulation.md` ("We have one real board") and CLAUDE.md finding 16.
