# CODA: Calibrate Once, Deploy Anywhere

[![tests](https://github.com/as4193/CODA/actions/workflows/tests.yml/badge.svg)](https://github.com/as4193/CODA/actions/workflows/tests.yml)

An anomaly detector is trained on a host computer and its alarm threshold τ is calibrated there
(split conformal: at most α of normal windows cross it). To run on a microcontroller, the model is
quantized, which shifts its scores, so the copied threshold can lose that guarantee.
CODA keeps τ and lets each quantized back end (toolchain + bit width) add one measured correction:
q, a conformal (1 − δ) quantile of the score shift (back-end score − host score) on m unlabeled probe
windows. The back end then uses τ + q, and its false-alarm rate is at most α + δ (union bound, on
average over probe draws, if the probes are exchangeable with the test windows).

## Quick start (macOS or Linux)

```sh
git clone https://github.com/as4193/CODA.git && cd CODA
make test     # creates .venv (Python 3.11, pinned packages), runs the unit tests
make demo     # one server machine, end to end: copied threshold vs CODA
```

`make` calls `scripts/setup.sh`, which uses [uv](https://docs.astral.sh/uv/) if installed (it also
fetches Python 3.11) and otherwise `python3.11`. The first setup downloads about 1.5 GB of packages
(TensorFlow, PyTorch CPU for Espressif's quantizer, ONNX Runtime) and takes 5–30 minutes depending on the connection;
later runs reuse `.venv`. Without `make`, run the scripts directly:
`scripts/setup.sh`, `scripts/get_smd.sh`, `scripts/demo.sh`.

### What the demo does

`scripts/demo.sh [machine] [seed]` (default `machine-3-11`, seed 0):

1. downloads the Server Machine Dataset (SMD) at a pinned commit and checks it against `data/smd_sha256.txt`;
2. trains the convolutional autoencoder at full precision, calibrates τ (α = 5%), and quantizes the
   same model with every back end: TFLite 8-bit (per-channel, per-tensor), TFLite 4-bit weights,
   ONNX Runtime 8-bit (per-channel, per-tensor), and Espressif ESP-DL (ESP32-S3, ESP32-P4);
3. for each back end, draws 500 probe windows 20 times and compares the copied threshold with CODA
   (δ = 1 point);
4. prints the table below (`experiments/summarize_main.py`).

Output on macOS (Apple Silicon; about 2 minutes after the one-time package install and data download):

```
1 runs, alpha = 0.05, delta = 0.01, m = 500 in-domain probes (bound: host FAR + 1 points)

back end                          host FAR  copied tau    CODA   excess  >delta  recall B2   CODA
-------------------------------------------------------------------------------------------------
TFLite 8-bit per-channel              3.5%        3.7%    3.1%    -0.3    0.0%       1.00   1.00
TFLite 8-bit per-tensor               3.5%        4.2%    2.8%    -0.6    0.0%       1.00   1.00
TFLite 4-bit weights                  3.5%      100.0%    1.7%    -1.7    0.0%       0.99   0.99
ONNX Runtime 8-bit per-channel        3.5%        4.0%    3.0%    -0.5    0.0%       1.00   1.00
ONNX Runtime 8-bit per-tensor         3.5%        4.2%    2.7%    -0.7    0.0%       1.00   1.00
ESP-DL (ESP32-S3)                     3.5%       15.6%    0.0%    -3.5    0.0%       0.99   0.99
ESP-DL (ESP32-P4)                     3.5%       15.0%    0.2%    -3.3    0.0%       0.99   0.99
```

On Linux the last digit can differ (floating-point differences between platforms); the picture is
the same (4-bit: about 100% with the copied threshold, under 2% with CODA). The GitHub Actions run of
every commit executes this demo; its log shows the Linux table.

Columns: false-alarm rate of the host model, of the back end with the copied τ, and with CODA's τ + q;
CODA's excess over the host (limit +1 point) and its share of probe draws above that limit; recall
(share of anomalous windows flagged) with full recalibration on all calibration data (B2) and with CODA.
The demo machine is a hard case on purpose; averages over all machines come from `make all`.
CODA's rate can be well below the host's (0.0% on ESP-DL here): the correction covers the largest
shifts, so it is conservative when the shift varies a lot between windows; the price is recall.
`make clean-results` removes generated results (keeps the data).

## Full experiment

```sh
make all                  # 28 machines x 5 seeds = 140 models, block split + time split (drift)
WORKERS=4 make all        # more processes (each uses 3 TensorFlow threads)
make nasa                 # also NASA SMAP and MSL (telemetry score)
```

This retrains every model and takes many hours on a laptop CPU; finished runs are skipped, so it
can be stopped and restarted. At the end it prints the same table averaged over all 140 models
(block split), and the drift results (time split, where even the host is far above α, so the
excess over the host is the quantity to compare).

Expected averages over the 140 models (block split, α = 5%, m = 500):

| back end | host FAR | copied τ | CODA |
|---|---|---|---|
| TFLite 8-bit per-channel | 4.8% | 4.9% | 4.5% |
| TFLite 4-bit weights | 4.8% | 46.4% | 1.9% |
| ESP-DL (ESP32-S3) | 4.8% | 8.2% | 3.4% |

Training is bit-reproducible for a fixed number of TensorFlow threads (3, set by the scripts).

## Other experiments

| script | what it does |
|---|---|
| `experiments/cache_scores.py` | train, calibrate, quantize, and cache all scores per (machine, seed); options for dataset, split, detector (`--model conv/dense/gru/lstm`), window length, width |
| `experiments/e4_methods.py` | copied threshold, recalibration (B2, B2m), CODA and its variants (CODA-J, CODA-conv, CODA-PAC), realignment baselines, small probe counts |
| `experiments/e5_online.py` | on-device streaming recalibration baselines under drift |
| `experiments/e6_probe_sources.py` | synthetic probes (VAR(1), AR(1), noise, other machines) instead of real windows |
| `experiments/e8_drift.py` | CODA with an online floor under drift |
| `experiments/sim_theory.py` | numerical checks of the bounds (numpy only, no data needed) |
| `scripts/run_ablations.sh` | other detectors, window lengths, widths, NASA datasets |

## Microcontrollers

`firmware/` runs the same quantized models on microcontrollers and compares the on-chip scores with
the host: Raspberry Pi Pico 2 W and ESP32-S3 (real boards), and the Cortex-M33 and ESP32-S3 under
QEMU (no hardware needed). See [firmware/README.md](firmware/README.md).

## Layout

- `src/coda/`: data loading and splits, models, conformal calibration and CODA, quantization, other runtimes
- `experiments/`: experiment scripts (above)
- `firmware/`: microcontroller firmware, emulation and board scripts
- `scripts/`: setup, dataset download, demo and full-run scripts, board tools
- `tests/`: unit tests (tests that need a dataset skip themselves if it is missing)
- `results/`: outputs (not tracked)

## Data

- SMD (OmniAnomaly release, MIT license): `scripts/get_smd.sh`
- NASA SMAP and MSL (telemanom release): `scripts/get_nasa.sh`

Both are pinned and checked against the SHA-256 files in `data/`.
