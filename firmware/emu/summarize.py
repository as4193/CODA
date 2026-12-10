"""Table of the emulated-board probe results in results/boards/. Usage: summarize.py [board-name ...]"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
names = sys.argv[1:] or ["qemu-cortex-m33", "qemu-esp32s3"]
print("| target | machine | variant | m | identical to host TFLite | max abs(device-host) | "
      "mean shift vs FP32 | q_hat | instr./Invoke (median) | arena B |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n in names:
    for p in sorted(Path(os.environ.get("OUT", ROOT / "results" / "boards")).glob(f"{n}_*.json")):
        r = json.loads(p.read_text())
        d = np.abs(np.array(r["scores_device"], np.float64) - np.array(r["scores_host_tflite"], np.float64))
        print(f"| {r['board']} ({r['backend']}) | {r['machine']} | {r['variant']} | {r['m']} | "
              f"{r['n_bit_identical_to_host_tflite']}/{r['m']} | {d.max():.3g} | "
              f"{r['shift_vs_fp32']['mean']:.3g} | {r['q_hat']:.3g} | "
              f"{r['latency']['cycles_invoke']['p50']:.0f} | {r['arena_used_bytes']} |")

# ESP-DL runs (firmware/emu/espdl/probe_espdl.py): reference is the esp-ppq simulator, not host TFLite
espdl = sorted(Path(os.environ.get("OUT", ROOT / "results" / "boards")).glob("qemu-esp32s3-espdl_*.json"))
if espdl and (len(sys.argv) == 1 or "qemu-esp32s3-espdl" in sys.argv):
    print("\n| target | machine | m | identical to simulator, 1 window at a time | identical to simulator, "
          "one batch (score cache) | max abs(device-cache) | int8 outputs differing from the cache | "
          "mean shift vs FP32: device / cache | q_hat: device / cache | instr./Invoke (median) | heap B |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for p in espdl:
        r = json.loads(p.read_text())
        c = r["int8_output_vs_simulator"]
        print(f"| {r['board']} ({r['backend']}) | {r['machine']} | {r['m']} | "
              f"{r['n_bit_identical_to_simulator_b1']}/{r['m']} | {r['n_bit_identical_to_simulator']}/{r['m']} | "
              f"{r['abs_diff_vs_simulator']['max']:.3g} | {c['n_different']} of {c['values']} (max {c['max_abs_lsb']} LSB) | "
              f"{r['shift_vs_fp32']['mean']:.3g} / {r['simulator_shift_vs_fp32']['mean']:.3g} | "
              f"{r['q_hat']:.4g} / {r['q_hat_simulator']:.4g} | {r['latency']['cycles_invoke']['p50']:.0f} | "
              f"{r['arena_used_bytes']} |")
