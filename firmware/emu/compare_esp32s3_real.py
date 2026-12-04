"""Summary of the real ESP32-S3 runs: real chip vs host reference vs emulated chip (QEMU).

Reads results/boards/ (or --dir):
  esp32s3_<machine>_seed<s>_<variant>.json          real board, TFLite Micro + ESP-NN   (scripts/board_probe.py)
  esp32s3-espdl_<machine>_seed<s>_espdl-s3.json     real board, ESP-DL runtime          (firmware/emu/espdl/probe_espdl.py)
and the emulated runs with the same file names prefixed "qemu-" (from --emu-dir, default: the same folder).
Prints two tables and totals: bit-identical scores vs host TFLite / vs the esp-ppq simulator / vs QEMU,
median latency in ms, memory. Called at the end of firmware/run_esp32s3_real.sh. See docs/esp32s3_real.md.

Usage: compare_esp32s3_real.py [--dir DIR] [--emu-dir DIR] [--expect N_TFLM N_ESPDL]
Exit code: 0 all expected runs present, 1 some missing (the table shows what is there).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=str(ROOT / "results" / "boards"))
ap.add_argument("--emu-dir")
ap.add_argument("--real", default="esp32s3")
ap.add_argument("--emu", default="qemu-esp32s3")
ap.add_argument("--expect", type=int, nargs=2, default=(9, 3), metavar=("N_TFLM", "N_ESPDL"))
a = ap.parse_args()
d, de = Path(a.dir), Path(a.emu_dir or a.dir)


def load(folder, name):
    return {p.name[len(name):]: json.loads(p.read_text()) for p in sorted(folder.glob(f"{name}_machine-*.json"))}


def f32(r, key, m):
    return np.array(r[key][:m], np.float32)


def flash_bytes(build):
    """Flash used, as PlatformIO reports it (text + data of the ELF); None if the build is not on this Mac."""
    p = Path.home() / "Library/Caches/coda-firmware" / build / "esp32s3" / "firmware.bin"
    return p.stat().st_size if p.exists() else None


real, emu = load(d, a.real), load(de, a.emu)
real_dl, emu_dl = load(d, a.real + "-espdl"), load(de, a.emu + "-espdl")
notes = []
for tag, r in list(real.items()) + list(real_dl.items()):
    if "://" in str(r.get("port") or ""):
        notes.append("REHEARSAL: these runs came from an emulator port (socket://...), not from the board.")
        break

# ---- table 1: TFLite Micro + ESP-NN
print(f"\n### {a.real}: TFLite Micro + ESP-NN on the real chip\n")
print("| machine | variant | m | identical to host TFLite | identical to QEMU | max abs(real - host) | "
      "latency ms (median) | p99 ms | cycles / Invoke | cycles per emulated instruction | arena B |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
tot = dict(host=0, m=0, emu=0, m_emu=0)
ms_all, cpi_all, arena_all, hz = [], [], [], None
for tag, r in real.items():
    m, lat = r["m"], r["latency"]
    hz = lat["cpu_hz"]
    dev = f32(r, "scores_device", m)
    host = f32(r, "scores_host_tflite", m)
    n_host = int(np.sum(dev == host))
    assert n_host == r["n_bit_identical_to_host_tflite"]
    e = emu.get(tag)
    if e:
        k = min(m, e["m"])
        same_model = e["board_info"]["model_crc32"] == r["board_info"]["model_crc32"]
        n_emu = int(np.sum(dev[:k] == f32(e, "scores_device", k)))
        cpi = lat["cycles_invoke"]["p50"] / e["latency"]["cycles_invoke"]["p50"]
        emu_txt, cpi_txt = f"{n_emu}/{k}" + ("" if same_model else " (DIFFERENT MODEL)"), f"{cpi:.2f}"
        tot["emu"] += n_emu
        tot["m_emu"] += k
        cpi_all.append(cpi)
    else:
        emu_txt, cpi_txt = "no QEMU run", "-"
    tot["host"] += n_host
    tot["m"] += m
    ms_all.append(lat["ms_invoke_median"])
    arena_all.append(r["arena_used_bytes"])
    print(f"| {r['machine']} | {r['variant']} | {m} | {n_host}/{m} | {emu_txt} | "
          f"{np.abs(dev.astype(np.float64) - host).max():.3g} | {lat['ms_invoke_median']:.2f} | "
          f"{lat['cycles_invoke']['p99'] / hz * 1e3:.2f} | {lat['cycles_invoke']['p50']:.0f} | {cpi_txt} | "
          f"{r['arena_used_bytes']} |")
if not real:
    print(f"| (no {a.real}_*.json in {d}) | | | | | | | | | | |")

# ---- table 2: ESP-DL
print(f"\n### {a.real}-espdl: ESP-DL runtime with the .espdl model on the real chip\n")
print("| machine | m | identical to esp-ppq simulator (one window at a time) | identical to simulator batch "
      "(score cache) | identical to QEMU | int8 outputs differing from simulator | mean shift vs FP32 | "
      "shift / TFLite int8-pc shift | q_hat | latency ms (median) | p99 ms | heap B | counter MHz by the Mac's clock |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
td = dict(b1=0, batch=0, m=0, emu=0, m_emu=0)
ms_dl, heap_dl, ratio_dl, clock = [], [], [], []
for tag, r in real_dl.items():
    m, lat = r["m"], r["latency"]
    dev = f32(r, "scores_device", m)
    e = emu_dl.get(tag)
    if e:
        k = min(m, e["m"])
        n_emu = int(np.sum(dev[:k] == f32(e, "scores_device", k)))
        emu_txt = f"{n_emu}/{k}"
        td["emu"] += n_emu
        td["m_emu"] += k
    else:
        emu_txt = "no QEMU run"
    tfl = real.get(tag.replace("espdl-s3", "int8-pc")) or emu.get(tag.replace("espdl-s3", "int8-pc"))
    if tfl:
        ratio = r["shift_vs_fp32"]["mean"] / tfl["shift_vs_fp32"]["mean"]
        ratio_dl.append(ratio)
    c = r["int8_output_vs_simulator_b1"]
    ck = r.get("clock_check")
    if ck:
        clock.append(ck["measured_hz"])
    td["b1"] += r["n_bit_identical_to_simulator_b1"]
    td["batch"] += r["n_bit_identical_to_simulator"]
    td["m"] += m
    ms_dl.append(lat["ms_invoke_median"])
    heap_dl.append(r["arena_used_bytes"])
    print(f"| {r['machine']} | {m} | {r['n_bit_identical_to_simulator_b1']}/{m} | "
          f"{r['n_bit_identical_to_simulator']}/{m} | {emu_txt} | {c['n_different']} of {c['values']} "
          f"(max {c['max_abs_lsb']} LSB) | {r['shift_vs_fp32']['mean']:.4g} | "
          f"{f'{ratio:.1f}x' if tfl else '-'} | {r['q_hat']:.4g} | {lat['ms_invoke_median']:.3f} | "
          f"{lat['cycles_invoke']['p99'] / lat['cpu_hz'] * 1e3:.3f} | {r['arena_used_bytes']} | "
          + (f"{ck['measured_hz'] / 1e6:.2f} |" if ck else "- |"))
if not real_dl:
    print(f"| (no {a.real}-espdl_*.json in {d}) | | | | | | | | | | | | |")

# ---- totals
print("\n### Summary\n")
print("| firmware on the real ESP32-S3 | runs | identical to host reference | identical to QEMU | "
      "flash B | memory B | latency ms (median of runs) |")
print("|---|---|---|---|---|---|---|")
if real:
    fb = flash_bytes("esp32")
    print(f"| TFLite Micro + ESP-NN | {len(real)} | {tot['host']}/{tot['m']} (host TFLite) | "
          f"{tot['emu']}/{tot['m_emu']} | {fb if fb else '?'} (image file) | arena {min(arena_all)}-{max(arena_all)} | "
          f"{np.median(ms_all):.2f} |")
if real_dl:
    fb = flash_bytes("espdl")
    print(f"| ESP-DL | {len(real_dl)} | {td['b1']}/{td['m']} (esp-ppq simulator, one window at a time); "
          f"{td['batch']}/{td['m']} vs batch-simulated score cache | {td['emu']}/{td['m_emu']} | "
          f"{fb if fb else '?'} (image file) | heap {min(heap_dl)}-{max(heap_dl)} | {np.median(ms_dl):.3f} |")
print()
if real and hz:
    print(f"- Latency = cycle counter (CCOUNT) / {hz / 1e6:.0f} MHz, around Invoke() / run() only "
          "(no serial transfer, no score computation).")
if cpi_all:
    print(f"- TFLM: {np.median(cpi_all):.2f} real clock cycles per emulated instruction (median).")
if ratio_dl:
    print(f"- ESP-DL mean shift is {min(ratio_dl):.1f}x to {max(ratio_dl):.1f}x the TFLite int8-pc shift on these machines "
          "(emulated chip: 4.4x, 3.9x, 13.7x).")
if clock:
    print(f"- Clock check: the cycle counter runs at {np.median(clock) / 1e6:.2f} MHz measured with the Mac's clock.")
for n in notes:
    print(f"- {n}")
missing = (a.expect[0] - len(real), a.expect[1] - len(real_dl))
if missing[0] > 0 or missing[1] > 0:
    print(f"- INCOMPLETE: {max(missing[0], 0)} TFLM run(s) and {max(missing[1], 0)} ESP-DL run(s) are missing "
          f"in {d}. Run firmware/run_esp32s3_real.sh again: it continues where it stopped.")
    raise SystemExit(1)
verdict = []
if real:
    verdict.append("TFLM/ESP-NN: " + ("ALL scores bit-identical to host TFLite" if tot["host"] == tot["m"]
                                      else f"{tot['m'] - tot['host']} scores DIFFER from host TFLite") +
                   (f" and {'all' if tot['emu'] == tot['m_emu'] else 'NOT all'} identical to QEMU" if tot["m_emu"] else ""))
if real_dl:
    verdict.append("ESP-DL: " + ("ALL scores bit-identical to the esp-ppq simulator (one window at a time)"
                                 if td["b1"] == td["m"] else
                                 f"{td['m'] - td['b1']} scores DIFFER from the esp-ppq simulator") +
                   (f" and {'all' if td['emu'] == td['m_emu'] else 'NOT all'} identical to QEMU" if td["m_emu"] else ""))
for v in verdict:
    print(f"- {v}.")
