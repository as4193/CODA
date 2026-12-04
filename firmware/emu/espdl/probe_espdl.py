"""Probe experiment for the ESP-DL firmware (firmware/emu/espdl): on-chip ESP-DL scores vs esp-ppq's simulator.

Like scripts/board_probe.py, but the model is the .espdl file written by export_espdl.py and the
reference is the esp-ppq simulator (src/coda/runtimes.py espdl(), the "espdl-s3" scores used in the
paper so far) instead of host TFLite. Same probes, same FP32 scores, same JSON layout; the keys that
say "host_tflite" in board_probe.py output are called "simulator" here.

Two simulator references (see export_espdl.py): "simulator" = all windows in one batch, exactly the
scores in results/scores_blocks ("espdl-s3"); "simulator_b1" = one window at a time, which is how the
chip runs. The simulator computes in float32 and rounds, so its result depends slightly on the batch.

Usage: probe_espdl.py --port socket://127.0.0.1:45534 --machine machine-1-1 --seed 0 [--name qemu-esp32s3-espdl]
Output: results/boards/<name>_<machine>_seed<seed>_espdl-s3.json
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import coda_models  # noqa: E402
from coda import conformal as cf  # noqa: E402
from coda_serial import Board  # noqa: E402

ALPHAS = (0.01, 0.05, 0.1)
DELTA = 0.01


def stats(v):
    v = np.asarray(v, np.float64)
    return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
            "p50": float(np.median(v)), "p99": float(np.quantile(v, 0.99)), "max": float(v.max())}


def clock_check(b, cpu_hz, ticks_per_iter, seconds=2.0):
    """Check the cycle counter against the Mac's clock: run the CAL counting loop for about `seconds` and
    divide the reported cycles by the time the Mac measured (minus the round trip of a 1-iteration CAL)."""
    def timed(n):
        t = time.perf_counter()
        c = struct.unpack("<I", b.call("CAL", struct.pack("<I", n)))[0]
        return c, time.perf_counter() - t
    overhead = float(np.median([timed(1)[1] for _ in range(7)]))
    n = max(1, min(int(seconds * cpu_hz / max(ticks_per_iter, 1e-9)), 2**32 - 1))
    cycles, wall = timed(n)
    hz = cycles / max(wall - overhead, 1e-9)
    out = {"loop_iterations": n, "cycles": cycles, "host_seconds": wall, "host_overhead_seconds": overhead,
           "measured_hz": hz, "firmware_cpu_hz": cpu_hz, "ratio": hz / cpu_hz}
    print(f"  clock check: {cycles} cycles in {wall - overhead:.3f} s on the Mac's clock = {hz / 1e6:.2f} MHz "
          f"(firmware says {cpu_hz / 1e6:.0f} MHz; ratio {hz / cpu_hz:.4f})")
    if abs(hz / cpu_hz - 1) > 0.03:
        print("  WARNING: the cycle counter does not run at cpu_hz: do not trust ms values from this run")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--machine", default="machine-1-1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--m", type=int, default=500)
    ap.add_argument("--name", help="target name for the JSON (default: the name the firmware reports)")
    ap.add_argument("--cycle-scale", type=float, default=1.0,
                    help="multiply reported cycle counts by this (emulator: clock ticks -> instructions)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--esp-reset", action="store_true",
                    help="real board on its USB-to-UART port: reset it through RTS first (docs/esp32s3_real.md)")
    ap.add_argument("--clock-check", action="store_true",
                    help="real board: time a long counting loop with the Mac's clock to check that the cycle "
                         "counter really runs at the cpu_hz the firmware reports (latency = cycles / cpu_hz)")
    ap.add_argument("--out", default=str(ROOT / "results" / "boards"))
    a = ap.parse_args()

    bnd = coda_models.get(a.machine, a.seed)
    blob = (coda_models.MODELS / f"{bnd.tag}_espdl-s3.espdl").read_bytes()
    meta = np.load(coda_models.MODELS / f"{bnd.tag}_espdl-s3_meta.npz")
    probes, fp, sim = bnd.probes[:a.m], bnd.probe_fp32[:a.m], meta["sim_probe"][:a.m]
    sim_b1, q_b1, q_batch = meta["sim_probe_b1"][:a.m], meta["sim_q_b1"][:a.m], meta["sim_q_batch"][:a.m]

    b = Board(a.port, a.baud, esp_reset=a.esp_reset)
    info = b.load_model(blob)
    print(f"board: {info['board']} ({info['backend']}); model {info['model_bytes']} B; heap used by the "
          f"model {info['arena_used_bytes']} B; input scale {info['in_scale']}, output scale {info['out_scale']}")
    # instruction-counter self-check: a loop of exactly 2 instructions x n
    n_cal = 1_000_000
    cal_ticks = struct.unpack("<I", b.call("CAL", struct.pack("<I", n_cal)))[0]
    clock = None
    if a.clock_check:
        try:
            clock = clock_check(b, info["cpu_hz"], cal_ticks / n_cal)
        except Exception as e:  # the check is extra information: never lose the run because of it
            print(f"  clock check failed ({e}); continuing without it")
            time.sleep(3)
            b.ser.reset_input_buffer()
    t0 = time.time()
    assert float(meta["out_lsb"]) == info["out_scale"], "output scale differs from the simulator's"
    dev, cyc, cyc_total, q_dev = [], [], [], []
    for i, w in enumerate(probes):
        s, c, ct, _ = b.infer(w)
        dev.append(s), cyc.append(c), cyc_total.append(ct)
        q_dev.append(np.frombuffer(b.call("RECON"), np.int8).reshape(probes.shape[1:]))  # the chip's int8 output
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(probes)}  ({time.time() - t0:.0f}s)", flush=True)
    b.close()
    secs = time.time() - t0
    dev = np.array(dev, np.float32)
    cyc, cyc_total = np.array(cyc) * a.cycle_scale, np.array(cyc_total) * a.cycle_scale
    q_dev = np.array(q_dev).astype(np.int32)

    def int8_cmp(q_ref):
        d = q_dev - q_ref.astype(np.int32)
        return {"values": int(d.size), "n_different": int(np.count_nonzero(d)),
                "max_abs_lsb": int(np.abs(d).max()), "windows_with_a_difference": int(np.any(d != 0, axis=(1, 2)).sum())}

    d_sim = dev.astype(np.float64) - sim
    d_b1 = dev.astype(np.float64) - sim_b1
    shift, sim_shift = dev.astype(np.float64) - fp, sim.astype(np.float64) - fp
    q = cf.coda_correction(fp, dev, DELTA)
    taus = {str(al): cf.threshold(bnd.cal_fp32, al) for al in ALPHAS}
    name = a.name or info["board"]
    hz = info["cpu_hz"]
    res = {
        "board": name, "backend": info["backend"], "machine": a.machine, "seed": a.seed,
        "variant": "espdl-s3", "protocol": "blocks", "block": 128, "model_tag": bnd.tag, "input": "float32",
        "m": len(probes), "delta": DELTA, "board_info": info, "seconds": round(secs, 1),
        "latency": {"cpu_hz": hz, "cycles_invoke": stats(cyc), "cycles_total": stats(cyc_total),
                    "ms_invoke_median": float(np.median(cyc)) / hz * 1e3},
        "arena_used_bytes": info["arena_used_bytes"], "model_bytes": info["model_bytes"],
        "n_bit_identical_to_simulator": int(np.sum(dev == sim.astype(np.float32))),
        "diff_vs_simulator": stats(d_sim), "abs_diff_vs_simulator": stats(np.abs(d_sim)),
        "shift_vs_fp32": stats(shift), "simulator_shift_vs_fp32": stats(sim_shift),
        "n_bit_identical_to_simulator_b1": int(np.sum(dev == sim_b1.astype(np.float32))),
        "diff_vs_simulator_b1": stats(d_b1), "abs_diff_vs_simulator_b1": stats(np.abs(d_b1)),
        "int8_output_vs_simulator": int8_cmp(q_batch), "int8_output_vs_simulator_b1": int8_cmp(q_b1),
        "q_hat": q, "q_hat_simulator": cf.coda_correction(fp, sim, DELTA),
        "tau": taus, "tau_d": {k: v + q for k, v in taus.items()},
        "calibration": {"loop_instructions": 2 * n_cal, "reported_ticks": cal_ticks,
                        "instructions_per_tick": 2 * n_cal / cal_ticks if cal_ticks else None},
        "simulator_matches_score_cache": bool(meta["sim_matches_score_cache"]),
        "model_matches_score_cache": coda_models.matches_score_cache(bnd, a.machine, a.seed),
        "scores_device": dev.tolist(), "scores_simulator": sim.tolist(),
        "scores_simulator_b1": sim_b1.tolist(), "scores_fp32": fp.tolist(),
        "cycles_invoke": cyc.tolist(), "cycles_total": cyc_total.tolist(),
    }
    res["port"] = a.port  # provenance: a /dev/... serial port is hardware, socket://... is an emulator
    if clock:
        res["clock_check"] = clock
    if name.startswith("qemu-"):
        res["emulated"] = True
        res["cycle_scale"] = a.cycle_scale
        res["timing_note"] = ("EMULATOR ESTIMATE, NOT REAL LATENCY: cycles_* are guest instruction counts "
                              "(QEMU -icount) and ms_invoke_median = instructions / cpu_hz. See docs/emulation.md.")
    print(f"\n{name}  {a.machine} seed {a.seed} espdl-s3  ({secs:.0f}s, m={len(probes)})")
    for tag, key, d in (("one window at a time", "_b1", d_b1), ("one batch = score cache", "", d_sim)):
        c = res["int8_output_vs_simulator" + key]
        print(f"  vs esp-ppq simulator ({tag}): scores bit-identical {res['n_bit_identical_to_simulator' + key]}"
              f"/{len(probes)}, max |device - simulator| = {np.abs(d).max():.3g}; int8 outputs: "
              f"{c['n_different']} of {c['values']} differ (max {c['max_abs_lsb']} LSB)")
    print(f"  shift vs FP32: device mean {shift.mean():.3g} (simulator {sim_shift.mean():.3g}) -> "
          f"q_hat {q:.4g} (simulator {res['q_hat_simulator']:.4g})")
    print(f"  counter self-check: {2 * n_cal} instructions reported as {cal_ticks} ticks "
          f"({res['calibration']['instructions_per_tick']:.4f} instructions per tick)")
    if name.startswith("qemu-"):
        print(f"  per Invoke: median {np.median(cyc):.0f} (x{a.cycle_scale:g}); heap used {info['arena_used_bytes']} B")
    else:
        print(f"  latency: median {np.median(cyc):.0f} cycles = {res['latency']['ms_invoke_median']:.3f} ms (run); "
              f"heap used by the model {info['arena_used_bytes']} B; model {info['model_bytes']} B")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}_{a.machine}_seed{a.seed}_espdl-s3.json"
    p.write_text(json.dumps(res, indent=1))
    print(f"saved {p}")


if __name__ == "__main__":
    main()
