"""Compare two targets' probe results in results/boards/, run by run (same machine, seed, variant).

Made for the day the real Pico 2 W is plugged in:
    python firmware/emu/compare_targets.py pico2 qemu-cortex-m33
For each pair it checks that both ran the same model (CRC), counts the windows whose scores are
bit-identical on the two targets, and puts the real cycle count next to the emulated instruction count.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
a, b = sys.argv[1], sys.argv[2]
d = ROOT / "results" / "boards"
print(f"| machine | variant | same model | m | scores identical ({a} vs {b}) | max abs diff | "
      f"{a} cycles/Invoke | {b} cycles/Invoke | ratio |")
print("|---|---|---|---|---|---|---|---|---|")
n = 0
for pa in sorted(d.glob(f"{a}_*.json")):
    pb = d / (b + pa.name[len(a):])
    if not pb.exists():
        continue
    ra, rb = json.loads(pa.read_text()), json.loads(pb.read_text())
    m = min(ra["m"], rb["m"])
    sa, sb = (np.array(r["scores_device"][:m], np.float32) for r in (ra, rb))
    same = ra["board_info"]["model_crc32"] == rb["board_info"]["model_crc32"]
    ca, cb = ra["latency"]["cycles_invoke"]["p50"], rb["latency"]["cycles_invoke"]["p50"]
    print(f"| {ra['machine']} | {ra['variant']} | {'yes' if same else 'NO'} | {m} | {int(np.sum(sa == sb))}/{m} | "
          f"{np.abs(sa.astype(np.float64) - sb).max():.3g} | {ca:.0f} | {cb:.0f} | {ca / cb:.2f} |")
    n += 1
if not n:
    print(f"(no pairs found: run board_probe.py for {a} and {b} first)")
