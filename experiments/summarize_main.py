"""Headline table: inherited threshold vs CODA, per back end.

Reads the CSV written by experiments/e4_methods.py and prints, for alpha (default 0.05), m = 500
in-domain probes and every quantized back end:
  host FAR      false-alarm rate of the full-precision host model with its threshold tau
  copied tau    false-alarm rate on the back end when tau is copied unchanged (baseline B1)
  CODA          false-alarm rate on the back end with tau + q (CODA, union bound)
  excess        back end minus host, in percentage points (limit: +delta)
  >delta        share of probe draws whose excess is above delta (CODA)
  recall        share of anomalous test windows flagged: full recalibration (B2) vs CODA

Usage: python experiments/summarize_main.py results/e4_scores_blocks.csv [--alpha 0.05] [--m 500]
"""
import argparse
import sys

import pandas as pd

ORDER = ["int8-pc", "int8-pt", "w4a8", "ort-int8-pc", "ort-int8-pt", "espdl-s3", "espdl-p4"]
NAMES = {"int8-pc": "TFLite 8-bit per-channel", "int8-pt": "TFLite 8-bit per-tensor", "w4a8": "TFLite 4-bit weights",
         "ort-int8-pc": "ONNX Runtime 8-bit per-channel", "ort-int8-pt": "ONNX Runtime 8-bit per-tensor",
         "espdl-s3": "ESP-DL (ESP32-S3)", "espdl-p4": "ESP-DL (ESP32-P4)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--m", type=int, default=500)
    ap.add_argument("--delta", type=float, default=0.01)
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    d = d[d.alpha == a.alpha]
    if d.empty:
        sys.exit(f"no rows with alpha = {a.alpha} in {a.csv}")
    variants = [v for v in ORDER if v in set(d.variant)] + sorted(set(d.variant) - set(ORDER))
    print(f"{d.run.nunique()} runs, alpha = {a.alpha:g}, delta = {a.delta:g}, m = {a.m} in-domain probes "
          f"(bound: host FAR + {100 * a.delta:g} points)\n")
    hdr = f"{'back end':32s} {'host FAR':>9s} {'copied tau':>11s} {'CODA':>7s} {'excess':>8s} {'>delta':>7s} {'recall B2':>10s} {'CODA':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for v in variants:
        s = d[d.variant == v]
        b1, b2 = s[s.method == "B1"], s[s.method == "B2"]
        co = s[(s.method == "CODA") & (s.source == "cal") & (s.m == a.m)]
        if b1.empty or co.empty:
            continue
        print(f"{NAMES.get(v, v):32s} {100 * b1.host_far.mean():8.1f}% {100 * b1.far.mean():10.1f}% "
              f"{100 * co.far.mean():6.1f}% {100 * co.excess.mean():+7.1f} {100 * co.xviol.mean():6.1f}% "
              f"{b2.recall.mean():10.2f} {co.recall.mean():6.2f}")
    print("\nexcess and >delta are for CODA; copied tau is the inherited threshold (no correction).")


if __name__ == "__main__":
    main()
