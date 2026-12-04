"""Summary tables for docs/results_w4better.md (stronger 4-bit models, SMD block split).

Inputs: results/scores_blocks_w4better/*.npz (cache_scores.py --extra-variants w4a8-mse,w4a8-qat)
and results/e4_scores_blocks_w4better.csv (e4_methods.py --repeats 20 on that folder).
Per back end: AUC (FP32 vs device), mean |score shift| on held-out normal windows (and relative
to naive w4a8), B1 (inherited tau) mean excess and share of runs above delta, CODA (union,
m = 500 in-domain probes) mean excess and share of draws above delta, recall of B2 / CODA / CODA-J /
CODA-conv. Prints Markdown.
Usage: python experiments/summarize_w4better.py [results dir]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
FOLDER = "scores_blocks_w4better"
VARIANTS = ("int8-pc", "w4a8", "w4a8-mse", "w4a8-qat")
M, DELTA = 500, 0.01


def per_run():
    rows = []
    for f in sorted((R / FOLDER).glob("*.npz")):
        z = np.load(f)
        lab = z["test_win_labels"] == 1
        fp_tn = z["fp32/test_normal"].astype(np.float64)
        auc_fp = roc_auc_score(lab, z["fp32/test_all"])
        for v in VARIANTS:
            sh = z[f"{v}/test_normal"].astype(np.float64) - fp_tn
            rows.append({"run": f.stem, "variant": v, "auc_fp32": auc_fp, "auc_dev": roc_auc_score(lab, z[f"{v}/test_all"]),
                         "abs_shift": np.abs(sh).mean(), "shift": sh.mean(), "rel_shift": np.median(np.abs(sh) / fp_tn)})
    return pd.DataFrame(rows)


def main():
    pr = per_run()
    pr["dauc"] = pr.auc_dev - pr.auc_fp32
    naive = pr[pr.variant == "w4a8"].set_index("run").abs_shift
    pr["shift_vs_naive"] = pr.abs_shift / pr.run.map(naive)
    e4 = pd.read_csv(R / f"e4_{FOLDER}.csv")
    n = pr.run.nunique()
    print(f"{n} runs ({pr.run.str.split('_').str[0].nunique()} machines)\n")
    print("| back end | AUC FP32 | AUC device | mean dAUC | max abs dAUC | mean abs shift (x1e-4) | vs naive w4a8 | "
          "median rel. shift |")
    print("|---|---|---|---|---|---|---|---|")
    for v in VARIANTS:
        p = pr[pr.variant == v]
        print(f"| {v} | {p.auc_fp32.mean():.3f} | {p.auc_dev.mean():.3f} | {p.dauc.mean():+.3f} | "
              f"{p.dauc.abs().max():.3f} | {1e4 * p.abs_shift.mean():.2f} | {p.abs_shift.mean() / naive.mean():.2f} "
              f"(median per run {p.shift_vs_naive.median():.2f}) | {p.rel_shift.median():.3f} |")
    for alpha in (0.05, 0.01):
        a = e4[(e4.alpha == alpha)]
        base = lambda meth, v: a[(a.method == meth) & (a.variant == v)]
        probe = lambda meth, v: a[(a.method == meth) & (a.variant == v) & (a.source == "cal") & (a.m == M)]
        print(f"\nalpha = {alpha}, delta = {DELTA}, m = {M} in-domain probes, {n} runs; excess in pp; "
              "share above delta: runs (B1) or draws (CODA)\n")
        print("| back end | host FAR | B1 excess | B1 runs > delta | CODA excess | CODA draws > delta | "
              "recall B2 | recall CODA | CODA - B2 (pp) | recall CODA-J | recall CODA-conv |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for v in VARIANTS:
            b1, b2, c = base("B1", v), base("B2", v), probe("CODA", v)
            cj, cc = probe("CODA-J", v), probe("CODA-conv", v)
            print(f"| {v} | {100 * b1.host_far.mean():.1f} % | {100 * b1.excess.mean():+.2f} | {100 * b1.xviol.mean():.1f} % | "
                  f"{100 * c.excess.mean():+.2f} | {100 * c.xviol.mean():.2f} % | {b2.recall.mean():.3f} | "
                  f"{c.recall.mean():.3f} | {100 * (c.recall.mean() - b2.recall.mean()):+.1f} | {cj.recall.mean():.3f} | "
                  f"{cc.recall.mean():.3f} |")
        print("\nOther corrections (mean excess pp / share of draws above delta):\n")
        print("| back end | CODA-J | CODA-conv | B2m | CODA synth probes |")
        print("|---|---|---|---|---|")
        for v in VARIANTS:
            cell = lambda d: f"{100 * d.excess.mean():+.2f} / {100 * d.xviol.mean():.1f} %"
            syn = a[(a.method == "CODA") & (a.variant == v) & (a.source == "synth") & (a.m == M)]
            print(f"| {v} | {cell(probe('CODA-J', v))} | {cell(probe('CODA-conv', v))} | {cell(probe('B2m', v))} | "
                  f"{cell(syn)} |")


if __name__ == "__main__":
    main()
