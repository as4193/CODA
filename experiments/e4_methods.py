"""E4 offline: probe-budget study and budget-matched method comparison.

Extends e3_correction.py (kept unchanged for Progress Report 1) with small probe counts,
budget-matched baselines, a per-device (PAC) variant, and realignment baselines. Reads the
score cache written by experiments/cache_scores.py and aggregates over probe draws per run.

All methods are judged against the same bound: device FAR <= host FAR(alpha) + delta.
  B1          copy the host threshold tau(alpha)
  B2 / B2+    recalibrate on the full device calibration set at alpha / alpha + delta
  B2m / B2m+  recalibrate on the m probes at alpha / alpha + delta   (in-domain probes only)
  CODA        tau(alpha) + conformal (1 - delta) quantile of the probe shift (union bound)
  CODA-PAC    same with a binomial rank: P(shift exceedance > delta) <= gamma per device
  CODA-J      paired in-domain probes (alpha + delta)                 (in-domain probes only)
  CODA-conv   quantile of host score + probe shift at alpha; CODA-conv+ at alpha + delta
  CODA-auto   CODA-conv+ if |Kendall tau(score, shift)| <= kendall_max on the probes, else CODA
  MeanShift   tau(alpha) + mean probe shift                   (realignment, no guarantee)
  Affine      match probe mean and std of device vs host scores (realignment, no guarantee)
Usage: python experiments/e4_methods.py results/scores_blocks [--repeats 10] [--workers 4]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from coda import conformal as cf  # noqa: E402

ALPHAS = (0.01, 0.05, 0.1)
MS = (10, 20, 50, 100, 200, 500)
SOURCES = ("cal", "other", "synth")
GAMMA = 0.1
KENDALL_MAX = 0.1


def thresholds(pf, pd_, host_cal, alpha, delta, in_domain):
    """Device thresholds of every probe-based method for one probe draw."""
    shift = np.sort(pd_.astype(np.float64) - pf.astype(np.float64))
    m = len(shift)
    tau = cf.threshold(host_cal, alpha)
    k = cf.pac_rank(m, delta, GAMMA)
    kendall = cf.shift_score_dependence(pf, pd_)
    conv_plus = cf.coda_conv(pf, pd_, host_cal, alpha + delta)
    coda = tau + cf.conformal_quantile(shift, 1 - delta)
    out = {
        "CODA": coda,
        "CODA-PAC": tau + (shift[k - 1] if k <= m else np.inf),
        "CODA-conv": cf.coda_conv(pf, pd_, host_cal, alpha),
        "CODA-conv+": conv_plus,
        "CODA-auto": conv_plus if abs(kendall) <= KENDALL_MAX and np.isfinite(conv_plus) else coda,
        "MeanShift": tau + shift.mean(),
        "Affine": pd_.mean() + pd_.std() / max(pf.std(), 1e-12) * (tau - pf.mean()),
    }
    if in_domain:
        out["B2m"] = cf.threshold(pd_, alpha)
        out["B2m+"] = cf.threshold(pd_, alpha + delta)
        out["CODA-J"] = cf.coda_joint(pf, pd_, host_cal, alpha, delta)
    return out, kendall


def one_file(args):
    f, repeats, delta = args
    z = dict(np.load(f))
    variants = sorted({k.split("/")[0] for k in z if "/" in k} - {"fp32"})
    lab = z["test_win_labels"] == 1
    rng = np.random.default_rng(0)
    rows = []
    for v in variants:
        fp_cal, dv_cal = z["fp32/cal"], z[f"{v}/cal"]
        fp_tn, dv_tn, dv_anom = z["fp32/test_normal"], z[f"{v}/test_normal"], z[f"{v}/test_all"][lab]
        for alpha in ALPHAS:
            host_far = cf.far(fp_tn, cf.threshold(fp_cal, alpha))

            def row(method, src, m, taus, kendall=np.nan):
                taus = np.atleast_1d(np.asarray(taus, dtype=np.float64))
                fars = np.array([cf.far(dv_tn, t) for t in taus])
                rec = np.array([np.mean(dv_anom > t) for t in taus])
                rows.append({"run": f.stem, "variant": v, "alpha": alpha, "delta": delta, "source": src, "m": m,
                             "method": method, "host_far": host_far, "far": fars.mean(), "far_sd": fars.std(),
                             "excess": fars.mean() - host_far, "xviol": np.mean(fars - host_far > delta),
                             "recall": rec.mean(), "inf": np.mean(~np.isfinite(taus)), "kendall": kendall})

            row("B1", "-", 0, cf.threshold(fp_cal, alpha))
            row("B2", "-", len(fp_cal), cf.threshold(dv_cal, alpha))
            row("B2+", "-", len(fp_cal), cf.threshold(dv_cal, alpha + delta))
            for src in SOURCES:
                fp_pool, dv_pool = z[f"fp32/{src}"], z[f"{v}/{src}"]
                for m in MS:
                    if m >= len(fp_pool):
                        continue
                    acc, kens = {}, []
                    for _ in range(repeats):
                        idx = rng.choice(len(fp_pool), m, replace=False)
                        host_cal = np.delete(fp_cal, idx) if src == "cal" else fp_cal
                        th, ken = thresholds(fp_pool[idx], dv_pool[idx], host_cal, alpha, delta, src == "cal")
                        kens.append(ken)
                        for name, t in th.items():
                            acc.setdefault(name, []).append(t)
                    for name, ts in acc.items():
                        row(name, src, m, ts, float(np.nanmean(kens)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores_dir")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    d = Path(args.scores_dir)
    jobs = [(f, args.repeats, args.delta) for f in sorted(d.glob("*.npz"))]
    with Pool(args.workers) as pool:
        rows = [r for part in pool.imap_unordered(one_file, jobs) for r in part]
    df = pd.DataFrame(rows)
    tag = "" if args.delta == 0.01 else f"_d{args.delta}"
    out = d.parent / f"e4_{d.name}{tag}.csv"
    df.to_csv(out, index=False)
    print(f"{df.run.nunique()} runs -> {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
