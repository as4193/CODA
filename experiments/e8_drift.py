"""E8: CODA+online, a drift-handling variant with an inherited relative guarantee.

Device threshold for window t:   t_t = max(tau_d, u_t)
  tau_d  CODA threshold (host conformal (1 - alpha) quantile + conformal (1 - delta) quantile
         of the probe shift; fixed for the whole deployment)
  u_t    label-free online component computed from the device's own scores of windows < t

Because t_t >= tau_d for every t, the alarm indicator of CODA+online is pointwise at most the
alarm indicator of CODA, so on every stretch of the test period its false-alarm count is at most
CODA's. Whatever CODA guarantees relative to the host (Thm. "device matches host") is inherited;
recall is at most min(recall of CODA, recall of the online rule run with the same u_t).
See docs/theory/drift_variant.tex.

Online components (all causal, label-free; "buffer" = last W admitted device scores):
  SQ-W        B3 baseline as in e5_online.py: u_t = conformal (1 - alpha) quantile of the last W
              scores, warm-up (fewer than N_MIN scores) uses the inherited host threshold.
  MAX-W       CODA+online:          t_t = max(tau_d, SQ_t)
  Track / MAX-Track  ACI-style O(1) tracker u <- u * exp(g * (alarm_u - alpha)), g = 0.005, started
              at the inherited threshold (Track) or at tau_d and floored by it (MAX-Track)
  CAP-W-k     CODA+online, capped:  t_t = max(tau_d, min(SQ_t, k * tau_d))   (scores are >= 0)
  GATE-W-rR-hH  CODA+online, alarm-gated update: the score of window t is NOT admitted to the
              buffer if window t is an alarm (s_t > t_t) whose current run of consecutive alarms
              has length in (R, H]. Short runs (<= R, about one window length) are admitted, so
              ordinary exceedances still count; runs longer than H are treated as a regime change
              and admitted again (escape from a deadlock under a permanent level shift).
              The gate changes u_t itself, so its recall is not bounded by SQ's.

Static references: Host (fp32, own tau), B1 (inherited tau), B2 (device recalibrated on its full
calibration scores), CODA (m = 500 in-domain probes, delta = 0.01). Probe draws are those of
e5_online.py / e4_methods.py (np.random.default_rng(0), DRAWS draws of M_PROBES calibration
windows, removed from the host calibration set). Every CODA-based row is the mean over the
DRAWS draws; "xviol" is the share of draws with excess > delta.

Metrics (Stream.metrics of e5_online.py): far, excess (= far - host far), recall_win,
recall_evt, precision, far_chunk_sd (sd of FAR over 10 consecutive chunks), alarm_rate.

Usage: python experiments/e8_drift.py results/scores_time [--workers 4] [--limit N]
       python experiments/e8_drift.py results/scores_time --summary
Output: results/e8_drift.csv (one row per run x back end x alpha x method)
"""
import argparse
import math
import sys
import warnings
from bisect import bisect_left, insort
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from coda import conformal as cf  # noqa: E402
from e5_online import Stream, mean_metrics, md, stream_tracker, warm  # noqa: E402

VARIANTS = ("int8-pc", "w4a8", "espdl-s3")
ALPHAS = (0.01, 0.05)
WINDOWS = (500, 2000)
N_MIN = 100
GAMMA = 0.005     # step of the ACI-style tracker (as in e5_online.py)
DELTA = 0.01
M_PROBES = 500
DRAWS = 10
CAPS = (1.25, 1.5, 2.0, 3.0)
GATES = ((64, 500), (64, 2000), (0, 2000), (8, 2000), (32, 2000), (32, 500))      # (R, H); first = main
SWEEP_ALPHA = 0.05
LEVELS = (0.02, 0.035, 0.05, 0.08, 0.12, 0.2, 0.3)
SWEEP_CAPS = (1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0)
KEYS = ("far", "excess", "alarm_rate", "precision", "recall_win", "recall_evt", "far_chunk_sd",
        "rec_p0", "rec_p1", "rec_p2", "thr_anom_norm")


# ---------------------------------------------------------------- online components

def sliding_quantile(s, W, alpha, n_min=N_MIN):
    """Conformal (1 - alpha) quantile of the last W scores before t (NaN while < n_min)."""
    x = np.asarray(s, dtype=np.float64).tolist()
    out = [math.nan] * len(x)
    buf = []
    for t, xt in enumerate(x):
        n = len(buf)
        if n >= n_min:
            k = math.ceil((n + 1) * (1 - alpha))
            out[t] = buf[k - 1] if k <= n else math.inf
        insort(buf, xt)
        if n >= W:
            del buf[bisect_left(buf, x[t - W])]
    return np.array(out)


def gated(s, W, alpha, floor, R, H, n_min=N_MIN):
    """CODA+online with alarm-gated buffer update; returns the threshold array t_t."""
    x = np.asarray(s, dtype=np.float64).tolist()
    out = [0.0] * len(x)
    buf, fifo = [], deque()
    run = 0
    for t, xt in enumerate(x):
        n = len(buf)
        u = floor
        if n >= n_min:
            k = math.ceil((n + 1) * (1 - alpha))
            u = buf[k - 1] if k <= n else math.inf
        thr = u if u > floor else floor
        out[t] = thr
        if xt > thr:
            run += 1
            if R < run <= H:
                continue                  # withheld: part of a long alarm run
        else:
            run = 0
        insort(buf, xt)
        fifo.append(xt)
        if len(fifo) > W:
            del buf[bisect_left(buf, fifo.popleft())]
    return np.array(out)


# ---------------------------------------------------------------- one run

def one_file(f):
    z = dict(np.load(f))
    st = Stream(z["test_win_labels"])
    fp_cal, fp_all = z["fp32/cal"], z["fp32/test_all"]
    rng = np.random.default_rng(0)
    draws = [rng.choice(len(fp_cal), M_PROBES, replace=False) for _ in range(DRAWS)]
    rows = []
    for v in VARIANTS:
        dv_cal, dv_all = z[f"{v}/cal"], z[f"{v}/test_all"].astype(np.float64)   # float64: exact comparisons
        for alpha in ALPHAS:
            tau = cf.threshold(fp_cal, alpha)
            host = st.metrics(fp_all, tau)
            taud = [cf.threshold(np.delete(fp_cal, idx), alpha) + cf.coda_correction(fp_cal[idx], dv_cal[idx], DELTA)
                    for idx in draws]
            coda_alarm = [dv_all > td for td in taud]

            def row(method, met, xviol=None, level=alpha):
                r = {"run": f.stem, "machine": f.stem.rsplit("_", 1)[0], "variant": v, "alpha": alpha,
                     "level": level, "method": method, "host_far": host["far"], "pi": st.lab.mean()}
                r.update({k: met[k] for k in KEYS if k != "excess"})
                r["excess"] = met["far"] - host["far"]
                r["xviol"] = float(r["excess"] > DELTA) if xviol is None else xviol
                rows.append(r)

            def row_draws(method, thrs, level=alpha):
                # inheritance check (Prop. 1): every alarm of a floored rule is a CODA alarm, draw by draw
                for th, ca in zip(thrs, coda_alarm):
                    assert not np.any((dv_all > th) & ~ca), (f, v, alpha, method)
                ms = [st.metrics(dv_all, th) for th in thrs]
                xv = float(np.mean([m["far"] - host["far"] > DELTA for m in ms]))
                row(method, mean_metrics(ms), xv, level)

            row("Host", host)
            row("B1", st.metrics(dv_all, tau))
            row("B2", st.metrics(dv_all, cf.threshold(dv_cal, alpha)))
            row_draws("CODA", taud)
            for W in WINDOWS:
                sq = sliding_quantile(dv_all, W, alpha)
                row(f"SQ-W{W}", st.metrics(dv_all, warm(sq, tau)))
                row_draws(f"MAX-W{W}", [np.maximum(warm(sq, td), td) for td in taud])
                for k in CAPS:
                    row_draws(f"CAP-W{W}-k{k:g}", [np.maximum(np.minimum(warm(sq, td), k * td), td) for td in taud])
                for R, H in GATES:
                    if W == 500 and (R, H) != GATES[0]:
                        continue
                    row_draws(f"GATE-W{W}-r{R}-h{H}", [gated(dv_all, W, alpha, td, R, H) for td in taud])
            # ACI-style O(1) tracker (e5_online.stream_tracker), alone and floored by CODA. The tracker
            # is driven by its own alarms 1[s_t > u_t], not by the alarms of the max rule.
            row("Track", st.metrics(dv_all, stream_tracker(dv_all, tau, alpha, GAMMA)))
            row_draws("MAX-Track", [np.maximum(stream_tracker(dv_all, td, alpha, GAMMA), td) for td in taud])
            if not np.isclose(alpha, SWEEP_ALPHA):
                continue
            # level sweep: online level a varies, the CODA floor stays at alpha (compare at matched FAR)
            R, H = GATES[0]
            for a in LEVELS:
                for W in WINDOWS:
                    sq = sliding_quantile(dv_all, W, a)
                    row(f"SWEEP-SQ-W{W}", st.metrics(dv_all, warm(sq, tau)), level=a)
                    row_draws(f"SWEEP-MAX-W{W}", [np.maximum(warm(sq, td), td) for td in taud], level=a)
                row_draws(f"SWEEP-GATE-W2000-r{R}-h{H}", [gated(dv_all, 2000, a, td, R, H) for td in taud], level=a)
            for k in SWEEP_CAPS:
                sq = sliding_quantile(dv_all, 2000, alpha)
                row_draws("SWEEP-CAP-W2000", [np.maximum(np.minimum(warm(sq, td), k * td), td) for td in taud], level=k)
    return rows


# ---------------------------------------------------------------- summary

PAPER = ["Host", "B1", "CODA", "SQ-W500", "SQ-W2000", "Track", "MAX-W500", "MAX-W2000", "MAX-Track",
         "CAP-W2000-k2", "GATE-W2000-r64-h500"]
LABEL = {"Host": "Host (FP32, own tau)", "B1": "B1 inherited", "B2": "B2 recalibrated", "CODA": "CODA",
         "SQ-W500": "B3 SQ, W=500", "SQ-W2000": "B3 SQ, W=2000",
         "MAX-W500": "CODA+SQ max, W=500", "MAX-W2000": "CODA+SQ max, W=2000"}


def boot_ci(df, col, n_boot=2000, seed=0):
    """Mean over runs and 95% bootstrap CI over machines (machine = mean over its seeds)."""
    per = df.groupby("machine")[col].mean().to_numpy()
    rng = np.random.default_rng(seed)
    b = per[rng.integers(0, len(per), (n_boot, len(per)))].mean(axis=1)
    return df[col].mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def sweep_summary(df):
    """Recall at matched FAR: mean-over-runs curves (FAR, recall) over the online level / cap, interpolated."""
    d = df[df.method.str.startswith("SWEEP-")]
    if d.empty:
        return
    targets = (0.03, 0.05, 0.08, 0.12, 0.2)
    print(f"\n######## Matched FAR (alpha = {SWEEP_ALPHA}, floor = CODA at alpha): recall interpolated on the "
          "mean-over-runs curve; '-' = FAR not reached")
    for v in VARIANTS:
        out = {}
        for m, g in d[d.variant == v].groupby("method"):
            c = g.groupby("level")[["far", "recall_win", "recall_evt", "precision", "xviol"]].mean().sort_values("far")
            for col in ("recall_win", "recall_evt"):
                out[(m, col)] = [np.interp(t, c.far, c[col]) if c.far.min() <= t <= c.far.max() else np.nan
                                 for t in targets]
            print(v, m, "  ".join(f"[{lv:g}] far {r.far * 100:.1f} rw {r.recall_win * 100:.1f} "
                                  f"re {r.recall_evt * 100:.1f} xv {r.xviol * 100:.1f}" for lv, r in c.sort_index().iterrows()))
        t = pd.DataFrame(out, index=[f"FAR {x * 100:g}%" for x in targets]).T * 100
        t.index = [f"{a} {b}" for a, b in t.index]
        t.index.name = v
        print(md(t, "{:.1f}"), "\n")


def summary(df):
    sweep_summary(df)
    df = df[~df.method.str.startswith("SWEEP-")]
    for alpha in ALPHAS:
        d = df[np.isclose(df.alpha, alpha)]
        print(f"\n######## alpha = {alpha}  ({d.run.nunique()} runs; host FAR {d[d.method == 'Host'].far.mean():.3f})")
        cols = ["far", "excess", "xviol", "recall_win", "recall_evt", "precision", "far_chunk_sd"]
        methods = list(dict.fromkeys(["Host", "B1", "B2", "CODA"] + sorted(m for m in d.method.unique()
                                                                     if m not in ("Host", "B1", "B2", "CODA"))))
        for v in VARIANTS:
            t = (d[d.variant == v].groupby("method")[cols].mean() * 100).loc[methods]
            t.index.name = v
            print(md(t, "{:.1f}"), "\n")
        print("Bootstrap 95% CI over 28 machines (%), paper methods")
        for v in VARIANTS:
            for m in PAPER:
                t = d[(d.variant == v) & (d.method == m)]
                s = "  ".join(f"{c} {mu * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}]"
                              for c in ("far", "excess", "xviol", "recall_win", "recall_evt", "precision", "far_chunk_sd")
                              for mu, lo, hi in [boot_ci(t, c)])
                print(f"{v:9s} {m:22s} {s}")
        print("\nRuns where the host is fine (host FAR <= alpha + delta) vs drifted, int8-pc / w4a8: far / rec-e / xviol (%)")
        for v in ("int8-pc", "w4a8"):
            t = d[(d.variant == v) & d.method.isin(PAPER)].copy()
            t["host"] = np.where(t.host_far <= alpha + DELTA, "ok", "drift")
            print(v, md((t.groupby(["method", "host"])[["far", "recall_evt", "xviol"]].mean() * 100)
                        .unstack("host").loc[PAPER], "{:.1f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores_dir")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    d = Path(args.scores_dir)
    out = d.parent / ("e8_drift_smoke.csv" if args.limit else "e8_drift.csv")
    if not args.summary:
        files = sorted(d.glob("*.npz"))
        files = files[:args.limit] if args.limit else files
        with Pool(min(args.workers, 4)) as pool:
            rows = [r for part in pool.imap_unordered(one_file, files) for r in part]
        df = pd.DataFrame(rows).sort_values(["run", "variant", "alpha", "method"])
        df.to_csv(out, index=False)
        print(f"{df.run.nunique()} runs -> {out} ({len(df)} rows)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary(pd.read_csv(out))


if __name__ == "__main__":
    main()
