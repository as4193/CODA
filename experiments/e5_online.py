"""E5 offline: baseline B3, on-device streaming threshold recalibration (TCUQ / ACI style).

Reads the SMD time-protocol score cache (experiments/cache_scores.py --protocol time) and
replays, for every back end, the device's own score stream of the test period in time order
(stride-1 windows, anomalies included). Every streaming method is label-free and causal: the
threshold used for window t is computed from scores of windows < t only.

Static references (one threshold for the whole test period)
  Host        fp32 scores, host threshold tau(alpha)              (the relative reference)
  B1          device scores, inherited host threshold
  B2          device scores, threshold recalibrated on the device's calibration scores
  CODA        tau(alpha) + conformal (1 - delta) quantile of the shift on m in-domain probes
              (union bound, coda.conformal; mean over DRAWS probe draws)

Streaming methods (B3)
  SQ-W        sliding conformal (1 - alpha) quantile of the device's last W scores (ring buffer,
              in the spirit of the streaming conformal layer of TCUQ). Until N_MIN scores have
              arrived the anchor threshold is used; from N_MIN to W the buffer grows.
  Track-g     O(1) quantile tracker: thr <- thr * exp(g * (alarm - alpha)), started at the anchor.
              This is ACI applied directly to the (log) threshold.
  ACI-host-g  adaptive conformal inference (Gibbs & Candes 2021) over the FIXED host calibration
              scores: thr_t = conformal (1 - alpha_t) quantile, alpha_{t+1} = alpha_t +
              g * (alpha - err_t). Ground truth is not available on the device, so the "error"
              err_t is the alarm itself, 1[s_t > thr_t]. ACI therefore steers the ALARM rate on
              all windows (anomalies included) to alpha, not the false-alarm rate on normal
              windows. alpha_t <= 0 gives thr = +inf, alpha_t >= 1 gives thr = -inf, as in ACI.
  ACI-dev-W-g same update, calibration set = sliding window of the device's last W scores.

Anchors (the combination with CODA)
  (default)   anchor = inherited host threshold (B1): start of Track / ACI-host, warm-up of SQ / ACI-dev
  @CODA       anchor = CODA threshold of probe draw 0: Track starts there, ACI-host uses the host
              calibration scores shifted by CODA's q_d, SQ / ACI-dev use it during warm-up only
  ^CODA       SQ-W with a floor: thr_t = max(CODA threshold, sliding quantile). The threshold is
              never below CODA's, so CODA's bound (device FAR <= host FAR + delta) is kept.

Metrics per (run, back end, alpha, method), all on the same windows (the whole test period):
  far          alarm rate on normal windows;  excess = far - host_far
  alarm_rate   alarm rate on all windows
  precision    fraction of alarms that fall on anomaly windows
  recall_win   alarm rate on anomaly windows;  rec_p0/p1/p2 = same for windows at position
               [0,64) / [64,200) / [200,inf) inside their anomaly segment
  recall_evt   fraction of contiguous anomaly segments with at least one alarm
  thr_rise     median over segments of >= 200 windows of
               (median threshold in the last quarter of the segment) / (threshold at its start)
  thr_anom_norm  median threshold on anomaly windows / median threshold on normal windows
  frac_inf     fraction of windows with threshold = +inf (no alarm possible)
  far_c0..c9   FAR on normal windows in 10 consecutive chunks of the test period;
               far_chunk_sd / far_chunk_max summarize them

Usage: python experiments/e5_online.py results/scores_time [--workers 4]
       python experiments/e5_online.py results/scores_time --summary      (tables from the CSV)
Output: results/e5_online.csv
"""
import argparse
import math
import sys
import warnings
from bisect import bisect_left, insort
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from coda import conformal as cf  # noqa: E402

ALPHAS = (0.01, 0.05, 0.1)
GAMMAS = (0.001, 0.005, 0.02)
WINDOWS = (500, 2000)
N_MIN = 100        # scores needed before a device-window quantile is used (finite at alpha = 0.01)
DELTA = 0.01
M_PROBES = 500
DRAWS = 10
CHUNKS = 10
LONG_EVENT = 200   # windows; segments at least this long are used for thr_rise
POS_BINS = (64, 200)
INF = math.inf


# ---------------------------------------------------------------- streaming thresholds

def stream_window(s, W, alphas=ALPHAS, gammas=GAMMAS, n_min=N_MIN):
    """One causal pass with a sliding buffer of the last W scores.

    Returns (sq, aci): sq[alpha] and aci[(alpha, gamma)] are threshold arrays of len(s);
    entry t uses s[:t] only and is NaN while fewer than n_min scores are buffered (the caller
    fills in the anchor threshold). sq is the conformal (1 - alpha) quantile of the buffer;
    aci is the conformal (1 - alpha_t) quantile with the label-free ACI update.
    """
    x = np.asarray(s, dtype=np.float64).tolist()
    T = len(x)
    cfg = [(a, g) for a in alphas for g in gammas]
    sq = [[math.nan] * T for _ in alphas]
    aci = [[math.nan] * T for _ in cfg]
    at = [a for a, _ in cfg]
    rank = [[math.ceil((n + 1) * (1 - a)) for n in range(W + 1)] for a in alphas]
    buf = []
    for t in range(T):
        xt, n = x[t], len(buf)
        if n >= n_min:
            for i in range(len(alphas)):
                k = rank[i][n]
                sq[i][t] = buf[k - 1] if k <= n else INF
            for j in range(len(cfg)):
                a = at[j]
                k = math.ceil((n + 1) * (1 - a))
                thr = buf[k - 1] if 1 <= k <= n else (INF if k > n else -INF)
                aci[j][t] = thr
                alpha, g = cfg[j]
                at[j] = a + g * (alpha - (xt > thr))
        insort(buf, xt)
        if n >= W:
            del buf[bisect_left(buf, x[t - W])]
    return ({a: np.array(sq[i]) for i, a in enumerate(alphas)},
            {c: np.array(aci[j]) for j, c in enumerate(cfg)})


def stream_aci_fixed(s, cal, alpha, gamma, offset=0.0):
    """Label-free ACI over a fixed calibration set (+ a constant offset). thr[0] = cf.threshold(cal, alpha) + offset."""
    x = np.asarray(s, dtype=np.float64).tolist()
    c = np.sort(np.asarray(cal, dtype=np.float64)).tolist()
    n = len(c)
    out = [0.0] * len(x)
    a = alpha
    for t, xt in enumerate(x):
        k = math.ceil((n + 1) * (1 - a))
        thr = c[k - 1] + offset if 1 <= k <= n else (INF if k > n else -INF)
        out[t] = thr
        a += gamma * (alpha - (xt > thr))
    return np.array(out)


def stream_tracker(s, thr0, alpha, gamma):
    """O(1) multiplicative quantile tracker started at thr0 (> 0): log thr += gamma * (alarm - alpha)."""
    x = np.asarray(s, dtype=np.float64).tolist()
    up, down = math.exp(gamma * (1 - alpha)), math.exp(-gamma * alpha)
    out = [0.0] * len(x)
    q = float(thr0)
    for t, xt in enumerate(x):
        out[t] = q
        q *= up if xt > q else down
    return np.array(out)


def warm(thr, anchor):
    """Replace the NaN warm-up entries of a device-window threshold by the anchor threshold."""
    return np.where(np.isnan(thr), anchor, thr)


# ---------------------------------------------------------------- metrics

class Stream:
    """Labels of one test period, pre-indexed for the metrics."""

    def __init__(self, labels):
        lab = np.asarray(labels) == 1
        T = len(lab)
        d = np.diff(np.r_[0, lab.astype(np.int8), 0])
        self.lab, self.T = lab, T
        self.starts, self.ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]   # segments [start, end)
        pos = np.zeros(T, dtype=np.int64)
        for a, b in zip(self.starts, self.ends):
            pos[a:b] = np.arange(b - a)
        self.pos_masks = [lab & (pos < POS_BINS[0]), lab & (pos >= POS_BINS[0]) & (pos < POS_BINS[1]),
                          lab & (pos >= POS_BINS[1])]
        self.long = [(a, b) for a, b in zip(self.starts, self.ends) if b - a >= LONG_EVENT]
        chunk = (np.arange(T) * CHUNKS) // T
        self.chunk_n = chunk[~lab]
        self.chunk_cnt = np.bincount(self.chunk_n, minlength=CHUNKS).astype(np.float64)
        self.seg_idx = np.c_[self.starts, self.ends].ravel()

    def metrics(self, scores, thr):
        """`thr`: scalar or array of len(scores) (threshold applied to each window)."""
        lab, T = self.lab, self.T
        thr = np.broadcast_to(np.asarray(thr, dtype=np.float64), (T,))
        alarm = np.asarray(scores) > thr
        out = {"far": alarm[~lab].mean(), "alarm_rate": alarm.mean(),
               "recall_win": alarm[lab].mean() if lab.any() else np.nan,
               "precision": alarm[lab].sum() / alarm.sum() if alarm.any() else np.nan}
        for i, m in enumerate(self.pos_masks):
            out[f"rec_p{i}"] = alarm[m].mean() if m.any() else np.nan
        if len(self.starts):
            hits = np.add.reduceat(np.r_[alarm.astype(np.int64), 0], self.seg_idx)[::2]
            out["recall_evt"] = float(np.mean(hits > 0))
        else:
            out["recall_evt"] = np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            rises = [np.median(thr[b - max(1, (b - a) // 4):b]) / thr[a] for a, b in self.long]
            out["thr_rise"] = float(np.nanmedian(rises)) if len(rises) and not np.all(np.isnan(rises)) else np.nan
            out["thr_anom_norm"] = float(np.median(thr[lab]) / np.median(thr[~lab])) if lab.any() else np.nan
            ch = np.bincount(self.chunk_n, weights=alarm[~lab], minlength=CHUNKS) / self.chunk_cnt
        out["frac_inf"] = float(np.mean(thr == INF))
        out["far_chunk_sd"], out["far_chunk_max"] = float(np.nanstd(ch)), float(np.nanmax(ch))
        out.update({f"far_c{i}": c for i, c in enumerate(ch)})
        return out


def mean_metrics(dicts):
    keys = dicts[0].keys()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns (e.g. no long segment)
        return {k: float(np.nanmean([d[k] for d in dicts])) for k in keys}


# ---------------------------------------------------------------- one run

def one_file(f):
    z = dict(np.load(f))
    variants = ["fp32"] + sorted({k.split("/")[0] for k in z if "/" in k} - {"fp32"})
    st = Stream(z["test_win_labels"])
    fp_cal, fp_all = z["fp32/cal"], z["fp32/test_all"]
    rng = np.random.default_rng(0)
    draws = [rng.choice(len(fp_cal), M_PROBES, replace=False) for _ in range(DRAWS)]
    rows = []
    for v in variants:
        dv_cal, dv_all = z[f"{v}/cal"], z[f"{v}/test_all"]
        win = {W: stream_window(dv_all, W) for W in WINDOWS}
        for alpha in ALPHAS:
            tau = cf.threshold(fp_cal, alpha)
            host = st.metrics(fp_all, tau)

            def row(method, family, thr, anchor="B1", W=0, gamma=0.0, met=None):
                met = met or st.metrics(dv_all, thr)
                rows.append({"run": f.stem, "variant": v, "alpha": alpha, "method": method, "family": family,
                             "anchor": anchor, "W": W, "gamma": gamma, "n_test": st.T, "pi": st.lab.mean(),
                             "n_events": len(st.starts), "host_far": host["far"],
                             "excess": met["far"] - host["far"], **met})

            row("Host", "static", None, anchor="-", met=host)
            anchors = {"B1": (tau, fp_cal, 0.0)}   # name -> (threshold, ACI-host calibration set, offset)
            if v != "fp32":
                row("B1", "static", tau, anchor="-")
                row("B2", "static", cf.threshold(dv_cal, alpha), anchor="-")
                coda = []
                for idx in draws:
                    host_cal = np.delete(fp_cal, idx)
                    q = cf.coda_correction(fp_cal[idx], dv_cal[idx], DELTA)
                    coda.append((cf.threshold(host_cal, alpha) + q, host_cal, q))
                row("CODA", "static", None, anchor="-",
                    met=mean_metrics([st.metrics(dv_all, c[0]) for c in coda]))
                anchors["CODA"] = (coda[0][0], coda[0][1], coda[0][2])
            for name, (thr0, cal0, off) in anchors.items():
                sfx = "" if name == "B1" else "@CODA"
                for W in WINDOWS:
                    sq, aci = win[W]
                    row(f"SQ-W{W}{sfx}", "SQ", warm(sq[alpha], thr0), name, W)
                    if name == "CODA":
                        row(f"SQ-W{W}^CODA", "SQ-floor", np.maximum(warm(sq[alpha], thr0), thr0), name, W)
                    for g in GAMMAS:
                        row(f"ACI-dev-W{W}-g{g}{sfx}", "ACI-dev", warm(aci[(alpha, g)], thr0), name, W, g)
                for g in GAMMAS:
                    row(f"Track-g{g}{sfx}", "Track", stream_tracker(dv_all, thr0, alpha, g), name, 0, g)
                    row(f"ACI-host-g{g}{sfx}", "ACI-host", stream_aci_fixed(dv_all, cal0, alpha, g, off), name, 0, g)
    return rows


# ---------------------------------------------------------------- summary tables

TABLE_METHODS = ["Host", "B1", "B2", "CODA", "SQ-W500", "SQ-W2000", "Track-g0.005", "ACI-host-g0.005",
                 "ACI-dev-W2000-g0.005", "ACI-host-g0.005@CODA", "SQ-W2000^CODA"]
TABLE_VARIANTS = ["int8-pc", "w4a8", "espdl-s3"]


def md(df, fmt="{:.1f}"):
    """Small markdown table writer (no extra dependency)."""
    cols = [df.index.name or ""] + [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [fmt.format(x) if isinstance(x, float) else str(x) for x in r]) + " |")
    return "\n".join(lines)


def summary(df, alpha=0.05):
    pp = ["far", "excess", "recall_win", "recall_evt"]
    d = df[np.isclose(df.alpha, alpha)]
    runs = d.run.nunique()
    h = d[(d.method == "Host") & (d.variant == "fp32")]
    print(f"{runs} runs, alpha={alpha}, delta={DELTA}; host FAR {h.far.mean():.3f}, host alarm rate "
          f"{h.alarm_rate.mean():.3f}, host recall win/evt {h.recall_win.mean():.3f}/{h.recall_evt.mean():.3f}; "
          f"mean anomaly-window fraction pi {h.pi.mean():.3f} (pi > alpha in {int((h.pi > alpha).sum())} of {runs} runs); "
          f"mean test windows {h.n_test.mean():.0f}, anomaly segments per run {h.n_events.mean():.1f}\n")

    print(f"== Table 1 (alpha={alpha}): mean over runs, in %. FAR = false alarms on normal windows; "
          "excess = FAR - host FAR (pp); rec-w / rec-e = window / event recall")
    t = d[d.variant.isin(TABLE_VARIANTS) & d.method.isin(TABLE_METHODS)]
    p = (t.groupby(["method", "variant"])[pp].mean() * 100).unstack("variant")
    p = p.swaplevel(axis=1)[[(v, m) for v in TABLE_VARIANTS for m in pp]].loc[TABLE_METHODS]
    p.columns = [f"{v} {m.replace('recall_win', 'rec-w').replace('recall_evt', 'rec-e')}" for v, m in p.columns]
    print(md(p), "\n")

    print(f"== Table 2 (alpha={alpha}, back end int8-pc): failure mode and stability, mean over runs "
          "(thr columns: median over runs)")
    cols = ["alarm_rate", "precision", "rec_p0", "rec_p1", "rec_p2", "far_chunk_sd", "far_chunk_max", "frac_inf"]
    g = t[t.variant == "int8-pc"].groupby("method")
    q = (g[cols].mean() * 100).join(g[["thr_rise", "thr_anom_norm"]].median()).loc[TABLE_METHODS]
    q.columns = ["alarm %", "precision %", "rec pos<64", "rec 64-200", "rec >=200", "chunk FAR sd", "chunk FAR max", "thr=inf %",
                 "thr rise in long anomaly (x)", "thr anomaly/normal (x)"]
    print(md(q, "{:.2f}"), "\n")

    print(f"== All back ends (alpha={alpha}): excess FAR vs host (pp) | % of runs with excess > delta | window recall %")
    a = d[d.method.isin(TABLE_METHODS) & (d.method != "Host")].copy()
    a["xviol"] = a.excess > DELTA
    for col, name in (("excess", "excess pp"), ("xviol", "% runs over delta"), ("recall_win", "window recall %")):
        print(name)
        print(md((a.groupby(["method", "variant"])[col].mean() * 100).unstack("variant")
                 .loc[[m for m in TABLE_METHODS if m != "Host"]]), "\n")

    print("== Step size / window sweep, back ends int8-pc and w4a8, all alphas, B1 anchor (%)")
    s = df[df.variant.isin(["int8-pc", "w4a8"]) & (df.anchor != "CODA")].copy()
    s["alpha"] = s.alpha.map("a={:g}".format)
    sw = (s.groupby(["variant", "alpha", "method"])[["far", "excess", "alarm_rate", "precision", "recall_win",
                                                     "recall_evt", "frac_inf"]].mean() * 100)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 50, "display.float_format", "{:.1f}".format):
        print(sw)

    print("\n== Anchor effect (alpha=%.2f, w4a8): B1 anchor vs CODA anchor, FAR / rec-w (%%)" % alpha)
    w = d[(d.variant == "w4a8") & d.family.isin(["SQ", "SQ-floor", "Track", "ACI-host", "ACI-dev"])].copy()
    w["gamma"] = w.gamma.map("g={:g}".format)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 50, "display.float_format", "{:.1f}".format):
        print((w.groupby(["family", "W", "gamma", "anchor"])[["far", "excess", "recall_win", "recall_evt"]].mean() * 100))

    print("\n== Online method on the fp32 stream vs on device streams (alpha=%.2f): FAR %% / rec-w %%" % alpha)
    o = d[d.method.isin(["SQ-W500", "SQ-W2000", "Track-g0.005", "ACI-host-g0.005", "ACI-dev-W2000-g0.005"])]
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.1f}".format):
        for col in ("far", "recall_win"):
            print(col)
            print((o.groupby(["method", "variant"])[col].mean() * 100).unstack("variant"))

    print(f"\n== Split by host drift (alpha={alpha}): runs where the host itself is fine "
          f"(host FAR <= alpha + delta) vs drifted runs; mean FAR / precision / rec-w / rec-e (%), % runs with excess > delta")
    t = t.copy()
    t["host"] = np.where(t.host_far <= alpha + DELTA, "host ok", "host drifted")
    t["xviol"] = t.excess > DELTA
    for v in ("int8-pc", "w4a8"):
        tv = t[t.variant == v]
        print(v, {k: n // len(TABLE_METHODS) for k, n in tv.host.value_counts().items()})
        sp = (tv.groupby(["method", "host"])[["far", "precision", "recall_win", "recall_evt", "xviol"]].mean() * 100)
        sp = sp.unstack("host").swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False).loc[TABLE_METHODS]
        sp.columns = [" ".join(c) for c in sp.columns]
        print(md(sp), "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores_dir")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summary", action="store_true", help="only print tables from the existing CSV")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N runs (smoke test; writes *_smoke.csv)")
    args = ap.parse_args()
    d = Path(args.scores_dir)
    out = d.parent / ("e5_online_smoke.csv" if args.limit else "e5_online.csv")
    if not args.summary:
        files = sorted(d.glob("*.npz"))
        files = files[:args.limit] if args.limit else files
        with Pool(min(args.workers, 4)) as pool:
            rows = [r for part in pool.imap_unordered(one_file, files) for r in part]
        df = pd.DataFrame(rows).sort_values(["run", "variant", "alpha", "method"])
        df.to_csv(out, index=False)
        print(f"{df.run.nunique()} runs -> {out} ({len(df)} rows)\n")
    df = pd.read_csv(out)
    for a in ALPHAS:
        if a == 0.05 or args.summary:
            summary(df, a)
            print("\n" + "#" * 100 + "\n")


if __name__ == "__main__":
    main()
