"""E6: which probe windows can CODA use? A study of probe generators (SMD, blocks protocol).

gen      For each (machine, seed): retrain the host model exactly as experiments/cache_scores.py
         does (same splits, same train call, same random stream for the representative windows,
         3 TF intra-op threads), check the scores against results/scores_blocks bit for bit,
         build probe pools with experiments/probe_generators.py and score them with the host
         model (fp32) and the back ends int8-pc, w4a8 (coda.quantize) and espdl-s3 (coda.runtimes).
         Writes results/probes_extra/<machine>_seed<seed>.npz with fp32/<pool>, <variant>/<pool>,
         the scores of cal / test_normal / test_all, labels, and match/<key> flags (1 = equal to
         the cache).
feat     Host-only statistics of each pool inside the FP32 model (Frechet distance of bottleneck
         activations to calibration windows, activation energy per layer), for the diagnostics.
         Rebuilds the pools and checks them against the stored FP32 scores. -> probes_extra/feat/.
analyze  Reads those files only. Conventions of e4_methods.py: alpha in {0.01, 0.05, 0.1},
         delta = 0.01, m in {100, 500}, 20 probe draws per run, methods CODA (union bound),
         CODA-conv, Affine, MeanShift; excess = device FAR - host FAR(alpha) on test_normal,
         xviol = share of draws with excess > delta, recall on anomalous test windows.
         Also: how close each pool's shift / host-score distribution is to the in-domain one and
         host-side diagnostics. Writes e6_methods.csv, e6_dist.csv, e6_tables.md to results/probes_extra/.

Pools (2000 windows unless noted): see probe_generators.py for the statistics each one uses.
  cal (reference, real calibration windows), held (real windows of the 10 % probe split, all of
  them), ar1, iid, unif, ar1_acf, chol_ar, var1, ar1_sweep, var1_sweep, match_ar1, match_var1,
  ae_ar1, ae_unif, ae_other, ae_var1, dec_gauss, phase, phase_ind, blockshuf, chanboot, mixup,
  other, other_resc.
  match_*: AR(1) / VAR(1) noise whose amplitude is tuned per window on the host so that the
  host-score distribution equals that of the held windows (probe_generators.tune_amplitude).
  Surrogates (phase, phase_ind, blockshuf, chanboot, mixup) are built from the held windows.

Usage: python experiments/e6_probe_sources.py gen [--machines ...] [--seeds 0 1 2] [--worker i --workers n]
       python experiments/e6_probe_sources.py feat [--seeds 0 1 2] [--worker i --workers n]
       python experiments/e6_probe_sources.py analyze [--workers 3] [--seeds 0]
       python experiments/e6_probe_sources.py tables [--seeds 0]     (markdown tables from the CSVs)
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "results" / "probes_extra"
CACHE = ROOT / "results" / "scores_blocks"
VARIANTS = ("int8-pc", "w4a8", "espdl-s3")
N_REPRESENTATIVE, N_POOL = 500, 2000

ALPHAS, DELTA, MS, REPEATS = (0.01, 0.05, 0.1), 0.01, (100, 500), 20
METHODS = ("CODA", "CODA-conv", "Affine", "MeanShift")


# ------------------------------------------------------------------------------- gen
def build_pools(machine: str, seed: int):
    """Train the host model and build every pool. Deterministic for (machine, seed, 3 threads)."""
    import tensorflow as tf  # threads were set in main() before any TF op
    import probe_generators as G
    from coda.data import load_entity, make_splits, smd_machines, windows
    from coda.model import build_autoencoder, score_fp32, train

    assert tf.config.threading.get_intra_op_parallelism_threads() == 3
    # --- identical to cache_scores.run (same order of rng calls)
    rng = np.random.default_rng(seed)
    s = make_splits(machine, protocol="blocks", seed=seed)
    model = train(build_autoencoder(s.fit.shape[1], s.fit.shape[2]), s.fit, seed)
    rep = s.fit[rng.choice(len(s.fit), min(N_REPRESENTATIVE, len(s.fit)), replace=False)]
    ms = smd_machines()
    other_m = ms[(ms.index(machine) + 1) % len(ms)]
    other_all = windows(load_entity(other_m)[0], s.fit.shape[1], 8)
    other = other_all[rng.choice(len(other_all), min(N_POOL, len(other_all)), replace=False)]
    ar1 = G.ar1(s.fit, N_POOL, rng)                      # = cached "synth" pool
    # --- new pools, separate random stream
    g = np.random.default_rng([seed, 6])
    L, F = s.fit.shape[1:]
    st, src = G.stats(s.fit), s.probe_pool
    ae = lambda x: G._clip(model.predict(x, batch_size=1024, verbose=0))
    pools = {"cal": s.cal, "test_normal": s.test_normal, "test_all": s.test_all, "held": src,
             "ar1": ar1, "other": other}
    pools["iid"] = G.iid(st, N_POOL, L, g)
    pools["unif"] = G.unif(N_POOL, L, F, g)
    pools["ar1_acf"] = G.ar1_acf(st, N_POOL, L, g)
    pools["chol_ar"] = G.chol_ar(st, N_POOL, L, g)
    pools["var1"] = G.var1(st, N_POOL, L, g)
    pools["ar1_sweep"] = G.ar1_sweep(st, N_POOL, L, g)
    pools["var1_sweep"] = G.var1_sweep(st, N_POOL, L, g)
    held_fp = score_fp32(model, src)                     # in-domain host scores (stay on the host)
    fp = lambda x: score_fp32(model, x)
    for name, dev_fn in (("match_ar1", G.ar1_dev), ("match_var1", G.var1_dev)):
        targets = g.permutation(np.quantile(held_fp, (np.arange(N_POOL) + 0.5) / N_POOL))
        pools[name] = G.tune_amplitude(fp, st["mu"], dev_fn(st, N_POOL, L, g), targets)
    pools["ae_ar1"], pools["ae_unif"] = ae(pools["ar1"]), ae(pools["unif"])
    pools["ae_other"], pools["ae_var1"] = ae(other), ae(pools["var1"])
    pools["dec_gauss"] = G.dec_gauss(model, s.fit, N_POOL, g)
    pools["phase"] = G.phase(src, N_POOL, g)
    pools["phase_ind"] = G.phase(src, N_POOL, g, independent=True)
    pools["blockshuf"] = G.blockshuf(src, N_POOL, g)
    pools["chanboot"] = G.chanboot(src, N_POOL, g)
    pools["mixup"] = G.mixup(src, N_POOL, g)
    pools["other_resc"] = G.rescale(other, other_all, st)
    return s, model, rep, pools, other_m, st


def gen_run(machine: str, seed: int):
    from coda.model import score_fp32
    from coda.quantize import convert, score_int8
    from coda.runtimes import build as build_runtime

    t0 = time.time()
    s, model, rep, pools, other_m, st = build_pools(machine, seed)
    arrs = {"test_win_labels": s.test_win_labels}
    scorers = {"fp32": lambda x: score_fp32(model, x)}
    for v in ("int8-pc", "w4a8"):
        scorers[v] = (lambda tfl: (lambda x: score_int8(tfl, x)))(convert(model, rep, v))
    scorers["espdl-s3"] = build_runtime("espdl-s3", model, rep)
    for v, fn in scorers.items():
        for k, x in pools.items():
            arrs[f"{v}/{k}"] = fn(x)
    # --- bit-for-bit check against the cache
    cache_f, flags = CACHE / f"{machine}_seed{seed}.npz", {}
    if cache_f.exists():
        z = np.load(cache_f)
        for v in scorers:
            for mine, theirs in (("cal", "cal"), ("test_normal", "test_normal"), ("test_all", "test_all"),
                                 ("ar1", "synth"), ("other", "other")):
                flags[f"match/{v}/{mine}"] = np.array_equal(arrs[f"{v}/{mine}"], z[f"{v}/{theirs}"])
    arrs.update(flags)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f".{machine}_seed{seed}.tmp.npz"
    np.savez_compressed(tmp, other_machine=other_m, n_active=int(st["act"].sum()), **arrs)
    tmp.replace(OUT / f"{machine}_seed{seed}.npz")
    ok = all(flags.values()) if flags else None
    bad = [k[6:] for k, f in flags.items() if not f]
    print(f"E6 {machine} seed{seed} done ({time.time() - t0:.0f}s) cache_match={ok} {bad if bad else ''}", flush=True)


def gen_main(args):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(3)   # training is reproducible only for 3
    from coda.data import smd_machines
    jobs = [(m, s) for m in (args.machines or smd_machines()) for s in args.seeds]
    for m, seed in jobs[args.worker::args.workers]:
        if args.force or not (OUT / f"{m}_seed{seed}.npz").exists():
            gen_run(m, seed)


# ------------------------------------------------------------------------------- feat
def _frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to feature sets a, b, divided by trace(cov(b))."""
    ma, mb = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cross = np.sqrt(np.clip(np.linalg.eigvals(ca @ cb).real, 0, None)).sum()
    return float((((ma - mb) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * cross) / np.trace(cb))


def feat_run(machine: str, seed: int):
    """Host-only statistics of each pool inside the FP32 model (no quantized model needed):
    fd      Frechet distance between bottleneck activations of the pool and of calibration windows
    en<l>   median over windows of the mean squared activation of hidden layer l, pool / cal
    Rebuilds the pools of `gen` and checks that their FP32 scores equal the stored ones."""
    import tensorflow as tf
    from coda.model import score_fp32
    t0 = time.time()
    s, model, rep, pools, other_m, st = build_pools(machine, seed)
    z = np.load(OUT / f"{machine}_seed{seed}.npz")
    hidden = tf.keras.Model(model.input, [l.output for l in model.layers[1:6]])
    acts = lambda x: [a.astype(np.float64) for a in hidden.predict(x, batch_size=1024, verbose=0)]
    ref = acts(pools["cal"])
    ref_bott = ref[2].reshape(len(ref[2]), -1)
    ref_en = [np.median((a ** 2).mean((1, 2))) for a in ref]
    rows = []
    for k, x in pools.items():
        if k in ("test_normal", "test_all"):
            continue
        same = np.array_equal(score_fp32(model, x), z[f"fp32/{k}"])
        a = acts(x)
        r = {"run": f"{machine}_seed{seed}", "pool": k, "same_scores": same,
             "fd": _frechet(a[2].reshape(len(x), -1), ref_bott)}
        for i, (ai, e0) in enumerate(zip(a, ref_en), 1):
            r[f"en{i}"] = np.median((ai ** 2).mean((1, 2))) / max(e0, 1e-30)
        rows.append(r)
    print(f"E6feat {machine} seed{seed} done ({time.time() - t0:.0f}s) pools_reproduced={all(r['same_scores'] for r in rows)}",
          flush=True)
    return rows


def feat_main(args):
    import pandas as pd
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(3)
    from coda.data import smd_machines
    jobs = [(m, s) for m in (args.machines or smd_machines()) for s in args.seeds]
    (OUT / "feat").mkdir(parents=True, exist_ok=True)
    for m, seed in jobs[args.worker::args.workers]:
        f = OUT / "feat" / f"{m}_seed{seed}.csv"
        if (OUT / f"{m}_seed{seed}.npz").exists() and not f.exists():
            pd.DataFrame(feat_run(m, seed)).to_csv(f, index=False)


# ------------------------------------------------------------------------------- analyze
def _thresholds(pf, pd_, host_cal, alpha):
    """Same formulas as e4_methods.thresholds (CODA, CODA-conv, MeanShift, Affine)."""
    from coda import conformal as cf
    shift = pd_.astype(np.float64) - pf.astype(np.float64)
    tau = cf.threshold(host_cal, alpha)
    return {"CODA": tau + cf.conformal_quantile(shift, 1 - DELTA),
            "CODA-conv": cf.coda_conv(pf, pd_, host_cal, alpha),
            "MeanShift": tau + shift.mean(),
            "Affine": pd_.mean() + pd_.std() / max(pf.std(), 1e-12) * (tau - pf.mean())}


def _auc(a, b):
    """P(a > b) + 0.5 P(a = b) for independent draws from samples a and b."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([a, b]))
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def analyze_file(f: Path):
    from scipy.stats import kendalltau, ks_2samp
    from coda import conformal as cf
    z = dict(np.load(f))
    pools = sorted({k.split("/")[1] for k in z if k.startswith("fp32/")} - {"test_normal", "test_all"})
    lab = z["test_win_labels"] == 1
    rng = np.random.default_rng(0)
    fp_cal, fp_tn = z["fp32/cal"], z["fp32/test_normal"]
    rows, dist = [], []
    for v in VARIANTS:
        dv_cal, dv_tn, dv_anom = z[f"{v}/cal"], z[f"{v}/test_normal"], z[f"{v}/test_all"][lab]
        sh_cal = dv_cal.astype(np.float64) - fp_cal
        sh_tn = dv_tn.astype(np.float64) - fp_tn
        q_cal = np.quantile(sh_cal, 1 - DELTA)
        for p in pools:
            fp, dv = z[f"fp32/{p}"], z[f"{v}/{p}"]
            sh = dv.astype(np.float64) - fp
            q_p = np.quantile(sh, 1 - DELTA)
            # shift of the probe whose host score is nearest to each calibration host score
            o = np.argsort(fp)
            j = np.clip(np.searchsorted(fp[o], fp_cal), 1, len(fp) - 1)
            j = np.where(np.abs(fp[o][j - 1] - fp_cal) <= np.abs(fp[o][j] - fp_cal), j - 1, j)
            q_nn = np.quantile(sh[o][j], 1 - DELTA)
            dist.append({
                "run": f.stem, "variant": v, "pool": p,
                "ks_shift": ks_2samp(sh, sh_cal).statistic,
                "q99_shift": q_p, "q99_shift_cal": q_cal, "q99_nn": q_nn,
                "med_shift": np.median(sh), "med_shift_cal": np.median(sh_cal),
                "exceed": np.mean(sh_tn > q_p),          # P(test shift > probe q): union bound needs <= delta
                "ks_host": ks_2samp(fp, fp_cal).statistic,
                "dom_host": _auc(fp, fp_cal),            # P(probe host score > cal host score)
                "med_host": np.median(fp), "med_host_cal": np.median(fp_cal),
                "q95_host": np.quantile(fp, 0.95), "q95_host_cal": np.quantile(fp_cal, 0.95),
                "cover": np.mean((fp_cal >= np.quantile(fp, 0.01)) & (fp_cal <= np.quantile(fp, 0.99))),
                "kendall": kendalltau(fp, sh).statistic})
        for alpha in ALPHAS:
            host_far = cf.far(fp_tn, cf.threshold(fp_cal, alpha))

            def row(method, pool, m, taus):
                taus = np.atleast_1d(np.asarray(taus, dtype=np.float64))
                fars = np.array([cf.far(dv_tn, t) for t in taus])
                rec = np.array([np.mean(dv_anom > t) for t in taus])
                rows.append({"run": f.stem, "variant": v, "alpha": alpha, "pool": pool, "m": m, "method": method,
                             "host_far": host_far, "excess": fars.mean() - host_far,
                             "xviol": np.mean(fars - host_far > DELTA), "recall": rec.mean()})

            row("B1", "-", 0, cf.threshold(fp_cal, alpha))
            row("B2", "-", len(fp_cal), cf.threshold(dv_cal, alpha))
            for p in pools:
                fp, dv = z[f"fp32/{p}"], z[f"{v}/{p}"]
                for m in MS:
                    acc = {k: [] for k in METHODS}
                    for _ in range(REPEATS):
                        idx = rng.choice(len(fp), m, replace=False)
                        host_cal = np.delete(fp_cal, idx) if p == "cal" else fp_cal
                        for k, t in _thresholds(fp[idx], dv[idx], host_cal, alpha).items():
                            acc[k].append(t)
                    for k, ts in acc.items():
                        row(k, p, m, ts)
    match = {k: bool(z[k]) for k in z if k.startswith("match/")}
    return rows, dist, {"run": f.stem, "checked": len(match), "all_match": all(match.values()) if match else None,
                        "mismatch": ",".join(k[6:] for k, ok in match.items() if not ok)}


def analyze_main(args):
    import pandas as pd
    files = sorted(OUT.glob("machine-*_seed*.npz"))
    if args.seeds is not None:
        files = [f for f in files if int(f.stem.split("seed")[1]) in args.seeds]
    with Pool(args.workers) as pool:
        parts = pool.map(analyze_file, files)
    df = pd.DataFrame([r for p in parts for r in p[0]])
    dd = pd.DataFrame([r for p in parts for r in p[1]])
    mm = pd.DataFrame([p[2] for p in parts])
    tag = "" if args.seeds is None else "_s" + "".join(map(str, args.seeds))
    df.to_csv(OUT / f"e6_methods{tag}.csv", index=False)
    dd.to_csv(OUT / f"e6_dist{tag}.csv", index=False)
    mm.to_csv(OUT / f"e6_cache_match{tag}.csv", index=False)
    print(f"{df.run.nunique()} runs -> {OUT}/e6_methods{tag}.csv ({len(df)} rows), e6_dist{tag}.csv ({len(dd)} rows)")
    print(f"cache check: {int(mm.all_match.fillna(False).sum())} of {len(mm)} runs equal to results/scores_blocks bit for bit")


# ------------------------------------------------------------------------------- tables
GROUPS = (("real in-domain (reference)", ("cal", "held")),
          ("noise, per-channel statistics", ("unif", "iid", "ar1", "ar1_acf", "ar1_sweep")),
          ("Gaussian process, cross-channel", ("chol_ar", "var1", "var1_sweep")),
          ("host-score matched", ("match_ar1", "match_var1")),
          ("model-based", ("ae_unif", "ae_ar1", "ae_var1", "ae_other", "dec_gauss")),
          ("surrogates of real windows", ("phase", "phase_ind", "blockshuf", "chanboot", "mixup")),
          ("other machine", ("other", "other_resc")))
ORDER = [p for _, ps in GROUPS for p in ps]
SYNTH = [p for p in ORDER if p not in ("cal", "held")]


def _md(df, fmt="{:.2f}"):
    """Small markdown table writer (no tabulate dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        cells = [fmt.format(x) if isinstance(x, (float, np.floating)) else str(x) for x in r]
        lines.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(lines)


def _auroc(score, label):
    """P(score of an unsafe case > score of a safe case); 0.5 = useless."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.all() or not label.any():
        return np.nan
    return _auc(score[label], score[~label])


def tables_main(args):
    import pandas as pd
    tag = "" if args.seeds is None else "_s" + "".join(map(str, args.seeds))
    df = pd.read_csv(OUT / f"e6_methods{tag}.csv")
    dd = pd.read_csv(OUT / f"e6_dist{tag}.csv")
    mm = pd.read_csv(OUT / f"e6_cache_match{tag}.csv")
    pools = [p for p in ORDER if p in set(df.pool)]
    out = [f"E6 probe sources: {df.run.nunique()} SMD runs ({df.run.str.split('_seed').str[0].nunique()} machines), "
           f"blocks protocol, delta = {DELTA}, {REPEATS} probe draws per run.",
           f"Cache check: {int((mm.all_match == True).sum())} of {len(mm)} runs reproduce results/scores_blocks bit for bit"  # noqa: E712
           f" (not matching: {', '.join(mm.run[mm.all_match != True]) or 'none'}).",  # noqa: E712
           "excess = mean over runs of device FAR - host FAR, in pp (valid if <= 1.00); xviol = % of (run, draw) with "
           "excess > delta; recall = share of anomalous windows flagged.", ""]
    ref = df[df.method.isin(["B1", "B2"])].groupby(["method", "alpha", "variant"])[["excess", "xviol", "recall"]].mean()
    ref[["excess", "xviol"]] *= 100
    out += ["## Reference: copy the host threshold (B1), recalibrate on the device (B2)", "", _md(ref.reset_index().set_index("method")), ""]

    pr = df[df.method.isin(METHODS)]
    cell = pr.groupby(["method", "pool", "variant", "alpha", "m"])[["excess", "xviol", "recall"]].mean()
    worst = (cell.excess.groupby(["method", "pool"]).max() * 100).unstack("method")       # worst of 18 cells
    for alpha, m in ((0.05, 500), (0.01, 500), (0.05, 100), (0.01, 100)):
        c = cell.xs((alpha, m), level=("alpha", "m"))
        for method in METHODS:
            if method != "CODA" and (alpha, m) != (0.05, 500):
                continue
            t = c.xs(method, level="method").unstack("variant")
            t = pd.concat([t.excess * 100, t.xviol * 100, t.recall], axis=1,
                          keys=["excess", "xviol", "recall"]).reindex(pools)
            t.columns = [f"{a} {b}" for a, b in t.columns]
            t["worst excess (all alpha, m)"] = worst[method].reindex(pools)
            t["valid"] = np.where(t["worst excess (all alpha, m)"] <= DELTA * 100, "yes", "NO")
            t.index.name = "pool"
            out += [f"## {method}, alpha = {alpha}, m = {m}", "", _md(t), ""]

    # run-level failures of CODA: share of runs whose mean excess over draws exceeds delta
    c = pr[(pr.method == "CODA") & (pr.alpha == 0.05) & (pr.m == 500)]
    t = (c.assign(bad=c.excess > DELTA).groupby(["pool", "variant"]).bad.mean() * 100).unstack("variant").reindex(pools)
    out += ["## CODA, alpha = 0.05, m = 500: % of runs with mean excess > delta", "", _md(t, "{:.1f}"), ""]

    # distribution closeness
    dd["r99"] = dd.q99_shift / dd.q99_shift_cal
    dd["r_host"] = dd.med_host / dd.med_host_cal
    for v in VARIANTS:
        g = dd[dd.variant == v].groupby("pool")
        t = pd.DataFrame({"KS shift (median)": g.ks_shift.median(), "q99 ratio (median)": g.r99.median(),
                          "% runs q99 ratio >= 1": g.r99.apply(lambda x: (x >= 1).mean() * 100),
                          "P(test shift > probe q99), %": g.exceed.mean() * 100,
                          "Kendall(score, shift)": g.kendall.median()}).reindex(pools)
        out += [f"## Shift distribution of each pool vs calibration windows, {v}", "", _md(t), ""]
    feats = sorted((OUT / "feat").glob("*.csv"))
    ft = pd.concat([pd.read_csv(f) for f in feats]) if feats else pd.DataFrame(columns=["run", "pool", "fd"])
    ft = ft[ft.run.isin(set(df.run))]
    en = [c_ for c_ in ft.columns if c_.startswith("en")]
    if len(ft):
        ft["en_min"], ft["en_dev"] = ft[en].min(axis=1), np.abs(np.log(ft[en].clip(lower=1e-12))).max(axis=1)
        out.insert(2, f"Activation statistics (feat): {ft.run.nunique()} runs, pools rebuilt identically "
                      f"(FP32 scores equal) in {int(ft.groupby('run').same_scores.all().sum())} of them.")
    g = dd[dd.variant == VARIANTS[0]].groupby("pool")
    t = pd.DataFrame({"KS host score (median)": g.ks_host.median(), "P(probe score > cal score)": g.dom_host.median(),
                      "median score ratio": g.r_host.median(), "cover": g.cover.median()})
    if len(ft):
        gf = ft.groupby("pool")
        t["Frechet distance, bottleneck (median)"] = gf.fd.median()
        t["lowest layer energy ratio (median)"] = gf.en_min.median()
    out += ["## Host-side view of each pool vs calibration windows (no device needed)", "", _md(t.reindex(pools)), ""]

    # diagnostics: can a host-side number flag (run, back end, pool) cases where CODA is unsafe?
    k = c.merge(dd, on=["run", "variant", "pool"])
    k = k[k.pool.isin(SYNTH)].reset_index(drop=True)
    k["unsafe"] = k.excess > DELTA                       # CODA violates the bound in this run
    k["under"] = k.r99 < 0.8                             # probe q99 at least 20 % below the in-domain q99
    wide = dd.pivot_table(index=["run", "pool"], columns="variant", values="r99")
    k = k.join(wide.add_prefix("r_"), on=["run", "pool"])
    k["proxy"] = k["r_int8-pc"]
    k["proxy2"] = np.where(k.variant == "espdl-s3", k[["r_int8-pc", "r_w4a8"]].min(axis=1),
                           np.where(k.variant == "w4a8", k[["r_int8-pc", "r_espdl-s3"]].min(axis=1), np.nan))
    k["nn"] = k.q99_shift / k.q99_nn
    diag = {"host scores: probes lower than cal, -P(probe score > cal score)": -k.dom_host,
            "host scores: KS distance to cal": k.ks_host,
            "host scores: abs log ratio of medians": np.abs(np.log(k.r_host)),
            "host scores: poor coverage of cal range, -cover": -k.cover,
            "probes + device: abs Kendall(score, shift)": k.kendall.abs(),
            "probes + device: probe q99 below score-matched q99, -q99/q99_nn": -k.nn}
    if len(ft):
        k = k.merge(ft[["run", "pool", "fd", "en_min", "en_dev"]], on=["run", "pool"], how="left")
        diag.update({"activations: Frechet distance of bottleneck features to cal": k.fd,
                     "activations: layer energy below cal, -min energy ratio": -k.en_min,
                     "activations: layer energy differs, max abs log energy ratio": k.en_dev})
    diag.update({"simulated quantizer: -q99 ratio under host TFLite int8-pc": -k.proxy,
                 "simulated quantizers: -min q99 ratio under the two OTHER back ends": -k.proxy2,
                 "oracle (needs private data on the device): -q99 ratio on the device": -k.r99})
    for label, title in (("unsafe", "CODA mean excess > delta in the run"),
                         ("under", "probe shift q99 more than 20 % below the in-domain q99")):
        rows = []
        for name, sc in diag.items():
            r = {"diagnostic": name}
            for v in VARIANTS:
                sel = (k.variant == v) & np.isfinite(sc)
                r[f"AUROC {v}"] = _auroc(sc[sel], k[label][sel]) if sel.any() else np.nan
            rows.append(r)
        out += [f"## Diagnostics: AUROC for flagging '{title}' (alpha = 0.05, m = 500; synthetic pools, per run)", "",
                "share of flagged cases: " + ", ".join(f"{v} {k[label][k.variant == v].mean() * 100:.1f}%" for v in VARIANTS),
                "", _md(pd.DataFrame(rows).set_index("diagnostic")), ""]
    # accept / reject rules per (run, pool)
    rules = [("no check", pd.Series(True, index=k.index)), ("int8-pc proxy q99 ratio >= 1", k.proxy >= 1),
             ("both other back ends q99 ratio >= 1", k.proxy2 >= 1),
             ("P(probe score > cal score) >= 0.5", k.dom_host >= 0.5)]
    if len(ft):
        rules += [("Frechet distance <= 0.5", k.fd <= 0.5), ("Frechet distance <= 0.2", k.fd <= 0.2)]
        floor = ft[ft.pool == "held"].set_index("run").fd.rename("fd_held")
        k = k.join(floor, on="run")
        rules += [("Frechet distance <= 2 x that of real held-out windows", k.fd <= 2 * k.fd_held)]
    rules += [("oracle q99 ratio >= 1", k.r99 >= 1)]
    rows = []
    for name, ok in rules:
        for v in ("w4a8", "espdl-s3"):
            sel = k.variant == v
            rows.append({"rule": name, "variant": v, "accepted %": ok[sel].mean() * 100,
                         "unsafe among accepted %": k.unsafe[sel & ok].mean() * 100,
                         "unsafe among rejected %": k.unsafe[sel & ~ok].mean() * 100 if (sel & ~ok).any() else np.nan,
                         "mean excess accepted (pp)": k.excess[sel & ok].mean() * 100})
    out += ["## Accept / reject rules per (run, pool), synthetic pools, CODA alpha = 0.05, m = 500", "",
            _md(pd.DataFrame(rows).set_index("rule")), ""]
    # generator-level summary: one line per pool
    bad = (c.assign(bad=c.excess > DELTA).groupby(["pool", "variant"]).bad.mean() * 100).unstack("variant")
    rec = cell.xs(("CODA", 0.05, 500), level=("method", "alpha", "m")).recall.unstack("variant")
    t = pd.DataFrame({"CODA worst excess (pp)": worst["CODA"], "CODA-conv worst excess (pp)": worst["CODA-conv"],
                      "Affine worst excess (pp)": worst["Affine"],
                      "% runs unsafe w4a8": bad["w4a8"], "% runs unsafe espdl-s3": bad["espdl-s3"],
                      "CODA recall w4a8": rec["w4a8"], "CODA recall espdl-s3": rec["espdl-s3"]})
    if len(ft):
        t["Frechet distance (median)"] = ft.groupby("pool").fd.median()
        from scipy.stats import spearmanr
        u = t.reindex(SYNTH)
        rho = {col: spearmanr(u["Frechet distance (median)"], u[col]).statistic
               for col in ("% runs unsafe w4a8", "% runs unsafe espdl-s3")}
        note = ("Spearman correlation across the synthetic pools between the median Frechet distance and the share of "
                f"unsafe runs: w4a8 {rho['% runs unsafe w4a8']:.2f}, espdl-s3 {rho['% runs unsafe espdl-s3']:.2f}.")
    else:
        note = ""
    out += ["## Summary per pool (worst excess over all alpha, m and back ends; unsafe runs and recall at alpha = 0.05, m = 500)",
            "", _md(t.reindex(pools)), "", note, ""]
    (OUT / f"e6_tables{tag}.md").write_text("\n".join(out))
    print(f"wrote {OUT}/e6_tables{tag}.md")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--machines", nargs="*", default=None)
    g.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    g.add_argument("--worker", type=int, default=0)
    g.add_argument("--workers", type=int, default=1)
    g.add_argument("--force", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--seeds", nargs="*", type=int, default=None)
    f = sub.add_parser("feat")
    f.add_argument("--machines", nargs="*", default=None)
    f.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    f.add_argument("--worker", type=int, default=0)
    f.add_argument("--workers", type=int, default=1)
    t = sub.add_parser("tables")
    t.add_argument("--seeds", nargs="*", type=int, default=None)
    args = ap.parse_args()
    {"gen": gen_main, "feat": feat_main, "analyze": analyze_main, "tables": tables_main}[args.cmd](args)


if __name__ == "__main__":
    main()
