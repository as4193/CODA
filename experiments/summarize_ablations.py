"""Tables for docs/results_ablations.md from the ablation caches and their e3 CSVs.

Reads, under <results> ($CODA_RESULTS or results/), the score folders written by
experiments/cache_scores.py with the ablation options and the e3_<folder>.csv files written
next to them by experiments/e3_correction.py (see scripts/run_ablations.sh). Baseline rows use
the default caches through <results>/ablation_base/.

One row per (study, configuration, back end) at alpha = 0.05, delta = 0.01, in-domain probes
(source "cal") with m = 500, or the largest m that every run of that configuration has:
  runs          number of (entity, seed) runs
  host_far      mean FP32 false-alarm rate on held-out normal windows at the host threshold
  auc_fp32/_q   mean ROC AUC on the test series, FP32 and quantized scores (from the caches)
  b1_* / coda_* mean excess false-alarm rate (device minus host, percentage points) and share
                of rows with excess > delta (%), for the inherited threshold and for CODA
  recall_*      mean recall of CODA and of B2 (device recalibrated on the full calibration set)
  kb            deployed model size of that back end in kB (1000 bytes; median over runs), n_params
Writes <results>/ablation_summary.csv and ablation_nasa_auc.csv (per-run FP32 AUC, all-channel
vs telemetry score), prints Markdown tables, and with --update FILE replaces
the text between the "<!-- tables:begin -->" and "<!-- tables:end -->" lines of FILE.
Usage: python experiments/summarize_ablations.py [--update docs/results_ablations.md]
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("CODA_RESULTS") or ROOT / "results")
ALPHA, DELTA, MS = 0.05, 0.01, (500, 200, 100, 50)
BACKENDS = [("int8-pc", "TFLite INT8"), ("w4a8", "TFLite 4-bit"), ("espdl-s3", "ESP-DL S3")]
BASE = "ablation_base/"
# (study title, [(configuration label, folder, seeds or None = all, folder to take sizes from)])
STUDIES = [
    ("A. Score channels on NASA (conv, window 64, blocks)", [
        ("SMAP, all channels", BASE + "scores_smap_blocks", None, "scores_smap_blocks_tel"),
        ("SMAP, telemetry only", "scores_smap_blocks_tel", None, None),
        ("MSL, all channels", BASE + "scores_msl_blocks", None, "scores_msl_blocks_tel"),
        ("MSL, telemetry only", "scores_msl_blocks_tel", None, None)]),
    ("B. Detector type on SMD (window 64, blocks)", [
        ("conv (default)", BASE + "scores_blocks", None, BASE + "default_rerun/scores_blocks"),
        ("dense", "scores_blocks_dense", None, None),
        ("GRU", "scores_blocks_gru", None, None),
        ("LSTM", "scores_blocks_lstm", None, None)]),
    ("C. Window length on SMD (conv, blocks)", [
        ("window 32, block 128", "scores_blocks_w32", None, None),
        ("window 64, block 128 (default)", BASE + "scores_blocks", (0, 1), BASE + "default_rerun/scores_blocks"),
        ("window 128, block 256", "scores_blocks_w128", None, None)]),
    ("D. Width on SMD (conv, window 64, blocks)", [
        ("width 16 (bottleneck 4)", "scores_blocks_width16", None, None),
        ("width 32 (bottleneck 8, default)", BASE + "scores_blocks", (0, 1), BASE + "default_rerun/scores_blocks"),
        ("width 64 (bottleneck 16)", "scores_blocks_width64", None, None)]),
]


def seed_of(run: str) -> int:
    return int(run.rsplit("_seed", 1)[1])


def cache_stats(folder: Path, seeds) -> pd.DataFrame:
    """Per run and back end: AUC of FP32 and quantized scores."""
    rows = []
    for f in sorted(folder.glob("*.npz")):
        if seeds is not None and seed_of(f.stem) not in seeds:
            continue
        z = np.load(f)
        lab = z["test_win_labels"]
        if lab.min() == lab.max():
            continue
        auc_fp = roc_auc_score(lab, z["fp32/test_all"])
        for v, _ in BACKENDS:
            if f"{v}/test_all" in z.files:
                rows.append({"run": f.stem, "variant": v, "auc_fp32": auc_fp,
                             "auc_q": roc_auc_score(lab, z[f"{v}/test_all"])})
    return pd.DataFrame(rows)


def sizes(folder: Path) -> dict:
    """n_params and bytes per back end (median over the folder; {} if the caches predate them)."""
    out = {}
    for f in sorted(folder.glob("*.npz")):
        z = np.load(f)
        for k in z.files:
            if k == "n_params" or k.startswith("bytes_"):
                out.setdefault(k, []).append(int(z[k]))
    return {k: float(np.median(v)) for k, v in out.items()}


def summarize(label: str, folder: str, seeds, size_folder) -> list[dict]:
    d = RESULTS / folder
    csv = d.parent / f"e3_{d.name}.csv"
    if not csv.exists() or not any(d.glob("*.npz")):
        print(f"missing: {folder} (or its e3 csv), skipped", file=sys.stderr)
        return []
    df = pd.read_csv(csv, usecols=["run", "variant", "alpha", "delta", "source", "m", "method", "host_far",
                                   "far", "recall", "excess", "xviol"])
    df = df[(df.alpha == ALPHA) & (df.delta == DELTA) & df.variant.isin([v for v, _ in BACKENDS])]
    if seeds is not None:
        df = df[df.run.map(seed_of).isin(seeds)]
    runs = df.run.nunique()
    coda = df[(df.method == "CODA") & (df.source == "cal")]
    n_with = coda.groupby("m").run.nunique()
    m = next((m_ for m_ in MS if n_with.get(m_, 0) == runs), None)  # largest m present in every run
    auc = cache_stats(d, seeds)
    sz = sizes(RESULTS / size_folder) if size_folder else sizes(d)
    rows = []
    for v, name in BACKENDS:
        g = df[df.variant == v]
        if g.empty:
            continue
        b1, b2, c = g[g.method == "B1"], g[g.method == "B2"], coda[(coda.variant == v) & (coda.m == m)]
        a = auc[auc.variant == v]
        rows.append({
            "config": label, "folder": folder, "runs": runs, "backend": name, "variant": v, "m": m,
            "host_far": b1.host_far.mean(), "auc_fp32": a.auc_fp32.mean(), "auc_q": a.auc_q.mean(),
            "b1_excess_pp": 100 * b1.excess.mean(), "b1_xviol_pct": 100 * b1.xviol.mean(),
            "coda_excess_pp": 100 * c.excess.mean(), "coda_xviol_pct": 100 * c.xviol.mean(),
            "recall_coda": c.recall.mean(), "recall_b2": b2.recall.mean(), "recall_b1": b1.recall.mean(),
            "n_params": sz.get("n_params", np.nan), "kb": sz.get(f"bytes_{v}", np.nan) / 1000})
    return rows


def nasa_auc() -> tuple[pd.DataFrame, str]:
    """Per dataset, FP32 AUC of the all-channel score vs the telemetry score on the same runs."""
    rows = []
    for ds in ("smap", "msl"):
        a, t = RESULTS / BASE / f"scores_{ds}_blocks", RESULTS / f"scores_{ds}_blocks_tel"
        pairs = []
        for f in sorted(t.glob("*.npz")):
            if (a / f.name).exists():
                za, zt = np.load(a / f.name), np.load(f)
                pairs.append((roc_auc_score(za["test_win_labels"], za["fp32/test_all"]),
                              roc_auc_score(zt["test_win_labels"], zt["fp32/test_all"])))
        if pairs:
            p = np.array(pairs)
            rows.append({"dataset": ds.upper(), "runs": len(p), "median_auc_all": np.median(p[:, 0]),
                         "median_auc_tel": np.median(p[:, 1]), "below_half_all_pct": 100 * (p[:, 0] < 0.5).mean(),
                         "below_half_tel_pct": 100 * (p[:, 1] < 0.5).mean(),
                         "tel_higher_pct": 100 * (p[:, 1] > p[:, 0]).mean()})
    df = pd.DataFrame(rows)
    lines = ["FP32 AUC per run, all-channel score vs telemetry score (same models, same windows):", "",
             "| Dataset | Runs | Median AUC all / telemetry | Runs with AUC < 0.5, all / telemetry (%) | "
             "Runs where telemetry AUC is higher (%) |", "|---|---|---|---|---|"]
    lines += [f"| {r.dataset} | {r.runs} | {r.median_auc_all:.3f} / {r.median_auc_tel:.3f} | "
              f"{r.below_half_all_pct:.0f} / {r.below_half_tel_pct:.0f} | {r.tel_higher_pct:.0f} |"
              for r in df.itertuples()]
    return df, "\n".join(lines) + "\n"


def probe_markdown() -> str:
    """Recurrent models on the other toolchains, from experiments/probe_recurrent_backends.py."""
    f = RESULTS / "probe_recurrent_backends.json"
    if not f.exists():
        return ""
    p = json.loads(f.read_text())
    lines = [f"### Recurrent models on each toolchain ({p['machine']}, seed {p['seed']}, {p['n_windows']} "
             "calibration windows)", "",
             "Shift = mean |device score - FP32 score| / mean FP32 score; r = Pearson correlation with the FP32 score.",
             "", "| Model | Toolchain | Result | Size kB | Shift | r |", "|---|---|---|---|---|---|"]
    for cell in ("gru", "lstm"):
        c = p[cell]
        k, t, o, e = c["keras_rnn"], c["tflite"], c["ort"], c["espdl"]
        name = cell.upper()
        hit = None if k["converts"] else re.search(r"'tf\.\w+' op .*", k["error"])
        why = "" if k["converts"] else (hit.group(0) if hit else k["error"][-120:]).strip()
        lines.append(f"| {name}, not unrolled | TFLite INT8 | "
                     + ("converts" if k["converts"] else f"conversion fails: {why}") + " | n/a | n/a | n/a |")
        dt = ", ".join(f"{n} {d}" for d, n in sorted(t["tensor_dtypes"].items(), key=lambda kv: -kv[1]))
        kind = "has float tensors" if any("float" in d for d in t["tensor_dtypes"]) else "full integer"
        lines.append(f"| {name}, unrolled | TFLite INT8 | {kind} (tensors: {dt}) | {t['bytes'] / 1000:.0f} | "
                     f"{t['mean_abs_shift_over_mean_score']:.2f} | {t['pearson_with_fp32']:.2f} |")
        fl = ", ".join(f"{n} {op}" for op, n in o["float32_arithmetic"].items())
        lines.append(f"| {name}, unrolled | ONNX Runtime static INT8 | mixed: {sum(o['integer_kernels'].values())} "
                     f"integer kernels, float32 for {fl} | {o['bytes'] / 1000:.0f} | "
                     f"{o['mean_abs_shift_over_mean_score']:.2f} | {o['pearson_with_fp32']:.2f} |")
        if "error" in e:
            lines.append(f"| {name}, unrolled | ESP-DL S3 (esp-ppq) | fails: {e['error']} | n/a | n/a | n/a |")
        else:
            hours = e["seconds_per_window"] * p["windows_per_cached_run"] / 3600
            lines.append(f"| {name}, unrolled | ESP-DL S3 (esp-ppq) | quantizes in {e['quantize_seconds']:.0f} s; simulator "
                         f"batch {e['simulator_batch']}, {e['seconds_per_window']:.2f} s per window = {hours:.1f} h per "
                         f"cached run | {e['bytes'] / 1000:.0f} | {e['mean_abs_shift_over_mean_score']:.2f} | "
                         f"{e['pearson_with_fp32']:.2f} |")
    return "\n".join(lines) + "\n"


def markdown(title: str, rows: pd.DataFrame) -> str:
    ms = sorted(set(rows.m))
    head = ("| Configuration | Runs | Params | Back end | Size kB | Host FAR | AUC FP32 | AUC quant. | "
            "B1 excess pp (viol %) | CODA excess pp (viol %) | Recall CODA | Recall B2 | CODA - B2 pp |")
    lines = [f"### {title}", "",
             f"alpha = {ALPHA}, delta = {DELTA}, in-domain probes, m = {' / '.join(str(m) for m in ms)}"
             + (" (largest m every run has, per configuration)" if ms != [500] else "") + ".", "",
             head, "|" + "---|" * (head.count("|") - 1)]
    last = None
    for r in rows.itertuples():
        first = r.config != last
        last = r.config
        kb = "n/a" if np.isnan(r.kb) else f"{r.kb:.0f}"
        params = "n/a" if np.isnan(r.n_params) else f"{r.n_params:,.0f}"
        lines.append(f"| {r.config + (f' (m={r.m})' if len(ms) > 1 else '') if first else ''} | {r.runs if first else ''} | "
                     f"{params if first else ''} | "
                     f"{r.backend} | {kb} | {r.host_far:.3f} | {r.auc_fp32:.3f} | {r.auc_q:.3f} | "
                     f"{r.b1_excess_pp:+.1f} ({r.b1_xviol_pct:.0f}) | {r.coda_excess_pp:+.1f} ({r.coda_xviol_pct:.0f}) | "
                     f"{r.recall_coda:.2f} | {r.recall_b2:.2f} | {100 * (r.recall_coda - r.recall_b2):+.1f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", type=Path, help="Markdown file whose tables block is replaced")
    args = ap.parse_args()
    all_rows, text = [], []
    for title, configs in STUDIES:
        rows = [r for cfg in configs for r in summarize(*cfg)]
        if not rows:
            continue
        all_rows += [{"study": title, **r} for r in rows]
        text.append(markdown(title, pd.DataFrame(rows)))
        if title.startswith("A."):
            auc, auc_md = nasa_auc()
            if len(auc):
                auc.to_csv(RESULTS / "ablation_nasa_auc.csv", index=False)
                text.append(auc_md)
    out = RESULTS / "ablation_summary.csv"
    pd.DataFrame(all_rows).to_csv(out, index=False)
    block = "\n".join(text + [t for t in [probe_markdown()] if t])
    print(block)
    print(f"saved {out}", file=sys.stderr)
    if args.update:
        doc = args.update.read_text()
        new = re.sub(r"(<!-- tables:begin -->\n).*?(<!-- tables:end -->)", lambda m_: m_.group(1) + block + m_.group(2),
                     doc, flags=re.S)
        if new == doc and block not in doc:
            raise SystemExit(f"{args.update}: no tables:begin / tables:end markers")
        args.update.write_text(new)
        print(f"updated {args.update}", file=sys.stderr)


if __name__ == "__main__":
    main()
