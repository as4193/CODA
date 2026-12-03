"""Tables, figure and key numbers of the final paper, generated from result files.

Sources: results/e4_<folder>.csv (experiments/e4_methods.py), results/probes_extra/e6_methods.csv
(experiments/e6_probe_sources.py), results/scores_blocks/*.npz (AUC), results/boards/*.json.
Usage: .venv/bin/python experiments/make_final.py   (writes reports/final/gen/)
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "reports" / "final" / "gen"
ALPHA, DELTA = 0.05, 0.01

BACKENDS = [("int8-pc", "TFLite INT8 per-channel"), ("int8-pt", "TFLite INT8 per-tensor"),
            ("w4a8", "TFLite W4A8"), ("ort-int8-pc", "ONNX RT INT8 per-channel"),
            ("ort-int8-pt", "ONNX RT INT8 per-tensor"), ("espdl-s3", "ESP-DL ESP32-S3"),
            ("espdl-p4", "ESP-DL ESP32-P4")]
THREE = [("int8-pc", "TFLite INT8"), ("w4a8", "TFLite W4A8"), ("espdl-s3", "ESP-DL S3")]


def e4(folder):
    df = pd.read_csv(RES / f"e4_{folder}.csv")
    return df[df.alpha == ALPHA]


def stat(df, variant, method, source="cal", m=500):
    """Mean excess (pp), share of draws above delta (%), recall, for one cell."""
    s = df[(df.variant == variant) & (df.method == method)]
    if method not in ("B1", "B2", "B2+"):
        s = s[(s.source == source) & (s.m == m)]
    if s.empty:
        return None
    return 100 * s.excess.mean(), 100 * s.xviol.mean(), s.recall.mean()


def cell(x, recall=False):
    if x is None:
        return "--"
    out = f"${x[0]:+.1f}$ ({x[1]:.0f})"
    return out + f" {x[2]:.2f}" if recall else out


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def table(caption, label, spec, header, rows, star=False, size=r"\footnotesize", colsep="4pt"):
    env = "table*" if star else "table"
    return ([rf"\begin{{{env}}}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", size,
             rf"\setlength{{\tabcolsep}}{{{colsep}}}", rf"\begin{{tabular}}{{{spec}}}", r"\toprule"] + header +
            [r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"])


def aucs():
    acc = {}
    for f in sorted(glob.glob(str(RES / "scores_blocks" / "*.npz"))):
        z = np.load(f)
        lab = z["test_win_labels"]
        for v in ["fp32"] + [b for b, _ in BACKENDS]:
            acc.setdefault(v, []).append(roc_auc_score(lab, z[f"{v}/test_all"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    smd, tim = e4("scores_blocks"), e4("scores_time")
    smap, msl = e4("scores_smap_blocks_tel"), e4("scores_msl_blocks_tel")
    auc = aucs()
    num = {}

    # ---- Table: inherited threshold breaks
    rows = []
    for v, name in BACKENDS:
        rows.append(f"{name} & {cell(stat(smd, v, 'B1'))} & {cell(stat(smap, v, 'B1'))} & "
                    f"{cell(stat(msl, v, 'B1'))} & {auc[v]:.3f}\\\\")
    write("tab_break.tex", table(
        rf"Inherited threshold (B1), block split, $\alpha={ALPHA}$: excess false-alarm rate in pp "
        rf"(share of runs above $\delta$, \%). AUC is the SMD mean; the FP32 model has {auc['fp32']:.3f}.",
        "tab:break", "@{}lrrrr@{}", [r"Back end & SMD & SMAP & MSL & AUC\\"], rows, colsep="3pt"))
    num["Bfourbit"] = stat(smd, "w4a8", "B1")[0]
    num["BfourbitViol"] = stat(smd, "w4a8", "B1")[1]
    num["Bespdl"] = stat(smd, "espdl-s3", "B1")[0]
    num["BintMax"] = max(stat(smd, v, "B1")[0] for v in ("int8-pc", "int8-pt", "ort-int8-pc", "ort-int8-pt"))
    num["Bsmap"] = stat(smap, "int8-pc", "B1")[0]
    num["BsmapFour"] = stat(smap, "w4a8", "B1")[0]
    num["BsmapEsp"] = stat(smap, "espdl-s3", "B1")[0]
    num["AUC"] = max(abs(auc[v] - auc["fp32"]) for v, _ in BACKENDS)

    # ---- Table: main comparison, in-domain probes
    methods = ["B1", "B2", "B2m", "MeanShift", "Affine", "CODA", "CODA-J", "CODA-conv"]
    rows = [name + " & " + " & ".join(cell(stat(smd, v, m_), recall=True) for m_ in methods) + r"\\"
            for v, name in BACKENDS]
    write("tab_main.tex", table(
        rf"SMD, block split, $\alpha={ALPHA}$, $\delta={DELTA}$, $m=500$ in-domain probes, {smd.run.nunique()} runs. "
        r"Each cell: mean excess false-alarm rate in pp (share of draws above $\delta$, \%) and recall.",
        "tab:main", "@{}l" + "r" * len(methods) + "@{}", ["Back end & " + " & ".join(methods) + r"\\"], rows,
        star=True, size=r"\scriptsize", colsep="3.5pt"))
    num["Recall"] = 100 * (stat(smd, "w4a8", "B2")[2] - stat(smd, "w4a8", "CODA")[2])
    num["CodaViolMax"] = max(stat(smd, v, "CODA")[1] for v, _ in BACKENDS)
    num["BtwoViolMin"] = min(stat(smd, v, "B2")[1] for v in ("w4a8", "espdl-s3", "espdl-p4"))
    num["BtwoViolMax"] = max(stat(smd, v, "B2")[1] for v in ("w4a8", "espdl-s3", "espdl-p4"))
    num["RecallBtwo"] = stat(smd, "w4a8", "B2")[2]
    num["RecallCoda"] = stat(smd, "w4a8", "CODA")[2]
    num["RecallJ"] = stat(smd, "w4a8", "CODA-J")[2]

    # ---- Table: probe sources (E6)
    e6 = pd.read_csv(RES / "probes_extra" / "e6_methods.csv")
    e6 = e6[(e6.alpha == ALPHA) & (e6.m == 500)]

    def s6(v, pool, method):
        s = e6[(e6.variant == v) & (e6.pool == pool) & (e6.method == method)]
        return 100 * s.excess.mean(), 100 * s.xviol.mean(), s.recall.mean()

    pools = [("cal", "in-domain"), ("var1", "VAR(1)"), ("ar1", "AR(1)"), ("other", "other machine")]
    pm = ["CODA", "CODA-conv", "MeanShift", "Affine"]
    rows = []
    for v, name in [("int8-pc", "INT8"), ("w4a8", "W4A8"), ("espdl-s3", "ESP-DL")]:
        for i, (pool, pname) in enumerate(pools):
            rows.append((name if i == 0 else "") + f" & {pname} & " +
                        " & ".join(cell(s6(v, pool, m_)) for m_ in pm) + r"\\")
        rows.append(r"\addlinespace")
    write("tab_probes.tex", table(
        rf"Probe source, SMD, block split, $\alpha={ALPHA}$, $m=500$, {e6.run.nunique()} runs: mean excess "
        r"false-alarm rate in pp (share of draws above $\delta$, \%). VAR(1) and AR(1) probes are synthetic.",
        "tab:probes", "@{}llrrrr@{}", [" & Probes & " + " & ".join(pm) + r"\\"], rows[:-1],
        size=r"\scriptsize", colsep="3pt"))
    for v, tag in (("int8-pc", "Int"), ("w4a8", "Four"), ("espdl-s3", "Esp")):
        num[f"Var{tag}"], num[f"Var{tag}Viol"], num[f"Var{tag}Rec"] = s6(v, "var1", "CODA")
        num[f"VarConv{tag}"], _, num[f"VarConv{tag}Rec"] = s6(v, "var1", "CODA-conv")
    num["AffineSynth"] = s6("w4a8", "ar1", "Affine")[0]
    num["AffineVar"] = s6("w4a8", "var1", "Affine")[0]
    num["MeanVar"] = s6("w4a8", "var1", "MeanShift")[0]
    num["OtherFourbit"] = s6("w4a8", "other", "CODA")[0]
    num["UnifFourbit"] = s6("w4a8", "unif", "CODA")[0]
    num["ArViol"] = max(s6(v, "ar1", "CODA")[1] for v in ("w4a8", "espdl-s3"))
    num["CalFour"] = s6("w4a8", "cal", "CODA")[0]

    # ---- Table: drift
    dm = ["B1", "B2m", "Affine", "CODA", "CODA-J"]
    rows = [name + " & " + " & ".join(cell(stat(tim, v, m_)) for m_ in dm) + r"\\" for v, name in THREE]
    host_far = tim[tim.method == "B1"].host_far.mean()
    write("tab_drift.tex", table(
        rf"Drift: SMD, time split, $\alpha={ALPHA}$, $m=500$ in-domain probes. Mean excess in pp (share of draws "
        rf"above $\delta$, \%). The host false-alarm rate is {host_far:.2f}.",
        "tab:drift", "@{}lrrrrr@{}", ["Back end & " + " & ".join(dm) + r"\\"], rows, size=r"\scriptsize", colsep="3pt"))
    num["HostFarDrift"] = 100 * host_far
    num["DriftOK"] = 100 - max(stat(tim, v, "CODA")[1] for v, _ in BACKENDS)
    num["DriftBfour"] = stat(tim, "w4a8", "B1")[0]
    num["DriftBesp"] = stat(tim, "espdl-s3", "B1")[0]
    num["DriftJmin"] = min(stat(tim, v, "CODA-J")[1] for v, _ in THREE)
    num["DriftJmax"] = max(stat(tim, v, "CODA-J")[1] for v, _ in THREE)
    num["DriftBmMin"] = min(stat(tim, v, "B2m")[1] for v, _ in THREE)
    num["DriftBmMax"] = max(stat(tim, v, "B2m")[1] for v, _ in THREE)

    # ---- Table: other detectors, datasets, ablations
    configs = [("Conv AE (default), SMD", "scores_blocks", 500), ("Dense AE, SMD", "scores_blocks_dense", 500),
               ("GRU AE, SMD", "scores_blocks_gru", 500), ("LSTM AE, SMD", "scores_blocks_lstm", 500),
               ("Conv AE, window 32", "scores_blocks_w32", 500), ("Conv AE, window 128", "scores_blocks_w128", 500),
               ("Conv AE, width 16", "scores_blocks_width16", 500), ("Conv AE, width 64", "scores_blocks_width64", 500),
               ("Conv AE, SMAP", "scores_smap_blocks_tel", 100), ("Conv AE, MSL", "scores_msl_blocks_tel", 100)]
    rows = []
    for name, folder, m in configs:
        d = e4(folder)
        b1 = [stat(d, v, "B1") for v, _ in THREE]
        co = [x for x in (stat(d, v, "CODA", m=m) for v, _ in THREE) if x is not None]
        worst = max(co, key=lambda x: x[0])
        rows.append(f"{name} & " + " & ".join("--" if x is None else f"${x[0]:+.1f}$" for x in b1)
                    + f" & ${worst[0]:+.1f}$ ({max(x[1] for x in co):.0f})" + r"\\")
    write("tab_ablate.tex", table(
        rf"Other detectors, settings and datasets ($\alpha={ALPHA}$, block split, in-domain probes). B1: mean excess "
        r"in pp. CODA: largest mean excess over the back ends (largest share of draws above $\delta$, \%).",
        "tab:ablate", "@{}lrrrr@{}",
        [r" & \multicolumn{3}{c}{B1} & CODA\\ \cmidrule(lr){2-4}",
         r"Configuration & INT8 & W4A8 & ESP-DL & worst\\"], rows, size=r"\scriptsize", colsep="4pt"))
    lstm, gru, dense = e4("scores_blocks_lstm"), e4("scores_blocks_gru"), e4("scores_blocks_dense")
    num["LstmInt"], num["LstmIntViol"], _ = stat(lstm, "int8-pc", "B1")
    num["LstmFour"] = stat(lstm, "w4a8", "B1")[0]
    num["GruInt"], num["GruIntViol"], _ = stat(gru, "int8-pc", "B1")
    num["DenseFour"] = stat(dense, "w4a8", "B1")[0]

    # ---- Table: hardware targets (emulated; real board row filled when results/boards/pico2_* exist)
    def boards(prefix, key):
        js = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(RES / "boards" / f"{prefix}_*.json")))]
        if not js:
            return None
        return (sum(j[key] for j in js), sum(j["m"] for j in js),
                float(np.median([j["latency"]["cycles_invoke"]["p50"] for j in js])),
                max(j["arena_used_bytes"] for j in js), js)

    hw_rows = []
    for prefix, name, key, flash, ram in [
            ("qemu-cortex-m33", "QEMU Cortex-M33, TFLM + CMSIS-NN", "n_bit_identical_to_host_tflite", 187552, 237788),
            ("qemu-esp32s3", "QEMU ESP32-S3, TFLM + ESP-NN", "n_bit_identical_to_host_tflite", 402187, 231512),
            ("qemu-esp32s3-espdl", "QEMU ESP32-S3, ESP-DL", "n_bit_identical_to_simulator_b1", 1273471, 166496)]:
        b = boards(prefix, key)
        hw_rows.append(f"{name} & {b[0]}/{b[1]} & {flash / 1024:.0f} & {b[3] / 1024:.1f} & {b[2] / 1e6:.2f}\\\\")
        num["Hw" + "".join(c for c in prefix.title() if c.isalpha())] = b[0]
    pico = boards("pico2", "n_bit_identical_to_host_tflite") or boards("pico2w", "n_bit_identical_to_host_tflite")
    if pico:
        ms = float(np.median([j["latency"].get("ms_invoke_median", np.nan) for j in pico[4]]))
        hw_rows.append(f"Pico~2~W (real board), TFLM + CMSIS-NN & {pico[0]}/{pico[1]} & \\todo{{flash}} & "
                       f"{pico[3] / 1024:.1f} & {ms:.1f}\\,ms\\\\")
    else:
        hw_rows.append(r"Pico~2~W (real board), TFLM + CMSIS-NN & \tbd & \tbd & \tbd & \tbd\\")
    write("tab_hw.tex", table(
        r"Hardware targets. Identical: probe scores equal to the host reference bit for bit. Flash and working "
        r"memory in KB. Work: millions of executed instructions per inference (emulated, not latency).",
        "tab:hw", "@{}L{3.6cm}rrrr@{}", [r"Target & Identical & Flash & Mem. & Work\\"], hw_rows, colsep="3pt"))

    # ---- Figure: probe budget (W4A8, in-domain)
    plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False})
    d = smd[(smd.variant == "w4a8") & (smd.source == "cal")]
    styles = [("B2m", "#52514e", "s", "--"), ("Affine", "#8a8986", "^", ":"), ("CODA", "#2a78d6", "o", "-"),
              ("CODA-PAC", "#2a78d6", "x", ":"), ("CODA-J", "#eb6834", "D", "-"), ("CODA-conv", "#1baf7a", "v", "-.")]
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.75))
    for name, color, marker, ls in styles:
        g = d[d.method == name].groupby("m").agg(recall=("recall", "mean"), xviol=("xviol", "mean"))
        axs[0].plot(g.index, g.recall, color=color, marker=marker, ls=ls, lw=1.1, ms=3.2, label=name)
        axs[1].plot(g.index, 100 * g.xviol, color=color, marker=marker, ls=ls, lw=1.1, ms=3.2, label=name)
    b2 = stat(smd, "w4a8", "B2")
    axs[0].axhline(b2[2], color="#141b2d", lw=0.7, ls=(0, (1, 2)))
    axs[0].text(10, b2[2] + 0.02, "B2", fontsize=7)
    axs[0].set_ylabel("recall")
    axs[1].set_ylabel(r"draws with excess > $\delta$ (%)")
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
        ax.set_xlabel("probes $m$")
        ax.grid(color="#e4e4e1", lw=0.5)
    fig.legend(*axs[1].get_legend_handles_labels(), frameon=False, fontsize=6.5, loc="upper center", ncol=6,
               handlelength=1.8, columnspacing=0.8, handletextpad=0.3)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig_budget.pdf")
    plt.close(fig)

    # ---- key numbers as macros
    lines = ["% generated by experiments/make_final.py; do not edit"]
    for k, v in num.items():
        dec = 3 if k == "AUC" else (2 if "Rec" in k and "Recall" != k else 1)
        lines.append(rf"\newcommand{{\n{k}}}{{\ensuremath{{{abs(v) if k in ('AUC',) else v:.{dec}f}}}}}")
    write("numbers.tex", lines)
    for k, v in num.items():
        print(f"{k:16s} {v:8.3f}")


if __name__ == "__main__":
    main()
