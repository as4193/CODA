"""Tables, figure and every number of the final paper, generated from result files.

Two stages:
  1. extract()  reads the raw results (results/, git-ignored) and reduces them to compact run-level
                tables: slices of results/e4_<folder>.csv (experiments/e4_methods.py),
                results/probes_extra/e6_methods.csv and feat/*.csv (experiments/e6_probe_sources.py),
                results/e5_online.csv (experiments/e5_online.py), per-run AUC, split sizes and the
                shift-dominance check from the score caches results/scores_*/*.npz, and summaries of
                results/boards/*.json (scripts/board_probe.py).
  2. build()    computes all tables, the figure and the macros of reports/final/gen/ from those tables.

Usage:
  .venv/bin/python experiments/make_final.py            # results/ if present, else reports/final/data/
  .venv/bin/python experiments/make_final.py --export   # also write the compact tables to reports/final/data/
  .venv/bin/python experiments/make_final.py --from-data  # ignore results/, use reports/final/data/
reports/final/data/ is tracked in git, so a fresh clone can rebuild gen/ without retraining. Both paths give
byte-identical output: the raw path passes the tables through the same CSV text as the exported files.
"""
import argparse
import glob
import gzip
import io
import json
import math
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "reports" / "final" / "data"
OUT = ROOT / "reports" / "final" / "gen"
ALPHA, DELTA, GAMMA = 0.05, 0.01, 0.1        # GAMMA: PAC level used by e4_methods.py
ALPHA_LOW = 0.01                             # second level reported in one sentence
M_MAIN, M_NASA, DRAWS = 500, 100, 20         # probes per draw; draws per run (e4_methods.py --repeats 20)
BOOT, BOOT_SEED = 2000, 0                    # cluster bootstrap over machines
DOULA_ETA = 0.05                             # confidence level of the DKW terms, as in docs/theory/theory.tex
AUC_SMALL = 0.01                             # "AUC almost unchanged" for the per-run statement
KENDALL_MAX = 0.1                            # threshold of the Kendall diagnostic in e4_methods.py
# docs/emulation.md, "What is real and what is emulated": output of firmware/emu/cortex_m33/compare_with_pico.sh
PICO_OBJECTS_SAME, PICO_OBJECTS = 279, 279

BACKENDS = [("int8-pc", "TFLite INT8 per-channel"), ("int8-pt", "TFLite INT8 per-tensor"),
            ("w4a8", "TFLite W4A8"), ("ort-int8-pc", "ONNX RT INT8 per-channel"),
            ("ort-int8-pt", "ONNX RT INT8 per-tensor"), ("espdl-s3", "ESP-DL ESP32-S3"),
            ("espdl-p4", "ESP-DL ESP32-P4")]
ALL7 = [b for b, _ in BACKENDS]
INT8S = ("int8-pc", "int8-pt", "ort-int8-pc", "ort-int8-pt")
THREE = [("int8-pc", "TFLite INT8"), ("w4a8", "TFLite W4A8"), ("espdl-s3", "ESP-DL S3")]
V3 = [b for b, _ in THREE]
MAIN_ROWS = [("int8-pc", "TFLite INT8 per-channel"), ("w4a8", "TFLite W4A8"),
             ("ort-int8-pc", "ONNX RT INT8 per-channel"), ("espdl-s3", "ESP-DL ESP32-S3")]
# (label, folder of the score cache, probes m, window length, block length, in Table VII?)
CONFIGS = [("Conv AE (default)", "scores_blocks", M_MAIN, 64, 128, True),
           ("Dense AE", "scores_blocks_dense", M_MAIN, 64, 128, True),
           ("GRU AE", "scores_blocks_gru", M_MAIN, 64, 128, True),
           ("LSTM AE", "scores_blocks_lstm", M_MAIN, 64, 128, True),
           ("Conv AE, window 32", "scores_blocks_w32", M_MAIN, 32, 128, False),
           ("Conv AE, window 128", "scores_blocks_w128", M_MAIN, 128, 256, False),
           ("Conv AE, width 16", "scores_blocks_width16", M_MAIN, 64, 128, False),
           ("Conv AE, width 64", "scores_blocks_width64", M_MAIN, 64, 128, False),
           ("Conv AE, SMAP", "scores_smap_blocks_tel", M_NASA, 64, 128, False),   # rows of Table II
           ("Conv AE, MSL", "scores_msl_blocks_tel", M_NASA, 64, 128, False)]
E4_METHODS = ["B1", "B2", "B2+", "B2m", "MeanShift", "Affine", "CODA", "CODA-PAC", "CODA-J", "CODA-conv"]
E4_COLS = ["run", "variant", "alpha", "source", "m", "method", "host_far", "far", "excess", "xviol", "recall",
           "inf", "kendall"]
# online baseline (results/e5_online.csv): method names of experiments/e5_online.py
E5_METHODS = {"Host": "Host", "SQ": "SQ-W2000", "ACIh": "ACI-host-g0.005", "ACId": "ACI-dev-W2000-g0.005"}
# CODA with an online floor (results/e8_drift.csv, experiments/e8_drift.py): max(CODA threshold, tracker)
E6X_POOLS = ["cal", "held", "var1", "var1_bin"]              # var1_bin: command channels of VAR(1) draws set to 0/1
E8_METHODS = ["CODA", "Track", "MAX-Track"]
E6_POOLS = [("cal", "in-domain"), ("held", "reserve pool"), ("var1", "VAR(1)"), ("ar1", "AR(1)"),
            ("other", "other machine")]
# stronger 4-bit models (docs/results_w4better.md): clipping range searched for weight MSE; fine-tuned weights
W4_FOLDER, W4S = "scores_blocks_w4better", ["w4a8-mse", "w4a8-qat"]
TABLES = ["e4", "e5", "e6", "e6_cells", "e6_fd", "auc", "dominance", "splits", "models", "deltas", "w4", "w4_auc", "e8", "e6x"]


# =============================================================================== stage 1: extract
def _e4_slice(folder: str, m: int) -> pd.DataFrame:
    df = pd.read_csv(RES / f"e4_{folder}.csv", usecols=E4_COLS)
    df = df[df.method.isin(E4_METHODS)]
    base = df.source == "-"                                   # B1, B2, B2+
    a5, cal = df.alpha == ALPHA, df.source == "cal"
    if folder == "scores_blocks":                             # main table, budget figure, alpha = 0.01 sentence
        keep = (a5 & (base | (cal & ((df.m == m) | (df.variant == "w4a8"))))) | \
               ((df.alpha == ALPHA_LOW) & (base | (cal & (df.m == m) & (df.method == "CODA"))))
    elif folder == "scores_time":                             # drift table; AR(1) ("synth") probes under drift
        keep = a5 & (base | ((df.m == m) & (cal | ((df.source == "synth") & (df.method == "CODA")))))
    else:                                                     # other configurations: B1, B2, CODA only
        keep = a5 & (base | (cal & (df.m == m) & (df.method == "CODA")))
    df = df[keep].copy()
    df.insert(0, "folder", folder)
    return df


def _cq(values, level):
    """Split-conformal quantile (src/coda/conformal.py: conformal_quantile)."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    k = math.ceil((len(v) + 1) * level)
    return float(v[k - 1]) if k <= len(v) else math.inf


def _auc(score, label):
    """Area under the ROC curve (Mann-Whitney, ties count one half)."""
    r = rankdata(score)
    pos = label == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _dominance(z, run, split):
    """Shift-dominance check: how often do test shifts exceed the probe quantile q_hat?

    Per back end, DRAWS draws of M_MAIN in-domain probes as in e4_methods.py (probes are calibration
    windows, removed from the host calibration set). full = P_test(shift > q_hat); pi = P_test(shift > q_hat
    and host score <= tau), the term the proof of the relative bound needs to be <= delta on average.
    """
    rng = np.random.default_rng(0)
    s_t, s_c = z["fp32/test_normal"].astype(np.float64), z["fp32/cal"].astype(np.float64)
    host_far = np.mean(s_t > _cq(s_c, 1 - ALPHA))
    rows = []
    for v in V3:
        d_t, d_c = z[f"{v}/test_normal"].astype(np.float64), z[f"{v}/cal"].astype(np.float64)
        sh_t, sh_c = d_t - s_t, d_c - s_c
        full, pi, exc = [], [], []
        for _ in range(DRAWS):
            idx = rng.choice(len(sh_c), M_MAIN, replace=False)
            tau = _cq(np.delete(s_c, idx), 1 - ALPHA)
            q = _cq(sh_c[idx], 1 - DELTA)
            full.append(np.mean(sh_t > q))
            pi.append(np.mean((sh_t > q) & (s_t <= tau)))
            exc.append(np.mean(d_t > tau + q) - host_far)
        rows.append({"split": split, "run": run, "variant": v, "full": np.mean(full), "pi": np.mean(pi),
                     "excess": np.mean(exc)})
    return rows


DELTAS = (0.005, 0.01, 0.02, 0.05)


def _delta_sens(z, run):
    """CODA (union) for several delta values, block split, alpha = ALPHA, M_MAIN in-domain probes."""
    rng = np.random.default_rng(0)
    s_t, s_c = z["fp32/test_normal"].astype(np.float64), z["fp32/cal"].astype(np.float64)
    lab = z["test_win_labels"] == 1
    host_far = np.mean(s_t > _cq(s_c, 1 - ALPHA))
    rows = []
    for v in V3:
        d_t, d_c = z[f"{v}/test_normal"].astype(np.float64), z[f"{v}/cal"].astype(np.float64)
        d_a = z[f"{v}/test_all"].astype(np.float64)[lab]
        acc = {d: [] for d in DELTAS}
        for _ in range(DRAWS):
            idx = rng.choice(len(s_c), M_MAIN, replace=False)
            tau = _cq(np.delete(s_c, idx), 1 - ALPHA)
            sh = d_c[idx] - s_c[idx]
            for d in DELTAS:
                thr = tau + _cq(sh, 1 - d)
                acc[d].append((np.mean(d_t > thr) - host_far, np.mean(d_a > thr)))
        for d, vals in acc.items():
            ex, rec = np.array(vals).T
            rows.append({"run": run, "variant": v, "delta": d, "excess": ex.mean(), "xviol": np.mean(ex > d),
                         "recall": rec.mean()})
    return rows


def _board_summary(path: Path, boards_dir: Path) -> dict:
    """Scalar fields of one results/boards JSON (score arrays dropped)."""
    j = json.loads(path.read_text())
    name = path.name[:-5]
    out = {"file": name, "target": name.split("_machine-")[0], "machine": j["machine"], "seed": j["seed"],
           "variant": j["variant"], "m": j["m"], "emulated": bool(j.get("emulated", False)),
           "backend": j["backend"], "cpu_hz": j["latency"]["cpu_hz"],
           "cycles_invoke_p50": j["latency"]["cycles_invoke"]["p50"],
           "ms_invoke_median": j["latency"]["ms_invoke_median"], "seconds": j.get("seconds"),
           "arena_used_bytes": j["arena_used_bytes"], "model_bytes": j["model_bytes"],
           "n_feat": j["board_info"].get("n_feat"), "win_len": j["board_info"].get("win_len"),
           "shift_mean": j["shift_vs_fp32"]["mean"]}
    for k in ("n_bit_identical_to_host_tflite", "n_bit_identical_to_simulator_b1", "n_bit_identical_to_simulator"):
        if k in j:
            out[k] = j[k]
    if "abs_diff_vs_simulator" in j:                          # ESP-DL chip vs batch-simulated score cache
        out["max_abs_diff_vs_simulator"] = j["abs_diff_vs_simulator"]["max"]
    emu = boards_dir / ("qemu-cortex-m33" + name[len(out["target"]):] + ".json")
    if not out["emulated"] and out["target"].startswith("pico2") and emu.exists():   # real Pico vs emulated M33
        e = json.loads(emu.read_text())
        k = min(j["m"], e["m"])
        a, b = (np.array(r["scores_device"][:k], np.float32) for r in (j, e))
        out["n_identical_to_qemu_m33"], out["m_vs_qemu_m33"] = int(np.sum(a == b)), k
        out["qemu_m33_instr_p50"] = e["latency"]["cycles_invoke"]["p50"]
    emu = boards_dir / ("qemu-" + name + ".json")             # real ESP32-S3 vs the same image under QEMU
    if not out["emulated"] and out["target"].startswith("esp32s3"):
        assert "://" not in str(j.get("port") or ""), f"{name}: named like a real board but run on an emulator port"
        if emu.exists():
            e = json.loads(emu.read_text())
            k = min(j["m"], e["m"])
            a, b = (np.array(r["scores_device"][:k], np.float32) for r in (j, e))
            out["n_identical_to_qemu"], out["m_vs_qemu"] = int(np.sum(a == b)), k
            out["qemu_instr_p50"] = e["latency"]["cycles_invoke"]["p50"]
        if "clock_check" in j:                                # cycle counter timed with the host clock (ESP-DL runs)
            out["clock_check_hz"] = j["clock_check"]["measured_hz"]
    return out


def extract() -> dict:
    """Reduce results/ to the compact tables the paper needs (run level)."""
    t = {}
    t["e4"] = pd.concat([_e4_slice(folder, m) for _, folder, m, *_ in CONFIGS] +
                        [_e4_slice("scores_time", M_MAIN)])
    t["e4"] = t["e4"].sort_values(["folder", "alpha", "variant", "method", "source", "m", "run"])

    e5 = pd.read_csv(RES / "e5_online.csv", usecols=["run", "variant", "alpha", "method", "host_far", "excess",
                                                     "far", "recall_win"])
    e5 = e5[(e5.alpha == ALPHA) & e5.variant.isin(V3) & e5.method.isin(list(E5_METHODS.values()))]
    t["e5"] = e5.drop(columns="alpha").sort_values(["method", "variant", "run"])

    e6 = pd.read_csv(RES / "probes_extra" / "e6_methods.csv")
    e6 = e6[e6.pool != "-"]
    cells = e6[e6.method == "CODA"].sort_values(["pool", "variant", "alpha", "m", "run"])
    t["e6_cells"] = cells.groupby(["pool", "variant", "alpha", "m"], as_index=False).excess.mean()
    t["e6"] = e6[(e6.alpha == ALPHA) & (e6.m == M_MAIN)][["run", "variant", "pool", "method", "excess", "xviol",
                                                         "recall"]].sort_values(["pool", "variant", "method", "run"])
    fd = pd.concat([pd.read_csv(f, usecols=["run", "pool", "fd"])
                    for f in sorted(glob.glob(str(RES / "probes_extra" / "feat" / "*.csv")))])
    t["e6_fd"] = fd[fd.run.isin(set(e6.run))].sort_values(["pool", "run"])

    auc, dom, splits, dsens = [], [], [], []
    for folder, split in (("scores_blocks", "block"), ("scores_time", "time")):
        for f in sorted(glob.glob(str(RES / folder / "*.npz"))):
            z, run = np.load(f), Path(f).stem
            dom += _dominance(z, run, split)
            if split == "block":
                dsens += _delta_sens(z, run)
                lab = z["test_win_labels"]
                auc += [{"run": run, "variant": v, "auc": _auc(z[f"{v}/test_all"], lab)} for v in ["fp32"] + ALL7]
    for _, folder, *_ in CONFIGS:
        for f in sorted(glob.glob(str(RES / folder / "*.npz"))):
            z = np.load(f)
            splits.append({"folder": folder, "run": Path(f).stem, "n_cal": len(z["fp32/cal"]),
                           "n_test_normal": len(z["fp32/test_normal"])})
    t["auc"], t["dominance"], t["splits"] = pd.DataFrame(auc), pd.DataFrame(dom), pd.DataFrame(splits)
    t["deltas"] = pd.DataFrame(dsens)

    # synthetic probes under drift and on SMAP / MSL (docs/results_probe_sources_extra.md): CODA only
    parts = []
    for setting, sub, m in (("time", "probes_extra_time", M_MAIN), ("smap", "probes_extra_nasa/smap", M_NASA),
                            ("msl", "probes_extra_nasa/msl", M_NASA)):
        assert pd.read_csv(RES / sub / "e6_cache_match.csv").all_match.all(), sub   # scores equal the score caches
        d = pd.read_csv(RES / sub / "e6_methods.csv")
        d = d[(d.method == "CODA") & (d.alpha == ALPHA) & (d.m == m) & d.pool.isin(E6X_POOLS)]
        parts.append(d[["run", "variant", "pool", "excess", "xviol"]].assign(setting=setting))
    t["e6x"] = pd.concat(parts).sort_values(["setting", "pool", "variant", "run"])

    e8 = pd.read_csv(RES / "e8_drift.csv", usecols=["run", "variant", "alpha", "method", "far", "excess", "xviol",
                                                    "recall_win", "recall_evt"])
    e8 = e8[(e8.alpha == ALPHA) & e8.variant.isin(V3) & e8.method.isin(E8_METHODS)]
    t["e8"] = e8.drop(columns="alpha").sort_values(["method", "variant", "run"])

    w4 = pd.read_csv(RES / f"e4_{W4_FOLDER}.csv", usecols=E4_COLS)
    keep = w4.variant.isin(W4S) & w4.alpha.isin([ALPHA, ALPHA_LOW]) & (
        ((w4.source == "-") & w4.method.isin(["B1", "B2"])) |
        ((w4.source == "cal") & (w4.m == M_MAIN) & (w4.method == "CODA")))
    t["w4"] = w4[keep].sort_values(["alpha", "variant", "method", "run"])
    w4auc = []
    for f in sorted(glob.glob(str(RES / W4_FOLDER / "*.npz"))):
        z = np.load(f)
        w4auc += [{"run": Path(f).stem, "variant": v, "auc": _auc(z[f"{v}/test_all"], z["test_win_labels"])}
                  for v in ["fp32"] + W4S]
    t["w4_auc"] = pd.DataFrame(w4auc)

    ab = pd.read_csv(RES / "ablation_summary.csv")            # parameter counts and model file sizes
    ab = ab[(ab.variant == "int8-pc") & ab.config.isin(["conv (default)", "dense"])]
    t["models"] = ab[["config", "n_params", "kb"]].drop_duplicates("config").sort_values("config")

    bdir = RES / "boards"
    paths = [p for p in sorted(bdir.glob("*.json")) if p.name.startswith(("qemu-", "pico2", "esp32s3"))]
    t["boards"] = [_board_summary(p, bdir) for p in paths]
    if not t["boards"]:                                       # no board/emulator runs here (e.g. Docker "full")
        print(f"note: no board JSONs in {bdir}; hardware table from {DATA.relative_to(ROOT)}/boards.json")
        t["boards"] = json.loads((DATA / "boards.json").read_text())
    return t


def _csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()                    # floats as shortest round-trip repr


def _read_csv(raw: bytes) -> pd.DataFrame:
    with warnings.catch_warnings():                           # newer pandas: round-trip parsing is the default
        warnings.simplefilter("ignore")
        return pd.read_csv(io.BytesIO(raw), float_precision="round_trip")


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()


def roundtrip(t: dict) -> dict:
    """Pass every table through the text form used on disk, so both input paths see the same values."""
    out = {k: _read_csv(_csv_bytes(t[k])) for k in TABLES}
    for k in TABLES:                                          # the text form must not change any value
        for c in t[k].columns:
            a, b = t[k][c].to_numpy(), out[k][c].to_numpy()
            same = np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fiu" else list(a) == list(b)
            assert same, f"{k}.{c} changed in the CSV round trip"
    out["boards"] = json.loads(_json_bytes(t["boards"]))
    return out


def export(t: dict):
    DATA.mkdir(parents=True, exist_ok=True)
    for k in TABLES:
        with open(DATA / f"{k}.csv.gz", "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
            g.write(_csv_bytes(t[k]))
    (DATA / "boards.json").write_bytes(_json_bytes(t["boards"]))
    (DATA / "README.md").write_text(
        "Compact inputs of the final paper, written by `experiments/make_final.py --export` from `results/`\n"
        "(git-ignored). `experiments/make_final.py` rebuilds `reports/final/gen/` from these files when\n"
        "`results/` is absent. Run-level slices: e4 (method comparison), e5 (online baseline), e6 (probe\n"
        "sources), auc, dominance (shift-dominance check), splits (windows per split), models, deltas (delta\n"
        "sensitivity), w4 and w4_auc (stronger 4-bit models), boards.json.\n")
    size = sum(p.stat().st_size for p in DATA.iterdir())
    print(f"exported {len(TABLES) + 1} files to {DATA} ({size / 1e6:.2f} MB)")


def load() -> dict:
    out = {k: _read_csv(gzip.decompress((DATA / f"{k}.csv.gz").read_bytes())) for k in TABLES}
    out["boards"] = json.loads((DATA / "boards.json").read_text())
    return out


# =============================================================================== stage 2: build
def machine_of(run: pd.Series) -> pd.Series:
    return run.str.split("_seed").str[0]


def boot_ci(runs: pd.Series, values) -> tuple:
    """95 % cluster-bootstrap interval of the mean over runs: machines are resampled with replacement."""
    g = pd.DataFrame({"m": machine_of(runs).to_numpy(), "v": np.asarray(values, dtype=np.float64)})
    g = g.groupby("m", sort=True).v.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(g), size=(BOOT, len(g)))
    means = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def machines_above(runs: pd.Series, excess, thr=DELTA) -> int:
    """Number of machines whose mean excess over seeds and draws is above thr."""
    return int((pd.Series(np.asarray(excess), index=machine_of(runs).to_numpy()).groupby(level=0).mean() > thr).sum())


def pac_rank(m: int, delta: float, gamma: float) -> int:
    """Smallest k with P(Bin(m, 1 - delta) >= k) <= gamma; m + 1 if none (src/coda/conformal.py)."""
    k = np.arange(m + 2)
    ok = np.nonzero(binom.sf(k - 1, m, 1 - delta) <= gamma)[0]
    return int(ok[0]) if len(ok) else m + 1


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


def flash_sizes() -> dict:
    """Flash bytes per target from the size table of docs/emulation.md (build outputs: `size` on the
    Cortex-M33 ELF, PlatformIO's report for the others; the board JSONs do not record flash)."""
    text = (ROOT / "docs" / "emulation.md").read_text()
    out = {}
    for key, pat in (("qemu-cortex-m33", r"`qemu-cortex-m33` \(TFLM"), ("qemu-esp32s3", r"`qemu-esp32s3` \(TFLM"),
                     ("qemu-esp32s3-espdl", r"`qemu-esp32s3-espdl` \(ESP-DL\)"), ("pico2", r"Pico 2 W build \(flashed\)"),
                     ("esp32s3", r"ESP32-S3 TFLM build \(flashed\)"),
                     ("esp32s3-espdl", r"ESP32-S3 ESP-DL build \(flashed\)")):
        m = re.search(r"^\| " + pat + r"[^|]*\| ([\d,]+) B", text, re.M)
        if not m:
            raise SystemExit(f"flash size of {key} not found in docs/emulation.md")
        out[key] = int(m.group(1).replace(",", ""))
    return out


class Numbers:
    """Macros \\n<Name> for paper.tex. Every value is formatted here, once."""

    def __init__(self):
        self.d = {}

    def put(self, name, text):
        assert name.isalpha() and name not in self.d, name
        self.d[name] = str(text)

    def f(self, name, v, dec=1, signed=False):
        v = float(v)
        s = f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"
        if float(s) == 0:                                     # no "-0.0"
            s = ("+" if signed else "") + f"{0:.{dec}f}"
        self.put(name, rf"\ensuremath{{{s}}}")

    def i(self, name, v):
        assert float(v) == int(v), (name, v)
        self.put(name, f"{int(v):,}".replace(",", "{,}") if abs(int(v)) >= 10000 else str(int(v)))

    def ci(self, name, lo, hi, dec=1):
        self.put(name, rf"\ensuremath{{[{lo:.{dec}f},\,{hi:.{dec}f}]}}")

    def lines(self):
        return ["% generated by experiments/make_final.py; do not edit"] + \
               [rf"\newcommand{{\n{k}}}{{{v}}}" for k, v in self.d.items()]


def build(t: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    N = Numbers()
    e4all = t["e4"]

    def e4(folder, alpha=ALPHA):
        return e4all[(e4all.folder == folder) & (e4all.alpha == alpha)]

    def rows_of(df, variant, method, source="cal", m=M_MAIN):
        """Run-level rows of one cell, sorted by run."""
        s = df[(df.variant == variant) & (df.method == method)]
        if method not in ("B1", "B2", "B2+"):
            s = s[(s.source == source) & (s.m == m)]
        return s.sort_values("run")

    def stat(df, variant, method, source="cal", m=M_MAIN):
        """Mean excess (pp), share of runs or draws above delta (%), recall, for one cell."""
        s = rows_of(df, variant, method, source, m)
        if s.empty:
            return None
        return 100 * s.excess.mean(), 100 * s.xviol.mean(), s.recall.mean()

    def ci_excess(df, variant, method, **kw):
        s = rows_of(df, variant, method, **kw)
        lo, hi = boot_ci(s.run, s.excess)
        return 100 * lo, 100 * hi

    smd, tim = e4("scores_blocks"), e4("scores_time")
    smap, msl = e4("scores_smap_blocks_tel"), e4("scores_msl_blocks_tel")
    n_runs = smd.run.nunique()
    N.i("Runs", n_runs)
    N.i("Machines", machine_of(smd.run).nunique())
    N.i("Draws", DRAWS)
    N.i("Boot", BOOT)
    N.f("BoundPct", 100 * (ALPHA + DELTA), 0)
    N.f("BoundLowPct", 100 * (ALPHA_LOW + DELTA), 0)

    # ---- per-run AUC (SMD, block split)
    auc = t["auc"].pivot(index="run", columns="variant", values="auc").sort_index()
    mean_auc = auc.mean()
    N.f("AUC", max(abs(mean_auc[v] - mean_auc["fp32"]) for v in ALL7), 3)
    b1w = rows_of(smd, "w4a8", "B1").set_index("run").excess
    dauc = (auc["w4a8"] - auc["fp32"]).abs()
    small = dauc[dauc < AUC_SMALL].index
    N.i("AucSmallRuns", len(small))
    N.f("AucSmallExcess", 100 * b1w[small].mean(), 0)
    N.f("AucSmall", AUC_SMALL, 2)
    print(f"AUC: W4A8 per-run |change| median {dauc.median():.3f}, p95 {dauc.quantile(.95):.3f}, max {dauc.max():.3f};"
          f" Spearman(|change|, B1 excess) {spearmanr(dauc, b1w[dauc.index]).statistic:.2f};"
          f" ESP-DL max {(auc['espdl-s3'] - auc['fp32']).abs().max():.3f}, INT8 max"
          f" {(auc['int8-pc'] - auc['fp32']).abs().max():.3f}")

    # ---- Table: inherited threshold breaks
    rows = []
    for v, name in BACKENDS:
        rows.append(f"{name} & {cell(stat(smd, v, 'B1'))} & {cell(stat(smap, v, 'B1'))} & "
                    f"{cell(stat(msl, v, 'B1'))} & {mean_auc[v]:.3f}\\\\")
    write("tab_break.tex", table(
        rf"Inherited threshold (B1), block split, $\alpha={ALPHA}$: mean excess false-alarm rate in pp "
        rf"(share of runs above $\delta$, \%). AUC: SMD mean; FP32 has {mean_auc['fp32']:.3f}.",
        "tab:break", "@{}lrrrr@{}", [r"Back end & SMD & SMAP & MSL & AUC\\"], rows, colsep="3pt"))
    b = {v: rows_of(smd, v, "B1") for v in ALL7}
    N.f("Bfourbit", stat(smd, "w4a8", "B1")[0])
    N.ci("BfourbitCI", *ci_excess(smd, "w4a8", "B1"))
    N.f("BfourbitViol", stat(smd, "w4a8", "B1")[1], 0)
    N.f("Bespdl", stat(smd, "espdl-s3", "B1")[0])
    N.ci("BespdlCI", *ci_excess(smd, "espdl-s3", "B1"))
    N.f("BespdlMed", 100 * b["espdl-s3"].excess.median())
    N.f("BespdlViol", stat(smd, "espdl-s3", "B1")[1], 0)
    N.f("Bint", stat(smd, "int8-pc", "B1")[0])
    N.f("BintMax", max(stat(smd, v, "B1")[0] for v in INT8S))
    N.f("HostFar", 100 * b["w4a8"].host_far.mean())
    N.f("BfourbitFar", 100 * b["w4a8"].far.mean())
    N.f("BespdlFar", 100 * b["espdl-s3"].far.mean())
    N.f("BintFar", 100 * b["int8-pc"].far.mean())
    N.f("Bsmap", stat(smap, "int8-pc", "B1")[0])
    N.f("BsmapMedMax", 100 * max(rows_of(smap, v, "B1").excess.median() for v in ALL7))
    N.f("BsmapViolMin", min(stat(smap, v, "B1")[1] for v in ALL7), 0)
    N.f("BsmapViolMax", max(stat(smap, v, "B1")[1] for v in ALL7), 0)
    N.i("SmapEntities", smap.run.str.rsplit("_seed", n=1).str[0].nunique())
    N.i("MslEntities", msl.run.str.rsplit("_seed", n=1).str[0].nunique())

    # ---- Table: main comparison, in-domain probes
    methods = ["B1", "B2", "B2m", "MeanShift", "Affine", "CODA", "CODA-J", "CODA-conv"]
    rows = [name + " & " + " & ".join(cell(stat(smd, v, m_), recall=True) for m_ in methods) + r"\\"
            for v, name in MAIN_ROWS]
    write("tab_main.tex", table(
        rf"SMD, block split, $\alpha={ALPHA}$, $\delta={DELTA}$, $m={M_MAIN}$ in-domain probes, {n_runs} runs. "
        r"Cell: mean excess false-alarm rate in pp (share above $\delta$ in \%: of runs for B1 and B2, of "
        r"draws otherwise) and recall. Not shown: the per-tensor and ESP32-P4 back ends, whose mean excess is within "
        r"0.2\,pp of the rows shown.",
        "tab:main", "@{}l" + "r" * len(methods) + "@{}", ["Back end & " + " & ".join(methods) + r"\\"], rows,
        star=True, size=r"\scriptsize", colsep="4pt"))
    gap = max(abs(stat(smd, a, m_)[0] - stat(smd, b_, m_)[0]) for m_ in methods
              for a, b_ in (("int8-pc", "int8-pt"), ("ort-int8-pc", "ort-int8-pt"), ("espdl-s3", "espdl-p4")))
    assert gap <= 0.2, gap                                    # the caption's "within 0.2 pp of the rows shown"
    co = {v: rows_of(smd, v, "CODA") for v in ALL7}

    def recall_gap(v, ref="B2"):
        r, c = rows_of(smd, v, ref), co[v]
        assert list(r.run) == list(c.run)
        d = r.recall.to_numpy() - c.recall.to_numpy()
        lo, hi = boot_ci(c.run, d)
        return 100 * d.mean(), 100 * lo, 100 * hi, 100 * np.mean(d > 0.05)

    g4 = recall_gap("w4a8")
    N.f("Recall", g4[0])
    N.ci("RecallCI", g4[1], g4[2])
    N.f("RecallEsp", recall_gap("espdl-s3")[0])
    N.ci("RecallEspCI", *recall_gap("espdl-s3")[1:3])
    N.f("RecallInt", recall_gap("int8-pc")[0])
    N.f("RecallPlus", recall_gap("w4a8", "B2+")[0])
    N.f("RecallTarget", 5, 0)
    for v in ALL7:                                            # "CODA-J and CODA-conv meet the recall target"
        for m_ in ("CODA-J", "CODA-conv"):
            assert stat(smd, v, "B2")[2] - stat(smd, v, m_)[2] <= 0.05
    N.f("CodaViolMax", max(stat(smd, v, "CODA")[1] for v in ALL7))
    N.f("BtwoViolMin", min(stat(smd, v, "B2")[1] for v in ("w4a8", "espdl-s3", "espdl-p4")), 0)
    N.f("BtwoViolMax", max(stat(smd, v, "B2")[1] for v in ("w4a8", "espdl-s3", "espdl-p4")), 0)
    N.f("RecallBtwo", stat(smd, "w4a8", "B2")[2], 2)
    N.f("RecallCoda", stat(smd, "w4a8", "CODA")[2], 2)
    N.f("CodaFour", stat(smd, "w4a8", "CODA")[0])
    N.ci("CodaFourCI", *ci_excess(smd, "w4a8", "CODA"))
    N.f("CodaEsp", stat(smd, "espdl-s3", "CODA")[0])
    N.ci("CodaEspCI", *ci_excess(smd, "espdl-s3", "CODA"))
    N.f("CodaInt", stat(smd, "int8-pc", "CODA")[0])
    N.ci("CodaIntCI", *ci_excess(smd, "int8-pc", "CODA"), dec=2)
    N.f("CodaFarMin", 100 * min(co[v].far.mean() for v in ALL7))
    N.f("CodaFarMax", 100 * max(co[v].far.mean() for v in ALL7))
    for v in ALL7:                                            # sentences of Section VII-C
        assert stat(smd, v, "CODA")[0] < 0                    # "a negative mean excess"
        for m_ in ("B2", "B2m", "Affine", "CODA", "CODA-J", "CODA-conv"):
            assert stat(smd, v, m_)[0] <= 100 * DELTA         # "every correction except MeanShift is valid on average"
        for m_ in ("B2m", "Affine", "CODA-J", "CODA-conv"):
            assert stat(smd, v, m_)[2] >= stat(smd, v, "B2")[2] - 0.01   # "reach the recall of B2"
    for m_ in ("B2m", "MeanShift", "Affine", "CODA-J", "CODA-conv"):     # "the only correction with at most ..."
        assert max(stat(smd, v, m_)[1] for v in ALL7) > max(stat(smd, v, "CODA")[1] for v in ALL7)
    assert stat(smd, "w4a8", "MeanShift")[0] > 100 * DELTA
    N.f("MeanShiftFour", stat(smd, "w4a8", "MeanShift")[0], 1, signed=True)
    N.f("JInt", stat(smd, "int8-pc", "CODA-J")[0], 1, signed=True)
    N.f("JIntRec", stat(smd, "int8-pc", "CODA-J")[2], 2)
    N.f("BplusInt", stat(smd, "int8-pc", "B2+")[0], 1, signed=True)
    N.f("BplusIntRec", stat(smd, "int8-pc", "B2+")[2], 2)
    N.f("ConvFour", stat(smd, "w4a8", "CODA-conv")[0], 1, signed=True)
    N.ci("ConvFourCI", *ci_excess(smd, "w4a8", "CODA-conv"))
    # machines whose own mean excess is above delta
    N.i("MachCodaBlock", max(machines_above(co[v].run, co[v].excess) for v in ALL7))
    for tag, m_ in (("J", "CODA-J"), ("Conv", "CODA-conv"), ("Bm", "B2m"), ("B", "B2")):
        s = rows_of(smd, "w4a8", m_)
        N.i(f"Mach{tag}Four", machines_above(s.run, s.excess))
    # Kendall diagnostic (mean over draws per run, from e4_methods.py)
    ken = rows_of(smd, "w4a8", "CODA-conv").kendall
    N.f("KendallMax", KENDALL_MAX, 1)
    N.f("KendallFourShare", 100 * (ken > KENDALL_MAX).mean(), 0)

    # ---- alpha = 0.01 (block split)
    low = e4("scores_blocks", ALPHA_LOW)
    lb = {v: rows_of(low, v, "B1") for v in ALL7}
    lc = {v: rows_of(low, v, "CODA") for v in ALL7}
    N.f("LowHostFar", 100 * lb["w4a8"].host_far.mean())
    N.f("LowBfour", 100 * lb["w4a8"].excess.mean())
    N.f("LowBesp", 100 * lb["espdl-s3"].excess.mean())
    N.f("LowCodaViol", 100 * max(lc[v].xviol.mean() for v in ALL7))
    N.f("LowCodaFarMin", 100 * min(lc[v].far.mean() for v in ALL7))
    N.f("LowCodaFarMax", 100 * max(lc[v].far.mean() for v in ALL7))
    for v in ALL7:                                            # "at alpha = 0.01 the picture is the same"
        assert lc[v].excess.mean() < 0 and lc[v].far.mean() <= ALPHA_LOW + DELTA

    # ---- Table: probe sources (E6)
    e6 = t["e6"]

    def s6(v, pool, method):
        s = e6[(e6.variant == v) & (e6.pool == pool) & (e6.method == method)].sort_values("run")
        return 100 * s.excess.mean(), 100 * s.xviol.mean(), s.recall.mean()

    pm = ["CODA", "CODA-conv", "MeanShift", "Affine"]
    rows = []
    int8_worst = max(s6("int8-pc", pool, m_)[0] for pool, _ in E6_POOLS for m_ in pm)
    assert int8_worst <= 100 * DELTA                          # caption: INT8 rows are not shown
    for v, name in [("w4a8", "W4A8"), ("espdl-s3", "ESP-DL")]:
        for i, (pool, pname) in enumerate(E6_POOLS):
            rows.append((name if i == 0 else "") + f" & {pname} & " +
                        " & ".join(cell(s6(v, pool, m_)) for m_ in pm) + r"\\")
        rows.append(r"\addlinespace")
    e4e6 = max(abs(s6(v, "cal", m_)[0] - stat(smd, v, m_)[0]) for v in V3 for m_ in pm)
    write("tab_probes.tex", table(
        rf"Probe source, SMD, block split, $\alpha={ALPHA}$, $m={M_MAIN}$, {e6.run.nunique()} runs: mean excess "
        r"in pp (share of draws above $\delta$, \%). ESP-DL: ESP32-S3. On TFLite INT8 per-channel (not shown) "
        rf"every cell is at most ${int8_worst:+.1f}$\,pp. Probes are re-drawn, so the in-domain rows differ from "
        rf"Table~\ref{{tab:main}} by up to {max(e4e6, 0.05):.1f}\,pp.",
        "tab:probes", "@{}llrrrr@{}", [" & Probes & " + " & ".join(pm) + r"\\"], rows[:-1],
        size=r"\scriptsize", colsep="3pt"))
    N.f("VarFour", s6("w4a8", "var1", "CODA")[0])
    N.f("VarFourViol", s6("w4a8", "var1", "CODA")[1])
    N.f("VarEspRec", s6("espdl-s3", "var1", "CODA")[2], 2)
    N.f("CalEspRec", s6("espdl-s3", "cal", "CODA")[2], 2)
    N.f("CalFour", s6("w4a8", "cal", "CODA")[0])
    N.f("CalFourViol", s6("w4a8", "cal", "CODA")[1])
    N.f("HeldFour", s6("w4a8", "held", "CODA")[0])
    N.f("HeldFourViol", s6("w4a8", "held", "CODA")[1])
    for v in V3:                                              # sentences of Section VII-D
        assert s6(v, "ar1", "CODA")[0] <= 100 * DELTA          # "AR(1) probes keep CODA valid on average"
        assert s6(v, "var1", "CODA-conv")[2] >= stat(smd, v, "B2")[2] - 0.01   # "with the recall of B2"
        assert max(s6(v, "cal", "Affine")[0], s6(v, "var1", "Affine")[0], s6(v, "var1", "CODA-conv")[0]) <= 100 * DELTA
        assert s6(v, "unif", "CODA")[0] > 100 * DELTA          # "uniform noise fails on every back end"
    N.f("AffineAr", s6("w4a8", "ar1", "Affine")[0], 1, signed=True)
    N.f("MeanMin", min(s6("w4a8", p, "MeanShift")[0] for p, _ in E6_POOLS), 1, signed=True)
    N.f("OtherFourbit", s6("w4a8", "other", "CODA")[0], 1, signed=True)
    N.f("UnifFourbit", s6("w4a8", "unif", "CODA")[0], 1, signed=True)
    N.f("ArViol", max(s6(v, "ar1", "CODA")[1] for v in ("w4a8", "espdl-s3")), 0)
    # generators: valid = mean excess of CODA <= delta in every setting (back end x alpha x m)
    cells = t["e6_cells"]
    gens = cells[~cells.pool.isin(["cal", "held"])]
    worst = gens.groupby("pool").excess.max()
    N.i("Generators", len(worst))
    N.i("GeneratorsValid", int((worst <= DELTA).sum()))
    N.i("GeneratorSettings", len(gens[gens.pool == "var1"]))
    assert (gens.variant.nunique(), gens.alpha.nunique(), gens.m.nunique()) == (3, 3, 2)   # as worded in the text
    assert worst["other_resc"] <= DELTA < worst["other"]       # "rescaling other-machine windows repairs them"
    # Frechet diagnostic: AUROC for flagging runs in which CODA's mean excess is above delta
    c = e6[(e6.method == "CODA") & ~e6.pool.isin(["cal", "held"])].merge(t["e6_fd"], on=["run", "pool"])
    fr = {}
    for v in ("w4a8", "espdl-s3"):
        k = c[c.variant == v]
        bad = (k.excess > DELTA).to_numpy()
        r = rankdata(k.fd.to_numpy())
        fr[v] = (r[bad].sum() - bad.sum() * (bad.sum() + 1) / 2) / (bad.sum() * (~bad).sum())
    N.f("FrechetAurocFour", fr["w4a8"], 2)

    # ---- Table: drift
    dm = ["B1", "B2m", "Affine", "CODA", "CODA-J"]
    rows = [name + " & " + " & ".join(cell(stat(tim, v, m_)) for m_ in dm) + r"\\" for v, name in THREE]
    host_far = rows_of(tim, "w4a8", "B1").host_far.mean()
    write("tab_drift.tex", table(
        rf"Drift: SMD, time split, $\alpha={ALPHA}$, $m={M_MAIN}$ in-domain probes. Mean excess in pp (share above "
        rf"$\delta$ in \%: of runs for B1, of draws otherwise). The host false-alarm rate is {100 * host_far:.1f}\%.",
        "tab:drift", "@{}lrrrrr@{}", ["Back end & " + " & ".join(dm) + r"\\"], rows, size=r"\scriptsize", colsep="3pt"))
    N.f("HostFarDrift", 100 * host_far)
    N.f("DriftOK", 100 - max(stat(tim, v, "CODA")[1] for v in ALL7))
    N.f("DriftBfour", stat(tim, "w4a8", "B1")[0])
    N.f("DriftBesp", stat(tim, "espdl-s3", "B1")[0])
    N.f("DriftCodaFour", stat(tim, "w4a8", "CODA")[0])
    N.ci("DriftCodaFourCI", *ci_excess(tim, "w4a8", "CODA"))
    N.f("DriftJInt", stat(tim, "int8-pc", "CODA-J")[0], 1, signed=True)
    N.ci("DriftJIntCI", *ci_excess(tim, "int8-pc", "CODA-J"))
    for v in V3:                                              # sentences of Section VII-E
        for m_ in ("B2m", "Affine"):
            assert stat(tim, v, m_)[0] <= 100 * DELTA         # "mean excess of B2m and Affine is also below delta"
        for m_ in ("B2m", "Affine", "CODA-J"):
            assert stat(tim, v, m_)[1] > 3 * stat(tim, v, "CODA")[1] + 3   # "far more often than CODA"
    dc = {v: rows_of(tim, v, "CODA") for v in ALL7}
    N.i("MachCodaDrift", max(machines_above(dc[v].run, dc[v].excess) for v in ALL7))
    worst_v = max(ALL7, key=lambda v: machines_above(dc[v].run, dc[v].excess))
    assert worst_v == "w4a8" or N.d["MachCodaDrift"] == "0", worst_v
    s = rows_of(tim, "int8-pc", "CODA-J")
    N.i("MachJIntDrift", machines_above(s.run, s.excess))
    N.f("DriftRecCoda", stat(tim, "w4a8", "CODA")[2], 2)
    N.f("DriftRecBtwo", stat(tim, "w4a8", "B2")[2], 2)
    N.f("DriftArFour", stat(tim, "w4a8", "CODA", source="synth")[1], 0)
    N.f("DriftArEsp", stat(tim, "espdl-s3", "CODA", source="synth")[1], 0)
    # shift dominance, measured (review 1.4): share of normal test windows with shift > q_hat
    dom = t["dominance"]
    for split, tag in (("block", "Block"), ("time", "Drift")):
        g = dom[dom.split == split].groupby("variant")[["full", "pi", "excess"]].mean()
        N.f(f"Dom{tag}FullMin", 100 * g.full.min(), 1 if split == "block" else 0)
        N.f(f"Dom{tag}FullMax", 100 * g.full.max(), 1 if split == "block" else 0)
        N.f(f"Dom{tag}PiMin", 100 * g.pi.min())
        N.f(f"Dom{tag}PiMax", 100 * g.pi.max())
        ref = tim if split == "time" else smd
        for v in V3:                                          # same protocol as e4: excess within 0.15 pp
            assert abs(100 * g.excess[v] - stat(ref, v, "CODA")[0]) < 0.15, (split, v)
        over = dom[dom.split == split].assign(o=lambda d: d.pi > DELTA).groupby("variant").o.mean()
        print(f"dominance {split}: " + "; ".join(
            f"{v} full {100 * g.full[v]:.2f}% pi {100 * g.pi[v]:.2f}% runs>delta {100 * over[v]:.0f}% "
            f"excess {100 * g.excess[v]:+.2f}" for v in V3))

    # ---- delta sensitivity (block split, CODA union): worst back end per delta
    ds = t["deltas"].groupby(["delta", "variant"])[["excess", "xviol", "recall"]].mean()
    for d, tag in ((0.005, "Half"), (0.02, "Two"), (0.05, "Five")):
        g = ds.loc[d]
        N.f(f"Delta{tag}ExcMax", 100 * g.excess.max(), signed=True)
        N.f(f"Delta{tag}ViolMax", 100 * g.xviol.max(), 0)
        N.f(f"Delta{tag}RecFour", g.recall["w4a8"], 2)
        assert (g.excess <= d).all(), d                      # mean excess within delta for every delta
    N.f("DeltaOneRecFour", ds.loc[0.01].recall["w4a8"], 2)
    print("delta sensitivity:\n", (ds * [100, 100, 1]).round(2).to_string())
    # block-level correction: finite only with K_p >= (1 - delta) / delta probe blocks
    sp = t["splits"]
    sp = sp[sp.folder == "scores_blocks"]
    k_max = int((sp.n_cal // 65).max())                     # 128-step blocks, 64-step windows: 65 windows each
    N.f("BlockDeltaMin", 100 / (k_max + 1), 1)               # smallest delta with a finite block correction
    N.f("BlockDeltaPct", 100 / (k_max + 1), 0)

    # ---- stronger 4-bit models (block split): the host threshold still comes from the original FP32 model
    w4 = t["w4"]
    w5, w1 = w4[w4.alpha == ALPHA], w4[w4.alpha == ALPHA_LOW]
    for v, tag in (("w4a8-mse", "Mse"), ("w4a8-qat", "Qat")):
        b1, b2, c = (rows_of(w5, v, m_) for m_ in ("B1", "B2", "CODA"))
        assert list(b1.run) == list(b2.run) == list(c.run) and len(c) == n_runs
        N.f(f"{tag}B", 100 * b1.excess.mean())
        N.ci(f"{tag}BCI", *(100 * x for x in boot_ci(b1.run, b1.excess)))
        N.f(f"{tag}BViol", 100 * b1.xviol.mean(), 0)
        N.i(f"{tag}BMach", machines_above(b1.run, b1.excess))
        N.f(f"{tag}BtwoViol", 100 * b2.xviol.mean(), 0)
        N.f(f"{tag}CodaViol", 100 * c.xviol.mean())
        gap = b2.recall.to_numpy() - c.recall.to_numpy()
        N.f(f"{tag}Recall", 100 * gap.mean())
        N.ci(f"{tag}RecallCI", *(100 * x for x in boot_ci(c.run, gap)))
        assert b1.excess.mean() > DELTA and c.excess.mean() < 0          # "still breaks", "CODA holds"
        assert rows_of(w1, v, "CODA").excess.mean() < 0
    N.f("WfourCodaViolMax", max(100 * rows_of(w5, v, "CODA").xviol.mean() for v in W4S))
    N.f("QatFactor", stat(smd, "w4a8", "B1")[0] / (100 * rows_of(w5, "w4a8-qat", "B1").excess.mean()), 0)
    qb, qb2 = rows_of(w5, "w4a8-qat", "B1"), rows_of(w5, "w4a8-qat", "B2")
    assert qb.xviol.mean() > 2 * qb2.xviol.mean()                        # more than calibration noise
    assert 100 * (qb2.recall.mean() - rows_of(w5, "w4a8-qat", "CODA").recall.mean()) <= 5   # recall target met
    N.f("LowQatB", 100 * rows_of(w1, "w4a8-qat", "B1").excess.mean())
    N.f("LowQatBViol", 100 * rows_of(w1, "w4a8-qat", "B1").xviol.mean(), 0)
    wa = t["w4_auc"].pivot(index="run", columns="variant", values="auc").mean()
    N.f("QatAuc", wa["w4a8-qat"], 3), N.f("QatAucHost", wa["fp32"], 3)
    assert abs(wa["w4a8-qat"] - wa["fp32"]) <= 0.002                     # "unchanged mean AUC"

    # ---- online baseline B3 (time split)
    e5 = t["e5"]

    def o5(key, v, col):
        return e5[(e5.method == E5_METHODS[key]) & (e5.variant == v)].sort_values("run")[col]

    N.f("OnlineSqFarMin", 100 * min(o5("SQ", v, "far").mean() for v in V3), 0)
    N.f("OnlineSqFarMax", 100 * max(o5("SQ", v, "far").mean() for v in V3), 0)
    N.f("OnlineHostRec", 100 * o5("Host", "int8-pc", "recall_win").mean(), 0)
    N.f("OnlineSqRecMin", 100 * min(o5("SQ", v, "recall_win").mean() for v in V3), 0)
    N.f("OnlineSqRecMax", 100 * max(o5("SQ", v, "recall_win").mean() for v in V3), 0)
    aci = [100 * o5(k, v, "recall_win").mean() for k in ("ACIh", "ACId") for v in V3]
    N.f("OnlineAciRecMin", min(aci), 0)
    N.f("OnlineAciRecMax", max(aci), 0)
    over = [100 * (o5(k, v, "excess") > DELTA).mean() for k in ("SQ", "ACIh", "ACId") for v in V3]
    N.f("OnlineOverMin", min(over), 0)
    N.f("OnlineOverMax", max(over), 0)
    N.i("OnlineWindow", 2000)
    assert E5_METHODS["SQ"].endswith(f"W{N.d['OnlineWindow']}")

    # ---- synthetic probes under drift (SMD time split) and on SMAP / MSL
    e6x = t["e6x"]

    def x6(setting, pool, v):
        return e6x[(e6x.setting == setting) & (e6x.pool == pool) & (e6x.variant == v)].sort_values("run")

    assert x6("time", "var1", "w4a8").run.nunique() == n_runs
    for v, tag in (("w4a8", "Four"), ("espdl-s3", "Esp")):
        d = x6("time", "var1", v)
        N.f(f"DriftVar{tag}", 100 * d.excess.mean())
        N.ci(f"DriftVar{tag}CI", *(100 * x for x in boot_ci(d.run, d.excess)))
        N.f(f"DriftVar{tag}Viol", 100 * d.xviol.mean())
        N.f(f"DriftHeld{tag}Viol", 100 * x6("time", "held", v).xviol.mean(), 0)
    N.f("DriftVarOK", math.floor(100 - max(100 * x6("time", "var1", v).xviol.mean() for v in V3)), 0)
    for v in V3:
        assert x6("time", "var1", v).excess.mean() < 0
    N.f("MslVarMax", max(100 * x6("msl", "var1", v).excess.mean() for v in V3), signed=True)
    assert N.d["MslVarMax"] != "" and max(x6("msl", "var1", v).excess.mean() for v in V3) <= DELTA
    sv, sc, sb = (x6("smap", pool, "w4a8") for pool in ("var1", "cal", "var1_bin"))
    assert sv.excess.mean() > DELTA                           # "not on SMAP at W4A8"
    N.f("SmapVarFour", 100 * sv.excess.mean(), signed=True)
    N.ci("SmapVarFourCI", *(100 * x for x in boot_ci(sv.run, sv.excess)))
    N.f("SmapVarFourViol", 100 * sv.xviol.mean(), 0)
    N.f("SmapCalFourViol", 100 * sc.xviol.mean(), 0)
    N.f("SmapBinFourViol", 100 * sb.xviol.mean())
    N.f("SmapBinEspViol", 100 * x6("smap", "var1_bin", "espdl-s3").xviol.mean(), 0)
    N.f("SmapCalEspViol", 100 * x6("smap", "cal", "espdl-s3").xviol.mean(), 0)
    binmax = max(x6(st, "var1_bin", v).excess.mean() for st in ("smap", "msl") for v in V3)
    assert binmax < 0                                         # "negative on every back end of both datasets"

    # ---- CODA with an online floor (time split): threshold max(tau_d, online tracker)
    e8 = t["e8"]

    def o8(method, v):
        return e8[(e8.method == method) & (e8.variant == v)].sort_values("run")

    for v in V3:                                              # alarms are a subset of CODA's in every run
        fl, c = o8("MAX-Track", v), o8("CODA", v)
        assert list(fl.run) == list(c.run) and len(fl) == n_runs
        assert (fl.far.to_numpy() <= c.far.to_numpy() + 1e-12).all()
        assert fl.far.mean() <= ALPHA
    for tag, meth in (("Floor", "MAX-Track"), ("FloorCoda", "CODA"), ("FloorTrack", "Track")):
        N.f(f"{tag}FarMin", 100 * min(o8(meth, v).far.mean() for v in V3), 0 if meth == "CODA" else 1)
        N.f(f"{tag}FarMax", 100 * max(o8(meth, v).far.mean() for v in V3), 0 if meth == "CODA" else 1)
        N.f(f"{tag}RecMin", 100 * min(o8(meth, v).recall_win.mean() for v in V3), 0)
        N.f(f"{tag}RecMax", 100 * max(o8(meth, v).recall_win.mean() for v in V3), 0)
        N.f(f"{tag}OverMin", 100 * min(o8(meth, v).xviol.mean() for v in V3), 0 if meth == "Track" else 1)
        N.f(f"{tag}OverMax", 100 * max(o8(meth, v).xviol.mean() for v in V3), 0 if meth == "Track" else 1)
    lost = [100 * (o8("Track", v).recall_win.to_numpy() - o8("MAX-Track", v).recall_win.to_numpy()).mean() for v in V3]
    N.f("FloorLostMin", min(lost), 0), N.f("FloorLostMax", max(lost), 0)

    # ---- probe budget: ranks, minimum m, and the figure (W4A8, in-domain)
    k_plain = math.ceil((M_MAIN + 1) * (1 - DELTA))
    N.i("RankPlain", k_plain)
    N.i("RankPac", pac_rank(M_MAIN, DELTA, GAMMA))
    N.f("GammaPac", GAMMA, 1)
    N.f("GammaPlain", binom.sf(k_plain - 1, M_MAIN, 1 - DELTA), 2)
    N.i("MinM", math.ceil((1 - DELTA) / DELTA))
    N.i("MinMPac", next(m for m in range(1, 5000) if pac_rank(m, DELTA, GAMMA) <= m))
    d = smd[(smd.variant == "w4a8") & (smd.source == "cal")]
    g = d.sort_values("run").groupby(["method", "m"]).agg(recall=("recall", "mean"), xviol=("xviol", "mean"),
                                                          inf=("inf", "mean"))
    finite = g[g.inf == 0]
    N.i("GridMinPac", finite.loc["CODA-PAC"].index.min())
    assert finite.loc["CODA"].index.min() == finite.loc["CODA-J"].index.min() == 100   # first grid point >= MinM
    N.i("GridMinTight", max(finite.loc[m_].index.min() for m_ in ("B2m", "CODA-conv")))
    big = finite[finite.index.get_level_values("m") >= 100]
    N.f("BudgetCodaMin", 100 * big.loc["CODA"].xviol.min())
    N.f("BudgetCodaMax", 100 * big.loc["CODA"].xviol.max())
    tight = big.loc[["B2m", "Affine", "CODA-J", "CODA-conv"]].xviol
    N.f("BudgetTightMin", 100 * tight.min(), 0)
    N.f("BudgetTightMax", 100 * tight.max(), 0)
    N.f("PacViol", 100 * g.loc[("CODA-PAC", M_MAIN)].xviol)
    N.f("PacRec", g.loc[("CODA-PAC", M_MAIN)].recall, 2)

    plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "mathtext.fontset": "stix"})
    # grayscale-safe: identity is carried by marker shape, fill and line style, not by hue
    styles = [("B2m", "#000000", "s", "--", "white"), ("CODA", "#000000", "o", "-", "#000000"),
              ("CODA-J", "#777777", "^", "-", "#777777"), ("CODA-conv", "#777777", "D", "-.", "white")]
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.6))
    for name, color, marker, ls, face in styles:
        gg = finite.loc[name]                                 # points with an infinite threshold are not drawn
        for ax, y in ((axs[0], gg.recall), (axs[1], 100 * gg.xviol)):
            ax.plot(gg.index, y, color=color, marker=marker, ls=ls, lw=1.0, ms=3.6, mfc=face, mew=0.8, label=name)
    b2w = stat(smd, "w4a8", "B2")
    axs[0].axhline(b2w[2], color="#000000", lw=0.7, ls=(0, (1, 2)))
    axs[0].text(17, b2w[2] + 0.006, "B2", fontsize=7)
    axs[0].set_ylabel("recall")
    axs[1].set_ylabel(r"draws above $\delta$ (%)")
    axs[1].set_ylim(bottom=0)
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlim(16, 620)
        ax.set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
        ax.minorticks_off()
        ax.set_xlabel("probes $m$")
        ax.grid(color="#dddddd", lw=0.4)
    fig.legend(*axs[1].get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper center", ncol=4,
               handlelength=2.6, columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig_budget.pdf", metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                                                 "Creator": None})
    plt.close(fig)

    # ---- Table: other detectors and settings (SMAP and MSL are in Table II)
    spl = t["splits"]
    rows, all_neg, seeds = [], True, {}
    for name, folder, m, win, block, in_table in CONFIGS:
        dd = e4(folder)
        per_block = block - win + 1
        sp = spl[spl.folder == folder]
        assert (sp.n_cal % per_block == 0).all() and (sp.n_test_normal % per_block == 0).all(), folder
        ents = dd.run.str.rsplit("_seed", n=1).str[0].nunique()
        seeds[folder] = dd.run.nunique() // ents
        assert seeds[folder] * ents == dd.run.nunique()
        b1 = [stat(dd, v, "B1") for v in V3]
        cc = [x for x in (stat(dd, v, "CODA", m=m) for v in V3) if x is not None]
        every = [x for x in (stat(dd, v, "CODA", m=m) for v in ALL7) if x is not None]
        all_neg &= max(x[0] for x in every) < 0
        if in_table:
            rows.append(f"{name} & {seeds[folder]} & " + " & ".join("--" if x is None else f"${x[0]:+.1f}$" for x in b1)
                        + f" & ${max(x[0] for x in cc):+.1f}$ ({max(x[1] for x in cc):.0f})" + r"\\")
    assert all_neg                                            # "below zero in every configuration and back end"
    write("tab_ablate.tex", table(
        rf"Other detectors, SMD, block split, $\alpha={ALPHA}$, $m={M_MAIN}$ in-domain probes. "
        r"B1: mean excess in pp. CODA: largest mean excess over the back ends shown "
        r"(largest share of draws above $\delta$, \%).",
        "tab:ablate", "@{}lrrrrr@{}",
        [r" & & \multicolumn{3}{c}{B1} & CODA\\ \cmidrule(lr){3-5}",
         r"Configuration & Seeds & INT8 & W4A8 & ESP-DL & worst\\"], rows, size=r"\scriptsize", colsep="4pt"))
    nasa = [stat(e4(f), v, "CODA", m=M_NASA) for f in ("scores_smap_blocks_tel", "scores_msl_blocks_tel") for v in ALL7]
    N.f("NasaCodaMax", max(x[0] for x in nasa))
    N.f("NasaCodaViolMax", max(x[1] for x in nasa), 0)
    N.i("Configs", len(CONFIGS))
    N.i("SeedsMain", seeds["scores_blocks"])
    N.i("SeedsGru", seeds["scores_blocks_gru"])
    N.i("SeedsLstm", seeds["scores_blocks_lstm"])
    assert {seeds[f] for f in ("scores_blocks_w32", "scores_blocks_w128", "scores_blocks_width16",
                               "scores_blocks_width64")} == {seeds["scores_blocks_lstm"]}
    assert seeds["scores_smap_blocks_tel"] == seeds["scores_msl_blocks_tel"] == seeds["scores_blocks_dense"] == 5
    lstm, gru = e4("scores_blocks_lstm"), e4("scores_blocks_gru")
    N.f("LstmInt", stat(lstm, "int8-pc", "B1")[0])
    N.f("LstmIntViol", stat(lstm, "int8-pc", "B1")[1], 0)
    N.f("LstmIntMed", 100 * rows_of(lstm, "int8-pc", "B1").excess.median())
    N.i("LstmRuns", lstm.run.nunique())
    N.f("GruInt", stat(gru, "int8-pc", "B1")[0])
    N.f("GruIntViol", stat(gru, "int8-pc", "B1")[1], 0)
    smd_cfg = [f for _, f, *_ in CONFIGS if f.startswith("scores_blocks")]
    four = [stat(e4(f), "w4a8", "B1")[0] for f in smd_cfg]
    N.f("AblFourMin", min(four), 0)
    N.f("AblFourMax", max(four), 0)
    shape = [stat(e4(f), "w4a8", "B1")[0] for _, f, *_, it in CONFIGS if not it and f in smd_cfg]   # not in the table
    N.f("AblShapeFourMin", min(shape), 0)
    N.f("AblShapeFourMax", max(shape), 0)
    N.i("AblShapeSeeds", seeds["scores_blocks_w32"])
    # split sizes
    per_block = {f: blk - win + 1 for _, f, _, win, blk, _ in CONFIGS}      # windows per block (stride 1)
    wpb = per_block["scores_blocks"]
    assert wpb == per_block["scores_smap_blocks_tel"] == per_block["scores_msl_blocks_tel"]
    sm = spl[spl.folder == "scores_blocks"]
    N.i("CalMin", sm.n_cal.min()), N.i("CalMax", sm.n_cal.max())
    N.i("CalBlocksMin", sm.n_cal.min() // wpb), N.i("CalBlocksMax", sm.n_cal.max() // wpb)
    N.i("TestBlocksMin", sm.n_test_normal.min() // wpb), N.i("TestBlocksMax", sm.n_test_normal.max() // wpb)
    na = spl[spl.folder.isin(["scores_smap_blocks_tel", "scores_msl_blocks_tel"])]
    N.i("NasaCalMin", na.n_cal.min()), N.i("NasaCalMax", na.n_cal.max())
    N.i("NasaBlocksMin", na.n_cal.min() // wpb), N.i("NasaBlocksMax", na.n_cal.max() // wpb)
    N.i("NasaM", M_NASA)
    N.i("NasaHostMin", na.n_cal.min() - M_NASA)
    N.i("MMain", M_MAIN)
    mod = t["models"].set_index("config")
    N.i("ParamsConv", mod.n_params["conv (default)"])
    N.i("ParamsDense", mod.n_params["dense"])
    N.f("ModelKb", mod.kb["conv (default)"], 0)

    # ---- Table: hardware targets (emulated; the Pico row fills in when results/boards/pico2*_*.json exist)
    flash = flash_sizes()
    boards = t["boards"]

    def target(name, emulated=True):
        return [j for j in boards if j["target"] == name and j["emulated"] == emulated]

    hw_rows = []
    for prefix, label, key, tag in [
            ("qemu-cortex-m33", "Cortex-M33 (QEMU), CMSIS-NN", "n_bit_identical_to_host_tflite", "Arm"),
            ("qemu-esp32s3", "ESP32-S3 (QEMU), ESP-NN", "n_bit_identical_to_host_tflite", "Esp"),
            ("qemu-esp32s3-espdl", "ESP32-S3 (QEMU), ESP-DL", "n_bit_identical_to_simulator_b1", "EspDl")]:
        js = target(prefix)
        same, tot = sum(j[key] for j in js), sum(j["m"] for j in js)
        instr = float(np.median([j["cycles_invoke_p50"] for j in js]))
        hw_rows.append(f"{label} & {same}/{tot} & {flash[prefix] / 1024:.0f} & "
                       f"{max(j['arena_used_bytes'] for j in js) / 1024:.1f} & {instr / 1e6:.2f} & --\\\\")
        assert same == tot                                    # "all ... scores equal ... bit for bit"
        if tag != "Esp":
            N.i(f"Hw{tag}Same", same)
        else:
            assert N.d["HwArmSame"] == str(same)              # one number is quoted for both TFLM targets
    tfl = target("qemu-cortex-m33")
    N.i("HwProbes", tfl[0]["m"])
    N.i("HwMachines", len({j["machine"] for j in tfl}))
    N.i("HwVariants", len({j["variant"] for j in tfl}))
    N.i("Channels", tfl[0]["n_feat"])
    N.i("WindowLen", tfl[0]["win_len"])
    arena = [j["arena_used_bytes"] / 1024 for j in target("qemu-cortex-m33") + target("qemu-esp32s3")]
    N.f("ArenaMin", min(arena), 0), N.f("ArenaMax", max(arena), 0)
    esp = {j["machine"]: j for j in target("qemu-esp32s3-espdl")}
    ratio = [esp[j["machine"]]["shift_mean"] / j["shift_mean"] for j in tfl if j["variant"] == "int8-pc"]
    N.f("ShiftRatioMin", min(ratio), 0), N.f("ShiftRatioMax", max(ratio), 0)
    mant, expo = f"{max(j['max_abs_diff_vs_simulator'] for j in esp.values()):.0e}".split("e")
    N.put("EspdlBatchDiff", rf"\ensuremath{{{mant}\times10^{{{int(expo)}}}}}")
    N.i("PicoObjects", PICO_OBJECTS)
    assert PICO_OBJECTS_SAME == PICO_OBJECTS
    pico = [j for j in boards if j["target"].startswith("pico2") and not j["emulated"]]
    if pico:                                                  # real board: latency in ms, real cycle counts
        same, tot = sum(j["n_bit_identical_to_host_tflite"] for j in pico), sum(j["m"] for j in pico)
        ms = float(np.median([j["ms_invoke_median"] for j in pico]))
        arena_p = max(j["arena_used_bytes"] for j in pico) / 1024
        hw_rows.append(f"Pico~2~W (real), CMSIS-NN & {same}/{tot} & {flash['pico2'] / 1024:.0f} & "
                       f"{arena_p:.1f} & -- & {ms:.1f}\\\\")
        N.i("PicoSame", same), N.i("PicoTotal", tot)
        assert same == tot                                    # "all ... probe scores equal those of the host"
        N.f("PicoMs", ms), N.f("PicoArena", arena_p), N.f("PicoFlash", flash["pico2"] / 1024, 0)
        N.f("PicoMhz", pico[0]["cpu_hz"] / 1e6, 0)
        N.f("PicoProbeSeconds", float(np.median([j["seconds"] for j in pico])), 0)   # one probe set over serial
        emu = [j for j in pico if "n_identical_to_qemu_m33" in j]
        if emu:
            N.i("PicoEmuSame", sum(j["n_identical_to_qemu_m33"] for j in emu))
            N.i("PicoEmuTotal", sum(j["m_vs_qemu_m33"] for j in emu))
            N.f("PicoCyclesPerInstr", float(np.median([j["cycles_invoke_p50"] / j["qemu_m33_instr_p50"] for j in emu])), 2)
    else:
        hw_rows.append(r"Pico~2~W (real), CMSIS-NN & \tbd & \tbd & \tbd & -- & \tbd\\")
    # real ESP32-S3-DevKitC-1 (firmware/run_esp32s3_real.sh): the QEMU firmware plus one uart_set_pin call
    ms_real = {}
    for prefix, label, key, tag in [
            ("esp32s3", "ESP32-S3 (real), ESP-NN", "n_bit_identical_to_host_tflite", "EspReal"),
            ("esp32s3-espdl", "ESP32-S3 (real), ESP-DL", "n_bit_identical_to_simulator_b1", "EspDlReal")]:
        js = target(prefix, emulated=False)
        if not js:
            hw_rows.append(rf"{label} & \tbd & \tbd & \tbd & -- & \tbd\\")
            continue
        same, tot = sum(j[key] for j in js), sum(j["m"] for j in js)
        ms = float(np.median([j["ms_invoke_median"] for j in js]))
        mem = max(j["arena_used_bytes"] for j in js) / 1024
        kib = flash[prefix] / 1024
        hw_rows.append(f"{label} & {same}/{tot} & {kib:.0f} & {mem:.1f} & -- & {ms:.1f}\\\\")
        ms_real[tag] = ms
        N.i(f"{tag}Same", same), N.i(f"{tag}Total", tot)
        N.f(f"{tag}Ms", ms), N.f(f"{tag}Mem", mem), N.f(f"{tag}Flash", kib, 0)
        emu = [j for j in js if "n_identical_to_qemu" in j]
        if emu:
            N.i(f"{tag}EmuSame", sum(j["n_identical_to_qemu"] for j in emu))
            N.i(f"{tag}EmuTotal", sum(j["m_vs_qemu"] for j in emu))
            N.f(f"{tag}CyclesPerInstr", float(np.median([j["cycles_invoke_p50"] / j["qemu_instr_p50"] for j in emu])), 2)
    esp_real = target("esp32s3", emulated=False)
    dl_real = {j["machine"]: j for j in target("esp32s3-espdl", emulated=False)}
    if esp_real:
        N.f("EspRealMhz", esp_real[0]["cpu_hz"] / 1e6, 0)
        N.f("EspRealProbeSeconds", float(np.median([j["seconds"] for j in esp_real])), 0)
    if dl_real:
        N.i("EspDlRealBatchSame", sum(j["n_bit_identical_to_simulator"] for j in dl_real.values()))
        mant, expo = f"{max(j['max_abs_diff_vs_simulator'] for j in dl_real.values()):.0e}".split("e")
        N.put("EspDlRealBatchDiff", rf"\ensuremath{{{mant}\times10^{{{int(expo)}}}}}")
        clock = [j["clock_check_hz"] for j in dl_real.values() if "clock_check_hz" in j]
        if clock:
            N.f("EspRealClockMhz", float(np.median(clock)) / 1e6, 1)
    if esp_real and dl_real:
        ratio = [dl_real[j["machine"]]["shift_mean"] / j["shift_mean"] for j in esp_real
                 if j["variant"] == "int8-pc" and j["machine"] in dl_real]
        N.f("RealShiftRatioMin", min(ratio), 0), N.f("RealShiftRatioMax", max(ratio), 0)
        N.f("EspDlRealSpeedup", ms_real["EspReal"] / ms_real["EspDlReal"], 0)
    write("tab_hw.tex", table(
        r"Hardware targets (CMSIS-NN and ESP-NN: kernels of TFLM). Identical: probe scores equal to the host "
        r"reference bit for bit. Flash and Mem.\ in KiB (flash with ESP-IDF on the ESP32-S3; Mem.: TFLM tensor arena, "
        r"or heap used by ESP-DL). Instr.: millions of instructions per inference under emulation (not latency). "
        r"Lat.: measured latency in ms.",
        "tab:hw", "@{}lrrrrr@{}", [r"Target & Identical & Flash & Mem. & Instr. & Lat.\\"], hw_rows,
        colsep="3pt"))

    # ---- related work: slack of the KS variant of conformal calibration transfer (two DKW terms)
    N.f("DoulaEta", DOULA_ETA, 2)
    N.f("DoulaSlack", 2 * math.sqrt(math.log(4 / DOULA_ETA) / (2 * M_MAIN)), 2)

    write("numbers.tex", N.lines())
    for k, v in N.d.items():
        print(f"{k:18s} {v}")
    return N


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", action="store_true", help="write the compact inputs to reports/final/data/")
    ap.add_argument("--from-data", action="store_true", help="use reports/final/data/ even if results/ exists")
    ap.add_argument("--unused", action="store_true", help="list macros that paper.tex does not use")
    a = ap.parse_args()
    from_raw = a.export or (not a.from_data and (RES / "e4_scores_blocks.csv").exists())
    if from_raw:
        raw = extract()
        if a.export:
            export(raw)
        tables = roundtrip(raw)
        print("inputs: results/")
    else:
        tables = load()
        print(f"inputs: {DATA.relative_to(ROOT)}/")
    N = build(tables)
    import make_hero                                          # page-1 figure and its macros (gen/hero_numbers.tex)
    make_hero.run(export=a.export, from_data=not from_raw)
    if a.unused:
        tex = (OUT.parent / "paper.tex").read_text() + "".join(p.read_text() for p in OUT.glob("tab_*.tex"))
        print("unused macros:", [k for k in N.d if not re.search(rf"\\n{k}(?![A-Za-z])", tex)])


if __name__ == "__main__":
    main()
