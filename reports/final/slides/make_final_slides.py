"""Final presentation (Thu Dec 10, 2026): 14 slides, ~15 minutes, click-by-click build-up animations.

Usage:
  .venv/bin/python reports/final/slides/make_final_slides.py            # CODA_final.pptx
  .venv/bin/python reports/final/slides/make_final_slides.py --static   # CODA_final_static.pptx: final state of
                                                                         # every slide, no animations (PNG check)
Writes reports/final/slides/CODA_final.pptx and the figures it uses (reports/final/slides/figures/).

Numbers: every number on a slide comes from reports/final/gen/ (numbers.tex and the generated tables), written by
experiments/make_final.py. Exceptions: the example histogram of slide 3 and its false-alarm rate are computed from
one score file (results/scores_blocks/machine-3-11_seed0.npz); the scale example (97 kg, +5 kg, 106 kg) is an
illustration. Real Pico 2 W: read from the \\nPico... macros; if the macros are missing but
results/boards/pico2*_*.json exist, they are read directly (marked "provisional"); otherwise the slide says "pending".

Visual identity: the factory weighing scale (tau = alarm line, the chip's error = shift, q = how far the line moves),
chips drawn as pinned squares, the computer as a laptop, probes as small windows with sensor squiggles.
Colors: orange = the chip / the copied threshold (problem), blue = CODA, aqua = CODA-J, gray = computer/reference.

Section timing (15:00): Intro 0:45 (5%), Problem 3:00 (20%), Approach 7:30 (50%), Evaluation 3:00 (20%),
Conclusion 0:45 (5%). Optional slides (drop to reach 10): 2, 7, 8, 10 (each slide's notes say what to say instead).
"""
import importlib.util
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GEN = ROOT / "reports" / "final" / "gen"
sys.path.insert(0, str(ROOT / "src"))
from coda import conformal as cf  # noqa: E402

# ---- palette: blue/orange/aqua = first three slots of the validated categorical palette; neutrals for the rest
INK = RGBColor(0x14, 0x1B, 0x2D)
INK2 = RGBColor(0x52, 0x51, 0x4E)
MUTED = RGBColor(0x8A, 0x89, 0x86)
LINE = RGBColor(0xD6, 0xD5, 0xD0)
BLUE = RGBColor(0x2A, 0x78, 0xD6)       # CODA
ORANGE = RGBColor(0xEB, 0x68, 0x34)     # the chip / copied threshold
AQUA = RGBColor(0x1B, 0xAF, 0x7A)       # CODA-J
TINT_BLUE = RGBColor(0xE6, 0xEF, 0xFB)
TINT_ORANGE = RGBColor(0xFD, 0xEB, 0xE3)
TINT_AQUA = RGBColor(0xE3, 0xF5, 0xEE)
PANEL = RGBColor(0xF1, 0xF1, 0xEE)
BG = RGBColor(0xFC, 0xFC, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SILVER = RGBColor(0xC9, 0xCC, 0xD2)
CHIPGRAY = RGBColor(0x3A, 0x42, 0x56)
FONT = "Calibri"
HEX = {"ink": "#141b2d", "ink2": "#52514e", "muted": "#8a8986", "blue": "#2a78d6", "orange": "#eb6834",
       "aqua": "#1baf7a", "gray": "#a8a7a3", "grid": "#e4e4e1", "bg": "#fcfcfb", "tint": "#eef3fb"}
TOTAL = 14
EXAMPLE = "machine-3-11"
FOOTER = "CODA · Abdelaziz Saud · Final presentation, Dec 10, 2026"
SECTIONS = ["Intro", "Problem", "Approach", "Evaluation", "Conclusion"]

plt.rcParams.update({"font.family": ["Helvetica", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": HEX["muted"],
                     "axes.labelcolor": HEX["ink2"], "xtick.color": HEX["ink2"], "ytick.color": HEX["ink2"],
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": HEX["bg"],
                     "axes.facecolor": HEX["bg"], "savefig.facecolor": HEX["bg"], "axes.labelsize": 15,
                     "xtick.labelsize": 14, "ytick.labelsize": 14})


# ------------------------------------------------------------------ numbers from the paper
class Macros:
    """\\n<Name> macros of reports/final/gen/numbers.tex, as display strings and floats."""

    SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

    def __init__(self, path):
        txt = path.read_text()
        self.raw = {}
        for m in re.finditer(r"\\newcommand\{\\n(\w+)\}\{", txt):
            j, depth = m.end(), 1
            while depth:
                depth += {"{": 1, "}": -1}.get(txt[j], 0)
                j += 1
            self.raw[m.group(1)] = txt[m.end():j - 1]

    def __contains__(self, k):
        return k in self.raw

    def s(self, k):
        """Display string: \\ensuremath removed, minus signs typographic."""
        v = self.raw[k]
        if v.startswith("\\ensuremath{") and v.endswith("}"):
            v = v[len("\\ensuremath{"):-1]
        v = v.replace("\\,", " ").replace("{,}", ",")
        v = re.sub(r"\\times10\^\{(-?\d+)\}", lambda m: "×10" + m.group(1).translate(self.SUP), v)
        return v.replace("-", "−")

    def f(self, k):
        return float(re.sub(r"[^\d.+-]", "", self.raw[k].replace("{,}", "")))

    def ci(self, k):
        return re.sub(r"\[(.*), (.*)\]", r"\1 to \2", self.s(k)).replace("  ", " ")


N = Macros(GEN / "numbers.tex")


def table_rows(name):
    """Body rows of a generated table (lines with '&' that end in '\\\\', header lines skipped)."""
    rows = []
    for line in (GEN / name).read_text().splitlines():
        line = line.strip()
        if "&" not in line or not line.endswith("\\\\"):
            continue
        if line.startswith(("Back end", "Configuration", "Target")) or "multicolumn" in line:
            continue
        if name != "tab_hw.tex" and "$" not in line:            # header rows of the result tables
            continue
        rows.append([c.strip() for c in line[:-2].split("&")])
    return rows


CELL = re.compile(r"\$([+-]?[\d.]+)\$\s*\((\d+)\)\s*([\d.]+)?")


def cell(c):
    m = CELL.search(c)
    return float(m.group(1)), float(m.group(2)), (float(m.group(3)) if m.group(3) else None)


def main_table():
    cols = ["B1", "B2", "B2m", "MeanShift", "Affine", "CODA", "CODA-J", "CODA-conv"]
    return {r[0]: {c: cell(v) for c, v in zip(cols, r[1:])} for r in table_rows("tab_main.tex")}


def drift_table():
    cols = ["B1", "B2m", "Affine", "CODA", "CODA-J"]
    return {r[0]: {c: cell(v) for c, v in zip(cols, r[1:])} for r in table_rows("tab_drift.tex")}


def probes_table():
    cols = ["CODA", "CODA-conv", "MeanShift", "Affine"]
    out, group = {}, None
    for r in table_rows("tab_probes.tex"):
        group = r[0] or group
        out[(group, r[1])] = {c: cell(v) for c, v in zip(cols, r[2:])}
    return out


def hw_table():
    return {r[0]: r[1:] for r in table_rows("tab_hw.tex")}


# ------------------------------------------------------------------ real Pico 2 W
PICO_KEYS = ["PicoSame", "PicoTotal", "PicoMs", "PicoArena", "PicoFlash", "PicoMhz", "PicoProbeSeconds",
             "PicoEmuSame", "PicoEmuTotal", "PicoCyclesPerInstr"]


def pico_numbers():
    """(dict of display strings, source). Source: 'paper' (macros), 'provisional' (raw JSON) or 'pending'."""
    if "PicoSame" in N:
        return {k: N.s(k) for k in PICO_KEYS if k in N}, "paper"
    bdir = ROOT / "results" / "boards"
    paths = sorted(bdir.glob("pico2*.json"))
    if not paths:
        return None, "pending"
    spec = importlib.util.spec_from_file_location("make_final", ROOT / "experiments" / "make_final.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    js = [j for j in (mf._board_summary(p, bdir) for p in paths) if not j["emulated"]]   # same reduction as the paper
    if not js:
        return None, "pending"
    d = {"PicoSame": str(sum(j["n_bit_identical_to_host_tflite"] for j in js)),
         "PicoTotal": str(sum(j["m"] for j in js)),
         "PicoMs": f"{np.median([j['ms_invoke_median'] for j in js]):.1f}",
         "PicoArena": f"{max(j['arena_used_bytes'] for j in js) / 1024:.1f}",
         "PicoMhz": f"{js[0]['cpu_hz'] / 1e6:.0f}",
         "PicoProbeSeconds": f"{np.median([j['seconds'] for j in js]):.0f}"}
    try:
        d["PicoFlash"] = f"{mf.flash_sizes()['pico2'] / 1024:.0f}"
    except SystemExit:
        pass
    emu = [j for j in js if "n_identical_to_qemu_m33" in j]
    if emu:
        d["PicoEmuSame"] = str(sum(j["n_identical_to_qemu_m33"] for j in emu))
        d["PicoEmuTotal"] = str(sum(j["m_vs_qemu_m33"] for j in emu))
    return d, "provisional"


# ------------------------------------------------------------------ figures (sized to their slide width: 1 pt = 1 pt)
def example_scores():
    z = np.load(ROOT / "results" / "scores_blocks" / f"{EXAMPLE}_seed0.npz")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(z["fp32/cal"]), 500, replace=False)
    tau = cf.threshold(np.delete(z["fp32/cal"], idx), 0.05)
    return z, tau


def fig_shift(path):
    z, tau = example_scores()
    host, dev = z["fp32/test_normal"] * 1e3, z["w4a8/test_normal"] * 1e3
    bins = np.linspace(0, np.quantile(dev, 0.995) * 1.15, 55)
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    ax.hist(host, bins, color=HEX["gray"], alpha=0.85)
    ax.hist(dev, bins, color=HEX["orange"], alpha=0.85)
    ax.axvline(tau * 1e3, color=HEX["ink"], ls="--", lw=2)
    top = ax.get_ylim()[1]
    ax.text(tau * 1e3, top * 0.98, " copied τ", color=HEX["ink"], va="top", fontsize=15, fontweight="bold")
    hc, dc = np.median(host), np.median(dev)
    ax.text(np.quantile(host, 0.01), top * 0.70, "computer\nmodel ", color=HEX["ink2"], ha="right", fontsize=15,
            fontweight="bold")
    ax.text(dc, top * 0.70, "chip model\n(4-bit)", color=HEX["orange"], ha="center", fontsize=15, fontweight="bold")
    ax.set_xlabel("anomaly score of a normal window (×10⁻³)")
    ax.set_ylabel("number of windows")
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return dict(host_far=cf.far(z["fp32/test_normal"], tau), b1_far=cf.far(z["w4a8/test_normal"], tau))


def fig_when(path):
    rows = [("8-bit · conv model · servers", "Bint"),
            ("8-bit · conv model · satellite", "Bsmap"),
            ("Espressif tool · conv · servers", "Bespdl"),
            ("8-bit · LSTM model · servers", "LstmInt"),
            ("4-bit · conv model · servers", "Bfourbit")]
    labels, vals = [r[0] for r in rows][::-1], [N.f(r[1]) for r in rows][::-1]
    colors = [HEX["orange"]] * (len(rows) - 1) + [HEX["gray"]]
    xmax = 14
    y = np.arange(len(vals))
    fig, ax = plt.subplots(figsize=(7.5, 3.95))
    ax.barh(y, np.minimum(vals, xmax), 0.6, color=colors, zorder=3)
    ax.axvline(1, color=HEX["ink"], ls="--", lw=1.8, zorder=4)
    ax.text(1.2, len(vals) - 0.5, "1-point allowance δ", fontsize=14, color=HEX["ink"], va="center")
    for i, v in enumerate(vals):
        if v > xmax:
            ax.text(xmax - 0.25, y[i], f"+{v:.1f} →", ha="right", va="center", color="white", fontsize=15,
                    fontweight="bold", zorder=5)
        else:
            ax.text(max(v, 1) + 0.25, y[i], f"+{v:.1f}" + ("  fine" if i == len(vals) - 1 else ""), va="center",
                    fontsize=15, color=HEX["ink"], fontweight="bold")
    ax.set_yticks(y, labels, fontsize=14)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(vals) - 0.15)
    ax.set_xlabel("extra false alarms after copying τ (points)")
    ax.grid(axis="x", color=HEX["grid"], zorder=0)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_probes(path):
    t = probes_table()
    srcs = [("in-domain", "real windows"), ("VAR(1)", "fake: VAR(1)"), ("AR(1)", "fake: crude"),
            ("other machine", "another machine")]
    coda = [t[("W4A8", s)]["CODA"][0] for s, _ in srcs][::-1]
    aff = [t[("W4A8", s)]["Affine"][0] for s, _ in srcs][::-1]
    labels = [lab for _, lab in srcs][::-1]
    y = np.arange(len(srcs))
    xmin, xmax = -5, 14
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axvspan(xmin, 1, color=HEX["tint"], zorder=0)
    ya, yc = y + h / 2 + 0.02, y - h / 2 - 0.02
    ax.barh(ya, np.minimum(aff, xmax), h, color=HEX["gray"], zorder=3)
    ax.barh(yc, np.minimum(coda, xmax), h, color=HEX["blue"], zorder=3)
    for yy, vals in ((ya, aff), (yc, coda)):
        for i, v in enumerate(vals):
            if v > xmax:
                ax.text(xmax - 0.25, yy[i], f"+{v:.1f} →", ha="right", va="center", color="white", fontsize=14,
                        fontweight="bold", zorder=5)
            elif v > 1:
                ax.text(v + 0.25, yy[i], f"+{v:.1f}", va="center", fontsize=14, color=HEX["ink"])
    top = len(srcs) - 1                                         # direct labels on the top pair of bars
    ax.text(xmax - 0.2, yc[top], "■ CODA", ha="right", va="center", fontsize=14, color=HEX["blue"],
            fontweight="bold")
    ax.text(xmax - 0.2, ya[top], "■ realignment", ha="right", va="center", fontsize=14,
            color=HEX["muted"], fontweight="bold")
    ax.axvline(0, color=HEX["ink2"], lw=1, zorder=4)
    ax.axvline(1, color=HEX["ink"], ls="--", lw=1.8, zorder=4)
    ax.text(1.25, -0.8, "1-point limit δ", fontsize=14, color=HEX["ink"], va="center")
    ax.text(xmin + 0.2, -0.8, "safe", fontsize=14, color=HEX["blue"], va="center", fontweight="bold")
    ax.set_yticks(y, labels, fontsize=14)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-1.1, len(srcs) - 0.45)
    ax.set_xlabel("extra false alarms at 4-bit (points)")
    ax.grid(axis="x", color=HEX["grid"], zorder=0)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return t


BACKENDS = [("TFLite INT8 per-channel", "8-bit"), ("TFLite W4A8", "4-bit"), ("ESP-DL ESP32-S3", "Espressif\nESP-DL")]


def grouped(ax, groups, series, ymax, width=0.2):
    """Vertical grouped bars; values above ymax are cut and labelled."""
    x = np.arange(len(groups))
    k = len(series)
    for i, (name, color, vals) in enumerate(series):
        xs = x + (i - (k - 1) / 2) * (width + 0.02)
        ax.bar(xs, np.minimum(vals, ymax), width, color=color, label=name, zorder=3)
        for xx, v in zip(xs, vals):
            if v > ymax:
                ax.text(xx, ymax - 0.3, f"+{v:.0f}\n↑", ha="center", va="top", color="white", fontsize=13,
                        fontweight="bold", zorder=5)
    ax.set_xticks(x, groups, fontsize=15)
    ax.tick_params(axis="x", length=0)
    return x


def fig_main(path):
    t = main_table()
    b = [t[k] for k, _ in BACKENDS]
    groups = [lab for _, lab in BACKENDS]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 3.95), gridspec_kw={"width_ratios": [1.3, 1]})
    ymax = 8
    a1.axhspan(-5, 1, color=HEX["tint"], zorder=0)
    grouped(a1, groups, [("copy τ (B1)", HEX["orange"], [r["B1"][0] for r in b]),
                         ("recalibrate on all data (B2)", HEX["gray"], [r["B2"][0] for r in b]),
                         ("CODA-J", HEX["aqua"], [r["CODA-J"][0] for r in b]),
                         ("CODA", HEX["blue"], [r["CODA"][0] for r in b])], ymax)
    a1.axhline(0, color=HEX["ink2"], lw=1, zorder=4)
    a1.axhline(1, color=HEX["ink"], ls="--", lw=1.8, zorder=4)
    a1.text(2.5, 1.3, "limit δ", fontsize=14, ha="right", color=HEX["ink"])
    a1.text(2.5, -3.6, "safe", fontsize=14, ha="right", color=HEX["blue"], fontweight="bold")
    a1.set_ylim(-4, ymax)
    a1.set_ylabel("extra false alarms (points)")
    a1.grid(axis="y", color=HEX["grid"], zorder=0)
    x = np.arange(3)
    for i, (color, key) in enumerate([(HEX["gray"], "B2"), (HEX["aqua"], "CODA-J"), (HEX["blue"], "CODA")]):
        a2.plot(x + (i - 1) * 0.22, [r[key][2] for r in b], "o", ms=13, color=color, zorder=3)
    a2.set_xticks(x, groups, fontsize=15)
    a2.tick_params(axis="x", length=0)
    a2.set_xlim(-0.5, 2.5)
    a2.set_ylim(0.55, 0.78)
    a2.set_ylabel("share of anomalies caught")
    a2.grid(axis="y", color=HEX["grid"], zorder=0)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=15, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return t


def fig_drift(path):
    t = drift_table()
    rows = ["TFLite INT8", "TFLite W4A8", "ESP-DL S3"]
    groups = ["8-bit", "4-bit", "Espressif\nESP-DL"]
    fig, ax = plt.subplots(figsize=(7.3, 4.3))
    ymax = 12
    ax.axhspan(-16, 1, color=HEX["tint"], zorder=0)
    grouped(ax, groups, [("copy τ (B1)", HEX["orange"], [t[r]["B1"][0] for r in rows]),
                         ("recalibrate on 500 probes (B2m)", HEX["gray"], [t[r]["B2m"][0] for r in rows]),
                         ("CODA-J", HEX["aqua"], [t[r]["CODA-J"][0] for r in rows]),
                         ("CODA", HEX["blue"], [t[r]["CODA"][0] for r in rows])], ymax)
    ax.axhline(0, color=HEX["ink2"], lw=1, zorder=4)
    ax.axhline(1, color=HEX["ink"], ls="--", lw=1.8, zorder=4)
    ax.text(2.5, 1.5, "limit δ", fontsize=14, ha="right", color=HEX["ink"])
    ax.set_ylim(-16, ymax)
    ax.set_ylabel("extra false alarms (points)")
    ax.grid(axis="y", color=HEX["grid"], zorder=0)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return t


# ------------------------------------------------------------------ pptx: text and shapes
def _runs(p, line, size, bold, color, italic):
    runs = line if isinstance(line, list) else [(line, {})]
    for chunk in runs:
        if isinstance(chunk, str):
            chunk = (chunk, {})
        r = p.add_run()
        r.text = chunk[0]
        f = r.font
        f.name = FONT
        f.size = Pt(chunk[1].get("size", size))
        f.bold = chunk[1].get("bold", bold)
        f.italic = chunk[1].get("italic", italic)
        f.color.rgb = chunk[1].get("color", color)


def text(slide, x, y, w, h, s, size=20, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         italic=False, space=6, shapes=None):
    tb = (shapes or slide.shapes).add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, line in enumerate(s if isinstance(s, list) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _runs(p, line, size, bold, color, italic)
        p.space_after = Pt(space)
    return tb


def shape(shapes, kind, x, y, w, h, fill=None, line=None, lw=1.5, adj=None, dash=False, rot=0):
    sh = shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(lw)
        if dash:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    sh.shadow.inherit = False
    eff = sh._element.find(".//" + qn("a:effectRef"))
    if eff is not None:
        eff.set("idx", "0")
    if adj is not None:
        sh.adjustments[0] = adj
    if rot:
        sh.rotation = rot
    return sh


def fill_text(sh, lines, size=18, color=INK, bold=False, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
              sub_size=None, sub_color=INK2, space=2, margin=0.08):
    """Write lines into a shape; the first line is the head (bold), the rest smaller."""
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if i == 0:
            _runs(p, line, size, bold, color, False)
        else:
            _runs(p, line, sub_size or size - 3, False, sub_color, False)
    return sh


def box(slide, x, y, w, h, lines, fill=PANEL, color=INK, size=20, bold=True, line=None, dash=False, sub_size=None,
        sub_color=INK2, kind=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.12, align=PP_ALIGN.CENTER, shapes=None):
    sh = shape(shapes or slide.shapes, kind, x, y, w, h, fill=fill, line=line, dash=dash,
               adj=adj if kind == MSO_SHAPE.ROUNDED_RECTANGLE else None)
    return fill_text(sh, lines, size=size, color=color, bold=bold, sub_size=sub_size, sub_color=sub_color,
                     align=align)


def arrow(slide, x, y, w=0.5, h=0.34, color=MUTED, down=False, shapes=None):
    return shape(shapes or slide.shapes, MSO_SHAPE.DOWN_ARROW if down else MSO_SHAPE.RIGHT_ARROW, x, y, w, h, fill=color)


def pill(slide, x, y, w, h, s, fill, color=WHITE, size=18, bold=True, shapes=None):
    return box(slide, x, y, w, h, s, fill=fill, color=color, size=size, bold=bold, adj=0.5, shapes=shapes)


def badge(slide, x, y, d, ch, fill):
    sh = shape(slide.shapes, MSO_SHAPE.OVAL, x, y, d, d, fill=fill)
    return fill_text(sh, ch, size=int(d * 40), color=WHITE, bold=True, margin=0)


# ------------------------------------------------------------------ pptx: icons (group shapes, one animation each)
def chip_icon(slide, x, y, s, label="", fill=INK, size=16, pins=4):
    g = slide.shapes.add_group_shape()
    p = s * 0.13
    pw = (s - 2 * p) / pins * 0.42
    body = s - 2 * p
    for i in range(pins):
        c = x + p + (i + 0.5) * body / pins - pw / 2
        r = y + p + (i + 0.5) * body / pins - pw / 2
        for (px, py, w_, h_) in ((c, y, pw, p), (c, y + s - p, pw, p), (x, r, p, pw), (x + s - p, r, p, pw)):
            shape(g.shapes, MSO_SHAPE.RECTANGLE, px, py, w_, h_, fill=MUTED)
    b = shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x + p, y + p, body, body, fill=fill, adj=0.1)
    if label:
        fill_text(b, label, size=size, color=WHITE, bold=True, margin=0.02)
    return g


def laptop_icon(slide, x, y, w, label="", size=28, color=INK):
    g = slide.shapes.add_group_shape()
    scr = shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x + 0.09 * w, y, 0.82 * w, 0.56 * w, fill=WHITE, line=INK2,
                lw=2.5, adj=0.06)
    shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, y + 0.58 * w, w, 0.07 * w, fill=INK2, adj=0.5)
    if label:
        fill_text(scr, label, size=size, color=color, bold=True, margin=0.02)
    return g


def server_icon(slide, x, y, w):
    g = slide.shapes.add_group_shape()
    h = 0.27 * w
    for i in range(3):
        yy = y + i * (h + 0.05 * w)
        shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, yy, w, h, fill=INK2, adj=0.2)
        for j, c in enumerate((BLUE, WHITE)):
            d = 0.075 * w
            shape(g.shapes, MSO_SHAPE.OVAL, x + w - (j + 1) * 1.7 * d - 0.04 * w, yy + h / 2 - d / 2, d, d, fill=c)
        shape(g.shapes, MSO_SHAPE.RECTANGLE, x + 0.08 * w, yy + h / 2 - 0.02 * w, 0.4 * w, 0.04 * w, fill=MUTED)
    return g


def squiggle(shapes, x, y, w, h, seed, color, lw=1.75):
    rng = np.random.default_rng(seed)
    n = 14
    v = np.cumsum(rng.normal(0, 1, n))
    v = (v - v.min()) / (np.ptp(v) + 1e-9)
    pts = [(Inches(x + w * i / (n - 1)), Inches(y + h * (1 - v[i]))) for i in range(n)]
    fb = shapes.build_freeform(pts[0][0], pts[0][1], scale=1.0)
    fb.add_line_segments(pts[1:], close=False)
    sh = fb.convert_to_shape()
    sh.fill.background()
    sh.line.color.rgb = color
    sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    eff = sh._element.find(".//" + qn("a:effectRef"))
    if eff is not None:
        eff.set("idx", "0")
    return sh


def window_icon(slide, x, y, w, h, seed=0, border=MUTED, colors=(BLUE, ORANGE, INK2), label=None):
    g = slide.shapes.add_group_shape()
    shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=WHITE, line=border, lw=1.5, adj=0.08)
    k = len(colors)
    for i, c in enumerate(colors):
        squiggle(g.shapes, x + 0.08 * w, y + 0.1 * h + i * 0.8 * h / k, 0.84 * w, 0.8 * h / k * 0.85, seed * 7 + i, c,
                 lw=1.5 if w < 1 else 2)
    if label:
        text(slide, x - 0.3, y + h + 0.03, w + 0.6, 0.4, label, size=16, color=INK2, align=PP_ALIGN.CENTER,
             shapes=g.shapes)
    return g


def scale_icon(slide, x, y, w, crate="load"):
    """Factory platform scale. Returns (group, display box (x, y, w, h)) so readings can be swapped on top."""
    g = slide.shapes.add_group_shape()
    cr = shape(g.shapes, MSO_SHAPE.RECTANGLE, x + 0.3 * w, y, 0.4 * w, 0.27 * w, fill=RGBColor(0xE9, 0xDF, 0xCC),
               line=INK2, lw=1.5)
    shape(g.shapes, MSO_SHAPE.RECTANGLE, x + 0.3 * w, y + 0.12 * w, 0.4 * w, 0.025 * w, fill=INK2)
    if crate:
        cr.text_frame.text = ""
    shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, y + 0.28 * w, w, 0.06 * w, fill=INK2, adj=0.5)
    shape(g.shapes, MSO_SHAPE.RECTANGLE, x + 0.46 * w, y + 0.34 * w, 0.08 * w, 0.06 * w, fill=INK2)
    shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x + 0.08 * w, y + 0.4 * w, 0.84 * w, 0.42 * w, fill=PANEL, line=MUTED,
          lw=1.5, adj=0.1)
    disp = (x + 0.18 * w, y + 0.46 * w, 0.64 * w, 0.2 * w)
    return g, disp


def display(slide, d, reading, color=WHITE, size=26):
    sh = shape(slide.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, *d, fill=INK, adj=0.15)
    return fill_text(sh, reading, size=size, color=color, bold=True, margin=0.02)


def gauge(slide, x, y, w, lo, hi, step, unit=""):
    """Horizontal ruler. Returns (shapes, position function)."""
    pos = (lambda v: x + (v - lo) / (hi - lo) * w)
    out = [shape(slide.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x - 0.1, y - 0.04, w + 0.2, 0.08, fill=MUTED, adj=0.5)]
    for v in np.arange(lo, hi + 1e-9, step):
        out.append(shape(slide.shapes, MSO_SHAPE.RECTANGLE, pos(v) - 0.01, y - 0.1, 0.02, 0.2, fill=MUTED))
        out.append(text(slide, pos(v) - 0.5, y + 0.14, 1.0, 0.35, f"{v:g}" + (unit if v + step > hi else ""),
                        size=16, color=INK2, align=PP_ALIGN.CENTER))
    return out, pos


def alarm_line(slide, X, y_top, h, color, label, lw=0.07):
    ln = shape(slide.shapes, MSO_SHAPE.RECTANGLE, X - lw / 2, y_top, lw, h, fill=color)
    lb = text(slide, X - 1.3, y_top - 0.42, 2.6, 0.4, label, size=17, bold=True, color=color, align=PP_ALIGN.CENTER)
    return [ln, lb]


def stat_tile(slide, x, y, w, h, big, small, color=BLUE, fill=PANEL, big_size=36):
    sh = shape(slide.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=fill, adj=0.08)
    return fill_text(sh, [[(big, {"size": big_size, "color": color, "bold": True})], small], size=big_size,
                     sub_size=18, sub_color=INK2, space=4)


# ------------------------------------------------------------------ pptx: slide frame, notes, animation
def frame(prs, section, title, n, title_size=30):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = BG
    if section:                                          # section tracker, top right
        x = 13.333 - 0.6 - len(SECTIONS) * 1.12 + 0.07
        for name in SECTIONS:
            cur = name == section
            pl = shape(s.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, 0.22, 1.05, 0.3, fill=BLUE if cur else None,
                       line=None if cur else LINE, lw=1, adj=0.5)
            fill_text(pl, name, size=11, color=WHITE if cur else MUTED, bold=cur, margin=0)
            x += 1.12
    if title:
        text(s, 0.6, 0.62, 12.15, 0.85, title, size=title_size, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.6, 7.02, 8, 0.3, FOOTER, size=11, color=MUTED)
    text(s, 11.2, 7.0, 1.55, 0.3, f"{n} / {TOTAL}", size=13, color=INK2, align=PP_ALIGN.RIGHT, bold=True)
    return s


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def animate(slide, clicks, static=False):
    """Build-up on click. `clicks` is a list of groups; a group item is a shape (fade in) or ("out", shape) (fade out).
    static=True: no animation; shapes that fade out are removed, so the slide shows its final state."""
    if static:
        for group in clicks:
            for item in group:
                if isinstance(item, tuple):
                    el_ = item[1]._element
                    el_.getparent().remove(el_)
        return
    ids = iter(range(3, 100000))

    def sub(parent, tag, **attrs):
        e = etree.SubElement(parent, f"{{{P}}}{tag}")
        for k, v in attrs.items():
            e.set(k, str(v))
        return e

    def visibility(parent, spid, val, delay):
        st = sub(parent, "set")
        cb = sub(st, "cBhvr")
        c = sub(cb, "cTn", id=next(ids), dur=1, fill="hold")
        sub(sub(c, "stCondLst"), "cond", delay=delay)
        sub(sub(cb, "tgtEl"), "spTgt", spid=spid)
        sub(sub(cb, "attrNameLst"), "attrName").text = "style.visibility"
        sub(sub(st, "to"), "strVal", val=val)

    def fade(parent, spid, direction):
        ae = sub(parent, "animEffect", transition=direction, filter="fade")
        cb = sub(ae, "cBhvr")
        sub(cb, "cTn", id=next(ids), dur=500)
        sub(sub(cb, "tgtEl"), "spTgt", spid=spid)

    timing = etree.Element(f"{{{P}}}timing")
    tn_root = sub(sub(sub(timing, "tnLst"), "par"), "cTn", id=1, dur="indefinite", restart="never", nodeType="tmRoot")
    seq = sub(sub(tn_root, "childTnLst"), "seq", concurrent=1, nextAc="seek")
    main = sub(seq, "cTn", id=2, dur="indefinite", nodeType="mainSeq")
    main_children = sub(main, "childTnLst")
    for group in clicks:
        ctn = sub(sub(main_children, "par"), "cTn", id=next(ids), fill="hold")
        sub(sub(ctn, "stCondLst"), "cond", delay="indefinite")
        inner = sub(sub(sub(ctn, "childTnLst"), "par"), "cTn", id=next(ids), fill="hold")
        sub(sub(inner, "stCondLst"), "cond", delay=0)
        inner_children = sub(inner, "childTnLst")
        for j, item in enumerate(group):
            out = isinstance(item, tuple)
            spid = (item[1] if out else item).shape_id
            eff = sub(sub(inner_children, "par"), "cTn", id=next(ids), presetID=10,
                      presetClass="exit" if out else "entr", presetSubtype=0, fill="hold",
                      nodeType="clickEffect" if j == 0 else "withEffect")
            sub(sub(eff, "stCondLst"), "cond", delay=0)
            ch = sub(eff, "childTnLst")
            if out:
                fade(ch, spid, "out")
                visibility(ch, spid, "hidden", 499)
            else:
                visibility(ch, spid, "visible", 0)
                fade(ch, spid, "in")
    for name, evt in (("prevCondLst", "onPrev"), ("nextCondLst", "onNext")):
        cond = sub(sub(seq, name), "cond", evt=evt, delay=0)
        sub(sub(cond, "tgtEl"), "sldTgt")
    slide.element.append(timing)


def fade_transition(slide):
    tr = etree.Element(f"{{{P}}}transition", spd="med")
    etree.SubElement(tr, f"{{{P}}}fade")
    t = slide.element.find(f"{{{P}}}timing")
    if t is not None:
        t.addprevious(tr)
    else:
        slide.element.append(tr)


def pct(x):
    return f"{x * 100:.0f}%"


# ------------------------------------------------------------------ slides
def build(static=False):
    anim = (lambda s, c: animate(s, c, static=static))
    figdir = HERE / "figures"
    figdir.mkdir(exist_ok=True)
    ex = fig_shift(figdir / "shift.png")
    fig_when(figdir / "when_breaks.png")
    fig_probes(figdir / "probes.png")
    fig_main(figdir / "main_results.png")
    fig_drift(figdir / "drift.png")
    hw = hw_table()
    NB = len(table_rows("tab_break.tex"))                                   # back ends
    ND = len(re.search(r"Back end & (.*) & AUC", (GEN / "tab_break.tex").read_text()).group(1).split("&"))
    NM = sum(1 for r in table_rows("tab_ablate.tex") if r[0].endswith("AE") or "(default)" in r[0])
    pico, pico_src = pico_numbers()
    pk = (lambda k, d="n/a": pico.get(k, d) if pico else "pending")

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    # =========================================================== 1  INTRO: title
    s = frame(prs, "Intro", "", 1)
    text(s, 0.8, 1.25, 7.2, 1.2, "CODA", size=80, bold=True, color=BLUE)
    text(s, 0.8, 2.55, 7.2, 0.6, "Calibrate Once, Deploy Anywhere", size=28, bold=True, color=INK2)
    text(s, 0.8, 3.25, 7.0, 1.3, "Reliable false-alarm control for quantized anomaly detectors on heterogeneous "
                                 "microcontrollers", size=22, color=INK)
    lap = laptop_icon(s, 8.15, 2.15, 2.3, "τ", size=40, color=BLUE)
    lap_l = text(s, 8.0, 3.75, 2.6, 0.4, "set on the computer", size=16, color=INK2, align=PP_ALIGN.CENTER)
    fan = []
    for i, yy in enumerate((1.35, 2.65, 3.95)):
        fan.append(arrow(s, 10.65, yy + 0.33, w=0.6, h=0.32))
        fan.append(chip_icon(s, 11.35, yy, 1.0, "chip", size=13))
        fan.append(text(s, 12.4, yy + 0.18, 0.5, 0.6, "?", size=32, bold=True, color=ORANGE))
    hook = text(s, 0.8, 4.85, 11.9, 0.6, "Can a chip trust an alarm threshold that was set on a different computer?",
                size=24, color=ORANGE, bold=True)
    text(s, 0.8, 5.75, 11.5, 0.9, ["Abdelaziz Saud · PhD, Computer Science · University of Sharjah",
                                   "1501830 Topics in Artificial Intelligence · Dr. Hamza Ouarnoughi · Dec 10, 2026"],
         size=16, color=INK2, space=2)
    anim(s, [[lap, lap_l], fan, [hook]])
    notes(s, "[INTRO · slide 1 · 0:45 · whole talk 15:00]\n"
             "(Before clicking) Good afternoon. My project is called CODA. It means: Calibrate Once, Deploy Anywhere.\n"
             "CLICK 1 (laptop with tau): Think of a factory scale with an alarm line. On a big computer, I choose the "
             "alarm line for an AI model. The technical name for this line is the threshold, tau.\n"
             "CLICK 2 (arrows to chips): Then I copy the model and the line to many small chips. A chip here is a "
             "microcontroller: a tiny, cheap computer that sits next to a machine.\n"
             "CLICK 3 (orange question): My question is simple: can the chip trust a line that was set on a different "
             "computer? I will show the problem, my method, how I tested it, and what is next.\n"
             "TIMING PLAN: Intro 0:45 (5%) · Problem slides 2-4 = 3:00 (20%) · Approach slides 5-10 = 7:30 (50%) · "
             "Evaluation slides 11-13 = 3:00 (20%) · Conclusion slide 14 = 0:45 (5%).\n"
             "SHORT VERSION (10 slides, about 12 min): skip slides 2, 7, 8 and 10. Each of their notes says the one "
             "sentence to say instead.\n"
             "Q: Why run AI on a microcontroller? The data stay next to the machine, it uses little power, and it "
             "works without a network.\n"
             "Q: What is 'heterogeneous'? Many different chips and tools in one fleet.")

    # =========================================================== 2  PROBLEM: setting (optional)
    s = frame(prs, "Problem", "A tiny AI model on a chip watches the machine", 2)
    row = []
    srv = server_icon(s, 0.75, 1.75, 1.45)
    row.append([srv, text(s, 0.35, 3.15, 2.25, 0.7, f"{N.s('Channels')} sensors", size=18, bold=True, align=PP_ALIGN.CENTER)])
    row.append([arrow(s, 2.45, 2.2),
                window_icon(s, 3.15, 1.75, 1.75, 1.2, seed=1),
                text(s, 2.8, 3.15, 2.45, 0.7, f"last {N.s('WindowLen')} minutes", size=18, bold=True, align=PP_ALIGN.CENTER)])
    row.append([arrow(s, 5.2, 2.2),
                chip_icon(s, 5.95, 1.65, 1.4, "AI", size=22),
                text(s, 5.45, 3.15, 2.4, 0.7, "squeeze and rebuild", size=18, bold=True, align=PP_ALIGN.CENTER)])
    row.append([arrow(s, 7.6, 2.2),
                display(s, (8.3, 1.95, 1.65, 0.8), "0.7", size=28),
                text(s, 7.9, 3.15, 2.45, 0.7, "score = rebuild error", size=18, bold=True, align=PP_ALIGN.CENTER)])
    row.append([arrow(s, 10.2, 2.2),
                pill(s, 10.9, 1.95, 1.85, 0.8, "ALARM", ORANGE, size=24),
                text(s, 10.6, 3.15, 2.45, 0.7, "if score > τ", size=18, bold=True, align=PP_ALIGN.CENTER)])
    sc, d = scale_icon(s, 0.9, 4.15, 2.6)
    rd = display(s, d, "97 kg")
    sc_l = text(s, 0.7, 6.35, 3.0, 0.4, "alarm line: 100 kg", size=17, bold=True, color=INK2, align=PP_ALIGN.CENTER)
    t1 = text(s, 4.2, 4.3, 8.5, 1.2, [[("τ is the alarm line. ", {"bold": True}),
                                       "It is set on the computer so that only 5% of normal windows go above it "
                                       "(α = 5%)."]], size=22)
    t2 = text(s, 4.2, 5.6, 8.5, 0.9, [[("But this promise holds only for the model that set τ.",
                                        {"bold": True, "color": ORANGE})]], size=22)
    anim(s, row + [[sc, rd, sc_l, t1], [t2]])
    notes(s, "[PROBLEM · slide 2 · 0:50 · OPTIONAL. If you skip it, say on slide 3: 'The chip gives each 64-minute "
             "window a score and raises an alarm when the score is above a line, tau, chosen on the computer so that "
             "only 5% of normal windows go above it.']\n"
             "(Before clicking) First, what does the chip do?\n"
             "CLICK 1 (server): A server machine has 38 sensors, for example CPU load, memory and network traffic.\n"
             "CLICK 2 (window): Every minute, we cut the last 64 minutes of all 38 signals. That piece is a window.\n"
             "CLICK 3 (chip): A small AI model on the chip squeezes the window into 128 numbers and rebuilds it. The "
             "technical name is an autoencoder.\n"
             "CLICK 4 (score): The score is the rebuild error. A normal window is easy to rebuild, so the score is "
             "low. A strange window is hard to rebuild, so the score is high.\n"
             "CLICK 5 (alarm): If the score is above a line, tau, the chip raises an alarm.\n"
             "CLICK 6 (scale): It is like a factory scale with an alarm line at 100 kilos. This load weighs 97, so "
             "no alarm. Tau is chosen on the computer so that only 5% of normal windows go above it. That 5% is "
             "alpha, the false-alarm rate we promise. A false alarm is an alarm on a normal window. The method that "
             "gives this promise is called conformal calibration.\n"
             "CLICK 7: But the promise holds only for the exact model that set the line.\n"
             "Q: Why an autoencoder? It learns from normal data only, so it needs no labels, and it is tiny "
             f"({N.s('ModelKb')} KB as an 8-bit model).\n"
             "Q: Why 5%? A common setting. I also ran 1% and the picture is the same.")

    # =========================================================== 3  PROBLEM: the shift
    s = frame(prs, "Problem", "Shrinking the model pushes every score up", 3)
    pic = s.shapes.add_picture(str(figdir / "shift.png"), Inches(0.45), Inches(1.5), width=Inches(7.4))
    cap = text(s, 0.6, 5.65, 7.2, 0.8, "Horizontal: score of a normal window. Vertical: how many windows. "
                                       f"One server machine ({EXAMPLE}).", size=15, color=INK2)
    sc, d = scale_icon(s, 8.75, 1.55, 2.9)
    r97 = display(s, d, "97 kg")
    r102 = display(s, d, "102 kg", color=ORANGE)
    al = pill(s, 11.35, 1.45, 1.4, 0.5, "ALARM", ORANGE, size=18)
    sc_l = text(s, 8.45, 4.0, 3.5, 0.4, "alarm line: 100 kg · error +5 kg", size=16, bold=True, color=INK2,
                align=PP_ALIGN.CENTER)
    t1 = text(s, 8.2, 4.55, 4.6, 1.0, [[("Copied τ: ", {"bold": True, "color": ORANGE}),
                                        f"{pct(ex['b1_far'])} of normal windows raise an alarm (target 5%)."]],
              size=20)
    t2 = text(s, 8.2, 5.65, 4.6, 1.0, [[("The usual accuracy check barely moves: ", {"bold": True}),
                                        f"AUC changes by at most {N.s('AUC')}."]], size=20)
    anim(s, [[pic, cap], [sc, r97, sc_l], [("out", r97), r102, al], [t1], [t2]])
    notes(s, "[PROBLEM · slide 3 · 1:05]\n"
             "(Before clicking) Here is what goes wrong.\n"
             "CLICK 1 (chart): To fit on a chip, the model's numbers are rounded to small whole numbers. It is like "
             "writing 3.14159 as 3. The technical name is quantization; 4-bit means very coarse rounding. "
             "This chart is one real server machine. (Point at the bottom axis) Left to right: the score of a "
             "normal window. (Point at the side) Height: how many windows got that score. (Point at the gray hump) "
             "Gray is the model on the computer. (Point at the orange hump) Orange is the same model rounded to "
             "4 bits for the chip. (Point at the dashed line) The dashed line is tau, set with the gray model and "
             "copied to the chip. The orange hump sits to the right of the line.\n"
             "CLICK 2 (scale, 97 kg): Back to the scale. A normal load of 97 kilos. Fine.\n"
             "CLICK 3 (102 kg, ALARM): But the chip's scale reads 5 kilos too much on every load. The same 97-kilo "
             "load now shows 102, and the alarm rings. Nothing is wrong with the machine.\n"
             f"CLICK 4: With the copied line, {pct(ex['b1_far'])} of normal windows raise an alarm on this machine, "
             f"instead of 5%. Over all 28 machines the average is {N.s('BfourbitFar')}%.\n"
             "CLICK 5: And the usual accuracy check does not see it. AUC measures if anomalies score higher than "
             "normal windows, the order. Rounding moves all scores together, so the order stays: AUC changes by at "
             f"most {N.s('AUC')}. Even in {N.s('AucSmallRuns')} runs where AUC changed by less than {N.s('AucSmall')}, "
             f"false alarms rose by {N.s('AucSmallExcess')} points.\n"
             "Q: Is this machine special? It is a clear example. The next slide shows averages over all machines.\n"
             "Q: Why does rounding move scores up? The rebuild is less exact, so the rebuild error, the score, "
             "grows a little for every window.")

    # =========================================================== 4  PROBLEM: when, gap, question
    s = frame(prs, "Problem", "Copying τ is fine in one case and breaks in many", 4)
    pic = s.shapes.add_picture(str(figdir / "when_breaks.png"), Inches(0.4), Inches(1.5), width=Inches(7.5))
    cap = text(s, 0.6, 5.5, 7.3, 0.9, "Each bar: one setting (rounding · model · data). Length: extra false alarms "
                                      "when τ is copied, in percentage points. Average over all runs.", size=15,
               color=INK2)
    gh = text(s, 8.25, 1.5, 4.5, 0.5, "Today's two fixes fall short", size=20, bold=True)
    g1 = [badge(s, 8.25, 2.1, 0.5, "✗", ORANGE),
          text(s, 8.9, 2.03, 3.9, 0.9, [[("Recalibrate every chip: ", {"bold": True}), "needs the owner's private "
                                                                                       "data"]], size=19)]
    g2 = [badge(s, 8.25, 3.05, 0.5, "✗", ORANGE),
          text(s, 8.9, 2.98, 3.9, 0.9, [[("Realign the scores: ", {"bold": True}), "no guarantee"]], size=19)]
    q = box(s, 8.25, 4.0, 4.5, 2.65, [[("Research question", {"color": BLUE, "size": 18})],
                                      "Can τ be set once on the computer, plus one small correction per chip type "
                                      "without labels, so that every chip keeps false alarms ≤ α + δ, even "
                                      "without the owner's raw data?"],
            fill=TINT_BLUE, size=18, sub_size=19, sub_color=INK)
    anim(s, [[pic, cap], [gh] + g1, g2, [q]])
    notes(s, "[PROBLEM · slide 4 · 1:05]\n"
             "(Before clicking) One machine is just an example. How general is it?\n"
             "CLICK 1 (chart): Each bar is one setting: how coarse the rounding is, which model, which data. "
             "(Point at the bottom axis) The length is the extra false alarms when we copy tau, in percentage points. "
             "Plus 1 point means, for example, 5% becomes 6%. (Point at the dashed line) The dashed line is a "
             "1-point allowance that I accept; its name is delta. (Point at the gray bar) To be honest: the "
             f"standard case, 8-bit rounding with my main model on server data, is fine: +{N.s('Bint')}. "
             f"(Point at the orange bars) But it breaks on satellite data, +{N.s('Bsmap')}; with Espressif's own "
             f"tool for its chips, +{N.s('Bespdl')}; with an LSTM model, a model that reads the window minute by "
             f"minute, +{N.s('LstmInt')} even at 8 bits; and with 4-bit rounding, +{N.s('Bfourbit')}. That bar is "
             "cut so the others stay visible.\n"
             "CLICK 2: What do people do today? One: recalibrate each chip, that is, choose the line again on the "
             "chip's own scores. That needs the owner's real data, which is often private.\n"
             "CLICK 3: Two: realign the scores, a simple stretch and slide. That has no guarantee.\n"
             "CLICK 4: So my research question: can we set the line once on the computer, give each chip type one "
             "small correction measured without labels, and keep every chip's false alarms at most alpha plus "
             "delta, 5% plus 1%, even without the owner's raw data?\n"
             f"Q (hard): Standard 8-bit changes false alarms by only {N.s('Bint')} points, so where is the problem? "
             "For that case there is none, and the paper says so. It appears when the rounding is coarser or "
             f"different: Espressif's tool (+{N.s('Bespdl')}, {N.s('BespdlViol')}% of runs above the allowance), "
             f"recurrent models (+{N.s('GruInt')} to +{N.s('LstmInt')}), satellite data, and 4-bit. AUC shows none "
             "of them.\n"
             "Q: Why 4-bit without special training? It is the simple rounding a developer tries first; "
             "4-bit with training for rounding (quantization-aware training) is future work.")

    # =========================================================== 5  APPROACH: tools, not chips
    s = frame(prs, "Approach", "The chips agree; only the tools make scores differ", 5)
    l1 = text(s, 0.6, 1.5, 6, 0.45, "Same tool (TFLite), three chips", size=20, bold=True, color=BLUE)
    chips = []
    for i, (a, b) in enumerate([("Arm Cortex-M33", "emulated"), ("ESP32-S3", "emulated"), ("Pico 2 W", "real board")]):
        xx = 0.75 + i * 1.85
        chips += [chip_icon(s, xx, 2.0, 1.15, "TFLite", size=13),
                  text(s, xx - 0.4, 3.18, 1.95, 0.7, [[(a, {"bold": True})], b], size=16, align=PP_ALIGN.CENTER,
                       space=0)]
    a1 = arrow(s, 6.35, 2.4)
    same_n = (f"{pico['PicoEmuSame']}/{pico['PicoEmuTotal']}" if pico and "PicoEmuSame" in pico
              else f"{N.s('HwArmSame')}/{N.s('HwArmSame')}")
    r1 = stat_tile(s, 7.05, 1.9, 5.7, 1.45, f"{N.s('HwArmSame')} of {N.s('HwArmSame')} identical",
                   "scores on each chip = the computer's, bit for bit", color=BLUE, fill=TINT_BLUE, big_size=30)
    l2 = text(s, 0.6, 4.0, 6, 0.45, "Same chip, two tools", size=20, bold=True, color=ORANGE)
    c2 = chip_icon(s, 0.75, 4.5, 1.15, "ESP32-S3", size=12)
    tg1 = pill(s, 2.25, 4.5, 2.6, 0.5, "TFLite (Google)", INK2, size=16)
    tg2 = pill(s, 2.25, 5.15, 2.6, 0.5, "ESP-DL (Espressif)", ORANGE, size=16)
    a2 = arrow(s, 6.35, 4.85)
    r2 = stat_tile(s, 7.05, 4.35, 5.7, 1.45, f"{N.s('ShiftRatioMin')}–{N.s('ShiftRatioMax')}× bigger error",
                   "with ESP-DL: different scores, different correction", color=ORANGE, fill=TINT_ORANGE,
                   big_size=30)
    concl = box(s, 0.6, 6.1, 12.15, 0.72, "So: one correction per back end (tool + rounding), shared by all its chips",
                fill=BLUE, color=WHITE, size=21)
    anim(s, [[l1] + chips, [a1, r1], [l2, c2, tg1, tg2], [a2, r2], [concl]])
    notes(s, "[APPROACH · slide 5 · 1:00]\n"
             "(Before clicking) Before building the fix, I asked: does every single chip need its own correction?\n"
             "CLICK 1 (three chips): I ran the real chip program, the firmware, on three chips, all using the same "
             "tool, Google's TFLite. Two chips are emulated: an emulator is a program on my laptop that imitates the "
             "chip instruction by instruction. The third is a real Raspberry Pi Pico 2 W board.\n"
             f"CLICK 2: Result: on each chip, all {N.s('HwArmSame')} scores are identical to the computer's rounded "
             f"model, bit for bit. On the real Pico too: {same_n}. Same tool, same scores, whatever the chip.\n"
             "CLICK 3: Now the other way round: one chip, the ESP32-S3, with two tools: Google's TFLite and "
             "Espressif's own tool, ESP-DL.\n"
             f"CLICK 4: ESP-DL rounds in its own way. Its error, the score shift, is {N.s('ShiftRatioMin')} to "
             f"{N.s('ShiftRatioMax')} times bigger. Different tool, different scores.\n"
             "CLICK 5: Scale analogy: all scales from the same factory line have the same error; a scale from another "
             "factory has a different error. So we need one correction per back end. A back end means the tool plus "
             "the rounding, for example TFLite 4-bit. All chips that run it share one correction, and we can measure "
             "it on one chip, or on the computer when the tool has an exact simulator.\n"
             f"Q (hard): Why trust emulation? The program is the real one: the Cortex-M33 code is identical to the "
             f"Pico 2 build ({N.s('PicoObjects')} of {N.s('PicoObjects')} files). Scores depend only on whole-number "
             "math, which the emulator runs instruction by instruction. And the real Pico gives the same scores "
             "(slide 10).\n"
             f"Q: And ESP-DL on the chip? On the emulated ESP32-S3 it equals Espressif's simulator in "
             f"{N.s('HwEspDlSame')} of {N.s('HwEspDlSame')} scores.\n"
             "Q: Why not the STM32 and ESP32-S3 boards from the proposal? They never arrived; only the Pico did. "
             "The professor allowed emulation. The paper states this as a deviation.")

    # =========================================================== 6  APPROACH: CODA
    s = frame(prs, "Approach", "CODA measures the chip's error once and moves the line", 6)
    cards = []
    cw, cy, ch = 2.9, 1.5, 2.3
    xs = [0.6 + i * (cw + 0.183) for i in range(4)]
    heads = [("1  Set τ once", "on the computer"), (f"2  Send {N.s('MMain')} probes", "unlabeled windows"),
             ("3  Shift", "one number per probe"), ("4  Store τ + q", "q = 99th percentile of shifts")]
    for i, (a, b) in enumerate(heads):
        bgc = shape(s.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, xs[i], cy, cw, ch, fill=TINT_BLUE if i == 3 else PANEL,
                    adj=0.07)
        t_ = text(s, xs[i] + 0.1, cy + 1.2, cw - 0.2, 1.05, [[(a, {"bold": True, "size": 20})], b], size=17,
                  align=PP_ALIGN.CENTER, space=0)
        cards.append([bgc, t_])
    cards[0].append(laptop_icon(s, xs[0] + 0.85, cy + 0.15, 1.2, "τ", size=22, color=BLUE))
    for j in range(3):
        cards[1].append(window_icon(s, xs[1] + 0.3 + j * 0.8, cy + 0.3, 0.7, 0.55, seed=10 + j))
    cards[2].append(pill(s, xs[2] + 0.35, cy + 0.32, 2.2, 0.6, "chip − computer", ORANGE, size=17))
    cards[3].append(pill(s, xs[3] + 0.55, cy + 0.32, 1.8, 0.6, "τ + q", BLUE, size=22))
    # scale example: errors, q, and the line moving
    sl = text(s, 0.6, 4.1, 4.2, 0.4, "Scale example: errors on the same loads", size=17, bold=True, color=ORANGE)
    errs = []
    for j, v in enumerate(["+4.8", "+5.0", "+5.1", "+5.2", "+6.0"]):
        errs.append(pill(s, 0.6 + j * 0.98, 4.6, 0.9, 0.5, v, TINT_ORANGE, color=INK, size=16))
    qp = pill(s, 0.6, 5.35, 4.8, 0.55, "q ≈ 6 kg: 99% of errors are below", BLUE, size=17)
    gz, pos = gauge(s, 6.4, 5.45, 6.0, 90, 110, 5, " kg")
    old = alarm_line(s, pos(100), 4.6, 1.0, ORANGE, "copied: 100")
    new = alarm_line(s, pos(106), 4.6, 1.0, BLUE, "chip: 106")
    mv = shape(s.shapes, MSO_SHAPE.RIGHT_ARROW, pos(100) + 0.1, 4.95, pos(106) - pos(100) - 0.2, 0.25, fill=BLUE)
    foot = text(s, 0.6, 6.25, 12.1, 0.5, "One extra number per back end · no labels · no data stored on the chip",
                size=19, bold=True, color=INK2, align=PP_ALIGN.CENTER)
    anim(s, [cards[0] + gz + old, cards[1], cards[2] + [sl] + errs, cards[3] + [qp],
             [mv] + new + [("out", old[0]), ("out", old[1])], [foot]])
    notes(s, "[APPROACH · slide 6 · 1:30]\n"
             "(Before clicking) This is my method, CODA. Four steps, and I will use the scale all the way.\n"
             "CLICK 1 (card 1 and the ruler): Step 1: we set the line tau once, on the computer, with normal data, "
             "as before. On the scale: the alarm line is at 100 kilos (orange line on the ruler).\n"
             f"CLICK 2 (card 2): Step 2: we take {N.s('MMain')} windows without labels. We call them probes. We send "
             "the same probes to the computer model and to the chip's back end.\n"
             "CLICK 3 (card 3 and the orange numbers): Step 3: for each probe, chip score minus computer score. That "
             "difference is the shift. On the scale: we weigh the same loads on the reference scale and on the chip's "
             "scale. The errors are not all the same: +4.8, +5.0, up to +6 kilos.\n"
             "CLICK 4 (card 4 and q): Step 4: we take a high value of the shifts, called q: 99% of the shifts are "
             "below it. Here q is about 6 kilos. The technical name is the 99th percentile.\n"
             "CLICK 5 (the line moves): The chip's line moves up by q: from 100 to 106 kilos. Now the 97-kilo load "
             "that showed 102 no longer rings. In CODA, the chip stores tau plus q.\n"
             "CLICK 6: That is all the chip needs: one extra number per back end. No labels, no data stored on the "
             "chip, and nothing extra to compute while it runs.\n"
             "Q: Why 99%? It covers almost all errors; the 1% left over is delta, our allowance.\n"
             f"Q: How many probes do you need? At least {N.s('MinM')} for a 1% allowance, otherwise the 99th "
             f"percentile does not exist. I use {N.s('MMain')}.\n"
             "Q: Why not add the average shift? That is called MeanShift. It fails at 4 bits "
             f"({N.s('MeanShiftFour')} points), because the shift is different for each window.")

    # =========================================================== 7  APPROACH: why it holds (optional)
    s = frame(prs, "Approach", "A false alarm on the chip needs one of two rare events", 7)
    ca = stat_tile(s, 0.6, 1.6, 4.65, 2.3, "≤ 5%", "the load is really over 100 kg\n(computer score above τ: α)",
                   color=INK, big_size=44)
    orr = text(s, 5.3, 2.4, 0.85, 0.7, "or", size=28, bold=True, color=INK2, align=PP_ALIGN.CENTER)
    cb = stat_tile(s, 6.2, 1.6, 4.25, 2.3, "≤ 1%", "the scale's error is above q\n(shift bigger than q: δ)",
                   color=ORANGE, big_size=44)
    eq = stat_tile(s, 10.65, 1.6, 2.1, 2.3, "≤ 6%", "α + δ", color=WHITE, fill=BLUE, big_size=44)
    eq.text_frame.paragraphs[1].runs[0].font.color.rgb = WHITE
    sharp = box(s, 0.6, 4.2, 12.15, 1.0, [[("Can a smarter rule do better? ", {"color": BLUE}),
                                           "Not if score and error are known only separately (Makarov, 1982)."]],
                fill=TINT_BLUE, size=20)
    hon = text(s, 0.6, 5.45, 12.15, 1.4, [
        [("Needs: ", {"bold": True, "color": ORANGE}), "probes that look like the real windows. "
                                                       "Holds on average over random probe picks."],
        [("Drifting data: ", {"bold": True}), "chip ≤ computer + δ, if probe errors are at least as big as real "
                                              "ones (checked on slide 13)."]], size=19)
    anim(s, [[ca], [orr, cb], [eq], [sharp], [hon]])
    notes(s, "[APPROACH · slide 7 · 0:50 · OPTIONAL. If you skip it, say on slide 6: 'A false alarm on the chip needs "
             "either a real overload, at most 5%, or a scale error bigger than q, at most 1%, so at most 6%.']\n"
             "(Before clicking) Why can I promise at most 6%? Two simple events.\n"
             "CLICK 1: A normal window can only ring the chip's alarm in two ways. Way one: its computer score was "
             "already above tau. On the scale: the load really is over 100 kilos. Tau was chosen so this happens at "
             "most 5% of the time. That is alpha.\n"
             "CLICK 2: Way two: the scale's error on this load is bigger than q. q was chosen so this happens at "
             "most 1% of the time. That is delta.\n"
             "CLICK 3: If neither happens, chip score = computer score plus error, which is at most tau plus q: no "
             "alarm. So the chance of a false alarm is at most 5% plus 1%, 6%. The technical name is the union bound.\n"
             "CLICK 4: Can a smarter rule do better? If we know the scores and the errors only separately, no. A 1982 "
             "result by Makarov shows this is the best possible, except for how we split the 6% between the two "
             "ways. To do better you need more information. That is the next slide.\n"
             "CLICK 5: Two honest points. The promise needs probes that look like the real windows (the technical "
             "word is exchangeable), and it holds on average over random picks of probes. For drifting data there is "
             "a second promise: the chip stays within the computer's own rate plus delta, if probe errors are at "
             "least as big as real errors. I check that on slide 13, and it is not fully met.\n"
             "Q (hard): You say the union bound is the best, yet CODA-J and CODA-conv beat it? The claim is narrow: "
             "only when score and error are known separately. CODA-J sees them together through paired probes; "
             "CODA-conv assumes they are independent. So neither is 'separately only'.\n"
             "Q: What does 'on average' mean for one chip? One random pick of probes can be above. A stricter version "
             f"for a single chip (PAC rank) exists and needs at least {N.s('MinMPac')} probes.")

    # =========================================================== 8  APPROACH: CODA family (optional)
    s = frame(prs, "Approach", "More information buys more caught anomalies", 8)
    fam = [("CODA", BLUE, TINT_BLUE, [("Needs", "only the shifts; even fake probes"), ("Gives", "≤ α + δ, the safest"),
                                      ("Risk", "catches fewer anomalies")]),
           ("CODA-J", AQUA, TINT_AQUA, [("Needs", "real normal windows, scored on both"),
                                        ("Gives", "≤ α + δ, catches like full recalibration"),
                                        ("Risk", "fails when data drift")]),
           ("CODA-conv", INK2, PANEL, [("Needs", "assumption: error does not grow with the score"),
                                       ("Gives", "≤ α, catches like full recalibration"),
                                       ("Risk", "assumption cannot be checked")])]
    groups, x = [], 0.6
    for k, (name, col, tint, rows) in enumerate(fam):
        g = [shape(s.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.5, 3.95, 4.35, fill=tint, adj=0.05)]
        g.append(box(s, x, 1.5, 3.95, 0.62, name, fill=col, color=WHITE, size=22, adj=0.2))
        if k == 0:
            g += [window_icon(s, x + 0.55 + j * 1.0, 2.3, 0.85, 0.6, seed=20 + j, border=col) for j in range(3)]
        elif k == 1:
            g += [window_icon(s, x + 0.75, 2.3, 0.95, 0.6, seed=30), window_icon(s, x + 2.25, 2.3, 0.95, 0.6, seed=30),
                  shape(s.shapes, MSO_SHAPE.RECTANGLE, x + 1.7, 2.57, 0.55, 0.06, fill=AQUA)]
        else:
            q_ = shape(s.shapes, MSO_SHAPE.OVAL, x + 1.6, 2.2, 0.75, 0.75, fill=INK2)
            g.append(fill_text(q_, "?", size=30, color=WHITE, bold=True, margin=0))
        body = []
        for a, b in rows:
            body.append([(a + ": ", {"bold": True, "color": col if col != INK2 else INK}), b])
        g.append(text(s, x + 0.18, 3.15, 3.6, 2.6, body, size=18, space=8))
        groups.append(g)
        x += 4.1
    rail = shape(s.shapes, MSO_SHAPE.LEFT_RIGHT_ARROW, 0.6, 6.05, 12.15, 0.6, fill=PANEL)
    fill_text(rail, "safest, works without real data          ·          more catches, more requirements", size=18,
              color=INK2, bold=True)
    anim(s, groups + [[rail]])
    notes(s, "[APPROACH · slide 8 · 1:20 · OPTIONAL. If you skip it, say on slide 12: 'A variant called CODA-J uses "
             "real windows scored on both models, and then it catches as many anomalies as full recalibration.']\n"
             "(Before clicking) Plain CODA is safe but careful. I built two tighter versions. The rule is simple: "
             "to be tighter, you must pay with information or with an assumption.\n"
             "CLICK 1 (CODA): Plain CODA needs only the shifts, so any probes that behave like real windows work, "
             "even fake ones. It promises at most alpha plus delta and is the safest. The risk: it catches fewer "
             "anomalies. 'Catching' is recall: the share of real anomalies that raise an alarm.\n"
             "CLICK 2 (CODA-J, J for joint): It needs real normal windows scored on both models, so we know each "
             "window's two scores as a pair (the two linked windows). How: drop the probes the computer already "
             "flags, then put the chip's line at the 99th percentile of the chip scores of the rest. Same promise, "
             "but it catches as many anomalies as full recalibration. Risk: it fails when the data drift.\n"
             "CLICK 3 (CODA-conv, the question mark): It assumes the error does not grow with the score. How: add "
             "every probe error to every calibration score, and put the line at the 95th percentile of all the sums. "
             "It spends no delta, so it promises at most alpha. Risk: the chip cannot check the assumption.\n"
             "CLICK 4: Left to right: from safest and data-free, to more catches with more requirements.\n"
             "Q: Why not always use CODA-J? It needs real data from the deployment, and under drift it failed: "
             f"{N.s('DriftJInt')} points on 8-bit, {N.s('MachJIntDrift')} of {N.s('Machines')} machines above the "
             "allowance.\n"
             "Q: Does CODA-conv's assumption hold? Not at 4 bits: score and error move together (rank correlation "
             f"above {N.s('KendallMax')}) in {N.s('KendallFourShare')}% of runs, and CODA-conv is above its own level "
             f"alpha there ({N.s('ConvFour')} points).")

    # =========================================================== 9  APPROACH: probes without raw data
    s = frame(prs, "Approach", "Fake probes made from simple statistics work almost like real data", 9,
              title_size=28)
    flow = []
    rows9 = [("server", "Data owner keeps the raw data"),
             ("stats", "Shares only statistics: averages, how sensors move together, minute to minute"),
             ("laptop", "Computer makes fake windows: VAR(1)"),
             ("chip", "CODA measures the shifts on them")]
    y = 1.55
    for i, (icon, t_) in enumerate(rows9):
        g = []
        if icon == "server":
            g.append(server_icon(s, 0.7, y + 0.12, 0.85))
        elif icon == "stats":
            g.append(pill(s, 0.6, y + 0.25, 1.05, 0.55, "avg · link", INK2, size=13))
        elif icon == "laptop":
            g.append(laptop_icon(s, 0.62, y + 0.12, 1.0))
        else:
            g.append(chip_icon(s, 0.72, y + 0.05, 0.85, "", size=10))
        g.append(text(s, 1.85, y + 0.05, 3.55, 1.0, t_, size=18, bold=(i == 2), anchor=MSO_ANCHOR.MIDDLE))
        if i:
            g.insert(0, arrow(s, 0.98, y - 0.3, w=0.3, h=0.27, down=True))
        flow.append(g)
        y += 1.22
    pic = s.shapes.add_picture(str(figdir / "probes.png"), Inches(5.6), Inches(1.45), width=Inches(7.2))
    cap = text(s, 5.75, 5.7, 7.0, 0.9, "Each row: where the probes come from. Length: extra false alarms at 4-bit "
                                       "(points); left of the dashed line is safe.", size=15, color=INK2)
    anim(s, flow + [[pic, cap]])
    notes(s, "[APPROACH · slide 9 · 1:30]\n"
             "(Before clicking) Where do the probes come from? This matters: the company that builds and ships the "
             "chips often never sees the factory's raw sensor data.\n"
             "CLICK 1: The data owner, the factory, keeps the raw data.\n"
             "CLICK 2: It shares only a few statistics: the average of each sensor, how the sensors move together, "
             "and how each minute follows the previous one.\n"
             "CLICK 3: From these, the computer makes fake windows. The recipe: each minute is a mix of the previous "
             "minute plus some random noise, tuned to match those statistics. Its name is VAR(1), a vector "
             "autoregression of order 1.\n"
             "CLICK 4: CODA then measures the shifts on these fake windows, as before. CODA needs only realistic "
             "errors, not realistic scores. On the scale: to measure a scale's error you do not need the real "
             "goods, just test weights of a similar size.\n"
             "CLICK 5 (chart): Does it work? (Point at the rows) Each row is a source of probes: real windows; VAR(1) "
             "fake windows; a cruder fake recipe that only matches each sensor's average and spread; and windows "
             "from another machine. (Point at the bottom axis) The length is the extra false alarms at 4 bits; the "
             "blue zone left of the dashed line is safe. Blue bars are CODA. Gray bars are realignment, the simple "
             f"stretch-and-slide fix from other papers. CODA with VAR(1) probes: {N.s('VarFour')}, like real windows "
             f"({N.s('CalFour')}). Realignment with crude fake windows: {N.s('AffineAr')}. Windows from another "
             f"machine fail for everyone (CODA {N.s('OtherFourbit')}), because the error depends on the input.\n"
             f"Q: How many recipes did you try? {N.s('Generators')}. {N.s('GeneratorsValid')} kept CODA within the "
             f"allowance in all {N.s('GeneratorSettings')} settings. Pure random noise fails ({N.s('UnifFourbit')} "
             "points).\n"
             "Q: Is this privacy? No formal privacy. It only avoids shipping raw data. And if the data owner has an "
             "exact simulator of the tool, it can simply recalibrate on its own computer.\n"
             "Q: Can you tell good probes from bad without real data? Partly: comparing the model's internal summary "
             f"of probes and real windows flags bad runs with AUROC {N.s('FrechetAurocFour')}.\n"
             "Q: Limits? Only server data (SMD), shuffled split, main model. VAR(1) was not run under drift.")

    # =========================================================== 10  APPROACH: real Pico 2 W
    ms = pk("PicoMs")
    head10 = (f"On a real Pico 2 W: same scores as the computer, {ms} ms per check" if pico else
              "On a real Pico 2 W: run in progress")
    s = frame(prs, "Approach", head10, 10, title_size=28)
    bx, by, bw, bh = 0.85, 2.1, 5.3, 2.3
    board = s.shapes.add_group_shape()
    shape(board.shapes, MSO_SHAPE.RECTANGLE, bx - 0.35, by + 0.8, 0.5, 0.7, fill=SILVER)          # USB
    shape(board.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, bx, by, bw, bh, fill=INK, adj=0.06)
    for k in range(20):
        px = bx + 0.15 + k * (bw - 0.3) / 19 - 0.06
        for py in (by + 0.08, by + bh - 0.2):
            shape(board.shapes, MSO_SHAPE.OVAL, px, py, 0.12, 0.12, fill=SILVER)
    mcu = shape(board.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, bx + 1.75, by + 0.6, 1.1, 1.1, fill=CHIPGRAY, adj=0.08)
    fill_text(mcu, ["RP2350", "Cortex-M33"], size=12, color=WHITE, bold=True, sub_size=10, sub_color=SILVER, margin=0)
    wifi = shape(board.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, bx + 3.5, by + 0.5, 1.5, 1.3, fill=SILVER, adj=0.06)
    fill_text(wifi, "Wi-Fi", size=13, color=INK2, bold=True, margin=0)
    shape(board.shapes, MSO_SHAPE.OVAL, bx + 0.6, by + 0.94, 0.42, 0.42, fill=WHITE, line=SILVER, lw=2)
    blab = text(s, 0.6, 1.5, 5.8, 0.4, "Raspberry Pi Pico 2 W (real board)", size=19, bold=True)
    boot = text(s, 0.6, 4.8, 5.8, 0.75, [[("BOOTSEL button ", {"bold": True}),
                                         "(white circle): hold it, plug in USB, copy the program onto the board."]],
                size=17, color=INK2)
    usb = text(s, 0.6, 5.75, 5.8, 0.75, [[("Over USB: ", {"bold": True}),
                                         f"{N.s('HwProbes')} probes scored in {pk('PicoProbeSeconds')} s."]],
               size=17, color=INK2)
    tw, th = 2.95, 2.4
    t1 = stat_tile(s, 6.75, 1.5, tw, th, f"{pk('PicoSame')}/{pk('PicoTotal')}" if pico else "pending",
                   "scores identical to the computer and the emulator", big_size=32)
    t2 = stat_tile(s, 9.8, 1.5, tw, th, f"{ms} ms" if pico else "pending",
                   f"per check, at {pk('PicoMhz')} MHz", big_size=32)
    t3 = stat_tile(s, 6.75, 4.05, tw, th, f"{pk('PicoArena')} KB" if pico else "pending",
                   f"working memory · program {pk('PicoFlash')} KB", big_size=32)
    t4 = stat_tile(s, 9.8, 4.05, tw, th, "+1 number", "CODA's cost on the chip, no extra work", color=WHITE, fill=BLUE,
                   big_size=32)
    t4.text_frame.paragraphs[1].runs[0].font.color.rgb = WHITE
    if pico_src == "pending":
        flag = box(s, 0.6, 6.3, 6.0, 0.6, "PLACEHOLDER: run in progress. Re-run make_final.py, then this script.",
                   fill=TINT_ORANGE, size=16, line=ORANGE, dash=True)
        tiles_extra = [flag]
    elif pico_src == "provisional":
        tiles_extra = [text(s, 0.6, 6.45, 6.0, 0.4, "Provisional: read from results/boards; re-run make_final.py.",
                            size=14, color=ORANGE)]
    else:
        tiles_extra = []
    anim(s, [[board, blab], [boot, usb], [t1], [t2, t3], [t4] + tiles_extra])
    m33 = hw.get("Cortex-M33 (QEMU), CMSIS-NN")
    notes(s, "[APPROACH · slide 10 · 1:20 · OPTIONAL. If you skip it, say on slide 5: 'The real Pico 2 W gives exactly "
             "the same scores as the computer, and one check takes about " + ms + " milliseconds.']\n"
             "(Before clicking) Finally, the method on a real chip.\n"
             "CLICK 1 (board): This is the Raspberry Pi Pico 2 W, a small, cheap board. Its brain is an Arm "
             "Cortex-M33 microcontroller, the RP2350.\n"
             "CLICK 2: I flashed it myself, that means copying my program onto it: hold the white BOOTSEL button, "
             f"plug in the USB cable, copy the file. Then the laptop sends the {N.s('HwProbes')} probe windows over USB "
             f"and the board sends back the scores. That takes about {pk('PicoProbeSeconds')} seconds.\n"
             f"CLICK 3: Result: {pk('PicoSame')} of {pk('PicoTotal')} scores are identical to the computer's rounded "
             "model and to the emulator, bit for bit. So the emulator results of slide 5 hold on the real chip.\n"
             f"CLICK 4: One check, one window, takes {ms} milliseconds at {pk('PicoMhz')} megahertz. A new window "
             f"arrives once a minute, so the chip is idle almost all the time. The model needs {pk('PicoArena')} "
             f"kilobytes of working memory, and the whole program {pk('PicoFlash')} kilobytes.\n"
             "CLICK 5: And CODA's cost on the chip: one stored number, tau plus q. Nothing extra to compute per "
             "window; the chip just compares the score with a different number.\n"
             f"Q: Why only one real board? The ESP32-S3 and STM32 never arrived. The emulated chips cover them; the "
             f"emulated Cortex-M33 with the same code gives {m33[0]} identical scores and {m33[2]} KB of working "
             "memory.\n"
             "Q: Energy? Not measured. Future work.\n"
             f"Q: Is the timing from the emulator? No. The emulator counts instructions, not time; the real board "
             f"gives the time. It runs about {pk('PicoCyclesPerInstr')} clock cycles per emulated instruction.")

    # =========================================================== 11  EVALUATION: setup and metrics
    s = frame(prs, "Evaluation", f"How I tested: {N.s('Runs')} trained models, {NB} back ends, many probe picks", 11,
              title_size=28)
    tiles = [(f"{ND} datasets", f"{N.s('Machines')} servers (SMD) + NASA satellite & rover"),
             (f"{NM} models", "conv (main), dense, GRU, LSTM"),
             (f"{NB} back ends", "TFLite 8/4-bit, ONNX Runtime, ESP-DL"),
             (f"{N.s('Runs')} runs", f"{N.s('Machines')} machines × {N.s('SeedsMain')} trainings; "
                                     f"{N.s('Draws')} probe picks each")]
    tl = []
    for i, (a, b) in enumerate(tiles):
        tl.append(stat_tile(s, 0.6 + (i % 2) * 3.05, 1.5 + (i // 2) * 1.55, 2.95, 1.42, a, b, big_size=26))
    sp = []
    sp.append(text(s, 0.6, 4.75, 2.4, 0.45, "Shuffled split", size=18, bold=True))
    sp.append(text(s, 0.6, 5.85, 2.4, 0.45, "Time split", size=18, bold=True))
    shades = [0xDCE8F8, 0xB9D1F1, 0x95BAEA, 0x72A3E3, 0x4F8CDC, 0x2A78D6, 0x2163B4, 0x1A4F90]
    order = [3, 0, 6, 2, 7, 1, 5, 4]
    for k in range(8):
        sp.append(shape(s.shapes, MSO_SHAPE.RECTANGLE, 2.9 + k * 0.4, 4.78, 0.38, 0.42,
                        fill=RGBColor.from_string(f"{shades[order[k]]:06X}")))
        sp.append(shape(s.shapes, MSO_SHAPE.RECTANGLE, 2.9 + k * 0.4, 5.88, 0.38, 0.42,
                        fill=RGBColor.from_string(f"{shades[k]:06X}")))
    sp.append(text(s, 2.9, 5.25, 3.3, 0.4, "pieces mixed → no drift", size=16, color=INK2))
    sp.append(text(s, 2.9, 6.35, 3.3, 0.4, "real order → drift", size=16, color=INK2))
    mh = text(s, 6.9, 1.5, 5.9, 0.5, "What I measured", size=22, bold=True, color=BLUE)
    m1 = text(s, 6.9, 2.05, 5.9, 1.1, [[("Excess (main): ", {"bold": True}),
                                        "chip false alarms − computer false alarms, in points. Limit: 1 point (δ)."]],
              size=19)
    m2 = text(s, 6.9, 3.15, 5.9, 0.8, [[("Above-limit share: ", {"bold": True}),
                                        "how often one run or probe pick goes over 1 point."]], size=19)
    m3 = text(s, 6.9, 4.0, 5.9, 0.8, [[("Recall: ", {"bold": True}), "share of real anomalies caught."]], size=19)
    cmp_ = text(s, 6.9, 4.85, 5.9, 1.8, [[("Compared with", {"bold": True, "color": BLUE, "size": 20})],
                                         "B1: copy τ · B2: recalibrate on all data",
                                         f"B2m: recalibrate on the {N.s('MMain')} probes · realignment"], size=18, space=3)
    anim(s, [tl, sp, [mh, m1], [m2, m3], [cmp_]])
    notes(s, "[EVALUATION · slide 11 · 0:50]\n"
             "(Before clicking) How did I test all this?\n"
             f"CLICK 1 (tiles): Three public datasets: {N.s('Machines')} server machines (SMD), and NASA data from a "
             f"satellite (SMAP, {N.s('SmapEntities')} streams) and the Curiosity rover (MSL, {N.s('MslEntities')} "
             "streams). Four model types, seven back ends. One model per machine, trained "
             f"{N.s('SeedsMain')} times with different random starts: {N.s('Runs')} runs. For each run, "
             f"{N.s('Draws')} random picks of the {N.s('MMain')} probes, so luck does not decide.\n"
             "CLICK 2 (two strips): Two ways to split the data. Shuffled: pieces of the data are mixed, so test and "
             "calibration look alike; this tests the 6% promise. Time: the real order is kept, so the machine's "
             "behavior changes over time, called drift; this tests the 'chip close to computer' promise.\n"
             "CLICK 3: The main measure is the excess: the chip's false alarms minus the computer's, in percentage "
             "points. Zero means the chip behaves like the computer. The limit is 1 point.\n"
             "CLICK 4: The above-limit share: how often a single run or probe pick goes over 1 point. And recall: "
             "the share of real anomalies that raise an alarm. A chip that never rings has zero false alarms and is "
             "useless, so recall keeps us honest.\n"
             "CLICK 5: I compare with B1, copy tau; B2, recalibrate on all the calibration data, the best case; B2m, "
             "recalibrate on the same 500 probes; and the realignment fixes.\n"
             "Q: Why the excess, not the rate itself? Public data drift, so even the computer goes above 5%; the "
             "excess isolates what the chip adds.\n"
             f"Q: Confidence intervals? 95% bootstrap over the {N.s('Machines')} machines ({N.s('Boot')} resamples), "
             "in the paper.\n"
             "Q: Why only a 1% allowance? Time. Other values are future work.")

    # =========================================================== 12  EVALUATION: main result
    s = frame(prs, "Evaluation", "CODA stays under the limit; the price is fewer catches at 4-bit", 12,
              title_size=28)
    pic = s.shapes.add_picture(str(figdir / "main_results.png"), Inches(0.45), Inches(1.45), width=Inches(12.4))
    cap = text(s, 0.6, 5.42, 12.2, 0.45, "Left: extra false alarms vs. the computer (points), blue zone = safe. "
                                        "Right: share of anomalies caught (axis from 0.55). "
                                        f"Servers, {N.s('Runs')} runs, real probes.", size=15, color=INK2)
    k1 = text(s, 0.6, 6.0, 3.9, 0.85, [[("Copy τ fails: ", {"bold": True, "color": ORANGE}),
                                        f"+{N.s('Bfourbit')} at 4-bit"]], size=19)
    k2 = text(s, 4.65, 6.0, 4.1, 0.85, [[("CODA: ", {"bold": True, "color": BLUE}),
                                         f"≤ {N.s('CodaViolMax')}% of picks over"]], size=19)
    k3 = text(s, 8.9, 6.0, 3.9, 0.85, [[("Price, 4-bit: ", {"bold": True}),
                                        f"{N.s('RecallCoda')} vs. {N.s('RecallBtwo')} caught"]], size=19)
    anim(s, [[pic, cap], [k1], [k2], [k3]])
    notes(s, "[EVALUATION · slide 12 · 1:10]\n"
             "(Before clicking) The main result, with real normal windows as probes.\n"
             "CLICK 1 (chart): Two pictures. (Left picture) Height: extra false alarms on the chip compared with the "
             "computer, in points. Each group is one back end: 8-bit, 4-bit, and Espressif's ESP-DL. Orange is "
             "copying tau. Gray is B2, recalibrating on all the data, the best case. Green is CODA-J. Blue is CODA. "
             "The dashed line is the 1-point limit; the blue zone below it is safe. Below zero means even fewer false "
             "alarms than the computer. (Right picture) Height: share of anomalies caught; higher is better. This "
             "axis starts at 0.55, to make the gaps visible.\n"
             f"CLICK 2: Copying tau fails at 4 bits, +{N.s('Bfourbit')} points (the cut bar), and with ESP-DL, "
             f"+{N.s('Bespdl')}.\n"
             f"CLICK 3: CODA is below zero on every back end: {N.s('CodaInt')}, {N.s('CodaFour')} and {N.s('CodaEsp')} "
             f"points. It goes over the limit in at most {N.s('CodaViolMax')}% of probe picks. Even B2, full "
             f"recalibration, goes over in {N.s('BtwoViolMin')} to {N.s('BtwoViolMax')}% of runs on 4-bit and ESP-DL, "
             "because test data are noisy.\n"
             f"CLICK 4: The price: at 4 bits CODA catches {N.s('RecallCoda')} of anomalies, against {N.s('RecallBtwo')} "
             f"for full recalibration: {N.s('Recall')} points less. CODA-J, green, keeps the catches of recalibration, "
             "because it uses paired real windows.\n"
             f"Q: How sure is the price? {N.s('Recall')} points, 95% interval {N.ci('RecallCI')}.\n"
             f"Q: Same at alpha = 1%? Yes. Copying adds {N.s('LowBfour')} points at 4 bits; CODA stays between "
             f"{N.s('LowCodaFarMin')} and {N.s('LowCodaFarMax')}% against a bound of {N.s('BoundLowPct')}%.\n"
             "Q (hard): If I have real probes, why not just recalibrate on them? You should: the paper recommends it, "
             "it catches more. CODA is for when the chip maker has no real data (fake probes, slide 9), for keeping "
             "the computer's operating point under drift (next slide), and for stability.\n"
             f"Q: Other models and data? CODA's average excess is below zero in all {N.s('Configs')} configurations, "
             f"satellite and rover data included (at most {N.s('NasaCodaMax')} points).")

    # =========================================================== 13  EVALUATION: drift
    s = frame(prs, "Evaluation", "When the data drift, CODA still holds, by a measured margin", 13, title_size=28)
    pic = s.shapes.add_picture(str(figdir / "drift.png"), Inches(0.45), Inches(1.45), width=Inches(7.3))
    cap = text(s, 0.6, 5.85, 7.2, 0.9, "Height: extra false alarms vs. the computer (points), real time order. "
                                       f"The computer itself already has {N.s('HostFarDrift')}% false alarms.",
               size=15, color=INK2)
    r1 = text(s, 8.15, 1.55, 4.6, 0.9, [[("CODA: ", {"bold": True, "color": BLUE}),
                                         f"within the limit in ≥ {N.s('DriftOK')}% of picks"]], size=20)
    r2 = text(s, 8.15, 2.5, 4.6, 0.9, [[("CODA-J fails ", {"bold": True, "color": AQUA}),
                                        f"on 8-bit ({N.s('DriftJInt')})"]], size=20)
    hon = box(s, 8.15, 3.5, 4.6, 3.2, [[("Honest point", {"color": ORANGE})],
                                       "The proof assumes probe errors are at least as big as real ones.",
                                       f"Measured: {N.s('DomDriftFullMin')}–{N.s('DomDriftFullMax')}% of windows have "
                                       "a bigger error (budget 1%).",
                                       "So here the safety is observed, not proven."],
              fill=TINT_ORANGE, size=21, sub_size=18, sub_color=INK)
    anim(s, [[pic, cap], [r1], [r2], [hon]])
    notes(s, "[EVALUATION · slide 13 · 1:00]\n"
             "(Before clicking) Real machines change over time. That is drift. What happens then?\n"
             "CLICK 1 (chart): Same kind of picture, now keeping the real time order. (Point at the side) Height: "
             "extra false alarms on the chip compared with the computer, in points. Dashed line: the 1-point limit; "
             "blue zone: safe. Groups: the three back ends. Orange: copy tau. Gray: B2m, recalibrate on the 500 "
             f"probes. Green: CODA-J. Blue: CODA. Note: with drift the computer itself already has {N.s('HostFarDrift')}% "
             "false alarms, so we can only test 'chip close to computer'.\n"
             f"CLICK 2: Copying adds {N.s('DriftBfour')} points at 4 bits. CODA stays within the limit in at least "
             f"{N.s('DriftOK')}% of probe picks on every back end.\n"
             f"CLICK 3: CODA-J fails on 8-bit, {N.s('DriftJInt')} points: it assumes probes and test windows look "
             "alike, and drift breaks that.\n"
             "CLICK 4: An honest point. My drift proof assumes the probe errors are at least as big as the real "
             f"errors. I measured it: {N.s('DomDriftFullMin')} to {N.s('DomDriftFullMax')}% of test windows have a "
             "bigger error than q, far above the 1% budget. CODA still stays safe because moving the line up also "
             "removes more of the computer's own alarms than these windows add. So under drift, CODA's safety is "
             "observed in the experiment, not proven by the theorem.\n"
             "Q (hard): Is your assumption true in your own drift experiment? No. Even among windows the computer "
             f"accepts it is {N.s('DomDriftPiMin')}–{N.s('DomDriftPiMax')}%, above 1%. The theorem says what is enough; "
             "the margin is empirical. A test for the condition is future work.\n"
             "Q: Why not let the chip adjust its line online? I tried it (baseline B3): fewer false alarms, but "
             f"catches fall from {N.s('OnlineHostRec')}% to {N.s('OnlineSqRecMin')}–{N.s('OnlineSqRecMax')}%, because "
             "the line rises during long anomalies, and nothing ties it to the computer.\n"
             f"Q: The price under drift? CODA catches {N.s('DriftRecCoda')} against {N.s('DriftRecBtwo')} for full "
             "recalibration at 4 bits.")

    # =========================================================== 14  CONCLUSION
    s = frame(prs, "Conclusion", "Yes for false alarms; the price is fewer catches at 4-bit", 14, title_size=28)
    hdr = text(s, 0.6, 1.5, 7.4, 0.5, "Did the hypothesis hold?", size=22, bold=True, color=BLUE)
    hyp = [("Met", BLUE, f"False alarms ≤ α + δ: CODA {N.s('CodaFarMin')}–{N.s('CodaFarMax')}%, "
                         f"bound {N.s('BoundPct')}% (on average)"),
           ("Partly", MUTED, f"Copying breaks: yes for 4-bit, ESP-DL, LSTM, satellite; not standard 8-bit"),
           ("Partly", MUTED, f"Catches within {N.s('RecallTarget')} points: yes at 8-bit, borderline ESP-DL, "
                             f"no at 4-bit ({N.s('Recall')}); CODA-J: yes")]
    rows, y = [], 2.1
    for tag, col, t_ in hyp:
        rows.append([pill(s, 0.6, y + 0.05, 1.25, 0.55, tag, col, size=17),
                     text(s, 2.05, y, 6.0, 1.0, t_, size=19)])
        y += 1.08
    dev = text(s, 0.6, 5.4, 7.5, 0.8, [[("Changed from the plan: ", {"bold": True}),
                                        "one real board + emulated chips; NASA data instead of SWaT; 4-bit weights "
                                        "only."]], size=17, color=INK2)
    nxt = [text(s, 8.65, 1.5, 4.1, 0.5, "Next", size=22, bold=True, color=BLUE)]
    for j, t_ in enumerate(["A test for the drift assumption", "A guarantee for fake probes",
                            "4-bit models trained for rounding", "Energy on real boards"]):
        nxt.append(text(s, 8.65, 2.1 + j * 0.85, 4.1, 0.8, [[("→ ", {"bold": True, "color": BLUE}), t_]], size=19))
    thanks = text(s, 0.6, 6.25, 12.15, 0.55, "Thank you · github.com/as4193/CODA", size=20, bold=True, color=INK2)
    anim(s, [[hdr] + rows[0], rows[1], rows[2] + [dev], nxt, [thanks]])
    notes(s, "[CONCLUSION · slide 14 · 0:45]\n"
             "(Before clicking) Back to my question: can a chip trust a line set on another computer, with one "
             "small correction?\n"
             f"CLICK 1: For false alarms, yes. With CODA every back end stays between {N.s('CodaFarMin')} and "
             f"{N.s('CodaFarMax')}%, under the bound of {N.s('BoundPct')}%, on average.\n"
             "CLICK 2: Copying the line does break for 4-bit, Espressif's tool, LSTM models and satellite data, but "
             f"not for standard 8-bit (+{N.s('Bint')}), which my proposal expected to break.\n"
             f"CLICK 3: The catch target, within {N.s('RecallTarget')} points of full recalibration: met at 8-bit "
             f"({N.s('RecallInt')} points), borderline on ESP-DL ({N.s('RecallEsp')}, interval {N.ci('RecallEspCI')}), "
             f"missed at 4-bit ({N.s('Recall')}). CODA-J meets it when real windows exist. Changes from my plan: only "
             "the Pico 2 W was a real board, the others were emulated; NASA data replaced SWaT; and 4-bit means "
             "4-bit weights with 8-bit activations.\n"
             "CLICK 4: Next steps: a test for the drift assumption, a guarantee for fake probes, 4-bit models trained "
             "for rounding, and energy on real boards.\n"
             "CLICK 5: Thank you. I am happy to take questions.\n"
             "Q: One-sentence take-away? Do not trust accuracy after shrinking a model: check the false alarms, and "
             "add one measured number per back end.\n"
             "Q: Why NASA and not SWaT? SWaT needs an access request; NASA data are public. With only "
             f"{N.s('NasaBlocksMin')}–{N.s('NasaBlocksMax')} calibration blocks there, those results are weak evidence.\n"
             "Q: Can I check the numbers? Yes: every number in the paper is rebuilt by one script from tracked data.")

    for sl in prs.slides:
        fade_transition(sl)
    out = HERE / ("CODA_final_static.pptx" if static else "CODA_final.pptx")
    prs.save(out)
    print("wrote", out, "| example:", {k: round(v, 3) for k, v in ex.items()}, "| pico:", pico_src)
    return out


if __name__ == "__main__":
    build(static="--static" in sys.argv)
