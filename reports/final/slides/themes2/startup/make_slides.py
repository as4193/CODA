"""Final presentation, theme "Startup": 14 slides, 15 minutes, one-element-at-a-time build animations.

Usage:
  .venv/bin/python reports/final/slides/themes2/startup/make_slides.py            # CODA_startup.pptx
  .venv/bin/python reports/final/slides/themes2/startup/make_slides.py --static   # CODA_startup_static.pptx: final
                                                                                  # state of every slide, no animation
Writes themes2/startup/CODA_startup.pptx and the figures it uses (themes2/startup/figures/).

Same story, numbers and section split as reports/final/slides/make_final_slides.py, redesigned as a product-launch
deck: fewer words on the slides, the secondary text moved into the speaker notes (the presenter still says it).

Numbers: every result on a slide comes from reports/final/gen/ (numbers.tex and the generated tables), written by
experiments/make_final.py. Exceptions (as in the source deck): the example distribution of slide 3 and its
false-alarm rate are computed from one score file (results/scores_blocks/machine-3-11_seed0.npz); the scale example
(97 kg, 102 kg, 100 -> 106 kg) is an illustration. Real Pico 2 W: the \\nPico... macros.

Look: light cool-neutral ground, white cards only where they group things, one signature color (electric indigo =
CODA / our method), one alarm color (hot coral = the chip with the copied threshold, the problem), one neutral
(slate gray = the computer / reference). Avenir Next Heavy headings, Avenir Next Medium/Regular text; the charts use
the same family. Recurring metaphor: the factory scale's alarm line (100 kg -> 106 kg = tau + q).

Section timing (15:00): Intro 0:45 (slide 1) · Problem 3:10 (slides 2-5) · Approach 7:10 (slides 6-10) ·
Evaluation 3:10 (slides 11-13) · Conclusion 0:45 (slide 14).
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
from matplotlib.patches import FancyBboxPatch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
GEN = ROOT / "reports" / "final" / "gen"
sys.path.insert(0, str(ROOT / "src"))
from coda import conformal as cf  # noqa: E402

# ---- palette (defined once). Chart slots indigo + coral pass validate_palette.js --mode light on the white card
# (#ffffff) and on the ground; slate is the deliberate neutral (computer / reference) and is always direct-labelled.
BG = RGBColor(0xF5, 0xF5, 0xF8)         # cool light neutral ground
CARD = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x12, 0x11, 0x2B)        # near-black, a touch of indigo
INK2 = RGBColor(0x4A, 0x4A, 0x63)
SLATE = RGBColor(0x8A, 0x8D, 0xA3)      # the one neutral (computer / reference / quiet text)
LINE = RGBColor(0xE2, 0xE2, 0xEA)
PIN = RGBColor(0xC4, 0xC6, 0xD4)
INDIGO = RGBColor(0x4B, 0x3B, 0xF5)     # signature: CODA
INDIGO_TINT = RGBColor(0xEC, 0xEA, 0xFF)
INDIGO_SOFT = RGBColor(0xC9, 0xC3, 0xFF)
CORAL = RGBColor(0xF2, 0x55, 0x2C)      # alarm: the chip with the copied tau
CORAL_TINT = RGBColor(0xFF, 0xEA, 0xE4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEX = {"ink": "#12112b", "ink2": "#4a4a63", "slate": "#8a8da3", "indigo": "#4b3bf5", "coral": "#f2552c",
       "line": "#e2e2ea", "tint": "#f1efff", "card": "#ffffff"}
F_HEAVY, F_DEMI, F_MED, F_REG = "Avenir Next Heavy", "Avenir Next Demi Bold", "Avenir Next Medium", "Avenir Next"
F_SYM = "Georgia"          # standalone math symbols only (tau as a glyph): Avenir's tau reads like a "T" when large
TOTAL = 14
EXAMPLE = "machine-3-11"
SECTIONS = [("Intro", 5), ("Problem", 20), ("Approach", 50), ("Evaluation", 20), ("Conclusion", 5)]
SW, SH = 13.333, 7.5
L, R = 0.75, 13.333 - 0.75                       # side margins

plt.rcParams.update({"font.family": "Avenir Next", "font.weight": 500, "font.size": 16,
                     "axes.edgecolor": HEX["line"], "axes.labelcolor": HEX["ink2"], "axes.labelweight": 500,
                     "xtick.color": HEX["ink2"], "ytick.color": HEX["ink2"], "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": HEX["card"],
                     "axes.facecolor": HEX["card"], "savefig.facecolor": HEX["card"], "axes.labelsize": 15,
                     "xtick.labelsize": 15, "ytick.labelsize": 15, "axes.unicode_minus": True})


# ------------------------------------------------------------------ numbers from the paper (same reader as the source)
class Macros:
    """\\n<Name> macros of reports/final/gen/numbers.tex, as display strings and floats."""

    def __init__(self, *paths):
        txt = "\n".join(p.read_text() for p in paths)
        self.raw, self.ctx, self.log = {}, "setup", []       # log: (context, macro) for numbers_used.md
        for m in re.finditer(r"\\newcommand\{\\n(\w+)\}\{", txt):
            j, depth = m.end(), 1
            while depth:
                depth += {"{": 1, "}": -1}.get(txt[j], 0)
                j += 1
            self.raw[m.group(1)] = txt[m.end():j - 1]

    def __contains__(self, k):
        return k in self.raw

    def s(self, k):
        self.log.append((self.ctx, k))
        v = self.raw[k]
        if v.startswith("\\ensuremath{") and v.endswith("}"):
            v = v[len("\\ensuremath{"):-1]
        v = v.replace("\\,", " ").replace("{,}", ",")
        return v.replace("-", "−")

    def f(self, k):
        self.log.append((self.ctx, k))
        return float(re.sub(r"[^\d.+-]", "", self.raw[k].replace("{,}", "")))

    def ci(self, k):
        return re.sub(r"\[(.*), (.*)\]", r"\1 to \2", self.s(k)).replace("  ", " ")


N = Macros(GEN / "numbers.tex", GEN / "hero_numbers.tex")     # hero_numbers: the paper's page-1 figure


def table_rows(name):
    rows = []
    for line in (GEN / name).read_text().splitlines():
        line = line.strip()
        if "&" not in line or not line.endswith("\\\\"):
            continue
        if line.startswith(("Back end", "Configuration", "Target")) or "multicolumn" in line:
            continue
        if name != "tab_hw.tex" and "$" not in line:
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
    js = [j for j in (mf._board_summary(p, bdir) for p in paths) if not j["emulated"]]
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
    return d, "provisional"


def pct(x):
    return f"{x * 100:.0f}%"


# ------------------------------------------------------------------ charts: few marks, rounded bars, direct labels
def _aspect(ax):
    """y data units per x data unit that make a corner look circular on paper."""
    fw, fh = ax.figure.get_size_inches()
    p = ax.get_position()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return ((y1 - y0) / (p.height * fh)) / ((x1 - x0) / (p.width * fw))


def rbar(ax, pos, v, thick, color, horizontal, base=0.0, frac=0.32, z=3):
    """A bar from `base` to `v` with rounded corners (circular on paper). Limits must already be set."""
    a = _aspect(ax)
    lo, length = min(base, v), abs(v - base)
    if horizontal:                            # length on x, thickness on y
        rx = min(frac * thick / a, length / 2)
        box = FancyBboxPatch((lo, pos - thick / 2), length, thick, boxstyle=f"round,pad=0,rounding_size={rx}",
                             mutation_aspect=a, fc=color, ec="none", zorder=z)
    else:                                     # length on y, thickness on x
        rx = min(frac * thick, length / (2 * a))
        box = FancyBboxPatch((pos - thick / 2, lo), thick, length, boxstyle=f"round,pad=0,rounding_size={rx}",
                             mutation_aspect=a, fc=color, ec="none", zorder=z)
    ax.add_patch(box)


def tau_text(ax, x, y, s, va="center", **kw):
    """Text whose tau is set in Georgia italic, as on the slides (Avenir's tau reads like a "T")."""
    from matplotlib.transforms import offset_copy
    fig = ax.figure
    before, after = s.split("τ")
    dy = {"center": -0.35, "top": -0.75, "bottom": 0.0}[va] * kw.get("fontsize", 15)
    base = offset_copy(ax.transData, fig, x=0, y=dy, units="points")
    t = ax.text(x, y, before, va="baseline", transform=base, **kw)
    fig.canvas.draw()
    w = t.get_window_extent().width * 72 / fig.dpi
    t2 = ax.text(x, y, "τ", va="baseline", transform=offset_copy(base, fig, x=w, units="points"),
                 **dict(kw, fontfamily="Georgia", fontstyle="italic"))
    fig.canvas.draw()
    w += t2.get_window_extent().width * 72 / fig.dpi
    if after:
        ax.text(x, y, after, va="baseline", transform=offset_copy(base, fig, x=w, units="points"), **kw)


def limit_line(ax, horizontal, at=1.0):
    kw = dict(color=HEX["ink"], ls=(0, (4, 3)), lw=1.6, zorder=4)
    (ax.axvline if horizontal else ax.axhline)(at, **kw)


def fig_shift(path):
    z = np.load(ROOT / "results" / "scores_blocks" / f"{EXAMPLE}_seed0.npz")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(z["fp32/cal"]), 500, replace=False)
    tau = cf.threshold(np.delete(z["fp32/cal"], idx), 0.05)
    host, dev = z["fp32/test_normal"] * 1e3, z["w4a8/test_normal"] * 1e3
    hi = np.quantile(dev, 0.995) * 1.12
    bins = np.linspace(0, hi, 240)
    centers = (bins[1:] + bins[:-1]) / 2
    k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    k /= k.sum()
    fig = plt.figure(figsize=(7.2, 3.95))
    ax = fig.add_axes([0.03, 0.18, 0.94, 0.78])
    for data, col, lab in ((host, HEX["slate"], "computer"), (dev, HEX["coral"], "chip, 4-bit")):
        h, _ = np.histogram(data, bins, density=True)
        h = np.convolve(h, k, mode="same")
        ax.fill_between(centers, h, color=col, alpha=0.9, lw=0, zorder=3)
        i = np.argmax(h)
        left = col == HEX["slate"]
        ax.text(centers[i] - (hi * 0.02 if left else 0), h[i] * (0.9 if left else 1.04), lab,
                ha="right" if left else "center", va="bottom", fontsize=16, fontweight=600, color=HEX["ink"], zorder=5)
    top = ax.get_ylim()[1] * 1.15
    ax.set_ylim(0, top)
    ax.axvline(tau * 1e3, color=HEX["ink"], ls=(0, (4, 3)), lw=1.8, zorder=4)
    tau_text(ax, tau * 1e3, top * 0.97, "  copied τ", va="top", color=HEX["ink"], fontsize=16, fontweight=700)
    ax.set_xlim(0, hi)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlabel("score of a normal window  (higher = more suspicious)", labelpad=8)
    ax.text(0.0, top * 0.5, "how many\nwindows", fontsize=14, color=HEX["slate"], va="center", ha="left")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return dict(host_far=cf.far(z["fp32/test_normal"], tau), b1_far=cf.far(z["w4a8/test_normal"], tau))


def fig_when(path):
    rows = [("8-bit · conv · servers", "Bint"), ("4-bit, trained · servers", "QatB"),
            ("8-bit · conv · satellite", "Bsmap"), ("Espressif tool · servers", "Bespdl"),
            ("8-bit · LSTM · servers", "LstmInt"), ("4-bit · conv · servers", "Bfourbit")]
    assert [N.f(r[1]) for r in rows] == sorted(N.f(r[1]) for r in rows), "slide 4: bars are drawn smallest first"
    labels, vals = [r[0] for r in rows][::-1], [N.f(r[1]) for r in rows][::-1]
    fig = plt.figure(figsize=(7.2, 3.95))
    ax = fig.add_axes([0.37, 0.2, 0.6, 0.7])
    xmax = 14
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(vals) - 0.4)
    for i, v in enumerate(vals):
        fine = i == len(vals) - 1
        rbar(ax, i, min(v, xmax), 0.58, HEX["slate"] if fine else HEX["coral"], True)
        if v > xmax:
            ax.text(xmax - 0.35, i, f"+{v:.1f}", ha="right", va="center", color="white", fontsize=16, fontweight=700,
                    zorder=5)
        else:
            ax.text(max(v, 1) + 0.45, i, f"+{v:.1f}" + ("  fine" if fine else ""), va="center", fontsize=16,
                    color=HEX["ink"], fontweight=700)
    limit_line(ax, True)
    ax.text(1.2, len(vals) - 0.42, "allowance δ = 1 point", fontsize=14, color=HEX["ink"], va="bottom")
    ax.set_yticks(range(len(vals)), labels, fontsize=15)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xticks([0, 5, 10])
    ax.tick_params(axis="x", length=0, colors=HEX["slate"])
    ax.set_xlabel("extra false alarms when the line is copied (points)", labelpad=8)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_probes(path):
    t = probes_table()
    srcs = [("in-domain", "real windows"), ("VAR(1)", "fake: VAR(1)"), ("AR(1)", "fake: crude")]
    coda = [t[("W4A8", s)]["CODA"][0] for s, _ in srcs][::-1]
    aff = [t[("W4A8", s)]["Affine"][0] for s, _ in srcs][::-1]
    labels = [lab for _, lab in srcs][::-1]
    fig = plt.figure(figsize=(7.2, 3.95))
    ax = fig.add_axes([0.25, 0.2, 0.72, 0.74])
    xmin, xmax = -5, 14
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.7, len(srcs) - 0.25)
    ax.axvspan(xmin, 1, color=HEX["tint"], zorder=0, lw=0)
    h = 0.32
    for i in range(len(srcs)):
        for dy, v, col in ((h / 2 + 0.03, aff[i], HEX["slate"]), (-h / 2 - 0.03, coda[i], HEX["indigo"])):
            y = i + dy
            rbar(ax, y, min(v, xmax), h, col, True)
            if v > xmax:
                ax.text(xmax - 0.3, y, f"+{v:.1f}", ha="right", va="center", color="white", fontsize=15,
                        fontweight=700, zorder=5)
            elif v >= 0:
                ax.text(max(v, 1) + 0.3, y, f"+{v:.1f}", va="center", fontsize=15, color=HEX["ink"], fontweight=700)
            else:
                ax.text(v - 0.3, y, f"−{abs(v):.1f}", va="center", ha="right", fontsize=15, color=HEX["ink"],
                        fontweight=700)
    top = len(srcs) - 1
    ax.text(3.0, top - h / 2 - 0.03, "CODA", va="center", fontsize=15, color=HEX["indigo"], fontweight=700)
    ax.text(3.0, top + h / 2 + 0.03, "realignment", va="center", fontsize=15, color=HEX["ink2"], fontweight=700)
    ax.axvline(0, color=HEX["slate"], lw=1, zorder=2)
    limit_line(ax, True)
    ax.text(xmin + 0.3, -0.55, "safe", fontsize=15, color=HEX["indigo"], va="center", fontweight=700)
    ax.text(1.3, -0.55, "limit +1", fontsize=14, color=HEX["ink"], va="center")
    ax.set_yticks(range(len(srcs)), labels, fontsize=15)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xticks([-5, 0, 5, 10])
    ax.tick_params(axis="x", length=0, colors=HEX["slate"])
    ax.set_xlabel("extra false alarms at 4-bit (points)", labelpad=8)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return t


def two_series(path, groups, b1, coda, ymin, ymax, ylabel):
    """Vertical pairs: copy tau (coral) vs CODA (indigo) per back end; values above ymax are cut and labelled."""
    fig = plt.figure(figsize=(7.2, 3.95))
    ax = fig.add_axes([0.13, 0.16, 0.85, 0.8])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(ymin, ymax)
    ax.axhspan(ymin, 1, color=HEX["tint"], zorder=0, lw=0)
    w = 0.3
    for i in range(len(groups)):
        for dx, v, col in ((-w / 2 - 0.03, b1[i], HEX["coral"]), (w / 2 + 0.03, coda[i], HEX["indigo"])):
            x = i + dx
            rbar(ax, x, min(v, ymax), w, col, False)
            if v > ymax:
                ax.text(x, ymax - 0.35, f"+{v:.1f}", ha="center", va="top", color="white", fontsize=13,
                        fontweight=700, zorder=5)
            elif v >= 0:
                ax.text(x, max(v, 1) + 0.3, f"+{v:.1f}", ha="center", va="bottom", fontsize=15, color=HEX["ink"],
                        fontweight=700)
            else:
                ax.text(x, v - 0.3, f"−{abs(v):.1f}", ha="center", va="top", fontsize=15, color=HEX["ink"],
                        fontweight=700)
    ax.axhline(0, color=HEX["slate"], lw=1, zorder=2)
    limit_line(ax, False)
    ax.text(len(groups) - 0.42, 1.2, "limit +1", fontsize=14, ha="right", va="bottom", color=HEX["ink"])
    ax.text(len(groups) - 0.42, ymin + 0.3, "safe", fontsize=15, ha="right", va="bottom", color=HEX["indigo"],
            fontweight=700)
    tau_text(ax, -0.55, ymax - 0.2, "copy τ", va="top", fontsize=15, color=HEX["coral"], fontweight=700)
    ax.text(-0.55, ymax - 0.2 - (ymax - ymin) * 0.085, "CODA", fontsize=15, color=HEX["indigo"], fontweight=700,
            va="top")
    ax.set_xticks(range(len(groups)), groups, fontsize=16)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", length=0, colors=HEX["slate"])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=HEX["line"], lw=0.8, zorder=0)
    fig.savefig(path, dpi=220)
    plt.close(fig)


BACKENDS = ["TFLite INT8 per-channel", "TFLite W4A8", "ESP-DL ESP32-S3"]
GROUPS = ["8-bit", "4-bit", "Espressif"]


def fig_main(path):
    t = main_table()
    two_series(path, GROUPS, [t[k]["B1"][0] for k in BACKENDS], [t[k]["CODA"][0] for k in BACKENDS], -5, 8,
               "extra false alarms (points)")
    return t


def fig_drift(path):
    t = drift_table()
    rows = ["TFLite INT8", "TFLite W4A8", "ESP-DL S3"]
    two_series(path, GROUPS, [t[r]["B1"][0] for r in rows], [t[r]["CODA"][0] for r in rows], -16, 12,
               "extra false alarms (points)")
    return t


# ------------------------------------------------------------------ pptx primitives
def _runs(p, line, size, font, color, spacing=None):
    runs = line if isinstance(line, list) else [(line, {})]
    split = []
    for chunk in runs:       # tau as an italic serif glyph (Avenir's tau reads like "T"); alpha/delta: Avenir Next
        if isinstance(chunk, str):                # Bold inside Heavy text (Avenir Next Heavy has no Greek)
            chunk = (chunk, {})
        heavy = chunk[1].get("font", font) == F_HEAVY
        for part in re.split(r"(τ|[δα]+)", chunk[0]):
            if not part:
                continue
            if part == "τ" and chunk[1].get("font", font) != F_SYM:
                split.append((part, dict(chunk[1], font=F_SYM, italic=True, bold=heavy or chunk[1].get("bold", False)
                                         or chunk[1].get("font", font) == F_DEMI)))
            elif heavy and re.match(r"[δα]", part):
                split.append((part, dict(chunk[1], font=F_REG, bold=True)))
            else:
                split.append((part, chunk[1]))
    for chunk in split:
        r = p.add_run()
        r.text = chunk[0]
        f = r.font
        f.name = chunk[1].get("font", font)
        f.size = Pt(chunk[1].get("size", size))
        f.bold = chunk[1].get("bold", False)
        f.italic = chunk[1].get("italic", False)
        f.color.rgb = chunk[1].get("color", color)
        sp = chunk[1].get("spacing", spacing)
        if sp:
            r.font._element.set("spc", str(int(sp * 100)))


def text(shapes, x, y, w, h, s, size=18, font=F_REG, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         space=4, spacing=None, line_spacing=None):
    tb = shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0)
    tf.margin_top = tf.margin_bottom = Inches(0)
    for i, line in enumerate(s if isinstance(s, list) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _runs(p, line, size, font, color, spacing)
        p.space_after = Pt(space)
        if line_spacing:
            p.line_spacing = line_spacing
    return tb


def shape(shapes, kind, x, y, w, h, fill=None, line=None, lw=1.0, adj=None, dash=False, rot=0):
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


def label(sh, s, size=16, font=F_DEMI, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.05,
          spacing=None):
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, line in enumerate(s if isinstance(s, list) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _runs(p, line, size, font, color, spacing)
    return sh


def rr(shapes, x, y, w, h, fill, radius=0.18, line=None, lw=1.0):
    """Rounded rectangle with a fixed corner radius in inches (same look at every size)."""
    return shape(shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=fill, line=line, lw=lw,
                 adj=min(0.5, radius / min(w, h)))


def card(slide, x, y, w, h, fill=CARD):
    return rr(slide.shapes, x, y, w, h, fill, radius=0.2)


def pill(shapes, x, y, w, h, s, fill, color=WHITE, size=16, font=F_DEMI, spacing=None):
    return label(shape(shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=fill, adj=0.5), s, size=size, font=font,
                 color=color, spacing=spacing)


def dot(shapes, x, y, d, fill, s=None, size=16, color=WHITE, font=F_HEAVY):
    sh = shape(shapes, MSO_SHAPE.OVAL, x, y, d, d, fill=fill)
    if s:
        label(sh, s, size=size, color=color, font=font, margin=0)
    return sh


def hero(shapes, x, y, w, big, small, color=INDIGO, big_size=60, small_size=17, align=PP_ALIGN.LEFT, gap=None,
         small_color=INK2):
    """Big number + one quiet line under it, as one text box."""
    return text(shapes, x, y, w, 2.0, [[(big, {"font": F_HEAVY, "size": big_size, "color": color})],
                                       [(small, {"font": F_MED, "size": small_size, "color": small_color})]],
                align=align, space=gap if gap is not None else 2, line_spacing=0.95)


def chevron(shapes, x, y, s=0.26, color=PIN):
    return shape(shapes, MSO_SHAPE.CHEVRON, x, y, s * 0.75, s, fill=color)


# ------------------------------------------------------------------ flat icons (each a group: one animation)
def chip_icon(slide, x, y, s, text_="", fill=INK, size=14):
    g = slide.shapes.add_group_shape()
    p = s * 0.12
    body = s - 2 * p
    pw = body * 0.11
    for i in range(3):
        c = p + (i + 0.5) * body / 3 - pw / 2
        for (px, py, w_, h_) in ((x + c, y, pw, p * 1.1), (x + c, y + s - p * 1.1, pw, p * 1.1),
                                 (x, y + c, p * 1.1, pw), (x + s - p * 1.1, y + c, p * 1.1, pw)):
            shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, px, py, w_, h_, fill=PIN, adj=0.5)
    b = rr(g.shapes, x + p, y + p, body, body, fill, radius=body * 0.16)
    if text_:
        label(b, text_, size=size, font=F_DEMI, margin=0.01)
    return g


def laptop_icon(slide, x, y, w, glyph="", size=30):
    g = slide.shapes.add_group_shape()
    rr(g.shapes, x + 0.1 * w, y, 0.8 * w, 0.54 * w, INK, radius=0.08 * w)
    scr = rr(g.shapes, x + 0.15 * w, y + 0.05 * w, 0.7 * w, 0.44 * w, INDIGO, radius=0.04 * w)
    rr(g.shapes, x, y + 0.56 * w, w, 0.06 * w, PIN, radius=0.03 * w)
    if glyph:
        label(scr, [[(glyph, {"font": F_SYM, "bold": True})]], size=size, font=F_SYM, margin=0)
        for r in scr.text_frame.paragraphs[0].runs:
            r.font.italic = True
    return g


def squiggle(shapes, x, y, w, h, seed, color, lw=2.0):
    rng = np.random.default_rng(seed)
    n = 12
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


def window_icon(slide, x, y, w, h, seed=0, colors=(INDIGO, SLATE)):
    g = slide.shapes.add_group_shape()
    rr(g.shapes, x, y, w, h, CARD, radius=0.1, line=LINE, lw=1.25)
    for i, c in enumerate(colors):
        squiggle(g.shapes, x + 0.12 * w, y + 0.16 * h + i * 0.38 * h, 0.76 * w, 0.3 * h, seed * 7 + i, c,
                 lw=2.0 if w > 1 else 1.5)
    return g


def server_icon(slide, x, y, w):
    g = slide.shapes.add_group_shape()
    h = 0.26 * w
    for i in range(3):
        yy = y + i * (h + 0.07 * w)
        rr(g.shapes, x, yy, w, h, INK, radius=0.06 * w)
        dot(g.shapes, x + w - 0.2 * w, yy + h / 2 - 0.045 * w, 0.09 * w, INDIGO_SOFT)
        rr(g.shapes, x + 0.1 * w, yy + h / 2 - 0.02 * w, 0.38 * w, 0.04 * w, SLATE, radius=0.02 * w)
    return g


def stats_icon(slide, x, y, w):
    """Three small bars: 'statistics only'."""
    g = slide.shapes.add_group_shape()
    rr(g.shapes, x, y, w, w * 0.78, INDIGO_TINT, radius=0.12 * w)
    for j, hh in enumerate((0.3, 0.5, 0.4)):
        bw = 0.14 * w
        bx = x + 0.2 * w + j * 0.22 * w
        rr(g.shapes, bx, y + 0.64 * w - hh * w, bw, hh * w, INDIGO, radius=0.04 * w)
    return g


# ------------------------------------------------------------------ the scale: a gauge with an alarm line
class Gauge:
    """Horizontal kilogram ruler; alarm lines and readings are placed with `at`."""

    def __init__(self, slide, x0, x1, y, lo=90, hi=110, ticks=(90, 100, 110)):
        self.s, self.x0, self.x1, self.y, self.lo, self.hi = slide, x0, x1, y, lo, hi
        g = slide.shapes.add_group_shape()
        rr(g.shapes, x0, y - 0.06, x1 - x0, 0.12, LINE, radius=0.06)
        for v in ticks:
            text(g.shapes, self.at(v) - 0.6, y + 0.4, 1.2, 0.3, f"{v} kg", size=13, font=F_MED, color=SLATE,
                 align=PP_ALIGN.CENTER)
        self.group = g

    def at(self, v):
        return self.x0 + (v - self.lo) / (self.hi - self.lo) * (self.x1 - self.x0)

    def line(self, v, color, caption, h=1.0, size=14):
        g = self.s.shapes.add_group_shape()
        X = self.at(v)
        rr(g.shapes, X - 0.035, self.y - h / 2 - 0.15, 0.07, h, color, radius=0.035)
        text(g.shapes, X - 1.4, self.y - h / 2 - 0.5, 2.8, 0.32, caption, size=size, font=F_DEMI, color=color,
             align=PP_ALIGN.CENTER)
        return g

    def reading(self, v, color, caption, size=20):
        g = self.s.shapes.add_group_shape()
        X = self.at(v)
        d = 0.3
        shape(g.shapes, MSO_SHAPE.OVAL, X - d / 2, self.y - d / 2, d, d, fill=color, line=CARD, lw=2.5)
        text(g.shapes, X - 1.6, self.y + 0.72, 3.2, 0.4, caption, size=size, font=F_HEAVY, color=color,
             align=PP_ALIGN.CENTER)
        return g


# ------------------------------------------------------------------ slide frame, notes, animation
def frame(prs, section, title, n, dark=False, title_size=38):
    N.ctx = n
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = INDIGO if dark else BG
    if section and title:
        text(s.shapes, L, 0.5, 6, 0.3, section.upper(), size=12, font=F_DEMI, color=WHITE if dark else INDIGO,
             spacing=2.5)
    if title:
        text(s.shapes, L, 0.8, R - L, 0.9, title, size=title_size, font=F_HEAVY, color=WHITE if dark else INK,
             anchor=MSO_ANCHOR.TOP)
    # section progress: five segments sized by the professor's time split, the current one in the signature color
    x, total_w = L, 2.2
    for name, share in SECTIONS:
        w = total_w * share / 100
        cur = name == section
        rr(s.shapes, x, 6.98, max(w - 0.05, 0.06), 0.07,
           (WHITE if cur else INDIGO_SOFT) if dark else (INDIGO if cur else LINE), radius=0.035)
        x += w
    text(s.shapes, L + 2.4, 6.9, 3, 0.25, section or "", size=11, font=F_MED,
         color=INDIGO_SOFT if dark else SLATE)
    text(s.shapes, R - 1.5, 6.88, 1.5, 0.3, f"{n} / {TOTAL}", size=13, font=F_DEMI,
         color=WHITE if dark else INK2, align=PP_ALIGN.RIGHT)
    return s


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def animate(slide, clicks, static=False):
    """One click per group. A group item is a shape ("float in": fade + short rise) or ("out", shape) (fade out).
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

    def fade(parent, spid, direction, dur):
        ae = sub(parent, "animEffect", transition=direction, filter="fade")
        cb = sub(ae, "cBhvr")
        sub(cb, "cTn", id=next(ids), dur=dur)
        sub(sub(cb, "tgtEl"), "spTgt", spid=spid)

    def move(parent, spid, attr, start, dur):
        an = sub(parent, "anim", calcmode="lin", valueType="num")
        cb = sub(an, "cBhvr")
        sub(cb, "cTn", id=next(ids), dur=dur, decel=100000, fill="hold")
        sub(sub(cb, "tgtEl"), "spTgt", spid=spid)
        sub(sub(cb, "attrNameLst"), "attrName").text = attr
        tl = sub(an, "tavLst")
        for tm, val in ((0, start), (100000, f"#{attr}")):
            sub(sub(sub(tl, "tav", tm=tm), "val"), "strVal", val=val)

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
            eff = sub(sub(inner_children, "par"), "cTn", id=next(ids), presetID=10 if out else 42,
                      presetClass="exit" if out else "entr", presetSubtype=0, fill="hold",
                      nodeType="clickEffect" if j == 0 else "withEffect")
            sub(sub(eff, "stCondLst"), "cond", delay=0)
            ch = sub(eff, "childTnLst")
            if out:
                fade(ch, spid, "out", 300)
                visibility(ch, spid, "hidden", 299)
            else:                                   # PowerPoint "Float In": fade + rise
                visibility(ch, spid, "visible", 0)
                fade(ch, spid, "in", 450)
                move(ch, spid, "ppt_x", "#ppt_x", 450)
                move(ch, spid, "ppt_y", "#ppt_y+0.04", 450)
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


def chart_card(slide, figpath, x, y, w=7.7, h=4.85, caption=None):
    """White card holding a chart (7.2 in wide figure, 1 pt = 1 pt) and a one-line axis caption."""
    c = card(slide, x, y, w, h)
    pic = slide.shapes.add_picture(str(figpath), Inches(x + (w - 7.2) / 2), Inches(y + 0.2), width=Inches(7.2))
    items = [c, pic]
    if caption:
        items.append(text(slide.shapes, x + 0.3, y + h - 0.5, w - 0.6, 0.35, caption, size=13, font=F_MED,
                          color=SLATE))
    return items


def write_numbers_used(prs, tables, path):
    """List every paper number of the deck (slide, where, text, macro, value) for the paper-slides check."""
    def walk(shapes):
        for sh in shapes:
            if sh.shape_type == 6:                                  # group
                yield from walk(sh.shapes)
            elif sh.has_text_frame and sh.text_frame.text.strip():
                yield sh.text_frame.text.replace("\n", " / ").replace("\x0b", " ")

    def snippet(v, txt):
        m = re.search(r"(?<![\d.,])(?<!/ )" + re.escape(v) + r"(?!\d|[.,]\d| kg| / \d)", txt)
        if not m:
            return None
        a, b = max(0, m.start() - 45), min(len(txt), m.end() + 45)
        return ("…" if a else "") + txt[a:b].replace("|", "/").strip() + ("…" if b < len(txt) else "")

    slides = {i: (" ¦ ".join(walk(sl.shapes)), sl.notes_slide.notes_text_frame.text.replace("\n", " "))
              for i, sl in enumerate(prs.slides, 1)}
    out = ["# Numbers used in the final deck", "",
           "Generated by `themes2/startup/make_slides.py` together with the deck; do not edit by hand.",
           "Macros are the `\\n<Name>` commands of `reports/final/gen/numbers.tex` and `gen/hero_numbers.tex`.",
           "Where: *slide* = visible text, *chart* = drawn in the slide's chart, *notes* = speaker script or Q&A.",
           "The text column is the first place the value appears, found automatically: for short values (5, 14, "
           "0.9) it can show another occurrence of the same digits, and Where can then be too generous. The Macro "
           "and Value columns are exact: they are logged when the generator reads the macro for that slide.", "",
           "| Slide | Where | Text | Macro | Value |", "|---|---|---|---|---|"]
    seen = set()
    order = sorted(dict.fromkeys(N.log), key=lambda t: (int(str(t[0]).split()[0]) if str(t[0])[0].isdigit() else 0))
    for ctx, k in order:
        if ctx == "setup" or (ctx, k) in seen:
            continue
        seen.add((ctx, k))
        raw = N.raw[k]
        v = raw if not raw.startswith("\\ensuremath") else N.s(k)
        v = v.replace("{,}", ",")
        if isinstance(ctx, str):                                    # chart of slide n
            n = int(ctx.split()[0])
            out.append(f"| {n} | chart | bar / label in the chart | `\\n{k}` | {v} |")
            continue
        vis, nts = slides[ctx]
        core = N.ci(k) if k.endswith("CI") else v.lstrip("+−")
        a, b = snippet(core, vis), snippet(core, nts)
        where = " + ".join(w for w, x in (("slide", a), ("notes", b)) if x) or "used in a computation"
        txt = a or b or ("α = bound − δ; α and α + δ are shown as 5% and 6%" if k == "BoundPct" else "")
        out.append(f"| {ctx} | {where} | {txt} | `\\n{k}` | {v} |")
    out += ["", "## Values read from the generated tables (no macro)", "",
            "| Slide | Where | Source | Value |", "|---|---|---|---|"]
    for ctx, rows in sorted(tables.items(), key=lambda t: int(str(t[0]).split()[0])):
        for src, val in rows:
            n = str(ctx).split()[0]
            out.append(f"| {n} | {'chart' if isinstance(ctx, str) else 'slide/notes'} | {src} | {val} |")
    out += ["", "## Numbers that are not results", "",
            "- δ = 1 point (allowance) and α = 5%: settings of the paper; α is computed as `\\nBoundPct` − δ.",
            "- The scale (97 kg, 102 kg, alarm line 100 kg moved to 106 kg, shifts +4.8 … +6 kg): an illustration.",
            "- 3.14159 written as 3 (slide 3 notes): an illustration of rounding.",
            "- Slide timings in the notes: planning values.",
            "- Makarov, 1982: a reference. Dec 10, 2026: the date of the talk."]
    path.write_text("\n".join(out) + "\n")
    print("wrote", path)


# ------------------------------------------------------------------ slides
def build(static=False, out=None):
    anim = (lambda s, c: animate(s, c, static=static))
    figdir = HERE / "figures"
    figdir.mkdir(exist_ok=True)
    N.log.clear()
    N.ctx = "3 chart"
    ex = fig_shift(figdir / "shift.png")
    N.ctx = "4 chart"
    fig_when(figdir / "when_breaks.png")
    tp = fig_probes(figdir / "probes.png")
    tm = fig_main(figdir / "main_results.png")
    td = fig_drift(figdir / "drift.png")
    N.ctx = "setup"
    hw = hw_table()
    NB = len(table_rows("tab_break.tex"))
    ND = len(re.search(r"Back end & (.*) & AUC", (GEN / "tab_break.tex").read_text()).group(1).split("&"))
    NM = sum(1 for r in table_rows("tab_ablate.tex") if r[0].endswith("AE") or "(default)" in r[0])
    pico, pico_src = pico_numbers()
    def pk(k, d="n/a"):
        if pico_src == "paper" and k in N:
            N.log.append((N.ctx, k))                    # for numbers_used.md
        return pico.get(k, d) if pico else "pending"

    bound = N.f("BoundPct")
    delta = 1                                           # the allowance delta = 1 point (a setting, as in the paper)
    alpha = bound - delta
    A, D, B = f"{alpha:g}%", f"{delta:g}%", f"{bound:g}%"

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)

    # =========================================================== 1  INTRO
    s = frame(prs, "Intro", "", 1)
    text(s.shapes, L, 1.35, 7.5, 1.6, [[("CODA", {"color": INK}), (".", {"color": INDIGO})]], size=110,
         font=F_HEAVY)
    text(s.shapes, L, 3.05, 7.2, 0.6, "Calibrate once. Deploy anywhere.", size=26, font=F_DEMI, color=INK2)
    text(s.shapes, L, 3.75, 6.9, 0.8, "Reliable false-alarm control for quantized anomaly detectors on "
                                      "microcontrollers", size=17, font=F_MED, color=SLATE)
    lap = laptop_icon(s, 8.05, 2.05, 2.2, "τ", size=40)
    fan = []
    for i, yy in enumerate((1.45, 2.55, 3.65)):
        fan.append(chevron(s.shapes, 10.62, yy + 0.32, 0.3))
        fan.append(chip_icon(s, 11.1, yy, 0.9))
        fan.append(dot(s.shapes, 11.82, yy - 0.12, 0.42, CORAL, "?", size=18))
    hook = text(s.shapes, L, 5.0, R - L, 0.6, "Can a chip trust an alarm line set on another computer?",
                size=24, font=F_DEMI, color=INK)
    text(s.shapes, L, 6.05, R - L, 0.6, ["Abdelaziz Saud · PhD, Computer Science · University of Sharjah",
                                         "Topics in Artificial Intelligence · Dr. Hamza Ouarnoughi · Dec 10, 2026"],
         size=13, font=F_MED, color=SLATE, space=1)
    anim(s, [[lap], fan, [hook]])
    notes(s, "[INTRO · slide 1 · 0:45 · whole talk 15:00]\n"
             "(Before clicking) Good afternoon. My project is called CODA: Calibrate Once, Deploy Anywhere. The full "
             "title is: reliable false-alarm control for quantized anomaly detectors on heterogeneous "
             "microcontrollers. I will explain every word of that.\n"
             "CLICK 1 (laptop with tau): Think of a factory scale with an alarm line. On a big computer, I choose "
             "the alarm line for a small AI model. The technical name for this line is the threshold, tau.\n"
             "CLICK 2 (arrows to the chips): Then I copy the model and its line to many small chips. A chip here "
             "is a microcontroller: a tiny, cheap computer that sits next to a machine.\n"
             "CLICK 3 (the question): My question is simple: can the chip trust a line that was set on a different "
             "computer? I will show the problem, my method, how I tested it, and what comes next.\n"
             "TIMING PLAN: Intro slide 1 = 0:45 (5%) · Problem slides 2-5 = 3:10 (21%) · Approach slides 6-10 = "
             "7:10 (48%) · Evaluation slides 11-13 = 3:10 (21%) · Conclusion slide 14 = 0:45 (5%). The small bar "
             "at the bottom of every slide shows the five parts, sized by this split.\n"
             "Q: Why run AI on a microcontroller? The data stay next to the machine, it uses little power, and it "
             "works without a network.\n"
             "Q: What does 'heterogeneous' mean? Many different chips and software tools in one fleet.")

    # =========================================================== 2  PROBLEM: the setting, the scale
    s = frame(prs, "Problem", "A tiny model on a chip rings the alarm", 2)
    y0 = 1.95
    st1 = [window_icon(s, 1.35, y0 + 0.1, 1.6, 1.05, seed=1),
           text(s.shapes, 0.75, y0 + 1.4, 2.8, 0.8, [[("Read a window", {"font": F_DEMI, "size": 18})],
                                                     f"last {N.s('WindowLen')} min of {N.s('Channels')} sensors"],
                size=14, font=F_MED, color=INK2, align=PP_ALIGN.CENTER, space=1)]
    st2 = [chevron(s.shapes, 4.15, y0 + 0.48), chip_icon(s, 5.95, y0, 1.25, "AI", size=20),
           text(s.shapes, 5.17, y0 + 1.4, 2.8, 0.8, [[("Score it", {"font": F_DEMI, "size": 18})],
                                                     "score = how badly it rebuilds the window"],
                size=14, font=F_MED, color=INK2, align=PP_ALIGN.CENTER, space=1)]
    st3 = [chevron(s.shapes, 8.6, y0 + 0.48), pill(s.shapes, 10.05, y0 + 0.3, 1.9, 0.62, "ALARM", CORAL, size=20,
                                                   font=F_HEAVY, spacing=1.5),
           text(s.shapes, 9.6, y0 + 1.4, 2.8, 0.8, [[("Ring", {"font": F_DEMI, "size": 18})], "if score > τ"],
                size=14, font=F_MED, color=INK2, align=PP_ALIGN.CENTER, space=1)]
    sc_card = card(s, L, 4.25, R - L, 2.4)
    tau_t = text(s.shapes, L + 0.4, 4.4, 3.0, 1.9, [[("τ", {"font": F_SYM, "size": 64, "color": INDIGO, "bold": True,
                                                            "italic": True})],
                                                    [("is the alarm line", {"font": F_DEMI, "size": 18})]],
                 color=INK, space=0, line_spacing=0.9)
    gz = Gauge(s, 4.7, 12.0, 5.45)
    al = gz.line(100, INK, "alarm line")
    r97 = gz.reading(97, INDIGO, "97 kg")
    alpha_p = pill(s.shapes, L + 0.4, 6.0, 3.4, 0.42, f"only {A} of normal loads cross it", INDIGO_TINT,
                   color=INDIGO, size=13)
    anim(s, [st1, st2, st3, [sc_card, tau_t, gz.group, al, r97], [alpha_p]])
    notes(s, "[PROBLEM · slide 2 · 0:45]\n"
             "(Before clicking) First, what does the chip do? Three steps.\n"
             f"CLICK 1 (window): A server machine has {N.s('Channels')} sensors, for example CPU load, memory and "
             f"network traffic. Every minute, the chip takes the last {N.s('WindowLen')} minutes of all the signals. "
             "That piece is a window.\n"
             "CLICK 2 (chip): A small AI model squeezes the window and rebuilds it. The technical name is an "
             "autoencoder. The score is the rebuild error: a normal window is easy to rebuild, so the score is low; "
             "a strange window is hard to rebuild, so the score is high.\n"
             "CLICK 3 (alarm): If the score is above a line, tau, the chip raises an alarm.\n"
             "CLICK 4 (the scale): It is like a factory scale with an alarm line at 100 kilos. This normal load "
             "weighs 97, below the line, so no alarm. (Point at the ruler) The ruler is kilos, the dark bar is the "
             "alarm line, the dot is the reading.\n"
             f"CLICK 5 (pill): Tau is chosen on the computer so that only {A} of normal windows go above it. That "
             f"{A} is alpha, the false-alarm rate we promise. A false alarm is an alarm on a normal window. The "
             "method that gives this promise is called conformal calibration. But the promise holds only for the "
             "exact model that set the line.\n"
             "Q: Why an autoencoder? It learns from normal data only, so it needs no labels, and it is tiny "
             f"({N.s('ModelKb')} KB as an 8-bit model).\n"
             "Q: Why 5%? A common setting. I also ran 1% and the picture is the same.")

    # =========================================================== 3  PROBLEM: the shift
    s = frame(prs, "Problem", "Shrinking the model pushes scores up", 3)
    ch = chart_card(s, figdir / "shift.png", L, 1.85)
    rx = 8.85
    gz = Gauge(s, rx + 0.15, R - 0.15, 2.95, ticks=(90, 100, 110))
    al = gz.line(100, INK, "alarm line", h=0.8)
    r97 = gz.reading(97, INDIGO, "97 kg")
    r102 = gz.reading(102, CORAL, "102 kg")
    alarm = pill(s.shapes, R - 1.15, 1.95, 1.15, 0.4, "ALARM", CORAL, size=15, font=F_HEAVY, spacing=1.5)
    assert N.raw["HeroMachine"] == EXAMPLE and abs(ex["b1_far"] * 100 - N.f("HeroFarCopied")) < 0.5
    far3 = N.s("HeroFarCopied") + "%"                   # = Fig. 1(a) of the paper
    big = hero(s.shapes, rx, 4.3, R - rx, far3, f"of this machine's normal windows ring with the "
                                                             f"copied τ. Target: {A}.", color=CORAL, big_size=60)
    auc = text(s.shapes, rx, 6.05, R - rx, 0.6, [[("The usual check, AUC, moves ≤ ", {}), (N.s("AUC"), {}),
                                                  (" on average. It can't see this.", {})]], size=14, font=F_MED, color=SLATE)
    anim(s, [ch, [gz.group, al, r97], [("out", r97), r102, alarm], [big], [auc]])
    notes(s, "[PROBLEM · slide 3 · 0:50]\n"
             "(Before clicking) Here is what goes wrong.\n"
             "CLICK 1 (chart): To fit on a chip, the model's numbers are rounded to small whole numbers. It is like "
             "writing 3.14159 as 3. The technical name is quantization; 4-bit means very coarse rounding. This "
             f"chart is one real server machine ({EXAMPLE}). (Point at the bottom axis) Left to right: the score of "
             "a normal window; further right means more suspicious. (Point at the height) Height: how many windows "
             "got that score. (Point at the gray hill) Gray is the model on the computer. (Point at the coral hill) "
             "Coral is the same model rounded to 4 bits for the chip. (Point at the dashed line) The dashed line is "
             "tau, set with the gray model and copied to the chip. The whole coral hill sits to the right of it.\n"
             "CLICK 2 (scale, 97 kg): Back to the scale. A normal load of 97 kilos, below the 100-kilo line. Fine.\n"
             "CLICK 3 (102 kg, ALARM): But the chip's scale reads about 5 kilos too heavy on every load. The same "
             "97-kilo load now shows 102, and the alarm rings. Nothing is wrong with the machine.\n"
             f"CLICK 4 (big number): With the copied line, {far3} of normal windows raise an alarm on "
             f"this machine, instead of {A}. Over all {N.s('Machines')} machines the average is "
             f"{N.s('BfourbitFar')}%.\n"
             "CLICK 5: And the usual accuracy check does not see it. AUC measures whether anomalies score higher "
             "than normal windows: the order. Rounding moves all scores together, so the order mostly stays: on average, "
             f"AUC changes by at most {N.s('AUC')}. Even in the {N.s('AucSmallRuns')} 4-bit runs where AUC changed "
             f"by less than {N.s('AucSmall')}, false alarms rose by {N.s('AucSmallExcess')} points on average.\n"
             "Q: Is this machine special? Yes, it is an extreme case, chosen because it is easy to see; the paper's "
             "first figure shows the same machine. The next slide shows averages over all machines.\n"
             "Q: Why does rounding move scores up? The rebuild is less exact, so the rebuild error, the score, grows "
             "a little for most windows.")

    # =========================================================== 4  PROBLEM: when it breaks + today's fixes
    s = frame(prs, "Problem", "Fine at standard 8-bit. Broken elsewhere.", 4)
    ch = chart_card(s, figdir / "when_breaks.png", L, 1.85,
                    caption="Each bar: one setting. Length: extra false alarms when τ is copied.")
    rx = 9.0
    qc = card(s, rx - 0.05, 1.85, R - rx + 0.05, 1.7, fill=CORAL_TINT)
    qt = text(s.shapes, rx + 0.25, 2.03, R - rx - 0.45, 1.45,
              [[("A BETTER 4-BIT MODEL?", {"font": F_DEMI, "size": 12, "color": CORAL, "spacing": 2.5})],
               [(f"{N.s('QatBMach')} of {N.s('Machines')} machines", {"font": F_HEAVY, "size": 22, "color": INK})],
               [("still break the limit after training it for rounding", {"font": F_MED, "size": 14,
                                                                          "color": INK2})]], space=5)
    head = text(s.shapes, rx, 3.9, R - rx, 0.4, "TODAY'S FIXES", size=12, font=F_DEMI, color=SLATE, spacing=2.5)
    fixes = []
    for k, (a, b) in enumerate([("Recalibrate every chip", "needs the owner's private data"),
                                ("Realign the scores", "no guarantee")]):
        yy = 4.4 + k * 1.35
        fixes.append([dot(s.shapes, rx, yy + 0.04, 0.5, CORAL_TINT, "×", size=22, color=CORAL),
                      text(s.shapes, rx + 0.7, yy, R - rx - 0.7, 1.2,
                           [[(a, {"font": F_DEMI, "size": 20, "color": INK})],
                            [(b, {"font": F_MED, "size": 16, "color": INK2})]], space=2)])
    fixes[0].insert(0, head)
    anim(s, [ch, [qc, qt], fixes[0], fixes[1]])
    notes(s, "[PROBLEM · slide 4 · 0:55]\n"
             "(Before clicking) One machine is just an example. How general is it?\n"
             "CLICK 1 (chart): Each bar is one setting: how coarse the rounding is, which model, which data. (Point "
             "at the bottom axis) The length is the extra false alarms when we copy tau, in percentage points. "
             f"Plus 1 point means {A} becomes {B}. (Point at the dashed line) The dashed line is a 1-point "
             "allowance that I accept; its name is delta. (Point at the gray bar) To be honest: standard 8-bit "
             f"rounding with my main model on server data is fine: +{N.s('Bint')}. (Point at the coral bars) But it "
             f"breaks on satellite data, +{N.s('Bsmap')}; with Espressif's own tool, +{N.s('Bespdl')}; with an "
             f"LSTM model, +{N.s('LstmInt')} even at 8 bits; and with simple 4-bit rounding, +{N.s('Bfourbit')}. "
             "That bar is cut so the others stay visible.\n"
             "CLICK 2 (coral card): Is simple 4-bit an unfair test? I checked. I trained the 4-bit model for "
             "rounding, so it learns to live with coarse numbers. (Point at the second bar) The extra false alarms "
             f"fall from {N.s('Bfourbit')} to {N.s('QatB')} points. But {N.s('QatBMach')} of {N.s('Machines')} "
             "machines are still over the limit. A better model makes the problem smaller. It does not remove it.\n"
             "CLICK 3 (first fix): What do people do today? One: recalibrate each chip, that is, choose the line "
             "again on the chip's own scores. That needs the owner's real data, which is often private.\n"
             "CLICK 4 (second fix): Two: realign the scores, a simple stretch and slide. That has no guarantee.\n"
             f"Q (hard): Standard 8-bit changes false alarms by only {N.s('Bint')} points, so where is the problem? "
             "For that case there is none, and the paper says so. It appears when the rounding is coarser or "
             f"different: Espressif's tool (+{N.s('Bespdl')}, {N.s('BespdlViol')}% of runs above the allowance), "
             f"recurrent models (+{N.s('GruInt')} to +{N.s('LstmInt')}), satellite data, and 4-bit. AUC shows none "
             "of them. One caveat: on the satellite data the average comes from a minority of runs "
             f"({N.s('BsmapViolMin')} to {N.s('BsmapViolMax')}% of runs are above the allowance; the typical run "
             "is not affected).\n"
             "Q (hard): Is naive 4-bit a strawman? No. Simple 4-bit is what a developer tries first, and I also "
             "tested two stronger 4-bit models. Smarter rounding ranges (clipping) still add "
             f"{N.s('MseB')} points. Training for rounding (quantization-aware fine-tuning) cuts the excess "
             f"{N.s('QatFactor')} times, to {N.s('QatB')} points (95% interval {N.ci('QatBCI')}), but "
             f"{N.s('QatBViol')}% of runs and {N.s('QatBMach')} of {N.s('Machines')} machines stay above the "
             f"allowance, and AUC cannot see it ({N.s('QatAuc')} against {N.s('QatAucHost')} on the computer). CODA "
             f"holds on both models (at most {N.s('WfourCodaViolMax')}% of probe picks over the limit), and with the "
             f"trained model it loses {N.s('QatRecall')} points of catches on average (slide 12). One honest limit: I "
             "fixed the training recipe in advance; in a small test on one machine, longer training removed the "
             "shift, so the size of the 4-bit problem depends on the recipe.")

    # =========================================================== 5  PROBLEM: the question
    s = frame(prs, "Problem", "", 5, dark=True)
    text(s.shapes, L, 1.15, 6, 0.3, "THE QUESTION", size=13, font=F_DEMI, color=INDIGO_SOFT, spacing=3)
    q = text(s.shapes, L, 1.75, 11.4, 3.4,
             [[("Can we set τ once on the computer, add one small correction per chip type, and keep every chip's "
                "false alarms ≤ α + δ, ", {}), ("without the owner's raw data?", {"color": INDIGO_SOFT})]],
             size=40, font=F_HEAVY, color=WHITE, line_spacing=1.02)
    tags = []
    for k, t_ in enumerate([f"α = {A} promised", f"δ = {D} allowance", "no labels, no raw data"]):
        tags.append(pill(s.shapes, L + k * 3.55, 5.45, 3.3, 0.6, t_, WHITE, color=INDIGO, size=17))
    anim(s, [[q], tags])
    notes(s, "[PROBLEM · slide 5 · 0:40]\n"
             "(Before clicking) So here is my research question.\n"
             "CLICK 1 (the question): Can we set the line once on the computer, give each chip type one small "
             "correction measured without labels, and keep every chip's false alarms at most alpha plus delta, even "
             "without the owner's raw data? On the scale: can we fix every scale with one small, measured "
             "adjustment, without weighing the customer's real goods?\n"
             f"CLICK 2 (three pills): In numbers: alpha is {A}, the rate we promise; delta is a {D} allowance for "
             f"the chip; so the target is at most {B}. And the correction may use no labels and no raw data.\n"
             f"Q: Why allow delta at all? A correction measured on a finite sample cannot be exact; delta is the "
             "small price for not having the real data on the chip.\n"
             "Q: What is a 'chip type'? A back end: the tool plus the rounding, for example TFLite 4-bit. The next "
             "slide shows why that is the right unit.")

    # =========================================================== 6  APPROACH: tools, not chips
    s = frame(prs, "Approach", "The chips agree. The tools don't.", 6)
    same_n = (f"{pk('PicoEmuSame')}/{pk('PicoEmuTotal')}" if pico and "PicoEmuSame" in pico
              else f"{N.s('HwArmSame')}/{N.s('HwArmSame')}")
    cA = card(s, L, 1.85, R - L, 1.95)
    tA = text(s.shapes, L + 0.35, 2.05, 5, 0.3, "SAME TOOL · THREE CHIPS", size=12, font=F_DEMI, color=INDIGO,
              spacing=2.5)
    chipsA = [cA, tA]
    for i, (a, b) in enumerate([("Cortex-M33", "emulated"), ("ESP32-S3", "emulated"), ("Pico 2 W", "real board")]):
        xx = L + 0.55 + i * 1.75
        chipsA += [chip_icon(s, xx + 0.25, 2.45, 0.8, "TFLite", size=10),
                   text(s.shapes, xx - 0.25, 3.3, 1.8, 0.4, [[(a, {"font": F_DEMI, "color": INK})],
                                                             [(b, {"color": SLATE})]],
                        size=12, font=F_MED, align=PP_ALIGN.CENTER, space=0, line_spacing=0.9)]
    hA = hero(s.shapes, 7.15, 2.1, 5.3, f"{N.s('HwArmSame')} / {N.s('HwArmSame')}",
              "identical scores on every chip, bit for bit", big_size=50, small_size=16)
    cB = card(s, L, 4.0, R - L, 1.95)
    tB = text(s.shapes, L + 0.35, 4.2, 5, 0.3, "SAME CHIP · TWO TOOLS", size=12, font=F_DEMI, color=CORAL,
              spacing=2.5)
    left_B = [cB, tB, chip_icon(s, L + 0.8, 4.6, 0.95, "S3", size=13),
              pill(s.shapes, L + 2.2, 4.62, 2.4, 0.42, "TFLite (Google)", INK2, size=14),
              pill(s.shapes, L + 2.2, 5.15, 2.4, 0.42, "ESP-DL (Espressif)", CORAL, size=14)]
    hB = hero(s.shapes, 7.15, 4.25, 5.3, f"{N.s('ShiftRatioMin')}–{N.s('ShiftRatioMax')}×",
              "bigger score error with Espressif's tool", color=CORAL, big_size=50, small_size=16)
    concl = pill(s.shapes, L, 6.12, R - L, 0.55, "So: one correction per back end (tool + rounding), shared by all "
                                                 "its chips", INDIGO, size=17)
    anim(s, [chipsA, [hA], left_B, [hB], [concl]])
    notes(s, "[APPROACH · slide 6 · 1:20]\n"
             "(Before clicking) Before building the fix, I asked: does every single chip need its own correction?\n"
             "CLICK 1 (three chips): I ran the real chip program, the firmware, on three chips, all using the same "
             "tool, Google's TFLite. Two chips are emulated: an emulator is a program on my laptop that imitates "
             "the chip instruction by instruction. The third is a real Raspberry Pi Pico 2 W board.\n"
             f"CLICK 2 (big number): Result: on each chip, all {N.s('HwArmSame')} scores are identical to the "
             f"computer's rounded model, bit for bit. On the real Pico too: {same_n}. Same tool, same scores, "
             "whatever the chip.\n"
             "CLICK 3 (one chip, two tools): Now the other way round: one chip, the ESP32-S3, with two tools: "
             "Google's TFLite and Espressif's own tool, ESP-DL.\n"
             f"CLICK 4 (coral number): ESP-DL rounds in its own way. Its error, the score shift, is "
             f"{N.s('ShiftRatioMin')} to {N.s('ShiftRatioMax')} times bigger. Different tool, different scores.\n"
             "CLICK 5 (banner): Scale analogy: all scales from the same factory line have the same error; a scale "
             "from another factory has a different error. So we need one correction per back end. A back end means "
             "the tool plus the rounding, for example TFLite 4-bit. All chips that run it share one correction, and "
             "we can measure it on one chip, or on the computer when the tool has an exact simulator.\n"
             "Q (hard): Why trust emulation? The program is the real one: the Cortex-M33 code is identical to the "
             f"Pico 2 build ({N.s('PicoObjects')} of {N.s('PicoObjects')} files). Scores depend only on whole-number "
             "math, which the emulator runs instruction by instruction. And the real Pico gives the same scores "
             "(slide 10).\n"
             f"Q: And ESP-DL on the chip? On the emulated ESP32-S3 it equals Espressif's simulator in "
             f"{N.s('HwEspDlSame')} of {N.s('HwEspDlSame')} scores.\n"
             "Q: Why not the STM32 and ESP32-S3 boards from the proposal? They never arrived; only the Pico did. The "
             "professor allowed emulation. The paper states this as a deviation.")

    # =========================================================== 7  APPROACH: CODA
    s = frame(prs, "Approach", "CODA: measure once, move the line", 7)
    steps = [("τ", "Set τ once", "on the computer"),
             (N.s("MMain"), f"Send {N.s('MMain')} probes", "unlabeled windows"),
             ("Δ", "Measure the shift", "chip score − computer score"),
             ("τ+q", "Store τ + q", "q: 99% of shifts are below")]
    xs = [L + 0.35 + i * 3.0 for i in range(4)]
    rail = rr(s.shapes, xs[0] + 1.0, 2.38, xs[3] - xs[0], 0.05, LINE, radius=0.025)
    step_shapes = []
    for i, (g_, a, b) in enumerate(steps):
        last = i == 3
        d = dot(s.shapes, xs[i] + 0.55, 1.95, 0.9, INDIGO if last else INDIGO_TINT)
        sym = "τ" in g_
        label(d, [[(g_, {"font": F_SYM if sym else F_HEAVY, "bold": sym, "italic": sym})]],
              size=(22 if len(g_) > 2 else 30) if sym else (30 if g_ == "Δ" else 20), color=WHITE if last else INDIGO, margin=0)
        t_ = text(s.shapes, xs[i] - 0.25, 2.98, 2.5, 0.9, [[(a, {"font": F_DEMI, "size": 18, "color": INK})],
                                                           [(b, {"font": F_MED, "size": 14, "color": SLATE})]],
                  align=PP_ALIGN.CENTER, space=1)
        step_shapes.append([d, t_])
    step_shapes[0].insert(0, rail)
    sc = card(s, L, 4.15, R - L, 2.5)
    gz = Gauge(s, 1.6, 11.9, 5.4)
    old = gz.line(100, CORAL, "copied: 100 kg")
    new = gz.line(106, INDIGO, "chip: 106 kg = τ + q")
    rd_alarm = gz.reading(102, CORAL, "reads 102: alarm")
    rd_ok = gz.reading(102, INK, "reads 102: fine")
    qarrow = label(shape(s.shapes, MSO_SHAPE.RIGHT_ARROW, gz.at(100) + 0.1, 4.76, gz.at(106) - gz.at(100) - 0.2,
                         0.32, fill=INDIGO), "+ q ≈ 6 kg", size=13, font=F_DEMI, margin=0)
    scale_tag = text(s.shapes, L + 0.35, 4.35, 3, 0.3, "THE SCALE", size=12, font=F_DEMI, color=SLATE,
                     spacing=2.5)
    anim(s, [step_shapes[0] + [sc, scale_tag, gz.group, old, rd_alarm], step_shapes[1], step_shapes[2],
             step_shapes[3] + [qarrow],
             [new, ("out", old), ("out", rd_alarm), rd_ok]])
    notes(s, "[APPROACH · slide 7 · 2:00]\n"
             "(Before clicking) This is my method, CODA. Four steps, and I will use the scale all the way.\n"
             "CLICK 1 (step 1 and the scale): Step 1: we set the line tau once, on the computer, with normal data, "
             "as before. On the scale: the alarm line is at 100 kilos, and it is copied to the chip. The chip's "
             "scale reads too heavy, so our 97-kilo load shows 102: alarm.\n"
             f"CLICK 2 (step 2): Step 2: we take {N.s('MMain')} windows without labels. We call them probes. We send "
             "the same probes to the computer model and to the chip's back end. On the scale: we weigh the same "
             "test loads on a reference scale and on the chip's scale.\n"
             "CLICK 3 (step 3): Step 3: for each probe, chip score minus computer score. That difference is the "
             "shift. The shifts are not all the same: on the scale, maybe +4.8, +5.0, +5.1, +5.2, up to +6 kilos.\n"
             "CLICK 4 (step 4 and the arrow): Step 4: we take a high value of the shifts, called q: 99% of the "
             "shifts are below it. Here q is about 6 kilos. The technical name is the 99th percentile.\n"
             "CLICK 5 (the line moves): The chip's line moves up by q: from 100 to 106 kilos. Now the load that "
             "showed 102 no longer rings. In CODA, the chip stores tau plus q. That is all the chip needs: one extra "
             "number per back end. No labels, no data stored on the chip, nothing extra to compute while it runs. "
             f"On the machine of slide 3, false alarms go from {N.s('HeroFarCopied')}% to {N.s('HeroFarCoda')}%.\n"
             "Q: Why 99%? It covers almost all errors; the 1% left over is delta, our allowance.\n"
             f"Q: Where is that {N.s('HeroFarCoda')}% from? The first figure of the paper: the same machine "
             f"({N.raw['HeroMachine']}), 4-bit, {N.s('HeroM')} probes; the bound there is {N.s('HeroTarget')}%.\n"
             f"Q: How many probes do you need? At least {N.s('MinM')} for a 1% allowance, otherwise the 99th "
             f"percentile does not exist. I use {N.s('MMain')}.\n"
             "Q: Why not add the average shift? That is called MeanShift. It fails at 4 bits "
             f"({N.s('MeanShiftFour')} points), because the shift is different for each window.")

    # =========================================================== 8  APPROACH: why it holds
    s = frame(prs, "Approach", f"Why the chip stays under {B}", 8)
    cols = [(f"≤ {A}", "the load is really over the line", "α", INK),
            (f"≤ {D}", "the scale's error is bigger than q", "δ", CORAL),
            (f"≤ {B}", "false alarms on the chip", "α + δ", INDIGO)]
    bw, opw = 3.25, 0.9
    xs = [L + 0.2, L + 0.2 + bw + opw, L + 0.2 + 2 * (bw + opw)]
    groups8 = []
    for i, (big, small, sym, col) in enumerate(cols):
        g = [text(s.shapes, xs[i], 2.05, bw, 1.3, big, size=76, font=F_HEAVY, color=col, align=PP_ALIGN.CENTER),
             text(s.shapes, xs[i], 3.45, bw, 0.9, [[(small, {})], [(sym, {"font": F_DEMI, "color": col})]], size=17,
                  font=F_MED, color=INK2, align=PP_ALIGN.CENTER, space=2)]
        if i:
            g.insert(0, text(s.shapes, xs[i] - opw, 2.2, opw, 1.0, "+" if i == 1 else "=", size=54, font=F_HEAVY,
                             color=SLATE, align=PP_ALIGN.CENTER))
        groups8.append(g)
    best = card(s, L, 5.05, R - L, 1.15, fill=INDIGO_TINT)
    best_t = text(s.shapes, L + 0.4, 5.05, R - L - 0.8, 1.15,
                  [[("Best possible, up to the budget split, ", {"font": F_DEMI, "color": INDIGO}),
                    ("when score and error are known only separately (Makarov, 1982).", {})]], size=18,
                  font=F_MED, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    anim(s, groups8 + [[best, best_t]])
    notes(s, "[APPROACH · slide 8 · 0:50]\n"
             f"(Before clicking) Why can I promise at most {B}? A normal window can only ring the chip's alarm in "
             "two ways.\n"
             "CLICK 1 (first number): Way one: its computer score was already above tau. On the scale: the load "
             f"really is over 100 kilos. Tau was chosen so this happens at most {A} of the time. That is alpha.\n"
             "CLICK 2 (coral number): Way two: the scale's error on this load is bigger than q. q was chosen so "
             f"this happens at most {D} of the time. That is delta.\n"
             "CLICK 3 (indigo number): If neither happens, chip score = computer score plus error, which is at "
             f"most tau plus q: no alarm. So the chance of a false alarm is at most {A} plus {D}: {B}. The "
             "technical name is the union bound.\n"
             "CLICK 4 (card): Can a smarter rule do better? If we know the scores and the errors only separately, "
             "no. A 1982 result by Makarov shows this is the best possible, except for how we split the budget "
             "between the two ways. To do better you need more information, and I built two variants that use "
             "more: CODA-J and CODA-conv.\n"
             "IF ASKED (variants): CODA-J uses real normal windows scored on both models, so it knows each "
             "window's two scores as a pair; it catches as many anomalies as full recalibration, but can fail "
             "when data drift. CODA-conv assumes the error does not grow with the score; it spends no delta, but "
             "that assumption cannot be checked without real data.\n"
             "Two honest points: the promise needs probes that look like the real windows (the technical word is "
             "exchangeable), and it holds on average over random picks of probes. For drifting data there is a "
             "second promise, chip close to computer, which I check on slide 13.\n"
             "Q (hard): You say the union bound is the best, yet CODA-J and CODA-conv beat it? The claim is narrow: "
             "only when score and error are known separately. CODA-J sees them together through paired probes; "
             "CODA-conv assumes they are independent.\n"
             "Q: What does 'on average' mean for one chip? One random pick of probes can be above. A stricter "
             f"version for a single chip (PAC rank) exists and needs at least {N.s('MinMPac')} probes.\n"
             f"Q: Why not always use CODA-J? Under drift it failed: {N.s('DriftJInt')} points on 8-bit, "
             f"{N.s('MachJIntDrift')} of {N.s('Machines')} machines above the allowance. And at 4 bits the error "
             f"grows with the score in {N.s('KendallFourShare')}% of runs, against CODA-conv's assumption; it ends "
             f"{N.s('ConvFour')} points above its own {A} level, still inside the allowance on average.")

    # =========================================================== 9  APPROACH: probes without raw data
    s = frame(prs, "Approach", "No raw data? Fake probes work too.", 9)
    flow = []
    rows9 = [("server", "The owner keeps the raw data", "the factory never ships it"),
             ("stats", "Shares only statistics", "averages, how sensors move together"),
             ("laptop", "The computer makes fake windows", "recipe: VAR(1)")]
    y = 2.0
    line9 = rr(s.shapes, L + 0.43, 2.4, 0.05, 2.6, LINE, radius=0.025)
    for i, (icon, a, b) in enumerate(rows9):
        g = []
        if icon == "server":
            g.append(server_icon(s, L + 0.08, y, 0.75))
        elif icon == "stats":
            g.append(stats_icon(s, L + 0.08, y + 0.04, 0.75))
        else:
            g.append(laptop_icon(s, L + 0.05, y + 0.06, 0.82))
        g.append(text(s.shapes, L + 1.15, y - 0.04, 3.05, 1.0, [[(a, {"font": F_DEMI, "size": 18, "color": INK})],
                                                               [(b, {"font": F_MED, "size": 14, "color": SLATE})]],
                      space=1))
        flow.append(g)
        y += 1.45
    flow[0].insert(0, line9)
    ch = chart_card(s, figdir / "probes.png", 5.1, 1.85, w=R - 5.1,
                    caption="Rows: where the probes come from. Length: extra false alarms at 4-bit. Servers.")
    dv = max(("DriftVarFourViol", "DriftVarEspViol"), key=N.f)
    drift9 = pill(s.shapes, L, 6.26, 4.1, 0.44, f"Drift: ≤ {N.s(dv)}% of picks over the limit",
                  INDIGO_TINT, color=INDIGO, size=13)
    anim(s, flow + [ch, [drift9]])
    cal4 = tp[("W4A8", "in-domain")]["CODA"][0]
    notes(s, "[APPROACH · slide 9 · 1:50]\n"
             "(Before clicking) Where do the probes come from? This matters: the company that builds and ships the "
             "chips often never sees the factory's raw sensor data.\n"
             "CLICK 1 (server): The data owner, the factory, keeps the raw data.\n"
             "CLICK 2 (statistics): It shares only a few statistics: the average of each sensor, how the sensors "
             "move together, and how each minute follows the previous one.\n"
             "CLICK 3 (laptop): From these, the computer makes fake windows. The recipe: each minute is a mix of "
             "the previous minute plus some random noise, tuned to match those statistics. Its name is VAR(1), a "
             "vector autoregression of order 1. CODA then measures the shifts on these fake windows, as before. "
             "CODA needs only realistic errors, not realistic scores. On the scale: to measure a scale's error you "
             "do not need the customer's goods, just test weights of a similar size.\n"
             "CLICK 4 (chart): Does it work? On the server data, yes. (Point at the rows) Each row is a source of probes: real windows; "
             "VAR(1) fake windows; and a cruder fake recipe that only matches each sensor's average and spread. "
             "(Point at the bottom axis) The length is the extra false alarms at 4 bits; the light zone left of the "
             "dashed line is safe. Indigo bars are CODA. Gray bars are realignment, the simple stretch-and-slide fix "
             f"from other papers. CODA with VAR(1) probes: {N.s('VarFour')}, like real windows (−{abs(cal4):.1f}). "
             f"Realignment with crude fake windows: {N.s('AffineAr')}, far outside.\n"
             "CLICK 5 (pill): And the fake probes also held when the data drift: with VAR(1) probes, CODA goes over "
             f"the limit in at most {N.s(dv)}% of probe picks.\n"
             f"Q: Can I use windows from another machine as probes? No. They fail for everyone (CODA "
             f"{N.s('OtherFourbit')} points at 4-bit), because the error depends on the input.\n"
             f"Q: How many probe sources did you try? {N.s('Generators')}, real and fake. {N.s('GeneratorsValid')} "
             f"kept CODA's average excess within the allowance in all {N.s('GeneratorSettings')} settings. Pure "
             f"random noise fails ({N.s('UnifFourbit')} points).\n"
             "Q: Must real probes come from the calibration windows? Real windows kept apart (a reserve pool) give "
             f"the same average, but about twice as many probe picks over the limit ({N.s('HeldFourViol')}% "
             f"against {N.s('CalFourViol')}% at 4-bit).\n"
             "Q: Is this privacy? No formal privacy. It only avoids shipping raw data. And if the data owner has an "
             "exact simulator of the tool, it can simply recalibrate on its own computer.\n"
             "Q: Do synthetic probes work on other datasets? On the rover data (MSL), yes on average (at most "
             f"{N.s('MslVarMax')} points). On the satellite data (SMAP) at 4-bit, no: {N.s('SmapVarFour')} points, "
             f"{N.s('SmapVarFourViol')}% of probe picks over the limit. The reason: most satellite channels are "
             "on/off commands, and plain VAR(1) makes smooth numbers. When I make those fake channels on/off too, "
             f"the average excess is below zero again ({N.s('SmapBinFourViol')}% of picks over). I found this repair after seeing the "
             "failure and tested it only on the NASA data, so it is weaker evidence.\n"
             f"Q: And under drift, in detail? With VAR(1) probes {N.s('DriftVarFourViol')}% (4-bit) and "
             f"{N.s('DriftVarEspViol')}% (ESP-DL) of probe picks go over the limit, so at least "
             f"{N.s('DriftVarOK')}% stay within it. Two sources were weaker: real windows from the reserve pool "
             f"({N.s('DriftHeldFourViol')}% and {N.s('DriftHeldEspViol')}%) and the crude recipe "
             f"({N.s('DriftArFour')}% and {N.s('DriftArEsp')}%).\n"
             "Q: Can you tell good probes from bad without real data? Not reliably yet. A guarantee for fake probes "
             "is future work; today their validity is measured, not proven.\n"
             "Q: Limits? Main model only; measured on three datasets; no proof for fake probes.")

    # =========================================================== 10  APPROACH: real Pico 2 W
    N.ctx = 10
    ms = pk("PicoMs")
    s = frame(prs, "Approach", f"A real Pico 2 W: same scores, {ms} ms" if pico else "A real Pico 2 W: pending", 10)
    bx, by, bw_, bh_ = L + 0.35, 2.55, 4.9, 2.05
    board = s.shapes.add_group_shape()
    rr(board.shapes, bx - 0.32, by + 0.72, 0.45, 0.6, PIN, radius=0.06)                  # USB
    rr(board.shapes, bx, by, bw_, bh_, INK, radius=0.22)
    for k_ in range(14):
        px = bx + 0.3 + k_ * (bw_ - 0.6) / 13 - 0.05
        for py in (by + 0.13, by + bh_ - 0.23):
            shape(board.shapes, MSO_SHAPE.OVAL, px, py, 0.1, 0.1, fill=SLATE)
    mcu = rr(board.shapes, bx + 1.6, by + 0.55, 0.95, 0.95, INDIGO, radius=0.1)
    label(mcu, "RP2350", size=11, font=F_DEMI, margin=0)
    rr(board.shapes, bx + 3.1, by + 0.48, 1.35, 1.1, RGBColor(0x2C, 0x2B, 0x48), radius=0.1)
    shape(board.shapes, MSO_SHAPE.OVAL, bx + 0.55, by + 0.8, 0.42, 0.42, fill=CARD)
    blab = text(s.shapes, L, 4.9, 5.6, 0.7, [[("Raspberry Pi Pico 2 W", {"font": F_DEMI, "color": INK})],
                                             [("real board · Arm Cortex-M33", {"color": SLATE})]], size=15,
                font=F_MED, space=1)
    rx = 7.0
    stats = [(f"{pk('PicoSame')} / {pk('PicoTotal')}" if pico else "pending",
              "scores identical to the computer and the emulator"),
             (f"{ms} ms" if pico else "pending", f"per check at {pk('PicoMhz')} MHz"),
             (f"{pk('PicoArena')} KB" if pico else "pending", f"working memory · program {pk('PicoFlash')} KB")]
    st_shapes = []
    for i, (big, small) in enumerate(stats):
        yy = 1.95 + i * 1.6
        g = [hero(s.shapes, rx, yy, R - rx, big, small, big_size=44, small_size=15)]
        if i:
            g.insert(0, rr(s.shapes, rx, yy - 0.15, R - rx, 0.02, LINE, radius=0.01))
        st_shapes.append(g)
    extra = []
    if pico_src != "paper":
        extra = [text(s.shapes, L, 6.3, 5.8, 0.4, "Provisional: re-run make_final.py." if pico else
                      "PLACEHOLDER: board run pending.", size=13, font=F_DEMI, color=CORAL)]
    esp_real = all(k in N for k in ("EspRealSame", "EspRealTotal", "EspRealMs"))   # real ESP32-S3: after its run
    esp_click, esp_note = [], ""
    if esp_real:
        ec = card(s, L, 5.72, 5.6, 0.95)
        et = text(s.shapes, L + 0.3, 5.72, 5.0, 0.95,
                  [[("ESP32-S3 · second real board", {"font": F_DEMI, "size": 15, "color": INK})],
                   [(f"{N.s('EspRealSame')} / {N.s('EspRealTotal')} identical · {N.s('EspRealMs')} ms per check",
                     {"font": F_MED, "size": 14, "color": INK2})]], space=1, anchor=MSO_ANCHOR.MIDDLE)
        esp_click = [[ec, et]]
        esp_note = (f"CLICK 5 (second board): The same test on a second real board, an ESP32-S3: "
                    f"{N.s('EspRealSame')} of {N.s('EspRealTotal')} scores identical, {N.s('EspRealMs')} "
                    "milliseconds per check.\n")
    anim(s, [[board, blab] + extra] + st_shapes + esp_click)
    m33 = hw.get("Cortex-M33 (QEMU), CMSIS-NN")
    notes(s, "[APPROACH · slide 10 · 1:10]\n"
             "(Before clicking) Finally, the method on a real chip.\n"
             "CLICK 1 (board): This is the Raspberry Pi Pico 2 W, a small, cheap board. Its brain is an Arm "
             "Cortex-M33 microcontroller, the RP2350. I flashed it myself, that means copying my program onto it: "
             "hold the white BOOTSEL button, plug in the USB cable, copy the file. Then the laptop sends the "
             f"{N.s('HwProbes')} probe windows over USB and the board sends back the scores. That takes about "
             f"{pk('PicoProbeSeconds')} seconds.\n"
             f"CLICK 2 (first number): Result: {pk('PicoSame')} of {pk('PicoTotal')} scores are identical to the "
             "computer's rounded model and to the emulator, bit for bit. So the emulator results of slide 6 hold on "
             "the real chip.\n"
             f"CLICK 3 (milliseconds): One check, one window, takes {ms} milliseconds at {pk('PicoMhz')} megahertz. "
             "A new window arrives once a minute, so the chip is idle almost all the time.\n"
             f"CLICK 4 (memory): The model needs {pk('PicoArena')} kilobytes of working memory, and the whole "
             f"program {pk('PicoFlash')} kilobytes. And CODA's cost on the chip: one stored number, tau plus q. "
             "Nothing extra to compute per window; the chip just compares the score with a different number.\n"
             + esp_note +
             "Q: Why only one real board? The ESP32-S3 and STM32 never arrived. The emulated chips cover them; the "
             f"emulated Cortex-M33 with the same code gives {m33[0]} identical scores and {m33[2]} KB of working "
             "memory.\n"
             "Q: Energy? Not measured. Future work.\n"
             "Q: Is the timing from the emulator? No. The emulator counts instructions, not time; the real board "
             f"gives the time. It runs about {pk('PicoCyclesPerInstr')} clock cycles per emulated instruction.")

    # =========================================================== 11  EVALUATION: setup and metrics
    s = frame(prs, "Evaluation", "How I tested it", 11)
    heroes = [(N.s("Runs"), "trained models", f"{N.s('Machines')} machines × {N.s('SeedsMain')} trainings · "
                                               f"{N.s('Draws')} probe picks each"),
              (str(NB), "back ends", "TFLite 8/4-bit, ONNX Runtime, ESP-DL"),
              (str(ND), "datasets", "servers + NASA satellite & rover")]
    hs = []
    for i, (big, unit, sub_) in enumerate(heroes):
        hs.append(text(s.shapes, L + i * 4.0, 1.8, 3.7, 2.0,
                       [[(big, {"font": F_HEAVY, "size": 60, "color": INDIGO})],
                        [(unit, {"font": F_DEMI, "size": 20, "color": INK})],
                        [(sub_, {"font": F_MED, "size": 14, "color": SLATE})]], space=0, line_spacing=0.95))
    mets = [("MAIN MEASURE", "Excess false alarms", "chip − computer, in points.\nLimit: +1 point (δ).", INDIGO),
            ("THE PRICE", "Recall", "share of real anomalies\nthat ring the alarm.", INDIGO),
            ("METHODOLOGY", "Two data splits", f"shuffled: no drift, tests ≤ {B}.\ntime order: real drift.",
             INDIGO)]
    mcards = []
    for i, (h_, tag, body, col) in enumerate(mets):
        x = L + i * 4.0
        c = card(s, x, 4.3, 3.75, 2.05)
        t_ = text(s.shapes, x + 0.35, 4.5, 3.1, 2.0,
                  [[(h_, {"font": F_DEMI, "size": 12, "color": col, "spacing": 2.5})],
                   [(tag, {"font": F_HEAVY, "size": 22, "color": INK})],
                   [(body, {"font": F_MED, "size": 15, "color": INK2})]], space=6)
        mcards.append([c, t_])
    anim(s, [hs] + mcards)
    notes(s, "[EVALUATION · slide 11 · 0:50]\n"
             "(Before clicking) How did I test all this? Methodology first, then what I measured.\n"
             f"CLICK 1 (three numbers): {N.s('Runs')} trained models: one model per server machine, "
             f"{N.s('Machines')} machines, trained {N.s('SeedsMain')} times with different random starts. For each "
             f"run, {N.s('Draws')} random picks of the {N.s('MMain')} probes, so luck does not decide. {NB} back "
             f"ends: tools and rounding settings. {ND} public datasets: the server machines (SMD), and NASA data "
             f"from a satellite (SMAP, {N.s('SmapEntities')} streams) and the Curiosity rover (MSL, "
             f"{N.s('MslEntities')} streams). {NM} model types: conv (the main one), dense, GRU and LSTM.\n"
             "CLICK 2 (excess card): The main measure is the excess: the chip's false alarms minus the computer's, "
             "in percentage points. Zero means the chip behaves like the computer. The limit is +1 point, delta. I "
             "also count how often a single run or probe pick goes over that limit.\n"
             "CLICK 3 (recall card): Recall: the share of real anomalies that raise an alarm. A chip that never "
             "rings has zero false alarms and is useless, so recall keeps us honest.\n"
             f"CLICK 4 (splits card): Two ways to split the data. Shuffled: pieces of the data are mixed, so test and "
             f"calibration look alike; this tests the {B} promise. Time order: the real order is kept, so the "
             "machine's behavior changes over time, called drift; this tests the 'chip close to computer' promise. "
             "I compare with copying tau (B1), recalibrating on all the data (B2, the best case), recalibrating on "
             f"the same {N.s('MMain')} probes (B2m), and the realignment fixes.\n"
             f"Q: Why the excess, not the rate itself? Public data drift, so even the computer goes above {A}; the "
             "excess isolates what the chip adds.\n"
             f"Q: Confidence intervals? 95% bootstrap over the {N.s('Machines')} machines ({N.s('Boot')} "
             "resamples), in the paper.\n"
             f"Q: Why a {D} allowance? It is the user's choice. I also tried 0.5% to 5%: CODA's average excess stays "
             f"below zero, and its 4-bit catches go from {N.s('DeltaHalfRecFour')} to {N.s('DeltaFiveRecFour')}.")

    # =========================================================== 12  EVALUATION: main result
    s = frame(prs, "Evaluation", "CODA stays safe. It catches a bit less.", 12)
    ch = chart_card(s, figdir / "main_results.png", L, 1.85,
                    caption=f"Height: extra false alarms vs. the computer. Servers, {N.s('Runs')} runs.")
    rx = 8.85
    h1 = hero(s.shapes, rx, 1.95, R - rx, f"≤ {N.s('CodaViolMax')}%", "of probe picks go over the limit with CODA",
              big_size=54, small_size=16)
    pc = card(s, rx - 0.05, 4.0, R - rx + 0.05, 2.7, fill=CORAL_TINT)
    pt = text(s.shapes, rx + 0.25, 4.2, R - rx - 0.45, 2.4,
              [[("THE PRICE AT 4-BIT", {"font": F_DEMI, "size": 12, "color": CORAL, "spacing": 2.5})],
               [(f"{N.s('RecallCoda')} vs {N.s('RecallBtwo')}", {"font": F_HEAVY, "size": 30, "color": INK})],
               [("anomalies caught: CODA vs full recalibration", {"font": F_MED, "size": 14, "color": INK2})],
               [(f"−{N.s('Recall')} pts: {N.s('RecallTarget')}-pt target missed",
                 {"font": F_DEMI, "size": 15, "color": CORAL})],
               [(f"Trained 4-bit: −{N.s('QatRecall')} pts, borderline",
                 {"font": F_DEMI, "size": 15, "color": INDIGO})]], space=5)
    anim(s, [ch, [h1], [pc, pt]])
    t4 = tm["TFLite W4A8"]
    notes(s, "[EVALUATION · slide 12 · 1:10]\n"
             "(Before clicking) The main result, on server data with real normal windows as probes.\n"
             "CLICK 1 (chart): (Point at the side) Height: extra false alarms on the chip compared with the "
             "computer, in points. (Point at the groups) Each group is one back end: 8-bit, 4-bit, and Espressif's "
             "ESP-DL. Coral is copying tau. Indigo is CODA. The dashed line is the 1-point limit; the light zone "
             "below it is safe. Below zero means even fewer false alarms than the computer. Copying tau fails at 4 "
             f"bits, +{N.s('Bfourbit')} points (the cut bar), and with ESP-DL, +{N.s('Bespdl')}. CODA is below zero "
             f"on every back end: {N.s('CodaInt')}, {N.s('CodaFour')} and {N.s('CodaEsp')} points.\n"
             f"CLICK 2 (big number): CODA goes over the limit in at most {N.s('CodaViolMax')}% of probe picks. Even "
             f"B2, full recalibration, goes over in {N.s('BtwoViolMin')} to {N.s('BtwoViolMax')}% of runs on 4-bit "
             "and ESP-DL, because test data are noisy.\n"
             f"CLICK 3 (coral card): The price. At 4 bits CODA catches {N.s('RecallCoda')} of anomalies, against "
             f"{N.s('RecallBtwo')} for full recalibration: {N.s('Recall')} points less. My target was within "
             f"{N.s('RecallTarget')} points, so with simple 4-bit it is missed. (Point at the last line) With the 4-bit "
             f"model trained for rounding, from slide 4, the gap is {N.s('QatRecall')} points on average: inside the "
             f"target, but its interval reaches above {N.s('RecallTarget')}, so I call it borderline. At 8-bit the "
             f"target is met ({N.s('RecallInt')} points).\n"
             f"IF ASKED (CODA-J): the variant CODA-J keeps the catches of recalibration ({t4['CODA-J'][2]:.2f} at "
             "4-bit), because it uses paired real windows.\n"
             f"Q: How sure is the price? Simple 4-bit: {N.s('Recall')} points, 95% interval {N.ci('RecallCI')}. "
             f"Trained 4-bit: {N.s('QatRecall')} points, interval {N.ci('QatRecallCI')}: within the target on "
             "average, but the interval crosses it, so borderline.\n"
             f"Q: Same at alpha = 1%? Yes. Copying adds {N.s('LowBfour')} points at 4 bits; CODA stays between "
             f"{N.s('LowCodaFarMin')} and {N.s('LowCodaFarMax')}% against a bound of {N.s('BoundLowPct')}%.\n"
             "Q (hard): If I have real probes, why not just recalibrate on them? You should: the paper recommends "
             "it, it catches more. CODA is for when the chip maker has no real data (fake probes, slide 9), for "
             "keeping the computer's operating point under drift (next slide), and for stability.\n"
             f"Q: Other models and data? CODA's average excess is below zero in all {N.s('Configs')} "
             f"configurations, satellite and rover data included (at most {N.s('NasaCodaMax')} points).")

    # =========================================================== 13  EVALUATION: drift
    s = frame(prs, "Evaluation", "When the data drift, CODA still holds", 13)
    ch = chart_card(s, figdir / "drift.png", L, 1.85,
                    caption="Height: extra false alarms vs. the computer. Real time order.")
    h1 = hero(s.shapes, rx, 1.95, R - rx, f"≥ {N.s('DriftOK')}%", "of probe picks stay within the limit",
              big_size=54, small_size=16)
    hc = card(s, rx - 0.05, 3.3, R - rx + 0.05, 1.6, fill=CORAL_TINT)
    ht = text(s.shapes, rx + 0.25, 3.47, R - rx - 0.45, 1.4,
              [[("HONEST POINT", {"font": F_DEMI, "size": 12, "color": CORAL, "spacing": 2.5})],
               [("Observed, not proven", {"font": F_HEAVY, "size": 20, "color": INK})],
               [(f"{N.s('DomDriftPiMin')}–{N.s('DomDriftPiMax')}% of windows break the proof's assumption "
                 f"(budget: {D}).", {"font": F_MED, "size": 14, "color": INK2})]], space=4)
    fc = card(s, rx - 0.05, 5.05, R - rx + 0.05, 1.65, fill=INDIGO_TINT)
    ft = text(s.shapes, rx + 0.25, 5.22, R - rx - 0.45, 1.45,
              [[("WITH AN ADAPTING LINE", {"font": F_DEMI, "size": 12, "color": INDIGO, "spacing": 2.5})],
               [(f"{N.s('FloorCodaFarMin')}–{N.s('FloorCodaFarMax')}% → {N.s('FloorFarMin')}–{N.s('FloorFarMax')}%",
                 {"font": F_HEAVY, "size": 22, "color": INK})],
               [(f"false alarms under drift. Price: catches fall to {N.s('FloorRecMin')}–{N.s('FloorRecMax')}%.",
                 {"font": F_MED, "size": 14, "color": INK2})]], space=4)
    anim(s, [ch, [h1], [hc, ht], [fc, ft]])
    notes(s, "[EVALUATION · slide 13 · 1:10]\n"
             "(Before clicking) Real machines change over time. That is drift. What happens then?\n"
             "CLICK 1 (chart): Same picture as before, now keeping the real time order. (Point at the side) Height: "
             "extra false alarms on the chip compared with the computer, in points. Same groups, same colors, same "
             "dashed limit. Note: with drift the "
             f"computer itself already has {N.s('HostFarDrift')}% false alarms, so we can only test 'chip close to "
             f"computer'. Copying adds {N.s('DriftBfour')} points at 4 bits (the cut bar); CODA is below the line "
             f"everywhere ({N.s('DriftCodaFour')} at 4 bits).\n"
             f"CLICK 2 (big number): CODA stays within the limit in at least {N.s('DriftOK')}% of probe picks on "
             "every back end.\n"
             f"IF ASKED (CODA-J): it does not hold here: {N.s('DriftJInt')} points on 8-bit, because it assumes "
             "probes and test windows look alike, and drift breaks that.\n"
             "CLICK 3 (honest card): An honest point. My drift proof assumes the probe errors are at least as big "
             f"as the real errors. I measured it: {N.s('DomDriftFullMin')} to {N.s('DomDriftFullMax')}% of test "
             "windows have a bigger error than q. Counting only the windows the computer accepts, which is what "
             f"the proof needs, it is {N.s('DomDriftPiMin')} to {N.s('DomDriftPiMax')}%, still above the {D} "
             "budget. So under drift, CODA's safety is observed in the experiment, not proven by the theorem.\n"
             "IF ASKED (why it still holds): moving the line up also removes more of the computer's own alarms than "
             "these windows add.\n"
             "CLICK 4 (indigo card): One more step. Under drift the chip still rings too often in total, "
             f"{N.s('FloorCodaFarMin')} to {N.s('FloorCodaFarMax')}%, because the computer does too. So I give the "
             "chip a second line that follows its own recent scores, and it rings only above both lines. It rings "
             "only where CODA rings, so CODA's promise carries over. False alarms fall to "
             f"{N.s('FloorFarMin')}–{N.s('FloorFarMax')}%. The price: the second line rises during long anomalies, "
             f"so the chip flags only {N.s('FloorRecMin')} to {N.s('FloorRecMax')}% of the anomaly windows, against "
             f"{N.s('FloorCodaRecMin')} to {N.s('FloorCodaRecMax')}% for CODA alone. It is a different trade-off, "
             "not a free win.\n"
             "Q (hard): Is your assumption true in your own drift experiment? No. Even among windows the computer "
             f"accepts it is {N.s('DomDriftPiMin')}–{N.s('DomDriftPiMax')}%, above 1%. The theorem says what is "
             "enough; the margin is empirical. A test for the condition is future work.\n"
             "Q: Why not just adapt online on the device? I tried it alone (baseline B3). It cuts false alarms, "
             f"but the catches fall from {N.s('OnlineHostRec')}% to {N.s('OnlineSqRecMin')}–"
             f"{N.s('OnlineSqRecMax')}% of anomaly windows, because the line rises during long anomalies. And "
             "nothing ties it to the computer: it goes above the computer's rate plus 1 point in "
             f"{N.s('FloorTrackOverMin')}–{N.s('FloorTrackOverMax')}% of runs. With CODA under it as a floor, that "
             f"is at most {N.s('FloorOverMax')}% of probe picks, with a proof that the chip rings only where CODA "
             f"rings. But the catches stay low: {N.s('FloorLostMin')}–{N.s('FloorLostMax')} points below the "
             "adapting line alone. So: safe against the computer, yes; good catches, not yet.\n"
             "Q: What is the adapting line exactly? One stored number: it goes up a little after each alarm and "
             "down a little otherwise (a quantile tracker). The chip uses the higher of it and tau plus q.\n"
             f"Q: The price under drift? CODA catches {N.s('DriftRecCoda')} against {N.s('DriftRecBtwo')} for full "
             "recalibration at 4 bits.")

    # =========================================================== 14  CONCLUSION
    s = frame(prs, "Conclusion", "Yes, for false alarms.", 14)
    verdict = [("YES", INDIGO, f"False alarms ≤ {B}", f"CODA {N.s('CodaFarMin')}–{N.s('CodaFarMax')}% on every "
                                                      "back end, on average"),
               ("PARTLY", SLATE, "Copying τ breaks", f"4-bit, ESP-DL, LSTM, satellite. Standard 8-bit is fine "
                                                     f"(+{N.s('Bint')})."),
               ("PARTLY", CORAL, f"Catches within {N.s('RecallTarget')} points", f"8-bit: met. 4-bit: missed "
               f"({N.s('Recall')}); trained: borderline ({N.s('QatRecall')}).")]
    vrows = []
    for i, (tag, col, a, b) in enumerate(verdict):
        yy = 1.95 + i * 1.2
        vrows.append([pill(s.shapes, L, yy + 0.08, 1.35, 0.42, tag, col, size=13, spacing=1.5),
                      text(s.shapes, L + 1.65, yy, 5.9, 1.1, [[(a, {"font": F_DEMI, "size": 19, "color": INK})],
                                                              [(b, {"font": F_MED, "size": 15, "color": INK2})]],
                           space=1)])
    nc = card(s, 8.2, 1.85, R - 8.2, 3.55, fill=INDIGO_TINT)
    nt = text(s.shapes, 8.55, 2.1, R - 8.55 - 0.25, 3.2,
              [[("NEXT", {"font": F_DEMI, "size": 12, "color": INDIGO, "spacing": 2.5})]] +
              [[(t_, {})] for t_ in ["A test for the drift assumption", "A guarantee for fake probes",
                                     "Keep the catches under drift", "Energy on real boards"]],
              size=15, font=F_DEMI, color=INK, space=12)
    thanks = text(s.shapes, L, 5.85, R - L, 0.6, [[("Thank you.", {"font": F_HEAVY, "color": INK}),
                                                   ("   github.com/as4193/CODA", {"font": F_MED, "color": INDIGO})]],
                  size=26)
    repro = pill(s.shapes, 8.2, 5.87, R - 8.2, 0.5, "Reproducible: Docker + automatic checks",
                 INDIGO_TINT, color=INDIGO, size=13)
    anim(s, vrows + [[nc, nt], [thanks, repro]])
    notes(s, "[CONCLUSION · slide 14 · 0:45]\n"
             "(Before clicking) Back to my question: can a chip trust a line set on another computer, with one "
             "small correction?\n"
             f"CLICK 1 (YES): For false alarms, yes. With CODA every back end stays between {N.s('CodaFarMin')} and "
             f"{N.s('CodaFarMax')}%, under the bound of {N.s('BoundPct')}%, on average. On the scale: one measured "
             "adjustment per factory line, and the alarm rings only when it should.\n"
             "CLICK 2 (PARTLY, copying): Copying the line does break for 4-bit, Espressif's tool, LSTM models and "
             f"satellite data, but not for standard 8-bit (+{N.s('Bint')}), which my proposal expected to break.\n"
             f"CLICK 3 (PARTLY, catches): The catch target, within {N.s('RecallTarget')} points of full "
             f"recalibration: met at 8-bit ({N.s('RecallInt')} points), borderline on ESP-DL ({N.s('RecallEsp')}, "
             f"interval {N.ci('RecallEspCI')}), missed at simple 4-bit ({N.s('Recall')}), borderline again with the "
             f"trained 4-bit model ({N.s('QatRecall')}, interval {N.ci('QatRecallCI')}). CODA-J meets it when real "
             "windows exist.\n"
             "CLICK 4 (Next): Next steps: a test for the drift assumption, a guarantee for fake probes, keeping the "
             "catches when the line adapts under drift, and energy on real boards.\n"
             "CLICK 5 (thank you): The code is public, and an automatic check rebuilds every number. Thank you. I "
             "am happy to take questions.\n"
             "Q: What changed from your proposal? Only the Pico 2 W was a real board, the others were emulated; "
             "NASA data replaced SWaT; and 4-bit means 4-bit weights with 8-bit activations. The paper lists these "
             "deviations.\n"
             "Q: One-sentence take-away? Do not trust accuracy after shrinking a model: check the false alarms, and "
             "add one measured number per back end.\n"
             "Q: Why NASA and not SWaT? SWaT needs an access request; NASA data are public. With only "
             f"{N.s('NasaBlocksMin')}–{N.s('NasaBlocksMax')} calibration blocks there, those results are weak "
             "evidence.\n"
             "Q: Can I reproduce this? Yes. The repository has a Dockerfile and one script (scripts/reproduce.sh). "
             "They rebuild every table, figure and number of the paper from the tracked run results. On every "
             "change, an automatic check on GitHub rebuilds them and compares the tables and numbers with the "
             "committed ones, byte for byte. The numbers on these slides are read from the same generated file.")

    for sl in prs.slides:
        fade_transition(sl)
    out = Path(out) if out else HERE / ("CODA_startup_static.pptx" if static else "CODA_startup.pptx")
    prs.save(out)
    if not static and HERE in out.parents:
        tables = {"3 chart": [("results/scores_blocks/%s_seed0.npz (example chart; not a paper macro)" % EXAMPLE,
                               "host %.1f%%, copied %.0f%% (the copied value is asserted equal to \\nHeroFarCopied)"
                               % (ex["host_far"] * 100, ex["b1_far"] * 100))],
                  "9 chart": [("tab_probes.tex, W4A8, %s: CODA / Affine" % src, "%+.1f / %+.1f" % (
                      tp[("W4A8", src)]["CODA"][0], tp[("W4A8", src)]["Affine"][0]))
                      for src in ("in-domain", "VAR(1)", "AR(1)")],
                  9: [("tab_probes.tex, W4A8, in-domain, CODA (notes: 'like real windows')", "%+.1f" % cal4)],
                  10: [("tab_hw.tex, Cortex-M33 (QEMU) row: identical, memory (notes)", f"{m33[0]}, {m33[2]} KB")],
                  11: [("tab_break.tex: number of back-end rows / dataset columns", f"{NB} / {ND}"),
                       ("tab_ablate.tex: number of detector rows (notes)", str(NM))],
                  "12 chart": [("tab_main.tex, %s: B1 / CODA" % k, "%+.1f / %+.1f" % (tm[k]["B1"][0], tm[k]["CODA"][0]))
                               for k in BACKENDS],
                  12: [("tab_main.tex, TFLite W4A8, CODA-J recall (notes)", f"{t4['CODA-J'][2]:.2f}")],
                  "13 chart": [("tab_drift.tex, %s: B1 / CODA" % k, "%+.1f / %+.1f" % (td[k]["B1"][0], td[k]["CODA"][0]))
                               for k in ("TFLite INT8", "TFLite W4A8", "ESP-DL S3")]}
        write_numbers_used(prs, tables, HERE.parents[1] / "numbers_used.md")
    print("wrote", out, "| example:", {k: round(v, 3) for k, v in ex.items()}, "| pico:", pico_src)
    return out


if __name__ == "__main__":
    build(static="--static" in sys.argv)
