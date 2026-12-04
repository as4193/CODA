"""Final presentation, keynote layout with selectable color palettes: 14 slides, ~15 minutes, one idea per slide.

Usage:
  .venv/bin/python reports/final/slides/deck/make_slides.py --palette NAME            # CODA_<NAME>.pptx
  .venv/bin/python reports/final/slides/deck/make_slides.py --palette NAME --static   # CODA_<NAME>_static.pptx:
                                                                                         # final state, no animation
  .venv/bin/python reports/final/slides/deck/make_slides.py --list                    # palette names
Writes deck/CODA_<NAME>.pptx and the figures it uses (deck/figures/<NAME>/). Default palette: ink (chosen Dec 4).
Layout, text, numbers, notes and animations are those of themes2/keynote/make_slides.py; only the colors come from
PALETTES (slides and matplotlib figures). The color words in the speaker notes ("jade", "coral", "gray") are replaced
by the palette's own color names.
Story and numbers follow reports/final/slides/make_final_slides.py; secondary text moved into the speaker notes.

Numbers: every number on a slide comes from reports/final/gen/ (numbers.tex and the generated tables), written by
experiments/make_final.py. Exceptions: the example histogram of slide 3 and its false-alarm rate are computed from
one score file (results/scores_blocks/machine-3-11_seed0.npz); the scale example (97 kg, +5 kg, 106 kg) is an
illustration. Real Pico 2 W: read from the \\nPico... macros; if the macros are missing but
results/boards/pico2*_*.json exist, they are read directly (marked "provisional"); otherwise the slide says "pending".

Palette roles: bg, ink (primary text), gray (secondary text), dim (hairlines, ticks), deep (quiet fill: the scale
display), ref (the computer / reference marks), accent (CODA, the fix), problem (the chip / the copied threshold).
"alt" is the inverted ground of the emphasis slide 5 (the research question). Chart pairs accent/problem validated
with the dataviz palette validator (validate_palette.js) in the palette's own mode and surface; body text >= 7:1.

Section timing (15:00): Intro 0:45 (5%) slide 1 · Problem 3:00 (20%) slides 2-5 · Approach 7:30 (50%) slides 6-10 ·
Evaluation 3:00 (20%) slides 11-13 · Conclusion 0:45 (5%) slide 14.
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
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
GEN = ROOT / "reports" / "final" / "gen"
sys.path.insert(0, str(ROOT / "src"))
from coda import conformal as cf  # noqa: E402

# ---- palettes. Each: ground, text, hairline, quiet fill, neutral (computer), accent (CODA), problem (chip / copied tau),
# alt = the inverted ground of slide 5, names = color words used in the speaker notes.
PALETTES = {
    "graphite": dict(   # dark graphite, glacier blue fix, warm salmon problem
        desc="Graphite & Glacier: cool graphite ground, glacier-blue CODA, muted salmon problem",
        bg="#16181C", ink="#F1F3F5", gray="#A9AFB8", dim="#3A3F47", deep="#22262C", ref="#6E7580",
        accent="#4799D2", problem="#D86E5E",
        alt=dict(bg="#EEF0F2", ink="#16181C", gray="#4A515B", accent="#1F6FA8"),
        names=dict(accent="blue", problem="salmon", ref="gray")),
    "ink": dict(        # light warm paper, near-black ink, petrol teal fix, oxblood problem
        desc="Ink & Oxblood: warm paper, near-black ink, petrol-teal CODA, oxblood problem",
        bg="#F7F4EE", ink="#17171A", gray="#4E4C48", dim="#CFC9BE", deep="#ECE7DD", ref="#ABA59A",
        accent="#00769A", problem="#A3302A",
        alt=dict(bg="#17171A", ink="#F7F4EE", gray="#B4AFA5", accent="#4DB3CC"),
        names=dict(accent="teal", problem="red", ref="gray")),
    "forest": dict(     # very dark green-black, sage fix, copper problem
        desc="Midnight Forest: green-black ground, sage CODA, copper problem",
        bg="#0E1411", ink="#EEF2EC", gray="#A8B4AC", dim="#2F3A34", deep="#18211C", ref="#5F6D65",
        accent="#4BA882", problem="#C9772F",
        alt=dict(bg="#EDF0EA", ink="#0E1411", gray="#47524B", accent="#2D7A5A"),
        names=dict(accent="sage", problem="copper", ref="gray")),
    "slate": dict(      # cool light slate, ink-navy type, plum fix, ember problem
        desc="Slate & Ember: cool slate-gray ground, ink-navy type, plum CODA, ember problem",
        bg="#E7EAEE", ink="#141A24", gray="#404A57", dim="#C2C8D0", deep="#D8DDE3", ref="#99A2AE",
        accent="#74357F", problem="#B9461A",
        alt=dict(bg="#141A24", ink="#E7EAEE", gray="#A9B1BD", accent="#C597CF"),
        names=dict(accent="plum", problem="ember", ref="gray")),
    "carbon": dict(     # monochrome + one: carbon black, white fix, vermilion is the only color (the problem)
        desc="Carbon & Vermilion: black and white type, greys; vermilion is the only color and marks the problem",
        bg="#0C0C0D", ink="#F2F2F2", gray="#A6A6A6", dim="#3A3A3A", deep="#1A1A1B", ref="#5C5C5C",
        accent="#FFFFFF", problem="#E5452E",
        alt=dict(bg="#F2F2F2", ink="#0C0C0D", gray="#4A4A4A", accent="#0C0C0D"),
        names=dict(accent="white", problem="vermilion", ref="gray")),
}


def _arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


if "--list" in sys.argv:
    print("\n".join(f"{k:10s} {v['desc']}" for k, v in PALETTES.items()))
    sys.exit(0)
PAL_NAME = _arg("--palette", "ink")
PAL = PALETTES[PAL_NAME]


def rgb(h):
    return RGBColor.from_string(h.lstrip("#").upper())


BG, INK, GRAY, DIM, DEEP, REF = (rgb(PAL[k]) for k in ("bg", "ink", "gray", "dim", "deep", "ref"))
ACCENT, PROBLEM = rgb(PAL["accent"]), rgb(PAL["problem"])
# ---- emphasis slide 5: the inverted ground
L_BG, L_INK, L_GRAY, L_ACCENT = (rgb(PAL["alt"][k]) for k in ("bg", "ink", "gray", "accent"))


REG = "Avenir Next"
MED = REG            # PowerPoint for Mac only resolves the regular/bold faces reliably by family name
DEMI = "bold"        # sentinel: Avenir Next with the bold flag (= Avenir Next Bold)
HEX = {k: PAL[k] for k in ("ink", "gray", "dim", "ref", "accent", "problem", "bg")}
TOTAL = 14
EXAMPLE = "machine-3-11"

plt.rcParams.update({"font.family": ["Avenir Next"], "font.size": 20, "text.color": HEX["ink"],
                     "axes.edgecolor": HEX["dim"], "axes.labelcolor": HEX["gray"], "xtick.color": HEX["gray"],
                     "ytick.color": HEX["gray"], "axes.spines.top": False, "axes.spines.right": False,
                     "axes.facecolor": "none", "figure.facecolor": "none", "savefig.facecolor": "none",
                     "axes.labelsize": 20, "xtick.labelsize": 19, "ytick.labelsize": 19, "axes.linewidth": 1.2,
                     "xtick.major.width": 1.2, "ytick.major.width": 1.2, "xtick.major.size": 0, "ytick.major.size": 0,
                     "xtick.major.pad": 8, "ytick.major.pad": 10})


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
    emu = [j for j in js if "n_identical_to_qemu_m33" in j]
    if emu:
        d["PicoEmuSame"] = str(sum(j["n_identical_to_qemu_m33"] for j in emu))
        d["PicoEmuTotal"] = str(sum(j["m_vs_qemu_m33"] for j in emu))
    return d, "provisional"


# ------------------------------------------------------------------ figures: transparent layers, 1 pt = 1 pt on slide
def save_layers(fig, axes, layers, stem):
    """One transparent PNG per layer, same geometry, so the layers stack exactly on the slide.
    Layer 0 also carries the axes; later layers only their own marks."""
    every = [a for layer in layers for a in layer]
    paths = []
    for k, arts in enumerate(layers):
        keep = set(map(id, arts))
        for a in every:
            a.set_visible(id(a) in keep)
        for ax in axes:
            ax.set_axis_on() if k == 0 else ax.set_axis_off()
        p = stem.parent / f"{stem.name}_{k}.png"
        fig.savefig(p, dpi=200, transparent=True)
        paths.append(p)
    plt.close(fig)
    return paths


def example_scores():
    z = np.load(ROOT / "results" / "scores_blocks" / f"{EXAMPLE}_seed0.npz")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(z["fp32/cal"]), 500, replace=False)
    tau = cf.threshold(np.delete(z["fp32/cal"], idx), 0.05)
    return z, tau


SHIFT_AX = (0.1, 0.25, 0.88, 0.57)       # axes boxes (figure fractions); the slides align annotations to them
MAIN_AX = (0.14, 0.24, 0.72, 0.66)


def fig_shift(stem, w, h):
    """Slide 3: computer scores (gray), chip scores (coral), copied tau (white dashed). 3 layers."""
    z, tau = example_scores()
    host, dev = z["fp32/test_normal"] * 1e3, z["w4a8/test_normal"] * 1e3
    bins = np.linspace(0, np.quantile(dev, 0.995) * 1.1, 46)
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes(SHIFT_AX)
    _, _, ph = ax.hist(host, bins, color=HEX["ref"])
    _, _, pd = ax.hist(dev, bins, color=HEX["problem"])
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.02)
    hc, dc = np.median(host), np.median(dev)
    lh = ax.text(hc, top * 1.08, "computer", ha="center", va="bottom", fontsize=22, color=HEX["gray"])
    ld = ax.text(dc, top * 0.62, "chip, 4-bit", ha="center", va="bottom", fontsize=22, color=HEX["ink"])
    tl = ax.axvline(tau * 1e3, ymin=0, ymax=1.0, color=HEX["ink"], ls=(0, (4, 3)), lw=2.2)
    tt = ax.text(tau * 1e3, top * 1.08, "copied τ", ha="center", va="bottom", fontsize=22, color=HEX["ink"],
                 fontweight="bold")
    lh.set_position((np.quantile(host, 0.01) - 0.05, top * 0.55))
    lh.set_ha("right")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_xlabel("score of a normal window (× 0.001)", labelpad=10)
    ax.set_ylabel("number of windows", labelpad=8)
    ax.set_xlim(0, bins[-1])
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    paths = save_layers(fig, [ax], [list(ph) + [lh], list(pd) + [ld], [tl, tt]], stem)
    return paths, dict(host_far=cf.far(z["fp32/test_normal"], tau), b1_far=cf.far(z["w4a8/test_normal"], tau))


def hbar_cut(ax, y, v, xmax, color, h=0.56):
    """Horizontal bar; a value beyond xmax is drawn to the edge with a small break mark."""
    b = ax.barh(y, min(v, xmax), h, color=color, zorder=3)[0]
    arts = [b]
    if v > xmax:
        for dx in (-0.9, -0.6):
            arts.append(ax.plot([xmax + dx - 0.12, xmax + dx + 0.12], [y - h / 2 - 0.06, y + h / 2 + 0.06],
                                color=HEX["bg"], lw=3.5, zorder=4, solid_capstyle="butt")[0])
    return arts


def fig_when(stem, w, h):
    """Slide 4: extra false alarms when tau is copied, five settings. Layer 0: axes + the fine case; layer 1: the rest."""
    rows = [("8-bit, standard", "Bint"), ("8-bit, satellite data", "Bsmap"), ("Espressif's own tool", "Bespdl"),
            ("8-bit, LSTM model", "LstmInt"), ("4-bit", "Bfourbit")]
    xmax = 14
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0.25, 0.25, 0.73, 0.69))
    n = len(rows)
    lay0, lay1 = [], []
    for i, (lab, key) in enumerate(rows):
        y = n - 1 - i
        v = N.f(key)
        fine = i == 0
        arts = hbar_cut(ax, y, v, xmax, HEX["ref"] if fine else HEX["problem"])
        txt = f"+{N.s(key)}" + ("   fine" if fine else "")
        if v > xmax:
            arts.append(ax.text(xmax - 1.3, y, txt, ha="right", va="center", fontsize=22, color=HEX["bg"],
                                fontweight="bold", zorder=5))
        else:
            arts.append(ax.text(max(v, 1) + 0.3, y, txt, ha="left", va="center", fontsize=22, color=HEX["ink"],
                                fontweight="bold"))
        (lay0 if fine else lay1).extend(arts)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1], fontsize=21)
    ax.tick_params(axis="y", colors=HEX["ink"])
    ax.axvline(1, color=HEX["ink"], ls=(0, (4, 3)), lw=1.8, zorder=4)
    ax.text(1.25, n - 0.45, "allowance δ = 1", fontsize=19, color=HEX["gray"], va="bottom")
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 5, 10])
    ax.set_ylim(-0.55, n - 0.05)
    ax.set_xlabel("extra false alarms after copying τ (percentage points)", labelpad=10)
    return save_layers(fig, [ax], [lay0, lay1], stem)


def fig_probes(stem, w, h):
    """Slide 9: CODA's extra false alarms at 4-bit by probe source. Layers: real; VAR(1); crude fake + other machine."""
    t = probes_table()
    srcs = [("in-domain", "real windows"), ("VAR(1)", "fake: VAR(1)"), ("AR(1)", "fake: crude"),
            ("other machine", "another machine")]
    xmin, xmax = -5, 17
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0.20, 0.30, 0.78, 0.64))
    n = len(srcs)
    layers = [[], [], []]
    for i, (key, lab) in enumerate(srcs):
        y = n - 1 - i
        v = t[("W4A8", key)]["CODA"][0]
        b = ax.barh(y, v, 0.56, color=HEX["accent"] if v <= 1 else HEX["problem"], zorder=3)[0]
        s = f"{v:+.1f}".replace("-", "−")
        if v > 1:
            s += "   fails"
        tx = ax.text(v + (0.3 if v > 0 else -0.3), y, s, ha="left" if v > 0 else "right", va="center", fontsize=22,
                     color=HEX["ink"], fontweight="bold")
        layers[min(i, 2)] += [b, tx]
    ax.axvline(0, color=HEX["dim"], lw=1.2, zorder=2)
    ax.axvline(1, color=HEX["ink"], ls=(0, (4, 3)), lw=1.8, zorder=4)
    ax.text(1.25, n - 0.45, "limit δ = 1", fontsize=19, color=HEX["gray"], va="bottom")
    ax.text(xmin + 0.2, n - 0.45, "safe side", fontsize=19, color=HEX["gray"], va="bottom")
    ax.set_yticks(range(n), [s[1] for s in srcs][::-1], fontsize=21)
    ax.tick_params(axis="y", colors=HEX["ink"])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(xmin, xmax)
    ax.set_xticks([-5, 0, 5, 10, 15])
    ax.set_xticklabels(["−5", "0", "5", "10", "15"])
    ax.set_ylim(-0.55, n - 0.05)
    ax.set_xlabel("CODA's extra false alarms at 4-bit (percentage points)", labelpad=10)
    return save_layers(fig, [ax], layers, stem), t


BACKENDS = [("TFLite INT8 per-channel", "8-bit"), ("TFLite W4A8", "4-bit"), ("ESP-DL ESP32-S3", "Espressif\nESP-DL")]


def fig_main(stem, w, h):
    """Slide 12: copy tau (coral) vs CODA (jade) per back end. Layer 0: axes + copy tau; layer 1: CODA."""
    t = main_table()
    b = [t[k] for k, _ in BACKENDS]
    ymin, ymax = -5, 9
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes(MAIN_AX)
    x = np.arange(3)
    bw = 0.3
    lay = [[], []]
    for j, (key, col, name) in enumerate([("B1", HEX["problem"], "copy τ"), ("CODA", HEX["accent"], "CODA")]):
        for i, r in enumerate(b):
            v = r[key][0]
            xx = x[i] + (j - 0.5) * (bw + 0.06)
            lay[j].append(ax.bar(xx, min(v, ymax), bw, color=col, zorder=3)[0])
            s = f"{v:+.1f}".replace("-", "−")
            if v > ymax:
                lay[j].append(ax.text(xx, ymax + 0.3, s, ha="center", va="bottom", fontsize=20, color=HEX["ink"],
                                      fontweight="bold", clip_on=False))
                for dy in (-1.2, -1.7):
                    lay[j].append(ax.plot([xx - bw / 2 - 0.02, xx + bw / 2 + 0.02], [ymax + dy - 0.15, ymax + dy + 0.15],
                                          color=HEX["bg"], lw=3.5, zorder=4)[0])
            else:
                lay[j].append(ax.text(xx, (1.3 if 0 <= v < 1 else v + 0.25) if v >= 0 else v - 0.25, s, ha="center",
                                      va="bottom" if v >= 0 else "top", fontsize=20, color=HEX["ink"],
                                      fontweight="bold"))
        # direct series label next to the ESP-DL group
    lay[0].append(ax.text(x[1] + 0.45, 7.6, "copy τ", ha="center", fontsize=22, color=HEX["problem"],
                          fontweight="bold"))
    lay[1].append(ax.text(x[2] + 0.3, -4.6, "CODA", ha="center", fontsize=22, color=HEX["accent"],
                          fontweight="bold"))
    ax.axhline(0, color=HEX["dim"], lw=1.2, zorder=2)
    ax.axhline(1, color=HEX["ink"], ls=(0, (4, 3)), lw=1.8, zorder=4)
    ax.text(2.68, 1, "limit\nδ = 1", fontsize=19, color=HEX["gray"], va="center", clip_on=False)
    ax.set_xticks(x, [g for _, g in BACKENDS], fontsize=20)
    ax.tick_params(axis="x", colors=HEX["ink"])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([-4, 0, 4, 8])
    ax.set_yticklabels(["−4", "0", "4", "8"])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("extra false alarms (points)", labelpad=8)
    return save_layers(fig, [ax], lay, stem), t


# ------------------------------------------------------------------ pptx: text and shapes
def _runs(p, line, size, font, color):
    runs = line if isinstance(line, list) else [(line, {})]
    for chunk in runs:
        if isinstance(chunk, str):
            chunk = (chunk, {})
        r = p.add_run()
        r.text = chunk[0]
        f = r.font
        name = chunk[1].get("font", font)
        f.name = REG if name == DEMI else name
        f.size = Pt(chunk[1].get("size", size))
        f.bold = name == DEMI
        f.italic = False
        f.color.rgb = chunk[1].get("color", color)
        if chunk[1].get("spc"):
            r._r.get_or_add_rPr().set("spc", str(chunk[1]["spc"]))


def text(slide, x, y, w, h, s, size=24, font=REG, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space=0,
         line_spacing=None, shapes=None):
    tb = (shapes or slide.shapes).add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(s if isinstance(s, list) and (not s or not isinstance(s[0], tuple)) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _runs(p, line, size, font, color)
        p.space_after = Pt(space)
        if line_spacing:
            p.line_spacing = line_spacing
    return tb


def _plain(sh):
    sh.shadow.inherit = False
    eff = sh._element.find(".//" + qn("a:effectRef"))
    if eff is not None:
        eff.set("idx", "0")
    return sh


def shape(shapes, kind, x, y, w, h, fill=None, line=None, lw=2.0, adj=None, dash=None):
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
            sh.line.dash_style = dash
    if adj is not None:
        sh.adjustments[0] = adj
    return _plain(sh)


def line(shapes, x1, y1, x2, y2, color=GRAY, lw=2.0, dash=None, arrow=False, round_cap=True):
    c = shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(lw)
    if dash:
        c.line.dash_style = dash
    ln = c.line._get_or_add_ln()
    if round_cap:
        ln.set("cap", "rnd")
    if arrow:
        te = etree.SubElement(ln, qn("a:tailEnd"))
        te.set("type", "triangle")
        te.set("w", "med")
        te.set("len", "med")
    return _plain(c)


def fill_text(sh, s, size=24, font=DEMI, color=INK):
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, s, size, font, color)
    return sh


# ------------------------------------------------------------------ pptx: line drawings (few strokes, grouped)
def chip(slide, x, y, s, color=GRAY, lw=1.75, label=None, label_color=INK, label_size=18):
    """Microcontroller: a square body and two pins per side."""
    g = slide.shapes.add_group_shape()
    p = 0.16 * s
    b = shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x + p, y + p, s - 2 * p, s - 2 * p, line=color, lw=lw, adj=0.12)
    for f in (0.36, 0.64):
        c = p + f * (s - 2 * p)
        line(g.shapes, x + c, y, x + c, y + p, color, lw)
        line(g.shapes, x + c, y + s - p, x + c, y + s, color, lw)
        line(g.shapes, x, y + c, x + p, y + c, color, lw)
        line(g.shapes, x + s - p, y + c, x + s, y + c, color, lw)
    if label:
        fill_text(b, label, size=label_size, color=label_color)
    return g


def laptop(slide, x, y, w, label=None, color=GRAY, label_color=ACCENT, label_size=40):
    g = slide.shapes.add_group_shape()
    scr = shape(g.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x + 0.1 * w, y, 0.8 * w, 0.54 * w, line=color, lw=2, adj=0.05)
    line(g.shapes, x, y + 0.6 * w, x + w, y + 0.6 * w, color, 2.5)
    if label:
        fill_text(scr, label, size=label_size, color=label_color)
    return g


def scale_drawing(slide, x, y, w):
    """Factory platform scale: a crate, the platform, a post and the display. Returns (group, display rect)."""
    g = slide.shapes.add_group_shape()
    shape(g.shapes, MSO_SHAPE.RECTANGLE, x + 0.32 * w, y, 0.36 * w, 0.3 * w, line=GRAY, lw=2)       # crate
    line(g.shapes, x + 0.32 * w, y + 0.15 * w, x + 0.68 * w, y + 0.15 * w, DIM, 2)
    line(g.shapes, x, y + 0.33 * w, x + w, y + 0.33 * w, INK, 3)                                     # platform
    line(g.shapes, x + 0.5 * w, y + 0.33 * w, x + 0.5 * w, y + 0.45 * w, GRAY, 2)                   # post
    disp = (x + 0.14 * w, y + 0.45 * w, 0.72 * w, 0.27 * w)
    return g, disp


def display(slide, d, reading, color=INK, size=44):
    sh = shape(slide.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, *d, fill=DEEP, line=DIM, lw=1.25, adj=0.18)
    return fill_text(sh, reading, size=size, color=color)


# ------------------------------------------------------------------ LAYOUT SYSTEM (every slide uses it)
# Page 13.333 x 7.5 in. Margins: 0.75 left/right, 0.55 top, 0.5 bottom. 12 columns, 0.25 in gutter.
# Vertical rhythm (fixed y, inches): section label 0.55 · title 0.85 · body 1.85 to 5.75 · takeaway rule 5.97,
# takeaway text 6.10 · footer "n / N" 6.75 (ends at 7.0 = page minus bottom margin).
# Spacing scale: S1 0.12 (label to its element) · S2 0.25 (items of one group) · S3 0.5 (between groups).
# Type: title 40 · in-body heading 32 · body 24 · labels 22 (minimum) · takeaway 24 · big numbers HERO 88 / MID 60.
# Templates: A visual left + text right (text block centered on the visual) · B metric row (numbers in equal column
# spans, label directly under, left edges aligned) · C chart (cols 1-12, or 1-8 + one annotation column 9-12)
# · D statement. Content slides end in the takeaway band; the slide's message is always there.
PAGE_W, PAGE_H = 13.333, 7.5
ML, MR, MT, MB = 0.75, 0.75, 0.55, 0.5
NCOL, GUT = 12, 0.25
COLW = (PAGE_W - ML - MR - (NCOL - 1) * GUT) / NCOL          # 0.757 in
Y_SEC, Y_TITLE, Y_BODY, Y_BODY_END = 0.55, 0.85, 1.85, 5.75
Y_RULE, Y_TAKE, Y_FOOT = 5.97, 6.10, 6.75
BODY_H = Y_BODY_END - Y_BODY
S1, S2, S3 = 0.12, 0.25, 0.5
TITLE_PT, HEAD_PT, BODY_PT, LABEL_PT, TAKE_PT = 40, 32, 24, 22, 24
HERO, MID = 88, 60


def cx(c):
    """Left edge of column c (1-based)."""
    return ML + (c - 1) * (COLW + GUT)


def cr(c):
    """Right edge of column c."""
    return cx(c) + COLW


def span(c1, c2):
    """Width of columns c1..c2 including the gutters between them."""
    return cr(c2) - cx(c1)


def num_h(size):
    """Height of a one-line big-number box; the label box starts right below it."""
    return size / 72 * 1.18


_FONT_FILE = "/System/Library/Fonts/Avenir Next.ttc"


def text_w(s, size, bold=False):
    """Rendered width (in) of a one-line string in Avenir Next (for leader lines and operators)."""
    try:
        from PIL import ImageFont
        f = ImageFont.truetype(_FONT_FILE, int(size * 10), index=0 if bold else 7)
        return f.getlength(s) / 720
    except Exception:
        return len(s) * size / 72 * (0.62 if bold else 0.55)


def line_h(size):
    """Line height (in) LibreOffice/PowerPoint give Avenir Next at single spacing (ascent + descent)."""
    try:
        from PIL import ImageFont
        a, d = ImageFont.truetype(_FONT_FILE, 1000, index=7).getmetrics()
        return size / 72 * (a + d) / 1000
    except Exception:
        return size / 72 * 1.37


def n_lines(s, size, width, bold=False):
    """Greedy word-wrap line count of one paragraph."""
    words, lines, cur = s.split(" "), 1, ""
    for w in words:
        trial = (cur + " " + w).strip()
        if cur and text_w(trial, size, bold) > width:
            lines, cur = lines + 1, w
        else:
            cur = trial
    return lines


def drw(sh):
    """Mark a shape as part of a drawing or chart: exempt from column snapping (not from the margins)."""
    sh.name = "drw " + sh.name
    return sh


def frame(prs, section, title, n, light=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = L_BG if light else BG
    gray = L_GRAY if light else GRAY
    text(s, cx(1), Y_SEC, span(1, 6), 0.25, [(section.upper(), {"spc": 300})], size=13, font=DEMI,
         color=gray).name = "section"
    if title:
        text(s, cx(1), Y_TITLE, span(1, 12), 0.7, title, size=TITLE_PT, font=DEMI,
             color=L_INK if light else INK).name = "title"
    text(s, cx(11), Y_FOOT, span(11, 12), 0.25, f"{n} / {TOTAL}", size=13, font=MED, color=gray,
         align=PP_ALIGN.RIGHT).name = "footer"
    return s


def takeaway(s, runs):
    """The takeaway band: a static hairline over cols 1-12 and one sentence, same place on every content slide."""
    drw(line(s.shapes, cx(1), Y_RULE, cr(12), Y_RULE, DIM, 1.0, round_cap=False)).name = "rule"
    tb = text(s, cx(1), Y_TAKE, span(1, 12), 0.45, runs if isinstance(runs, list) else [(runs, {})],
              size=TAKE_PT, font=MED, color=INK)
    tb.name = "takeaway"
    return tb


def text_h(lines, size, width, space=0):
    """Height needed by a list of plain-string paragraphs at `size` in a box `width` wide."""
    lines = lines if isinstance(lines, list) else [lines]
    return sum(n_lines(l, size, width) for l in lines) * line_h(size) + (len(lines) - 1) * space / 72


def stat(s, c1, c2, y, value, label, size, color, label_h=None, label_color=None):
    """A big number and its label directly under it, both left-aligned on column c1."""
    label_h = label_h or text_h(label, LABEL_PT, span(c1, c2))
    nb = text(s, cx(c1), y, span(c1, c2), num_h(size), value, size=size, font=DEMI, color=color)
    lb = text(s, cx(c1), y + num_h(size), span(c1, c2), label_h, label, size=LABEL_PT, color=label_color or GRAY)
    return nb, lb


def check_layout(prs, content):
    """Grid audit, run at build. Returns a list of violation strings (empty = clean)."""
    emu = 914400
    edges = sorted({round(cx(c), 3) for c in range(1, NCOL + 1)} | {round(cr(c), 3) for c in range(1, NCOL + 1)})
    bad, titles = [], {}
    for i, sl in enumerate(prs.slides, 1):
        names = [sh.name for sh in sl.shapes]
        for sh in sl.shapes:
            x, y = sh.left / emu, sh.top / emu
            w, h = sh.width / emu, sh.height / emu
            if sh.shape_type == 9 or sh.name.startswith("Connector") or "Connector" in sh.name:
                x, w = min(x, x + w), abs(w)
            if x < ML - 0.02 or x + w > PAGE_W - MR + 0.02 or y < MT - 0.02 or y + h > PAGE_H - MB + 0.02:
                bad.append(f"slide {i}: '{sh.name}' outside margins ({x:.2f},{y:.2f},{x + w:.2f},{y + h:.2f})")
            exempt = sh.name.startswith("drw") or sh.shape_type in (6, 13)   # group, picture
            if not exempt and min(abs(x - e) for e in edges) > 0.02:
                bad.append(f"slide {i}: '{sh.name}' left edge {x:.3f} not on a column edge")
            if sh.has_text_frame and sh.text_frame.text.strip() and sh.text_frame.word_wrap:
                need = 0
                for para in sh.text_frame.paragraphs:
                    runs = para.runs
                    if not runs:
                        continue
                    sz = max(r.font.size.pt for r in runs)
                    bold = all(r.font.bold for r in runs)
                    lh_ = num_h(sz) if sz >= MID else line_h(sz)        # big numbers: digits, no descenders
                    need += n_lines("".join(r.text for r in runs), sz, w, bold) * lh_
                    need += (para.space_after.pt if para.space_after is not None else 0) / 72
                if need > h + 0.1:
                    bad.append(f"slide {i}: '{sh.name}' text needs {need:.2f} in, box is {h:.2f} in "
                               f"('{sh.text_frame.text[:40]}')")
                if sh.name in ("takeaway", "title") and need > line_h(TAKE_PT if sh.name == "takeaway"
                                                                     else TITLE_PT) * 1.5:
                    bad.append(f"slide {i}: {sh.name} wraps to more than one line")
            if sh.name == "title":
                titles[i] = (round(x, 3), round(y, 3), round(w, 3), round(h, 3),
                             sh.text_frame.paragraphs[0].runs[0].font.size.pt)
        if i in content:
            if "takeaway" not in names:
                bad.append(f"slide {i}: no takeaway band")
            else:
                tk = [sh for sh in sl.shapes if sh.name == "takeaway"][0]
                if abs(tk.left / emu - cx(1)) > 0.02 or abs(tk.top / emu - Y_TAKE) > 0.02:
                    bad.append(f"slide {i}: takeaway not at the band position")
            if i not in titles:
                bad.append(f"slide {i}: no title")
    if len(set(titles.values())) > 1:
        bad.append(f"titles differ in position/size: {titles}")
    return bad


# ------------------------------------------------------------------ pptx: notes, animation


NOTE_WORDS = [(re.compile(rf"\b{w}\b"), PAL["names"][r]) for w, r in (("jade", "accent"), ("coral", "problem"),
                                                                         ("gray", "ref"))]


def notes(slide, s):
    for pat, word in NOTE_WORDS:
        s = pat.sub(word, s)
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
        sub(cb, "cTn", id=next(ids), dur=700)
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
                visibility(ch, spid, "hidden", 699)
            else:
                visibility(ch, spid, "visible", 0)
                fade(ch, spid, "in")
    for name, evt in (("prevCondLst", "onPrev"), ("nextCondLst", "onNext")):
        cond = sub(sub(seq, name), "cond", evt=evt, delay=0)
        sub(sub(cond, "tgtEl"), "sldTgt")
    slide.element.append(timing)


def fade_transition(slide):
    tr = etree.Element(f"{{{P}}}transition", spd="slow")
    etree.SubElement(tr, f"{{{P}}}fade")
    t = slide.element.find(f"{{{P}}}timing")
    if t is not None:
        t.addprevious(tr)
    else:
        slide.element.append(tr)


def pct(x):
    return f"{x * 100:.0f}%"


def pic(slide, path, x, y, w):
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))


# ------------------------------------------------------------------ slides
def build(static=False):
    anim = (lambda s, c: animate(s, c, static=static))
    figdir = HERE / "figures" / PAL_NAME
    figdir.mkdir(parents=True, exist_ok=True)
    SH = (span(1, 8), BODY_H)                      # template C: chart cols 1-8, annotation cols 9-12
    shift_p, ex = fig_shift(figdir / "shift", *SH)
    WH = (span(1, 12), BODY_H)                     # template C: full width
    when_p = fig_when(figdir / "when_breaks", *WH)
    PROBE_Y = Y_BODY + 0.6                         # under the probe-source flow row
    PH = (span(1, 12), Y_BODY_END - PROBE_Y)
    probes_p, _ = fig_probes(figdir / "probes", *PH)
    MH = (span(1, 8), BODY_H)
    main_p, _ = fig_main(figdir / "main_results", *MH)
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
    # special: name block cols 1-7, drawing cols 8-12 centered on it, question and byline on the grid rows
    text(s, cx(1), Y_BODY - 0.2, span(1, 7), num_h(132), "CODA", size=132, font=DEMI, color=INK)
    text(s, cx(1), Y_BODY - 0.2 + num_h(132), span(1, 7), line_h(30), "Calibrate once. Deploy anywhere.", size=30,
         color=GRAY)
    lw_ = 2.1
    ly = Y_BODY - 0.2 + (num_h(132) + line_h(30)) / 2 - (0.6 * lw_ + S1 + 0.4) / 2
    lap = drw(laptop(s, cx(8), ly, lw_, "τ", label_size=44))
    lap_l = drw(text(s, cx(8) + lw_ / 2 - 1.4, ly + 0.6 * lw_ + S1, 2.8, 0.4, "set on the computer", size=20, color=GRAY,
                     align=PP_ALIGN.CENTER))
    fan = []
    csz = 0.7
    chip_x = cr(12) - 0.45 - csz
    mid_y = ly + 0.27 * lw_
    for k in (-1, 0, 1):
        yy = mid_y + k * 1.0 - csz / 2
        fan.append(drw(line(s.shapes, cx(8) + lw_ + 0.12, mid_y, chip_x - 0.12, yy + csz / 2, DIM, 1.5)))
        fan.append(drw(chip(s, chip_x, yy, csz)))
        fan.append(drw(text(s, chip_x + csz + 0.08, yy + 0.02, 0.37, 0.6, "?", size=32, font=DEMI, color=PROBLEM)))
    hook = text(s, cx(1), Y_BODY + 3.0, span(1, 12), 0.6, "Can a chip trust an alarm line set on another computer?",
                size=30, font=MED, color=PROBLEM)
    drw(line(s.shapes, cx(1), Y_RULE, cr(12), Y_RULE, DIM, 1.0, round_cap=False)).name = "rule"
    text(s, cx(1), Y_TAKE - 0.03, span(1, 10), 0.6, ["Abdelaziz Saud · PhD, Computer Science · University of Sharjah",
                                                    "1501830 Topics in Artificial Intelligence · Dr. Hamza Ouarnoughi "
                                                    "· Dec 10, 2026"], size=16, color=GRAY, space=2)
    anim(s, [[lap, lap_l], fan, [hook]])
    notes(s, "[INTRO · slide 1 · 0:45 · whole talk 15:00]\n"
             "(Before clicking) Good afternoon. My project is called CODA. It means: Calibrate Once, Deploy Anywhere. "
             "The full title: reliable false-alarm control for quantized anomaly detectors on heterogeneous "
             "microcontrollers.\n"
             "CLICK 1 (laptop with tau): Think of a factory scale with an alarm line. On a big computer, I choose the "
             "alarm line for an AI model. The technical name for this line is the threshold, tau.\n"
             "CLICK 2 (lines to three chips): Then I copy the model and the line to many small chips. A chip here is "
             "a microcontroller: a tiny, cheap computer that sits next to a machine.\n"
             "CLICK 3 (coral question): My question is simple: can the chip trust a line that was set on a "
             "different computer? I will show the problem, my method, how I tested it, and what is next.\n"
             "TIMING PLAN: Intro 0:45 (5%) · Problem slides 2-5 = 3:00 (20%) · Approach slides 6-10 = 7:30 (50%) · "
             "Evaluation slides 11-13 = 3:00 (20%) · Conclusion slide 14 = 0:45 (5%).\n"
             "Q: Why run AI on a microcontroller? The data stay next to the machine, it uses little power, and it "
             "works without a network.\n"
             "Q: What is 'heterogeneous'? Many different chips and tools in one fleet.")

    # =========================================================== 2  PROBLEM: the alarm line (scale metaphor)
    s = frame(prs, "Problem", "Every alarm has a line", 2)
    # template A: scale cols 1-6, text cols 7-12 centered on the drawing
    sw = 4.3
    vis_h = 0.72 * sw + S1 + 0.4                                         # drawing + its caption
    sx, sy = cx(1) + 0.45, Y_BODY + (BODY_H - vis_h) / 2
    sc, d = scale_drawing(s, sx, sy, sw)
    drw(sc)
    r97 = drw(display(s, d, "97 kg"))
    sc_l = drw(text(s, d[0], d[1] + d[3] + S1, d[2], 0.4, "alarm line: 100 kg", size=LABEL_PT, color=GRAY,
                    align=PP_ALIGN.CENTER))
    mid = sy + vis_h / 2
    t1 = text(s, cx(7), mid - 0.78, span(7, 12), 0.6, [("τ", {"font": DEMI, "color": ACCENT}), " is the alarm line"],
              size=HEAD_PT, font=DEMI)
    t1b = text(s, cx(7), mid - 0.78 + 0.6 + S1, span(7, 12), 0.85,
               "Set on the computer so that only 5% of normal windows go above it.", size=BODY_PT, color=GRAY)
    r102 = drw(display(s, d, "102 kg", color=PROBLEM))
    al = drw(text(s, d[0] + d[2] + S1, d[1] + d[3] / 2 - 0.2, 1.2, 0.4, "ALARM", size=LABEL_PT, font=DEMI,
                  color=PROBLEM, anchor=MSO_ANCHOR.MIDDLE))
    t2 = takeaway(s, [("The chip's scale reads 5 kg heavy. ", {}), ("The alarm rings.", {"color": PROBLEM})])
    anim(s, [[sc, r97, sc_l], [t1, t1b], [("out", r97), r102, al, t2]])
    notes(s, "[PROBLEM · slide 2 · 0:45]\n"
             "(Before clicking) First, what does the chip do? A server machine has "
             f"{N.s('Channels')} sensors, for example CPU load and network traffic. Every minute the chip takes the "
             f"last {N.s('WindowLen')} minutes of all sensors: a window. A small AI model squeezes the window and "
             "rebuilds it (an autoencoder). The score is the rebuild error: normal windows are easy to rebuild, so "
             "low score; strange windows get a high score. If the score is above a line, the chip raises an alarm.\n"
             "CLICK 1 (scale, 97 kg): It is like a factory scale with an alarm line at 100 kilos. This load weighs "
             "97, so no alarm.\n"
             "CLICK 2 (tau): That line is tau. It is chosen on the computer so that only 5% of normal windows go "
             "above it. That 5% is alpha, the false-alarm rate we promise. A false alarm is an alarm on a normal "
             "window. The method that gives this promise is called conformal calibration.\n"
             "CLICK 3 (102 kg, ALARM): But the chip's scale reads 5 kilos too much on every load. The same 97-kilo "
             "load now shows 102, and the alarm rings. Nothing is wrong with the machine. The promise held only for "
             "the exact model that set the line.\n"
             "Q: Why an autoencoder? It learns from normal data only, so it needs no labels, and it is tiny "
             f"({N.s('ModelKb')} KB as an 8-bit model).\n"
             "Q: Why 5%? A common setting. I also ran 1% and the picture is the same.")

    # =========================================================== 3  PROBLEM: the shift, real data
    s = frame(prs, "Problem", "Smaller model, higher scores", 3)
    # template C: chart cols 1-8, the big number in the annotation column 9-12, centered on the plot area
    layers = [pic(s, p, cx(1), Y_BODY, SH[0]) for p in shift_p]
    big_txt = "of normal windows raise an alarm. Target: 5%."
    plot_mid = Y_BODY + BODY_H * (1 - SHIFT_AX[1] - SHIFT_AX[3] / 2)
    gy = plot_mid - (num_h(HERO) + text_h(big_txt, LABEL_PT, span(9, 12))) / 2
    big, big_l = stat(s, 9, 12, gy, pct(ex["b1_far"]), big_txt, HERO, PROBLEM)
    auc = takeaway(s, f"The usual accuracy (AUC) barely moves: ≤ {N.s('AUC')}")
    anim(s, [[layers[0]], [layers[1]], [layers[2]], [big, big_l], [auc]])
    notes(s, "[PROBLEM · slide 3 · 0:55]\n"
             "(Before clicking) Here is the same thing with real data. To fit on a chip, the model's numbers are "
             "rounded to small whole numbers, like writing 3.14159 as 3. The technical name is quantization; 4-bit "
             "means very coarse rounding.\n"
             f"CLICK 1 (gray hump): This chart is one real server machine ({EXAMPLE}). (Point at the bottom axis) Left "
             "to right: the score of a normal window. (Point at the side) Height: how many windows got that score. "
             "The gray hump is the model on the computer.\n"
             "CLICK 2 (coral hump): The coral hump is the same model, rounded to 4 bits for the chip. Every score "
             "moved to the right: the scale reads too heavy.\n"
             "CLICK 3 (dashed line): The dashed line is tau, set with the gray model and copied to the chip. The "
             "coral hump sits to the right of the line.\n"
             f"CLICK 4 (big number): So with the copied line, {pct(ex['b1_far'])} of normal windows raise an alarm "
             f"on this machine, instead of 5%. Over all {N.s('Machines')} machines the average is "
             f"{N.s('BfourbitFar')}%.\n"
             "CLICK 5: And the usual accuracy check does not see it. AUC measures if anomalies score higher than "
             "normal windows: the order. Rounding moves all scores together, so the order stays: AUC changes by at "
             f"most {N.s('AUC')} on average. Even in {N.s('AucSmallRuns')} runs where AUC changed by less than "
             f"{N.s('AucSmall')}, false alarms rose by {N.s('AucSmallExcess')} points.\n"
             "Q: Is this machine special? It is a clear example. The next slide shows averages over all machines.\n"
             "Q: Why does rounding move scores up? The rebuild is less exact, so the rebuild error, the score, "
             "grows a little for every window.")

    # =========================================================== 4  PROBLEM: when it breaks
    s = frame(prs, "Problem", "Fine in one case. Broken in many.", 4)
    # template C: full-width chart
    layers = [pic(s, p, cx(1), Y_BODY, WH[0]) for p in when_p]
    tk = takeaway(s, "Copying τ breaks silently: 4-bit, another tool, another model or other data.")
    anim(s, [[layers[0]], [layers[1], tk]])
    notes(s, "[PROBLEM · slide 4 · 0:40]\n"
             "(Before clicking) One machine is just an example. How general is it?\n"
             "CLICK 1 (axes and the gray bar): Each row is one setting: how coarse the rounding is, which model, "
             "which data. (Point at the bottom axis) The bar length is the extra false alarms when we copy tau, in "
             "percentage points, averaged over all runs. Plus 1 point means, for example, 5% becomes 6%. (Point at "
             "the dashed line) The dashed line is a 1-point allowance that I accept; its name is delta. (Point at the "
             "gray bar) To be honest: the standard case, 8-bit rounding with my main model on server data, is fine: "
             f"+{N.s('Bint')}.\n"
             f"CLICK 2 (coral bars): But it breaks on satellite data, +{N.s('Bsmap')}; with Espressif's own tool for "
             f"its chips, +{N.s('Bespdl')}; with an LSTM model, a model that reads the window minute by minute, "
             f"+{N.s('LstmInt')} even at 8 bits; and with 4-bit rounding, +{N.s('Bfourbit')}. That bar is cut so the "
             "others stay visible.\n"
             f"Q (hard): Standard 8-bit changes false alarms by only {N.s('Bint')} points, so where is the problem? "
             "For that case there is none, and the paper says so. It appears when the rounding is coarser or "
             f"different: Espressif's tool (+{N.s('Bespdl')}, {N.s('BespdlViol')}% of runs above the allowance), "
             f"recurrent models (+{N.s('GruInt')} to +{N.s('LstmInt')}), satellite data, and 4-bit. AUC shows none "
             "of them.\n"
             "Q: Why 4-bit without special training? It is the simple rounding a developer tries first; 4-bit with "
             "training for rounding (quantization-aware training) is future work.")

    # =========================================================== 5  PROBLEM: the question (white emphasis slide)
    s = frame(prs, "Problem · the question", "", 5, light=True)
    # template D: context on the title row, the question centered vertically in the body, left-aligned
    gap = text(s, cx(1), Y_TITLE, span(1, 12), 1.0, ["Today: recalibrate every chip, which needs the owner's private "
                                                       "data,", "or realign the scores, which has no guarantee."],
               size=BODY_PT, color=L_GRAY, space=4)
    q = text(s, cx(1), Y_BODY, span(1, 11), Y_TAKE + 0.45 - Y_BODY,
             [("Can τ be set once, with one small correction per chip type and no labels, so every chip keeps "
               "false alarms ", {}), ("≤\u00a0α\u00a0+\u00a0δ", {"color": L_ACCENT}), (" without the owner's raw data?", {})],
             size=42, font=DEMI, color=L_INK, line_spacing=1.05, anchor=MSO_ANCHOR.MIDDLE)
    anim(s, [[gap], [q]])
    notes(s, "[PROBLEM · slide 5 · 0:40]\n"
             "(Before clicking) What do people do today?\n"
             "CLICK 1 (gray lines): Two fixes. One: recalibrate each chip, that is, choose the line again on the "
             "chip's own scores. That needs the owner's real data, which is often private. Two: realign the scores, "
             "a simple stretch and slide. That has no guarantee.\n"
             "CLICK 2 (the question): So my research question: can we set the line once on the computer, give each "
             "chip type one small correction measured without labels, and keep every chip's false alarms at most "
             "alpha plus delta, 5% plus 1%, even without the owner's raw data? The rest of the talk answers it.\n"
             "Q: Why not label anomalies on the chip? Anomalies are rare and labels are expensive; the correction "
             "must work on normal, unlabeled windows.\n"
             "Q: What is delta? The extra false alarms I accept for the chip: 1 point.")

    # =========================================================== 6  APPROACH: tools, not chips
    s = frame(prs, "Approach", "The chips agree. The tools don't.", 6)
    # template B: two metrics in equal column spans (1-6, 7-12), label directly under, row centered in the body
    n_same = N.s("HwArmSame")
    my = Y_BODY + (BODY_H - num_h(MID) - 0.8) / 2
    a1, a1l = stat(s, 1, 6, my, f"{n_same}/{n_same}", "identical scores: same tool, three chips", MID, ACCENT)
    b1, b1l = stat(s, 7, 12, my, f"{N.s('ShiftRatioMin')}–{N.s('ShiftRatioMax')}×",
                   "bigger shift with Espressif's own tool", MID, PROBLEM)
    concl = takeaway(s, "So: one correction per back end (tool + rounding), shared by all its chips.")
    anim(s, [[a1, a1l], [b1, b1l], [concl]])
    same_n = (f"{pico['PicoEmuSame']}/{pico['PicoEmuTotal']}" if pico and "PicoEmuSame" in pico
              else f"{n_same}/{n_same}")
    notes(s, "[APPROACH · slide 6 · 1:10]\n"
             "(Before clicking) Before building the fix, I asked: does every single chip need its own correction?\n"
             "CLICK 1 (jade number): I ran the real chip program, the firmware, on three chips, all with the same "
             "tool, Google's TFLite: an Arm Cortex-M33 and an ESP32-S3, both emulated, and a real Raspberry Pi Pico 2 "
             "W. An emulator is a program on my laptop that imitates the chip instruction by instruction. Result: on "
             f"each chip, all {n_same} scores are identical to the computer's rounded model, bit for bit. On the real "
             f"Pico too: {same_n}. Same tool, same scores, whatever the chip.\n"
             "CLICK 2 (coral number): Now the other way round: one chip, the ESP32-S3, with Espressif's own tool, "
             f"ESP-DL. It rounds in its own way. Its error, the score shift, is {N.s('ShiftRatioMin')} to "
             f"{N.s('ShiftRatioMax')} times bigger. Different tool, different scores.\n"
             "CLICK 3: Scale analogy: all scales from the same factory line have the same error; a scale from another "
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

    # =========================================================== 7  APPROACH: CODA = tau + q on the scale
    s = frame(prs, "Approach", "Measure the error. Move the line.", 7)
    # template C (drawing): row 1 = measured shifts (cols 1-7) and q (cols 9-12); row 2 = ruler over cols 1-12
    x0, x1, lo, hi = cx(1) + 0.6, cr(12) - 0.6, 90, 110
    pos = (lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0))
    ry = Y_BODY_END - 0.6                                     # ruler line; tick labels end at the body bottom
    top = ry - 1.05                                           # top of the two alarm lines
    ruler = [drw(line(s.shapes, x0, ry, x1, ry, DIM, 1.5))]
    for v in range(lo, hi + 1, 5):
        ruler.append(drw(line(s.shapes, pos(v), ry - 0.08, pos(v), ry + 0.08, DIM, 1.5)))
        ruler.append(drw(text(s, pos(v) - 0.6, ry + S1 + 0.04, 1.2, 0.38, f"{v}" + (" kg" if v == hi else ""),
                              size=20, color=GRAY, align=PP_ALIGN.CENTER)))
    old = [drw(line(s.shapes, pos(100), top, pos(100), ry, PROBLEM, 3.5)),
           drw(text(s, pos(100) - 1.5, top - 0.42 - 0.06, 3.0, 0.42, "copied line  100", size=LABEL_PT, font=MED,
                    color=PROBLEM, align=PP_ALIGN.CENTER))]
    errs_l = text(s, cx(1), Y_BODY, span(1, 7), 0.4, f"Shifts measured on {N.s('MMain')} probes", size=LABEL_PT,
                  color=GRAY)
    errs = text(s, cx(1), Y_BODY + 0.4, span(1, 7), 0.65, "+4.8  +5.0  +5.1  +5.2  +6.0 kg", size=HEAD_PT,
                font=MED, color=PROBLEM)
    qv, qv_l = stat(s, 9, 12, Y_BODY - 0.12, "q ≈ 6", "99% of shifts are below it", MID, ACCENT, label_h=0.4)
    new = [drw(line(s.shapes, pos(106), top, pos(106), ry, ACCENT, 3.5)),
           drw(text(s, pos(106) - 1.6, top - 0.42 - 0.06, 3.2, 0.42, "chip line  τ + q = 106", size=LABEL_PT,
                    font=DEMI, color=ACCENT, align=PP_ALIGN.CENTER))]
    mv = drw(line(s.shapes, pos(100) + 0.12, ry - 0.5, pos(106) - 0.14, ry - 0.5, ACCENT, 2.5, arrow=True))
    foot = takeaway(s, "One extra number per back end. No labels. No data on the chip.")
    anim(s, [ruler + old, [errs_l, errs], [qv, qv_l], [mv] + new + [("out", old[0]), ("out", old[1])], [foot]])
    notes(s, "[APPROACH · slide 7 · 1:50]\n"
             "(Before clicking) This is my method, CODA, on the scale. Four steps.\n"
             "CLICK 1 (ruler, coral line at 100): Step 1: we set the line tau once, on the computer, with normal "
             "data, as before. On the scale: the alarm line is at 100 kilos. (Point at the ruler) The ruler is just "
             "the scale's reading, from 90 to 110 kilos.\n"
             f"CLICK 2 (coral numbers): Step 2: we take {N.s('MMain')} windows without labels. We call them probes. "
             "We send the same probes to the computer model and to the chip's back end. Step 3: for each probe, chip "
             "score minus computer score. That difference is the shift. On the scale: we weigh the same loads on the "
             "reference scale and on the chip's scale. The errors are not all the same: +4.8, +5.0, up to +6 kilos.\n"
             "CLICK 3 (q): Step 4: we take a high value of the shifts, called q: 99% of the shifts are below it. Here "
             "q is about 6 kilos. The technical name is the 99th percentile.\n"
             "CLICK 4 (the line moves): The chip's line moves up by q: from 100 to 106 kilos. Now the 97-kilo load "
             "that showed 102 no longer rings. In CODA, the chip stores tau plus q.\n"
             "CLICK 5: That is all the chip needs: one extra number per back end. No labels, no data stored on the "
             "chip, and nothing extra to compute while it runs.\n"
             "Q: Why 99%? It covers almost all errors; the 1% left over is delta, our allowance.\n"
             f"Q: How many probes do you need? At least {N.s('MinM')} for a 1% allowance, otherwise the 99th "
             f"percentile does not exist. I use {N.s('MMain')}.\n"
             "Q: Why not add the average shift? That is called MeanShift. It fails at 4 bits "
             f"({N.s('MeanShiftFour')} points), because the shift is different for each window.")

    # =========================================================== 8  APPROACH: why at most 6%
    s = frame(prs, "Approach", "Why at most 6%", 8)
    # template B: three equal metric spans (1-4, 5-8, 9-12), operators in the space between, notes block below
    ey = Y_BODY + 0.1
    e1, e1l = stat(s, 1, 4, ey, "5%", "the load is really over the line (α)", HERO, INK)
    e2, e2l = stat(s, 5, 8, ey, "1%", "the scale's error is above q (δ)", HERO, PROBLEM)
    e3, e3l = stat(s, 9, 12, ey, "6%", "the most false alarms on the chip (α + δ)", HERO, ACCENT)

    def op(sym, c_next, num_w):
        x_a, x_b = cx(c_next - 4) + num_w, cx(c_next)
        return drw(text(s, (x_a + x_b) / 2 - 0.5, ey, 1.0, num_h(HERO), sym, size=MID, color=GRAY,
                        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE))
    plus = op("+", 5, text_w("5%", HERO, True))
    eq = op("=", 9, text_w("1%", HERO, True))
    ny = ey + num_h(HERO) + 0.8 + S3
    mk = text(s, cx(1), ny, span(1, 12), 0.4, "The best possible rule when score and error are known separately "
                                              "(Makarov, 1982).", size=LABEL_PT, color=INK)
    var = text(s, cx(1), ny + 0.4 + S1, span(1, 12), 0.4, [("More information, tighter line: ", {}),
                                                         ("CODA-J", {"font": DEMI, "color": INK}), (" and ", {}),
                                                         ("CODA-conv", {"font": DEMI, "color": INK})],
               size=LABEL_PT, color=GRAY)
    tk = takeaway(s, "Two rare events, one budget: at most α + δ = 6% false alarms.")
    anim(s, [[e1, e1l], [plus, e2, e2l], [eq, e3, e3l], [mk], [var, tk]])
    notes(s, "[APPROACH · slide 8 · 1:30]\n"
             "(Before clicking) Why can I promise at most 6%? A normal window can only ring the chip's alarm in two "
             "ways.\n"
             "CLICK 1 (5%): Way one: its computer score was already above tau. On the scale: the load really is over "
             "100 kilos. Tau was chosen so this happens at most 5% of the time. That is alpha.\n"
             "CLICK 2 (+ 1%): Way two: the scale's error on this load is bigger than q. q was chosen so this happens "
             "at most 1% of the time. That is delta.\n"
             "CLICK 3 (= 6%): If neither happens, chip score = computer score plus error, which is at most tau plus "
             "q: no alarm. So the chance of a false alarm is at most 5% plus 1%, 6%. The technical name is the union "
             "bound. Two honest points: it needs probes that look like the real windows (the technical word is "
             "exchangeable), and it holds on average over random picks of probes. For drifting data there is a "
             "second promise: the chip stays within the computer's own rate plus delta, if probe errors are at least "
             "as big as real errors. I check that on slide 13, and it is not fully met.\n"
             "CLICK 4 (Makarov): Can a smarter rule do better? If we know the scores and the errors only separately, "
             "no. A 1982 result by Makarov shows this is the best possible, except for how we split the 6% between "
             "the two ways.\n"
             "CLICK 5 (variants): To do better you must pay with information or with an assumption. CODA-J, J for "
             "joint, uses real normal windows scored on both models, as pairs: same promise, and it catches as many "
             "anomalies as full recalibration, but it fails when the data drift. CODA-conv assumes the error does "
             "not grow with the score: it promises at most alpha, but the chip cannot check that assumption. Plain "
             "CODA needs only the shifts, so even fake probes work. That is the next slide.\n"
             "Q (hard): You say the union bound is the best, yet CODA-J and CODA-conv beat it? The claim is narrow: "
             "only when score and error are known separately. CODA-J sees them together through paired probes; "
             "CODA-conv assumes they are independent.\n"
             "Q: What does 'on average' mean for one chip? One random pick of probes can be above. A stricter version "
             f"for a single chip (PAC rank) exists and needs at least {N.s('MinMPac')} probes.\n"
             "Q: Does CODA-conv's assumption hold? Not at 4 bits: score and error move together (rank correlation "
             f"above {N.s('KendallMax')}) in {N.s('KendallFourShare')}% of runs, and CODA-conv is above its own level "
             f"alpha there ({N.s('ConvFour')} points).")

    # =========================================================== 9  APPROACH: fake probes
    s = frame(prs, "Approach", "Fake probes work almost like real ones", 9)
    # template C: a three-step flow on cols 1-4 / 5-9 / 10-12, the full-width chart under it
    steps = [("Owner shares statistics", INK, 1, 4), ("computer makes fake windows", INK, 5, 9),
             ("CODA measures", ACCENT, 10, 12)]
    fb = [text(s, cx(c), Y_BODY, span(c, c2), 0.4, st, size=LABEL_PT, font=MED, color=col)
          for st, col, c, c2 in steps]
    f1, f2, f3 = fb

    def arrow_after(k):
        xa = cx(steps[k][2]) + text_w(steps[k][0], LABEL_PT) + S1
        return drw(line(s.shapes, xa, Y_BODY + 0.2, cx(steps[k + 1][2]) - S1, Y_BODY + 0.2, GRAY, 1.75, arrow=True))
    f1a, f2a = arrow_after(0), arrow_after(1)
    layers = [pic(s, p, cx(1), PROBE_Y, PH[0]) for p in probes_p]
    tk = takeaway(s, "Fake windows from shared statistics work; another machine's do not.")
    anim(s, [[f1], [f1a, f2], [f2a, f3], [layers[0]], [layers[1]], [layers[2], tk]])
    notes(s, "[APPROACH · slide 9 · 1:40]\n"
             "(Before clicking) Where do the probes come from? This matters: the company that builds and ships the "
             "chips often never sees the factory's raw sensor data.\n"
             "CLICK 1: The data owner, the factory, keeps the raw data. It shares only a few statistics: the average "
             "of each sensor, how the sensors move together, and how each minute follows the previous one.\n"
             "CLICK 2: From these, the computer makes fake windows. The recipe: each minute is a mix of the previous "
             "minute plus some random noise, tuned to match those statistics. Its name is VAR(1), a vector "
             "autoregression of order 1.\n"
             "CLICK 3: CODA then measures the shifts on these fake windows, as before. CODA needs only realistic "
             "errors, not realistic scores. On the scale: to measure a scale's error you do not need the real goods, "
             "just test weights of a similar size.\n"
             "CLICK 4 (chart, first bar): Does it work? (Point at the bottom axis) The bar length is CODA's extra "
             "false alarms at 4 bits, in points; left of the dashed 1-point line is safe. (Point at the rows) Each "
             f"row is a source of probes. First, real windows: {N.s('CalFour')}, safe.\n"
             f"CLICK 5 (VAR(1)): VAR(1) fake windows: {N.s('VarFour')}, just like real windows.\n"
             "CLICK 6 (last two rows): A cruder fake recipe that only matches each sensor's average and spread is "
             f"still safe on average. Windows from another machine fail ({N.s('OtherFourbit')}), because the error "
             "depends on the input. For comparison, realignment, the simple stretch-and-slide fix from other papers, "
             f"fails with crude fake windows ({N.s('AffineAr')}).\n"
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
    s = frame(prs, "Approach", "On a real Raspberry Pi Pico 2 W", 10)
    # template A: board cols 1-4 (caption under it); spec table cols 5-12: number right-aligned against col 10,
    # its label beside it (gap S1) in cols 10-12; table rows in click order, the block centered on the board
    usb = 0.32
    bw = span(1, 4) - usb - 0.05
    bh = bw * 1.85 / 4.4
    rows_h = 3 * num_h(MID) + 2 * S2
    cy = Y_BODY + BODY_H / 2
    bx, by = cx(1) + usb, cy - (bh + S1 + 2 * line_h(LABEL_PT)) / 2
    k = bw / 4.4
    board = s.shapes.add_group_shape()
    shape(board.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, bx - usb, by + 0.34 * bh, usb + 0.04, 0.32 * bh, line=GRAY,
          lw=1.75, adj=0.15)
    shape(board.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, bx, by, bw, bh, line=INK, lw=2.25, adj=0.08)
    for yy in (by + 0.17 * k, by + bh - 0.17 * k):
        line(board.shapes, bx + 0.25 * k, yy, bx + bw - 0.25 * k, yy, GRAY, 2.5, dash=MSO_LINE_DASH_STYLE.ROUND_DOT)
    shape(board.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, bx + 1.55 * k, by + 0.47 * k, 0.9 * k, 0.9 * k, fill=DEEP,
          line=ACCENT, lw=2, adj=0.1)
    shape(board.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, bx + 2.9 * k, by + 0.42 * k, 1.15 * k, 1.0 * k, line=GRAY,
          lw=1.75, adj=0.06)
    shape(board.shapes, MSO_SHAPE.OVAL, bx + 0.55 * k, by + 0.75 * k, 0.34 * k, 0.34 * k, line=GRAY, lw=1.75)
    blab = drw(text(s, bx, by + bh + S1, bw, 2 * line_h(LABEL_PT), ["Arm Cortex-M33", "real board"],
                    size=LABEL_PT, color=GRAY, align=PP_ALIGN.CENTER))
    ty0 = cy - rows_h / 2

    def spec(r, value, label):
        y = ty0 + r * (num_h(MID) + S2)
        nb = text(s, cx(5), y, cx(10) - S1 - cx(5), num_h(MID), value, size=MID, font=DEMI,
                  color=ACCENT if r == 1 else INK, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        lb = text(s, cx(10), y, span(10, 12), num_h(MID), label, size=LABEL_PT, color=GRAY,
                  anchor=MSO_ANCHOR.MIDDLE)
        return nb, lb
    p2, p2l = spec(0, f"{pk('PicoSame')}/{pk('PicoTotal')}" if pico else "pending", "identical scores")
    p1, p1l = spec(1, f"{ms} ms" if pico else "pending", ["per check,", f"at {pk('PicoMhz')} MHz"])
    p3, p3l = spec(2, f"{pk('PicoArena')} KB" if pico else "pending", "working memory")
    cost = takeaway(s, [("CODA's cost on the chip: ", {}), ("one stored number.", {"font": DEMI, "color": ACCENT})])
    extra = []
    if pico_src != "paper":
        extra = [drw(text(s, cx(1), by + bh + S1 + 2 * line_h(LABEL_PT), span(1, 4), 0.35, "PLACEHOLDER: run in progress"
                          if pico_src == "pending" else "Provisional: read from results/boards", size=16,
                          color=PROBLEM, align=PP_ALIGN.CENTER))]
    anim(s, [[board, blab] + extra, [p2, p2l], [p1, p1l], [p3, p3l], [cost]])
    m33 = hw.get("Cortex-M33 (QEMU), CMSIS-NN")
    notes(s, "[APPROACH · slide 10 · 1:20]\n"
             "(Before clicking) Finally, the method on a real chip.\n"
             "CLICK 1 (board): This is the Raspberry Pi Pico 2 W, a small, cheap board. Its brain (the jade square) "
             "is an Arm Cortex-M33 microcontroller, the RP2350. I flashed it myself, that means copying my program "
             "onto it: hold the white BOOTSEL button (the small circle), plug in the USB cable, copy the file. Then "
             f"the laptop sends the {N.s('HwProbes')} probe windows over USB and the board sends back the scores. "
             f"That takes about {pk('PicoProbeSeconds')} seconds.\n"
             f"CLICK 2 ({pk('PicoSame')}/{pk('PicoTotal')}): Result: {pk('PicoSame')} of {pk('PicoTotal')} scores are "
             "identical to the computer's rounded model and to the emulator, bit for bit. So the emulator results "
             "of slide 6 hold on the real chip.\n"
             f"CLICK 3 ({ms} ms): One check, one window, takes {ms} milliseconds at {pk('PicoMhz')} megahertz. A new "
             "window arrives once a minute, so the chip is idle almost all the time.\n"
             f"CLICK 4 (memory): The model needs {pk('PicoArena')} kilobytes of working memory, and the whole program "
             f"{pk('PicoFlash')} kilobytes.\n"
             "CLICK 5: And CODA's cost on the chip: one stored number, tau plus q. Nothing extra to compute per "
             "window; the chip just compares the score with a different number.\n"
             f"Q: Why only one real board? The ESP32-S3 and STM32 never arrived. The emulated chips cover them; the "
             f"emulated Cortex-M33 with the same code gives {m33[0]} identical scores and {m33[2]} KB of working "
             "memory.\n"
             "Q: Energy? Not measured. Future work.\n"
             f"Q: Is the timing from the emulator? No. The emulator counts instructions, not time; the real board "
             f"gives the time. It runs about {pk('PicoCyclesPerInstr')} clock cycles per emulated instruction.")

    # =========================================================== 11  EVALUATION: setup and metrics
    s = frame(prs, "Evaluation", "How I tested", 11)
    # template A: scale of the study cols 1-6 (number, label under, the splits under it), metrics cols 7-12;
    # the metric block is centered on the body and the left block shares its top line
    rl_txt = [f"trained models: {N.s('Machines')} machines × {N.s('SeedsMain')}",
              f"{ND} datasets · {NM} models · {NB} back ends"]
    sp_txt = "Two splits: shuffled (no drift) and real time order (drift)"
    rl_h = text_h(rl_txt, LABEL_PT, span(1, 6), space=6)
    sp_h = text_h(sp_txt, LABEL_PT, span(1, 6))
    descs = ["chip false alarms minus computer false alarms, in points. Limit: 1.", "share of real anomalies caught.",
             f"{N.s('Draws')} random picks of the {N.s('MMain')} probes each."]
    mh = [line_h(HEAD_PT) + 2 / 72 + text_h(d, LABEL_PT, span(7, 12)) for d in descs]
    my = Y_BODY + (BODY_H - sum(mh) - 2 * S2) / 2
    mys = [my, my + mh[0] + S2, my + mh[0] + mh[1] + 2 * S2]
    ly = my - 0.15                                            # cap tops of "140" and "Excess" on one line
    r, rl = stat(s, 1, 6, ly, N.s("Runs"), rl_txt, HERO, INK, label_h=rl_h)
    rl.text_frame.paragraphs[0].space_after = Pt(6)
    sp = text(s, cx(1), ly + num_h(HERO) + rl_h + S3, span(1, 6), sp_h,
              [[("Two splits: ", {"font": DEMI, "color": INK}), "shuffled (no drift) and real time order (drift)"]],
              size=LABEL_PT, color=GRAY)
    ms_ = []
    for k, (head, col) in enumerate([("Excess", ACCENT), ("Recall", INK), ("Repeated", INK)]):
        ms_.append(text(s, cx(7), mys[k], span(7, 12), mh[k], [[(head, {"font": DEMI, "size": HEAD_PT, "color": col})],
                                                                descs[k]], size=LABEL_PT, color=GRAY, space=2))
    m1, m2, m3 = ms_
    tk = takeaway(s, f"{N.s('Runs')} runs, {NB} back ends, one pass mark: the excess stays within 1 point.")
    anim(s, [[r, rl], [sp], [m1], [m2], [m3, tk]])
    notes(s, "[EVALUATION · slide 11 · 1:00]\n"
             "(Before clicking) How did I test all this?\n"
             f"CLICK 1 ({N.s('Runs')}): Three public datasets: {N.s('Machines')} server machines (SMD), and NASA data "
             f"from a satellite (SMAP, {N.s('SmapEntities')} streams) and the Curiosity rover (MSL, "
             f"{N.s('MslEntities')} streams). Four model types: conv (main), dense, GRU, LSTM. Seven back ends: TFLite "
             f"8-bit and 4-bit, ONNX Runtime, ESP-DL and more. One model per machine, trained {N.s('SeedsMain')} times "
             f"with different random starts: {N.s('Runs')} runs.\n"
             "CLICK 2 (two splits): Two ways to split the data. Shuffled: pieces of the data are mixed, so test and "
             "calibration look alike; this tests the 6% promise. Time: the real order is kept, so the machine's "
             "behavior changes over time, called drift; this tests the 'chip close to computer' promise.\n"
             "CLICK 3 (Excess): The main measure is the excess: the chip's false alarms minus the computer's, in "
             "percentage points. Zero means the chip behaves like the computer. The limit is 1 point. I also report "
             "the above-limit share: how often a single run or probe pick goes over 1 point.\n"
             "CLICK 4 (Recall): Recall is the share of real anomalies that raise an alarm. A chip that never rings "
             "has zero false alarms and is useless, so recall keeps us honest.\n"
             f"CLICK 5 (Repeated): For each run, {N.s('Draws')} random picks of the {N.s('MMain')} probes, so luck "
             "does not decide. I compare with B1, copy tau; B2, recalibrate on all the calibration data, the best "
             f"case; B2m, recalibrate on the same {N.s('MMain')} probes; and the realignment fixes.\n"
             "Q: Why the excess, not the rate itself? Public data drift, so even the computer goes above 5%; the "
             "excess isolates what the chip adds.\n"
             f"Q: Confidence intervals? 95% bootstrap over the {N.s('Machines')} machines ({N.s('Boot')} resamples), "
             "in the paper.\n"
             "Q: Why only a 1% allowance? Time. Other values are future work.")

    # =========================================================== 12  EVALUATION: main result
    s = frame(prs, "Evaluation", "CODA stays under the limit", 12)
    # template C: chart cols 1-8; annotation column 9-12 = eyebrow, number, label, centered on the plot area
    layers = [pic(s, p, cx(1), Y_BODY, MH[0]) for p in main_p]
    pl_txt = f"of anomalies caught, vs {N.s('RecallBtwo')} with full recalibration"
    gh = 0.4 + num_h(HERO) + text_h(pl_txt, LABEL_PT, span(9, 12))
    plot_mid = Y_BODY + BODY_H * (1 - MAIN_AX[1] - MAIN_AX[3] / 2)
    gy = plot_mid - gh / 2
    pr = text(s, cx(9), gy, span(9, 12), 0.4, "The price, at 4-bit", size=LABEL_PT, color=GRAY)
    pv, pl = stat(s, 9, 12, gy + 0.4, N.s("RecallCoda"), pl_txt, HERO, ACCENT)
    tk = takeaway(s, "Below the limit on every back end, at a price in recall.")
    anim(s, [[layers[0]], [layers[1]], [pr, pv, pl, tk]])
    notes(s, "[EVALUATION · slide 12 · 1:10]\n"
             f"(Before clicking) The main result: server data, {N.s('Runs')} runs, real normal windows as probes.\n"
             "CLICK 1 (axes and coral bars): (Point at the side) Height: extra false alarms on the chip compared with "
             "the computer, in points. (Point at the bottom) Each group is one back end: 8-bit, 4-bit, and "
             "Espressif's ESP-DL. The dashed line is the 1-point limit; below it is safe; below zero means even fewer "
             f"false alarms than the computer. Coral is copying tau: it fails at 4 bits, +{N.s('Bfourbit')} points "
             f"(the cut bar), and with ESP-DL, +{N.s('Bespdl')}.\n"
             f"CLICK 2 (jade bars): CODA is below zero on every back end: {N.s('CodaInt')}, {N.s('CodaFour')} and "
             f"{N.s('CodaEsp')} points. It goes over the limit in at most {N.s('CodaViolMax')}% of probe picks. Even "
             f"B2, full recalibration, goes over in {N.s('BtwoViolMin')} to {N.s('BtwoViolMax')}% of runs on 4-bit "
             "and ESP-DL, because test data are noisy.\n"
             f"CLICK 3 (the price): The price: at 4 bits CODA catches {N.s('RecallCoda')} of anomalies, against "
             f"{N.s('RecallBtwo')} for full recalibration: {N.s('Recall')} points less. CODA-J keeps the catches of "
             "recalibration, because it uses paired real windows.\n"
             f"Q: How sure is the price? {N.s('Recall')} points, 95% interval {N.ci('RecallCI')}.\n"
             f"Q: Same at alpha = 1%? Yes. Copying adds {N.s('LowBfour')} points at 4 bits; CODA stays between "
             f"{N.s('LowCodaFarMin')} and {N.s('LowCodaFarMax')}% against a bound of {N.s('BoundLowPct')}%.\n"
             "Q (hard): If I have real probes, why not just recalibrate on them? You should: the paper recommends it, "
             "it catches more. CODA is for when the chip maker has no real data (fake probes, slide 9), for keeping "
             "the computer's operating point under drift (next slide), and for stability.\n"
             f"Q: Other models and data? CODA's average excess is below zero in all {N.s('Configs')} configurations, "
             f"satellite and rover data included (at most {N.s('NasaCodaMax')} points).")

    # =========================================================== 13  EVALUATION: drift
    s = frame(prs, "Evaluation", "Under drift, CODA still holds", 13)
    # template B: result cols 1-6, its caveat cols 7-12, both top-aligned, row centered in the body
    rh = num_h(HERO) + 0.85
    ry_ = Y_BODY + (BODY_H - rh) / 2
    d1, d1l = stat(s, 1, 6, ry_, f"≥ {N.s('DriftOK')}%", "of probe picks stay within the limit, on every back end, "
                                                         "with the real time order", HERO, ACCENT, label_h=0.85)
    h1 = text(s, cx(7), ry_ + 0.3, span(7, 12), 0.55, "Observed, not proven.", size=HEAD_PT, font=DEMI, color=PROBLEM)
    h2 = text(s, cx(7), ry_ + 0.3 + 0.55 + S1, span(7, 12), 1.9,
              ["The proof assumes probe errors are at least as big as real ones.",
               f"Measured: {N.s('DomDriftFullMin')}–{N.s('DomDriftFullMax')}% of windows have a bigger error "
               "(budget 1%)."], size=LABEL_PT, color=GRAY, space=6)
    tk = takeaway(s, "Under drift, CODA's safety is an observed margin, not a theorem.")
    anim(s, [[d1, d1l], [h1, h2, tk]])
    notes(s, "[EVALUATION · slide 13 · 0:50]\n"
             "(Before clicking) Real machines change over time. That is drift. Here I keep the real time order of "
             f"the data. With drift the computer itself already has {N.s('HostFarDrift')}% false alarms, so we can "
             "only test 'chip close to computer': the excess.\n"
             f"CLICK 1 (big number): Copying adds {N.s('DriftBfour')} points at 4 bits. CODA stays within the 1-point "
             f"limit in at least {N.s('DriftOK')}% of probe picks on every back end. CODA-J fails on 8-bit, "
             f"{N.s('DriftJInt')} points: it assumes probes and test windows look alike, and drift breaks that.\n"
             "CLICK 2 (honest point): My drift proof assumes the probe errors are at least as big as the real "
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
    s = frame(prs, "Conclusion", "Yes, for false alarms", 14)
    # template B: two results in cols 1-6 / 7-12, next steps under them, thank-you in the takeaway band
    cy_ = Y_BODY + 0.15
    c1, c1l = stat(s, 1, 6, cy_, f"{N.s('CodaFarMin')}–{N.s('CodaFarMax')}%",
                   f"false alarms with CODA, under the {N.s('BoundPct')}% bound, on every back end", HERO, ACCENT)
    c2, c2l = stat(s, 7, 12, cy_, f"−{N.s('Recall')} pts",
                   f"catches at 4-bit: the {N.s('RecallTarget')}-point target was missed", HERO, PROBLEM)
    nx = text(s, cx(1), cy_ + num_h(HERO) + 0.8 + S3, span(1, 12), 0.8,
              [[("Next  ", {"font": DEMI, "color": INK}), "a test for the drift assumption · a guarantee for fake "
                "probes · 4-bit models trained for rounding · energy on real boards"]], size=LABEL_PT, color=GRAY)
    ty = takeaway(s, [("Thank you", {"font": DEMI}), ("     github.com/as4193/CODA", {"color": GRAY})])
    anim(s, [[c1, c1l], [c2, c2l], [nx], [ty]])
    notes(s, "[CONCLUSION · slide 14 · 0:45]\n"
             "(Before clicking) Back to my question: can a chip trust a line set on another computer, with one "
             "small correction?\n"
             f"CLICK 1 (jade): For false alarms, yes. With CODA every back end stays between {N.s('CodaFarMin')} and "
             f"{N.s('CodaFarMax')}%, under the bound of {N.s('BoundPct')}%, on average. Copying the line does break "
             f"for 4-bit, Espressif's tool, LSTM models and satellite data, but not for standard 8-bit "
             f"(+{N.s('Bint')}), which my proposal expected to break.\n"
             f"CLICK 2 (coral): The catch target, within {N.s('RecallTarget')} points of full recalibration: met at "
             f"8-bit ({N.s('RecallInt')} points), borderline on ESP-DL ({N.s('RecallEsp')}, interval "
             f"{N.ci('RecallEspCI')}), missed at 4-bit ({N.s('Recall')}). CODA-J meets it when real windows exist. "
             "Changes from my plan: only the Pico 2 W was a real board, the others were emulated; NASA data replaced "
             "SWaT; and 4-bit means 4-bit weights with 8-bit activations.\n"
             "CLICK 3 (Next): Next steps: a test for the drift assumption, a guarantee for fake probes, 4-bit models "
             "trained for rounding, and energy on real boards.\n"
             "CLICK 4: Thank you. I am happy to take questions.\n"
             "Q: One-sentence take-away? Do not trust accuracy after shrinking a model: check the false alarms, and "
             "add one measured number per back end.\n"
             "Q: Why NASA and not SWaT? SWaT needs an access request; NASA data are public. With only "
             f"{N.s('NasaBlocksMin')}–{N.s('NasaBlocksMax')} calibration blocks there, those results are weak evidence.\n"
             "Q: Can I check the numbers? Yes: every number in the paper is rebuilt by one script from tracked data.")

    bad = check_layout(prs, content=set(range(2, TOTAL + 1)) - {5})
    print(f"layout check: {len(bad)} violation(s)")
    for b in bad:
        print("  ", b)
    for sl in prs.slides:
        fade_transition(sl)
    out = HERE / (f"CODA_{PAL_NAME}_static.pptx" if static else f"CODA_{PAL_NAME}.pptx")
    prs.save(out)
    print("wrote", out, "| palette:", PAL_NAME, "| example:", {k: round(v, 3) for k, v in ex.items()}, "| pico:", pico_src)
    return out


if __name__ == "__main__":
    build(static="--static" in sys.argv)
