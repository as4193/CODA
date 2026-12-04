"""Page-1 hero figure of the final paper: copied threshold vs CODA threshold on one real machine.

Writes reports/final/gen/fig_hero.pdf and reports/final/gen/hero_numbers.tex (macros \\nHero...).
Data: results/scores_blocks/machine-3-11_seed0.npz (FP32 host and 4-bit w4a8 back end, normal test windows).
The m = 500 in-domain probes are the FIRST draw that experiments/e4_methods.py makes for
(w4a8, alpha = 0.05, source "cal", m = 500): the random generator of e4 is replayed call by call
(default_rng(0), same loop order, --repeats 20 as in make_final.py). As in e4, the host threshold tau is
calibrated on the calibration windows minus the probes, and tau_d = tau + q_hat with q_hat the conformal
(1 - delta) quantile of the probe shifts.

experiments/make_final.py calls run() after its own outputs. With --export the inputs of the figure (the two
score arrays, tau and q_hat) are stored in reports/final/data/hero.npz, from which a fresh clone redraws it.

Usage: .venv/bin/python experiments/make_hero.py [--export | --from-data]
"""
import glob
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coda import conformal as cf  # noqa: E402

OUT = ROOT / "reports" / "final" / "gen"
DATA = ROOT / "reports" / "final" / "data" / "hero.npz"
RAW = ROOT / "results" / "scores_blocks"
MACHINE, SEED, VARIANT = "machine-3-11", 0, "w4a8"
ALPHA, DELTA, M = 0.05, 0.01, 500
E4_REPEATS = 20                                      # make_final.py DRAWS (e4_methods.py --repeats 20)
E4_ALPHAS, E4_MS, E4_SOURCES = (0.01, 0.05, 0.1), (10, 20, 50, 100, 200, 500), ("cal", "other", "synth")
HOST_C, DEV_C, INK = "#4b3bf5", "#f2552c", "#12112b"  # pass validate_palette.js --mode light (as on the slides)


def e4_first_draw(z, variant=VARIANT, alpha=ALPHA, source="cal", m=M):
    """Probe indices of the first draw e4_methods.one_file makes for (variant, alpha, source, m)."""
    rng = np.random.default_rng(0)
    variants = sorted({k.split("/")[0] for k in z if "/" in k} - {"fp32"})
    for v in variants:
        for a in E4_ALPHAS:
            for src in E4_SOURCES:
                n = len(z[f"fp32/{src}"])
                for m_ in E4_MS:
                    if m_ >= n:
                        continue
                    for r in range(E4_REPEATS):
                        idx = rng.choice(n, m_, replace=False)
                        if (v, a, src, m_, r) == (variant, alpha, source, m, 0):
                            return idx
    raise KeyError((variant, alpha, source, m))


def otf_to_ttf(src, dst):
    """Convert a CFF-flavoured OpenType font to TrueType outlines (fontTools' otf2ttf recipe).

    Matplotlib embeds CFF outlines under a TrueType font dictionary (a malformed PDF font); TrueType
    outlines embed correctly with pdf.fonttype 42.
    """
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable
    font = TTFont(src, recalcTimestamp=False)          # keep the PDF byte-identical across runs
    order, gs = font.getGlyphOrder(), font.getGlyphSet()
    glyphs = {}
    for name in order:
        pen = TTGlyphPen(gs)
        gs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyphs[name] = pen.glyph()
    font["loca"] = newTable("loca")
    font["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, glyphs
    del font["CFF "]
    font["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
              "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(maxp, k, 1 if k == "maxZones" else 0)
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    font.sfntVersion = "\000\001\000\000"
    font.save(dst)


def times_font():
    """TeX Gyre Termes (the paper's font under XeLaTeX) from tectonic's bundle, else Times New Roman, else
    DejaVu Serif (ships with matplotlib; Linux without the bundle)."""
    pat = str(Path.home() / "Library/Caches/TectonicProject.Tectonic/bundles/data/*/texgyretermes-*.otf")
    files = sorted(glob.glob(pat))
    if not files:
        names = {f.name for f in fm.fontManager.ttflist}
        return "Times New Roman" if "Times New Roman" in names else "DejaVu Serif"
    tmp = Path(tempfile.mkdtemp(prefix="coda_termes_"))
    for f in files:
        dst = tmp / (Path(f).stem + ".ttf")
        otf_to_ttf(f, dst)
        fm.fontManager.addfont(str(dst))
    return "TeX Gyre Termes"


def extract():
    """Inputs of the figure from the raw score cache."""
    z = dict(np.load(RAW / f"{MACHINE}_seed{SEED}.npz"))
    idx = e4_first_draw(z)
    fp_cal, dv_cal = z["fp32/cal"], z[f"{VARIANT}/cal"]
    tau = cf.threshold(np.delete(fp_cal, idx), ALPHA)
    q = cf.coda_correction(fp_cal[idx], dv_cal[idx], DELTA)
    return dict(host=z["fp32/test_normal"], dev=z[f"{VARIANT}/test_normal"], tau=np.float64(tau), q=np.float64(q),
                tau_b1=np.float64(cf.threshold(fp_cal, ALPHA)))   # B1 of e4: full calibration set


def compute(d):
    host, dev, tau, q = d["host"], d["dev"], float(d["tau"]), float(d["q"])
    return dict(host=host, dev=dev, tau=tau, q=q, far_host=cf.far(host, tau), far_copied=cf.far(dev, tau),
                far_coda=cf.far(dev, tau + q), far_b1=cf.far(dev, float(d["tau_b1"])))


def figure(r, path):
    font = times_font()
    plt.rcParams.update({"font.family": font, "font.size": 8, "mathtext.fontset": "custom",
                         "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
                         "mathtext.cal": font, "mathtext.sf": font, "mathtext.fallback": "stix",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "xtick.major.size": 2.5, "xtick.major.pad": 1.5, "hatch.linewidth": 0.5,
                         "pdf.fonttype": 42})
    k = 1e3                                                   # scores in units of 10^-3
    host, dev, tau, q = r["host"] * k, r["dev"] * k, r["tau"] * k, r["q"] * k
    lo, hi = 1.4, 5.2
    bins = np.linspace(lo, hi, 77)
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.6), sharex=True, sharey=True)
    w = bins[1] - bins[0]

    def own(v):                                               # common bin grid, trimmed to the data range so the
        return bins[(bins >= v.min() - w) & (bins <= v.max() + w)]   # outline does not run along the axis

    hkw = dict(density=True, histtype="stepfilled", lw=0.7)
    for ax in axs:
        ax.hist(dev, bins=own(dev), fc=DEV_C, ec=DEV_C, alpha=0.85, **hkw)
        ax.set_xlim(lo, hi)
        ax.set_yticks([])
        ax.set_xticks([2, 3, 4, 5])
    # (a) host vs device, copied tau
    a = axs[0]
    a.hist(host, bins=own(host), fc="white", ec=HOST_C, hatch="//////", **hkw)
    a.hist(host, bins=own(host), fc="none", ec=HOST_C, **dict(hkw, lw=0.9))
    hy = np.histogram(host, bins, density=True)[0].max()
    a.set_ylim(0, hy * 1.32)
    top = a.get_ylim()[1]
    a.axvline(tau, color=INK, ls=(0, (3, 1.6)), lw=1.0)
    a.text(tau + 0.07, top * 0.97, r"copied $\tau$", va="top", ha="left")
    a.text(np.median(host) - 0.23, hy * 0.92, "FP32\nhost", ha="right", va="top", color=INK, linespacing=0.95)
    a.text(np.median(dev), top * 0.47, "4-bit\nchip", ha="center", va="bottom", color=INK, linespacing=0.95)
    a.text(tau + 0.07, top * 0.80, f"{100 * r['far_copied']:.0f}% false alarms", ha="left", va="top",
           fontweight="bold", color=INK)
    # (b) device only, CODA tau + q
    b = axs[1]
    t2 = tau + q
    b.axvline(tau, color=INK, ls=(0, (3, 1.6)), lw=0.6, alpha=0.45)
    b.axvline(t2, color=INK, ls="-", lw=1.0)
    b.annotate("", xy=(t2 - 0.02, top * 0.88), xytext=(tau + 0.02, top * 0.88),
               arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=6, shrinkA=0, shrinkB=0))
    b.text((tau + t2) / 2, top * 0.90, r"$+\hat q$", ha="center", va="bottom")
    b.text(tau - 0.06, top * 0.88, r"$\tau$", ha="right", va="center", color="#777777")
    b.text(t2 - 0.07, top * 0.80, r"CODA $\tau+\hat q$", ha="right", va="top")
    b.text(tau + 0.07, top * 0.68, f"{100 * r['far_coda']:.1f}% false alarms", ha="left", va="top",
           fontweight="bold", color=INK)
    b.text(tau + 0.07, top * 0.545, f"(target \u2264{100 * (ALPHA + DELTA):.0f}%)", ha="left", va="top",
           color=INK)
    for ax, lab in ((a, "(a)"), (b, "(b)")):
        ax.text(0.0, 1.0, lab, transform=ax.transAxes, ha="left", va="top")
    fig.supxlabel(r"score of a normal test window ($\times 10^{-3}$)", fontsize=8, y=0.015)
    fig.tight_layout(pad=0.15, w_pad=0.6, rect=(0, 0.05, 1, 1))
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    plt.close(fig)
    return font


def macros(r, path):
    lines = ["% generated by experiments/make_hero.py; do not edit",
             rf"\newcommand{{\nHeroMachine}}{{{MACHINE}}}",
             rf"\newcommand{{\nHeroM}}{{{M}}}",
             rf"\newcommand{{\nHeroFarHost}}{{\ensuremath{{{100 * r['far_host']:.1f}}}}}",
             rf"\newcommand{{\nHeroFarCopied}}{{\ensuremath{{{100 * r['far_copied']:.0f}}}}}",
             rf"\newcommand{{\nHeroFarCoda}}{{\ensuremath{{{100 * r['far_coda']:.1f}}}}}",
             rf"\newcommand{{\nHeroTarget}}{{\ensuremath{{{100 * (ALPHA + DELTA):.0f}}}}}"]
    path.write_text("\n".join(lines) + "\n")


def run(export=False, from_data=False):
    raw = (RAW / f"{MACHINE}_seed{SEED}.npz").exists() and not from_data
    d = extract() if raw else dict(np.load(DATA))
    if export:
        np.savez_compressed(DATA, **d)
    r = compute(d)
    assert abs(r["far_copied"] - r["far_b1"]) < 1e-12        # same rate with the B1 threshold of e4 (full cal set)
    OUT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # fail on any font fallback warning
        font = figure(r, OUT / "fig_hero.pdf")
    macros(r, OUT / "hero_numbers.tex")
    print(f"font {font}; tau {r['tau']:.6g}, q {r['q']:.6g}; FAR host {r['far_host']:.4f}, "
          f"copied {r['far_copied']:.4f}, CODA {r['far_coda']:.4f}")


if __name__ == "__main__":
    run(export="--export" in sys.argv, from_data="--from-data" in sys.argv)
