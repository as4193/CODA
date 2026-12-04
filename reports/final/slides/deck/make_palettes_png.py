"""Assemble themes3/palettes.png: one row per palette (name, swatches with hex codes), then slides 1, 3, 7 and 12.

Usage: render each palette's static deck to PNG first (soffice --headless --convert-to pdf CODA_<name>_static.pptx;
pdftoppm -r 70 -png CODA_<name>_static.pdf <dir>/<name>), then
  .venv/bin/python reports/final/slides/themes3/make_palettes_png.py <dir>
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1])
sys.argv = [sys.argv[0], "--palette", "graphite"]
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("ms", HERE / "make_slides.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

SLIDES = [1, 3, 7, 12]
ROLES = [("bg", "background"), ("ink", "text"), ("gray", "secondary"), ("dim", "hairline"), ("ref", "computer"),
         ("accent", "CODA"), ("problem", "chip / copy τ")]
FONT = "/System/Library/Fonts/Avenir Next.ttc"
f_name = ImageFont.truetype(FONT, 44, index=0)
f_desc = ImageFont.truetype(FONT, 19, index=7)
f_hex = ImageFont.truetype(FONT, 21, index=5)
f_role = ImageFont.truetype(FONT, 17, index=7)

first = Image.open(SRC / f"graphite-{SLIDES[0]:02d}.png")
sw, sh = first.size
LEFT, GAP, PAD = 430, 18, 28
W = PAD + LEFT + len(SLIDES) * (sw + GAP) + PAD - GAP
H = PAD + len(ms.PALETTES) * (sh + GAP * 2) + PAD
img = Image.new("RGB", (W, H), "#D9D9D9")
d = ImageDraw.Draw(img)
for r, (name, p) in enumerate(ms.PALETTES.items()):
    y = PAD + r * (sh + GAP * 2)
    d.rectangle((PAD - 10, y - 10, W - PAD + 10, y + sh + 10), fill="#FFFFFF")
    title, desc = p["desc"].split(": ", 1)
    d.text((PAD, y + 2), title, font=f_name, fill="#111111")
    d.text((PAD, y + 58), f"--palette {name}", font=f_desc, fill="#555555")
    words, line_, yy = desc.split(), "", y + 88
    for w in words:
        if d.textlength(line_ + " " + w, font=f_desc) > LEFT - 30:
            d.text((PAD, yy), line_.strip(), font=f_desc, fill="#333333")
            line_, yy = "", yy + 24
        line_ += " " + w
    d.text((PAD, yy), line_.strip(), font=f_desc, fill="#333333")
    sy = yy + 36
    for k, (key, role) in enumerate(ROLES):
        cy = sy + k * 50
        d.rectangle((PAD, cy, PAD + 64, cy + 42), fill=p[key], outline="#999999")
        d.text((PAD + 78, cy), p[key].upper(), font=f_hex, fill="#111111")
        d.text((PAD + 78, cy + 23), role, font=f_role, fill="#666666")
    for j, n in enumerate(SLIDES):
        im = Image.open(SRC / f"{name}-{n:02d}.png")
        img.paste(im, (PAD + LEFT + j * (sw + GAP), y))
out = HERE / "palettes.png"
img.save(out)
print("wrote", out, img.size)
