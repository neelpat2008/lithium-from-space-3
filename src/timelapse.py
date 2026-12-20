"""Animated GIF of the monthly Sentinel-2 composites, January 2016 to the latest month.

Each frame is the true-colour composite cropped to the three pond complexes. Pixels masked for cloud are filled from
the previous frame, and those months carry an asterisk. A thin bar along the bottom shows progress through the record.
"""

import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from . import config
from .geometry import COMPLEX_IDS, available_months, load_rasters
from .labels import load_composite, true_colour

FONT_CANDIDATES = ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf")
LABELS = {"SQM_North": "SQM North", "SQM_Central": "SQM Central", "ALB_South": "Albemarle South"}
LABEL_SIDE = {"SQM_North": "left", "SQM_Central": "right", "ALB_South": "left"}
INK = (25, 25, 25)
BAR = (37, 125, 224)


def font(size):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def crop_box(complex_id, margin=30):
    rows, cols = np.nonzero(complex_id > 0)
    return (max(rows.min() - margin, 0), min(rows.max() + margin, complex_id.shape[0]),
            max(cols.min() - margin, 0), min(cols.max() + margin, complex_id.shape[1]))


def label_positions(complex_id, box, factor):
    """Label each complex on whichever side has open crust inside the frame: (x, y, anchor)."""
    r0, _, c0, _ = box
    out = {}
    for name, cid in COMPLEX_IDS.items():
        rows, cols = np.nonzero(complex_id == cid)
        y = (np.median(rows) - r0) * factor
        if LABEL_SIDE[name] == "left":
            out[name] = ((cols.min() - c0) * factor - 5, y, "rm")
        else:
            out[name] = ((cols.max() - c0) * factor + 5, y, "lm")
    return out


def outlined_text(draw, xy, text, size, anchor="la"):
    draw.text(xy, text, font=font(size), fill=INK, anchor=anchor, stroke_width=2, stroke_fill="white")


def frames(months, width=320):
    complex_id, _, _ = load_rasters()
    box = crop_box(complex_id)
    r0, r1, c0, c1 = box
    factor = width / (c1 - c0)
    size = (width, round((r1 - r0) * factor))
    labels = label_positions(complex_id, box, factor)
    previous = None
    for i, month in enumerate(months):
        bands, _ = load_composite(month)
        rgb = true_colour(bands)[r0:r1, c0:c1]
        missing = ~np.isfinite(bands["B04"][r0:r1, c0:c1])
        filled = bool(missing.any() and previous is not None)
        if filled:
            rgb[missing] = previous[missing]
        previous = rgb.copy()
        image = Image.fromarray(rgb).resize(size, Image.LANCZOS)
        draw = ImageDraw.Draw(image)
        stamp = pd.Period(month).strftime("%Y  %b") + ("*" if filled and missing.mean() > 0.01 else "")
        outlined_text(draw, (10, 8), stamp, 20)
        for name, (x, y, anchor) in labels.items():
            outlined_text(draw, (x, y), LABELS[name], 11, anchor=anchor)
        outlined_text(draw, (10, image.height - 22), "Sentinel-2 monthly median, true colour", 9)
        draw.rectangle([0, image.height - 4, int(image.width * (i + 1) / len(months)), image.height], fill=BAR)
        yield image


def shared_palette(images, colours, samples=8):
    """One palette for every frame, fitted on a montage of evenly spaced frames; it keeps the GIF small and stable."""
    picks = [images[int(i)] for i in np.linspace(0, len(images) - 1, samples)]
    montage = Image.new("RGB", (picks[0].width, picks[0].height * len(picks)))
    for k, im in enumerate(picks):
        montage.paste(im, (0, k * im.height))
    return montage.quantize(colors=colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def build(path=None, width=300, frame_ms=180, hold_ms=1600, colours=96):
    months = available_months()
    images = list(frames(months, width))
    palette = shared_palette(images, colours)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    durations = [frame_ms] * (len(images) - 1) + [hold_ms]
    path = path or config.FIGURES_DIR / "timelapse.gif"
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    size_mb = path.stat().st_size / 1e6
    print(f"wrote {path.name}: {len(images)} frames, {images[0].width}x{images[0].height}, {size_mb:.1f} MB")
    return path, size_mb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=300, help="frame width in pixels (GitHub shows GIFs up to 10 MB)")
    parser.add_argument("--frame-ms", type=int, default=180)
    args = parser.parse_args()
    build(width=args.width, frame_ms=args.frame_ms)


if __name__ == "__main__":
    main()
