"""Hand-labelling support: render composites with a pixel grid, store labelled boxes, sample labelled pixels.

Labels are rectangles in analysis-grid pixel coordinates (row, col of the 20 m grid) drawn by eye on the rendered
sheets, one set per month, with three classes:
    brine       visible liquid brine in a pond (blue, turquoise, green, yellow or dark)
    salt        white or cream precipitated salt inside a pond cell
    background  natural salt crust, berms, roads, plant areas, stockpiles, drained pond floors
Boxes are drawn well inside homogeneous areas, and each box is eroded by one pixel before sampling.

Visual calls are then screened with a physical rule, because pale cells are hard to judge by eye: a few millimetres of
liquid absorb almost all short-wave infrared (B11), while dry or damp salt stays bright in B08 and B11.
    any box whose MNDWI 10th-90th percentile range exceeds 0.6 is dropped as a mixed surface
    brine boxes need median B11 <= 0.05 and median MNDWI > 0.2, otherwise they are dropped
    salt boxes with median B11 <= 0.02 and B08 <= 0.45 are standing brine over a white halite floor and become brine;
    salt boxes need median B11 >= 0.08 and B08 >= 0.45, otherwise they are dropped
    background boxes with median MNDWI > 0.2 are dropped
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from . import config
from .raster_utils import analysis_grid, read_geotiff, to_lonlat, to_utm

CLASSES = ("brine", "salt", "background")
BOX_FILE = config.LABELS_DIR / "label_boxes.csv"
COMPLEX_BBOXES = {
    "SQM_North": (-68.392, -23.512, -68.292, -23.440),
    "SQM_Central": (-68.447, -23.582, -68.333, -23.503),
    "ALB_South": (-68.372, -23.684, -68.279, -23.603),
}
CLASS_COLOURS = {"brine": (0, 90, 255), "salt": (255, 0, 255), "background": (255, 140, 0)}


def composite_path(month, sensor="s2"):
    folder = config.S2_COMPOSITE_DIR if sensor == "s2" else config.LANDSAT_COMPOSITE_DIR
    return folder / f"{sensor}_{month}.tif"


def load_composite(month, sensor="s2"):
    data, names, tags = read_geotiff(composite_path(month, sensor))
    scale = float(tags.get("scale", 10000))
    bands = {}
    for i, name in enumerate(names):
        layer = data[i].astype(np.float32)
        if name in config.S2_BANDS:
            layer[data[i] == -32768] = np.nan
            layer = layer / scale
        bands[name] = layer
    return bands, tags


def true_colour(bands, lo=0.02, hi=0.75, gamma=0.85):
    rgb = np.stack([bands["B04"], bands["B03"], bands["B02"]], axis=-1)
    rgb = np.clip((rgb - lo) / (hi - lo), 0, 1) ** gamma
    return (np.nan_to_num(rgb) * 255).astype(np.uint8)


def window_of(bbox, grid):
    x0, y0 = to_utm(bbox[0], bbox[3])
    x1, y1 = to_utm(bbox[2], bbox[1])
    r0, c0 = grid.xy_to_rowcol(x0, y0)
    r1, c1 = grid.xy_to_rowcol(x1, y1)
    return max(r0, 0), min(r1, grid.height), max(c0, 0), min(c1, grid.width)


def render_sheet(month, complex_name, out_path, upscale=2, step=25, boxes=None):
    grid = analysis_grid()
    bands, _ = load_composite(month)
    r0, r1, c0, c1 = window_of(COMPLEX_BBOXES[complex_name], grid)
    rgb = true_colour({k: v[r0:r1, c0:c1] for k, v in bands.items() if k in ("B02", "B03", "B04")})
    image = Image.fromarray(rgb).resize(((c1 - c0) * upscale, (r1 - r0) * upscale), Image.NEAREST)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for row in range((r0 // step + 1) * step, r1, step):
        y = (row - r0) * upscale
        draw.line([(0, y), (image.width, y)], fill=(255, 0, 0) if row % 100 == 0 else (120, 0, 0), width=1)
        draw.text((2, y + 1), str(row), fill=(255, 255, 0), font=font)
    for col in range((c0 // step + 1) * step, c1, step):
        x = (col - c0) * upscale
        draw.line([(x, 0), (x, image.height)], fill=(255, 0, 0) if col % 100 == 0 else (120, 0, 0), width=1)
        draw.text((x + 2, 2), str(col), fill=(255, 255, 0), font=font)
    if boxes is not None:
        for b in boxes.itertuples():
            colour = CLASS_COLOURS[b.label]
            draw.rectangle([((b.col0 - c0) * upscale, (b.row0 - r0) * upscale),
                            ((b.col1 - c0) * upscale, (b.row1 - r0) * upscale)], outline=colour, width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    return (r0, r1, c0, c1)


def load_boxes(path=BOX_FILE):
    boxes = pd.read_csv(path, comment="#", skipinitialspace=True)
    boxes["month"] = boxes["month"].astype(str)
    bad = ~boxes["label"].isin(CLASSES)
    if bad.any():
        raise ValueError(f"unknown labels: {boxes.loc[bad, 'label'].unique()}")
    boxes = boxes.reset_index(drop=True)
    boxes["box_id"] = np.arange(len(boxes))
    return boxes


def box_statistics(boxes, erode=1):
    rows_out = []
    for month, group in boxes.groupby("month"):
        bands, _ = load_composite(month)
        with np.errstate(divide="ignore", invalid="ignore"):
            mndwi = (bands["B03"] - bands["B11"]) / (bands["B03"] + bands["B11"])
        for b in group.itertuples():
            window = (slice(b.row0 + erode, b.row1 - erode + 1), slice(b.col0 + erode, b.col1 - erode + 1))
            m = mndwi[window]
            rows_out.append(dict(box_id=b.box_id, b08=float(np.nanmedian(bands["B08"][window])),
                                 b11=float(np.nanmedian(bands["B11"][window])), mndwi=float(np.nanmedian(m)),
                                 mndwi_p10=float(np.nanpercentile(m, 10)), mndwi_p90=float(np.nanpercentile(m, 90))))
    return boxes.merge(pd.DataFrame(rows_out), on="box_id", how="left")


def screen_boxes(boxes, erode=1):
    stats = box_statistics(boxes, erode)
    stats["label_visual"] = stats["label"]
    status, reason, label = [], [], []
    for s in stats.itertuples():
        new_label, keep, why = s.label, True, ""
        if s.mndwi_p90 - s.mndwi_p10 > 0.6:
            keep, why = False, "mixed surface"
        elif s.label == "brine" and not (s.b11 <= 0.05 and s.mndwi > 0.2):
            keep, why = False, "no liquid signature"
        elif s.label == "salt" and s.b11 <= 0.02 and s.b08 <= 0.45:
            new_label, why = "brine", "standing liquid over halite"
        elif s.label == "salt" and not (s.b11 >= 0.08 and s.b08 >= 0.45):
            keep, why = False, "ambiguous wetness"
        elif s.label == "background" and s.mndwi > 0.2:
            keep, why = False, "possible liquid"
        label.append(new_label)
        status.append("kept" if keep and new_label == s.label else "relabelled" if keep else "dropped")
        reason.append(why)
    stats["label"], stats["screen"], stats["screen_reason"] = label, status, reason
    return stats


def sample_pixels(boxes, erode=1):
    frames = []
    for month, group in boxes.groupby("month"):
        bands, _ = load_composite(month)
        for b in group.itertuples():
            rows = slice(b.row0 + erode, b.row1 - erode + 1)
            cols = slice(b.col0 + erode, b.col1 - erode + 1)
            block = {k: bands[k][rows, cols].ravel() for k in config.S2_BANDS}
            rr, cc = np.mgrid[rows, cols]
            frame = pd.DataFrame(block)
            frame["row"], frame["col"] = rr.ravel(), cc.ravel()
            frame["month"], frame["label"], frame["box_id"] = month, b.label, b.box_id
            frame["complex"] = b.complex
            frames.append(frame)
    pixels = pd.concat(frames, ignore_index=True)
    return pixels.dropna(subset=list(config.S2_BANDS))


def boxes_to_geojson(boxes, out_path=config.LABELS_DIR / "label_boxes.geojson"):
    grid = analysis_grid()
    features = []
    for b in boxes.itertuples():
        x0, y0 = grid.transform.c + b.col0 * grid.res, grid.transform.f - b.row0 * grid.res
        x1, y1 = grid.transform.c + (b.col1 + 1) * grid.res, grid.transform.f - (b.row1 + 1) * grid.res
        corners = [to_lonlat(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
        features.append(dict(type="Feature", properties=dict(month=b.month, label=b.label, complex=b.complex,
                                                             box_id=int(b.box_id)),
                             geometry=dict(type="Polygon", coordinates=[[list(map(float, c)) for c in corners]])))
    out_path.write_text(json.dumps(dict(type="FeatureCollection", features=features)))
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", nargs="*", help="months to render sheets for")
    parser.add_argument("--with-boxes", action="store_true")
    parser.add_argument("--out", default=str(config.CACHE_DIR / "label_sheets"))
    args = parser.parse_args()
    boxes = load_boxes() if args.with_boxes and BOX_FILE.exists() else None
    for month in args.render or []:
        for name in COMPLEX_BBOXES:
            subset = None if boxes is None else boxes[(boxes["month"] == month) & (boxes["complex"] == name)]
            window = render_sheet(month, name, Path(args.out) / f"{month}_{name}.png", boxes=subset)
            print(month, name, window)


if __name__ == "__main__":
    main()
