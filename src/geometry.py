"""Pond complex outlines, individual pond cells and the crust reference zone.

A pixel counts as pond if its MNDWI exceeded 0.2 in at least six monthly composites over 2016-2026, which keeps every
pond that held brine or brine-soaked salt for half a year and drops crust that was flooded briefly by rain. Pond pixels
are grouped into the three complexes by location, each complex is outlined by the union of its pond pixels buffered by
100 m and shrunk back by 50 m (a net margin of about 50 m) with holes filled, and individual pond cells are separated
by eroding one pixel along the berms.

Attribution of complexes to operators is documented in data/geometry/ATTRIBUTION.md.
"""

import argparse
import json

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import shapes
from scipy.ndimage import binary_closing, binary_erosion, label
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import unary_union

from . import config
from .labels import COMPLEX_BBOXES, load_composite
from .raster_utils import analysis_grid, rasterize_geometries, to_lonlat, to_utm, write_geotiff

WET_MNDWI = 0.2
MIN_WET_MONTHS = 6
MIN_POND_PX = 20
COMPLEX_IDS = {name: i + 1 for i, name in enumerate(config.COMPLEXES)}


def available_months(sensor="s2"):
    folder = config.S2_COMPOSITE_DIR if sensor == "s2" else config.LANDSAT_COMPOSITE_DIR
    return sorted(p.stem.split("_")[1] for p in folder.glob(f"{sensor}_*.tif"))


def wet_frequency(months):
    grid = analysis_grid()
    wet = np.zeros(grid.shape, dtype=np.int16)
    seen = np.zeros(grid.shape, dtype=np.int16)
    for month in months:
        bands, _ = load_composite(month)
        with np.errstate(divide="ignore", invalid="ignore"):
            mndwi = (bands["B03"] - bands["B11"]) / (bands["B03"] + bands["B11"])
        finite = np.isfinite(mndwi)
        seen += finite
        wet += finite & (mndwi > WET_MNDWI)
    return wet, seen


def assign_complexes(pond, grid):
    closed = binary_closing(pond, structure=np.ones((9, 9), dtype=bool))
    labelled, n = label(closed)
    complex_map = np.zeros(grid.shape, dtype=np.uint8)
    windows = {}
    for name, bbox in COMPLEX_BBOXES.items():
        x0, y0 = to_utm(bbox[0], bbox[3])
        x1, y1 = to_utm(bbox[2], bbox[1])
        r0, c0 = grid.xy_to_rowcol(x0, y0)
        r1, c1 = grid.xy_to_rowcol(x1, y1)
        windows[name] = (max(r0, 0), min(r1, grid.height), max(c0, 0), min(c1, grid.width))
    for comp in range(1, n + 1):
        rows, cols = np.nonzero(labelled == comp)
        if len(rows) < 200:
            continue
        r, c = rows.mean(), cols.mean()
        for name, (r0, r1, c0, c1) in windows.items():
            if r0 <= r <= r1 and c0 <= c <= c1:
                complex_map[(labelled == comp) & pond] = COMPLEX_IDS[name]
    return complex_map


def mask_to_polygon(mask, grid, buffer_m=100.0):
    polys = [shape(geom) for geom, value in shapes(mask.astype(np.uint8), mask=mask, transform=grid.transform)
             if value == 1]
    merged = unary_union(polys).buffer(buffer_m).buffer(-buffer_m / 2)
    parts = getattr(merged, "geoms", [merged])
    filled = unary_union([Polygon(p.exterior) for p in parts])
    return filled.simplify(10)


def to_lonlat_geom(geom):
    return shapely.transform(geom, lambda xy: np.column_stack(to_lonlat(xy[:, 0], xy[:, 1])))


def individual_ponds(pond, complex_map, grid):
    eroded = binary_erosion(pond, structure=np.ones((3, 3), dtype=bool))
    labelled, n = label(eroded)
    sizes = np.bincount(labelled.ravel())
    pond_map = np.zeros(grid.shape, dtype=np.int32)
    records = []
    next_id = 1
    for comp in np.flatnonzero(sizes >= MIN_POND_PX):
        if comp == 0:
            continue
        cells = labelled == comp
        owner = np.bincount(complex_map[cells], minlength=len(COMPLEX_IDS) + 1)
        owner[0] = 0
        if owner.max() == 0:
            continue
        pond_map[cells] = next_id
        complex_name = [k for k, v in COMPLEX_IDS.items() if v == int(owner.argmax())][0]
        records.append(dict(pond_id=next_id, complex=complex_name, operator=config.COMPLEXES[complex_name],
                            area_km2=float(cells.sum() * grid.pixel_area_km2)))
        next_id += 1
    return pond_map, records


def build(months=None):
    config.ensure_dirs()
    grid = analysis_grid()
    months = months or available_months()
    wet, seen = wet_frequency(months)
    pond = wet >= MIN_WET_MONTHS
    complex_map = assign_complexes(pond, grid)
    write_geotiff(config.PROCESSED_DIR / "wet_month_count.tif", wet, grid, band_names=["wet_months"], nodata=-1,
                  dtype="int16", tags=dict(n_months=len(months), mndwi=WET_MNDWI))
    features, outlines = [], {}
    for name, cid in COMPLEX_IDS.items():
        outline = mask_to_polygon(complex_map == cid, grid)
        outlines[name] = outline
        features.append(dict(type="Feature", geometry=mapping(to_lonlat_geom(outline)),
                             properties=dict(complex=name, operator=config.COMPLEXES[name], complex_id=cid,
                                             outline_area_km2=round(outline.area / 1e6, 3),
                                             pond_area_km2=round(float((complex_map == cid).sum()
                                                                       * grid.pixel_area_km2), 3))))
    (config.GEOMETRY_DIR / "pond_complexes.geojson").write_text(json.dumps(dict(type="FeatureCollection",
                                                                                features=features)))
    outline_raster = rasterize_geometries([outlines[n] for n in COMPLEX_IDS], grid,
                                          values=list(COMPLEX_IDS.values()), dtype="uint8")
    write_geotiff(config.PROCESSED_DIR / "complex_id.tif", outline_raster, grid, band_names=["complex_id"],
                  nodata=255, dtype="uint8")
    pond_map, records = individual_ponds(pond, outline_raster, grid)
    write_geotiff(config.PROCESSED_DIR / "pond_id.tif", pond_map, grid, band_names=["pond_id"], nodata=-1,
                  dtype="int32")
    pond_features = []
    for geom, value in shapes(pond_map, mask=pond_map > 0, transform=grid.transform):
        rec = records[int(value) - 1]
        pond_features.append(dict(type="Feature", geometry=mapping(to_lonlat_geom(shape(geom))), properties=rec))
    (config.GEOMETRY_DIR / "ponds.geojson").write_text(json.dumps(dict(type="FeatureCollection",
                                                                       features=pond_features)))
    with rasterio.open(config.PROCESSED_DIR / "background_crust_mask.tif") as src:
        crust = src.read(1) == 1
    near = rasterize_geometries([o.buffer(500) for o in outlines.values()], grid, dtype="uint8") > 0
    reference = crust & ~near
    write_geotiff(config.PROCESSED_DIR / "crust_reference_zone.tif", reference.astype(np.uint8), grid,
                  band_names=["reference"], nodata=255, dtype="uint8")
    summary = pd.DataFrame(records).groupby("complex").agg(n_ponds=("pond_id", "count"),
                                                           pond_area_km2=("area_km2", "sum"))
    summary.to_csv(config.PROCESSED_DIR / "pond_inventory_summary.csv")
    print(summary)
    print({f["properties"]["complex"]: f["properties"]["outline_area_km2"] for f in features})
    return outlines


def load_rasters():
    with rasterio.open(config.PROCESSED_DIR / "complex_id.tif") as src:
        complex_id = src.read(1)
    with rasterio.open(config.PROCESSED_DIR / "pond_id.tif") as src:
        pond_id = src.read(1)
    with rasterio.open(config.PROCESSED_DIR / "crust_reference_zone.tif") as src:
        reference = src.read(1) == 1
    return complex_id, pond_id, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    build()


if __name__ == "__main__":
    main()
