"""Monthly cloud-screened Sentinel-2 L2A median composites over the pond AOI, from the Planetary Computer STAC API.

This mirrors the Earth Engine workflow in gee_pipeline.py but needs no Earth Engine account. Scenes processed with
baseline 04.00 or later carry a +1000 DN offset, which is removed here exactly as COPERNICUS/S2_SR_HARMONIZED does.

Cloud screening does not use the Sen2Cor scene classification layer (SCL). Over this salt flat the SCL labels bright
salt crust as cloud on clear days. On the clearest dry-season scene of each year it flags 1-66% of the AOI as cloud,
including 36-47% of pond pixels on scenes processed before baseline 04.00, and calls 13-22% of pond pixels snow
(results/scl_diagnostic.csv, from diagnostics.py). Instead, clouds are detected where they are easy
to see: over the dark natural crust that surrounds the ponds (blue reflectance near 0.10-0.20 when clear, above 0.28
under cloud). Scenes with less than 1% of the crust flagged are used whole; the residual flags on such scenes are new
stockpiles and seasonal salt efflorescence, not cloud. If a month has fewer than two of those, partly cloudy scenes
are added with a 1.5 km buffer around every cloud blob of at least 50 pixels, so nearby ponds and cloud shadows are
excluded as well. The per-pixel median of the retained observations is the monthly composite.
"""

import argparse
import concurrent.futures as cf
import json
import logging
import time
import warnings
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt, label

from . import config
from .raster_utils import analysis_grid, write_geotiff

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MULTIPLEX="YES",
    GDAL_HTTP_VERSION="2",
    GDAL_HTTP_MAX_RETRY="5",
    GDAL_HTTP_RETRY_DELAY="2",
    VSI_CACHE="TRUE",
    VSI_CACHE_SIZE="50000000",
)
NODATA = -32768
SCALE = 10000.0

log = logging.getLogger("stac_pipeline")


def open_catalog():
    return pystac_client.Client.open(config.STAC_URL, modifier=planetary_computer.sign_inplace)


def month_range(start, end):
    return [(p.year, p.month) for p in pd.period_range(start, end, freq="M")]


def tile_of(item):
    return item.id.split("_")[4].lstrip("T")


def search_items(catalog, start, end, bbox=config.POND_AOI_BBOX, query=None):
    for attempt in range(5):
        try:
            search = catalog.search(collections=[config.S2_COLLECTION], bbox=bbox,
                                    datetime=f"{start:%Y-%m-%d}/{end:%Y-%m-%d}", query=query)
            return [it for it in search.items() if tile_of(it) in config.S2_TILES]
        except Exception as exc:
            log.warning("STAC search failed for %s-%s (%s), retrying", start.date(), end.date(), exc)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"STAC search failed for {start.date()} to {end.date()}")


def search_month(catalog, year, month):
    start = pd.Timestamp(year=year, month=month, day=1)
    return search_items(catalog, start, start + pd.offsets.MonthEnd(1))


def group_datatakes(items):
    groups = defaultdict(dict)
    for item in sorted(items, key=lambda it: it.id):
        groups[item.datetime.date()][tile_of(item)] = item
    return dict(sorted(groups.items()))


def boa_offset(item):
    baseline = item.properties.get("s2:processing_baseline")
    try:
        return config.S2_BOA_OFFSET if float(baseline) >= config.S2_BOA_OFFSET_BASELINE else 0
    except (TypeError, ValueError):
        return config.S2_BOA_OFFSET if item.datetime.date() >= date(2022, 1, 25) else 0


def block_mean(data, factor):
    h, w = data.shape[0] // factor, data.shape[1] // factor
    blocks = data[: h * factor, : w * factor].reshape(h, factor, w, factor)
    valid = np.isfinite(blocks)
    total = np.where(valid, blocks, 0).sum(axis=(1, 3))
    count = valid.sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def read_rows(href, grid, row0, row1, categorical=False):
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        src_res = src.res[0]
        factor = int(round(grid.res / src_res))
        top = grid.transform.f - row0 * grid.res
        col_off = int(round((grid.transform.c - src.transform.c) / src_res))
        row_off = int(round((src.transform.f - top) / src_res))
        out_h, out_w = (row1 - row0) * factor, grid.width * factor
        raw = np.zeros((out_h, out_w), dtype=np.uint16)
        r0, r1 = max(row_off, 0), min(row_off + out_h, src.height)
        c0, c1 = max(col_off, 0), min(col_off + out_w, src.width)
        if r1 > r0 and c1 > c0:
            raw[r0 - row_off:r1 - row_off, c0 - col_off:c1 - col_off] = src.read(
                1, window=Window(c0, r0, c1 - c0, r1 - r0))
    data = raw.astype(np.float32)
    data[raw == 0] = np.nan
    if factor == 1:
        return data
    return data[::factor, ::factor] if categorical else block_mean(data, factor)


def fetch(item, asset, grid, row0, row1, categorical=False, retries=4):
    href = item.assets[asset].href
    for attempt in range(retries):
        try:
            return read_rows(href, grid, row0, row1, categorical)
        except Exception as exc:
            if attempt == retries - 1:
                raise
            log.warning("read failed %s %s (%s); re-signing and retrying", item.id, asset, exc)
            time.sleep(3 * (attempt + 1))
            href = planetary_computer.sign(item.assets[asset].href.split("?")[0])
    return None


def read_plan(tiles, grid, split_row):
    north, south = config.S2_TILES
    if north in tiles and south in tiles:
        return [(north, 0, split_row), (south, split_row, grid.height)]
    if north in tiles:
        return [(north, 0, grid.height)]
    if south in tiles:
        return [(south, 0, grid.height)]
    return []


def submit_reads(pool, tiles, plan, asset, grid, categorical=False):
    return [(r0, r1, pool.submit(fetch, tiles[t], asset, grid, r0, r1, categorical)) for t, r0, r1 in plan]


def collect(futures, grid):
    out = np.full(grid.shape, np.nan, dtype=np.float32)
    for r0, r1, fut in futures:
        block = fut.result()
        target = out[r0:r1]
        fill = np.isnan(target)
        target[fill] = block[fill]
    return out


def read_reflectance(pool, tiles, plan, band, grid):
    offset = boa_offset(next(iter(tiles.values())))
    return (collect(submit_reads(pool, tiles, plan, band, grid), grid) - offset) / SCALE


def background_path():
    return config.PROCESSED_DIR / "background_crust_mask.tif"


def build_background_mask(catalog, pool, grid, first_year=2016, last_year=2026):
    """Pixels that were dark, dry natural crust on one clear dry-season date in every year.

    These pixels never hosted a pond, a stockpile or plant infrastructure during the study period, so a bright
    blue reflectance there on any date can only be cloud.
    """
    split_row = grid.row_of_lat(config.S2_TILE_SPLIT_LAT)
    keep = np.ones(grid.shape, dtype=bool)
    used = []
    for year in range(first_year, last_year + 1):
        start, end = pd.Timestamp(year=year, month=6, day=1), pd.Timestamp(year=year, month=11, day=30)
        datatakes = {d: t for d, t in group_datatakes(search_items(catalog, start, end)).items()
                     if len(t) == len(config.S2_TILES)}
        if not datatakes:
            continue
        ranked = sorted(datatakes, key=lambda d: max(it.properties.get("eo:cloud_cover", 100)
                                                     for it in datatakes[d].values()))
        best = None
        for day in ranked[:4]:
            plan = read_plan(datatakes[day], grid, split_row)
            blue = read_reflectance(pool, datatakes[day], plan, "B02", grid)
            swir = read_reflectance(pool, datatakes[day], plan, "B11", grid)
            crust = np.isfinite(blue) & (blue < config.S2_CRUST_MAX_BLUE) & (swir > config.S2_CRUST_MIN_SWIR)
            if best is None or crust.mean() > best[1].mean():
                best = (day, crust)
        used.append(str(best[0]))
        keep &= best[1]
    write_geotiff(background_path(), keep.astype(np.uint8), grid, band_names=["crust"], nodata=255, dtype="uint8",
                  tags=dict(dates=",".join(used)))
    log.info("background crust mask: %.1f%% of AOI from %d reference dates", 100 * keep.mean(), len(used))
    return keep


def load_background_mask(catalog, pool, grid):
    path = background_path()
    if path.exists():
        with rasterio.open(path) as src:
            return src.read(1) == 1
    return build_background_mask(catalog, pool, grid)


def cloud_screen(blue, background):
    finite = np.isfinite(blue)
    usable = background & finite
    cloud = usable & (blue > config.S2_CLOUD_BLUE)
    fraction = float(cloud.sum() / max(usable.sum(), 1))
    return fraction, cloud, float(finite.mean())


def drop_small_blobs(flags, min_pixels):
    labelled, n = label(flags)
    if n == 0:
        return flags
    sizes = np.bincount(labelled.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[labelled]


def buffered_mask(cloud, grid):
    cloud = drop_small_blobs(cloud, config.S2_MIN_CLOUD_BLOB_PX)
    if not cloud.any():
        return np.zeros(grid.shape, dtype=bool)
    radius_px = config.S2_CLOUD_BUFFER_M / grid.res
    return distance_transform_edt(~cloud) <= radius_px


def nanmedian_stack(stack):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(stack, axis=0)


def process_month(catalog, pool, grid, background, year, month, out_dir, overwrite=False):
    tag = f"{year:04d}-{month:02d}"
    out_path = out_dir / f"s2_{tag}.tif"
    meta_path = out_dir / f"s2_{tag}.json"
    if meta_path.exists() and not overwrite:
        meta = json.loads(meta_path.read_text())
        if out_path.exists() or not meta.get("written", True):
            return meta
    t0 = time.time()
    datatakes = group_datatakes(search_month(catalog, year, month))
    split_row = grid.row_of_lat(config.S2_TILE_SPLIT_LAT)
    plans = {d: read_plan(t, grid, split_row) for d, t in datatakes.items()}
    plans = {d: p for d, p in plans.items() if p}
    blue_jobs = {d: submit_reads(pool, datatakes[d], plans[d], "B02", grid) for d in plans}
    screened = []
    for day in plans:
        offset = boa_offset(next(iter(datatakes[day].values())))
        blue = (collect(blue_jobs[day], grid) - offset) / SCALE
        fraction, cloud, coverage = cloud_screen(blue, background)
        screened.append(dict(day=day, blue=blue, cloud=cloud, fraction=fraction, coverage=coverage))
    covered = [s for s in screened if s["coverage"] >= 0.5]
    for s in covered:
        s["clear"] = s["fraction"] <= config.S2_CLEAR_MAX_CLOUD
    clear = [s for s in covered if s["clear"]]
    if len(clear) >= config.S2_MIN_CLEAR_SCENES:
        chosen = clear
    else:
        chosen = [s for s in covered if s["fraction"] <= config.S2_PARTIAL_MAX_CLOUD]
    chosen_days = {s["day"] for s in chosen}
    scene_log = [dict(month=tag, date=str(s["day"]), tiles=",".join(sorted(datatakes[s["day"]])),
                      coverage=round(s["coverage"], 4), cloud_fraction=round(s["fraction"], 4),
                      baseline=next(iter(datatakes[s["day"]].values())).properties.get("s2:processing_baseline"),
                      clear=bool(s.get("clear", False)), used=s["day"] in chosen_days) for s in screened]
    meta = dict(month=tag, n_datatakes=len(datatakes), n_used=len(chosen), scenes=scene_log, written=False)
    if not chosen:
        meta_path.write_text(json.dumps(meta, indent=1))
        log.info("%s: no usable scenes (%d datatakes)", tag, len(datatakes))
        return meta
    other_bands = [b for b in config.S2_BANDS if b != "B02"]
    jobs = {(i, b): submit_reads(pool, datatakes[s["day"]], plans[s["day"]], b, grid)
            for i, s in enumerate(chosen) for b in other_bands}
    reflectance = np.full((len(chosen), len(config.S2_BANDS)) + grid.shape, np.nan, dtype=np.float32)
    for i, s in enumerate(chosen):
        offset = boa_offset(next(iter(datatakes[s["day"]].values())))
        for j, band in enumerate(config.S2_BANDS):
            reflectance[i, j] = s["blue"] if band == "B02" else (collect(jobs[(i, band)], grid) - offset) / SCALE
        mask = ~np.isfinite(reflectance[i]).all(axis=0)
        if not s["clear"]:
            mask |= buffered_mask(s["cloud"], grid)
        reflectance[i][:, mask] = np.nan
    median = nanmedian_stack(reflectance)
    valid_count = np.isfinite(reflectance[:, 0]).sum(axis=0).astype(np.int16)
    scaled = np.where(np.isfinite(median), np.clip(np.round(median * SCALE), -32767, 32767), NODATA)
    stack = np.concatenate([scaled, valid_count[None]], axis=0).astype(np.int16)
    write_geotiff(out_path, stack, grid, band_names=list(config.S2_BANDS) + ["valid_count"], nodata=NODATA,
                  dtype="int16", tags=dict(month=tag, n_scenes=len(chosen), scale=SCALE,
                                           dates=",".join(str(s["day"]) for s in chosen)))
    meta.update(written=True, valid_fraction=float(np.isfinite(median[0]).mean()),
                mean_valid_count=float(valid_count.mean()), seconds=round(time.time() - t0, 1))
    meta_path.write_text(json.dumps(meta, indent=1))
    log.info("%s: %d/%d scenes, valid %.3f, mean obs %.1f, %.0fs", tag, len(chosen), len(datatakes),
             meta["valid_fraction"], meta["mean_valid_count"], meta["seconds"])
    return meta


def run(start, end, months=None, workers=16, overwrite=False, concurrent_months=2):
    config.ensure_dirs()
    grid = analysis_grid()
    catalog = open_catalog()
    targets = [tuple(map(int, m.split("-"))) for m in months] if months else month_range(start, end)
    fetch_pool = cf.ThreadPoolExecutor(max_workers=workers)
    month_pool = cf.ThreadPoolExecutor(max_workers=concurrent_months)
    try:
        background = load_background_mask(catalog, fetch_pool, grid)
        futures = {month_pool.submit(process_month, catalog, fetch_pool, grid, background, y, m,
                                     config.S2_COMPOSITE_DIR, overwrite): (y, m) for y, m in targets}
        for fut in cf.as_completed(futures):
            y, m = futures[fut]
            try:
                fut.result()
            except Exception as exc:
                log.error("%04d-%02d failed: %s", y, m, exc)
    finally:
        month_pool.shutdown(wait=True)
        fetch_pool.shutdown(wait=True)
    write_scene_log()


def write_scene_log():
    rows = []
    for meta_path in sorted(config.S2_COMPOSITE_DIR.glob("s2_*.json")):
        rows.extend(json.loads(meta_path.read_text()).get("scenes", []))
    if rows:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(config.PROCESSED_DIR / "s2_scene_log.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=config.S2_START)
    parser.add_argument("--end", default=config.S2_END)
    parser.add_argument("--months", default=None, help="comma-separated YYYY-MM list, overrides start/end")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--concurrent-months", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    months = args.months.split(",") if args.months else None
    run(args.start, args.end, months, args.workers, args.overwrite, args.concurrent_months)


if __name__ == "__main__":
    main()
