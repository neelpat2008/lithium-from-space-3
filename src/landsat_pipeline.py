"""Landsat 8/9 monthly composites on the Sentinel-2 analysis grid, harmonised to Sentinel-2 and classified for brine.

Landsat extends the pond record back to April 2013 and is a second, independent sensor for checking the Sentinel-2
series. Collection 2 Level-2 surface reflectance (DN * 0.0000275 - 0.2) is resampled from 30 m to the 20 m grid
(bilinear) and screened for cloud over the natural crust exactly as Sentinel-2 is; the blue band behaves the same way
there. Each band is then put on the Sentinel-2 scale with a linear fit between matched quantiles of same-month
composites from 2016-2026, and the Sentinel-2 random forest is applied unchanged. Landsat's NIR band is narrower than
Sentinel-2 B08, so the quantile fit corrects its level but not differences in band shape. The overlap comparison and
the label-box accuracy written by `compare` measure how much that matters.

A month is bad when under 90% of pond pixels, or under 90% of the whole grid, is valid. Landsat often has one or two
dates a month, and cloud elsewhere in a single scene leaves haze and shadow over the ponds that the screen misses.
"""

import argparse
import concurrent.futures as cf
import json
import logging
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from . import config
from .classify import classify_pixels, load_holdout_models, load_models
from .geometry import COMPLEX_IDS, load_rasters
from .labels import composite_path, load_composite
from .raster_utils import analysis_grid, write_geotiff
from .stac_pipeline import (GDAL_ENV, NODATA, SCALE, buffered_mask, cloud_screen, load_background_mask,
                            month_range, nanmedian_stack, open_catalog)

SENSOR = "landsat"
QUANTILES = np.arange(1, 100)
HARMONISATION_FILE = "landsat_to_s2.json"
METRICS_FILE = "landsat_pond_metrics.csv"
WET_CRUST_Z = 6.0
MIN_VALID = 0.9
HTTP_ENV = dict(GDAL_ENV, GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20")

log = logging.getLogger("landsat_pipeline")


def search_month(catalog, year, month):
    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthEnd(1)
    for attempt in range(5):
        try:
            search = catalog.search(collections=[config.LANDSAT_COLLECTION], bbox=config.POND_AOI_BBOX,
                                    datetime=f"{start:%Y-%m-%d}/{end:%Y-%m-%d}",
                                    query={"platform": {"in": list(config.LANDSAT_PLATFORMS)}})
            return list(search.items())
        except Exception as exc:
            log.warning("STAC search failed for %s (%s), retrying", start.strftime("%Y-%m"), exc)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"STAC search failed for {start:%Y-%m}")


def group_dates(items):
    groups = defaultdict(list)
    for item in sorted(items, key=lambda it: it.id):
        groups[item.datetime.date()].append(item)
    return dict(sorted(groups.items()))


def read_band(item, asset, grid, retries=4):
    href = item.assets[asset].href
    for attempt in range(retries):
        try:
            with rasterio.Env(**HTTP_ENV), rasterio.open(href) as src, WarpedVRT(
                    src, crs=grid.crs, transform=grid.transform, width=grid.width, height=grid.height,
                    resampling=Resampling.bilinear, src_nodata=0, nodata=0) as vrt:
                raw = vrt.read(1)
            data = raw.astype(np.float32) * config.LANDSAT_SCALE + config.LANDSAT_OFFSET
            data[raw == 0] = np.nan
            return data
        except Exception as exc:
            if attempt == retries - 1:
                raise
            log.warning("read failed %s %s (%s); re-signing and retrying", item.id, asset, exc)
            time.sleep(3 * (attempt + 1))
            href = planetary_computer.sign(item.assets[asset].href.split("?")[0])
    return None


def submit_date(pool, items, band, grid):
    return [pool.submit(read_band, it, config.LANDSAT_BANDS[band], grid) for it in items]


def collect_date(futures, grid):
    out = np.full(grid.shape, np.nan, dtype=np.float32)
    for future in futures:
        block = future.result()
        fill = np.isnan(out)
        out[fill] = block[fill]
    return out


def process_month(catalog, pool, grid, background, year, month, overwrite=False):
    tag = f"{year:04d}-{month:02d}"
    out_path = composite_path(tag, SENSOR)
    meta_path = out_path.with_suffix(".json")
    if meta_path.exists() and not overwrite:
        return json.loads(meta_path.read_text())
    t0 = time.time()
    dates = group_dates(search_month(catalog, year, month))
    blue_jobs = {day: submit_date(pool, items, "B02", grid) for day, items in dates.items()}
    screened, failed = [], []
    for day, items in dates.items():
        try:
            blue = collect_date(blue_jobs[day], grid)
        except Exception as exc:
            log.warning("%s: skipped %s after a failed read (%s)", tag, day, exc)
            failed.append(str(day))
            continue
        fraction, cloud, coverage = cloud_screen(blue, background)
        screened.append(dict(day=day, items=items, blue=blue, cloud=cloud, fraction=fraction, coverage=coverage,
                             clear=fraction <= config.S2_CLEAR_MAX_CLOUD))
    covered = [s for s in screened if s["coverage"] >= 0.5]
    clear = [s for s in covered if s["clear"]]
    chosen = clear if len(clear) >= config.S2_MIN_CLEAR_SCENES else [
        s for s in covered if s["fraction"] <= config.S2_PARTIAL_MAX_CLOUD]
    meta = dict(month=tag, n_dates=len(dates), n_used=len(chosen), written=False,
                scenes=[dict(month=tag, date=str(s["day"]), items=",".join(it.id for it in s["items"]),
                             coverage=round(s["coverage"], 4), cloud_fraction=round(s["fraction"], 4),
                             clear=bool(s["clear"]), used=any(s is c for c in chosen)) for s in screened])
    if not chosen:
        meta_path.write_text(json.dumps(meta, indent=1))
        log.info("%s: no usable Landsat scenes (%d dates)", tag, len(dates))
        return meta
    jobs = {(i, b): submit_date(pool, s["items"], b, grid) for i, s in enumerate(chosen) for b in config.S2_BANDS
            if b != "B02"}
    reflectance = np.full((len(chosen), len(config.S2_BANDS)) + grid.shape, np.nan, dtype=np.float32)
    for i, s in enumerate(chosen):
        try:
            for j, band in enumerate(config.S2_BANDS):
                reflectance[i, j] = s["blue"] if band == "B02" else collect_date(jobs[(i, band)], grid)
        except Exception as exc:
            log.warning("%s: skipped %s after a failed read (%s)", tag, s["day"], exc)
            failed.append(str(s["day"]))
            reflectance[i] = np.nan
            continue
        mask = ~np.isfinite(reflectance[i]).all(axis=0)
        if not s["clear"]:
            mask |= buffered_mask(s["cloud"], grid)
        reflectance[i][:, mask] = np.nan
    kept = [i for i, s in enumerate(chosen) if str(s["day"]) not in failed]
    meta.update(n_used=len(kept), failed_reads=failed)
    for scene in meta["scenes"]:
        scene["used"] = scene["used"] and scene["date"] not in failed
    if not kept:
        meta_path.write_text(json.dumps(meta, indent=1))
        log.info("%s: every usable Landsat date failed to read", tag)
        return meta
    chosen, reflectance = [chosen[i] for i in kept], reflectance[kept]
    median = nanmedian_stack(reflectance)
    valid_count = np.isfinite(reflectance[:, 0]).sum(axis=0).astype(np.int16)
    scaled = np.where(np.isfinite(median), np.clip(np.round(median * SCALE), -32767, 32767), NODATA)
    write_geotiff(out_path, np.concatenate([scaled, valid_count[None]]).astype(np.int16), grid,
                  band_names=list(config.S2_BANDS) + ["valid_count"], nodata=NODATA, dtype="int16",
                  tags=dict(month=tag, n_scenes=len(chosen), scale=SCALE, sensor=SENSOR,
                            dates=",".join(str(s["day"]) for s in chosen)))
    meta.update(written=True, valid_fraction=float(np.isfinite(median[0]).mean()), seconds=round(time.time() - t0, 1))
    meta_path.write_text(json.dumps(meta, indent=1))
    log.info("%s: %d/%d dates, valid %.3f, %.0fs", tag, len(chosen), len(dates), meta["valid_fraction"],
             meta["seconds"])
    return meta


def build(start=config.LANDSAT_START, end=config.LANDSAT_END, workers=16, concurrent_months=3, overwrite=False):
    config.ensure_dirs()
    grid = analysis_grid()
    catalog = open_catalog()
    fetch_pool = cf.ThreadPoolExecutor(max_workers=workers)
    month_pool = cf.ThreadPoolExecutor(max_workers=concurrent_months)
    try:
        background = load_background_mask(catalog, fetch_pool, grid)
        futures = {month_pool.submit(process_month, catalog, fetch_pool, grid, background, y, m, overwrite): (y, m)
                   for y, m in month_range(start, end)}
        for fut in cf.as_completed(futures):
            y, m = futures[fut]
            try:
                fut.result()
            except Exception as exc:
                log.error("%04d-%02d failed: %s", y, m, exc)
    finally:
        month_pool.shutdown(wait=True)
        fetch_pool.shutdown(wait=True)


def landsat_months():
    return sorted(p.stem.split("_")[1] for p in config.LANDSAT_COMPOSITE_DIR.glob(f"{SENSOR}_*.tif"))


def fit_harmonisation(min_valid=0.99):
    """Per-band linear map from Landsat to Sentinel-2 reflectance, fitted on matched quantiles of same-month
    composites."""
    s2_months = {p.stem.split("_")[1] for p in config.S2_COMPOSITE_DIR.glob("s2_*.tif")}
    pairs = {b: ([], []) for b in config.S2_BANDS}
    used = []
    for month in [m for m in landsat_months() if m in s2_months]:
        s2, _ = load_composite(month, "s2")
        ls, _ = load_composite(month, SENSOR)
        both = np.logical_and.reduce([np.isfinite(s2[b]) & np.isfinite(ls[b]) for b in config.S2_BANDS])
        if both.mean() < min_valid:
            continue
        used.append(month)
        for b in config.S2_BANDS:
            pairs[b][0].append(np.percentile(ls[b][both], QUANTILES))
            pairs[b][1].append(np.percentile(s2[b][both], QUANTILES))
    coefficients = {}
    for b, (x, y) in pairs.items():
        x, y = np.concatenate(x), np.concatenate(y)
        slope, intercept = np.polyfit(x, y, 1)
        residual = y - (slope * x + intercept)
        coefficients[b] = dict(slope=float(slope), intercept=float(intercept),
                               rmse=float(np.sqrt(np.mean(residual ** 2))))
    out = dict(months=used, n_months=len(used), quantiles="1-99", coefficients=coefficients)
    (config.MODEL_DIR / HARMONISATION_FILE).write_text(json.dumps(out, indent=1))
    (config.RESULTS_DIR / "landsat_harmonisation.json").write_text(json.dumps(out, indent=1))
    return out


def harmonised(month, coefficients):
    bands, tags = load_composite(month, SENSOR)
    for b in config.S2_BANDS:
        c = coefficients[b]
        bands[b] = bands[b] * c["slope"] + c["intercept"]
    return bands, tags


def month_metrics(month, coefficients, models, complex_id, reference, grid):
    bands, tags = harmonised(month, coefficients)
    classes, prob = classify_pixels(bands, complex_id > 0, *models[:2])
    finite = np.logical_and.reduce([np.isfinite(bands[b]) for b in config.S2_BANDS])
    with np.errstate(divide="ignore", invalid="ignore"):
        mndwi = (bands["B03"] - bands["B11"]) / (bands["B03"] + bands["B11"])
    ref = reference & finite
    row = dict(month=month, n_scenes=int(tags.get("n_scenes", 0)),
               crust_median_mndwi=float(np.nanmedian(mndwi[ref])) if ref.any() else np.nan)
    area = grid.pixel_area_km2
    inside_all = complex_id > 0
    row["valid_share"] = float(finite[inside_all].mean())
    row["scene_valid_share"] = float(finite.mean())
    for name, cid in COMPLEX_IDS.items():
        inside = complex_id == cid
        row[f"brine_{name}"] = float(((classes == 1) & inside).sum() * area)
        row[f"valid_{name}"] = float(finite[inside].mean())
    row["brine_km2"] = sum(row[f"brine_{n}"] for n in COMPLEX_IDS)
    row["brine_soft_km2"] = float(np.where((prob <= 100) & inside_all, prob / 100.0, 0).sum() * area)
    return row


def metrics():
    grid = analysis_grid()
    complex_id, _, reference = load_rasters()
    coefficients = json.loads((config.MODEL_DIR / HARMONISATION_FILE).read_text())["coefficients"]
    models = load_models()
    rows = [month_metrics(m, coefficients, models, complex_id, reference, grid) for m in landsat_months()]
    frame = pd.DataFrame(rows)
    frame["month"] = pd.to_datetime(frame["month"])
    frame = frame.set_index("month").sort_index().asfreq("MS")
    z = (frame["crust_median_mndwi"] - frame["crust_median_mndwi"].median()) / (
        1.4826 * (frame["crust_median_mndwi"] - frame["crust_median_mndwi"].median()).abs().median())
    frame["wet_crust"] = z > WET_CRUST_Z
    frame["bad"] = ~(frame["valid_share"] >= MIN_VALID) | ~(frame["scene_valid_share"] >= MIN_VALID)
    frame.to_csv(config.PROCESSED_DIR / METRICS_FILE, float_format="%.5f")
    return frame


def load_metrics():
    frame = pd.read_csv(config.PROCESSED_DIR / METRICS_FILE, index_col="month", parse_dates=True).asfreq("MS")
    frame["bad"] = frame["bad"].astype("boolean").fillna(True).astype(bool)
    frame["wet_crust"] = frame["wet_crust"].astype("boolean").fillna(False).astype(bool)
    return frame


def label_box_accuracy(coefficients, models):
    """Brine-vs-rest accuracy of the harmonised Landsat classification on the screened label boxes (eroded by 1 px).

    With the production forests every label month is in sample (they were fitted on the Sentinel-2 pixels of these
    boxes), so that figure measures transfer between sensors. Only the hold-out forests give an out-of-sample figure,
    and only for the two test months.
    """
    boxes = pd.read_csv(config.LABELS_DIR / "label_boxes_screened.csv")
    boxes = boxes[boxes["screen"] != "dropped"]
    rows = []
    for month, group in boxes.groupby("month"):
        if not composite_path(month, SENSOR).exists():
            continue
        bands, _ = harmonised(month, coefficients)
        mask = np.zeros(bands["B02"].shape, dtype=bool)
        truth = np.zeros(bands["B02"].shape, dtype=np.int8)
        for b in group.itertuples():
            window = (slice(b.row0 + 1, b.row1), slice(b.col0 + 1, b.col1))
            mask[window] = True
            truth[window] = 1 if b.label == "brine" else 2
        classes, _ = classify_pixels(bands, mask, *models[:2])
        scored = mask & (classes > 0)
        is_brine, called = truth[scored] == 1, classes[scored] == 1
        tpr = float((called & is_brine).sum() / max(is_brine.sum(), 1))
        tnr = float((~called & ~is_brine).sum() / max((~is_brine).sum(), 1))
        rows.append(dict(month=month, n_pixels=int(scored.sum()), n_brine=int(is_brine.sum()), recall_brine=tpr,
                         specificity=tnr, balanced_accuracy=(tpr + tnr) / 2,
                         test_month=month in ("2020-10", "2024-03")))
    return pd.DataFrame(rows)


def growth(series):
    values = series.where(series > 0)
    return np.log(values) - np.log(values.shift(12))


def compare():
    """Agreement between the Landsat and Sentinel-2 brine-area series over the months both sensors cover."""
    from .analysis import monthly_panel
    ls = load_metrics()
    s2 = monthly_panel().loc["2016-01":"2026-11"]
    coefficients = json.loads((config.MODEL_DIR / HARMONISATION_FILE).read_text())["coefficients"]
    out = dict(n_landsat_months=int(len(ls)), n_landsat_bad=int(ls["bad"].sum()),
               landsat_wet_crust_months=[d.strftime("%Y-%m") for d in ls.index[ls["wet_crust"]]])
    columns = dict(total=("brine_km2", "brine_km2"), SQM_North=("brine_SQM_North", "brine_SQM_North"),
                   SQM_Central=("brine_SQM_Central", "brine_SQM_Central"),
                   ALB_South=("brine_ALB_South", "brine_ALB_South"))
    for name, (lcol, scol) in columns.items():
        a = ls[lcol].where(~ls["bad"])
        b = s2[scol].where(~s2["bad"].astype(bool))
        level = pd.concat([a, b], axis=1, keys=["landsat", "s2"]).dropna()
        yoy = pd.concat([growth(a), growth(b)], axis=1, keys=["landsat", "s2"]).dropna()
        out[name] = dict(n_level=int(len(level)), corr_level=float(level.corr().iloc[0, 1]),
                         mean_landsat_km2=float(level["landsat"].mean()), mean_s2_km2=float(level["s2"].mean()),
                         n_yoy=int(len(yoy)), corr_yoy=float(yoy.corr().iloc[0, 1]))
    accuracy = label_box_accuracy(coefficients, load_models())
    holdout = label_box_accuracy(coefficients, load_holdout_models())
    accuracy["balanced_accuracy_holdout_forest"] = holdout["balanced_accuracy"].values
    accuracy.to_csv(config.RESULTS_DIR / "landsat_label_accuracy.csv", index=False, float_format="%.4f")
    if len(accuracy):
        test = accuracy["test_month"]
        out["label_box_balanced_accuracy_all_production_forest"] = float(accuracy["balanced_accuracy"].mean())
        out["label_box_balanced_accuracy_test_months_production_forest"] = float(
            accuracy.loc[test, "balanced_accuracy"].mean())
        out["label_box_balanced_accuracy_test_months_holdout_forest"] = float(
            accuracy.loc[test, "balanced_accuracy_holdout_forest"].mean())
    (config.RESULTS_DIR / "landsat_vs_s2.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="download and composite Landsat scenes")
    parser.add_argument("--start", default=config.LANDSAT_START)
    parser.add_argument("--end", default=config.LANDSAT_END)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--concurrent-months", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.build:
        build(args.start, args.end, args.workers, args.concurrent_months, args.overwrite)
    fit = fit_harmonisation()
    log.info("harmonisation fitted on %d months: %s", fit["n_months"],
             {b: round(c["slope"], 3) for b, c in fit["coefficients"].items()})
    metrics()
    log.info("comparison: %s", json.dumps(compare(), indent=1))


if __name__ == "__main__":
    main()
