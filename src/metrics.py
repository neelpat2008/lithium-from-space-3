"""Monthly pond metrics per complex: brine area, late-stage brine area, colour, footprint, pond counts, data quality.

Every composite is classified inside the complex outlines: brine where the binary random forest gives a brine
probability of at least 0.5, and the remaining pixels split into pond salt or background by the three-class forest.
Two robustness versions of brine area are kept: the probability-weighted area and the MNDWI-threshold area. Brine
pixels are split into an early and a late stage by k-means on their chromaticity (log green/blue and log red/green),
fitted once on a pooled sample from all months; the cluster with the higher green/blue ratio is called late stage,
following the hypothesis that brine shifts from turquoise towards green and yellow as it concentrates. Footprint is
the area that held brine or pond salt at least once in the trailing twelve months. Crust flooding is tracked
separately in a reference zone of natural crust at least 500 m from any pond, so rain months can be flagged.
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import config
from .classify import classify_pixels, load_models
from .geometry import COMPLEX_IDS, available_months, load_rasters
from .labels import load_composite
from .raster_utils import analysis_grid, read_geotiff, write_geotiff

CLASSMAP_DIR = config.CACHE_DIR / "classmaps"
STAGE_MODEL = "kmeans_stage.joblib"
FULL_POND_SHARE = 0.5
FLOOD_MNDWI = 0.2


def chroma_features(b02, b03, b04):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([np.log(b03 / b02), np.log(b04 / b03)])


def hue_degrees(r, g, b):
    rgb = np.stack([r, g, b], axis=-1)
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    delta = np.where(mx - mn == 0, np.nan, mx - mn)
    hue = np.where(mx == r, ((g - b) / delta) % 6, np.where(mx == g, (b - r) / delta + 2, (r - g) / delta + 4))
    return hue * 60.0


def circular_mean_deg(values):
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    rad = np.deg2rad(values)
    return float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360)


def classmap_path(month):
    return CLASSMAP_DIR / f"class_{month}.tif"


def classify_all(months, overwrite=False):
    grid = analysis_grid()
    complex_id, _, _ = load_rasters()
    inside = complex_id > 0
    rf_bin, rf_multi, _ = load_models()
    for month in months:
        path = classmap_path(month)
        if path.exists() and not overwrite:
            continue
        bands, _ = load_composite(month)
        classes, prob = classify_pixels(bands, inside, rf_bin, rf_multi)
        write_geotiff(path, np.stack([classes, prob]), grid, band_names=["class", "brine_probability_pct"],
                      nodata=None, dtype="uint8")


def load_classmap(month, with_probability=False):
    data, _, _ = read_geotiff(classmap_path(month))
    return (data[0], data[1]) if with_probability else data[0]


def fit_stage_model(months, per_month=3000, seed=0):
    rng = np.random.default_rng(seed)
    samples = []
    for month in months:
        classes = load_classmap(month)
        idx = np.flatnonzero(classes == 1)
        if idx.size == 0:
            continue
        idx = rng.choice(idx, size=min(per_month, idx.size), replace=False)
        bands, _ = load_composite(month)
        samples.append(chroma_features(bands["B02"].flat[idx], bands["B03"].flat[idx], bands["B04"].flat[idx]))
    X = np.vstack(samples)
    X = X[np.isfinite(X).all(axis=1)]
    model = KMeans(n_clusters=2, n_init=20, random_state=seed).fit(X)
    late = int(np.argmax(model.cluster_centers_[:, 0]))
    joblib.dump(dict(model=model, late_cluster=late), config.MODEL_DIR / STAGE_MODEL)
    return model, late


def month_metrics(month, stage_model, late_cluster, complex_id, pond_id, reference, grid, threshold):
    bands, tags = load_composite(month)
    classes, prob = load_classmap(month, with_probability=True)
    has_prob = prob <= 100
    soft = np.where(has_prob, prob / 100.0, 0.0)
    uncertain = has_prob & (prob >= 30) & (prob <= 70)
    finite = np.isfinite(bands["B03"]) & np.isfinite(bands["B11"])
    with np.errstate(divide="ignore", invalid="ignore"):
        mndwi = (bands["B03"] - bands["B11"]) / (bands["B03"] + bands["B11"])
    brine = classes == 1
    stage = np.full(grid.shape, -1, dtype=np.int8)
    if brine.any():
        feats = chroma_features(bands["B02"][brine], bands["B03"][brine], bands["B04"][brine])
        ok = np.isfinite(feats).all(axis=1)
        labels = np.full(feats.shape[0], -1, dtype=np.int8)
        labels[ok] = (stage_model.predict(feats[ok]) == late_cluster).astype(np.int8)
        stage[brine] = labels
    ref_valid = reference & finite
    flood_frac = float((mndwi[ref_valid] > FLOOD_MNDWI).mean()) if ref_valid.any() else np.nan
    crust_mndwi = float(np.nanmedian(mndwi[ref_valid])) if ref_valid.any() else np.nan
    area = grid.pixel_area_km2
    rows = []
    for name, cid in COMPLEX_IDS.items():
        inside = complex_id == cid
        n_inside = int(inside.sum())
        b = brine & inside
        ratio = bands["B03"][b] / bands["B02"][b]
        hue = hue_degrees(bands["B04"][b], bands["B03"][b], bands["B02"][b])
        ponds_here = np.unique(pond_id[inside & (pond_id > 0)])
        if ponds_here.size:
            pond_total = np.bincount(pond_id[inside].ravel(), minlength=pond_id.max() + 1)
            pond_brine = np.bincount(pond_id[b].ravel(), minlength=pond_id.max() + 1)
            share = pond_brine[ponds_here] / np.maximum(pond_total[ponds_here], 1)
            n_full = int((share >= FULL_POND_SHARE).sum())
        else:
            n_full = 0
        rows.append(dict(
            month=month, complex=name, operator=config.COMPLEXES[name], complex_km2=n_inside * area,
            brine_km2=b.sum() * area,
            brine_soft_km2=float(soft[inside].sum() * area),
            brine_mndwi_km2=float(((mndwi > threshold) & inside).sum() * area),
            uncertain_km2=float((uncertain & inside).sum() * area),
            late_stage_km2=((stage == 1) & inside).sum() * area,
            early_stage_km2=((stage == 0) & inside).sum() * area,
            salt_km2=((classes == 2) & inside).sum() * area,
            color_ratio=float(np.nanmean(ratio)) if ratio.size else np.nan,
            hue_deg=circular_mean_deg(hue),
            mean_mndwi_brine=float(np.nanmean(mndwi[b])) if b.any() else np.nan,
            n_ponds_full=n_full, n_ponds=int(ponds_here.size),
            valid_fraction=float(finite[inside].mean()) if n_inside else np.nan,
            n_scenes=int(tags.get("n_scenes", 0)),
            crust_flood_fraction=flood_frac, crust_median_mndwi=crust_mndwi,
        ))
    return rows


def add_footprint(metrics, months, complex_id, skip=(), window=12):
    """Footprint: area that held brine or pond salt at any time in the trailing window months, left missing until a
    full window exists (before December 2016), because a shorter union understates it.

    footprint_km2 uses the valid pixels of every month. footprint_excl_bad_km2 leaves out the months in skip (and is
    missing for them), which shortens the window for a year after each one.
    """
    grid_area = analysis_grid().pixel_area_km2
    history, history_excl, footprint = [], [], {}
    for month in months:
        occupied = np.isin(load_classmap(month), (1, 2))
        history = (history + [occupied])[-window:]
        history_excl = (history_excl + [np.zeros_like(occupied) if month in skip else occupied])[-window:]
        union, union_excl = np.logical_or.reduce(history), np.logical_or.reduce(history_excl)
        full = len(history) == window
        for name, cid in COMPLEX_IDS.items():
            inside = complex_id == cid
            footprint[(month, name)] = (float((union & inside).sum() * grid_area) if full else np.nan,
                                        float((union_excl & inside).sum() * grid_area)
                                        if full and month not in skip else np.nan)
    keys = list(zip(metrics["month"], metrics["complex"]))
    metrics["footprint_km2"] = [footprint[k][0] for k in keys]
    metrics["footprint_excl_bad_km2"] = [footprint[k][1] for k in keys]
    return metrics


def bad_months(metrics):
    """Months the tests set to missing: the crust rain flag, or under config.VALID_SHARE of the complexes valid."""
    weighted = (metrics["valid_fraction"] * metrics["complex_km2"]).groupby(metrics["month"]).sum()
    share = weighted / metrics.groupby("month")["complex_km2"].sum()
    rain = metrics.groupby("month")["rain_flag"].any()
    return set(share.index[(share < config.VALID_SHARE) | rain])


def commissioning(months, complex_id, window=6, min_hits=4):
    """First month each pixel came into use (brine or pond salt in at least min_hits of the next window months)."""
    grid = analysis_grid()
    idx = np.flatnonzero(complex_id > 0)
    used = np.zeros((len(months), idx.size), dtype=bool)
    for i, month in enumerate(months):
        used[i] = np.isin(load_classmap(month).ravel()[idx], (1, 2))
    first = np.full(idx.size, -1, dtype=np.int16)
    for i in range(len(months)):
        span = used[i:i + window]
        need = int(np.ceil(span.shape[0] * min_hits / window))
        start = used[i] & (span.sum(axis=0) >= need) & (first < 0)
        first[start] = i
    raster = np.full(complex_id.shape, -1, dtype=np.int16)
    raster.flat[idx] = first
    write_geotiff(config.PROCESSED_DIR / "first_use_month.tif", raster, grid, band_names=["first_use_index"],
                  nodata=-1, dtype="int16", tags=dict(index_0=months[0], window=window, min_hits=min_hits))
    owner = complex_id.ravel()[idx]
    rows = []
    for name, cid in COMPLEX_IDS.items():
        counts = np.bincount(first[(owner == cid) & (first >= 0)], minlength=len(months))
        cumulative = np.cumsum(counts)
        for i, month in enumerate(months):
            rows.append(dict(month=month, complex=name, new_km2=counts[i] * grid.pixel_area_km2,
                             cumulative_km2=cumulative[i] * grid.pixel_area_km2))
    table = pd.DataFrame(rows)
    table.to_csv(config.PROCESSED_DIR / "pond_commissioning.csv", index=False, float_format="%.4f")
    return table


def flag_quality(metrics):
    by_month = metrics.groupby("month")["crust_flood_fraction"].first()
    med = by_month.median()
    mad = (by_month - med).abs().median()
    flooded = by_month > max(med + 6 * 1.4826 * mad, 0.01)
    metrics["rain_flag"] = metrics["month"].map(flooded).astype(bool)
    metrics["low_quality"] = (metrics["valid_fraction"] < config.VALID_SHARE) | (metrics["n_scenes"] < 1)
    return metrics


def run(overwrite=False):
    config.ensure_dirs()
    CLASSMAP_DIR.mkdir(parents=True, exist_ok=True)
    grid = analysis_grid()
    months = available_months()
    classify_all(months, overwrite)
    stage_model, late = fit_stage_model(months)
    complex_id, pond_id, reference = load_rasters()
    _, _, threshold = load_models()
    rows = []
    for month in months:
        rows.extend(month_metrics(month, stage_model, late, complex_id, pond_id, reference, grid, threshold))
    metrics = flag_quality(pd.DataFrame(rows))
    metrics = add_footprint(metrics, months, complex_id, skip=bad_months(metrics))
    commissioning(months, complex_id)
    metrics["month"] = pd.to_datetime(metrics["month"])
    metrics.to_csv(config.PROCESSED_DIR / "pond_metrics_monthly.csv", index=False, float_format="%.5f")
    total = metrics.groupby("month")[["brine_km2", "brine_soft_km2", "brine_mndwi_km2", "uncertain_km2",
                                      "late_stage_km2", "salt_km2", "footprint_km2",
                                      "footprint_excl_bad_km2"]].sum(min_count=1)
    total.to_csv(config.PROCESSED_DIR / "pond_metrics_total.csv", float_format="%.5f")
    centers = stage_model.cluster_centers_
    (config.RESULTS_DIR / "stage_clusters.json").write_text(json.dumps(dict(
        late_cluster=late, centers_log_green_blue_log_red_green=centers.tolist(),
        green_blue_ratio=np.exp(centers[:, 0]).tolist(), red_green_ratio=np.exp(centers[:, 1]).tolist()), indent=1))
    print(total.describe())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(args.overwrite)


if __name__ == "__main__":
    main()
