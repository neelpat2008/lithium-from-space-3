"""Earth Engine version of the pipeline: monthly Sentinel-2 composites, brine classifier, pond metrics and a timelapse.

It mirrors stac_pipeline.py, classify.py and metrics.py on Google Earth Engine (COPERNICUS/S2_SR_HARMONIZED), so it
needs an Earth Engine account linked to a Google Cloud project. It has NOT been run: no Earth Engine credentials were
available where this project was built, and every number in the README comes from the local Planetary Computer
pipeline. Compare its table with data/processed/pond_metrics_monthly.csv before relying on it.

Two choices differ from the usual Earth Engine recipe, for reasons found in the local run:
- The scene classification layer (SCL) is not used, because it labels bright salt crust as cloud on clear days.
  Clear scenes are picked by blue reflectance over natural dark crust near the ponds, as in the local pipeline.
  Cloud Score+ can mask partly cloudy scenes instead (--cloud-mask cloudscore).
- Brine comes from a random forest trained on the screened label boxes in data/labels, with the local features.
  The footprint here is brine in any of the trailing 12 months (the local version also counts pond salt).

Usage:
    python -m src.gee_pipeline --project YOUR_CLOUD_PROJECT --start 2016-01 --end 2026-11 --export drive
"""

import argparse
import json

import ee
import pandas as pd

from . import config
from .raster_utils import analysis_grid

S2 = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
EE_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
BANDS = list(config.S2_BANDS)
FEATURES = BANDS + ["MNDWI", "NDWI", "green_blue", "red_green", "brightness"]
TEST_MONTHS = ("2020-10", "2024-03")
CLOUD_SCORE_MIN = 0.6
GAMMA = 1 / 0.85


def init(project):
    ee.Initialize(project=project)


def grid_projection():
    t = analysis_grid().transform
    return ee.Projection(config.TARGET_CRS, [t.a, t.b, t.c, t.d, t.e, t.f])


def aoi():
    return ee.Geometry.Rectangle(list(config.POND_AOI_BBOX))


def complexes():
    data = json.loads((config.GEOMETRY_DIR / "pond_complexes.geojson").read_text())
    return ee.FeatureCollection([ee.Feature(ee.Geometry(f["geometry"]), {k: f["properties"][k] for k in
                                                                         ("complex", "operator")})
                                 for f in data["features"]])


def load_collection(start, end, cloud_mask="crust"):
    first = pd.Period(start, "M").start_time.strftime("%Y-%m-%d")
    after = (pd.Period(end, "M") + 1).start_time.strftime("%Y-%m-%d")
    collection = ee.ImageCollection(S2).filterBounds(aoi()).filterDate(first, after)
    if cloud_mask == "cloudscore":
        collection = collection.linkCollection(ee.ImageCollection(CLOUD_SCORE), ["cs_cdf"])

    def scale(image):
        bands = image.select(EE_BANDS, BANDS).divide(10000)
        if cloud_mask == "cloudscore":
            bands = bands.addBands(image.select("cs_cdf"))
        return ee.Image(bands.copyProperties(image, ["system:time_start", "system:index"]))

    return collection.map(scale)


def background_mask(collection):
    """Natural dark crust 0.5-4 km from the ponds: dark blue and bright SWIR in the dry-season median."""
    dry = collection.filter(ee.Filter.calendarRange(6, 11, "month")).median()
    ponds = complexes().geometry()
    ring = ponds.buffer(4000, 50).difference(ponds.buffer(500, 50), 50).intersection(aoi(), 50)
    crust = dry.select("B02").lt(config.S2_CRUST_MAX_BLUE).And(dry.select("B11").gt(config.S2_CRUST_MIN_SWIR))
    return crust.clip(ring).selfMask()


def with_cloud_fraction(image, background):
    """Share of the crust ring flagged as cloud; a scene that does not reach the ring counts as fully cloudy."""
    cloud = image.select("B02").gt(config.S2_CLOUD_BLUE).updateMask(background)
    fraction = cloud.reduceRegion(ee.Reducer.mean(), aoi(), 60, maxPixels=1e9).get("B02")
    return image.set("crust_cloud_fraction", ee.Algorithms.If(ee.Algorithms.IsEqual(fraction, None), 1, fraction))


def mask_partly_cloudy(image, background, cloud_mask):
    if cloud_mask == "cloudscore":
        return image.updateMask(image.select("cs_cdf").gte(CLOUD_SCORE_MIN)).select(BANDS)
    cloud = image.select("B02").gt(config.S2_CLOUD_BLUE).And(background).unmask(0).selfMask()
    blobs = cloud.connectedPixelCount(config.S2_MIN_CLOUD_BLOB_PX, True).gte(config.S2_MIN_CLOUD_BLOB_PX).unmask(0)
    near = blobs.focalMax(config.S2_CLOUD_BUFFER_M, "circle", "meters")
    return image.updateMask(near.Not()).select(BANDS)


def monthly_composite(collection, background, month, cloud_mask="crust"):
    """Median of clear scenes, or of partly cloudy scenes with clouds masked when fewer than two are clear. A month
    with no usable scene gives a fully masked image, so the metrics table still has a row for it."""
    start = ee.Date(pd.Period(month).start_time.strftime("%Y-%m-%d"))
    scenes = collection.filterDate(start, start.advance(1, "month")).map(
        lambda im: with_cloud_fraction(im, background))
    clear = scenes.filter(ee.Filter.lte("crust_cloud_fraction", config.S2_CLEAR_MAX_CLOUD)).select(BANDS)
    partly = scenes.filter(ee.Filter.lte("crust_cloud_fraction", config.S2_PARTIAL_MAX_CLOUD)).map(
        lambda im: mask_partly_cloudy(im, background, cloud_mask))
    chosen = ee.ImageCollection(ee.Algorithms.If(clear.size().gte(config.S2_MIN_CLEAR_SCENES), clear, partly))
    empty = ee.Image.constant([0] * len(BANDS)).rename(BANDS).toFloat().updateMask(ee.Image(0))
    composite = ee.Image(ee.Algorithms.If(chosen.size().gt(0), chosen.median(), empty))
    return composite.set({"system:time_start": start.millis(), "month": month, "n_scenes": chosen.size()})


def add_features(image):
    b = {name: image.select(name) for name in BANDS}
    return image.select(BANDS).addBands([
        b["B03"].subtract(b["B11"]).divide(b["B03"].add(b["B11"])).rename("MNDWI"),
        b["B03"].subtract(b["B08"]).divide(b["B03"].add(b["B08"])).rename("NDWI"),
        b["B03"].divide(b["B02"]).rename("green_blue"),
        b["B04"].divide(b["B03"]).rename("red_green"),
        b["B02"].add(b["B03"]).add(b["B04"]).divide(3).rename("brightness"),
    ])


def label_boxes():
    """Screened label boxes as rectangles on the analysis grid, eroded by one pixel like the local sampler."""
    boxes = pd.read_csv(config.LABELS_DIR / "label_boxes_screened.csv")
    boxes = boxes[boxes["screen"] != "dropped"]
    grid = analysis_grid()
    left, top, res = grid.transform.c, grid.transform.f, grid.res
    out = {}
    for b in boxes.itertuples():
        rect = ee.Geometry.Rectangle([left + (b.col0 + 1) * res, top - b.row1 * res,
                                      left + b.col1 * res, top - (b.row0 + 1) * res], config.TARGET_CRS, False)
        out.setdefault(b.month, []).append(ee.Feature(rect, {"brine": int(b.label == "brine"), "month": b.month}))
    return {month: ee.FeatureCollection(features) for month, features in out.items()}


def training_samples(composites, boxes):
    projection = grid_projection()
    samples = [add_features(composites[m]).sampleRegions(collection=fc, properties=["brine", "month"],
                                                         projection=projection, geometries=False)
               for m, fc in boxes.items() if m in composites]
    return ee.FeatureCollection(samples).flatten()


def balanced(samples, seed=42):
    """Equal numbers of brine and non-brine pixels (the local forest uses balanced class weights instead)."""
    brine = samples.filter(ee.Filter.eq("brine", 1)).randomColumn("r", seed)
    other = samples.filter(ee.Filter.eq("brine", 0)).randomColumn("r", seed)
    n = brine.size().min(other.size())
    return brine.sort("r").limit(n).merge(other.sort("r").limit(n))


def forest(mode="PROBABILITY"):
    return ee.Classifier.smileRandomForest(numberOfTrees=300, minLeafPopulation=5, seed=42).setOutputMode(mode)


def evaluate(samples):
    """Balanced accuracy on the two held-out label months, training on the other months."""
    test = samples.filter(ee.Filter.inList("month", list(TEST_MONTHS)))
    train = balanced(samples.filter(ee.Filter.inList("month", list(TEST_MONTHS)).Not()))
    model = forest("CLASSIFICATION").train(train, "brine", FEATURES)
    matrix = test.classify(model).errorMatrix("brine", "classification").getInfo()
    tnr = matrix[0][0] / max(sum(matrix[0]), 1)
    tpr = matrix[1][1] / max(sum(matrix[1]), 1)
    return dict(confusion=matrix, recall_brine=tpr, specificity=tnr, balanced_accuracy=(tpr + tnr) / 2)


def late_stage(composite, brine):
    """Late-stage brine by nearest k-means centre in (log green/blue, log red/green), centres from the local fit."""
    fit = json.loads((config.RESULTS_DIR / "stage_clusters.json").read_text())
    centres, late = fit["centers_log_green_blue_log_red_green"], fit["late_cluster"]
    lgb = composite.select("B03").divide(composite.select("B02")).log()
    lrg = composite.select("B04").divide(composite.select("B03")).log()
    distance = [lgb.subtract(cx).pow(2).add(lrg.subtract(cy).pow(2)) for cx, cy in centres]
    return brine.And(distance[late].lt(distance[1 - late]))


def metrics_collection(composites, model):
    """One feature per complex and month with brine, late-stage and footprint area, colour ratio and valid share."""
    area = ee.Image.pixelArea().divide(1e6)
    reducer = ee.Reducer.sum().combine(ee.Reducer.mean(), sharedInputs=True)
    history, tables = [], []
    for month, composite in composites.items():
        brine = add_features(composite).classify(model).gte(0.5).rename("brine")
        history = (history + [brine.unmask(0)])[-12:]
        footprint = ee.ImageCollection(history).max()
        stack = ee.Image.cat([
            brine.multiply(area).rename("brine_km2"),
            late_stage(composite, brine).multiply(area).rename("late_stage_km2"),
            footprint.multiply(area).rename("footprint_km2"),
            composite.select("B03").divide(composite.select("B02")).updateMask(brine).rename("color_ratio"),
            composite.select("B02").mask().unmask(0).rename("valid_fraction"),
        ])
        table = stack.reduceRegions(collection=complexes(), reducer=reducer, crs=config.TARGET_CRS,
                                    scale=config.TARGET_RES)
        tables.append(table.map(lambda f, m=month, c=composite: f.set({"date": m, "n_scenes": c.get("n_scenes")})))
    return ee.FeatureCollection(tables).flatten()


COLUMNS = {"date": "date", "operator": "operator", "complex": "complex", "brine_km2_sum": "brine_km2",
           "late_stage_km2_sum": "late_stage_km2", "color_ratio_mean": "color_ratio",
           "footprint_km2_sum": "footprint_km2", "valid_fraction_mean": "valid_fraction", "n_scenes": "n_scenes"}


def export(table, how="drive"):
    if how == "drive":
        task = ee.batch.Export.table.toDrive(collection=table, description="pond_metrics_gee", fileFormat="CSV",
                                             selectors=list(COLUMNS))
        task.start()
        print("Export started; watch it at https://code.earthengine.google.com/tasks", task.status())
        return None
    rows = [f["properties"] for f in table.getInfo()["features"]]
    frame = pd.DataFrame(rows)[list(COLUMNS)].rename(columns=COLUMNS).sort_values(["date", "complex"])
    frame.to_csv(config.PROCESSED_DIR / "gee_pond_metrics_monthly.csv", index=False)
    return frame


def timelapse_url(composites, dimensions=600, fps=6):
    """URL of an animated GIF of the true-colour composites (no geemap needed)."""
    frames = ee.ImageCollection([c.visualize(bands=["B04", "B03", "B02"], min=0.02, max=0.75, gamma=GAMMA)
                                 for c in composites.values()])
    return frames.getVideoThumbURL({"region": aoi(), "dimensions": dimensions, "framesPerSecond": fps,
                                    "crs": config.TARGET_CRS})


def run(project, start, end, cloud_mask="crust", how="drive"):
    init(project)
    collection = load_collection(start, end, cloud_mask)
    background = background_mask(collection)
    months = [str(p) for p in pd.period_range(start, end, freq="M")]
    composites = {m: monthly_composite(collection, background, m, cloud_mask) for m in months}
    samples = training_samples(composites, label_boxes())
    print("held-out accuracy:", json.dumps(evaluate(samples)))
    model = forest().train(balanced(samples), "brine", FEATURES)
    export(metrics_collection(composites, model), how)
    print("timelapse:", timelapse_url(composites))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    parser.add_argument("--start", default=config.S2_START)
    parser.add_argument("--end", default=config.S2_END)
    parser.add_argument("--cloud-mask", choices=("crust", "cloudscore"), default="crust")
    parser.add_argument("--export", choices=("drive", "download"), default="drive")
    args = parser.parse_args()
    run(args.project, args.start, args.end, args.cloud_mask, args.export)


if __name__ == "__main__":
    main()
