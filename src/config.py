"""Project-wide paths, areas of interest and constants."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
GEOMETRY_DIR = DATA_DIR / "geometry"
LABELS_DIR = DATA_DIR / "labels"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = Path(os.environ.get("LITHIUM_CACHE_DIR", str(DATA_DIR / "cache")))
S2_COMPOSITE_DIR = CACHE_DIR / "s2_composites"
LANDSAT_COMPOSITE_DIR = CACHE_DIR / "landsat_composites"
MODEL_DIR = CACHE_DIR / "models"

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_COLLECTION = "sentinel-2-l2a"
LANDSAT_COLLECTION = "landsat-c2-l2"

SALAR_BBOX = (-68.6, -24.0, -68.0, -23.0)
POND_AOI_BBOX = (-68.45, -23.69, -68.275, -23.43)
TARGET_CRS = "EPSG:32719"
TARGET_RES = 20
LANDSAT_RES = 30

S2_TILES = ("19KEQ", "19KEP")
S2_TILE_SPLIT_LAT = -23.55
S2_BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")
S2_BOA_OFFSET_BASELINE = 4.0
S2_BOA_OFFSET = 1000
S2_CRUST_MAX_BLUE = 0.20
S2_CRUST_MIN_SWIR = 0.15
S2_CLOUD_BLUE = 0.28
S2_CLEAR_MAX_CLOUD = 0.01
S2_PARTIAL_MAX_CLOUD = 0.30
S2_MIN_CLEAR_SCENES = 2
S2_MIN_CLOUD_BLOB_PX = 50
S2_CLOUD_BUFFER_M = 1500
S2_START = "2016-01"
S2_END = "2026-11"

LANDSAT_BANDS = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir08", "B11": "swir16", "B12": "swir22"}
LANDSAT_PLATFORMS = ("landsat-8", "landsat-9")
LANDSAT_SCALE = 0.0000275
LANDSAT_OFFSET = -0.2
LANDSAT_START = "2013-04"
LANDSAT_END = "2026-11"

OPERATORS = ("SQM", "Albemarle")
COMPLEXES = {
    "SQM_North": "SQM",
    "SQM_Central": "SQM",
    "ALB_South": "Albemarle",
}

HS_CODES = {
    "283691": "lithium_carbonate",
    "282520": "lithium_hydroxide",
    "283329": "other_sulphates",
}
LCE_FACTORS = {
    "lithium_carbonate": 1.0,
    "lithium_hydroxide": 0.880,
    "lithium_sulfate": 0.672,
}
CHILE_COMTRADE_CODE = 152

TICKERS = ("SQM", "ALB", "LIT", "SPY")

RESIDENCE_MONTHS = {"SQM": (13, 16), "ALB": (18, 24)}
VALID_SHARE = 0.9
LAG_RANGE = range(0, 25)
QUARTER_LAG_RANGE = range(0, 9)


def ensure_dirs():
    for path in (RAW_DIR, GEOMETRY_DIR, LABELS_DIR, PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR,
                 CACHE_DIR, S2_COMPOSITE_DIR, LANDSAT_COMPOSITE_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)
