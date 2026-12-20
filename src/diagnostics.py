"""How often the Sen2Cor scene classification layer (SCL) calls clear salt flat cloud or snow.

For each clear dry-season reference date used to build the crust mask, this reads the SCL band over the pond area and
reports the share of pixels it labels cloud (classes 8, 9 and 10), cloud shadow (3) or snow (11). It reports these for
the whole area, for the natural crust and for the pond complexes. The reference dates are the clearest dry-season
scenes of each year (lowest scene cloud cover, largest dark-crust area), so on them every share should be close to
zero. The crust-brightness screen used in this project is not scored here, because these same dates define its crust
mask.
"""

import argparse
import concurrent.futures as cf

import numpy as np
import pandas as pd
import rasterio

from . import config
from .raster_utils import analysis_grid
from .stac_pipeline import (background_path, collect, group_datatakes, open_catalog, read_plan, search_items,
                            submit_reads)

SCL_CLOUD = (8, 9, 10)
SCL_SHADOW = (3,)
SCL_SNOW = (11,)


def reference_dates():
    with rasterio.open(background_path()) as src:
        return [pd.Timestamp(d) for d in src.tags()["dates"].split(",")]


def scene_rows(catalog, pool, grid, day, crust, ponds):
    datatakes = group_datatakes(search_items(catalog, day, day))
    tiles = datatakes.get(day.date())
    if not tiles:
        return None
    plan = read_plan(tiles, grid, grid.row_of_lat(config.S2_TILE_SPLIT_LAT))
    scl = collect(submit_reads(pool, tiles, plan, "SCL", grid, categorical=True), grid)
    valid = np.isfinite(scl)
    first = next(iter(tiles.values()))
    row = dict(date=str(day.date()), baseline=first.properties.get("s2:processing_baseline"),
               scene_cloud_cover=float(np.mean([t.properties.get("eo:cloud_cover", np.nan) for t in tiles.values()])))
    for name, classes in (("cloud", SCL_CLOUD), ("shadow", SCL_SHADOW), ("snow", SCL_SNOW)):
        hit = np.isin(scl, classes)
        for zone, mask in (("aoi", np.ones_like(valid)), ("crust", crust), ("ponds", ponds)):
            denominator = max((mask & valid).sum(), 1)
            row[f"scl_{name}_{zone}"] = float((hit & mask & valid).sum() / denominator)
    return row


def run():
    grid = analysis_grid()
    with rasterio.open(background_path()) as src:
        crust = src.read(1) == 1
    with rasterio.open(config.PROCESSED_DIR / "complex_id.tif") as src:
        ponds = src.read(1) > 0
    catalog = open_catalog()
    rows = []
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for day in reference_dates():
            row = scene_rows(catalog, pool, grid, day, crust, ponds)
            if row:
                rows.append(row)
                print(row["date"], row["baseline"], "SCL cloud %.3f, cloud on crust %.3f, snow in ponds %.3f" % (
                    row["scl_cloud_aoi"], row["scl_cloud_crust"], row["scl_snow_ponds"]))
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "scl_diagnostic.csv", index=False, float_format="%.4f")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()


if __name__ == "__main__":
    main()
