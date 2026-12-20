"""Analysis grid definition and small raster I/O helpers shared by every stage."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.features import rasterize

from . import config


@dataclass(frozen=True)
class Grid:
    crs: str
    transform: Affine
    width: int
    height: int

    @property
    def res(self):
        return self.transform.a

    @property
    def bounds(self):
        left, top = self.transform.c, self.transform.f
        return left, top - self.height * self.res, left + self.width * self.res, top

    @property
    def shape(self):
        return self.height, self.width

    @property
    def pixel_area_km2(self):
        return (self.res * self.res) / 1e6

    def row_of_lat(self, lat, lon=None):
        lon = lon if lon is not None else (config.POND_AOI_BBOX[0] + config.POND_AOI_BBOX[2]) / 2
        x, y = to_utm(lon, lat, self.crs)
        return int(round((self.transform.f - y) / self.res))

    def xy_to_rowcol(self, x, y):
        return int(math.floor((self.transform.f - y) / self.res)), int(math.floor((x - self.transform.c) / self.res))

    def rowcol_to_xy(self, row, col):
        return self.transform.c + (col + 0.5) * self.res, self.transform.f - (row + 0.5) * self.res


def to_utm(lon, lat, crs=config.TARGET_CRS):
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)


def to_lonlat(x, y, crs=config.TARGET_CRS):
    return Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)


def analysis_grid(bbox=config.POND_AOI_BBOX, res=config.TARGET_RES, crs=config.TARGET_CRS):
    lons = [bbox[0], bbox[2], bbox[0], bbox[2]]
    lats = [bbox[1], bbox[1], bbox[3], bbox[3]]
    xs, ys = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lons, lats)
    left = math.floor(min(xs) / res) * res
    right = math.ceil(max(xs) / res) * res
    bottom = math.floor(min(ys) / res) * res
    top = math.ceil(max(ys) / res) * res
    transform = Affine(res, 0, left, 0, -res, top)
    return Grid(crs, transform, int(round((right - left) / res)), int(round((top - bottom) / res)))


def write_geotiff(path, array, grid, band_names=None, nodata=0, dtype=None, tags=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(array)
    if array.ndim == 2:
        array = array[None]
    dtype = dtype or array.dtype
    profile = dict(driver="GTiff", width=grid.width, height=grid.height, count=array.shape[0], dtype=dtype,
                   crs=grid.crs, transform=grid.transform, nodata=nodata, compress="deflate", predictor=2,
                   tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(dtype))
        if band_names:
            for i, name in enumerate(band_names, start=1):
                dst.set_band_description(i, name)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})


def read_geotiff(path):
    with rasterio.open(path) as src:
        data = src.read()
        names = [d or f"band{i + 1}" for i, d in enumerate(src.descriptions)]
        tags = src.tags()
    return data, names, tags


def rasterize_geometries(geometries, grid, values=None, fill=0, dtype="int32", all_touched=False):
    shapes = list(zip(geometries, values if values is not None else [1] * len(geometries)))
    if not shapes:
        return np.full(grid.shape, fill, dtype=dtype)
    return rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=fill, dtype=dtype,
                     all_touched=all_touched)
