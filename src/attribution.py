"""Cross-check of the complex-to-operator attribution against OpenStreetMap operator tags.

Downloads every OSM way and node in the pond AOI that carries an operator tag, is mapped as a salt or evaporation pond,
or is an industrial site, stores the raw reply in data/raw/osm_pond_features.json, and tabulates operator tags by the
mapped complex that contains each feature. Operator site polygons are also intersected with each complex outline. The
written evidence, including company filings, is in data/geometry/ATTRIBUTION.md.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import LineString, Point, Polygon, shape

from . import config
from .raster_utils import to_utm

OVERPASS_URLS = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
                 "https://maps.mail.ru/osm/tools/overpass/api/interpreter")
HEADERS = {"User-Agent": "research-script/1.0", "Accept": "application/json"}
RAW_PATH = config.RAW_DIR / "osm_pond_features.json"


def overpass_query(bbox=config.POND_AOI_BBOX):
    west, south, east, north = bbox
    box = f"({south},{west},{north},{east})"
    selectors = [f'way["operator"]{box}', f'node["operator"]{box}', f'way["landuse"="salt_pond"]{box}',
                 f'way["basin"="evaporation"]{box}', f'way["industrial"]{box}', f'node["name"]{box}']
    return "[out:json][timeout:180];(" + ";".join(selectors) + ";);out geom;"


def download(attempts=3):
    """Query the public Overpass endpoints in turn until one answers."""
    errors = []
    for attempt in range(attempts):
        for url in OVERPASS_URLS:
            try:
                reply = requests.post(url, data={"data": overpass_query()}, headers=HEADERS, timeout=240)
                reply.raise_for_status()
                osm = reply.json()
            except (requests.RequestException, ValueError) as error:
                errors.append(f"{url}: {error}")
                continue
            osm["source_url"] = url
            RAW_PATH.write_text(json.dumps(osm, indent=1))
            return osm
        time.sleep(30 * (attempt + 1))
    raise RuntimeError("all Overpass endpoints failed:\n" + "\n".join(errors))


def operator_of(tags):
    raw = tags.get("operator", "")
    if "albemarle" in raw.lower():
        return "Albemarle"
    if "sqm" in raw.lower():
        return "SQM"
    return raw or "untagged"


def feature_geometry(element):
    if element["type"] == "node":
        return Point(element["lon"], element["lat"])
    coords = [(p["lon"], p["lat"]) for p in element.get("geometry", []) if p]
    if len(coords) >= 4 and coords[0] == coords[-1]:
        return Polygon(coords).buffer(0)
    return LineString(coords) if len(coords) >= 2 else None


def is_pond(tags):
    return tags.get("landuse") == "salt_pond" or tags.get("basin") == "evaporation" or tags.get("water") == "basin"


def utm(geometry):
    return shapely.transform(geometry, lambda xy: np.column_stack(to_utm(xy[:, 0], xy[:, 1])))


def tabulate(osm):
    complexes = {f["properties"]["complex"]: shape(f["geometry"]).buffer(0)
                 for f in json.loads((config.GEOMETRY_DIR / "pond_complexes.geojson").read_text())["features"]}
    rows, sites = [], []
    for element in osm["elements"]:
        tags = element.get("tags", {})
        geometry = feature_geometry(element)
        if geometry is None or geometry.is_empty:
            continue
        centre = geometry.representative_point()
        inside = next((name for name, outline in complexes.items() if outline.contains(centre)), "outside")
        rows.append(dict(osm_type=element["type"], osm_id=element["id"], name=tags.get("name", ""),
                         kind="pond" if is_pond(tags) else ("site" if "industrial" in tags else "other"),
                         operator=operator_of(tags), complex=inside, lon=round(centre.x, 5), lat=round(centre.y, 5)))
        if "industrial" in tags and isinstance(geometry, Polygon) and operator_of(tags) != "untagged":
            site = utm(geometry)
            share = {name: round(site.intersection(utm(outline)).area / utm(outline).area, 3)
                     for name, outline in complexes.items()}
            sites.append(dict(osm_id=element["id"], name=tags.get("name", ""), operator=operator_of(tags),
                              area_km2=round(site.area / 1e6, 1), share_of_complex=share))
    table = pd.DataFrame(rows).sort_values(["kind", "complex", "operator", "osm_id"])
    table.to_csv(config.RESULTS_DIR / "osm_features_by_complex.csv", index=False)
    ponds = table[table["kind"] == "pond"]
    crosstab = pd.crosstab(ponds["complex"], ponds["operator"])
    expected = ponds["complex"].map(config.COMPLEXES)
    tagged = ponds["operator"].isin(config.OPERATORS) & expected.notna()
    conflicts = int((tagged & (ponds["operator"] != expected)).sum())
    summary = dict(source=osm.get("source_url", OVERPASS_URLS[0]), n_features=len(table),
                   pond_operator_tags_by_complex=crosstab.to_dict("index"), operator_sites=sites,
                   ponds_tagged_with_other_operator=conflicts)
    (config.RESULTS_DIR / "osm_attribution.json").write_text(json.dumps(summary, indent=2))
    return crosstab, sites, conflicts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="reuse data/raw/osm_pond_features.json")
    args = parser.parse_args()
    config.ensure_dirs()
    osm = json.loads(RAW_PATH.read_text()) if args.offline and RAW_PATH.exists() else download()
    crosstab, sites, conflicts = tabulate(osm)
    print(crosstab.to_string())
    for site in sites:
        print(site)
    print("ponds tagged with the other operator:", conflicts)


if __name__ == "__main__":
    main()
