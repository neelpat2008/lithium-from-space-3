"""Run the whole project in order, from imagery download to figures.

Each step is a module that also runs on its own (python -m src.<module>). Downloads are cached under
LITHIUM_CACHE_DIR (default data/cache), so a rerun only fetches what is missing.

Run everything with ``python -m src.run_all``. ``--from analysis`` reuses downloads and metrics and redoes the tests
and figures; ``--skip landsat`` leaves out the Landsat cross-check.
"""

import argparse
import subprocess
import sys
import time

STEPS = [
    ("imagery", ["src.stac_pipeline"], "Sentinel-2 monthly composites (Planetary Computer)"),
    ("geometry", ["src.geometry"], "pond complex outlines, pond cells, crust reference zone"),
    ("attribution", ["src.attribution"], "OpenStreetMap operator tags by pond complex"),
    ("classifier", ["src.classify"], "label screening, brine classifier training and held-out accuracy"),
    ("metrics", ["src.metrics", "--overwrite"], "monthly pond metrics per complex (class maps rebuilt)"),
    ("exports", ["src.ground_truth"], "Chile lithium exports from UN Comtrade"),
    ("prices", ["src.prices"], "Banco Central de Chile and Guangzhou lithium prices"),
    ("market", ["src.market_data"], "stock prices and earnings dates"),
    ("landsat", ["src.landsat_pipeline", "--build"], "Landsat 8/9 composites, harmonisation and comparison"),
    ("analysis", ["src.analysis"], "registered and exploratory tests"),
    ("diagnostics", ["src.diagnostics"], "Sentinel-2 scene classification check on clear dates"),
    ("figures", ["src.figures"], "README figures"),
    ("timelapse", ["src.timelapse"], "animated GIF"),
]


def main():
    names = [name for name, _, _ in STEPS]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", choices=names, default=names[0], help="first step to run")
    parser.add_argument("--skip", nargs="*", choices=names, default=[], help="steps to leave out")
    args = parser.parse_args()
    for name, command, purpose in STEPS[names.index(args.start):]:
        if name in args.skip:
            continue
        print(f"\n=== {name}: {purpose}", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, "-m", *command], check=True)
        print(f"=== {name} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
