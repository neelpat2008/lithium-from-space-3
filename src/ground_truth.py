"""Chile's monthly lithium exports from UN Comtrade, converted to lithium carbonate equivalent (LCE).

HS 283691 is lithium carbonate and HS 282520 is lithium oxide and hydroxide (Chile ships the monohydrate). Lithium
sulphate has no HS6 line of its own; it sits in 283329 together with other sulphates, so it is downloaded for
inspection but kept out of the LCE total.

The public preview endpoint needs no key but serves one period per call and is rate limited, so each month is cached
as JSON under data/raw/comtrade. Set COMTRADE_KEY to use the subscription endpoint instead.
"""

import argparse
import json
import logging
import os
import time

import numpy as np
import pandas as pd
import requests

from . import config

PREVIEW_URL = "https://comtradeapi.un.org/public/v1/preview/C/M/HS"
FULL_URL = "https://comtradeapi.un.org/data/v1/get/C/M/HS"
CACHE = config.RAW_DIR / "comtrade"
PUBLICATION_LAG_DAYS = 40

log = logging.getLogger("ground_truth")


def cache_path(reporter, partner, flow, period):
    return CACHE / f"{reporter}_{partner}_{flow}_{period}.json"


def fetch_period(period, reporter=config.CHILE_COMTRADE_CODE, partner=0, flow="X", codes=tuple(config.HS_CODES),
                 session=None, refresh=False, retries=30):
    path = cache_path(reporter, partner, flow, period)
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    session = session or requests.Session()
    key = os.environ.get("COMTRADE_KEY")
    url = FULL_URL if key else PREVIEW_URL
    headers = {"Ocp-Apim-Subscription-Key": key} if key else {}
    params = dict(reporterCode=reporter, period=period, cmdCode=",".join(codes), flowCode=flow, partnerCode=partner)
    for attempt in range(retries):
        try:
            response = session.get(url, params=params, headers=headers, timeout=60)
        except requests.RequestException as exc:
            log.warning("%s: %s", period, exc)
            time.sleep(5 * (attempt + 1))
            continue
        if response.status_code == 429:
            time.sleep(2 + 3 * attempt)
            continue
        if response.status_code == 403 and "quota" in response.text.lower():
            log.warning("%s: Comtrade quota exhausted (%s); waiting 10 minutes", period, response.text[:120])
            time.sleep(600)
            continue
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            raise RuntimeError(f"{period}: {payload['error']}")
        rows = payload.get("data") or []
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows))
        return rows
    raise RuntimeError(f"Comtrade request for {period} kept failing")


def download(start="2010-01", end=None, pause=1.6, **kwargs):
    end = end or (pd.Timestamp.today() - pd.offsets.MonthBegin(2)).strftime("%Y-%m")
    session = requests.Session()
    records = []
    for p in pd.period_range(start, end, freq="M"):
        period = p.strftime("%Y%m")
        cached = cache_path(kwargs.get("reporter", config.CHILE_COMTRADE_CODE), kwargs.get("partner", 0),
                            kwargs.get("flow", "X"), period).exists()
        rows = fetch_period(period, session=session, **kwargs)
        records.extend(rows)
        if not cached:
            time.sleep(pause)
    return records


def tidy(records):
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["month"] = pd.to_datetime(df["period"].astype(str), format="%Y%m")
    df["tonnes"] = df["netWgt"].fillna(df["qty"]) / 1000.0
    df["usd"] = df["primaryValue"].astype(float)
    df["product"] = df["cmdCode"].astype(str).map(config.HS_CODES)
    df = df.dropna(subset=["product"])
    df = df.groupby(["month", "product"], as_index=False)[["tonnes", "usd"]].sum()
    return df


def build_exports(records):
    long = tidy(records)
    wide = long.pivot_table(index="month", columns="product", values=["tonnes", "usd"], aggfunc="sum")
    wide.columns = [f"{product}_{'t' if field == 'tonnes' else 'usd'}" for field, product in wide.columns]
    full_index = pd.date_range(wide.index.min(), wide.index.max(), freq="MS")
    wide = wide.reindex(full_index)
    wide.index.name = "month"
    for product in ("lithium_carbonate", "lithium_hydroxide", "other_sulphates"):
        for suffix in ("t", "usd"):
            col = f"{product}_{suffix}"
            if col not in wide:
                wide[col] = np.nan
    reported = wide[["lithium_carbonate_t", "lithium_hydroxide_t"]].notna().any(axis=1)
    carb = wide["lithium_carbonate_t"].fillna(0)
    hydro = wide["lithium_hydroxide_t"].fillna(0)
    wide["lce_t"] = np.where(reported, carb * config.LCE_FACTORS["lithium_carbonate"]
                             + hydro * config.LCE_FACTORS["lithium_hydroxide"], np.nan)
    wide["lithium_usd"] = np.where(reported, wide["lithium_carbonate_usd"].fillna(0)
                                   + wide["lithium_hydroxide_usd"].fillna(0), np.nan)
    wide["lce_t_3m"] = wide["lce_t"].rolling(3, min_periods=3).sum()
    wide["carbonate_unit_value"] = wide["lithium_carbonate_usd"] / wide["lithium_carbonate_t"]
    wide["hydroxide_unit_value"] = wide["lithium_hydroxide_usd"] / wide["lithium_hydroxide_t"]
    wide["lce_unit_value"] = wide["lithium_usd"] / wide["lce_t"]
    wide["sulphate_unit_value"] = wide["other_sulphates_usd"] / wide["other_sulphates_t"]
    wide["available_from"] = wide.index + pd.offsets.MonthEnd(1) + pd.Timedelta(days=PUBLICATION_LAG_DAYS)
    return wide


def load_exports():
    return pd.read_csv(config.PROCESSED_DIR / "chile_exports_monthly.csv", parse_dates=["month", "available_from"],
                       index_col="month")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2010-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config.ensure_dirs()
    records = download(args.start, args.end, refresh=args.refresh)
    exports = build_exports(records)
    exports.to_csv(config.PROCESSED_DIR / "chile_exports_monthly.csv")
    tidy(records).to_csv(config.RAW_DIR / "chile_lithium_exports_comtrade_long.csv", index=False)
    log.info("exports: %s to %s, %d months with data", exports.index.min().date(), exports.index.max().date(),
             int(exports["lce_t"].notna().sum()))


if __name__ == "__main__":
    main()
