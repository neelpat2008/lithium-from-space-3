"""Lithium price series used by the price tests.

BCCh lithium price: lithium carbonate 99.5% min, FOB South America, as published by Asian Metal; USD/kg on business
days from 2018-01-31, from the Banco Central de Chile statistics database (series F019.PPB.PRE.37.D). If BCCH_TOKEN
(or BCCH_USER and BCCH_PASS) is set, the SieteRestWS API is used. Otherwise the series comes from the "Export to
Excel" button of the public daily commodity table. BCCh asks database users to register and to credit the source.

GFEX lithium carbonate futures, main continuous contract: CNY/t from the 2023-07-21 listing, from Sina's public
daily quote endpoint. It is converted to USD with the yfinance CNY=X rate.

Export unit value: the FOB value per kilogram of Chile's lithium carbonate exports, from the Comtrade data built in
ground_truth.py. It is the only price that covers 2016-2017.
"""

import argparse
import io
import json
import logging
import os
import re

import numpy as np
import pandas as pd
import requests

from . import config
from .ground_truth import load_exports

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; research-script)"
BCCH_BASE = "https://si3.bcentral.cl"
BCCH_TABLE = "/Siete/ES/Siete/Cuadro/CAP_EI/MN_EI11/EI_PROD_BAS_DIARIO/638358101053598187"
BCCH_SERIES = "F019.PPB.PRE.37.D"
BCCH_API = BCCH_BASE + "/SieteRestWS/SieteRestWS.ashx"
SINA_URL = ("https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_LC0=/"
            "InnerFuturesNewService.getDailyKLine?symbol=LC0")
BCCH_FILE = config.RAW_DIR / "bcch_lithium_price_daily.csv"
GFEX_FILE = config.RAW_DIR / "gfex_lc0_daily.csv"
FX_FILE = config.RAW_DIR / "usdcny_daily.csv"
MONTHLY_FILE = config.PROCESSED_DIR / "lithium_prices_monthly.csv"


def session():
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def bcch_from_api(start="2018-01-01", end=None):
    params = dict(function="GetSeries", timeseries=BCCH_SERIES, firstdate=start,
                  lastdate=end or pd.Timestamp.today().strftime("%Y-%m-%d"))
    if os.environ.get("BCCH_TOKEN"):
        params["token"] = os.environ["BCCH_TOKEN"]
    else:
        params["user"], params["pass"] = os.environ["BCCH_USER"], os.environ["BCCH_PASS"]
    reply = session().get(BCCH_API, params=params, timeout=120).json()
    if int(reply.get("Codigo", -1)) != 0:
        raise RuntimeError(f"BCCh API error {reply.get('Codigo')}: {reply.get('Descripcion')}")
    obs = pd.DataFrame(reply["Series"]["Obs"])
    obs = obs[obs["statusCode"] == "OK"]
    return pd.Series(pd.to_numeric(obs["value"]).values, index=pd.to_datetime(obs["indexDateString"], dayfirst=True),
                     name="usd_per_kg")


def bcch_from_public_table():
    s = session()
    page = s.get(BCCH_BASE + BCCH_TABLE, timeout=120).text
    token = re.search(r'name="__RequestVerificationToken" type="hidden" value="([^"]+)"', page).group(1)
    code = re.search(r'id="codCuadro" name="codCuadro" value="([^"]+)"', page).group(1)
    meta = json.loads(re.search(r"var cuadroSeriesMeta = (\[.*?\]);", page, re.S).group(1))
    items = [dict(m, page=1) for m in meta if m["serie_id"] == BCCH_SERIES]
    if not items:
        raise RuntimeError("lithium series not found in the BCCh daily commodity table")
    reply = s.post(BCCH_BASE + "/Siete/ES/Siete/DownloadExcel", timeout=300,
                   headers={"Referer": BCCH_BASE + BCCH_TABLE},
                   data={"__RequestVerificationToken": token, "IsVertical": "true", "IsFullSeries": "true",
                         "codCuadro": code, "Series": json.dumps(items, ensure_ascii=False), "frecuencia": "DAILY",
                         "calculo": "NONE", "fechaInicio": "", "fechaDiaria": "", "fechaTermino": "",
                         "SoloSeries": "N"})
    reply.raise_for_status()
    raw = pd.read_excel(io.BytesIO(reply.content), sheet_name=0, header=None)
    header = raw.index[raw[0].astype(str).str.strip() == "Periodo"][0]
    table = raw.iloc[header + 1:].set_axis(raw.iloc[header].tolist(), axis=1).set_index("Periodo")
    table.index = pd.to_datetime(table.index)
    values = pd.to_numeric(table.iloc[:, 0], errors="coerce").dropna()
    return values.rename("usd_per_kg")


def download_bcch(overwrite=False):
    if BCCH_FILE.exists() and not overwrite:
        return
    if os.environ.get("BCCH_TOKEN") or os.environ.get("BCCH_USER"):
        series = bcch_from_api()
    else:
        series = bcch_from_public_table()
    series.index.name = "date"
    series.sort_index().to_csv(BCCH_FILE)
    log.info("BCCh lithium price: %d obs, %s to %s", len(series), series.index.min().date(), series.index.max().date())


def download_gfex(overwrite=False):
    if GFEX_FILE.exists() and not overwrite:
        return
    text = session().get(SINA_URL, timeout=120).text
    payload = re.search(r"\((\[.*\])\)", text, re.S).group(1)
    frame = pd.DataFrame(json.loads(payload)).rename(columns=dict(d="date", o="open", h="high", l="low", c="close",
                                                                  v="volume", p="open_interest", s="settle"))
    frame["date"] = pd.to_datetime(frame["date"])
    for column in frame.columns.drop("date"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.sort_values("date").to_csv(GFEX_FILE, index=False)
    log.info("GFEX LC0: %d days, %s to %s", len(frame), frame["date"].min().date(), frame["date"].max().date())


def download_fx(overwrite=False):
    if FX_FILE.exists() and not overwrite:
        return
    import yfinance as yf
    data = yf.download("CNY=X", start="2023-01-01", auto_adjust=False, progress=False)
    close = data["Close"].squeeze().rename("cny_per_usd")
    close.index.name = "date"
    close.dropna().to_csv(FX_FILE)


def load_daily(path, column):
    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return frame[column]


def build_monthly():
    bcch = load_daily(BCCH_FILE, "usd_per_kg")
    monthly = pd.DataFrame({"bcch_usd_kg": bcch.resample("MS").mean(), "bcch_usd_kg_last": bcch.resample("MS").last(),
                            "bcch_n_obs": bcch.resample("MS").count()})
    if GFEX_FILE.exists() and FX_FILE.exists():
        gfex = load_daily(GFEX_FILE, "close")
        fx = load_daily(FX_FILE, "cny_per_usd").reindex(gfex.index, method="ffill")
        monthly = monthly.join(pd.DataFrame({"gfex_cny_t": gfex.resample("MS").mean(),
                                             "gfex_usd_kg": (gfex / fx / 1000).resample("MS").mean()}), how="outer")
    exports = load_exports()
    unit = exports
    monthly = monthly.join(pd.DataFrame({"carbonate_unit_value_usd_kg": unit["carbonate_unit_value"] / 1000,
                                         "unit_value_available_from": unit["available_from"]}), how="outer")
    monthly.index.name = "month"
    monthly = monthly[monthly.index >= "2010-01-01"]
    monthly["bcch_available_from"] = monthly.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=7)
    monthly.to_csv(MONTHLY_FILE, float_format="%.4f")
    return monthly


def load_monthly():
    frame = pd.read_csv(MONTHLY_FILE, parse_dates=["month", "unit_value_available_from", "bcch_available_from"])
    return frame.set_index("month")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config.ensure_dirs()
    download_bcch(args.overwrite)
    for step in (download_gfex, download_fx):
        try:
            step(args.overwrite)
        except Exception as error:
            log.warning("%s failed: %s", step.__name__, error)
    monthly = build_monthly()
    print(monthly.dropna(subset=["bcch_usd_kg"]).iloc[np.r_[0:3, -3:0]].select_dtypes("number").round(3).to_string())


if __name__ == "__main__":
    main()
