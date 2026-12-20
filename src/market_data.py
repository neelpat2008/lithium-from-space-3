"""Daily stock prices from Yahoo Finance and earnings-release dates from SEC EDGAR.

Albemarle's earnings releases are the 8-K filings that carry Item 2.02 (Results of Operations). Where a quarter has
an earlier Item 2.02 filing with preliminary results (2019Q3, 2020Q4, 2022Q4), the full earnings release is the event
and the earlier date is kept in earlier_results_8k. Dates in data/raw/alb_quarterly.csv, compiled from the releases,
take precedence where present. SQM files its releases as 6-Ks without item codes, so its dates come from
data/raw/sqm_quarterly.csv. Event day 0 is the first trading session in which investors could trade on
the news: the release day itself for releases before the open, the next session for releases after the close.
"""

import argparse
import time

import pandas as pd
import requests
import yfinance as yf

from . import config

SEC_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-script)", "Accept-Encoding": "gzip, deflate"}
ALB_CIK = 915913
SQM_CIK = 909037


def download_prices(tickers=config.TICKERS, start="2014-01-01", end=None):
    data = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False, threads=True)
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data
    close = close.dropna(how="all")
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "date"
    close.to_csv(config.RAW_DIR / "prices_daily.csv", float_format="%.6f")
    return close


def load_prices():
    return pd.read_csv(config.RAW_DIR / "prices_daily.csv", index_col="date", parse_dates=["date"])


def sec_json(url, retries=4):
    for attempt in range(retries):
        response = requests.get(url, headers=SEC_HEADERS, timeout=60)
        if response.status_code == 200:
            return response.json()
        time.sleep(2 * (attempt + 1))
    response.raise_for_status()
    return None


def sec_filings(cik):
    base = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    payload = sec_json(base)
    frames = [pd.DataFrame(payload["filings"]["recent"])]
    for extra in payload["filings"].get("files", []):
        frames.append(pd.DataFrame(sec_json(f"https://data.sec.gov/submissions/{extra['name']}")))
        time.sleep(0.2)
    filings = pd.concat(frames, ignore_index=True)
    filings["filingDate"] = pd.to_datetime(filings["filingDate"])
    filings["acceptance"] = (pd.to_datetime(filings["acceptanceDateTime"], utc=True)
                             .dt.tz_convert("America/New_York").dt.tz_localize(None))
    return filings


def release_timing(acceptance):
    minutes = acceptance.hour * 60 + acceptance.minute
    if minutes >= 16 * 60:
        return "after_close"
    if minutes < 9 * 60 + 30:
        return "before_open"
    return "during_session"


def event_day(release_date, timing, trading_days):
    release_date = pd.Timestamp(release_date).normalize()
    position = trading_days.searchsorted(release_date)
    if position >= len(trading_days):
        return pd.NaT
    if timing == "after_close" and trading_days[position] == release_date:
        position += 1
    return trading_days[position] if position < len(trading_days) else pd.NaT


def alb_earnings_events(start="2014-01-01"):
    filings = sec_filings(ALB_CIK)
    eightk = filings[(filings["form"] == "8-K") & filings["items"].fillna("").str.contains("2.02")]
    eightk = eightk[eightk["filingDate"] >= start].copy()
    eightk["timing"] = eightk["acceptance"].map(release_timing)
    eightk["release_date"] = eightk["acceptance"].dt.normalize()
    eightk["quarter"] = (eightk["release_date"] - pd.offsets.QuarterEnd(1)).dt.to_period("Q").astype(str)
    out = eightk[["quarter", "release_date", "timing", "acceptanceDateTime", "accessionNumber"]]
    out = out.sort_values("release_date")
    first = out.groupby("quarter")["release_date"].transform("min")
    out = out.assign(earlier_results_8k=first.where(first < out["release_date"]))
    return out.drop_duplicates("quarter", keep="last").reset_index(drop=True)


def sqm_6k_dates(start="2014-01-01"):
    filings = sec_filings(SQM_CIK)
    sixk = filings[(filings["form"] == "6-K") & (filings["filingDate"] >= start)].copy()
    return sixk[["filingDate", "acceptanceDateTime", "accessionNumber", "primaryDocument", "primaryDocDescription"]]


def build_events(prices):
    trading_days = prices.index.sort_values()
    alb = alb_earnings_events()
    alb_path = config.RAW_DIR / "alb_quarterly.csv"
    if alb_path.exists():
        compiled = pd.read_csv(alb_path, parse_dates=["release_date"]).dropna(subset=["release_date"])
        compiled = compiled.rename(columns={"release_timing": "timing"}).set_index("quarter")
        hit = alb["quarter"].isin(compiled.index)
        alb.loc[hit, "release_date"] = alb.loc[hit, "quarter"].map(compiled["release_date"]).values
        alb.loc[hit, "timing"] = alb.loc[hit, "quarter"].map(compiled["timing"]).values
    alb["ticker"] = "ALB"
    rows = [alb]
    sqm_path = config.RAW_DIR / "sqm_quarterly.csv"
    if sqm_path.exists():
        sqm = pd.read_csv(sqm_path, parse_dates=["release_date"])
        sqm = sqm.dropna(subset=["release_date"])
        sqm = sqm.rename(columns={"release_timing": "timing"})[["quarter", "release_date", "timing"]]
        sqm["timing"] = sqm["timing"].replace({"unknown": "after_close"})
        sqm["ticker"] = "SQM"
        rows.append(sqm)
    events = pd.concat(rows, ignore_index=True)
    events["event_day"] = [event_day(d, t, trading_days) for d, t in zip(events["release_date"], events["timing"])]
    events = events.dropna(subset=["event_day"]).sort_values(["ticker", "event_day"]).reset_index(drop=True)
    events.to_csv(config.RAW_DIR / "earnings_events.csv", index=False)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-prices", action="store_true")
    args = parser.parse_args()
    config.ensure_dirs()
    prices = load_prices() if args.skip_prices else download_prices()
    print(prices.tail(3))
    events = build_events(prices)
    print(events.groupby("ticker").agg(n=("quarter", "count"), first=("event_day", "min"), last=("event_day", "max")))
    print(events.tail(8).to_string(index=False))


if __name__ == "__main__":
    main()
