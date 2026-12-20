"""Validation, price and event-study tests (project steps 5 to 8), as fixed in docs/PREREGISTRATION.md, without the
plan's 12-month lag.

The plan ran the export validation, the late-stage test, the company tests and the event study at a 12-month lag (four
quarters). That lag is dropped. Those tests now run at the lag that fits best over the scanned range and at the brine
residence times SQM and Albemarle publish (config.RESIDENCE_MONTHS), and are written under "lag_tests" in
results/analysis_results.json. A lag picked from several gets a placebo that repeats the same choice on every circular
shift of the satellite series. Tests the plan fixed without that lag (footprint, both price hypotheses, the forward
test) stay under "registered", and everything else is under "exploratory". Lag profiles and the event table are also
saved as CSV files, and results/summary.md collects the headline numbers.
"""

import argparse
import json

import numpy as np
import pandas as pd

from . import config
from .ground_truth import load_exports
from .market_data import load_prices
from .prices import load_monthly as load_monthly_prices
from .stats_tests import (ar_residuals, circular_shift_placebo, event_bootstrap, holm, lag_profile,
                          lagged_regression, leave_one_year_out, log_growth, market_model_car, max_t_placebo, ols,
                          permutation_placebo, slope_summary)

SQM_COMPLEXES = ("SQM_North", "SQM_Central")
ALB_COMPLEXES = ("ALB_South",)
MEASURES = ("brine_km2", "late_stage_km2", "early_stage_km2", "brine_soft_km2", "brine_mndwi_km2", "uncertain_km2",
            "salt_km2", "footprint_km2", "complex_km2")
FIRST_QUARTER, LAST_QUARTER = pd.Period("2018Q1", "Q"), pd.Period("2026Q3", "Q")
JUMP_KM2 = 0.5
ALB_TONNAGE_QUARTERS = ("2026Q2", "2026Q3")


def monthly_panel():
    metrics = pd.read_csv(config.PROCESSED_DIR / "pond_metrics_monthly.csv", parse_dates=["month"])
    totals = metrics.groupby("month")[list(MEASURES)].sum(min_count=1)
    weighted = (metrics["valid_fraction"] * metrics["complex_km2"]).groupby(metrics["month"]).sum()
    totals["valid_share"] = weighted / totals["complex_km2"]
    totals["rain_flag"] = metrics.groupby("month")["rain_flag"].any()
    totals["crust_flood_fraction"] = metrics.groupby("month")["crust_flood_fraction"].first()
    totals["crust_median_mndwi"] = metrics.groupby("month")["crust_median_mndwi"].first()
    totals["bad"] = totals["rain_flag"] | (totals["valid_share"] < config.VALID_SHARE)
    wetness = totals["crust_median_mndwi"]
    robust_z = (wetness - wetness.median()) / (1.4826 * (wetness - wetness.median()).abs().median())
    totals["wet_crust"] = robust_z > 6
    for name, complexes in (("sqm", SQM_COMPLEXES), ("alb", ALB_COMPLEXES)):
        part = metrics[metrics["complex"].isin(complexes)].groupby("month")
        totals[f"brine_{name}"] = part["brine_km2"].sum(min_count=1)
        totals[f"late_{name}"] = part["late_stage_km2"].sum(min_count=1)
        totals[f"footprint_{name}"] = part["footprint_km2"].sum(min_count=1)
    for complex_name in config.COMPLEXES:
        part = metrics[metrics["complex"] == complex_name].set_index("month")
        totals[f"brine_{complex_name}"] = part["brine_km2"]
    exports = load_exports().asfreq("MS")
    index = pd.date_range(min(exports.index.min(), totals.index.min()), max(exports.index.max(), totals.index.max()),
                          freq="MS")
    panel = totals.reindex(index)
    panel["bad"] = panel["bad"].astype("boolean").fillna(True).astype(bool)
    panel["wet_crust"] = panel["wet_crust"].astype("boolean").fillna(False).astype(bool)
    panel["lce_t"] = exports["lce_t"]
    panel["lce_t_3m"] = exports["lce_t_3m"]
    panel["exports_available_from"] = exports["available_from"]
    panel["g_exports"] = log_growth(panel["lce_t_3m"], 12)
    panel["g_exports_carbonate"] = log_growth(exports["lithium_carbonate_t"].rolling(3).sum(), 12)
    sulphate_lce = exports["other_sulphates_t"].fillna(0) * config.LCE_FACTORS["lithium_sulfate"]
    panel["lce_with_sulphate_t"] = (exports["lce_t"] + sulphate_lce).where(exports["lce_t"].notna())
    panel["g_exports_with_sulphate"] = log_growth(panel["lce_with_sulphate_t"].rolling(3, min_periods=3).sum(), 12)
    by_value = exports["other_sulphates_usd"].fillna(0) / exports["carbonate_unit_value"]
    panel["lce_with_sulphate_value_t"] = (exports["lce_t"] + by_value).where(exports["lce_t"].notna())
    panel["g_exports_with_sulphate_value"] = log_growth(
        panel["lce_with_sulphate_value_t"].rolling(3, min_periods=3).sum(), 12)
    prices = load_monthly_prices().reindex(index)
    panel["price"] = prices["bcch_usd_kg_last"]
    panel["price_mean"] = prices["bcch_usd_kg"]
    panel["unit_value"] = prices["carbonate_unit_value_usd_kg"]
    panel.index.name = "month"
    return panel


def clean(series, panel):
    return series.where(~panel["bad"])


def satellite_growth(panel, column, smooth=1, include_bad=False, drop_wet=False):
    series = panel[column] if include_bad else clean(panel[column], panel)
    if drop_wet:
        series = series.where(~panel["wet_crust"])
    if smooth > 1:
        series = series.rolling(smooth, min_periods=smooth - 1).mean()
    return log_growth(series, 12)


def quarterly_mean(series):
    grouped = series.groupby(series.index.to_period("Q"))
    mean, count = grouped.mean(), grouped.count()
    return mean.where(count >= 2)


def company_quarterly():
    sqm = pd.read_csv(config.RAW_DIR / "sqm_quarterly.csv")
    sqm.index = pd.PeriodIndex(sqm["quarter"], freq="Q")
    alb = pd.read_csv(config.RAW_DIR / "alb_quarterly.csv")
    alb.index = pd.PeriodIndex(alb["quarter"], freq="Q")
    full = pd.period_range("2016Q1", LAST_QUARTER, freq="Q")
    out = pd.DataFrame(index=full)
    out["sqm_lithium_kt"] = sqm["lithium_chile_kt"]
    out["sqm_potash_kt"] = sqm["potash_sales_kt"]
    out["alb_volume_yoy"] = alb["volume_yoy_pct"] / 100.0
    out["g_sqm_lithium"] = log_growth(out["sqm_lithium_kt"], 4)
    out["g_sqm_potash"] = log_growth(out["sqm_potash_kt"], 4)
    out["g_alb_volume"] = np.log1p(out["alb_volume_yoy"])
    return out


def quarterly_panel(panel):
    quarters = pd.DataFrame(index=pd.period_range("2016Q1", LAST_QUARTER, freq="Q"))
    for name in ("brine_sqm", "brine_alb", "late_sqm", "late_alb", "brine_km2", "brine_SQM_North",
                 "brine_SQM_Central", "brine_ALB_South"):
        level = quarterly_mean(clean(panel[name], panel))
        quarters[name] = level
        quarters[f"g_{name}"] = log_growth(level, 4)
    exports = panel["lce_t"].groupby(panel.index.to_period("Q")).sum(min_count=3)
    quarters["g_exports_q"] = log_growth(exports, 4)
    return quarters.join(company_quarterly())


def in_window(series):
    return series[(series.index >= FIRST_QUARTER) & (series.index <= LAST_QUARTER)]


def month_window(company):
    low, high = config.RESIDENCE_MONTHS[company]
    return range(low, high + 1)


def quarter_window(company):
    """Whole-quarter lags whose length in months lies inside the company's published residence time."""
    low, high = config.RESIDENCE_MONTHS[company]
    return range(-(-low // 3), high // 3 + 1)


def timing_lead(company):
    """Quarter lag of the event-study signal: the middle of the company's quarter window."""
    lags = quarter_window(company)
    return lags[len(lags) // 2]


def chosen_lag(y, x, lags, hac_lags, min_shift=12, leave_out=False):
    """Slope of y on x at the lag in lags with the largest |t|.

    The placebo repeats that choice on every circular shift of x and compares the best |t| each shift finds, so the
    search over lags is priced in. With a single lag it is the exact circular-shift placebo.
    """
    profile = lag_profile(y, x, lags, hac_lags)
    lag = int(profile["t"].abs().idxmax())
    placebo = {k: v for k, v in max_t_placebo(y, x, lags, hac_lags, min_shift=min_shift).items() if k != "distribution"}
    out = dict(lags=[min(lags), max(lags)], lag=lag, **lagged_regression(y, x, lag, hac_lags), placebo=placebo)
    if leave_out:
        out["leave_one_year_out"] = leave_one_year_out(y, x, lag, hac_lags)
    return out


def validation_tests(panel):
    """Export growth on lagged brine-area growth (the plan's primary test and secondary test 1), at the lag that fits
    best over 0-24 months and at the best lag inside each operator's published residence time, plus robustness
    variants at the best lag."""
    y = panel["g_exports"]
    x = satellite_growth(panel, "brine_km2")
    late = satellite_growth(panel, "late_stage_km2")
    windows = dict(best_fit=config.LAG_RANGE, sqm_timing=month_window("SQM"), alb_timing=month_window("ALB"))
    main = dict(primary={name: chosen_lag(y, x, lags, 12) for name, lags in windows.items()},
                secondary_1_late_stage={name: chosen_lag(y, late, lags, 12) for name, lags in windows.items()})
    profile = lag_profile(y, x, config.LAG_RANGE, 12)
    late_profile = lag_profile(y, late, config.LAG_RANGE, 12)
    variants = dict(probability_weighted=satellite_growth(panel, "brine_soft_km2"),
                    mndwi_threshold=satellite_growth(panel, "brine_mndwi_km2"),
                    three_month_mean=satellite_growth(panel, "brine_km2", smooth=3),
                    bad_months_kept=satellite_growth(panel, "brine_km2", include_bad=True),
                    wet_crust_months_removed=satellite_growth(panel, "brine_km2", drop_wet=True),
                    sqm_only=satellite_growth(panel, "brine_sqm"), albemarle_only=satellite_growth(panel, "brine_alb"))
    y_sulphate = panel["g_exports_with_sulphate"]
    y_value = panel["g_exports_with_sulphate_value"]
    best = int(profile["t"].abs().idxmax())
    peak_lag = {name: lagged_regression(y, series, best, 12) for name, series in variants.items()}
    peak_lag["carbonate_exports_only"] = lagged_regression(panel["g_exports_carbonate"], x, best, 12)
    peak_lag["exports_with_lithium_sulphate"] = lagged_regression(y_sulphate, x, best, 12)
    peak_lag["exports_with_sulphate_by_value"] = lagged_regression(y_value, x, best, 12)
    variant_peaks = {}
    for name, series in variants.items():
        variant_profile = lag_profile(y, series, config.LAG_RANGE, 12)
        top = int(variant_profile["t"].abs().idxmax())
        variant_peaks[name] = dict(lag=top, t=float(variant_profile.loc[top, "t"]))
    sulphate_profile = lag_profile(y_sulphate, x, config.LAG_RANGE, 12)
    top = int(sulphate_profile["t"].abs().idxmax())
    variant_peaks["exports_with_lithium_sulphate"] = dict(lag=top, t=float(sulphate_profile.loc[top, "t"]))
    value_profile = lag_profile(y_value, x, config.LAG_RANGE, 12)
    top = int(value_profile["t"].abs().idxmax())
    variant_peaks["exports_with_sulphate_by_value"] = dict(lag=top, t=float(value_profile.loc[top, "t"]))
    own_ponds = {name: dict(best_fit=chosen_lag(y, variants[key], config.LAG_RANGE, 12),
                            timing=chosen_lag(y, variants[key], month_window(company), 12))
                 for name, key, company in (("sqm_ponds", "sqm_only", "SQM"),
                                            ("albemarle_ponds", "albemarle_only", "ALB"))}
    exploratory = dict(lag_profile_peak=dict(lag=best, **profile.loc[best].to_dict()),
                       robustness_peak_lag=peak_lag,
                       variant_lag_profile_peaks=variant_peaks,
                       own_ponds_own_timing=own_ponds,
                       split_sample_lag_selection=split_sample_lag_selection(y, x, "2022-01-01"),
                       split_sample_with_lithium_sulphate=split_sample_lag_selection(y_sulphate, x, "2022-01-01"),
                       split_sample_with_sulphate_by_value=split_sample_lag_selection(y_value, x, "2022-01-01"),
                       lag_profile_max_t_placebo=max_t_placebo(y, x, config.LAG_RANGE, 12),
                       lag_profile_max_t_placebo_with_sulphate=max_t_placebo(y_sulphate, x, config.LAG_RANGE, 12),
                       lag_profile_max_t_placebo_with_sulphate_by_value=max_t_placebo(y_value, x, config.LAG_RANGE,
                                                                                      12),
                       lag_profile_peak_leave_one_year_out=leave_one_year_out(y, x, best, 12))
    profile.to_csv(config.RESULTS_DIR / "lag_profile_primary.csv", float_format="%.5f")
    late_profile.to_csv(config.RESULTS_DIR / "lag_profile_late_stage.csv", float_format="%.5f")
    sulphate_profile.to_csv(config.RESULTS_DIR / "lag_profile_with_sulphate.csv", float_format="%.5f")
    return main, exploratory


def split_sample_lag_selection(y, x, split):
    """Pick the lag with the largest |t| in one half of the export sample, then test that lag in the other half.

    The held-out slope also gets the exact circular-shift placebo: the whole satellite series is shifted and the
    held-out half of the export series stays fixed.
    """
    halves = dict(early=y[y.index < split], late=y[y.index >= split])
    out = {}
    for pick, test in (("early", "late"), ("late", "early")):
        profile = lag_profile(halves[pick], x, config.LAG_RANGE, 12)
        lag = int(profile["t"].abs().idxmax())
        placebo = circular_shift_placebo(halves[test], x, lag, 12)
        out[f"select_on_{pick}_test_on_{test}"] = dict(selected_lag=lag, t_selection=float(profile.loc[lag, "t"]),
                                                       **lagged_regression(halves[test], x, lag, 12),
                                                       placebo_p_exact=placebo["p_exact"],
                                                       placebo_n_shifts=placebo["n_distinct_shifts"])
    return out


def operator_tests(quarters):
    """Company volume growth on lagged pond growth (the plan's secondary tests 2 and 3), at the lag that fits best over
    0-8 quarters and at the company's published residence time, plus by-complex variants.

    Albemarle's 2026Q2 and 2026Q3 figures are tonnage changes from its KPI tables, not the volume contribution its
    earlier releases state, so one variant leaves them out.
    """
    tests = dict(
        secondary_2_sqm_lithium=("SQM", quarters["g_sqm_lithium"], quarters["g_brine_sqm"]),
        secondary_2_albemarle_volume=("ALB", quarters["g_alb_volume"], quarters["g_brine_alb"]),
        secondary_3_sqm_potash=("SQM", quarters["g_sqm_potash"], quarters["g_brine_sqm"]),
    )
    main, profiles, exploratory = {}, {}, {}
    for name, (company, y, x) in tests.items():
        y, x = in_window(y), x.reindex(quarters.index)
        main[name] = {rule: chosen_lag(y, x, lags, 4, min_shift=4, leave_out=True)
                      for rule, lags in (("best_fit", config.QUARTER_LAG_RANGE), ("timing", quarter_window(company)))}
        profiles[name] = lag_profile(y, x, config.QUARTER_LAG_RANGE, 4)
    alb = in_window(quarters["g_alb_volume"])
    alb = alb[~alb.index.isin(pd.PeriodIndex(ALB_TONNAGE_QUARTERS, freq="Q"))]
    exploratory["albemarle_without_tonnage_quarters"] = {
        rule: chosen_lag(alb, quarters["g_brine_alb"], lags, 4, min_shift=4)
        for rule, lags in (("best_fit", config.QUARTER_LAG_RANGE), ("timing", quarter_window("ALB")))}
    sqm_lag = timing_lead("SQM")
    for name, (y, x) in dict(sqm_central_vs_lithium=(quarters["g_sqm_lithium"], quarters["g_brine_SQM_Central"]),
                             sqm_north_vs_lithium=(quarters["g_sqm_lithium"], quarters["g_brine_SQM_North"]),
                             sqm_north_vs_potash=(quarters["g_sqm_potash"], quarters["g_brine_SQM_North"]),
                             sqm_central_vs_potash=(quarters["g_sqm_potash"], quarters["g_brine_SQM_Central"]),
                             national_exports_vs_total_brine=(quarters["g_exports_q"],
                                                              quarters["g_brine_km2"])).items():
        profile = lag_profile(in_window(y), x, config.QUARTER_LAG_RANGE, 4)
        profiles[name] = profile
        top = int(profile["t"].abs().idxmax())
        exploratory[name] = dict(sqm_timing_lag=sqm_lag, at_sqm_timing=profile.loc[sqm_lag].to_dict(), peak_lag=top,
                                 peak=profile.loc[top].to_dict())
    pd.concat(profiles, names=["test", "lag"]).to_csv(config.RESULTS_DIR / "lag_profiles_operator.csv",
                                                      float_format="%.5f")
    return main, exploratory


def price_tests(panel):
    x = satellite_growth(panel, "brine_km2")
    log_price = np.log(panel["price"])
    surprise = ar_residuals(x, 2)
    surprise_expanding = ar_residuals(x, 2, expanding=True)
    log_unit = np.log(panel["unit_value"])
    registered, exploratory = {}, {"hypothesis_a": {}, "hypothesis_b": {}}
    hyp_a = {}
    for h in (1, 3, 6):
        future = log_price.shift(-h) - log_price
        hyp_a[f"h{h}"] = dict(lagged_regression(future, surprise, 0, 12),
                              placebo=circular_shift_placebo(future, surprise, 0, 12, seed=h))
        exploratory["hypothesis_a"][f"h{h}_expanding_ar"] = lagged_regression(future, surprise_expanding, 0, 12)
        exploratory["hypothesis_a"][f"h{h}_unit_value_price"] = lagged_regression(log_unit.shift(-h) - log_unit,
                                                                                  surprise, 0, 12)
        exploratory["hypothesis_a"][f"h{h}_full_sample_ar_on_expanding_sample"] = lagged_regression(
            future, surprise.where(surprise_expanding.notna()), 0, 12)
        exploratory["hypothesis_a"][f"h{h}_leave_one_year_out"] = leave_one_year_out(future, surprise, 0, 12)
    registered["secondary_5_hypothesis_a"] = hyp_a
    past = log_price - log_price.shift(6)
    level = np.log(clean(panel["brine_km2"], panel))
    hyp_b = {}
    for h in (6, 12):
        target = level.shift(-h) - level
        hyp_b[f"h{h}"] = dict(lagged_regression(target, past, 0, 12),
                              placebo=circular_shift_placebo(target, past, 0, 12, seed=100 + h))
        exploratory["hypothesis_b"][f"h{h}_placebo_shifting_brine"] = circular_shift_placebo(
            target, past, 0, 12, seed=200 + h, shift="y")
    registered["secondary_6_hypothesis_b"] = hyp_b
    for h in (6, 12):
        exploratory["hypothesis_b"][f"h{h}_leave_one_year_out"] = leave_one_year_out(level.shift(-h) - level, past, 0,
                                                                                     12)
    target6 = level.shift(-6) - level
    dummies = pd.get_dummies(panel.index.month, prefix="m", drop_first=True, dtype=float).set_index(panel.index)
    fit = ols(target6, pd.concat([past.rename("past"), dummies], axis=1), hac_lags=12)
    exploratory["hypothesis_b"]["h6_month_dummies"] = slope_summary(fit, "past")
    past_unit = log_unit - log_unit.shift(6)
    for h in (6, 12):
        exploratory["hypothesis_b"][f"h{h}_unit_value_price"] = lagged_regression(level.shift(-h) - level, past_unit,
                                                                                  0, 12)
    return registered, exploratory


def published_export_growth(panel, quarter, event_day):
    months = pd.date_range(quarter.start_time, quarter.end_time, freq="MS")
    published = panel.loc[months].query("exports_available_from < @event_day")
    if len(published):
        prior = panel.loc[published.index - pd.DateOffset(years=1), "lce_t"]
        return float(np.log(published["lce_t"].sum()) - np.log(prior.sum())), len(published)
    earlier = panel[panel["exports_available_from"] < event_day]["g_exports"].dropna()
    return (float(earlier.iloc[-1]) if len(earlier) else np.nan), 0


def event_table(panel, quarters, leads):
    """One row per earnings release in the window: the CAR, the already-published export growth and the company's pond
    growth at each lead in leads ({signal name: {ticker: quarters back}}), z-scored within company."""
    events = pd.read_csv(config.RAW_DIR / "earnings_events.csv", parse_dates=["event_day", "release_date"])
    prices = load_prices()
    returns = prices.sort_index().pct_change(fill_method=None)
    signal = {"SQM": quarters["g_brine_sqm"], "ALB": quarters["g_brine_alb"]}
    rows = []
    for event in events.itertuples():
        quarter = pd.Period(event.quarter, "Q")
        if not FIRST_QUARTER <= quarter <= LAST_QUARTER:
            continue
        car = market_model_car(returns, event.ticker, event.event_day)
        if car is None:
            continue
        growth, n_months = published_export_growth(panel, quarter, event.event_day)
        row = dict(ticker=event.ticker, quarter=str(quarter), release_date=event.release_date, timing=event.timing,
                   preliminary_8k=getattr(event, "earlier_results_8k", np.nan), export_growth=growth,
                   export_months_published=n_months, **car)
        for name, lag in leads.items():
            row[f"signal_{name}"] = signal[event.ticker].get(quarter - lag[event.ticker], np.nan)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["is_sqm"] = (table["ticker"] == "SQM").astype(float)
    for name in leads:
        grouped = table.groupby("ticker")[f"signal_{name}"]
        table[f"z_{name}"] = (table[f"signal_{name}"] - grouped.transform("mean")) / grouped.transform("std")
    table.to_csv(config.RESULTS_DIR / "event_study_events.csv", index=False, float_format="%.6f")
    return table


def event_regression(table, signal, controls, y="car", bootstrap=True, placebo=True):
    data = table.dropna(subset=[y, signal, *controls])
    fit = ols(data[y], data[[signal, *controls]])
    out = slope_summary(fit, signal)
    out["n_sqm"], out["n_alb"] = int((data["ticker"] == "SQM").sum()), int((data["ticker"] == "ALB").sum())
    if bootstrap:
        out["bootstrap_ci95"] = event_bootstrap(data, y, [signal, *controls], n=10000)
    if placebo:
        out["placebo"] = permutation_placebo(data, y, signal, controls, "ticker", n=1000)
    return out


def event_tests(table, leads):
    """The event study with the signal at each company's published residence time (the plan's secondary test 7 used
    the 12-month lead), the registered forward test at two to four quarters, and exploratory variants."""
    lag_tests = dict(secondary_7_event_study=dict(
        leads=leads["timing"],
        without_control=event_regression(table, "z_timing", ["is_sqm"]),
        with_export_control=event_regression(table, "z_timing", ["is_sqm", "export_growth"])))
    registered = dict(secondary_8_forward={f"k{k}": event_regression(table, f"z_k{k}", ["is_sqm"]) for k in (2, 3, 4)})
    sample = table.dropna(subset=["car", "z_timing"])
    exploratory = dict(
        n_events_with_window=int(table["car"].notna().sum()),
        mean_abs_car=float(table["car"].abs().mean()),
        car_sd=float(table["car"].std()),
        mean_abs_car_regression_sample=float(sample["car"].abs().mean()),
        car_sd_regression_sample=float(sample["car"].std()),
        export_control_alone=slope_summary(ols(table["car"], table[["export_growth", "is_sqm"]]), "export_growth"),
        best_fit_leads=dict(leads=leads["best_fit"], **event_regression(table, "z_best_fit", ["is_sqm"])),
        sqm_only=event_regression(table[table["ticker"] == "SQM"], "z_timing", [], placebo=False),
        albemarle_only=event_regression(table[table["ticker"] == "ALB"], "z_timing", [], placebo=False),
        without_preliminary_quarters=event_regression(table[table["preliminary_8k"].isna()], "z_timing", ["is_sqm"],
                                                      placebo=False),
        day0_abnormal_return=event_regression(table, "z_timing", ["is_sqm"], y="ar0", placebo=False),
    )
    return lag_tests, registered, exploratory


def landsat_tests(panel, peak_lag):
    """Exploratory: the validation regression with the Landsat brine series, including export months before 2018.

    Sentinel-2 growth starts in 2017-01, so at lags of 12 months or more no export month before 2018 enters a
    Sentinel-2 regression. The pre-2018 regressions at the peak lag are therefore out of sample for that lag.
    """
    path = config.PROCESSED_DIR / "landsat_pond_metrics.csv"
    if not path.exists():
        return {}
    ls = pd.read_csv(path, index_col="month", parse_dates=True).reindex(panel.index)
    bad = ls["bad"].astype("boolean").fillna(True).astype(bool)
    x = log_growth(ls["brine_km2"].where(~bad), 12)
    y = panel["g_exports"]
    s2 = satellite_growth(panel, "brine_km2")
    both = pd.concat([x, s2], axis=1).dropna()
    profile = lag_profile(y, x, config.LAG_RANGE, 12)
    profile.to_csv(config.RESULTS_DIR / "lag_profile_landsat.csv", float_format="%.5f")
    matched_profile = []
    for lag in config.LAG_RANGE:
        months = pd.concat([y, s2.shift(lag)], axis=1).dropna().index
        matched_profile.append(dict(lag=lag, **lagged_regression(y.where(y.index.isin(months)), x, lag, 12)))
    pd.DataFrame(matched_profile).set_index("lag").to_csv(config.RESULTS_DIR / "lag_profile_landsat_s2_months.csv",
                                                          float_format="%.5f")
    top = int(profile["t"].abs().idxmax())
    out = dict(first_month=str(ls["brine_km2"].first_valid_index().date()),
               n_bad=int(bad[ls["brine_km2"].notna()].sum()),
               growth_corr_with_s2=float(both.corr().iloc[0, 1]), n_growth_overlap=int(len(both)),
               lag_profile_peak=dict(lag=top, **profile.loc[top].to_dict()),
               lag_profile_max_t_placebo=max_t_placebo(y, x, config.LAG_RANGE, 12))
    samples = dict(full=y, pre_2018=y[y.index < "2018-01-01"], from_2018=y[y.index >= "2018-01-01"])
    lag = int(peak_lag)
    for name, target in samples.items():
        out[f"{name}_lag{lag}"] = lagged_regression(target, x, lag, 12)
    out["pre_2018_circular_shift_placebo_peak_lag"] = circular_shift_placebo(samples["pre_2018"], x, lag, 12)
    s2_months = pd.concat([y, s2.shift(lag)], axis=1).dropna().index
    matched = y.where(y.index.isin(s2_months))
    out[f"s2_sample_lag{lag}"] = dict(landsat=lagged_regression(matched, x, lag, 12),
                                      sentinel2=lagged_regression(matched, s2, lag, 12))
    extra = pd.concat([samples["from_2018"], x.shift(lag)], axis=1, keys=["exports", "landsat"]).dropna()
    extra = extra[~extra.index.isin(s2_months)]
    out[f"from_2018_months_without_s2_lag{lag}"] = [
        dict(month=d.strftime("%Y-%m"), g_exports=float(r.exports), g_landsat=float(r.landsat))
        for d, r in extra.iterrows()]
    out[f"from_2018_s2_bad_month_effect_lag{lag}"] = dict(
        n_months=int(len(extra)), corr_in_those_months=float(extra.corr().iloc[0, 1]) if len(extra) > 2 else np.nan)
    return out


def multiple_testing(registered, lag_tests):
    """Holm-adjusted p-values over the main tests: every lag choice of the lag tests, both price hypotheses, the event
    study and the forward test.

    Each test enters with its HAC or HC1 p-value, except a lag picked from several: its HAC p-value ignores the choice,
    so it enters with the placebo p-value that prices the search in.
    """
    pvalues, placebo_based = {}, []
    for test in ("primary", "secondary_1_late_stage", "secondary_2_sqm_lithium", "secondary_2_albemarle_volume",
                 "secondary_3_sqm_potash"):
        for rule, r in lag_tests[test].items():
            first, last = r["lags"]
            pvalues[f"{test}_{rule}"] = r["p"] if first == last else r["placebo"]["p_exact"]
            if first != last:
                placebo_based.append(f"{test}_{rule}")
    for test in ("secondary_5_hypothesis_a", "secondary_6_hypothesis_b"):
        for h, r in registered[test].items():
            pvalues[f"{test}_{h}"] = r["p"]
    for key in ("without_control", "with_export_control"):
        pvalues[f"secondary_7_event_study_{key}"] = lag_tests["secondary_7_event_study"][key]["p"]
    for k, r in registered["secondary_8_forward"].items():
        pvalues[f"secondary_8_forward_{k}"] = r["p"]
    pvalues = {k: v for k, v in pvalues.items() if v is not None and np.isfinite(v)}
    return dict(n_tests=len(pvalues), raw_p=pvalues, holm_p=holm(pvalues), placebo_based=placebo_based)


def area_jumps(area, start="2017-01-01"):
    """Months from start in which the area is at least JUMP_KM2 larger than three months earlier."""
    steps = area.diff(3)
    return steps[(steps >= JUMP_KM2) & (area.index >= start)]


def footprint_summary(footprint):
    valid = footprint.dropna()
    return dict(first_month=str(valid.index.min().date()), footprint_km2_start=float(valid.iloc[0]),
                footprint_km2_end=float(valid.iloc[-1]), footprint_km2_min=float(valid.min()),
                footprint_km2_max=float(valid.max()),
                jump_months={str(k.date()): round(float(v), 3) for k, v in area_jumps(footprint).items()})


def footprint_events():
    """Registered secondary 4 on the footprint (brine or pond salt at any time in the trailing 12 months), and two
    exploratory versions: first-use area (pond area that has ever come into regular use), which ignores ponds that are
    only drained and refilled, and a footprint that leaves out the bad months' class maps.

    The registered footprint keeps the valid pixels of bad months. Leaving them out shortens the window for a year after
    each bad month, which lowers the footprint and creates a jump when the gap leaves the window.
    """
    metrics = pd.read_csv(config.PROCESSED_DIR / "pond_metrics_monthly.csv", parse_dates=["month"])
    registered, excluding_bad = {}, {}
    for name, part in metrics.groupby("complex"):
        part = part.set_index("month").sort_index()
        registered[name] = footprint_summary(part["footprint_km2"])
        excluding_bad[name] = footprint_summary(part["footprint_excl_bad_km2"])
        excluding_bad[name]["largest_gap_km2"] = float((part["footprint_km2"] - part["footprint_excl_bad_km2"]).max())
    first_use = {}
    path = config.PROCESSED_DIR / "pond_commissioning.csv"
    if path.exists():
        table = pd.read_csv(path, parse_dates=["month"])
        for name, part in table.groupby("complex"):
            part = part.set_index("month").sort_index()
            jumps = area_jumps(part["cumulative_km2"])
            first_use[name] = dict(first_month=str(part.index.min().date()),
                                   cumulative_km2_start=float(part["cumulative_km2"].iloc[0]),
                                   cumulative_km2_end=float(part["cumulative_km2"].iloc[-1]),
                                   added_in_jump_months_km2=float(part.loc[jumps.index, "new_km2"].sum()),
                                   largest_three_month_rise_km2=float(
                                       part["cumulative_km2"].diff(3).loc["2017":].max()),
                                   jump_months={str(k.date()): round(float(v), 3) for k, v in jumps.items()})
    return registered, first_use, excluding_bad


def descriptive(panel):
    years = panel.loc["2016-01":"2026-12"]
    annual = pd.DataFrame({
        "brine_km2_mean": clean(years["brine_km2"], years).groupby(years.index.year).mean(),
        "brine_sqm_km2_mean": clean(years["brine_sqm"], years).groupby(years.index.year).mean(),
        "brine_alb_km2_mean": clean(years["brine_alb"], years).groupby(years.index.year).mean(),
        "footprint_km2_dec": years["footprint_km2"].groupby(years.index.year).last(),
        "exports_lce_kt": years["lce_t"].groupby(years.index.year).sum(min_count=12) / 1000,
        "exports_with_sulphate_kt": years["lce_with_sulphate_t"].groupby(years.index.year).sum(min_count=12) / 1000,
        "exports_with_sulphate_by_value_kt": years["lce_with_sulphate_value_t"].groupby(years.index.year).sum(
            min_count=12) / 1000,
        "bad_months": years["bad"].groupby(years.index.year).sum(),
    })
    annual.index.name = "year"
    annual.to_csv(config.RESULTS_DIR / "annual_summary.csv", float_format="%.3f")
    level = clean(years["brine_km2"], years)
    ratio = level / level.rolling(12, center=True, min_periods=9).mean()
    seasonal = ratio.groupby(ratio.index.month).agg(["mean", "std", "count"])
    seasonal.index.name = "month_of_year"
    seasonal.to_csv(config.RESULTS_DIR / "seasonal_profile.csv", float_format="%.4f")
    return dict(annual=annual.round(3).reset_index().to_dict(orient="records"),
                seasonal_ratio=seasonal["mean"].round(4).to_dict(),
                bad_month_list=[str(m.date()) for m in years.index[years["bad"] & years["brine_km2"].notna()]],
                wet_crust_months=[str(m.date()) for m in years.index[years["wet_crust"]]],
                rain_flag_months=[str(m.date()) for m in years.index[years["rain_flag"].fillna(False).astype(bool)]])


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (pd.Timestamp,)):
        return str(value.date())
    return value


def fmt(result, coef_digits=3):
    if not result or not result.get("n"):
        return "n/a"
    return (f"b = {result['coef']:.{coef_digits}f} (t = {result['t']:.2f}, p = {result['p']:.3f}, "
            f"R² = {result['r2']:.3f}, N = {result['n']})")


def fmt_choice(result):
    first, last = result["lags"]
    searched = f"lag {first}" if first == last else f"lags {first}-{last}"
    c = result["placebo"]
    return (f"lag {result['lag']} ({searched}): {fmt(result)}; placebo p = {c['p_exact']:.3f} ({c['n_exceeding']} of "
            f"{c['n_distinct_shifts']} shifts do as well)")


def write_summary(results):
    reg, lag, exp = results["registered"], results["lag_tests"], results["exploratory"]
    lines = ["# Results summary", "", "Generated by `python -m src.analysis`. All numbers come from "
             "`results/analysis_results.json`.", "", "## Tests without the plan's 12-month lag", ""]
    rules = dict(best_fit="best fit (largest |t|)", sqm_timing="SQM's published residence time",
                 alb_timing="Albemarle's published residence time", timing="the company's published residence time")
    labels = dict(primary="Brine area -> exports", secondary_1_late_stage="Late-stage brine area -> exports",
                  secondary_2_sqm_lithium="SQM ponds -> SQM lithium sales",
                  secondary_2_albemarle_volume="Albemarle ponds -> Albemarle volume",
                  secondary_3_sqm_potash="SQM ponds -> SQM potash sales")
    for test, label in labels.items():
        for rule, r in lag[test].items():
            line = f"- {label}, {rules[rule]}: {fmt_choice(r)}"
            if "leave_one_year_out" in r:
                line += (f"; dropping {r['leave_one_year_out']['weakest_year']} gives t = "
                         f"{r['leave_one_year_out']['weakest_t']:.2f}")
            lines.append(line)
    es = lag["secondary_7_event_study"]
    leads = ", ".join(f"{ticker} q-{k}" for ticker, k in es["leads"].items())
    for key in ("without_control", "with_export_control"):
        r = es[key]
        lines.append(f"- Event study at the published residence times ({leads}), {key.replace('_', ' ')}: "
                     f"{fmt(r, 4)}; bootstrap CI [{r['bootstrap_ci95'][0]:.4f}, {r['bootstrap_ci95'][1]:.4f}]; "
                     f"placebo p = {r['placebo']['p_placebo']:.3f}")
    lines += ["", "## Registered tests", ""]
    for group, key in (("Hypothesis A", "secondary_5_hypothesis_a"), ("Hypothesis B", "secondary_6_hypothesis_b")):
        for h, r in reg[key].items():
            c = r["placebo"]
            lines.append(f"- {group} {h}: {fmt(r)}; placebo p = {c['p_placebo']:.3f} (exact {c['p_exact']:.3f}: "
                         f"{c['n_exceeding']} of {c['n_distinct_shifts']} shifts)")
    for name, part in reg["secondary_4_footprint"].items():
        jumps = ", ".join(f"{k[:7]} (+{v:.2f})" for k, v in part["jump_months"].items()) or "none"
        lines.append(f"- Secondary 4, footprint jumps (3-month rise >= {JUMP_KM2} km²), {name}: {jumps}")
    for key, r in reg["secondary_8_forward"].items():
        lines.append(f"- Forward test {key}: {fmt(r, 4)}; bootstrap CI [{r['bootstrap_ci95'][0]:.4f}, "
                     f"{r['bootstrap_ci95'][1]:.4f}]; placebo p = {r['placebo']['p_placebo']:.3f}")
    lines += ["", "## Exploratory", ""]
    peak = exp["validation"]["lag_profile_peak"]
    lines.append(f"- Lag-profile peak at lag {peak['lag']}: b = {peak['coef']:.3f}, t = {peak['t']:.2f}, "
                 f"N = {int(peak['n'])}")
    for name, part in exp["validation"]["own_ponds_own_timing"].items():
        owner = dict(sqm_ponds="SQM ponds", albemarle_ponds="Albemarle ponds")[name]
        for rule, r in part.items():
            lines.append(f"- {owner} -> exports, {rules[rule]}: {fmt_choice(r)}")
    for key, label in (("lag_profile_max_t_placebo", ""),
                       ("lag_profile_max_t_placebo_with_sulphate", " (exports with lithium sulphate)"),
                       ("lag_profile_max_t_placebo_with_sulphate_by_value", " (sulphate converted by value)")):
        maxt = exp["validation"][key]
        lines.append(f"- Largest |t| over lags 0-24{label} = {maxt['max_abs_t']:.2f}; beaten by {maxt['n_exceeding']} "
                     f"of {maxt['n_distinct_shifts']} circular shifts, p = {maxt['p_exact']:.3f}")
    for name, r in exp["validation"]["robustness_peak_lag"].items():
        lines.append(f"- Peak-lag robustness, {name.replace('_', ' ')}: {fmt(r)}")
    for key, label in (("split_sample_lag_selection", "Split sample"),
                       ("split_sample_with_lithium_sulphate", "Split sample, exports with lithium sulphate"),
                       ("split_sample_with_sulphate_by_value", "Split sample, sulphate converted by value")):
        for name, r in exp["validation"][key].items():
            lines.append(f"- {label}, {name.replace('_', ' ')}: lag {r['selected_lag']} (selection t = "
                         f"{r['t_selection']:.2f}); held-out {fmt(r)}; placebo p = {r['placebo_p_exact']:.3f}")
    peaks = exp["validation"]["variant_lag_profile_peaks"]
    lines.append("- Lag-profile peaks by variant: "
                 + ", ".join(f"{name.replace('_', ' ')} {v['lag']} (t = {v['t']:.2f})" for name, v in peaks.items()))
    loyo = exp["validation"]["lag_profile_peak_leave_one_year_out"]
    lines.append(f"- Peak lag, leave one year out: weakest when dropping {loyo['weakest_year']} (t = "
                 f"{loyo['weakest_t']:.2f})")
    for group in ("hypothesis_a", "hypothesis_b"):
        for key, r in exp["prices"][group].items():
            if key.endswith("leave_one_year_out"):
                lines.append(f"- {group.replace('_', ' ').title()} {key.split('_')[0]}: dropping {r['weakest_year']} "
                             f"gives t = {r['weakest_t']:.2f}")
            elif key.endswith("placebo_shifting_brine"):
                lines.append(f"- {group.replace('_', ' ').title()} {key.split('_')[0]}, placebo shifting the brine "
                             f"series instead of the price: exact p = {r['p_exact']:.3f} ({r['n_exceeding']} of "
                             f"{r['n_distinct_shifts']} shifts)")
            elif "t" in r:
                lines.append(f"- {group.replace('_', ' ').title()} {key.replace('_', ' ')}: {fmt(r)}")
    for name, part in exp["footprint_excluding_bad_months"].items():
        jumps = ", ".join(f"{k[:7]} (+{v:.2f})" for k, v in part["jump_months"].items()) or "none"
        lines.append(f"- Footprint without the bad months' class maps, {name}: up to "
                     f"{part['largest_gap_km2']:.2f} km² lower; jump months {jumps}")
    for name, part in exp["footprint_first_use"].items():
        jumps = ", ".join(f"{k[:7]} (+{v:.2f})" for k, v in part["jump_months"].items()) or "none"
        lines.append(f"- First-use area jumps, {name}: {part['cumulative_km2_start']:.2f} to "
                     f"{part['cumulative_km2_end']:.2f} km²; jump months {jumps}")
    ev = exp["events"]
    lines.append(f"- Event CARs: mean |CAR| {ev['mean_abs_car']:.4f} (SD {ev['car_sd']:.4f}) over "
                 f"{ev['n_events_with_window']} releases; {ev['mean_abs_car_regression_sample']:.4f} (SD "
                 f"{ev['car_sd_regression_sample']:.4f}) over the regression sample")
    for key, r in ev.items():
        if isinstance(r, dict) and "t" in r:
            lines.append(f"- Event study, {key.replace('_', ' ')}: {fmt(r, 4)}")
    for key, r in exp["operator"].items():
        if "peak_lag" in r:
            lines.append(f"- {key.replace('_', ' ')}: lag {r['sqm_timing_lag']} t = {r['at_sqm_timing']['t']:.2f}; "
                         f"peak at lag {r['peak_lag']} (t = {r['peak']['t']:.2f})")
        else:
            for rule, fit in r.items():
                lines.append(f"- {key.replace('_', ' ')}, {rules[rule]}: {fmt_choice(fit)}")
    mt = exp["multiple_testing"]
    lines.append(f"- Holm adjustment over {mt['n_tests']} main tests (placebo p for a lag picked from several, "
                 "otherwise HAC or HC1 p): "
                 + ", ".join(f"{k} {mt['holm_p'][k]:.3f}" for k in sorted(mt["holm_p"], key=mt["holm_p"].get)))
    ls = exp.get("landsat") or {}
    if ls:
        lines.append(f"- Landsat series from {ls['first_month']}; YoY growth correlation with Sentinel-2 "
                     f"{ls['growth_corr_with_s2']:.2f} over {ls['n_growth_overlap']} months")
        for key, r in ls.items():
            if isinstance(r, dict) and "t" in r and "lag" in key:
                lines.append(f"- Landsat {key.replace('_', ' ')}: {fmt(r)}")
            elif key.startswith("s2_sample_lag"):
                for sensor, fit in r.items():
                    lines.append(f"- Same export months as Sentinel-2, {key.split('_')[-1]}, {sensor} series: "
                                 f"{fmt(fit)}")
        best = ls.get("lag_profile_max_t_placebo")
        if best:
            lines.append(f"- Landsat best |t| over lags 0-24: {best['max_abs_t']:.2f}, beaten by {best['n_exceeding']} "
                         f"of {best['n_distinct_shifts']} shifts (p = {best['p_exact']:.3f})")
        placebo = ls.get("pre_2018_circular_shift_placebo_peak_lag")
        if placebo:
            lines.append(f"- Landsat pre-2018 placebo at the peak lag: t = {placebo['t_observed']:.2f}, exact p = "
                         f"{placebo['p_exact']:.3f} over {placebo['n_distinct_shifts']} shifts")
    (config.RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")


def test_series(panel):
    """The exact series that enter the validation and price regressions, for plotting and for checking by hand."""
    x = satellite_growth(panel, "brine_km2")
    log_price = np.log(panel["price"])
    level = np.log(clean(panel["brine_km2"], panel))
    out = pd.DataFrame(dict(g_exports=panel["g_exports"], g_exports_with_sulphate=panel["g_exports_with_sulphate"],
                            g_exports_with_sulphate_value=panel["g_exports_with_sulphate_value"],
                            g_brine=x, g_late=satellite_growth(panel, "late_stage_km2"),
                            surprise=ar_residuals(x, 2), past_price_6=log_price - log_price.shift(6)))
    for h in (1, 3, 6):
        out[f"future_price_{h}"] = log_price.shift(-h) - log_price
    for h in (6, 12):
        out[f"future_brine_{h}"] = level.shift(-h) - level
    return out.loc["2016-01":]


def run():
    config.ensure_dirs()
    panel = monthly_panel()
    panel.to_csv(config.PROCESSED_DIR / "analysis_panel_monthly.csv", float_format="%.5f")
    test_series(panel).to_csv(config.RESULTS_DIR / "test_series_monthly.csv", float_format="%.5f")
    quarters = quarterly_panel(panel)
    quarters.to_csv(config.PROCESSED_DIR / "analysis_panel_quarterly.csv", float_format="%.5f")
    registered, lag_tests, exploratory = {}, {}, {}
    main, exploratory["validation"] = validation_tests(panel)
    lag_tests.update(main)
    main, exploratory["operator"] = operator_tests(quarters)
    lag_tests.update(main)
    reg, exploratory["prices"] = price_tests(panel)
    registered.update(reg)
    leads = dict(timing={company: timing_lead(company) for company in ("SQM", "ALB")},
                 best_fit={"SQM": lag_tests["secondary_2_sqm_lithium"]["best_fit"]["lag"],
                           "ALB": lag_tests["secondary_2_albemarle_volume"]["best_fit"]["lag"]},
                 **{f"k{k}": {"SQM": k, "ALB": k} for k in (2, 3, 4)})
    table = event_table(panel, quarters, leads)
    main, reg, exploratory["events"] = event_tests(table, leads)
    lag_tests.update(main)
    registered.update(reg)
    (registered["secondary_4_footprint"], exploratory["footprint_first_use"],
     exploratory["footprint_excluding_bad_months"]) = footprint_events()
    exploratory["multiple_testing"] = multiple_testing(registered, lag_tests)
    exploratory["landsat"] = landsat_tests(panel, exploratory["validation"]["lag_profile_peak"]["lag"])
    exploratory["descriptive"] = descriptive(panel)
    results = to_jsonable(dict(registered=registered, lag_tests=lag_tests, exploratory=exploratory))
    (config.RESULTS_DIR / "analysis_results.json").write_text(json.dumps(results, indent=1))
    write_summary(results)
    print((config.RESULTS_DIR / "summary.md").read_text())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()


if __name__ == "__main__":
    main()
