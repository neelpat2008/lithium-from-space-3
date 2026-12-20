"""Statistical helpers: HAC regressions, lag profiles, AR surprises, placebos, bootstraps and event-study returns."""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def log_growth(series, periods):
    values = series.where(series > 0)
    return np.log(values) - np.log(values.shift(periods))


def ols(y, X, hac_lags=None, robust="HC1"):
    """OLS of y on X (DataFrame, constant added) with HAC or heteroskedasticity-robust errors; drops missing rows."""
    frame = pd.concat([y.rename("_y"), X], axis=1).dropna()
    if len(frame) < X.shape[1] + 3:
        return None
    exog = sm.add_constant(frame.drop(columns="_y"), has_constant="add")
    model = sm.OLS(frame["_y"], exog)
    if hac_lags is not None:
        fit = model.fit(cov_type="HAC", cov_kwds=dict(maxlags=hac_lags, use_correction=True))
    else:
        fit = model.fit(cov_type=robust)
    return fit


def slope_summary(fit, name):
    if fit is None:
        return dict(n=0, coef=np.nan, se=np.nan, t=np.nan, p=np.nan, r2=np.nan)
    return dict(n=int(fit.nobs), coef=float(fit.params[name]), se=float(fit.bse[name]), t=float(fit.tvalues[name]),
                p=float(fit.pvalues[name]), r2=float(fit.rsquared))


def lagged_regression(y, x, lag, hac_lags):
    X = x.shift(lag).rename("x").to_frame()
    return slope_summary(ols(y, X, hac_lags=hac_lags), "x")


def lag_profile(y, x, lags, hac_lags):
    rows = []
    for lag in lags:
        result = lagged_regression(y, x, lag, hac_lags)
        pair = pd.concat([y, x.shift(lag)], axis=1).dropna()
        result.update(lag=lag, corr=float(pair.corr().iloc[0, 1]) if len(pair) > 2 else np.nan)
        rows.append(result)
    return pd.DataFrame(rows).set_index("lag")


def ar_residuals(x, order=2, expanding=False, min_obs=24):
    """Residuals of an AR(order) model of x fitted by OLS; with expanding=True each residual uses only earlier data."""
    lags = pd.concat({f"lag{k}": x.shift(k) for k in range(1, order + 1)}, axis=1)
    frame = pd.concat([x.rename("x"), lags], axis=1).dropna()
    if not expanding:
        fit = sm.OLS(frame["x"], sm.add_constant(frame.drop(columns="x"))).fit()
        return fit.resid.reindex(x.index)
    out = pd.Series(np.nan, index=x.index)
    for i in range(min_obs, len(frame)):
        past = frame.iloc[:i]
        fit = sm.OLS(past["x"], sm.add_constant(past.drop(columns="x"))).fit()
        row = frame.iloc[i]
        predicted = fit.params["const"] + sum(fit.params[c] * row[c] for c in lags.columns)
        out[frame.index[i]] = row["x"] - predicted
    return out


def circular_shift(x, shift):
    valid = x.dropna()
    return pd.Series(np.roll(valid.values, shift), index=valid.index).reindex(x.index)


def admissible_shifts(x, min_shift):
    """Every distinct circular shift that moves the valid values at least min_shift steps either way."""
    return np.arange(min_shift, len(x.dropna()) - min_shift + 1)


def circular_shift_placebo(y, x, lag, hac_lags, n=1000, min_shift=12, seed=0, shift="x"):
    """Two-sided placebo p-value for the slope of y on lagged x, with x (or y, if shift="y") shifted circularly.

    p_placebo is the registered version (n random shifts). Only L - 2 * min_shift + 1 distinct shifts exist for a
    series with L valid values, so the random draws repeat them; p_exact uses each distinct shift once and counts the
    observed statistic in the reference set, (b + 1) / (m + 1), so it can never be zero.
    """
    observed = lagged_regression(y, x, lag, hac_lags)["t"]
    shifts = admissible_shifts(x if shift == "x" else y, min_shift)
    if shifts.size == 0:
        return dict(t_observed=observed, p_placebo=np.nan, n=0)

    def shifted_t(k):
        if shift == "x":
            return lagged_regression(y, circular_shift(x, k), lag, hac_lags)["t"]
        return lagged_regression(circular_shift(y, k), x, lag, hac_lags)["t"]

    exact = {int(k): shifted_t(k) for k in shifts}
    draws = np.random.default_rng(seed).choice(shifts, size=n)
    stats = np.asarray([exact[int(k)] for k in draws])
    stats = stats[np.isfinite(stats)]
    distinct = np.asarray([v for v in exact.values() if np.isfinite(v)])
    exceed = int(np.sum(np.abs(distinct) >= abs(observed)))
    return dict(t_observed=float(observed), p_placebo=float(np.mean(np.abs(stats) >= abs(observed))), n=int(stats.size),
                t_placebo_95=float(np.percentile(np.abs(stats), 95)), n_distinct_shifts=int(distinct.size),
                n_exceeding=exceed, p_exact=float((exceed + 1) / (distinct.size + 1)))


def market_model_car(returns, stock, event_day, factors=("SPY", "LIT"), estimation=(-250, -30), window=(-1, 1)):
    """Cumulative abnormal return of stock over window around event_day using a market model fitted on factors."""
    days = returns.index
    if event_day not in days:
        later = days[days >= event_day]
        if later.empty:
            return None
        event_day = later[0]
    pos = days.get_loc(event_day)
    lo, hi = pos + estimation[0], pos + estimation[1]
    w0, w1 = pos + window[0], pos + window[1]
    if lo < 0 or w1 >= len(days):
        return None
    est = returns.iloc[lo:hi + 1][[stock, *factors]].dropna()
    if len(est) < 0.8 * (hi - lo + 1):
        return None
    fit = sm.OLS(est[stock], sm.add_constant(est[list(factors)])).fit()
    event = returns.iloc[w0:w1 + 1][[stock, *factors]]
    expected = fit.params["const"] + event[list(factors)] @ fit.params[list(factors)]
    abnormal = event[stock] - expected
    return dict(event_day=days[pos], car=float(abnormal.sum()), ar0=float(abnormal.iloc[-window[0]]),
                raw=float(event[stock].sum()), beta_spy=float(fit.params[factors[0]]),
                beta_lit=float(fit.params[factors[1]]), resid_sd=float(fit.resid.std()), n_est=int(len(est)))


def event_bootstrap(frame, y, regressors, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    data = frame[[y, *regressors]].dropna().values
    if len(data) < len(regressors) + 3:
        return [np.nan, np.nan]
    X = np.column_stack([np.ones(len(data)), data[:, 1:]])
    slopes = []
    for _ in range(n):
        idx = rng.integers(0, len(data), len(data))
        coef, *_ = np.linalg.lstsq(X[idx], data[idx, 0], rcond=None)
        slopes.append(coef[1])
    return [float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))]


def permutation_placebo(frame, y, signal, controls, group, n=1000, seed=0):
    """Two-sided p-value of the signal's t-statistic when the signal is permuted across events within each group."""
    rng = np.random.default_rng(seed)
    data = frame[[y, signal, *controls, group]].dropna().copy()
    X = data[[signal, *controls]]
    observed = ols(data[y], X).tvalues[signal]
    stats = []
    for _ in range(n):
        shuffled = data.groupby(group)[signal].transform(lambda s: rng.permutation(s.values))
        stats.append(ols(data[y], X.assign(**{signal: shuffled})).tvalues[signal])
    stats = np.asarray(stats)
    return dict(t_observed=float(observed), p_placebo=float(np.mean(np.abs(stats) >= abs(observed))), n=int(n))


def max_t_placebo(y, x, lags, hac_lags, min_shift=12):
    """Largest |t| across a lag profile against the same statistic for every distinct circular shift of x.

    This prices in the choice of the best lag. Shifted series wrap the end of x onto its start, so each placebo
    profile mixes a few wrapped observations into the early months.
    """
    observed = lag_profile(y, x, lags, hac_lags)["t"].abs().max()
    stats = np.asarray([lag_profile(y, circular_shift(x, k), lags, hac_lags)["t"].abs().max()
                        for k in admissible_shifts(x, min_shift)])
    stats = stats[np.isfinite(stats)]
    exceed = int(np.sum(stats >= observed))
    return dict(max_abs_t=float(observed), n_distinct_shifts=int(stats.size), n_exceeding=exceed,
                p_exact=float((exceed + 1) / (stats.size + 1)), placebo_95=float(np.percentile(stats, 95)),
                distribution=[round(float(v), 4) for v in stats])


def leave_one_year_out(y, x, lag, hac_lags):
    """Slope t-statistic with each calendar year of y dropped in turn; weakest is the drop that moves t most toward
    zero."""
    full = lagged_regression(y, x, lag, hac_lags)["t"]
    years = sorted(set(y.dropna().index.year))
    rows = []
    for year in years:
        keep = y[y.index.year != year]
        rows.append(dict(year=int(year), **lagged_regression(keep, x, lag, hac_lags)))
    table = pd.DataFrame(rows)
    weakest = (np.sign(full) * table["t"]).idxmin()
    return dict(t_full=float(full), t_min=float(table["t"].min()), t_max=float(table["t"].max()),
                weakest_year=int(table.loc[weakest, "year"]), weakest_t=float(table.loc[weakest, "t"]),
                by_year=table.round(4).to_dict("records"))


def holm(pvalues):
    names = list(pvalues)
    order = np.argsort([pvalues[k] for k in names])
    adjusted, running = {}, 0.0
    for rank, i in enumerate(order):
        value = min(1.0, (len(names) - rank) * pvalues[names[i]])
        running = max(running, value)
        adjusted[names[i]] = running
    return adjusted
