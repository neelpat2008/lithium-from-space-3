"""Static figures for the README, written to figures/.

Every panel has one y-axis. Categorical colours come in a fixed order and follow the entity: SQM North (or SQM) blue,
SQM Central orange, Albemarle aqua. Text stays in the two text inks, lines are thin, the grid is a light hairline, and
any panel with two or more series has a legend. The CSV files in results/ and data/processed/ are the table view of
each chart.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from shapely.geometry import shape

from . import config
from .classify import classify_pixels, load_holdout_models
from .geometry import COMPLEX_IDS, load_rasters
from .labels import load_composite, true_colour
from .raster_utils import analysis_grid, to_utm

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
COMPLEX_COLOURS = {"SQM_North": BLUE, "SQM_Central": ORANGE, "ALB_South": AQUA}
COMPLEX_NAMES = {"SQM_North": "SQM North", "SQM_Central": "SQM Central", "ALB_South": "Albemarle South"}
COMPANY_COLOURS = {"SQM": BLUE, "ALB": AQUA}
COMPANY_NAMES = {"SQM": "SQM", "ALB": "Albemarle"}
REFERENCE = dict(color=INK_2, linewidth=1.1, linestyle=(0, (4, 3)))
HALO = [pe.withStroke(linewidth=3, foreground="white")]
SAMPLE = slice("2016-01", "2026-11")


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 8, "axes.titlecolor": INK, "axes.labelcolor": INK_2,
        "axes.labelsize": 8.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 3, "xtick.major.width": 0.8,
        "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8, "legend.handlelength": 1.6,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def save(fig, name, note=None):
    if note:
        fig.text(0.01, -0.035, note, fontsize=7.5, color=INK_2, ha="left", va="top", wrap=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png")
    plt.close(fig)
    print("wrote", f"figures/{name}.png")


def year_axis(ax, interval=1, first=None, last=None):
    if first is None:
        ax.xaxis.set_major_locator(mdates.YearLocator(interval))
    else:
        ax.set_xticks(pd.date_range(f"{first}-01-01", f"{last}-01-01", freq=f"{interval}YS"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def headroom(ax, share=0.3):
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + share * (high - low))


def end_label(ax, series, text, dy=0):
    last = series.dropna()
    ax.annotate(text, (last.index[-1], last.iloc[-1]), xytext=(5, dy), textcoords="offset points", va="center",
                fontsize=8, color=INK, path_effects=HALO)


def stat_box(ax, text, loc="upper left"):
    x, ha = (0.02, "left") if "left" in loc else (0.98, "right")
    y, va = (0.97, "top") if "upper" in loc else (0.03, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7.8, color=INK, path_effects=HALO)


def shade_windows(ax, windows, label=True):
    """Shade published residence-time windows, {company: (first lag, last lag)}, on a lag axis and label them."""
    for company, (low, high) in windows.items():
        ax.axvspan(low - 0.5, high + 0.5, color=GRID, linewidth=0, zorder=0)
        if label:
            months = "{}-{} months".format(*config.RESIDENCE_MONTHS[company])
            ax.text((low + high) / 2, 0.09, f"{COMPANY_NAMES[company]}\n{months}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7.5, color=INK_2, path_effects=HALO)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def load_panel():
    panel = pd.read_csv(config.PROCESSED_DIR / "analysis_panel_monthly.csv", index_col="month", parse_dates=True)
    panel["bad"] = panel["bad"].astype(bool)
    return panel


def load_results():
    return json.loads((config.RESULTS_DIR / "analysis_results.json").read_text())


def load_series():
    return pd.read_csv(config.RESULTS_DIR / "test_series_monthly.csv", index_col="month", parse_dates=True)


def grid_km(grid):
    left, top = grid.transform.c, grid.transform.f
    return [0, grid.width * grid.res / 1000, 0, grid.height * grid.res / 1000], left, top - grid.height * grid.res


def complex_outlines(grid):
    _, left, bottom = grid_km(grid)
    features = json.loads((config.GEOMETRY_DIR / "pond_complexes.geojson").read_text())["features"]
    outlines = {}
    for feature in features:
        geom = shape(feature["geometry"])
        polygons = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        rings = []
        for polygon in polygons:
            lon, lat = np.asarray(polygon.exterior.coords).T
            x, y = to_utm(lon, lat)
            rings.append(((np.asarray(x) - left) / 1000, (np.asarray(y) - bottom) / 1000))
        outlines[feature["properties"]["complex"]] = rings
    return outlines


def crop_window(complex_id, name, margin=25):
    rows, cols = np.nonzero(complex_id == COMPLEX_IDS[name])
    r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin, complex_id.shape[0])
    c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin, complex_id.shape[1])
    return slice(r0, r1), slice(c0, c1)


def scale_bar(ax, length_km, x0, y0, colour="white"):
    ax.plot([x0, x0 + length_km], [y0, y0], color=colour, linewidth=2.5, solid_capstyle="butt",
            path_effects=[pe.withStroke(linewidth=4, foreground=INK)])
    ax.text(x0 + length_km / 2, y0 + 0.35, f"{length_km:g} km", ha="center", va="bottom", fontsize=8, color=INK,
            path_effects=HALO)


def site_map(month="2026-08"):
    grid = analysis_grid()
    bands, _ = load_composite(month)
    extent, _, _ = grid_km(grid)
    fig, ax = plt.subplots(figsize=(6.0, 8.8))
    ax.imshow(true_colour(bands), extent=extent, interpolation="lanczos")
    offsets = {"SQM_North": (0.6, 0.0), "SQM_Central": (0.6, 1.2), "ALB_South": (0.6, -1.6)}
    for name, rings in complex_outlines(grid).items():
        for x, y in rings:
            ax.plot(x, y, color=COMPLEX_COLOURS[name], linewidth=1.6)
        x, y = np.concatenate([r[0] for r in rings]), np.concatenate([r[1] for r in rings])
        dx, dy = offsets.get(name, (0.6, 0))
        ax.text(x.max() + dx, np.median(y) + dy, COMPLEX_NAMES[name], fontsize=9, fontweight="bold", color=INK,
                va="center", path_effects=[pe.withStroke(linewidth=3.5, foreground="white")])
    scale_bar(ax, 5, 1.0, 1.2)
    ax.annotate("N", xy=(extent[1] - 1.2, extent[3] - 1.0), xytext=(extent[1] - 1.2, extent[3] - 3.0),
                ha="center", va="center", fontsize=9, fontweight="bold", color=INK, path_effects=HALO,
                arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.2))
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_axis_off()
    ax.set_title(f"Pond complexes, southern Salar de Atacama ({pd.Period(month).strftime('%B %Y')} "
                 "Sentinel-2 composite)", loc="left")
    save(fig, "fig01_site_map", "Outlines: pixels with MNDWI above 0.2 in at least six monthly composites (2016-2026), "
         "grouped by complex, buffered by 100 m and shrunk back by 50 m (geometry.py). Attribution evidence: "
         "data/geometry/ATTRIBUTION.md.")


def classification_example(month="2024-03", name="SQM_Central"):
    complex_id, _, _ = load_rasters()
    rows, cols = crop_window(complex_id, name)
    bands, _ = load_composite(month)
    inside = np.zeros(complex_id.shape, dtype=bool)
    inside[rows, cols] = complex_id[rows, cols] > 0
    classes, prob = classify_pixels(bands, inside, *load_holdout_models())
    report = json.loads((config.RESULTS_DIR / "classifier_report.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), layout="constrained")
    axes[0].imshow(true_colour(bands)[rows, cols], interpolation="nearest")
    axes[0].set_title("True colour")
    p = np.where(prob <= 100, prob / 100.0, np.nan)[rows, cols]
    ramp = LinearSegmentedColormap.from_list("blue_ramp", ["#f4f8fd", "#a9cbf2", BLUE, "#0f4f99"])
    ramp.set_bad("white")
    image = axes[1].imshow(p, cmap=ramp, vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title("Brine probability")
    bar = fig.colorbar(image, ax=axes[1], fraction=0.035, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7.5, colors=INK_2)
    palette = ListedColormap(["white", BLUE, ORANGE, "#d9d9d9"])
    axes[2].imshow(classes[rows, cols], cmap=palette, vmin=-0.5, vmax=3.5, interpolation="nearest")
    axes[2].set_title("Classes")
    axes[2].legend(handles=[Patch(color=BLUE, label="Brine"), Patch(color=ORANGE, label="Pond salt"),
                            Patch(color="#d9d9d9", label="Other (crust, berms, roads)")],
                   loc="lower left", bbox_to_anchor=(0, -0.16), ncol=1, fontsize=7.5)
    for ax in axes:
        ax.set_axis_off()
    rf = report["rf_binary"]
    thr = report["mndwi_threshold"]
    fig.suptitle(f"Brine classification, {COMPLEX_NAMES[name]}, {pd.Period(month).strftime('%B %Y')} "
                 "(held-out test month)", x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK)
    save(fig, "fig02_classification_example",
         "Maps from the forests trained on the four other label months, so this month is out of sample. "
         f"Held-out balanced accuracy (test months 2020-10 and 2024-03, 95% CI from resampling label boxes): "
         f"random forest {rf['test']['balanced_accuracy']:.3f} ({rf['test_bacc_ci95'][0]:.3f}-"
         f"{rf['test_bacc_ci95'][1]:.3f}); MNDWI > {thr['threshold']:.2f} threshold "
         f"{thr['test']['balanced_accuracy']:.3f} ({thr['test_bacc_ci95'][0]:.3f}-{thr['test_bacc_ci95'][1]:.3f}).")


def brine_area():
    panel = load_panel().loc[SAMPLE]
    clean = panel.mask(panel["bad"])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, gridspec_kw=dict(hspace=0.28))
    top.plot(clean.index, clean["footprint_km2"], color=ORANGE,
             label="Pond footprint (brine or salt in past 12 months)")
    top.plot(clean.index, clean["brine_km2"], color=BLUE, label="Brine area")
    end_label(top, clean["footprint_km2"], "Footprint")
    end_label(top, clean["brine_km2"], "Brine")
    top.set_ylim(0, None)
    top.set_ylabel("km²")
    top.set_title("Brine area and pond footprint, all three complexes")
    top.legend(loc="lower left", ncol=2)
    nudge = {"SQM_North": 6, "SQM_Central": 0, "ALB_South": -6}
    for name in COMPLEX_IDS:
        bottom.plot(clean.index, clean[f"brine_{name}"], color=COMPLEX_COLOURS[name], label=COMPLEX_NAMES[name])
        end_label(bottom, clean[f"brine_{name}"], COMPLEX_NAMES[name], nudge[name])
    bottom.set_ylim(0, None)
    bottom.set_ylabel("km²")
    bottom.set_title("Brine area by complex")
    bottom.legend(loc="upper left", ncol=3)
    year_axis(bottom, first=2016, last=2026)
    bottom.set_xlim(clean.index[0], clean.index[-1] + pd.Timedelta(days=330))
    bad = ", ".join(d.strftime("%Y-%m") for d in panel.index[panel["bad"]])
    save(fig, "fig03_brine_area", f"Monthly Sentinel-2 median composites. Gaps are months set to missing in the "
         f"main tests (less than 90% valid pixels): {bad}. The footprint starts in December 2016, the first "
         "month with a full 12-month window.")


def exports_vs_ponds():
    annual = pd.read_csv(config.RESULTS_DIR / "annual_summary.csv", index_col="year")
    annual = annual.loc[2016:2025]
    index = annual[["exports_lce_kt", "brine_km2_mean", "footprint_km2_dec"]] / annual.loc[2016, [
        "exports_lce_kt", "brine_km2_mean", "footprint_km2_dec"]] * 100
    fig, ax = plt.subplots(figsize=(8, 4.6))
    series = [("exports_lce_kt", ORANGE, "Chile lithium exports (LCE tonnes)"),
              ("footprint_km2_dec", AQUA, "Pond footprint (December)"),
              ("brine_km2_mean", BLUE, "Brine area (annual mean)")]
    with_sulphate = annual["exports_with_sulphate_kt"] / annual.loc[2016, "exports_lce_kt"] * 100
    for column, colour, label in series:
        ax.plot(index.index, index[column], color=colour, marker="o", markersize=4, label=label)
        if column == "exports_lce_kt":
            ax.plot(with_sulphate.index, with_sulphate, color=ORANGE, linestyle="--", marker="o", markersize=4,
                    markerfacecolor="white", label="Exports including lithium sulphate")
    end_label(ax, with_sulphate, f"With sulphate {annual['exports_with_sulphate_kt'].iloc[-1]:.0f} kt", 0)
    end_label(ax, index["exports_lce_kt"], f"Exports {annual['exports_lce_kt'].iloc[-1]:.0f} kt", 0)
    end_label(ax, index["footprint_km2_dec"], f"Footprint {annual['footprint_km2_dec'].iloc[-1]:.0f} km²", 6)
    end_label(ax, index["brine_km2_mean"], f"Brine {annual['brine_km2_mean'].iloc[-1]:.0f} km²", -6)
    ax.axhline(100, **REFERENCE)
    ax.set_ylabel("Index, 2016 = 100")
    ax.set_xlim(2015.6, 2027.4)
    ax.set_xticks(range(2016, 2026))
    growth = annual["exports_lce_kt"].iloc[-1] / annual.loc[2016, "exports_lce_kt"]
    ax.set_title(f"Exports rose {growth:.1f}-fold while pond area stayed flat")
    ax.legend(loc="upper left")
    save(fig, "fig04_exports_vs_ponds", "Exports: UN Comtrade, Chile, HS 283691 + 0.880 x HS 282520. Dashed adds "
         "0.672 x HS 283329 (other sulphates), counting every tonne as lithium sulphate; the line's 2024-2025 unit "
         "values are far below lithium prices, so the dashed line is an upper bound. 2016 levels: "
         f"exports {annual.loc[2016, 'exports_lce_kt']:.0f} kt LCE, brine area "
         f"{annual.loc[2016, 'brine_km2_mean']:.1f} km², footprint {annual.loc[2016, 'footprint_km2_dec']:.1f} km².")


def growth_overlay():
    series = load_series()
    primary = load_results()["lag_tests"]["primary"]
    profile = pd.read_csv(config.RESULTS_DIR / "lag_profile_primary.csv", index_col="lag")
    lag = int(primary["best_fit"]["lag"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    both = pd.concat([series["g_exports"], series["g_brine"].shift(lag)], axis=1, keys=["y", "x"]).dropna()
    z = (both - both.mean()) / both.std()
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.plot(z.index, z["y"], color=ORANGE, label="Chile LCE exports, 3-month sum, YoY growth")
    ax.plot(z.index, z["x"], color=BLUE, label=f"Brine area YoY growth, {lag} months earlier")
    row = profile.loc[lag]
    stat_box(ax, f"slope {row['coef']:.2f}, HAC t {row['t']:.2f}, N {int(row['n'])}, corr {row['corr']:.2f}",
             "upper right")
    ax.set_ylabel("standardised growth (z)")
    ax.set_title(f"Satellite growth shifted forward {lag} months (best fit over lags 0-24)")
    ax.legend(loc="lower left", ncol=2)
    year_axis(ax)
    save(fig, "fig05_growth_overlay", "Both series are 12-month log differences, standardised over the plotted months "
         f"so they share one axis. Lag {lag} has the largest |t| of lags 0-24. The best lags inside SQM's published "
         f"13-16 months and Albemarle's 18-24 months are {primary['sqm_timing']['lag']} and "
         f"{primary['alb_timing']['lag']}.")


def lag_profile():
    results = load_results()
    primary = pd.read_csv(config.RESULTS_DIR / "lag_profile_primary.csv", index_col="lag")
    late = pd.read_csv(config.RESULTS_DIR / "lag_profile_late_stage.csv", index_col="lag")
    placebo = results["exploratory"]["validation"]["lag_profile_max_t_placebo"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.axhline(0, color=AXIS, linewidth=0.8)
    for level in (1.96, -1.96):
        ax.axhline(level, **REFERENCE)
    ax.axhline(placebo["placebo_95"], color=INK_2, linewidth=1.1, linestyle=(0, (1, 2)))
    ax.text(24.4, 1.96, "±1.96", fontsize=7.5, color=INK_2, va="bottom", ha="right")
    ax.text(-0.3, placebo["placebo_95"], f"placebo 95% for the best of 25 lags ({placebo['placebo_95']:.2f})",
            fontsize=7.5, color=INK_2, va="bottom", ha="left")
    ax.plot(late.index, late["t"], color=ORANGE, marker="o", markersize=4, label="Late-stage brine area")
    ax.plot(primary.index, primary["t"], color=BLUE, marker="o", markersize=4.5, label="Total brine area (primary)")
    primary = results["lag_tests"]["primary"]
    shade_windows(ax, {"SQM": primary["sqm_timing"]["lags"], "ALB": primary["alb_timing"]["lags"]})
    peak = results["exploratory"]["validation"]["lag_profile_peak"]
    ax.annotate(f"peak: lag {peak['lag']}, t = {peak['t']:.2f}", (peak["lag"], peak["t"]), xytext=(8, 4),
                textcoords="offset points", fontsize=8, color=INK, path_effects=HALO)
    ax.set_xticks(range(0, 25, 2))
    ax.set_xlim(-0.5, 24.6)
    ax.set_xlabel("lag (months by which satellite growth leads export growth)")
    ax.set_ylabel("HAC t-statistic of the slope")
    ax.set_title("Lag profile: export growth on lagged brine-area growth")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86))
    save(fig, "fig06_lag_profile", "Newey-West (12 lags) t-statistics. Shaded: the brine residence times SQM and "
         "Albemarle publish. The dotted line is the 95th percentile of the "
         f"largest |t| over lags 0-24 across all {placebo['n_distinct_shifts']} circular shifts of the "
         "satellite series; "
         f"the observed peak beats every shift (p = {placebo['p_exact']:.3f}, the smallest attainable).")


def placebo_distribution():
    validation = load_results()["exploratory"]["validation"]
    placebo = validation["lag_profile_max_t_placebo"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(placebo["distribution"], bins=np.arange(0.5, 5.01, 0.25), color=BLUE, edgecolor="white", linewidth=2)
    ax.axvline(placebo["max_abs_t"], color=INK, linewidth=1.3, linestyle=(0, (4, 3)))
    ax.annotate(f"observed peak {placebo['max_abs_t']:.2f}", (placebo["max_abs_t"], ax.get_ylim()[1] * 0.92),
                xytext=(6, 0), textcoords="offset points", ha="left", fontsize=8, color=INK)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("largest |HAC t| over lags 0-24")
    ax.set_ylabel("circular shifts")
    ax.set_title(f"Is the lag-{int(validation['lag_profile_peak']['lag'])} peak just the best of 25 tries?")
    save(fig, "fig07_lag_peak_placebo", f"Each bar counts circular shifts of the satellite growth series (at least 12 "
         f"months, {placebo['n_distinct_shifts']} distinct shifts) by the largest |t| they produce anywhere in the lag "
         "profile.")


def operator_tests():
    results = load_results()
    profiles = pd.read_csv(config.RESULTS_DIR / "lag_profiles_operator.csv", index_col=["test", "lag"])
    panels = [("secondary_2_sqm_lithium", "SQM", "SQM lithium sales volume"),
              ("secondary_3_sqm_potash", "SQM", "SQM potash sales volume"),
              ("secondary_2_albemarle_volume", "ALB", "Albemarle lithium volume")]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), gridspec_kw=dict(wspace=0.22))
    for ax, (key, company, title) in zip(axes, panels):
        best, timing = results["lag_tests"][key]["best_fit"], results["lag_tests"][key]["timing"]
        profile = profiles.loc[key]
        shade_windows(ax, {company: timing["lags"]}, label=False)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        for level in (1.96, -1.96):
            ax.axhline(level, **REFERENCE)
        ax.axhline(best["placebo"]["placebo_95"], color=INK_2, linewidth=1.1, linestyle=(0, (1, 2)))
        ax.plot(profile.index, profile["t"], color=COMPANY_COLOURS[company], marker="o", markersize=4.5, zorder=3)
        months = "{}-{} months".format(*config.RESIDENCE_MONTHS[company])
        headroom(ax, 0.4)
        stat_box(ax, f"largest |t|: lag {best['lag']}, t {best['t']:.2f}, placebo p {best['placebo']['p_exact']:.3f}\n"
                     f"published timing ({months}, shaded): lag {timing['lag']},\nt {timing['t']:.2f}, placebo p "
                     f"{timing['placebo']['p_exact']:.3f}")
        ax.set_xticks(list(profile.index))
        ax.set_xlim(-0.5, 8.5)
        ax.set_xlabel("lag (quarters)")
        ax.set_title(title, fontsize=9.5)
    axes[0].set_ylabel("HAC t-statistic of the slope")
    shifts = results["lag_tests"]["secondary_2_sqm_lithium"]["best_fit"]["placebo"]["n_distinct_shifts"]
    save(fig, "fig08_operator_tests", "Newey-West (4 lags) t-statistics of company volume growth on pond growth 0-8 "
         "quarters earlier. Shaded: the company's published residence time in whole quarters. Dotted line: 95th "
         f"percentile of the best |t| over lags 0-8 across the {shifts} circular shifts of the pond series. SQM "
         "quarters 2018Q1-2026Q3; Albemarle states a volume change only for 2019Q4 and from 2021Q2, and its volume is "
         "the segment-wide figure, not Chile alone.")


def price_tests():
    series = load_series()
    results = load_results()
    prices = pd.read_csv(config.PROCESSED_DIR / "lithium_prices_monthly.csv", index_col="month", parse_dates=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), gridspec_kw=dict(wspace=0.32, width_ratios=[1.3, 1, 1]))
    ax = axes[0]
    p = prices.loc["2018-01":]
    ax.plot(p.index, p["bcch_usd_kg"], color=BLUE, label="BCCh (Asian Metal)")
    ax.plot(p.index, p["gfex_usd_kg"], color=ORANGE, label="GFEX futures")
    ax.set_ylim(0, None)
    ax.set_ylabel("USD per kg")
    ax.set_title("Lithium prices, monthly mean")
    ax.legend(loc="upper left")
    year_axis(ax, 2)
    tests = [(axes[1], "surprise", "future_price_3", "secondary_5_hypothesis_a", "h3",
              "A: supply surprise vs later price", "AR(2) surprise in brine growth",
              "log price change, t to t+3"),
             (axes[2], "past_price_6", "future_brine_12", "secondary_6_hypothesis_b", "h12",
              "B: past price vs later brine area", "log price change, t-6 to t",
              "log brine-area change, t to t+12")]
    for ax, xcol, ycol, key, h, title, xlabel, ylabel in tests:
        both = series[[xcol, ycol]].dropna()
        ax.scatter(both[xcol], both[ycol], s=16, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        slope, intercept = np.polyfit(both[xcol], both[ycol], 1)
        grid_x = np.linspace(both[xcol].min(), both[xcol].max(), 50)
        ax.plot(grid_x, intercept + slope * grid_x, color=INK_2, linewidth=1.1)
        reg = results["registered"][key][h]
        headroom(ax)
        stat_box(ax, f"slope {reg['coef']:.2f}, HAC t {reg['t']:.2f}\nplacebo p {reg['placebo']['p_exact']:.3f}, "
                     f"N {reg['n']}", "upper right")
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.axvline(0, color=AXIS, linewidth=0.8)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    hyp_a = results["exploratory"]["prices"]["hypothesis_a"]
    hyp_b = results["exploratory"]["prices"]["hypothesis_b"]
    expanding = ", ".join(f"{hyp_a[f'h{h}_expanding_ar']['t']:.2f}" for h in (1, 3, 6))
    shifted = " and ".join(f"{hyp_b[f'h{h}_placebo_shifting_brine']['p_exact']:.3f} (h = {h})" for h in (6, 12))
    save(fig, "fig09_price_tests", "Exact circular-shift placebo p-values: A shifts the surprise series, B shifts the "
         f"price series (shifting the brine series instead gives {shifted}). With the AR model fitted on past data "
         f"only, the Hypothesis A t-statistics at h = 1, 3 and 6 are {expanding}.")


def event_study():
    results = load_results()
    events = pd.read_csv(config.RESULTS_DIR / "event_study_events.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw=dict(wspace=0.28, width_ratios=[1.4, 1]))
    ax = axes[0]
    for ticker in ("SQM", "ALB"):
        part = events[events["ticker"] == ticker].dropna(subset=["z_timing", "car"])
        ax.scatter(part["z_timing"], part["car"] * 100, s=22, color=COMPANY_COLOURS[ticker], edgecolor="white",
                   linewidth=0.8, label=COMPANY_NAMES[ticker], zorder=3)
    leads = results["lag_tests"]["secondary_7_event_study"]["leads"]
    reg = results["lag_tests"]["secondary_7_event_study"]["without_control"]
    headroom(ax, 0.25)
    stat_box(ax, f"slope {reg['coef'] * 100:.2f} pp per sd, HC1 t {reg['t']:.2f}\n"
                 f"bootstrap 95% CI {reg['bootstrap_ci95'][0] * 100:.2f} to {reg['bootstrap_ci95'][1] * 100:.2f} pp, "
                 f"placebo p {reg['placebo']['p_placebo']:.2f}", "upper right")
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel(f"satellite signal: pond growth at the published residence time (SQM q-{leads['SQM']}, "
                  f"Albemarle q-{leads['ALB']}), z-score", fontsize=8)
    ax.set_ylabel("CAR, days -1 to +1 (%)")
    ax.set_title("Earnings-window abnormal returns vs satellite signal")
    ax.legend(loc="lower left")
    ax = axes[1]
    forward = results["registered"]["secondary_8_forward"]
    ks = [2, 3, 4]
    coefs = [forward[f"k{k}"]["coef"] * 100 for k in ks]
    lows = [forward[f"k{k}"]["bootstrap_ci95"][0] * 100 for k in ks]
    highs = [forward[f"k{k}"]["bootstrap_ci95"][1] * 100 for k in ks]
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.vlines(ks, lows, highs, color=BLUE, linewidth=1.5)
    ax.scatter(ks, coefs, s=36, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    for k, c in zip(ks, coefs):
        ax.annotate(f"p {forward[f'k{k}']['placebo']['p_placebo']:.2f}", (k, c), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=7.8, color=INK)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"q-{k}" for k in ks])
    ax.set_xlim(1.5, 4.7)
    ax.set_xlabel("quarter of the satellite signal")
    ax.set_ylabel("CAR per sd of signal (pp)")
    ax.set_title("Forward test, with bootstrap 95% CI")
    first = events.dropna(subset=["z_timing", "car"]).groupby("ticker")["quarter"].min()
    save(fig, "fig10_event_study", f"Left: {reg['n']} earnings releases ({reg['n_sqm']} SQM from {first['SQM']}, "
         f"{reg['n_alb']} Albemarle from {first['ALB']}) to 2026Q3; right: {forward['k2']['n']} releases, "
         "2018Q1-2026Q3. Market model on SPY and LIT over days -250 to -30. Pooled OLS with a company dummy, HC1 "
         "errors; placebo permutes the signal within company (1,000 draws); p-values labelled on the right panel.")


def month_runs(months):
    """Consecutive months as short ranges, e.g. ['2017-02', ..., '2017-11'] -> 'Feb-Nov 2017'."""
    periods = sorted(pd.Period(m[:7], "M") for m in months)
    runs, start = [], 0
    for i in range(1, len(periods) + 1):
        if i == len(periods) or periods[i] != periods[i - 1] + 1:
            a, b = periods[start], periods[i - 1]
            runs.append(a.strftime("%b %Y") if a == b else
                        f"{a.strftime('%b')}-{b.strftime('%b %Y')}" if a.year == b.year else
                        f"{a.strftime('%b %Y')}-{b.strftime('%b %Y')}")
            start = i
    return ", ".join(runs)


def commissioning():
    frame = pd.read_csv(config.PROCESSED_DIR / "pond_commissioning.csv", parse_dates=["month"])
    first_use = load_results()["exploratory"]["footprint_first_use"]["ALB_South"]
    alb = frame[frame["complex"] == "ALB_South"].set_index("month")
    total = alb["cumulative_km2"].iloc[-1] - alb["cumulative_km2"].iloc[0]
    before = alb.loc["2016-02":"2016-12", "new_km2"].sum()
    after = alb.loc["2019-01":, "new_km2"].sum()
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for name in COMPLEX_IDS:
        part = frame[frame["complex"] == name].set_index("month")["cumulative_km2"]
        ax.step(part.index, part, where="post", color=COMPLEX_COLOURS[name], label=COMPLEX_NAMES[name])
        end_label(ax, part, COMPLEX_NAMES[name])
    ax.set_ylim(0, None)
    ax.set_ylabel("km² in regular use")
    ax.set_title("Pond area brought into regular use (capacity check)")
    ax.legend(loc="center left")
    year_axis(ax, first=2016, last=2026)
    ax.set_xlim(frame["month"].min(), frame["month"].max() + pd.Timedelta(days=500))
    save(fig, "fig11_commissioning", "A pixel enters in the first month after which it holds brine or pond salt in at "
         "least 4 of the next 6 months; the January 2016 value is everything already in use. Albemarle South added "
         f"{total:.1f} km² after January 2016: {first_use['added_in_jump_months_km2']:.1f} km² in its jump months "
         f"({month_runs(first_use['jump_months'])}), {before:.1f} km² during 2016 and {after:.1f} km² from 2019. "
         "The slow climb at the SQM complexes is partly accumulated classification noise: a pixel that qualifies "
         "once never leaves.")


def seasonality():
    profile = pd.read_csv(config.RESULTS_DIR / "seasonal_profile.csv")
    deviation = (profile["mean"] - 1) * 100
    spread = profile["std"] * 100
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    months = profile["month_of_year"]
    ax.bar(months, deviation, width=0.72, color=BLUE, edgecolor="white", linewidth=2, zorder=2)
    ax.errorbar(months, deviation, yerr=spread, fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=0, zorder=3)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set_xticks(months)
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylabel("% above or below the 12-month mean")
    ax.set_title("Seasonal cycle of total brine area")
    save(fig, "fig12_seasonality", "Mean over 2016-2026 of each month's total brine area relative to the centred "
         "12-month mean around it; whiskers are one standard deviation across years. Year-over-year growth removes "
         "this cycle.")


def before_after(name="ALB_South", first="2016-08", last="2026-08"):
    complex_id, _, _ = load_rasters()
    rows, cols = crop_window(complex_id, name, margin=40)
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.0), layout="constrained")
    for ax, month in zip(axes, (first, last)):
        bands, _ = load_composite(month)
        ax.imshow(true_colour(bands)[rows, cols], interpolation="lanczos")
        ax.set_title(pd.Period(month).strftime("%B %Y"))
        ax.set_axis_off()
    fig.suptitle(f"{COMPLEX_NAMES[name]} before and after", x=0.01, ha="left", fontsize=10.5, fontweight="bold",
                 color=INK)
    save(fig, "fig13_before_after", "Sentinel-2 monthly median composites, true colour, same stretch.")


def landsat_vs_s2():
    path = config.PROCESSED_DIR / "landsat_pond_metrics.csv"
    if not path.exists():
        print("skipped landsat figure: run python -m src.landsat_pipeline --build first")
        return
    ls = pd.read_csv(path, index_col="month", parse_dates=True).asfreq("MS")
    s2 = load_panel().loc[SAMPLE]
    comparison = json.loads((config.RESULTS_DIR / "landsat_vs_s2.json").read_text())
    a = ls["brine_km2"].mask(ls["bad"].astype("boolean").fillna(True).astype(bool))
    b = s2["brine_km2"].mask(s2["bad"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(wspace=0.22, width_ratios=[2.2, 1]))
    ax = axes[0]
    ax.plot(a.index, a, color=ORANGE, label="Landsat 8/9 (30 m, harmonised)")
    ax.plot(b.index, b, color=BLUE, label="Sentinel-2 (20 m)")
    ax.set_ylim(0, None)
    ax.set_ylabel("km²")
    ax.set_title("Total brine area from two independent sensors")
    ax.legend(loc="lower left")
    year_axis(ax, 2)
    ax = axes[1]
    ga = np.log(a) - np.log(a.shift(12))
    gb = np.log(b) - np.log(b.shift(12))
    both = pd.concat([ga, gb], axis=1, keys=["landsat", "s2"]).dropna()
    ax.scatter(both["s2"], both["landsat"], s=14, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    lim = np.nanmax(np.abs(both.values)) * 1.08
    ax.plot([-lim, lim], [-lim, lim], **REFERENCE)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel("Sentinel-2 YoY growth")
    ax.set_ylabel("Landsat YoY growth")
    ax.set_title("Year-over-year growth, same months")
    stat_box(ax, f"corr {comparison['total']['corr_yoy']:.2f}, N {comparison['total']['n_yoy']}")
    save(fig, "fig14_landsat_vs_s2", "Landsat bands mapped to the Sentinel-2 scale by a linear fit of matched "
         "quantiles "
         f"and classified with the Sentinel-2 random forest. Monthly levels correlate "
         f"{comparison['total']['corr_level']:.2f} over {comparison['total']['n_level']} shared months.")


def landsat_lag_profiles():
    names = ("lag_profile_primary.csv", "lag_profile_landsat_s2_months.csv", "lag_profile_landsat.csv")
    paths = [config.RESULTS_DIR / name for name in names]
    if not all(p.exists() for p in paths):
        print("skipped landsat lag figure: run python -m src.analysis after the Landsat pipeline")
        return
    s2, matched, full = (pd.read_csv(p, index_col="lag") for p in paths)
    landsat = load_results()["exploratory"]["landsat"]
    peak = load_results()["exploratory"]["validation"]["lag_profile_peak"]["lag"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.axhline(0, color=AXIS, linewidth=0.8)
    for level in (1.96, -1.96):
        ax.axhline(level, **REFERENCE)
    ax.text(24.4, 1.96, "±1.96", fontsize=7.5, color=INK_2, va="bottom", ha="right")
    ax.plot(s2.index, s2["t"], color=BLUE, marker="o", markersize=4.5, label="Sentinel-2 (primary series)")
    ax.plot(matched.index, matched["t"], color=AQUA, marker="o", markersize=4,
            label="Landsat, same export months as Sentinel-2")
    ax.plot(full.index, full["t"], color=ORANGE, marker="o", markersize=4,
            label=f"Landsat, every export month it covers (from {int(landsat['first_month'][:4]) + 1})")
    primary = load_results()["lag_tests"]["primary"]
    shade_windows(ax, {"SQM": primary["sqm_timing"]["lags"], "ALB": primary["alb_timing"]["lags"]})
    ax.set_xticks(range(0, 25, 2))
    ax.set_xlim(-0.5, 24.6)
    ax.set_xlabel("lag (months by which satellite growth leads export growth)")
    ax.set_ylabel("HAC t-statistic of the slope")
    ax.set_title("Lag profile with the Landsat series")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9))
    fit = landsat[f"s2_sample_lag{peak}"]
    save(fig, "fig15_landsat_lag_profile", f"Newey-West (12 lags) t-statistics; shaded: the published residence "
         f"times. At lag {peak}, Landsat gives "
         f"t = {fit['landsat']['t']:.2f} on the Sentinel-2 export months (Sentinel-2: {fit['sentinel2']['t']:.2f}) "
         f"and t = {landsat[f'full_lag{peak}']['t']:.2f} on every month it covers.")


def make_all():
    style()
    site_map()
    classification_example()
    brine_area()
    exports_vs_ponds()
    growth_overlay()
    lag_profile()
    placebo_distribution()
    operator_tests()
    price_tests()
    event_study()
    commissioning()
    seasonality()
    before_after()
    landsat_vs_s2()
    landsat_lag_profiles()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, help="comma-separated function names, e.g. lag_profile,site_map")
    args = parser.parse_args()
    if args.only:
        style()
        for name in args.only.split(","):
            globals()[name]()
    else:
        make_all()


if __name__ == "__main__":
    main()
