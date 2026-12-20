# Pre-registered analysis plan

**Written:** 2026-12-12, before any satellite metric time series or test statistic was computed.

**What had been looked at by then:** true-colour and MNDWI images of the pond complexes for only november 2026, 
Sentinel-2 scene-classification for November 2026, and monthly levels of Chile's lithium carbonate and
hydroxide exports for nine sample months off Comtrade. No relationship between pond
metrics and exports, prices or returns has been analyzed.

Everything below is fixed in advance. Anything run afterwards that is not listed here is reported as exploratory.

## Primary specification (validation)

| Item | Choice |
|---|---|
| Satellite metric | Total brine area (km²) from Sentinel-2, classified with random-forest |
| Ground truth | Chile's lithium exports by month, calculated as lithium carbonate equivalent (carbonate × 1.000 + hydroxide monohydrate × 0.880), UN Comtrade, as a 3-month rolling sum |
| Transformation | YOY growth (12-month log difference) of both time series |
| Lag | evaluated across all possible lags to find best fitting results |
| Estimator | OLS of export growth on lagged satellite growth |
| Test | Two-sided, 5% level, on the slope |
| Reporting | The full lag profile, 0–24 months, is shown, independent of result |

## Secondary specifications (reported in full, labelled secondary)

1. Late-stage brine area (k-means color based on a higher green-to-blue ratio) 
2. Operator level: SQM ponds vs SQM quarterly lithium sales volume, and Albemarle ponds vs Albemarle's
   reported lithium volume change, both YOY
3. Potash: SQM brine area vs SQM potash sales volume, same design as 2.
4. Footprint (pond area used TTM) jumps analyzed versus expansion announcements.
5. Hypothesis A (supply surprises lead prices): primary price series is from Central Bank of Chile, or lithium 
   carbonate value.
6. Hypothesis B (prices lead pond activity): past 6-month change regressed on future 6 and 12 month
   change in brine area
7. Event study: abnormal return over days −1 to +1 around SQM and Albemarle earnings release, from a
   market model on SPY and LIT. Bootstrap confidence intervals (10,000 resamples) and a placebo distribution from 1,000 random permutations of the surprise.
8. Forward test: today's signal against CARs.

## Timing rules (look-ahead protection)

- A monthly composite becomes available the following month.
- A month of Chilean export data becomes available 40 days after that month is done.
- Price data is used up to the day before an event.
- Comtrade is the latest revised data, not the real-time first release of the data. This is a known limitation of data
   and results


No result is predictive unless it survives both placebo testing and the HAC test.

## Addendum: implementation details (written 2026-12-15, before any testing / analysis)

**What had been looked at by then.** Pixel labeling results. Also 
monthly lithium price series and Chile's export series. No relationship between ponds and prices, exports, etc has been checked.

1. **Brine pixel.** When the binary random forest gives a brine probability of at least 0.5, the pixel is classified
   as brine. The three-class forest is for splitting the rest of the pixels into salt and background
2. **Bad months.** A month is missing if its crust reference is flagged for rain, or if less
   than 90% of the ponds have valid pixels. Missing months are excluded from all tests.
3. **Primary satellite series.** Monthly total brine area, no smoothing. Uses
   `g_exports(t) = a + b * g_brine(t - 12)`. `g` is 12-month log difference, and export series is the
   3-month rolling sum ending in the month t.
4. **Hypothesis A.**
   - The surprise is the residual of an AR(2) model 
   - Future price changes are measured from month-end to month-end
   - HAC standard errors use 12 lags
   - The placebo is 1,000 random shifts of the surprise series.
5. **Hypothesis B.**
   - The regressor is log P(t) − log P(t−6), with P representing month-end BCCh price.
   - The targets are log S(t+h) − log S(t) for h = 6 and 12. S is monthly total brine area.
   - HAC standard errors same as Hyp. A.
6. **Event study.**
   - The event day is the first market session that reacts to the release. 
   - The market model is fitted by ordinary least squares on daily simple returns of SPY and LIT over trading days.   
      The CAR is the sum of abnormal returns over days −1, 0 and +1.
   - The satellite signal for event that reports quarter q is brine growth of that company's ponds in
     quarter q−4. It is z-scored by company.
   - The control is Chile's LCE export growth for quarter q.
   - The regression is pooled over SQM and Albemarle.
   - The bootstrap resamples events (10,000 draws). The placebo moves the signal across events within company
     (1,000 draws).
7. **Forward test.** The CAR for the event reporting quarter q is regressed on quarterly brine growth in
   quarter q−k, for k = 2, 3, 4. 
8. **Sample.** All months from the first YOY observation (2017-01) to the last month.
