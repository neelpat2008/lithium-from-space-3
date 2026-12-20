 # Watching lithium evaporate from space

This project maps the evaporation ponds of Chile's Salar de Atacama, which belong to SQM and Albemarle, in eleven
years of monthly Sentinel-2 imagery. It turns the ponds into a brine-area time series and tests that series against
Chile's lithium exports, the companies' reported volumes, lithium prices and the two stocks.

![Monthly Sentinel-2 true-colour composites of the three pond complexes, January 2016 to November 2026](figures/timelapse.gif)

*Sentinel-2 true colour, one frame per month from January 2016 to November 2026, with the three pond complexes
labelled. An asterisk marks a month whose cloud gaps were filled from the month before.*

## Summary

- **The ponds are easy to measure.**
  - Random forest model trained on self-labelled pixels separates brine from salt and crust with accuracy of
    0.989 (95% CI 0.981–0.995) on two months the model never trained on. Scored against the labels drawn by eye, the figure is 0.971.
  - A water-index mapping reaches 0.948.
- **The data point to a 17-month lag, but it was found it by looking and comparing.**
  - Lag profile peaks at t = 4.16 at 17 months. Compare with 90 circularly
    shifted copies of the satellite series, and this beats all of them (p = 0.011).
  - 17 months is approx. between the brine evaporation times the companies
    publish: SQM says 13–16 months and Albemarle says 18–24.
  - If lag is chosen on 2017–2021 and tested on 2022–2026, the slope is positive
    but has no difference from shifted placebos (p = 0.52). 
  - Landsat 8/9 has the same answer on same export months (t = 3.93 at lag 17). But it also
    contains months of data that Sentinel can't use. 
- **SQM's ponds track SQM's lithium sales three to five quarters later.**
  - Best fit is three quarters (t = 3.23), none of 30 circular shifts is better. At SQM's published timing, five quarters, t = 2.54 (p = 0.032).
  - Albemarle's data has no correlation with Albemarle's volume, but that statistic covers Albemarle's lithium business in other countries, like Australia, not only Chile.
- **No usable signal for prices or stocks.**
  - "Supply surprise" looks like it leads 3 and 6 month price changes, and it passes both registered checks.
    But dropping 2019 takes t to about −0.9. Edge disappears if surprise is computed
    in real time.
  - Prices look like they lead pond growth over 12 months (t = 3.18), but this fails placebo testing (p = 0.10). 
  - Across 62 earnings dates, satellite signal explains nothing about abnormal returns (t = 0.91).
- **Why the link is weak.**
  - From 2016 to 2025, Chile's exports of lithium carbonate and hydroxide grew 3.5 times but brine area
    fell 18%.
  - Company filings attribute growth to conversion capacity, recovery, and richer brine.

## Contents

1. [Question](#1-question)
2. [Data](#2-data)
3. [Method](#3-method)
4. [Results](#4-results)
5. [What it means](#5-what-it-means)
6. [Limitations](#6-limitations)
7. [Deviations from the pre-registration](#7-deviations-from-the-pre-registration)
8. [What next](#8-what-next)
9. [Reproducing the results](#9-reproducing-the-results)
10. [Repository layout](#10-repository-layout)

## 1. Question

Brine from the Salar de Atacama in Chile must evaporate for more than a year in ponds. Halite drops out first, then potassium salts, and then concentrated lithium chloride is left. It's then transported to plants and refined to usable
lithium.

Our main questions are:

1. Can brine area, and brine concentration, be measured from satellite?
2. Does it carry info about Chile's lithium exports?
3. Does it carry info about lithium prices, or SQM (NYSE: SQM) and Albemarle (NYSE: ALB) stock?

## 2. Data

| Data | Source | Coverage | Used for |
|---|---|---|---|
| Sentinel-2 L2A surface reflectance | Microsoft Planetary Computer STAC, tiles 19KEQ and 19KEP | Jan 2016 – Nov 2026; 131 monthly composites at 20 m | brine detection and all pond metrics |
| Landsat 8/9 Collection 2 Level-2 | Planetary Computer, WRS-2 path 233, rows 76–77 | Apr 2013 – Nov 2026 | independent cross-check; extends the series before 2016 |
| Chile's lithium exports | UN Comtrade, monthly, reporter Chile. HS 283691 is carbonate, 282520 is hydroxide, 283329 is other sulphates | Jan 2010 – Sep 2026 | primary ground truth |
| Lithium price | Banco Central de Chile series F019.PPB.PRE.37.D: lithium carbonate 99.5% min, FOB South America, published by Asian Metal, USD/kg | Jan 2018 – Dec 2026, 2,026 business days, updated weekly | price tests |
| Export unit value | Comtrade value ÷ tonnes for lithium carbonate | 2010–2026 | price robustness; the only price covering 2016–2017 |
| Guangzhou lithium carbonate futures (GFEX LC0) | Sina daily quotes, converted to USD with Yahoo's CNY=X rate | Jul 2023 – Dec 2026 | context in Figure 9 only |
| SQM quarterly lithium and potash volumes | SQM earnings releases (6-K), each figure checked against the filing | 2017Q1–2026Q3 | company tests; the same file supplies SQM's release dates for the event study |
| Albemarle quarterly lithium volume change | Albemarle earnings releases (8-K) and investor presentations, each figure checked against the filing | 23 quarters with a volume figure: 2019Q4 and 2021Q2–2026Q3 | company tests |
| Earnings release dates and times | Albemarle: SEC EDGAR 8-K acceptance times. SQM: earliest public release (CMF filing log, newswire or 6-K acceptance, since some 6-Ks were filed days late). All checked against company releases | 70 releases, 2018Q1–2026Q3 | event study |
| Stock and ETF prices | Yahoo Finance: SQM, ALB, LIT, SPY | 2017–2026 | event study |
| Operator evidence | OpenStreetMap, company technical reports, IRMA audits | — | attribution ([data/geometry/ATTRIBUTION.md](data/geometry/ATTRIBUTION.md)) |

- **Lithium price credit.** From Banco Central de Chile.
- **Why Comtrade.** Comtrade gives monthly tonnes.

## 3. Method

### 3.1 Which ponds belong to whom

| Complex | Pond pixels | Operator |
|---|---|---|
| SQM North | 27.0 km² | SQM |
| SQM Central | 30.7 km² | SQM |
| Albemarle South | 15.0 km² | Albemarle |

From 27 December 2025, SQM's Chilean operation is Nova Andino Litio, a joint venture with Codelco. SQM has control
of operations until 2030.

[ATTRIBUTION.md](data/geometry/ATTRIBUTION.md)
contains every source.

- **Company filings.**
  - Albemarle's FY2025 report puts its sites "at the southern end of the Salar de Atacama". 
  - CL-1 coordinates match "Garita CL-1 Albemarle" gate in OSM.
  - SQM's report places its evaporation ponds "in the core of Salar de Atacama".
- **OpenStreetMap** (reproduce with `python -m src.attribution --offline`).
  - No pond carries the other company's tag.

![Figure 1. The three pond complexes, outlined from the imagery.](figures/fig01_site_map.png)

*Figure 1. The three pond complexes, outlined from the imagery.*

### 3.2 Monthly composites, and why the standard cloud mask was not used


Drawbacks of Sentinel-2 cloud mask: Even in clear times:
- it labels 1–66% of the area as cloud;
- Including 36–47% of pond pixels;
- Labels 13–22% of pond pixels snow (`results/scl_diagnostic.csv`).

We must now detect clouds over the dark crust around the ponds, and hand label pixels. 

- **Cloud test.** On a clear day, the blue reflectance of crust btw 0.10–0.20: Under cloud, above 0.28.
- **Whole scenes.** Scenes with <1% of crust flagged 
- **Partly cloudy scenes.** Only included when month has less than two clean scenes. Clouds larger than 50 pixels
  are masked with 1.5 km buffer.
- **Composite.** Per-pixel median of remaining scenes.

November 2017 to January 2018 had less than 90% of pixels valid. "Bad
months kept" variant keeps their brine areas. All other tests count these months as missing.

### 3.3 Labels and classifier

**Labels.** I drew rectangles manually for six months: Apr 2017, Feb 2019, Oct 2020, Jul 2022, Mar 2024
and Nov 2026. Each box was labelled brine, pond salt, or background.

**Screening.** Every box was also cross-referenced with short-wave infrared (B11). Even shallow pools will dissipate infrared, but dry or damp salt is bright. 

Results:
- 7 "salt" boxes were relabelled as brine;
- 43 were dropped due to ambiguity

**Hold-out.** Models trained on four months and tested on Oct 2020 + Mar 2024 
Same-month pixels are correlated, so a random  split overestimates accuracy. Confidence intervals are from resampling boxes, not individual pixels.

| Model on the held-out months | Balanced accuracy | 95% CI | Kappa |
|---|---|---|---|
| Random forest, brine vs all else (used for all metrics) | **0.989** | 0.981–0.995 | 0.970 |
| MNDWI threshold (0.32, fitted on the training months) | 0.948 | 0.915–0.971 | 0.819 |
| Binary forest for brine, then three-class forest for salt vs background (production scheme) | 0.935 | 0.877–0.975 | 0.935 |

- **Errors.** Forest model misses 1.0% of brine pixels and mislabels 1.1% of other pixels brine. Threshold, on other hand, calls 9.5% of
  other pixels brine.
- **Used models.** These models were refit on the six months. Refit MNDWI threshold is 0.375.

![Figure 2. SQM Central in March 2024, a held-out month, classified by the forests trained on the other four label months: true colour, brine probability and classes.](figures/fig02_classification_example.png)

*Figure 2. SQM Central in March 2024, a held-out month, classified by the forests trained on the other four label months: true colour, brine probability and classes.*

### 3.4 Monthly metrics

Every composite is classified inside the complex outlines. For each complex and month,
`data/processed/pond_metrics_monthly.csv` records:

- **Brine area.** Pixels where forest model's brine probability of at least 0.5.
- **Late-stage brine area.** Brine pixels split by k-means on color. Greener and yellower group is late-stage.
  This is bc the brine gains this color as it progresses through evaporation.
- **footprint.** Area that held brine in TTM. Data begins December 2016.

### 3.5 Cleaning

- **Bad months.** Month is flagged as bad and removed from data if <90% of pond area valid, or rain flag is up. 
  - Footprint and 3-month mean still use certain bad months.
- **Rain.**
  - Reference zone of crust far from ponds is checked for flooding.
  - A second check flags months when same crust's median MNDWI is >6 st. dev. above
    normal. 
- **Seasonality.** Brine area has seasonal trends, about 10% below trend in January and 8% above in August (Figure 12). Tests use YOY growth to
  counteract this.
- **Exports.** Export series is 3-month rolling sum of lithium carbonate equivalent (LCE). This is calculated as carbonate plus 0.880
  × hydroxide monohydrate. Rolling sum smooths lumpy shipments.

![Figure 12. Seasonal cycle of total brine area, relative to a centred 12-month mean.](figures/fig12_seasonality.png)

*Figure 12. Seasonal cycle of total brine area, relative to a centred 12-month mean.*

### 3.6 Landsat cross-check

Landsat 8 and 9 give a second, independent measurement and extend the record back to April 2013. The cross-check
was not in the pre-registration and is exploratory.

- **Imagery.** Used Level-2 surface reflectance from Planetary Computer. Of 412 dates over 164
  months, 395 were used. 
- **Processing.** Reflectance is resampled and screened for cloud in the same manner as
  Sentinel-2.
- **Harmonisation.** Shown in (`results/landsat_harmonisation.json`).
- **Classification.** The Sentinel-2 random forest is used with no changes. Still score above .95, though data changes are largely sensor    
  dependent, not out of sample. 
- **Bad months.** Same protocol as Sentinel.
- **Agreement** (Figure 14).
  - For 113 overlap months, monthly brine area correlates 0.94 and year-over-year growth 0.92
  - Landsat averages about 9% more brine: 44.1 versus 40.3 km² average. Since tests use growth rates, constant changes shouldn't affect data.

![Figure 14. Total brine area from Landsat 8/9 and Sentinel-2, and their year-over-year growth in the same months.](figures/fig14_landsat_vs_s2.png)

*Figure 14. Total brine area from Landsat 8/9 and Sentinel-2, and their year-over-year growth in the same months.*


## 4. Results

### 4.1 Pond behavior from 2016–2026

![Figure 3. Monthly brine area and pond footprint for all three complexes (top), and brine area by complex (bottom).](figures/fig03_brine_area.png)

*Figure 3. Monthly brine area and pond footprint for all three complexes (top), and brine area by complex (bottom).*

| Year | Brine, all ponds (km²) | SQM (km²) | Albemarle (km²) | Footprint, Dec (Nov for 2026) (km²) | Exports, carbonate + hydroxide (kt LCE) | Exports with HS 283329 counted by weight (kt LCE) |
|---|---|---|---|---|---|---|
| 2016 | 44.8 | 41.0 | 3.8 | 69.5 | 70.1 | 70.2 |
| 2017 | 44.3 | 37.9 | 6.4 | 73.8 | 70.7 | 72.0 |
| 2018 | 38.3 | 30.6 | 7.8 | 72.5 | 76.8 | 77.9 |
| 2019 | 39.6 | 30.6 | 9.0 | 72.7 | 89.9 | 90.0 |
| 2020 | 42.8 | 33.4 | 9.4 | 73.0 | 105.9 | 106.1 |
| 2021 | 39.7 | 30.3 | 9.4 | 74.9 | 144.0 | 144.2 |
| 2022 | 39.8 | 30.8 | 9.0 | 74.9 | 212.0 | 220.9 |
| 2023 | 43.2 | 33.7 | 9.6 | 76.0 | 208.8 | 234.5 |
| 2024 | 37.4 | 28.0 | 9.4 | 74.8 | 252.3 | 299.7 |
| 2025 | 36.6 | 27.7 | 8.9 | 73.1 | 244.9 | 302.6 |
| 2026 (Jan–Nov) | 37.4 | 28.4 | 8.9 | 72.2 | — | — |

Brine area is annual mean of kept months.

**Albemarle's complex grew in two fast bursts.**

- First use pond area rose from 7.6 km² in January 2016 to 17.3 km² in November 2026 (Figure 11).
  About 4 km² from February–November 2017 and September–December 2018. 1.9 km² from 2016 and 3.0 km² after 2018.
- Makes sense with 2016 permit allowing Albemarle to increase brine pumping from 142 L/s to 442 L/s from October 2016 and
  expand to 1,043 ha of ponds.
- Brine area went from 3.8 km² in 2016 to around 9 km² from 2019 onward.

**SQM's brine area fell by a third.**

- From 41.0 km² in 2016 to 27.7 km² in 2025.
- Most from SQM North. Brine area dropped from 16.3 km² in July 2018 to 5.9 km² in November 2018.
- SQM's potash sales fell from 1,344 kt (2017) to 328 kt (2025), but its Chilean lithium sales increased from 50 kt to 233 kt.

**National exports grew by a factor of 3.5x.** Carbonate and hydroxide went from 70 kt LCE in 2016 to 245 kt in 2025.

**A sulphate stream appeared starting in 2022.**

- Exports under the line that holds lithium sulphate were less than 2 kt in early 2021. They rose year by year:
  13 kt (2022), 38 kt (2023), 70 kt (2024), 86 kt (2025) and 130 kt in the first nine months of 2026.
- SQM's technical releases describe lithium sulphate stream refined in China, leading me to believe that is what this stream mainly is.
- In 2023 one ton on this line cost around the same per unit of lithium
  as carbonate. In 2024 it fetched $0.86 per kg of product (about $1.27 per kg of LCE) against
  $9.95/kg for carbonate, and in 2025 $2.48 per kg of product (about $3.70 per kg of LCE) against $8.73/kg.
- The export series leaves this out because it also has other sulphates (see Section 6). The
  table's last column counts every ton as lithium sulphate (0.672 t LCE per tonne), so it serves as an upper bound.
  Converting the line by value gives 259 kt LCE in 2024 and 269 kt in 2025.

![Figure 13. Albemarle South in August 2016 and August 2026.](figures/fig13_before_after.png)

*Figure 13. Albemarle South in August 2016 and August 2026.*

### 4.2 Validation against exports

![Figure 4. Annual exports, brine area and footprint, indexed to 2016.](figures/fig04_exports_vs_ponds.png)

*Figure 4. Annual exports, brine area and footprint, indexed to 2016.*

| Test | Lag (months) | Slope | HAC t | N | Placebo p for that choice of lag |
|---|---|---|---|---|---|
| **Primary.** Export growth on brine-area growth, best fit over lags 0–24 | 17 | 0.461 | 4.16 | 94 | 0.011 (0 of 90 shifts do as well) |
| Primary, best lag inside SQM's published 13–16 months | 16 | 0.461 | 3.01 | 95 | 0.044 (3 of 90) |
| Primary, best lag inside Albemarle's published 18–24 months | 18 | 0.416 | 3.46 | 93 | 0.077 (6 of 90) |
| Secondary 1. Late-stage brine area, best fit over lags 0–24 | 4 | −0.246 | −1.85 | 107 | 0.813 (73 of 90) |
| Secondary 1, best lag inside SQM's 13–16 months | 16 | 0.239 | 1.82 | 95 | 0.330 (29 of 90) |
| Secondary 1, best lag inside Albemarle's 18–24 months | 18 | 0.229 | 1.79 | 93 | 0.385 (34 of 90) |

- **How the placebo works.** Placebo repeats lag on every circular shift and counts
  the shifts where the best |t| is at least as large.
- **Total brine area.** It passes at the best fitting lag, 17 months. 
- **Each company's ponds at its own timing (exploratory).** SQM's ponds give t = 2.88 at 16 months. Albemarle's ponds show no useful
  information: the best fit lag, 19 months, has negative slope (t = −1.29, p = 0.758).

![Figure 5. Export growth against brine-area growth shifted by the best lag (17 months).](figures/fig05_growth_overlay.png)

*Figure 5. Export growth against brine-area growth shifted by the best lag (17 months).*

### 4.3 The 17-month lag, with exploratory checks

![Figure 6. HAC t-statistic of the export-on-brine slope at each lag from 0 to 24 months.](figures/fig06_lag_profile.png)

*Figure 6. HAC t-statistic of the export-on-brine slope at each lag from 0 to 24 months.*

We show the full lag profile in all cases.

Best lag fit is 17 months, which is within SQM's time estimate but not Albemarle's.

![Figure 7. The largest |t| over all 25 lags for each of the 90 circular shifts, against the observed peak.](figures/fig07_lag_peak_placebo.png)

*Figure 7. The largest |t| over all 25 lags for each of the 90 circular shifts, against the observed peak.*

| Variant, at lag 17 | HAC t | Where that variant's own profile peaks |
|---|---|---|
| Primary series | 4.16 | 17 |
| Probability-weighted brine area | 3.67 | 17 |
| 3-month mean of brine area | 3.67 | 16 (t = 5.16) |
| Bad months kept | 4.13 | 17 |
| Wet-crust month removed | 4.86 | 17 |
| SQM ponds only | 4.61 | 17 |
| Carbonate exports only | 4.24 | — |
| Exports including HS 283329, counted by weight | 5.14 | 18 (t = 5.21; beaten by 2 of 90 shifts, p = 0.033) |
| Exports including HS 283329, counted by value | 3.20 | 17 (t = 3.20; beaten by 2 of 90 shifts, p = 0.033) |
| MNDWI-threshold brine area | 1.23 | 13 (t = 2.46) |
| Albemarle ponds only | −0.26 | 3 (t = −2.87) |
| Landsat brine area, same export months as Sentinel-2 | 3.93 | 17 |
| Landsat brine area, every export month it covers | 1.46 | 16 (t = 2.23) |

**Why the lag is plausible.**

- SQM says brine takes "about 13 to 16 months" from pumping to evaporate into lithium chloride. Albemarle states "18 to
  24 months" (see [ATTRIBUTION.md](data/geometry/ATTRIBUTION.md)).
- With trucking and shipping times, 17 months fits SQM, but not Albemarle.

**Why it is not a finding.**

- Lag was chosen after looking at the data.
- **It depends on 2017–2021.**
  - When lag is chosen on 2017–2021, the scan picks 17 (t = 7.12).
  - On 2022–2026, the slope is positive (b = 0.315, t = 1.34, N = 57). But over half of the shifted series are better.
  - Counting HS 283329 raises t to 2.53, but over 20 shifts still beat it. 
  - The scan on 2022–2026 picks lag 4 (t = −2.72). This fails in 2017–2021 (t = −0.51).
- **High variability on year.** Dropping 2021 tanks full-sample t from 4.16 to 2.28.
- **It depends on the brine definition.** The MNDWI-threshold definition of brine area peaks at 13 months, and at 17 it
  gives t = 1.23.

Landsat lags give similar results.
![Figure 15. Lag profiles with the Landsat series, on the Sentinel-2 export months and on every month Landsat covers.](figures/fig15_landsat_lag_profile.png)

*Figure 15. Lag profiles with the Landsat series, on the Sentinel-2 export months and on every month Landsat covers.*

- Landsat gives b = 0.462 and t = 3.93 at lag 17, against b = 0.461 and t = 4.16 for Sentinel-2.
- But including 9 bad months that Sentinel data excludes drops t to less than 1.5.


### 4.4 Company volumes

![Figure 8. HAC t-statistic of company volume growth on pond growth at each lag from 0 to 8 quarters, with the company's published residence time shaded.](figures/fig08_operator_tests.png)

*Figure 8. HAC t-statistic of company volume growth on pond growth at each lag from 0 to 8 quarters, with the company's published residence time shaded.*



| Test | Lag (quarters) | Slope | HAC t | N | Placebo p for that choice of lag | Year whose removal hurts most |
|---|---|---|---|---|---|---|
| SQM ponds → SQM Chilean lithium sales, best fit | 3 | 1.045 | 3.23 | 33 | 0 of 30 shifts do as well; p = 0.032 | 2020, t falls to 1.66 |
| SQM ponds → SQM Chilean lithium sales, SQM's timing | 5 | 1.015 | 2.54 | 32 | 0 of 30; p = 0.032 | 2021, t falls to 1.48 |
| Albemarle ponds → Albemarle volume change, best fit | 0 | 0.550 | 2.64 | 23 | 20 of 30; p = 0.677 | 2023, t falls to 0.30 |
| Albemarle ponds → Albemarle volume change, Albemarle's timing | 6 (best of 6–8) | −0.978 | −2.27 | 23 | 11 of 30; p = 0.387 | 2024, t moves to −1.54 |
| SQM ponds → SQM potash sales (confound check), best fit | 5 | 2.290 | 3.63 | 32 | 30 of 30; p = 1.000 | 2021, t falls to 2.82 |
| SQM ponds → SQM potash sales (confound check), SQM's timing | 5 | 2.290 | 3.63 | 32 | 10 of 30; p = 0.355 | 2021, t falls to 2.82 |

**SQM lithium.** The SQM result is the strongest company-level correlation.

- The best fit, three quarters, is shorter than SQM's 13–16 months of residence time. At five quarters,
  fit is weaker, but no shift beats it either (p = 0.032).

**SQM potash.** The potash slope looks strong, but ten shifted series match it at five quarters, and all
30 do if we allow freedom of lag. 

**Albemarle.** Albemarle's figure is percentage change in volume for entire lithium business. This includes a sizeable portion outside Chile,  so a null result is unsurprising. 


### 4.5 Capacity check: footprint jumps against announcements

The pre-registration asks if jumps in footprint line up with expansion news. 
A month contains a jump in footprint when area is >0.5 km² larger
than three months earlier.

**On the registered footprint.**

- **Albemarle South: nine jump months,** March–June 2017, September and November 2018, and February–April 2019. This 
  follows the 2016 approval to expand to 1,043 ha of ponds and the increase in brine pumping beginning in October
  2016. The footprint grew from 10.8 km² in December 2016 to a maximum of 16.3 km².
- **SQM Central: March–April 2017.** This expansion is actually just a high-rainfall period.
- **SQM North: August 2025 and April–May 2026.** These are small recoveries within a greater trend of shrinking footprint.
- **Bad months.** Footprint keeps valid pixels of three bad months (November 2017–January 2018). Leaving them out lowers footprint
  by up to 0.8 km² and adds more false jumps.

**First-use area to reduce false flags.** A pixel counts from first month it holds brine or pond salt. Rain and refilled ponds
don't create jumps. 

- **Albemarle South: fourteen jump months,** February–November 2017 and September–December 2018.
- **SQM North and SQM Central: no jumps.** No jumps recorded, steady trends. 

The only clear expansion is Albemarle in 2017–2019 (2017–2018 on first-use). This matches the issuance of permits for expansion. 

![Figure 11. Pond area used for the first time (first-use area), by complex.](figures/fig11_commissioning.png)

*Figure 11. Pond area used for the first time (first-use area), by complex.*

### 4.6 Prices

![Figure 9. Lithium prices, and the registered Hypothesis A (3 months) and Hypothesis B (12 months) regressions.](figures/fig09_price_tests.png)

*Figure 9. Lithium prices, and the registered Hypothesis A (3 months) and Hypothesis B (12 months) regressions.*

The registered price is the central bank's month-end lithium carbonate price. 

**Hypothesis A: supply surprises lead prices.**

The surprise is the residual of an AR(2) model of brine-area growth. Larger surprise should equal more supply and cause
low prices.

| Horizon | Slope | HAC t | p | N | Placebo p (registered 1,000 draws / exact) |
|---|---|---|---|---|---|
| 1 month | −0.220 | −1.76 | 0.078 | 98 | 0.091 / 0.106 |
| 3 months | −0.672 | −2.22 | 0.027 | 96 | 0.019 / 0.035 |
| 6 months | −1.114 | −2.07 | 0.039 | 93 | 0.021 / 0.035 |

I do not count these results as predictive:

1. **A real-time version fails.** The registered surprise uses a model fitted on the entire sample, which a person
   in 2018 doesn't have access to. Fitting on past data only, the t statistics drop significantly to around -1.
2. **It depends on 2019.** Dropping 2019 gives approx. −0.9 at every horizon.
3. **Other checks.** With the export unit value as price, t is about 0. 

**Hypothesis B: prices lead pond activity.**

| Horizon | Slope | HAC t | p | N | Placebo p, price series shifted (registered / exact) | Placebo p, brine series shifted (exact, exploratory) |
|---|---|---|---|---|---|---|
| 6 months | 0.082 | 2.54 | 0.011 | 95 | 0.073 / 0.089 | 0.021 |
| 12 months | 0.086 | 3.18 | 0.001 | 89 | 0.078 / 0.101 | 0.110 |

- A 10% rise in price over six months correlates with about 0.8% more brine area a year later.
- **Which series the placebo shifts.** The regressor is price change, and the code shifts the price series. 
- The 12-month result survives the Holm correction on its HAC p-value (0.031) but not the placebo.
- It is consistent with producers filling ponds after the 2021–2022 price spike, but evidence is weak.

### 4.7 Stocks around earnings

![Figure 10. Earnings-window abnormal returns against the satellite signal, and the forward test.](figures/fig10_event_study.png)

*Figure 10. Earnings-window abnormal returns against the satellite signal, and the forward test.*

We regress three-day cumulative abnormal return (CAR) on the two company's satellite signal. The market model uses SPY
and LIT over days −250 to −30. 


| Test | CAR per 1 SD of signal | t (HC1) | N | Bootstrap 95% CI | Permutation placebo p |
|---|---|---|---|---|---|
| Satellite signal at the published residence times | +0.63 pp | 0.91 | 62 | −0.62 to +2.33 pp | 0.381 |
| Signal plus already-published export growth | +0.59 pp | 0.86 | 62 | −0.68 to +2.21 pp | 0.400 |
| Forward: signal from two quarters earlier | −0.44 pp | −0.82 | 66 | −1.63 to +0.70 pp\* | 0.478\* |
| Forward: signal from three quarters earlier | −0.32 pp | −0.53 | 66 | −1.62 to +0.86 pp\* | 0.612\* |
| Forward: signal from four quarters earlier | +0.14 pp | 0.22 | 66 | −1.11 to +1.58 pp | 0.845 |



**Size of the noise.** Over the 62 releases, the mean absolute CAR is 4.1% (SD 6.3%). The
confidence interval rules out effects outside roughly −0.6 to +2.3 pp per standard deviation of the signal.

**Robustness.** Nothing changes with SQM alone (t = 0.30), Albemarle alone (t = 1.29), day-0 returns (t = 0.60), or the leads that 
fit company volumes. Published export growth doesn't explain CARs either (t = 0.64, N = 70).

### 4.8 All main tests

| Test | Estimate | t | HAC or HC1 p | Placebo p, registered | Placebo p, exact | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| Primary: brine → exports, best fit (lag 17) | 0.461 | 4.16 | <0.001 | — | 0.011 | 0.219 | Passes placebo; fails Holm |
| Primary: brine → exports, SQM's timing (lag 16) | 0.461 | 3.01 | 0.003 | — | 0.044 | 0.615 | Passes placebo; fails Holm |
| Primary: brine → exports, Albemarle's timing (lag 18) | 0.416 | 3.46 | 0.001 | — | 0.077 | 1.000 | Fails placebo |
| S1: late-stage brine → exports, best fit (lag 4) | −0.246 | −1.85 | 0.064 | — | 0.813 | 1.000 | Fails |
| S1: late-stage brine → exports, SQM's timing (lag 16) | 0.239 | 1.82 | 0.069 | — | 0.330 | 1.000 | Fails |
| S1: late-stage brine → exports, Albemarle's timing (lag 18) | 0.229 | 1.79 | 0.074 | — | 0.385 | 1.000 | Fails |
| S2: SQM ponds → SQM lithium, best fit (3 quarters) | 1.045 | 3.23 | 0.001 | — | 0.032 | 0.516 | Passes placebo; fails Holm; fragile |
| S2: SQM ponds → SQM lithium, SQM's timing (5 quarters) | 1.015 | 2.54 | 0.011 | — | 0.032 | 0.219 | Passes HAC test and placebo; fails Holm; fragile |
| S2: Albemarle ponds → Albemarle volume, best fit (same quarter) | 0.550 | 2.64 | 0.008 | — | 0.677 | 1.000 | Fails placebo |
| S2: Albemarle ponds → Albemarle volume, Albemarle's timing (6 quarters) | −0.978 | −2.27 | 0.023 | — | 0.387 | 1.000 | Fails placebo |
| S3: SQM ponds → SQM potash, best fit (5 quarters) | 2.290 | 3.63 | <0.001 | — | 1.000 | 1.000 | Fails placebo |
| S3: SQM ponds → SQM potash, SQM's timing (5 quarters) | 2.290 | 3.63 | <0.001 | — | 0.355 | 0.006 | Passes HAC test and Holm; fails placebo |
| S5: Hypothesis A, 1 month | −0.220 | −1.76 | 0.078 | 0.091 | 0.106 | 1.000 | Fails |
| S5: Hypothesis A, 3 months | −0.672 | −2.22 | 0.027 | 0.019 | 0.035 | 0.454 | Passes registered checks; fails Holm and real-time check |
| S5: Hypothesis A, 6 months | −1.114 | −2.07 | 0.039 | 0.021 | 0.035 | 0.580 | Passes registered checks; fails Holm and real-time check |
| S6: Hypothesis B, 6 months | 0.082 | 2.54 | 0.011 | 0.073 | 0.089 | 0.219 | Fails placebo as run (passes if the brine series is shifted); fails Holm and month dummies |
| S6: Hypothesis B, 12 months | 0.086 | 3.18 | 0.001 | 0.078 | 0.101 | 0.031 | Fails placebo |
| S7: event study at the published timings | 0.0063 | 0.91 | 0.363 | 0.381 | — | 1.000 | Fails |
| S7: event study with export control | 0.0059 | 0.86 | 0.390 | 0.400 | — | 1.000 | Fails |
| S8: forward, 2 quarters | −0.0044 | −0.82 | 0.414 | 0.478 | — | 1.000 | Fails |
| S8: forward, 3 quarters | −0.0032 | −0.53 | 0.595 | 0.612 | — | 1.000 | Fails |
| S8: forward, 4 quarters | 0.0014 | 0.22 | 0.827 | 0.845 | — | 1.000 | Fails |


- **Source.** Every data point is from `results/analysis_results.json`. `results/summary.md` lists this table 

## 5. What it means

**Brine area doesn't measure how much lithium is produced from ponds.** 

- **Richer brine and less pumping.** SQM states they are lowering brine extraction and prioritizing high-lithium brine.
  Its environmental plan lowers pumping to 822 L/s by 2028–2030.
- **Better recovery.** Albemarle's Yield Improvement Project plans to raise lithium recovery from 43% to 60%.
- **Less potash, more lithium.** From 2017 to 2025, SQM potash sales plummeted 76% while Chilean lithium sales grew
  4.7 times. More of the brine may have contributed to lithium. This is my own interpretation, and company filings don't 
  state this explicitly. 
- **Capacity outside the salar.** Conversion capacity grew at Salar del Carmen and La
  Negra.

**What info we can still glean:**

- **The 17-month lag.** Within the Sentinel-2 sample, pond growth carries some information about export growth
  17 months later. Landsat corroborates this finding. 
  - The relationship is clearest 2017–2021, when Albemarle expanded pumping and ponds while SQM extracted less brine.
    From 2022, growth was from yield, making the link more noisy and unreliable.
  
- **SQM's quarterly sales.** YOY change in SQM's area line up with YOY changes in 
  lithium sales three to five quarters later. This finding does rely on one year, though.

**For markets, no useful data on its own.** The pond signal has no usable information for lithium prices. Around
earnings our data has no detectable effect on stocks. The confidence intervals are large, so a small effect is plausible, and 
62 data points is too few.

## 6. Limitations

- **Area is not equal to volume.** Satellites show where brine is, not depth or concentration. 
- **Late stage is a hypothesis.** There is no hard data on what colors constitute a pool ready for processing.
- **The export series leaves out lithium sulphate.** 
  - HS 283329 ("other sulphates") was left out because it is not only lithium. It grew 10x in 4 yrs and is likely mostly lithium.
  - The series likely underestimates export growth after 2022, depending on line conversion.
- **Exports are not production.** Inventory, shipping lumpiness, and Chinese refining all affect export data. 
- **Export data are revised.** Comtrade has latest revised figures, not first release for investors. 
- **Rain events are probably under-detected.**
  - The crust flood flag didn't fire, and the wet-crust flag only flagged one month.
  - The January 2019 storm is the only one both companies stated changed operations, but the crust 
    index is unaffected.
  - Monthly medians hide day-long floods.
- **Albemarle volumes include Australia and other mines**
- **Mapped pond area exceeds reported area.** Reported figures may be narrow or out of date (look at
    [ATTRIBUTION.md](data/geometry/ATTRIBUTION.md)).
- **The 17-month result was chosen.** I chose the lag after checking with the data based on strongest link.
- **Power is limited.** There are 94 monthly observations, 23–33 quarters, and 62–66 events.



## 7. Possible extensions

- **Measure depth** ICESat-2 laser altimetry could measure brine levels. 
- **Measure concentration directly.** Certain dats could let us find whether pond colour tracks
  lithium concentration.
- **Use pumping data.** Technical reports and required environmental records give brine pumping rates to find total brine in pools. 
- **Use first-release export data.** Real-time versions from Chilean customs would make market tests time-realistic
- **Apply it elsewhere.** This test could be applied to sites across Chile, Argentina, and China to find better predictors.

## 8. Running code

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python -m src.run_all
```

Overwrites `data/raw/prices_daily.csv`, `earnings_events.csv` and
  `osm_pond_features.json`. 
  
`run_all` rebuilds the class maps (`src.metrics --overwrite`) 

`python -m src.run_all --from analysis` reruns tests from stored metrics.

Earth engine version was unused, but the code is in the repo.

## 9. Repository layout

```
src/
  config.py            configuration details
  stac_pipeline.py     Sentinel-2 data from planetary computer
  geometry.py          pond cells and data
  attribution.py       OSM checks
  labels.py            labels
  classify.py          MNDWI threshold and random forest model
  metrics.py           pond metrics by complex
  ground_truth.py      Chile's exports from Comtrade
  prices.py            central bank price, futures, unit values
  market_data.py       stock and market data
  landsat_pipeline.py  Landsat composites, cleaning, checking
  analysis.py          All analysis and tests
  stats_tests.py       Regressions, placebos, etc.
  diagnostics.py       Classifications
  figures.py           README figures
  timelapse.py         Timelapse GIF
  raster_utils.py      Raster helpers
  gee_pipeline.py      Unrun Earth Engine
  run_all.py           execute 
data/
  raw/                 downloaded and hand label inputs
  labels/              label boxes and training data
  geometry/            Outlines and ATTRIBUTION.md
  processed/           Analysis and metrics
docs/PREREGISTRATION.md
results/               test results and tables
figures/               Data representations.
```
