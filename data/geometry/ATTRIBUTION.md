# Which company operates each pond complex

The pond outlines in `pond_complexes.geojson` come only from imagery, check `src/geometry.py`. I accessed company filing through SEC EDGAR.
The OpenStreetMap verification can be reproduced with
`python -m src.attribution --offline`.

| Complex | Operator, 2016 to 2025 | Operator from 27 Dec 2025 | Confidence | Mapped pond area | Company-reported pond area |
|---|---|---|---|---|---|
| `SQM_North` | SQM (SQM Salar S.A., renamed SQM Salar SpA in 2024) | Nova Andino Litio SpA ("Novandino"), the SQM–Codelco joint company; SQM runs operations until 2030 | High | 26.97 km² | 32.27 km² for both SQM complexes ("approximately 3,227 ha") |
| `SQM_Central` | SQM | Nova Andino Litio SpA | High | 30.73 km² | (included above) |
| `ALB_South` | Albemarle (Albemarle Ltda., formerly Rockwood Litio) | Albemarle | High | 14.96 km² | 10.43 km² ("10.43 km2 (1,043 ha) of solar ponds") |

## 1. OpenStreetMap operator tags (reproducible)

`src/attribution.py` downloads every OSM node with an operator tag, every way classified into salt, evaporation pond, or industrial site, and every named node. 

The raw reply is
`data/raw/osm_pond_features.json` (retrieved 15 Dec 2026), the per-feature table is
`results/osm_features_by_complex.csv`, and the summary is `results/osm_attribution.json`.

| Pond features | Tagged Albemarle | Tagged SQM | No operator tag |
|---|---|---|---|
| inside `ALB_South` | 89 | 0 | 24 |
| inside `SQM_Central` | 0 | 9 | 192 |
| inside `SQM_North` | 0 | 0 | 151 |
| outside all three | 0 | 0 | 5 |


- "Planta Salar Atacama Albemarle" (way 865802731, `operator=Albemarle Ltda.`, `resource=lithium`, 40.3 km²) represents 99.5% of `ALB_South`
- "SQM Salar de Atacama" (way 865810492, `operator=SQM S.A.`, `resource=lithium`, 235.8 km²) covers 100% of `SQM_North` and `SQM_Central` 

OSM is mapped by volunteers. It serves only for a second check. I used the company filings for actual classifications.

## 2. Company filings and audits

**Albemarle: the southern complex.**

- Albemarle FY2025 Technical Report Summary for the Salar de Atacama: [10-K Exhibit 96.3](https://www.sec.gov/Archives/edgar/data/915913/000091591326000018/ex963salardeatacama2025t.htm), filed 11 Feb 2026.
  - It places "the Albemarle concessions at the southern end of the Salar de Atacama" (Sec. 3.1).
  - It describes 93 evaporation ponds (Sec. 14.1.1) and says "Expansion to 10.43 km2 (1,043 ha) of solar ponds was
    completed".
- Well CL-1, the starting point in 1975, is at UTM 19S 573,049 E / 7,384,403 N (TRS Table 8-1). That's the same spot as the OSM gate, 1.5 km east of the `ALB_South` outline.
- The TRS states the Albemarle company airstrip "is located at the south end of the Salar facilities".
  It matches Aeródromo El Salar at −23.6489, −68.3054.
- The [IRMA audit of June 2023](https://responsiblemining.net/wp-content/uploads/2023/06/Albemarle-Planta-Salar-de-Atacama-FINAL_English.pdf)
  counted "a total of 75 ponds and 6 concentrators"

**SQM: the two northern complexes.**

- SQM / Novandino FY2025 Technical Report Summary: [6-K Exhibit 96.1](https://www.sec.gov/Archives/edgar/data/909037/000090903726000020/exhibit961-technicalrepo.htm), filed 16 Apr 2026.
  - "Solar evaporation ponds are located in the core of Salar de Atacama" (Sec. 14.1.1.2).
  - SQM operates a northern portion "in the center of the Salar de Atacama" and a southern portion
    "farther south in the core" (Secs. 3.3 and 14.1.1.1).
  - Reported pond area of "approximately 3,227 ha". It's the same number for every SQM TRS from
    2022 to 2026, so the figure probably isn't updated.
- The [IRMA surveillance report of March 2026](https://responsiblemining.net/wp-content/uploads/2026/03/SQM-Atacama-Srv-Audit-Packet-EN.pdf)
  lists halite, sylvinite and lithium pools.


**No third operator.** No other company runs evaporation ponds in the salt flat's main area.

SQM doesn't disclose which ponds are potash and which are lithium. Our analysis treats both SQM complexes under one SQM umbrella. 

## 3. Ownership and contract dates that touch the sample

| Date | Event | Source |
|---|---|---|
| 1993 | Corfo leases the Salar de Atacama concessions to SQM Salar until 31 Dec 2030 | [SQM 20-F 2017](https://www.sec.gov/Archives/edgar/data/909037/000114420418021258/tv491019_20f.htm) |
| Late 2016, effective 1 Jan 2017 | Albemarle–Corfo annex adds 262,132 t of lithium metal equivalent (LME) to the quota, with a production deadline of 1 Jan 2044 | Albemarle TRS and 10-Ks |
| Oct 2016 | Albemarle's permitted brine pumping starts rising from 142 L/s, by 60 L/s a quarter, toward 442 L/s | Albemarle TRS |
| 17 Jan 2018 | Corfo–SQM arbitration settlement adds 349,553 t LME to SQM's quota; the lease still ends in 2030 | SQM 20-F 2017 |
| 2021 and Jul 2024 | Albemarle's early-warning plan cuts pumping to about 425 L/s and then to 369 L/s or less | Albemarle TRS |
| 2024 | SQM Salar S.A. becomes SQM Salar SpA | IRMA 2026 |
| 27 Dec 2025 | SQM Salar SpA merges with Codelco's Minera Tarar SpA and is renamed Nova Andino Litio SpA. Codelco holds 50% plus one share under the 2023 MoU, and SQM controls operations until 2030. IRMA says the change implied no change in operations or staffing. | SQM TRS, [MoU](https://www.sec.gov/Archives/edgar/data/909037/000090903723000076/a6_kxcodelcoxmoux27dec2023.htm) |
| 26 Jan 2026 | The Supreme Court rejects Tianqi's appeal, so the merger completes in full | [SQM 6-K](https://www.sec.gov/Archives/edgar/data/909037/000090903726000010/a6-ksqmxprfullcompletionof.htm) |
| 27 Feb 2026 | SQM's 4Q2025 release renames its Chilean lithium line Nova Andino Litio. That line (then the Lithium Chile Division) has been reported separately from the International Lithium Division (Mt Holland) since the 1Q2025 release of 28 May 2025 | [4Q2025 release](https://www.sec.gov/Archives/edgar/data/909037/000090903726000012/a6-k_4q2025earningsrelease.htm) |

The end of December 2025 through 2026, SQM sites fell under a new operator. 

## 4. How mapped pond area compares with the reported area

Mapped pond area counts 20 m pixels where MNDWI exceeded 0.2 in at least six monthly composites. Mapped pond area is considerably higher than reported.

Part of the gap is walls and barriers. At 20 m, the walls become mixed pixels. One pixel around every pond is
11–17% of cell area. Removing that strip is seen in `ponds.geojson`. Still, that gives us 50.4 km² for SQM
and 12.5 km² for Albemarle. This is 1.56 and 1.20 times reported amounts.

Therefore, either the mask includes wet surfaces not counted as evaporation ponds, or the reported figures are out of date. Which one is the explanation is unclear. 

The tests use growth rates of brine area within the pond outlines, so a constant difference in level doesn't alter data. On the other hand, the pixel mapping should not be read as the company's evaporation pond area.

## 5. Brine residence time (used to read the lag profile)

| Operator | Time from pumping to concentrated brine | Source |
|---|---|---|
| Albemarle | "18 to 24 months" | Albemarle FY2025 TRS |
| SQM / Novandino | "about 13 to 16 months" | [SQM lithium brochure 2021](https://sqmlitio.com/wp-content/uploads/2021/05/SQM-Sustainable-Lithium-English-20210504.pdf); IRMA 2026 |
| Salar de Atacama in general | "about 12–18 months" | [Torres et al., Metals 2024, 14(10):1095](https://www.mdpi.com/2075-4701/14/10/1095) |


These times are used to create our lag profiles, which are still tested against other lag settings and put through placebo testing.