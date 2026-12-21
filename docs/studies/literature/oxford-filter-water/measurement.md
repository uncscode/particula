# Oxford's pooled correction recovers most of the Abu Dhabi drying

Water retained by a filter at 35% relative humidity (RH) contributes to its reported fine-particle mass. Oxford and colleagues weighed the same deposits repeatedly as RH changed. That directly measures a mass difference. Estimating how much water remains even at 35% requires extending the water response to a dry reference. The two quantities can be checked separately. [Oxford et al., Figures 1–2 and Equation 4](https://amt.copernicus.org/articles/19/7933/2026/)

## Correcting for evaporation reduces the measured 45% to 19% loss by about 4 µg

Oxford's twelve Abu Dhabi filters were collected between 20 March and 21 July 2024. At each humidity setting, eight subgroups each contained five weighings per filter, following at least 24 h of conditioning. Oxford's Figure 1 plots the aggregate mass for each subgroup against time. Throughout the experiment, reference weighings at 35% RH tracked nonwater mass loss. Oxford fitted a separate evaporation line on the rising and falling branches. [Oxford et al., §2.4 and Tables 2–3](https://doi.org/10.5194/amt-19-7933-2026) · [Supplement, §§S3 and S8](https://amt.copernicus.org/articles/19/7933/2026/amt-19-7933-2026-supplement.pdf)

| Reading of the falling branch | 45% to 19% loss (µg) | Final 35% to 19% loss or offset (µg) |
| --- | ---: | ---: |
| Central raw groups | 96.33 | 44.08 |
| Departures from Oxford's drawn evaporation line | 92.15 | 41.51 |
| Departures from our refitted evaporation line | 91.88 | 41.36 |

The reference mass fell during the long step, so attributing the entire loss to water would overstate drying. To check the correction, open the [digitized measurements (ZIP)](../../../../website/public/study-data/oxford-filter-water/filter-water-data.zip) and use these two files under `digitization/`. Subtract the low point from the high point in each case.

1. In `figure1-groups.csv`, choose groups 10 and 17 on the descending branch. Group 17 has a 20% setpoint and a measured mean of 19.442% RH. The two `mass_ug` values give 3421.2245 − 3324.8980 = 96.33 µg after rounding.
2. In `reference-processing.csv`, choose the `falling` rows for steps `45` and `low`. The signed offsets in `printed_line_Fig1` give 50.6367 − (−41.5099) = 92.15 µg.
3. For the same rows, `refit_Fig1` gives 50.5167 − (−41.3603) = 91.88 µg. The [main comparison](index.md) rounds this loss to 91.9 µg. The refit removes 4.45 µg from the raw loss.

The final raw loss starts from the last measured 35% group. The corrected low point is the distance below the fitted 35% line at the time of the 19% weighing. These definitions matter because the last 35% group fell about 2 µg above the drawn line. The raw long-step loss spans 86.9–104.5 µg if the full widths of the plotted marks are used. That span describes graphical reading precision. Experimental uncertainty also depends on drift and on covariance between observations that share a reference.

We calibrated the axes of the publisher's Figure 1 image against the printed ticks. Within each visible group of crosses we extracted the median colored-marker position and its full envelope with a one-pixel margin. Marker overlap prevented recovery of the individual subgroup values. We read unobscured red segments to locate the published evaporation lines, then independently refitted lines to the digitized 35% reference groups. Figure 2 gave a further check from the authors' processed, normalized response. Both figures use the same filters. [Figure 1 image](https://amt.copernicus.org/articles/19/7933/2026/amt-19-7933-2026-f01.png) · [Figure 2 image](https://amt.copernicus.org/articles/19/7933/2026/amt-19-7933-2026-f02.png)

## The published composition correction predicts 83 µg of water at 35% RH

Oxford's Table 4 gives the water fraction for high-growth material (sodium and chloride), medium-growth material (ammonium, nitrate, sulfate and potassium) and low-growth organics. We reconstructed the Wilson activity curves from the 35%, 45% and 55% values. At the 40% point withheld from the reconstruction, the high and medium categories gave 20.33% and 4.74% water against the authors' 20.3% and 4.76%. Across the Abu Dhabi deposits, the medium group accounted for 58.5% of the reference mass. The high-growth wedge in Figure 2 was about 1%, and the low-growth wedge was unresolved and set to zero. [Oxford et al., Figure 2, Equation 3 and Table 4](https://doi.org/10.5194/amt-19-7933-2026) · [Supplement, Table S4](https://amt.copernicus.org/articles/19/7933/2026/amt-19-7933-2026-supplement.pdf)

| Estimate of absolute water at 35% RH | Water across twelve deposits (µg) |
| --- | ---: |
| Oxford's ascending mass curve, extrapolated to dry conditions | 76 |
| Reconstructed correction with pooled chemical groups | 83 |
| Oxford's descending mass curve, extrapolated to dry conditions | 95 |

Changing the high-growth wedge from 0.5% to 1.5% gives 80–86 µg at 35% RH. The same reconstructed Wilson curves give 121.7, 83.4 and 39.6 µg at the three descending settings near 45%, 35% and 19% RH. Subtracting the endpoints gives 82.1 µg of drying. The low endpoint requires extrapolating the category coefficients below the lowest tabulated RH. Abu Dhabi helped calibrate the original correction. The paper's independent transfer checks used Beijing and Halifax.

Absolute water can change substantially while the predicted drying stays the same. In a separate calculation we anchored the acidic salt's laboratory drying curve to alternative measured water fractions at 40% RH. That changed total predicted water at 35% from 111 to 139 µg with identical branch differences. An independent absolute-water measurement would complement the mass contrasts in this study. [McInnes et al., Figure 4 and Table 4](https://pmel.noaa.gov/acg/sites/default/files/atoms/files/Mcinnes_AE_1996.pdf#page=8) · [Main comparison](index.md)

[Wilson reconstruction, absolute-water checks and digitized laboratory comparison (ZIP)](../../../../website/public/study-data/oxford-filter-water/comparison-tables.zip)
