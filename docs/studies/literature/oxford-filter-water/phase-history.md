# Particle size and humidity history constrain which sulfate could have wetted

Oxford's sampler had a 50% aerodynamic cut at 2.5 µm. After collection the microbalance weighed all the particles together on a PTFE filter. Dry mobility diameters and aerosol size-distribution medians from laboratory studies help identify plausible behavior within that size range. Converting that evidence into a fraction of the filter mass would require the sulfate size distribution and its mixing state after deposition. [Oxford et al., §2.1 and Table 2](https://doi.org/10.5194/amt-19-7933-2026)

## A pure sulfate crystal can stay dry all the way to 54% RH

| Material and experimental size | On wetting | On drying |
| --- | --- | --- |
| Pure ammonium sulfate, dry surface-area median diameter 0.65–0.75 µm | Dissolved near 80% RH, above Oxford's peak. | At 294.8 K, crystallization of previously liquid aerosol finished at 32 ± 1% RH. [Onasch et al., Figures 4 and 6](https://doi.org/10.1029/1999JD900384) |
| Pure letovicite, dry median diameter 0.67 µm | Dissolved at 69.3% RH at 25 °C. An initially dry crystal could remain solid throughout Oxford's rise. | This measurement resolves the humidification threshold. [Tang, Figure 4](https://www.osti.gov/servlets/purl/5527062#page=14) |
| Ammonium bisulfate, suspended submicron aerosol | Its high water affinity makes acidic liquid a candidate for persistent water exchange. | Liquid persisted down to 2% RH in a short laboratory cycle. A filter surface and a day of conditioning give more opportunity for crystallization. [Cziczo et al.](https://doi.org/10.1029/97JD01361) |

Mixed salts can take up water sooner than either pure neutral ammonium sulfate or pure letovicite. Rosenoern and colleagues followed 100–300 nm particles by infrared spectroscopy near 293 K. Here the neutralization fraction is moles of ammonium divided by twice the moles of total sulfate. A fraction of 0.65 corresponds to an ammonium-to-sulfate ratio of 1.30. After drying to 3% RH, mixtures at ammonium neutralization fractions of 0.60 and 0.65 first took up water near 37%. At 0.70, uptake began between 41% and 45%. Their residence time was about 210 s. Oxford's first low step was about 20%, followed by at least 24 hours at each setting. The laboratory measurements support a mixed fraction that can wet by 45%, without fixing how much dissolves on a filter. [Rosenoern et al., Figures 1, 3 and 5](https://doi.org/10.1021/jp0771825)

Mifflin and colleagues found wetting thresholds spanning 38–59% among 20 nm particles at a neutralization fraction of 0.65. Some particles can therefore stay dry past 45%. How much of the Abu Dhabi sulfate mass followed that history remains unknown. At larger ambient mobility sizes of 0.10–0.40 µm, Lowenthal and colleagues also observed different responses on humidification and drying, though their humidification reached 85–95% RH. That path could dissolve pure ammonium sulfate before drying. [Mifflin et al.](https://doi.org/10.1039/B910432A) · [Lowenthal et al., Figure 5 and Table 2](https://doi.org/10.1029/2008JD011274)

## Moving one wetting threshold reverses the path through the first 45% weighing

In the mixed-sulfate test we fitted the masses of two responding fractions on the drying branch. Acidic salt in one fraction remained liquid. The other followed a measured brine–crystal solubility boundary on drying and had a prescribed onset on wetting. Other material held its water constant in this comparison. About 9% of the original ammoniated sulfate inventory switched phase in the fit shown here. Allowing the other material to follow Oxford’s water correction raised that share to about 10%. At 42% onset this fraction had already wetted before the rising 45% weighing. At 46% it remained solid there and wetted before the 54% peak. On return through 45%, the fraction retained brine. On further drying the calculation set its water to zero at 39.07% RH, the lower limit of the laboratory solubility boundary interpolated to the chamber temperature. That cutoff is an assumption about the mixed fraction. Oxford’s weighings do not locate its crystallization point. [Laboratory ammonium–sulfate solubilities](https://www.aim.env.uea.ac.uk/aim/accent/h-nh4-so4.htm)

| Mass gain at 45% RH over branch-specific 35% reference | Wetting (µg) | Drying (µg) |
| --- | ---: | ---: |
| Oxford, refitted reference groups | 40.4 | 50.5 |
| Mixed domain first wets at 42%, other water constant | 49.1 | 49.2 |
| Same masses, domain first wets at 46% or 50% | 37.5 | 49.2 |

Both later thresholds give identical values at the sampled humidities. Moreover, fitting the authors' processed Figure 2 ratios reduced the changing fraction below 1%. The 46% case offers an explanation for the gap that prompted it. On a finer humidity grid, the two onsets separate on the way up. An additional weighing at 48% RH on the way down would provide a control because both histories have passed the 54% peak. [Oxford et al., Figures 1–2](https://doi.org/10.5194/amt-19-7933-2026)

| Prescribed first wetting of the mixed fraction | Predicted gain at 48% on wetting (µg) | Predicted gain at 48% on drying (µg) |
| --- | ---: | ---: |
| 46% RH | 64.7 | 64.7 |
| 50% RH | 51.5 | 64.7 |

We evaluated the five phase assignments at 71 humidity–temperature points on wetting and 74 on drying. The refined grid required 2,533 liquid-water equilibrium solves on an AMD Ryzen AI 9 HX 370 CPU. The grid includes each measured humidity and each prescribed phase boundary, with at most 0.5 percentage points RH between neighbors. Within continuous segments the largest difference between a directly solved half-step and a line through the coarser 1-point results was 0.092 µg. All five assignments recovered their original offsets at the eight branch conditions to within 0.000001 µg.

To check the 48% prediction, open `figures/refined-cycle.csv` in the
[figure data](../../../../website/public/study-data/oxford-filter-water/filter-water-data.zip)
or [recompute the paths](aiomfac_drying.py). Select `rh_pct` equal to 48
and compare `offset_ug` for `delayed_46` and `delayed_50` within each
branch. On the way up only the 46% case has wetted. On the way down
both have passed 50% and retained liquid. Pooling the two visits would
halve the predicted difference between cases.

Each gain uses the 35% reference on the same branch. Adding a rising 48% weighing would test the predicted 13.2 µg gap. Repeated cycles with known filter composition and a phase measurement during that hold would help distinguish a change of phase from water taken up by other material.

## This one cycle had little power to resolve a 10 µg branch difference

We compared rising and falling mass gains at 45% and 54%, where realized RH matched to within 0.06 percentage points. Each gain uses its own branch's evaporation line. We retained the covariance from sharing a fitted reference and adjusted for testing both matched humidities. Against the reversible dry-letovicite reference, the 45% rise-minus-fall contrast was −10.12 µg versus −0.10 µg predicted. The simultaneous 95% interval for the excess was −25.34 to +5.29 µg (adjusted p = 0.192). Near 54% the measured difference was −0.30 µg.

Separate 200,000-cycle calibration and test simulations used Gaussian group errors and uncertainty in the variance estimated from the repeated reference groups. The null false-positive rate was 5.00%. At a group standard deviation of 2.91 µg the test had 26% power for a 10 µg difference at 45%, 78% for 20 µg and 93% for 25 µg. Those percentages describe repeated hypothetical cycles under the stated errors. Oxford measured one cycle on the same set of deposits. [Source protocol and drift treatment](measurement.md) · [Measured and modeled paths](index.md)
