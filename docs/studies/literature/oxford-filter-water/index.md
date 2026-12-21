# Limiting the sulfate in solution brings AIOMFAC closer to measured drying on Abu Dhabi filters

![The Abu Dhabi filters lost 92 µg on drying. The AIOMFAC case with all inferred bisulfate liquid gives 201 µg. Reducing the sulfate in solution and fitting other water uptake gives 92 µg.](../../../images/oxford-filter-water/toc.svg)

How much of the sulfate on an air-sampling filter exchanges water when the laboratory dries out? Oxford and colleagues weighed twelve Abu Dhabi fine-particle filters as relative humidity (RH) rose and fell. On the way down from 45% to 19% RH, the deposits lost 92 µg after correction for evaporation. We used Particula to assign the measured ions to alternative solid and liquid phases, then used the AIOMFAC activity model to calculate how much water each liquid released. At nominal sampled volume, treating all the ammonium bisulfate inferred on eight candidate filters as liquid gave 201 µg of drying. A sodium-bearing acidic solution with neutral sulfates left solid gave 92 µg, including 27 µg fitted to other material. A different crystalline sulfate also came close. The weighing constrains the amount of sulfate that exchanged water, while the identity of the crystal and the composition of the liquid remain open. [Oxford et al. (2026)](https://doi.org/10.5194/amt-19-7933-2026)

## Water contributed to filter mass even at the standard weighing humidity

A microbalance weighs water along with the particles collected on a filter. Oxford and colleagues asked how much of the mass recorded at SPARTAN’s standard weighing humidity of 35% RH was water. In Abu Dhabi, the twelve deposits together weighed 3,399 µg at that humidity. The authors conditioned the filters near 21.5 °C for at least 24 hours at each setting and returned repeatedly to 35% RH to track mass lost to evaporation. [Oxford et al., Figure 1 and Tables 2–3](https://amt.copernicus.org/articles/19/7933/2026/)

Oxford first fitted the measured mass on the rising and falling humidity branches at each of three sites. Of the three models they tested, a two-parameter Wilson water-activity equation generally gave the closest fit. At equilibrium, 35% RH corresponds to a water activity of 0.35. The equation relates that activity to the water fraction in the deposit. The authors chose the parameters that minimized the squared differences between calculated and measured filter mass, then extended each fitted curve to 0% RH to estimate dry mass. [Oxford et al., Equation 3 and Figure 2](https://amt.copernicus.org/articles/19/7933/2026/)

To make the fit usable on other filters, Oxford combined the three sites’ curves with their measured compositions. Fajardo was rich in sodium and chloride, Abu Dhabi in sulfate and ammonium, and Bujumbura in material treated as organic. Using all three mixtures together, the authors estimated a water fraction at each RH for each chemical group. For example, at 35% RH they assigned 3.9% water to the group containing ammonium, nitrate, sulfate and potassium. Multiplying each group’s mass by its water fraction and adding the contributions gave the water correction for a filter. They tested this model on independent filters from Beijing and Halifax. Across 2,442 filters from 24 sites, it gave a mean water content of 2.06% at 35% RH. [Oxford et al., Equation 4, Table 4 and Figure 3](https://amt.copernicus.org/articles/19/7933/2026/)

The “Oxford pooled correction” bar in Figure 1 below shows our reconstruction of that three-site model for Abu Dhabi, one of its calibration sites. It gives 82.1 µg of drying from 45% to 19% RH, against 91.9 µg measured after correcting for evaporation. The fit captures most of the mass change while leaving open which salts released the water. We used AIOMFAC to ask whether the observed drying was consistent with all the inferred bisulfate remaining liquid. [Reconstruction and check against Oxford’s tabulated values](measurement.md)

## A partly solid deposit matches the total loss but still dries too much below 35% RH

We kept the measured humidity and temperature at each weighing and varied which ions could exchange water. Ten archived 24-hour filters match the collection dates. Eight have enough ammonium for a mixture of ammonium sulfate and ammonium bisulfate. Their sampled volumes were set to 7.2 m³ each. The correspondence between these records and the twelve experimental barcodes still needs confirmation. For each candidate filter we prescribed its solid salts, then varied the water in the remaining liquid until AIOMFAC's calculated water activity matched the chamber RH. In the composition comparison we fitted one multiplier for water uptake by the remaining material to six mass offsets from the same humidity cycle. [Ion inventories and composition tests](composition.md)

The sodium-bearing case matches the total because two errors nearly cancel. Read the two bars for each case in Figure 1 together. Subtracting the loss below the 35% reference from the full loss gives the change from 45% down to that reference. The filters lost 50.5 µg over this upper interval, while the model gave 44.4 µg. Below the reference the model released 47.7 µg against 41.4 µg measured. The total alone would miss this shift in where the drying occurs.

![Drying losses from Oxford's filters compared with the published correction and AIOMFAC calculations under different assumptions about the solid and liquid salts.](../../../images/oxford-filter-water/drying.png)

*Figure 1. Positive values indicate mass lost as the chamber dried. In the sodium-bearing case the explicit salts released 65.3 µg from 45% to 19% RH. The other material supplied 26.8 µg after fitting. The balance measured the combined response of all twelve filters.*

| Measurement or calculation | Loss from 45% to 19% RH (µg) | Loss from 35% to 19% RH (µg) |
| --- | ---: | ---: |
| Oxford, raw masses | 96.3 | 44.1 |
| Oxford, refitted evaporation lines | 91.9 | 41.4 |
| Oxford’s three-site Wilson model, reconstructed for Abu Dhabi | 82.1 | 43.9 |
| AIOMFAC, all inferred ammonium bisulfate liquid, neutral ammonium sulfate solid | 200.6 | 104.5 |
| AIOMFAC, sodium-bearing acidic liquid, neutral ammonium and calcium sulfates solid, fitted background | 92.1 | 47.7 |
| AIOMFAC, dry letovicite crystals and remaining bisulfate liquid, zero background response | 96.9 | 50.4 |

The raw 35% comparison uses the last 35% weighing. The drift correction uses the fitted 35% reference at the time of the 19% weighing.

Keeping less sulfate in solution brings both drying steps closer to the measurements. Replacing AIOMFAC's liquid ammonium bisulfate response with a laboratory measurement gives 178 µg over the long step, almost twice the corrected loss. The quantity of salt assigned to liquid matters more here than that difference in liquid thermodynamics. The sodium-bearing case ranked first among fourteen compositions, but the full cycle also admitted dry letovicite, an acidic ammonium sulfate crystal. A test accounting for that search gave p = 0.069 for the improvement over dry letovicite. [Laboratory comparison, model ranking and uncertainty](composition.md)

## The 45% mass gain was larger on drying, with substantial uncertainty

The chamber visited 45% RH twice. A soluble fraction that starts dry can remain solid on the first visit, take up water by the 54% peak, and retain liquid on the return. That history would give a larger mass gain on the falling branch, even at the same RH. The sodium-bearing calculation uses the same phases on both visits. We therefore compared it with a separate mixed-sulfate calculation in which a fraction of the deposit could wet at a prescribed threshold. AIOMFAC calculates the liquid water at 71 humidity and temperature settings on the way up and 74 on the way down. We prescribe when the mixed fraction first wets. [Phase rules and particle-size evidence](phase-history.md)

![AIOMFAC water uptake along wetting and drying paths, compared with Oxford’s discrete mass offsets. The fixed-phase mixture nearly retraces its path. A mixed sulfate fraction that stays solid until 46% or 50% RH takes up less water on the way up than on the way down.](../../../images/oxford-filter-water/humidity-cycle.png)

*Figure 2. Five panels compare the same filter measurements with alternative sulfate phases. The all-bisulfate-liquid panel uses a wider mass scale. Triangles with whiskers show mass offsets and one estimated standard error relative to each branch’s 35% reference. In those five panels, solid teal follows wetting and dashed rust follows drying in steps of at most 0.5 percentage points RH. Gaps mark the prescribed phase changes. The last panel compares two wetting predictions at 48% RH. The filled dots are calculated values between Oxford’s weighings.*

| Gain at 45% above the same branch's 35% reference | Rising (µg) | Falling (µg) |
| --- | ---: | ---: |
| Oxford, refitted evaporation lines | 40.4 | 50.5 |
| AIOMFAC, fixed partly solid sodium-bearing composition | 44.3 | 44.4 |
| AIOMFAC, mixed fraction allowed to wet at 42% RH | 49.1 | 49.2 |
| AIOMFAC, same fraction allowed to wet at 46% RH | 37.5 | 49.2 |

The later threshold produces the observed ordering. Its physical support depends on particle size. In 100–300 nm laboratory mixtures, water uptake began near 37% or between 41% and 45% RH, depending on the ammonium content. Some 20 nm particles wetted later. Oxford's inlet selected fine particles with a 2.5 µm aerodynamic cut, but the sulfate mass in each size range is unknown. The 46% case was explored after seeing the rising branch. The observed 10 µg gap gave an adjusted p = 0.19, and the simulation had only 26% power to detect a gap that size. The filters permit delayed wetting on the rise without establishing that it occurred. [Rosenoern et al.](https://doi.org/10.1021/jp0771825) · [Mifflin et al.](https://doi.org/10.1039/B910432A) · [Wetting and drying tests](phase-history.md)

A weighing at 48% RH on the way up would separate two histories that give the same mass at both 45% and 54%. With wetting prescribed at 46%, the model predicts a gain of 64.7 µg above the rising 35% reference. With wetting delayed to 50%, it predicts 51.5 µg. On the way down both give 64.7 µg because the switching fraction has already wetted. The 13.2 µg separation is a prediction for a new weighing. [Humidity history and the proposed 48% test](phase-history.md)

## Two individual filters could distinguish a mineral-rich liquid from dry letovicite

The aggregate loses nearly the same water under both explanations. Their predictions for individual filters diverge. If AEAZ-0249 and AEAZ-0253 were in the experiment, the sodium-bearing calculation predicts that the modeled salts on 0253 lose 3.8 µg less than on 0249 during drying from 45% to 19% RH. Dry letovicite predicts 38.8 µg more. Matching the original barcodes, sampled volumes and individual weighings would make this a test. A large positive difference after accounting for other material would favor dry letovicite. A small or negative difference would favor the mineral-bearing alternatives. Distinguishing sodium from ammonium in the remaining acidic liquid would require independent chemical or phase measurements. [Predicted filter losses and required precision](composition.md#individual-filter-losses-separate-the-two-phase-families)

## Reproduce the comparison

To recalculate the two drying steps, download the source bundle for [the AIOMFAC calculation](aiomfac_drying.py), extract it, and run `python example.py` with the Particula AIOMFAC companion installed. The script uses the derived inventories for the eight candidate filters and reports the salt and fitted background contributions separately. Run `python example.py --cycle-output humidity-cycle.csv --rh-step 0.5` to recompute the wetting and drying paths. The calculation includes the original humidity settings and the phase boundaries explicitly, and interpolates chamber temperature between weighings. [Model inputs and provenance (ZIP)](../../../../website/public/study-data/oxford-filter-water/aiomfac-inputs.zip)

To redraw Figures 1 and 2, extract the source bundle for [the figure script](filter_water.py) and run `python example.py --output-dir figures`. The data archive includes the plotted values, coordinates and extraction procedure for Oxford’s figure panels. [Figure data and digitized measurements (ZIP)](../../../../website/public/study-data/oxford-filter-water/filter-water-data.zip)
