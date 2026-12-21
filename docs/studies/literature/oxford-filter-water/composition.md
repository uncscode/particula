# The mass loss constrains how much sulfate was liquid

Assigning every measured ammonium ion to sulfate gives a simple starting inventory. It also puts too much acidic salt in solution if all the inferred ammonium bisulfate exchanges water. Allowing solid salts and other measured cations restores agreement for several compositions. The fourteen-case comparison asks which assignments the full humidity cycle can distinguish. [Oxford et al.](https://doi.org/10.5194/amt-19-7933-2026) · [SPARTAN Abu Dhabi chemical-speciation data](https://spartan-cloud.s3.amazonaws.com/GroupBySite/AEAZ/FilterBased_ChemSpecPM25_AEAZ.csv)

## Eight chemically admissible filters give 733 µg of ammonium bisulfate under an ammonium-only allocation

The SPARTAN Abu Dhabi site team collected these filters and the Washington University central laboratory analyzed them. We used version 3.1.4 of the filter-based chemical-speciation product (4 December 2026), selecting ion chromatography on front PTFE filters and the matching X-ray elemental assays. [SPARTAN data citation and policy](https://www.spartan-network.org/data) · [Sampling method](https://doi.org/10.5194/amt-8-505-2015) · [Composition method](https://doi.org/10.5194/acp-16-9629-2016)

Ten public PTFE records cover 24-hour samples within the experimental dates. For a mixture of NH₄HSO₄ and (NH₄)₂SO₄, the molar ratio of ammonium to sulfate must lie between 1 and 2, inclusive. Eight records met that constraint. The other two contained less than one ammonium ion per sulfate. At the nominal flow of 5 L/min, each filter sampled 5 × 60 × 24 = 7,200 L, or 7.2 m³. The original logs would establish the actual volumes and which filters belonged to the experimental twelve.

To check the inferred mass, open `drying-inputs.json` in the [model inputs (ZIP)](../../../../website/public/study-data/oxford-filter-water/aiomfac-inputs.zip). Under `filters`, sum `ammonium_only_bisulfate_ug` once per record. The eight entries give 733 µg of dry NH₄HSO₄. For example, AEAZ-0242 contributes 50.49 µg. Under `ammonium_only_units_umol`, the `NH4HSO4` field gives the same inventory as 0.4386 µmol. The sampled volume is already included in both values.

Regional microscopy gives a reason to test mineral phases. In 0.05–0.3 and 0.3–2 µm UAE plume fractions, sulfate-rich particles commonly contained sodium, calcium and magnesium. In the Abu Dhabi calculation we allowed measured sodium, potassium, magnesium and calcium to balance sulfate after reserving charge for nitrate and chloride. We capped these cations at independent X-ray elemental measurements and treated elemental chlorine as chloride. The model conserves each assigned ion within its filter. With the reported concentrations and caps, sufficient mineral charge is available to reduce the ammonium bisulfate required across all ten records to 263 µg. Nine of the ten calcium measurements and all ten nitrate measurements fell below detection limits, so allocations close to those limits carry appreciable uncertainty. [Semeniuk et al., Figures 4 and 6](https://doi.org/10.1002/2014JD022279) · [SPARTAN archive](https://spartan-cloud.s3.amazonaws.com/GroupBySite/AEAZ/FilterBased_ChemSpecPM25_AEAZ.csv)

## Liquid thermodynamics alone accounts for little of the excess drying

At 25 °C we compared AIOMFAC with Tang and Munkelwitz's liquid-solution data at the 45.1% and 19.4% RH endpoints. Inverting the published liquid activities gave 0.242 µg water loss per µg dry ammonium bisulfate, against 0.268 from AIOMFAC. For sodium bisulfate the corresponding values were 0.265 and 0.257. Applying the laboratory ammonium bisulfate law to the nominal eight-filter inventory still gives 178 µg of loss, compared with 92 µg across the twelve deposits. These liquid data constrain the response per unit dissolved salt. They leave the amount of dissolved material to be determined. [Tang and Munkelwitz, Tables 1–2](https://doi.org/10.1029/94JD01345)

The comparison is sensitive to how much salt was present during weighing. For example, opposing assay shifts of −7.26% sulfate and +7.26% ammonium bring the ammonium-only calculation with the laboratory activity law down to the upper graphical reading of 104.5 µg. Alternatively, if neutral ammonium sulfate converted into bisulfate by losing ammonia after the last weighing, about 45 µg of NH₃ loss would be required to meet that reading. These are changes required by specified scenarios. Chemical extraction took place after the humidity cycle, and the record gives no direct measurement of such conversion. [Chemical analysis sequence](https://amt.copernicus.org/articles/19/7933/2026/)

## The sodium-bearing case fits best when other material also exchanges water

For each prescribed phase composition, AIOMFAC gave equilibrium water in each liquid at the observed chamber temperature and RH. We subtracted explicitly assigned ion masses from the pooled chemical categories before calculating the remaining water. We fitted the fraction of that remaining Wilson response, bounded between zero and one, to six measured offsets. In the sodium-bearing case up to 1.00 µmol of acidic sulfate was assigned to the available sodium. More neutral ammonium sulfate stayed solid. The liquid contains dissociated ions. Its water response depends on the amounts left in solution and the amounts assigned to crystals.

| Prescribed composition | Fitted share of remaining Wilson response | 45% to 19% loss (µg) | 35% reference to 19% loss (µg) |
| --- | ---: | ---: | ---: |
| Both ammonium salts liquid | 0% | 322.0 | 170.3 |
| All inferred ammonium bisulfate liquid, neutral salt solid | 0% | 200.6 | 104.5 |
| Sodium-bearing acidic liquid, calcium sulfate and neutral ammonium sulfate solid, nitrate/chloride in a separate liquid | 97% | 92.1 | 47.7 |
| Ammonium-rich acidic liquid with mineral sulfates, same solids and separate nitrate/chloride liquid | 64% | 93.5 | 48.8 |
| Maximum dry letovicite from the two ammonium salts, excess acid liquid | 0% | 96.9 | 50.4 |
| Maximum mineral neutralization plus maximum dry letovicite | 100% | 52.6 | 28.3 |
| Oxford, refitted evaporation lines | — | 91.9 | 41.4 |

The reported 97% multiplier applies to unassigned material only. Of the 92.1 µg long-step loss, the explicit salts supply 65.3 µg and the fitted background supplies 26.8 µg. The nearby ammonium-rich mineral case fits almost as well with a smaller background. At the opposite extreme, combining maximum mineral neutralization with conversion of all residual acid into dry letovicite leaves too little material exchanging water.

Group-level scatter about the separate evaporation lines was 2.91 µg, estimated from five rising and six falling reference groups (seven residual degrees of freedom, 95% interval 1.92–5.92 µg). We propagated the shared reference uncertainty into each fit. Across fourteen compositions, the adjusted p-value bound for all inferred bisulfate remaining liquid was at most 0.0000012. Dissolving both ammonium salts or crystallizing the maximum letovicite after mineral neutralization also failed at a 5% familywise threshold. These tests assume nominal loading, independent Gaussian errors across weighing groups and linear drift on each branch. Their errors describe the aggregate weighings. They omit systematic uncertainty in chemical assays, membership and deposition history.

Dry letovicite was harder to distinguish from the best fit. We simulated data under dry letovicite, searched over all fourteen compositions again, and refitted each background. The largest p-value for the observed improvement was 0.069 across 257 possible generating background values, or an upper bound of 0.082 after allowing for grid spacing and Monte Carlo error. If the sodium-bearing composition generated the measurement and the remaining material followed the full Wilson response, 35% of 50,000 simulated cycles rejected dry letovicite. At half the background response, that power rose to 99.9%. Independent constraints on water from other material would make the phase comparison more informative.

## Individual filter losses separate the two phase families

The largest separation among 28 candidate pairs occurs for AEAZ-0249 and AEAZ-0253. The predicted salt losses below use the same 45% to 19% descending step. The last column is the loss on 0253 minus the loss on 0249.

| Calculation | AEAZ-0249 (µg) | AEAZ-0253 (µg) | Difference (µg) |
| --- | ---: | ---: | ---: |
| Sodium-bearing acidic liquid | 16.47 | 12.70 | −3.77 |
| Alternative ammonium-rich mineral liquid | 17.83 | 15.40 | −2.43 |
| Dry letovicite with residual bisulfate liquid | 0.48 | 39.32 | +38.84 |

The archived individual weighings could test the predicted ordering once the barcodes and sampled volumes are confirmed. Chemical extraction consumed the original deposits, so a new humidity cycle would require fresh filters with matched compositions. We simulated four independent sets with a 5 µg standard deviation per filter weighing and a persistent error of up to ±10 µg in each model's predicted difference. Each set contained both filters at both endpoints. At the closest allowed predictions, the test used 24,000 independent trials per model and correctly singled out the sodium-bearing or dry-letovicite case in 98.1% and 97.9%, respectively. The ±10 µg allowance would need independent support, including constraints on water from other constituents. Even with zero systematic error, the same four-set design separated the two mineral liquids in only 1.74% of trials. Distinguishing those would require different evidence, such as chemical and phase measurements during controlled humidity cycling.

## Computational conditions

The scientific calculations used Particula revision `59e6d08c4056ad5bfbdb6677230d79e67ad21bef` and the Particula AIOMFAC 3.15 CPU implementation. Mineral allocations covered 1,344 filter–humidity conditions and a further 192 conditions tested crystal and sodium-bearing partitions. All fourteen curves used for the comparison had complete results. Seventy-six exploratory single-liquid conditions lacked a verified solution and were excluded from cycle totals. The largest retained water-activity residual in the mineral calculations was 3.9 × 10⁻¹². Warp 1.11.1 on an NVIDIA GeForce RTX 5060 evaluated the composition-comparison measurement ensembles, with sampled profiles checked against CPU double precision. Each simulated cycle represents a draw from the stated measurement model. [Composition tests, power and per-filter predictions (ZIP)](../../../../website/public/study-data/oxford-filter-water/comparison-tables.zip) · [Figure data and digitized measurements](../../../../website/public/study-data/oxford-filter-water/filter-water-data.zip) · [Main study and runnable example](index.md)
