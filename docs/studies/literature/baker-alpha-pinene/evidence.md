# What changes the interpretation of Baker’s chamber measurements?

Baker and colleagues measured both organic aerosol yield and the gas products formed as α-pinene reacted. A calibration from separate NO and HO₂ additions underestimated particle mass in all three mixtures. We tested how much of that shortfall could come from the yield denominator, chemistry shared by the mixtures, and changes in particle uptake. The three mixed particle measurements came from one experimental series. Formula-resolved measurements of gas loss after adding seed are available at two of the three NO settings. [Baker et al., Figs. 4–9](https://doi.org/10.5194/acp-26-17669-2026) · [Methods and calculation files](methods.md)

## The denominator changes which regime produced more aerosol

Middle NO yielded less aerosol per unit of total α-pinene consumed than high HO₂, yet it produced more particle mass at the same rate of α-pinene oxidation by OH. Middle NO gave a 6.4% yield against 8.7% at high HO₂. Scaling the measured organic mass to a common OH turnover put middle NO 13–17% above the two high-HO₂ repeats. Even choosing opposite extremes of Baker’s wall corrections left middle NO 5–9% above them. The measurements answer different questions because ozone also consumed α-pinene and the chamber precursor loss used for yield includes that consumption. [Baker et al., Tables S8, S17 and S20](https://acp.copernicus.org/articles/26/17669/2026/acp-26-17669-2026-supplement.pdf)

The ozone contribution would have to be large to explain the central yield contrast by itself. Ozone accounted for an estimated 6% of seeded precursor turnover at middle NO and 13–14% at high HO₂. With those shares and identical OH-channel yields across the two regimes, the common ozone-channel yield would need to be 35%. Requiring the OH-channel yield to rise with even the smallest gas-class increase raises the threshold to 37%, or 20–50% using the individual high-HO₂ repeats. Shilling et al. measured 11–12% in dark ozonolysis at similar organic loadings. Applying 11% here would leave at least 29% less OH-channel yield per unit of gas signal at middle NO. Shilling’s OH-scavenged chamber and wall corrections limit how directly its yields transfer. [Shilling et al., Table 1](https://doi.org/10.5194/acp-8-2073-2008)

## The gas calibration worked better within one experiment than across experiments

We first checked the separate high-NO run against the gas calibration in Table 2 of the [main study](index.md). Its predicted mass was within 0.06 µg/m³ of the measurement. Every mixed measurement exceeded its prediction by more than ten times that amount.

For the reverse test, we fitted the three weights using only the base, high-HO₂ and first mixed particle measurements from experiment 4. The other two mixtures in that experiment were within 0.05 µg/m³ of their predictions. Applied to experiment 3, the same weights overpredicted the separate middle- and high-NO masses by 0.82 and 1.05 µg/m³, respectively. The mixed windows show how well a calibration carries between conditions within one series. We would need repeat series to measure how much that relationship varies between experiments.

## Window uncertainty determines how often the dip appears

A dip as deep as the one in Table 3 of the [main study](index.md) was uncommon when each window mean was precise to within a few percent. It became much easier to reproduce as the assumed uncertainty grew. The relevant uncertainty is how much the normalized measurements can vary between windows of experiment 4. A common calibration factor cancels when we divide one window’s mass by another.

Baker reported outlet organic masses of 1.9, 1.9 and 2.0 µg/m³ as NO increased. OH turnover peaked in the intermediate-high window. After scaling to common OH turnover, that window fell 0.143 µg/m³ below the lower endpoint, a 7.0% drop. Allowing both inputs to vary by half the last reported digit could bring the intermediate and high values nearly together, but could not make all three equal. [Baker et al., Tables S8 and S10](https://acp.copernicus.org/articles/26/17669/2026/acp-26-17669-2026-supplement.pdf)

We asked how often the intermediate-high value would fall at least that far below both neighbors in relative terms. The first comparison assumes equal normalized mass across the three mixtures. The second starts from the gradual decline predicted by the reaction model without fitting any mixed mass. Neither assumes a dip. Across all 27 combinations of reaction-rate multipliers tested earlier, the model also gave no local minimum.

**Table S1:** *Percentage of 500,000 simulated three-window series with a dip at least as deep as observed. Each row assumes a different relative standard deviation for each normalized window mean. Errors are independent across windows here.*

| Assumed uncertainty | Flat response | Reaction model |
| ---: | ---: | ---: |
| 2% | 0.05% | 0.10% |
| 3% | 1.0% | 1.4% |
| 5% | 5.9% | 6.9% |
| 10% | 15.9% | 17.0% |

These frequencies describe what each model can produce under assumed errors. They cannot tell us the probability that the observed dip was caused by noise. We chose the contrast after seeing the data. Counting a peak of the same relative size as equally interesting raises the flat-response frequency from 5.9% to 11.8% at 5% uncertainty.

The way errors move together also matters. At 5% uncertainty, correlating neighboring log errors by +0.5 reduced the flat-response frequency to 1.2%. Correlation of −0.5 raised it to 12.3%. Baker’s published window means do not give us those correlations. Paired mass and OH-turnover records within each steady period would help estimate them. Independent repeats of the three settings would show whether the dip recurs.

For a future test, we would specify the dip in advance and require the intermediate mean to fall below each endpoint in a one-sided test. If the true ratios matched the observed ones and independent uncertainty were known to be 5%, seven complete series would give about 83% power. At 3% uncertainty, three series would give about 89% power. These planning estimates assume no persistent bias specific to a setting. [Simulation assumptions and replay](methods.md#monte-carlo-test-of-the-intermediate-dip)

## Reaction rates describe the mixture level more readily than its chemistry

An interpolation in total peroxy-radical reaction frequency predicted the six reported yields with a root-mean-square error of 0.74 percentage points when each regime’s yield was omitted in turn. A fit to three gas classes gave 1.85 points in the same comparison. Varying each of the three reaction-channel rates by factors of 0.7, 1 or 1.3 across the regimes moved the rate-based error to 0.52–1.88 points. The nominal advantage depends on which regimes are nearest in reaction frequency. [Baker et al., Fig. 9 and rate sensitivity](https://doi.org/10.5194/acp-26-17669-2026)

Near-constant mixed particle mass also limits how much a good fit tells us about pathways. A model giving NO and HO₂ termination a shared particle-mass coefficient predicted the three mixed masses with a root-mean-square error of 0.069 µg/m³, without fitting a mixed mass. Simply averaging the separate high-NO and high-HO₂ masses gave 0.107 µg/m³. An alternative route requires NO first and HO₂ later. At fixed combined NO and HO₂ frequency, increasing HO₂’s share from 18% to 50% increased this route’s modeled mass contribution by 0.42–0.58 µg/m³ across similarly fitting parameters. In the actual mixtures the combined frequency fell from 0.179 to 0.088 s⁻¹ over almost the same shift in shares. The predicted change then spanned −0.08 to +0.18 µg/m³. The chamber data leave the direction open. [Reaction partners and product measurements](https://doi.org/10.5194/acp-26-17669-2026)

The two reaction models made similar predictions for directly formed gases. In the fixed-rate sweep, the fraction of precursor radicals ending as direct hydroperoxides rose from 18% to 49%, and the direct nitrate fraction fell from 24% to 15%. The successive NO-then-HO₂ route added only 1.1 to 1.9 products per 100 precursor radicals at the two endpoints. The first panel below shows how reinstating Baker’s estimated radical concentrations changes the trend. The other panels show that direct reactions dominate production and that both models overestimate the measured share of the C₁₀H₁₈O𝓏 family.

![The modeled successive pathway peaks at different HO₂ shares under fixed and chamber rates. Both models overpredict the measured C₁₀H₁₈O𝓏 signal fraction in the mixtures.](../../../images/baker-alpha-pinene/ho2-sweep.svg)

**Figure S1:** *The left panel compares the modeled NO-then-HO₂ contribution at fixed reaction frequency with predictions using Baker’s seeded chamber rates. The center panel counts products per 100 primary radicals. On the right, both models reproduce the NO-only calibration point and overestimate the C₁₀H₁₈O𝓏 share of the measured gas signal in every mixture.*

Automatic differentiation helped test whether the gas data can distinguish nitrate formation from the detector response. In the reduced observation model the signals depend on the nitrate branch fraction multiplied by relative nitrate sensitivity, and on the remaining fraction multiplied by its visibility. Different values of the three parameters gave identical predictions. A bulk particle fit or a smaller optimization error therefore cannot identify the nitrate branch. For example, nitrate branches of 23% and 36% gave the same signals when the relative nitrate detection efficiency and the visible fraction of other products varied. A separate pinonaldehyde route with common product capture predicted just 1.60 and 1.48 µg/m³ in the last two mixtures, compared with 1.90 and 2.04 measured. [Calculation files](methods.md)

## The increase in seed area was too small to explain the high-NO mass difference

The particle surface available for uptake increased between the separate and mixed high-NO runs. Even if uptake increased in direct proportion to that surface, the largest predicted mixed/separate mass ratio for the three gas classes was 0.95. The measured ratio was 1.21. Sulfate nearly doubled, from 7.1 to 13.7 µg/m³. A common sulfate dependence strong enough to explain this pair also predicted at least 25% more normalized organic mass in the higher-sulfate high-HO₂ repeat, where the measured mass was 3% lower. A model with separate sulfate responses for different product classes fit all nine masses within 12.6%. An interleaved repeat at matched sulfate and surface area would distinguish a chemical-regime effect from a difference between chamber series.

The molecular measurements show how a broad class can hide a compositional change. Near 70% estimated NO participation, the H17/H15 nitrate-family signal ratio was similar in the separate and mixed settings (0.56 and 0.54). The H34/H30 dimer-family ratio increased from 0.48 to 0.72 while total accretion-product signal fell to 27% of its separate-run value. A single mass coefficient for all accretion products discards that change. [Baker et al., Fig. S12](https://acp.copernicus.org/articles/26/17669/2026/acp-26-17669-2026-supplement.pdf#page=17)

## Gas-family measurements limit how much mass the two candidate products could supply

C₁₀H₁₈O₇ and C₁₀H₁₈O₈ draw on the same proposed pathway supply. We gave the pair access to all of it, assumed equal detector response per molecule, allocated production in proportion to family signal, and counted fractional gas loss after seeding as capture. Here we let the production split vary by mixture, relaxing the common split in Table 5 of the [main study](index.md). Even with that freedom, the largest joint contribution falls short at middle and high NO. Compare each maximum with the mass missing from the original gas estimate in the same row. All masses use the same OH turnover. [Baker gas-signal archive](https://doi.org/10.26165/JUELICH-DATA/7ZLI6P) · [Thesis, Figs. 49–50](https://juser.fz-juelich.de/record/1030131/files/E%2BU%20639%20Baker%2CYare.pdf#page=104)

| NO setting with high HO₂ | Largest joint O₇ + O₈ mass (µg/m³) | Mass shortfall (µg/m³) |
|---|---:|---:|
| Middle | 0.48 | 0.64 |
| Intermediate-high | 1.07 | 0.68 |
| High | 0.61 | 0.78 |

The intermediate-high NO ceiling is looser because that run lacks a formula-specific seed response and a mean oxygen count for the family. A single allocation of O₇ and O₈ across all three mixtures could cover at most 71% of the shortfall in every run at once. A different estimate, scaling the inferred C₁₀H₁₈O𝑧 gas signal to cover the entire middle-NO shortfall, supplied only 0.23 of the 0.78 µg/m³ needed at high NO. This estimate assumes the two assigned nitrate families keep a fixed share of all organic-nitrate signal. Absolute gas concentrations and particle speciation would test both assumptions. [Baker et al., Figs. 3–5](https://doi.org/10.5194/acp-26-17669-2026)

The particle-mass trade-off is sharpest at the two endpoints. The plotted boundaries show how assigning additional mass to one formula reduces the supply available to the other. Moving the reported mean oxygen count and seed response to favorable error endpoints raises the joint maxima to 0.54 µg/m³ at middle NO and 0.70 µg/m³ at high NO. Both remain below their respective shortfalls. These are sensitivity cases. The source budget and the signal-to-molecule conversion introduce further uncertainty.

![Feasible O₇ and O₈ particle masses in the three mixed regimes, conditional on the common source and uptake-only interpretation.](../../../images/baker-alpha-pinene/joint-region.svg)

**Figure S2:** *Shading shows the combinations of O₇ and O₈ particle mass allowed by the assumed source and gas measurements. The dashed line marks the combinations that would fill the mass shortfall. Only the intermediate-high NO window permits an intersection, and it has the weakest measurement constraints.*

## A known source would distinguish extra O₇ production from weaker uptake

Seeding left far more O₇ in the gas at middle NO than predicted from the high-NO uptake calibration. The O₇ seeded-to-unseeded signal ratio rose from 0.32 ± 0.05 at high NO to 0.81 ± 0.12 at middle NO. O₈ changed little, from 0.20 ± 0.05 to 0.23 ± 0.04. Applying the high-NO uptake calibration at the middle-NO seed surface area gave 0.37 for O₇ and 0.24 for O₈.

The O₅ and O₆ ratios at middle NO were 1.89 and 1.24, respectively. Fitting a 2.10-fold increase in net gas supply to the neighboring O₅ and O₆ signals and extending it to O₇ gave 0.77 for O₇ and 0.23 for O₈. Extending the same increase to O₈ gave 0.49. We chose the grouping after inspecting the measurements. The middle-NO formula assignments rely on the order in which Baker’s figure plots the peaks, checked against the formula-labeled high-NO data. [Baker thesis, Fig. 49](https://juser.fz-juelich.de/record/1030131/files/E%2BU%20639%20Baker%2CYare.pdf#page=104)

Several mechanisms could produce that O₇ response. A 30% increase in HO₂ alone, with the parent radical source fixed, gave only 0.42. Hydrolysis of C₁₀H₁₇NO₉ could release O₇, although more of the candidate nitrate also remained in the gas at middle NO (0.64 ± 0.12) than at high NO (0.51 ± 0.10). Another fit held O₇ production fixed and raised its effective saturation concentration 8.2-fold. A trace, labeled O₇ isomer supplied at a known rate would distinguish these fits. Its predicted seeded-to-unseeded gas ratio is 0.37 for extra native supply, 0.81 for weaker uptake, and 0.62 in a mixed case with 30% extra supply. Labeled O₈ stays at 0.23–0.24. These predictions assume the chosen tracer represents the native isomer’s exchange with particles and walls. [Baker thesis, discussion of heterogeneous chemistry](https://doi.org/10.34734/FZJ-2024-05237)

The neighboring O₆ signal also tests a specific chemical interpretation. If the C₁₀H₁₇O₇ radical gives O₆ after reacting with an organic peroxy radical and O₇ after reacting with HO₂, matching O₆ requires 1.88–2.17 times as much parent radical production. For unchanged HO₂ or a 30% increase, respectively, the resulting O₇ gas ratios are 0.71 and 0.92. Both fall within the reported O₇ error range. These calculations leave the radical identity and isomer mix open. Allowing a new source also relaxes the unchanged-production assumption behind the particle-mass ceilings above.

## Volatility distribution and sampling time change the dilution result

A single chamber yield cannot fix the distribution of material between volatile and persistent products. We matched both central yields, began each aerosol at 2 µg/m³ of organics including 25% inert background, and diluted gas and particles together. Retention measures how much newly formed particle mass survives evaporation after accounting for physical dilution. At fourfold dilution the high-HO₂ reference retained 37% at equilibrium. Middle NO retained 13% with one effective volatility and 93% with two volatility bins. Changing only the modeled condensable supply while keeping volatility common gave equal retention. Across the nominal parameter grid the one-bin middle-NO contrast was always negative. Including yield sensitivity allowed it to become positive by as much as 15 percentage points. [Calculation design](methods.md)

A second dilution and a time series would constrain different parts of that uncertainty. A two-bin spectrum tuned to equal the reference at fourfold dilution gave a middle-NO minus high-HO₂ mass difference of −0.119 µg/m³ at twofold dilution and +0.024 µg/m³ at tenfold. Even at fixed fourfold dilution, slowing gas exchange tenfold raised the high-HO₂ retention after five minutes from 38% to 80%. Independent evaporation measurements by Li et al. show why humidity belongs in the comparison. After five hours, 80 nm particles retained about 0.81–0.83 of their volume under dry conditions and 0.53–0.55 at 80% relative humidity. At the same humidity, the low- and high-NOₓ values differed by at most 0.02. Their strong vapor sink and their volume observable differ from our closed dilution and particle-mass calculation. [Li et al., Fig. 1](https://doi.org/10.5194/acp-23-203-2023)
