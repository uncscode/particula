# Gas signals calibrated on separate NO and HO₂ additions underestimated α-pinene aerosol mass in all three mixtures

![Across three NO and HO₂ mixtures at common OH turnover, measured organic aerosol mass averaged 2.0 µg/m³. Gas signals predicted 1.3 µg/m³ and the reaction model predicted 2.0 µg/m³.](../../../images/baker-alpha-pinene/toc.svg)

[Baker et al.](https://doi.org/10.5194/acp-26-17669-2026) found that aerosol yield from α-pinene generally fell as organic peroxy radicals reacted faster. Could gas signals from separate additions of nitric oxide (NO) and hydroperoxyl radicals (HO₂) predict particle mass when both were added together? At a common rate of α-pinene oxidation by hydroxyl radicals (OH), the gas calibration underestimated mass by about a third in all three mixtures. A model based on the radicals’ reaction partners came much closer to the measured average. Measurement variability could explain the small dip at intermediate-high NO. The aerosol composition remains uncertain because fresh vapor production can mask particle uptake.

## Baker’s aerosol yield fell by about half as radical reactions accelerated

When α-pinene, a vapor emitted by vegetation, oxidizes in air, it forms organic peroxy radicals. Their reaction partners influence which products stay in the gas and which add mass to particles. Baker et al. varied NO and HO₂ in a continuously fed chamber and measured highly oxygenated fragments, monomers and larger accretion products in the gas before adding seed particles. [Baker’s Figures 5 and 9](https://doi.org/10.26165/JUELICH-DATA/7ZLI6P)

We left out each condition in turn and predicted its aerosol yield from the others. At Baker’s published rates, the total frequency of peroxy-radical reactions predicted yield more closely overall than the three gas signals did. Varying the rates within Baker’s sensitivity range could reverse that advantage. [Yield predictions and sensitivity](evidence.md)

Which addition produced more aerosol depends on how we compare the runs. High HO₂ gave the higher yield per mass of α-pinene consumed, including consumption by ozone. Middle NO gave more particle mass at the outlet when we scaled both runs to the same rate of α-pinene consumption by OH. All three gas signals were stronger at middle NO, so they followed the ranking in the last column of Table 1.

**Table 1:** *Wall-corrected yield and outlet mass for separate additions. Only outlet mass is scaled to a common OH turnover of 4.8 × 10⁷ molecules cm⁻³ s⁻¹. The high-HO₂ yield is a mean. The two outlet concentrations are individual repeats.*

| Separate addition | Wall-corrected yield | Normalized mass (µg/m³) |
| --- | ---: | ---: |
| Middle NO | 6.4% | **2.50** |
| High HO₂ | **8.7%** | 2.13 and 2.21 |

Baker normalized the gas signals measured before seeding to OH turnover. We use the same basis for the particle mass measured with seed in the comparisons that follow. [Normalization and source tables](methods.md)

## The gas calibration worked at high NO alone but fell short in every mixture

We fitted a nonnegative weight for each gas class using the mean base-case mass, the mean mass at high HO₂ alone and the mass at middle NO alone. Those weights closely predicted the separate high-NO measurement. Applied to the mixtures, they underestimated particle mass at every NO setting.

The three mixed measurements in Table 2 came from different periods of experiment 4. None entered the fit. The gas signals are averages for each condition, with the high-NO mixture pooled across two experiments.

**Table 2:** *Organic aerosol mass at high HO₂ and common OH turnover (µg/m³). The shortfall is measured mass minus the gas estimate.*

| NO setting | Measured | Gas estimate | Shortfall |
| --- | ---: | ---: | ---: |
| Middle | 2.07 | 1.43 | **0.64** |
| Intermediate-high | 1.90 | 1.22 | **0.68** |
| High | 2.04 | 1.26 | **0.78** |

Including the middle-NO mixture in the calibration largely closed the gap for the other two mixtures. In Figure 1, compare the gas estimates (squares) with the measurements (circles) at intermediate-high and high NO across panels.

The revised weights overpredicted the separate NO runs in experiment 3. The gas calibration held up better within experiment 4 than across experiments. Seed sulfate loading also differed between runs, so the gap could reflect changes in both chemistry and seed conditions. [Transfer and seed checks](evidence.md)

The shaded bands in the left panel ask how much scatter we might see if the reaction model predicted the true mass. The intermediate-high NO measurement falls below the darker band but inside the lighter one. How surprising that point looks depends on the precision of each window mean.

![Measured mass at intermediate-high NO falls outside the reaction model’s simulated 95% range at 2% uncertainty and inside it at 5%. The endpoint measurements lie within both bands. The right panel shows the fits after including one mixture.](../../../images/baker-alpha-pinene/mixed-mass.svg)

**Figure 1:** *Organic aerosol mass at common OH turnover. Shading covers the central 95% of simulated measurements at each NO setting for assumed relative standard deviations of 2% (dark) and 5% (light). The left panel includes individual repeats and the separate high-NO run omitted from Table 2’s fit. Both models on the right use the first mixture for calibration.*

## Reaction partners predicted the overall mass, but the intermediate dip is uncertain

The gas estimates in Table 2 followed the dip and recovery in measured mass but fell too low throughout. Against those same measurements, the reaction model in Table 3 came close at both ends of the NO range, yet predicted a gradual decline between them.

**Table 3:** *Organic aerosol mass in the Table 2 mixtures (µg/m³). The reaction model used only base and separate-addition measurements. A positive error means the model predicted too much mass.*

| NO setting | Measured | Reaction model | Error |
| --- | ---: | ---: | ---: |
| Middle | 2.07 | 2.03 | −0.04 |
| Intermediate-high | 1.90 | 2.00 | **+0.10** |
| High | 2.04 | 1.99 | −0.05 |

We assigned one mass coefficient to the fraction of peroxy radicals reacting with NO or HO₂ and another to the fraction reacting with other organic peroxy radicals. Reactions with NO or HO₂ dominated in every mixture. Their combined share barely changed as one partner replaced the other, so the model had little scope to predict a dip.

Even averaging the separate high-NO and high-HO₂ masses gave a close estimate. Agreement on total mass provides little evidence for any particular pathway. [Comparison with the simple average](evidence.md)

The apparent dip depends on the OH adjustment. Baker measured the same outlet mass at middle and intermediate-high NO. More α-pinene reacted with OH in the latter window, so scaling both to the same turnover lowered its relative mass. In Table 3, the intermediate-high value sits about 7% below the lower of its two neighbors.

Figure 1 shows the range at each setting separately. To test the dip, we counted how often the intermediate value fell at least as far below both neighbors in the same simulated series. With 5% independent uncertainty in each normalized window mean, about 7 in 100 simulated series showed a dip at least this deep. Baker’s tables do not establish that uncertainty for these windows. The gas estimate follows the observed dip, but we cannot tell whether it captured a reproducible chemical response. [Monte Carlo comparison with a flat response and the reaction model](evidence.md#window-uncertainty-determines-how-often-the-dip-appears)

### A larger HO₂ share alone could not predict the pathway’s contribution

One proposed pathway starts with a reaction with NO and ends, after further oxidation, with a reaction with HO₂. Table 4 follows increasing HO₂ share from high NO back toward middle NO, reversing the order in Table 3.

The key difference between columns is how often radicals reacted with either partner. When Particula held that combined frequency fixed, increasing HO₂’s share consistently increased the mass from this pathway. In Baker’s chamber the combined frequency roughly halved over a similar shift in share.

**Table 4:** *Modeled contribution of the NO-then-HO₂ pathway alone. Both columns follow increasing HO₂ share. The chamber calculation uses Baker’s estimated radical concentrations with seed.*

| Quantity | Fixed-rate sweep | Modeled at chamber rates |
| --- | ---: | ---: |
| HO₂ share of NO + HO₂ reactions | 18% → 50% | 18% → 53% |
| Combined frequency (s⁻¹) | 0.165 → 0.165 | 0.179 → 0.088 |
| Pathway mass (µg/m³) | 0.843 → 1.427 | 0.893 → 0.813 |
| Change in pathway mass (µg/m³) | **+0.58** | **−0.08** |

Using chamber rates, the fit shown here gave a peak at intermediate-high NO and a small decline between endpoints. Other fits allowed an increase. The middle-NO mixture helped calibrate the pathway, so its mass cannot independently confirm the mechanism. [Pathway fits and sensitivity](evidence.md)

## With a common production split, O₇ and O₈ still left a gap at middle and high NO

We compared the mass that C₁₀H₁₈O₇ and C₁₀H₁₈O₈ could supply with the original gas estimate’s shortfall in Table 2. Both products draw on the same proposed pathway. Assigning more molecules to one leaves fewer available for the other.

We looked for a single production split that would cover as much of the shortfall as possible in all three mixtures at once. Middle and high NO jointly set the limit. Even the best split left almost a third of the gap unexplained at both settings.

**Table 5:** *Predicted particle mass from O₇ and O₈ compared with the Table 2 shortfall (µg/m³). The common split assigns 8.4% of pathway molecules to O₇ and 66.2% to O₈. Percentages use unrounded masses.*

| NO setting | Shortfall | O₇ + O₈ mass | Share of shortfall |
| --- | ---: | ---: | ---: |
| Middle | 0.64 | 0.45 | **71%** |
| Intermediate-high | 0.68 | Up to 0.79 | Up to 116% |
| High | 0.78 | 0.55 | **71%** |

At intermediate-high NO, the upper limit exceeds the gap because fewer measurements constrain it. We lack the family’s mean oxygen count and each formula’s response to seed, so the calculation allows complete capture. [Bounds with a separate split for each mixture](evidence.md)

At middle and high NO, the measured mean oxygen count limits the split. We assumed equal detector response per molecule and used each formula’s share of the family signal to estimate its share of production.

We also assumed that the drop in gas signal after seeding measures how much material particles captured. If fresh production replaced some of what condensed, the drop would underestimate capture. The neighboring gases offer a way to check that assumption.

## At middle NO, more O₇ stayed in the gas than expected while O₈ behaved as predicted

For each formula, we divided the gas signal with seed by its own signal without seed. We used uptake calibrated at high NO and the measured seed surface area at middle NO to predict those ratios if production stayed constant.

Compare the middle-NO circles in Figure 2 with the dashed prediction. O₈ falls close to the line. For O₇, about four fifths of the gas signal remained, more than twice the predicted fraction. We inferred the middle-NO formulas from marker order in [Baker’s thesis](https://doi.org/10.34734/FZJ-2024-05237) and checked the method against labeled high-NO data.

The O₅ and O₆ signals rose above their unseeded values. We used those increases to estimate the extra gas supply needed if other losses stayed fixed. Extending that increase to O₇ brought the prediction close to the measurement. Extending it to O₈ as well left too much O₈ in the gas. Only O₅ and O₆ set the size of the increase, though we chose the grouping after seeing the data.

Weaker O₇ uptake could also explain the observation. The right panel tests a proposed way to tell the two explanations apart. With a constant feed of labeled O₇, weaker uptake would leave more label in the gas. Extra production of unlabeled O₇ would still allow strong depletion of the label.

![Left, middle-NO gas ratios across oxygen number with three supply scenarios. Right, a simulated constant tracer feed separates the O₇ responses while labeled O₈ varies little.](../../../images/baker-alpha-pinene/product-tracer.svg)

**Figure 2:** *Seeded gas signal divided by unseeded signal. Left, circles show middle NO and squares show high NO, with Baker’s reported uncertainties. The solid and dotted lines differ in whether the extra supply extends to O₈. Right, each simulation matches the native O₇ ratio by varying supply and uptake. Shading shows the measured ratio and its uncertainty. The labeled gases are simulated.*

Labeled O₈ provides a control because its predicted response barely changes across these scenarios. Measuring both labels in the gas and particles while tracking wall losses would test whether uptake changed specifically for O₇. The test depends on choosing labeled isomers that behave like the chamber products. [Precursor, nitrate and tracer tests](evidence.md)

## Chamber yield alone could not predict which aerosol would evaporate more

We returned to the separate additions in Table 1 to ask which aerosol would retain more newly formed particle mass after dilution. In Figure 3, compare each middle-NO curve with the dashed high-HO₂ reference at the same dilution.

Both middle-NO simulations matched the same chamber yield and loading with the same assumed supply of condensable material. Giving all products one effective volatility put retention below the reference. Splitting them into low- and high-volatility groups put it above. Much of the volatile material was already in the gas before dilution, leaving particles enriched in material that resisted evaporation.

![Equilibrium fraction of new particle mass surviving clean-air dilution. Two middle-NO volatility assumptions put the middle-NO aerosol on opposite sides of the high-HO₂ reference.](../../../images/baker-alpha-pinene/dilution.svg)

**Figure 3:** *Simulated fraction of newly formed particle mass retained at equilibrium after correcting for physical dilution. At fourfold dilution (vertical line), the middle-NO aerosol retains 13% with one volatility and 93% with two. The dashed high-HO₂ reference retains 37%.*

Even agreement at one dilution can be misleading. In another simulation, we adjusted the middle-NO volatility distribution to match high-HO₂ retention at fourfold dilution. At twofold dilution the middle-NO aerosol retained less. Measuring both would test whether the aerosols respond differently as the air gets cleaner. [Sensitivity and experiment design](evidence.md)

## The shortfall spans all three mixtures even if the dip is incidental

The gas calibration from separate additions fell short at both ends of the NO range as well as at intermediate-high NO. Explaining the dip alone would leave that broader discrepancy unresolved. Reaction partners gave a closer estimate of total mass, but the O₇ response still allowed either gas replenishment or weaker uptake.

A useful next test would alternate separate and mixed additions at matched seed sulfate loading and surface area. A persistent shortfall would strengthen the case that mixing NO and HO₂ changes which products form or how readily particles take them up. A smaller gap would point to seed conditions as part of the explanation. [Data, methods and replay](methods.md)
