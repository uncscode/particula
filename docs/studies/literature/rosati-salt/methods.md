# How particle size and reaction rates constrain salt aging

[Main findings](index.md) · [Chlorine exchange](chlorine.md) · [Reproduce the analysis](replay.md)

## The two instruments sampled the same experiment on different clocks

We reconstructed the growth and activation measurements from published figures. The instruments sampled the same chamber run, but the authors did not publish synchronized time series. This limits how precisely we can pair the two measurements.

The [paper](https://doi.org/10.1038/s41598-021-89346-6), [archived text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8113565/), [supplement](https://www.aces.su.se/aces/wp-content/uploads/2021/04/Rosati-et-al-2021-Supplementary-for-Atmospheric-Ageing-of-Inorganic-Sea-Spray-Aerosol-Implications-for-Hygroscopicity-and-Cloud-Activation-Potential-Nature-Sci-Rep.pdf) and source figures are from Rosati et al. (2021), Scientific Reports 11, 10008, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Evidence | Use and limit |
|---|---|
| Fig. 6a and b, experiment 2 | The 50 nm crosses and manually identified 200 nm plus signs set fresh material volumes and UV-on states. Interpolation across heater intervals only supplies a local unheated comparator. The plotted 50 nm NaCl series ends at 2.88 h. The triangles belong to sea salt. |
| Fig. 3a, experiment 2 | The authors give fresh and aged normalized midpoints of 0.32% and 0.39%. Drying paths differ. No wall-clock pairing of the late growth points with each counter step is possible. The normalized midpoint cannot establish the absolute fraction activated. |
| Fig. S2, 12 April | The dark red legend color (102,0,0) identifies experiment 2. The redder (153,0,0) run falling toward 55% RH is 10 April. Visible pixels from 1.42–3 h in experiment 2 indicate about 94–100%, with small apparent excursions above 100% due to rasterization. We cap at saturation, interpolate between visible pixels and fill the earlier overlap at 100% or 99%. Neither history measures supersaturation. |
| Fig. S2, other dates | [A separate extraction](replay.md) gives 427 visible observations including a cross-check of 29 Fig. 6a points. No repeated symbol is an independent chamber replicate. Runs 6, 9 and 10 reach about 1.55, 1.49 and 1.42 at 50 nm near 3 h. Missing markers preclude the same comparison at 200 nm. |
| Fig. 4 and S7 | Panel 4c is experiment 2. The prominent aged oxygen maps in 4b are experiment 1. The heated grids do not give paired elemental inventories for 50 nm particles. The [microscopy methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC8113565/) explain why carbon and the smallest particles could not be analyzed. |
| Supplement S9–S10 | ADCHAM addresses the size distribution. Its description of runs 7 and 8 conflicts with Table 1. No measured organic vapor dose or contemporaneous condensate blank for run 2 follows from it. The paper documents E-AIM calibration. This reconstruction uses Particula AIOMFAC independently. |

For 200 nm, the image calibration is t = (x − 355.5)/120.4 h and GF = 2 − (y − 798)/733. Three pixels correspond to 0.0041 in GF and 0.025 h. We included the isolated early 200 nm point in the pre-exposure median before −0.4 h. The fresh medians were 1.923 at 50 nm and 1.937 at 200 nm. The control windows cover −0.6 to 0 h and 2.7–3.2 h, except for experiment 2 where the onset window spans −0.11 to 0.16 h to avoid heat. The two reported growth factors at 200 nm differ because they use different late observations.

To recover the [control comparison](index.md#water-uptake-fell-before-the-lamps-came-on), select `nm = 200` and `heat = 0` in `mechanisms/observations.csv` from the [digitizations (ZIP)](../../../../website/public/study-data/rosati-salt/digitizations.zip). The 2.7–3.2 h window includes three points. For the model endpoint we used the last two unheated points at each size and treated them as nominally three hours after lamp onset.

| Use at 200 nm | Times after lamp onset (h) | Mean growth factor | Mean wet diameter (nm) |
| --- | --- | ---: | ---: |
| Compare chamber runs | 2.745, 2.961, 3.036 | 1.7153 | 343.1 |
| Fit the particle model | 2.961, 3.036 | 1.7080 | 341.6 |

The earlier point raises the window mean because growth was still declining. At 50 nm both selections give 1.4184. Testing other late windows at 50 nm changed the inert-coating prediction from 0.553% to 0.560%. Timing uncertainty beyond the plot remains unresolved.

## Selection and mass conservation

We used [Particula AIOMFAC](https://github.com/uncscode/particula/tree/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/packages/particula-aiomfac) for water activity and ion products, including the [bicarbonate extension](https://doi.org/10.5194/acp-22-973-2022). The simulation uses 293.15 K liquid properties and 291 K gas speeds. The starting dry volume available to compact material, V₀, is the volume of anhydrous salt inferred from each early plateau. It occupies 96.3% of the nominal mobility sphere at 50 nm and 93.2% at 200 nm. This empirical conversion includes shape and calibration. It is fixed within size and cannot measure a change of shape.

| Case | Conserved material and response |
|---|---|
| Equilibrium coating | Retain Na and Cl. Inert material of density 1.2 g cm⁻³ adds volume without adding dissolved molecules. Salt solution and coating volumes sum to the wet volume. |
| Delayed coating | Same inventory. Water volume approaches equilibrium exponentially. For q = organic volume / original NaCl volume, the relaxation time in units of one humidifier residence is 2.815 q. The endpoint at 71 nm and 0.390% sets this coefficient. The size-dependent alternative multiplies it by (D/50 nm)², approximating a barrier whose thickness grows with radius. These are hypotheses about kinetics. Neither is a measured permeability. |
| Bicarbonate | For each mole of sodium, retain 1 − q moles of NaCl, make q moles of NaHCO₃, take up q moles of CO₂ and q moles of OH, and release q/2 moles of Cl₂. This balanced net reaction is a generous bookkeeping limit for one route. CO₂ supply is unconstrained. This baseline allows no return. The [coupled gas calculation](chlorine.md) lets HCl return to the particles. |
| Dry packing | For dry product volume fraction x within compact material, compact volume is V₀/(1 + βx). β = 0 is the base case. β = 0.5202 is chosen to reproduce the earlier two-observable fit. No direct porosity measurement exists. |
| Mixtures | Vary replacement from effectively zero to 46%. Solve for sodium at the activation peak and assign remaining dry volume to organic material. Fit the water relaxation time to 71 nm. Retain organic carbon (assumed 60% of organic mass), inorganic carbon, chloride and sodium separately. This family of solutions tests identifiability, without requiring a gas-phase reaction sequence for each mixture. |

The calculation uses densities of 2.165 and 2.2 g cm⁻³ for NaCl and sodium bicarbonate, respectively. The bicarbonate solubility reference is 0.0953 g per gram of water at 20 °C. The [study archive](replay.md) includes the activity solver inputs and the measured NaCl solution density interpolation. At fixed humidity we solved for the wet size at which water activity times the curvature factor equals the relative humidity expressed as a fraction. If the ion product exceeded the bicarbonate solubility limit, we solved for the dissolved amount at saturation and included the residual solid in the wet volume. We rejected solutions supersaturated with respect to halite. Some trial compositions reached this limit during the dip in chamber humidity.

For activation we scanned dilute, fully dissolved states and checked the peak supersaturation and ion products. The organic barrier is assumed to relax by activation. Persistent films would require a time-dependent counter response. [Forestieri et al.](https://acp.copernicus.org/articles/18/10985/2018/) observed kinetic effects for much thicker palmitic-acid coatings. [Chan and Chan](https://acp.copernicus.org/articles/5/2703/2005/) explain why instrument residence time matters. Neither supplies a rate for the inferred 3.4 nm equivalent shell here.

**How sensitive is the inert coating prediction?** We assumed an inert coating with a salt solution core, equilibrium in both instruments and water-like surface tension near activation. The growth-based salt estimate fixes both parts of the dry inventory. We varied the effective dry packing and the late growth measurement. The last row deliberately combines overlapping error allowances.

| Sensitivity at fixed 50 nm dry selection | Predicted activation |
|---|---:|
| Central late pair | 0.560% |
| Packing 0.85–1.00 and growth ±3% | 0.512–0.607% |
| Same with 79–81% instrument RH | 0.502–0.619% |

At the central fit, scaling the curvature term only on the activation branch would require an effective dilute surface tension near 57 mN m⁻¹ to reach 0.39%. The [molecular coverage calculation](replay.md) tests whether enough oleic acid would remain at the surface to form a film at the critical size.

## The larger particles require more OH than the chamber estimate

For each final composition q and dry class, we reconstructed the sodium content of the precursor. We calculated its smaller dry diameter at lamp onset from the material balance and estimated its initial q with a power law fitted at both sizes. This extrapolates below 50 nm. At the nominal late bicarbonate fit, the selected 50 and 200 nm particles start UV exposure near 46 and 188 nm. Each trajectory conserves sodium. Different trajectories contribute to the same mobility class at different times.

The gas capture rate per particle is 4πrDᵥFC, using wet radius r, diffusivity Dᵥ, number concentration C and [Particula’s Fuchs–Sutugin correction](https://github.com/uncscode/particula/blob/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/particula/particles/properties/vapor_correction_module.py). Knudsen number is 3Dᵥ/(r times mean molecular speed). Take 178 ± 20 Torr cm² s⁻¹ for OH in air from [Tang et al., Table 2](https://acp.copernicus.org/articles/14/9233/2014/), divide by 760 Torr and scale by (291/298)¹·⁷⁵. The table refers to 296 K. Treating that room-temperature value as 298 K lowers diffusivity by about 1.2% compared with scaling directly from 296 K, well within the tested range. Unit accommodation and unit chemical yield maximize progress for this assumed mechanism. The [butanol test](https://pmc.ncbi.nlm.nih.gov/articles/PMC8113565/) was conducted on 3 March 2019 at about 60% RH. Possible chlorine interference makes the OH estimate an upper estimate there. It provides a scale for experiment 2, with no strict upper bound for that date.

These are minimum exposures under unit uptake and yield. In a [separate calculation with a concentration-dependent surface reaction](chlorine.md#the-surface-reaction-cannot-supply-the-required-loss), we allowed the probability of reaction to fall as the salt solution diluted.

**Required OH concentrations in millions of molecules cm⁻³**

| Supply calculation | 50 nm | 200 nm |
|---|---:|---:|
| Ideal collisions, constant saturation, fixed class at UV onset | 1.31 | 0.72 |
| Diffusion and corrected precursor, constant saturation | 1.83 | 4.89 |
| Visible RH, missing early interval at saturation | 1.98 | 5.45 |
| Visible RH, missing early interval at 99% | 2.44 | 8.01 |
| Favorable transport, full saturation, measurement and initial-state sensitivity | 0.89–2.75 | 1.35–7.91 |

[Download the dose calculations and sensitivity tables](replay.md)

The last row uses the faster diffusivity, independent ±3% variations at onset and late time, 0.37–0.41% supersaturation and pre-exposure exponents of 0, 1.31 and 2. We refit the packing factor using the 50 nm pair. Only two of 81 small-particle cases reach 10⁶ or below. With the same fractional shift at UV-on and late, the minimum is 1.28 million. The 243 larger-particle cases span all nine 50 nm composition fits and their own growth and initial-state choices. The ranges describe sensitivity to those choices. They carry no probability weights. The published growth uncertainty already includes instrument RH. Holding activation at 0.39%, changing instrument humidity from 79% to 81% shifted the NaCl prediction from 82.0 to 84.0 nm. The observed wet diameter was about 71 nm. Chamber RH controls a different process, the wet surface exposed to gas.

[Knipping et al.](https://pubmed.ncbi.nlm.nih.gov/10764637/) observed chlorine release using 254 nm irradiation. The AURA lamps operated at 300–400 nm. Surface reaction, secondary radicals, acid displacement or a separate bicarbonate source would change the budget. The [later AURA characterization](https://doi.org/10.1080/02786826.2024.2429658) measured mixing and losses using ammonium sulfate. It provides no matched composition test for this run.

**Direct dissolved ozone is a separate, slow pathway.** For 150 ppb at 291 K, the [NIST Henry coefficient](https://webbook.nist.gov/cgi/cbook.cgi?ID=C10028156&Mask=57&Units=CAL) gives about 2 nM O₃ in dilute water. Using the [tabulated direct chloride rate](https://gcris.iyte.edu.tr/bitstream/11147/7770/1/1-s2.0-S0301479719309156-main.pdf#page=3) gives the following three-hour estimates.

| Assumed bimolecular rate in M⁻¹ s⁻¹ | Fraction reacting in three hours |
|---|---:|
| 0.003 | 6.6 × 10⁻⁸ |
| 1, intentionally much faster | 2.2 × 10⁻⁵ |

The calculation assumes constant O₃ and one initiation per reacted chloride. This cannot exclude interfacial reactions or [radical-mediated chlorate formation](https://pubmed.ncbi.nlm.nih.gov/31075704/). [NaClO₃ experiments](https://repository.library.noaa.gov/view/noaa/68326) found deliquescence near 68% RH at 296 K, weakening a pure chlorate solid interpretation at 80%. We did not model mixed chlorate phases. Heating [bicarbonate can leave carbonate](https://www.sciencedirect.com/science/article/pii/004060319380132T), which makes the low oxygen signal in S7 a challenge to large conversion. Grid selection and heat exposure prevent a quantitative mass balance from that image.

## Uptake speed controls whether the coating fits both sizes

At each diameter we used the same prescribed chamber gas concentration. For an illustrative 200 g mol⁻¹ vapor we used 38 Torr cm² s⁻¹ at 298 K. We also tested twice that diffusivity. The surface uptake coefficient is unknown. The late 50 nm data calibrate the vapor in the table. The 200 nm column then tests the transfer. The final two unheated 200 nm measurements averaged 1.708.

| Delay model and uptake coefficient | 200 nm growth with 100% early RH | 200 nm growth with 99% early RH |
|---|---:|---:|
| Composition dependent, 1 | 1.870 | 1.880 |
| Composition dependent, 0.1 | 1.692 | 1.754 |
| Composition dependent, 0.01 | 1.566 | 1.658 |
| Diameter squared, 1 | 1.392 | 1.440 |

We selected 0.1 after comparing the fits. The experiment did not measure the uptake coefficient. First-order relaxation and a diameter-squared penalty are alternative parameterizations. This comparison does not reject every coating model.

**The vapor must be replenished.** For uptake 0.1 with early saturation, 0.0030 µg m⁻³ of continuously maintained vapor corresponds to the late 50 nm fit. The burden calculation below instead inverts each measured final class separately. These are different constraints.

| Dry class | Final organic mass per particle | Additional organic mass after UV per 1,000 particles cm⁻³ |
|---|---:|---:|
| 50 nm | 26.6 ag | 0.017 µg m⁻³ |
| 200 nm | 875 ag | 0.724 µg m⁻³ |

The 50 nm fit needs about 16 ag organic carbon. Uniform carryover from 2 ppb carbon in feed water at 3.5% salt contributes only about 0.000005 ag. Surface enrichment would violate that assumption. The chamber size distribution by composition and time, vapor measurements, replenishment, other sinks and wall losses are missing. These data cannot establish a chamber-wide organic mass balance or identify the walls as the source.

## What transfers to cloud models

| Equal-sodium comparison | Predicted critical supersaturation |
|---|---:|
| Fresh NaCl at 51.53 ag Na | 0.3200% |
| Same sodium with the fitted coating ratio, barrier relaxed | 0.3199% |
| Same sodium with the fitted bicarbonate ratio, dissolved at activation | 0.3200% |

All three share nearly the same dilute solute inventory. They sample different dry diameters. Changes in activation kinetics, surface tension, dissociation or particle number can invalidate this transfer. These are conditional particle calculations. No marine cloud forcing was simulated.
