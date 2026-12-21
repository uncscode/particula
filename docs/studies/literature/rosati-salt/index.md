# Aged salt takes up less water than the modeled OH reaction predicts

![At 80% humidity, aged NaCl reached 71 nm versus 88 nm predicted by the OH reaction. The bicarbonate fit requires 30.6 chlorides lost per 100 sodium ions. The reaction supplies 0.28.](../../../images/rosati-salt/toc.svg)

[Rosati and colleagues](https://doi.org/10.1038/s41598-021-89346-6) exposed sodium chloride (NaCl) particles in a humid chamber to ozone and ultraviolet light. About three hours after the lamps came on, particles selected at 50 nm dry grew to **71 nm** at 80% relative humidity. We used Particula to test whether hydroxyl radicals (OH) could remove enough chloride to explain the decline in water uptake. At the OH exposure the authors estimated in a separate experiment, the [published surface reaction](https://doi.org/10.5194/acp-13-8045-2013) predicted **88 nm**, almost unchanged from lamp onset.

We calculated how much chloride would have to leave if bicarbonate replaced it and all the sodium stayed in each particle. In the reference calculation, the reaction supplied **0.91% of the required chloride loss at 50 nm and 0.23% at 200 nm**. The experiment did not measure how much chloride left these particles or where the chlorine went. Measuring chloride, total chlorine and sodium together would test the explanation directly.

## Water uptake fell before the lamps came on

In experiment 2 on 12 April 2018, the researchers used a plunging jet to spray a 3.5% solution of reagent NaCl in purified water into a humid chamber. The paper’s other sea salt experiments used a commercial mixture of inorganic salts. The researchers introduced ozone and later switched on UV lamps. They dried samples and selected particles by electrical mobility. The growth factor is the diameter after humidification to 80% relative humidity divided by the selected dry diameter. In [Figure 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC8113565/), the early 50 nm particles grew to about 96 nm. By the time the lamps came on they reached 88 nm. Near three hours they reached only 71 nm.

Even without UV, the 50 nm growth factor fell from 1.89 to 1.65 in a separate humid jet run. The rows use different starting events and particle histories, so subtracting them would give an unreliable estimate of the effect of UV.

**Measured growth factors near each starting event and about three hours later**

| NaCl experiment | Time zero | 50 nm | 200 nm |
|---|---|---:|---:|
| 2 · Humid jet, ozone then UV | UV on | 1.76 → 1.42 | 1.91 → 1.72 |
| 3 · Humid jet, dark | Ozone added | 1.89 → 1.65 | 1.90 → 1.81 |
| 8 · Humid atomizer, dark | Ozone added | 1.86 → 1.74 | 1.86 → 1.84 |
| 5 · Dry atomizer, ozone then UV | UV on | 1.86 → 1.77 | 1.82 → 1.79 |

*Digitized from [Figure 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC8113565/) and [supplementary Figure S2](https://www.aces.su.se/aces/wp-content/uploads/2021/04/Rosati-et-al-2021-Supplementary-for-Atmospheric-Ageing-of-Inorganic-Sea-Spray-Aerosol-Implications-for-Hygroscopicity-and-Cloud-Activation-Potential-Nature-Sci-Rep.pdf). Each entry is a window mean. Experiment 5 has only one visible 50 nm point in each window. The authors estimate below 3% uncertainty in growth factor. These runs differ in humidity, generation method or both.*

## Could chlorine escape explain the missing water?

The proposed reaction releases molecular chlorine and leaves alkaline material behind. With enough carbon dioxide, that material could form sodium bicarbonate. Some bicarbonate could stay solid at 80% humidity, reducing the amount of water the particle takes up. We tested how much conversion would reproduce the measured growth, then asked whether OH could supply it.

We held the number of sodium ions in each modeled particle fixed as its composition changed. In the bicarbonate model, particles ending in the 50 nm class had already lost about 16.5 chlorides per 100 sodium ions by lamp onset. Reaching the late chloride-to-sodium ratio of 0.53 required losing another **30.6**. Neither the bicarbonate nor this loss was measured.

**Additional chlorides removed per 100 sodium ions over three hours after lamp onset**

| Calculation | 50 nm at the end | 200 nm at the end |
|---|---:|---:|
| Required by the bicarbonate fit | 30.6 | 18.3 |
| Every arriving OH radical removes one chloride | 15.5 | 3.36 |
| [Published OH surface reaction](https://doi.org/10.5194/acp-13-8045-2013) | 0.28 | 0.042 |

*Both OH calculations use the authors’ estimate of a million hydroxyl radicals per cm³ from a separate experiment. Both assume all the molecular chlorine escapes and none returns. The published rate depends on how concentrated the chloride is in the wet droplet. We assumed saturation where the early chamber humidity trace was obscured. Assuming 99% relative humidity instead raised the supplied shares to 1.03% and 0.33%, respectively.*

The [chloride budget](replay.md#check-the-71-nm-measurement-and-88-nm-prediction) compares the reaction with the *additional* loss needed after lamp onset. At 50 nm the reaction removes about 0.2773 chlorides per 100 sodium ions against 30.595 required, or 0.91% of the deficit. At 200 nm, 0.042 against 18.291 gives 0.23%. Dividing by the initial chloride inventory instead would answer how much of the original salt reacted.

**Making enough molecular chlorine (Cl₂) was the harder step.** Once formed, Cl₂ could escape a liquid droplet in microseconds under the conditions we tested. Light can then split Cl₂ into chlorine atoms. Some of those atoms can form hydrogen chloride (HCl), which can return chloride to the particles.

We fitted the 50 and 200 nm growth histories with that return pathway. One fit added a reaction at the wet surface and returned about 3% of the released chlorine to the particles. The other relied on OH alone, required about five times the estimated exposure and returned about 31%. Both assumed that every arriving OH radical reacted.

![The published reaction leaves the modeled growth nearly unchanged. Two hypothetical fits track more of the decline and predict different hydrogen chloride concentrations near hour two.](../../../images/rosati-salt/chlorine.webp)

*The upper panels show measured growth and model fits. The shaded interval covers observations excluded from fitting. The purple curve uses the published OH surface rate. The dotted curve assumes every arriving OH radical reacts at the estimated exposure. The lower panels show modeled gases. The drop in chamber humidity about 2.55 hours after lamp onset shrank the droplets and slowed gas capture.*

At two hours the added surface source and the high-OH fit predicted similar Cl₂ concentrations, **13 and 12 parts per trillion**, respectively. Their HCl predictions differed by a factor of two, **76 and 38 parts per trillion**. Those differences depend on the assumed light intensity, particle loading and gas loss to the walls. The researchers measured neither gas. [How evaporation and competing chemical pathways change the predictions](chlorine.md).

## Two explanations also fit the cloud activation threshold

The researchers also measured how readily the particles formed cloud droplets. They defined the activation threshold as the supersaturation at the midpoint of the normalized activation curve. Its threshold rose from 0.32% to 0.39% for the 50 nm class. The authors report a mean calibration uncertainty of 0.02 percentage point. Both instruments sampled experiment 2, but exact scan times, the absolute activated fraction and the distribution of growth factors are missing. A mixture of populations could make the two instruments disagree. For example, some particles might barely grow and never activate over the scanned range. Normalizing the curve could obscure that group. The calculations below assume both instruments sampled comparable particles.

We used [Particula’s AIOMFAC activity calculations](../../../guide/processes/activity/aiomfac.md) to follow the same salt and added material through humidification and activation. For fresh particles, the salt content inferred from growth predicted the measured activation threshold to within 0.01 percentage point. For aged particles, attributing the lower growth entirely to a smaller amount of dissolved NaCl predicted 0.491%. An inert coating took up some of the wet volume, leaving even less room for salt solution and raising the prediction to 0.560%. Varying the late growth factor by ±3% and the fraction of dry volume occupied by material from 85% to 100% still gave 0.51–0.61%. The left panel shows two ways to close the gap. The right panel shows why a second measurement time would help.

![Only the two calibrated cases match the reported threshold. Doubling exposure to humid air gives progressively less extra growth as more chloride is replaced.](../../../images/rosati-salt/contrast.webp)

*Left, the shaded band shows the reported 0.39% ± 0.02 percentage point scale. Diamonds and asterisks mark fits to both measurements. Circles use growth alone. Right, each modeled mixture starts at 71 nm and activates at 0.39%. The lines connect illustrative fits combining delayed uptake with partial dissolution of sodium bicarbonate.*

- **Partial dissolution.** Replacing about 47% of the original chloride in total with bicarbonate leaves most bicarbonate solid at 80% humidity. It dissolves before activation. Matching both readings also requires about a quarter of the selected dry volume to be unoccupied by compact salt. Bicarbonate is a test case for this behavior. The experiment did not identify it.
- **Delayed water uptake.** Organic material occupies 35% of the dry material volume in the central fit. Water uptake slows during the short humidity exposure and reaches equilibrium by activation. The identity of the material and the relaxation time are unknown. Uniform trace contamination of the starting salt changed growth by at most 0.15 nm.

## The larger particles challenge both explanations

We tracked each model particle for three hours, holding its sodium content fixed. At each time we selected the modeled particles that would pass the dry size selector. Those can come from different starting sizes. The calculations used the visible chamber humidity record and assumed saturation for the obscured early interval. We used measurements at both sizes to estimate the starting compositions. The later 200 nm data tested whether one supply of vapor or radicals worked for both sizes. The coating prediction depended on how quickly the vapor entered the particles and which measurements we used to fit its supply.

![The reference hydroxyl radical supply leaves growth too high at both sizes. A delayed coating fits the late measurements better when calibrated at the endpoint than when its supply is fitted early.](../../../images/rosati-salt/time.webp)

*Points are unheated experiment 2 measurements. Curves use the same gas supply at both sizes. The orange curve converts one chloride per captured hydroxyl radical at 10⁶ radicals per cm³. Both coating curves assume an uptake coefficient of 0.1. The amount of vapor was fitted at 50 nm, either to the last pair or to the first 0.9 hour after UV started. The delay law itself uses the late measurements in both cases. Axes differ.*

**Even if every collision led to a reaction, the central fit required more OH than the authors estimated.** For one chloride removed per OH arrival, the required concentration was **2.0–2.4 million per cm³ at 50 nm and 5.4–8.0 million at 200 nm** for two early humidity assumptions. The authors estimated about one million in a separate experiment. Even favorable measurement and transport assumptions left a minimum of 1.35 million at 200 nm, while a few 50 nm cases reached the authors’ estimate. [Dose and uncertainty tests](methods.md#the-larger-particles-require-more-oh-than-the-chamber-estimate) constrain this direct pathway. Other sources of alkalinity or radical chains could change the budget.

**The coating fit depends on when we calibrate it.** With the supply fitted to the late 50 nm measurement, the delayed coating predicted a growth factor of 1.69 at 200 nm, close to 1.71 for the last two points. The wider time window in the opening table includes a third point and gives 1.72. Fitting the supply early instead predicted 1.61. A film whose resistance increased with particle size predicted only 1.39 even in the most favorable uptake case with early saturation. The effective vapor concentration, replenishment and film properties were unmeasured. [Changing uptake and humidity](methods.md#uptake-speed-controls-whether-the-coating-fits-both-sizes) moves the predictions substantially.

## Longer humidification could reveal a delay in water uptake

Heating to 300 °C raised the 50 nm growth factor from an interpolated 1.57 to 1.86 during the post-UV pulse. The heater came **before** dry size selection, so the heated sample could contain different parent particles. The [microscopy](https://pmc.ncbi.nlm.nih.gov/articles/PMC8113565/) suggests surface chloride depletion in larger particles. That evidence favors some chemical processing. The beam destroyed 50 nm particles and the grids prevented carbon analysis. Heating and microscopy therefore leave room for combined mechanisms.

First recover the 12 April growth spectra, raw particle counts and counter timestamps. Check for two populations or a depressed activation plateau before fitting a single composition. Then split a common dry-selected sample and measure both growth and composition.

**Predictions for the same 50 nm class starting near 71 nm wet**

| Explanation | Wet diameter after twice as long at 80% RH | Molar chloride/sodium | Organic carbon per particle |
|---|---:|---:|---:|
| Organic coating delays water uptake | 78.4 nm | 1.00 | 15.9 ag |
| Mixed example with 30% replacement and added dry voids | 75.4 nm | 0.70 | 5.7 ag |
| Equilibrium partial dissolution | 71.0 nm | 0.53 | 0 ag |

*An attogram (ag) is 10⁻¹⁸ g. The delay model predicts 6.1–8.1 nm extra growth after refitting the measurement limits. The equilibrium case has no time dependence by assumption. Measure organic and inorganic carbon separately because bicarbonate contains carbon.*

An increase at fixed humidity and temperature in the same particle class would support a kinetic contribution. Measure chloride, total chlorine, sodium and carbon in the same size classes, alongside a chamber blank. A drop in chloride with unchanged total chlorine would point to conversion inside the particles. A drop in both would support chlorine leaving them.

For cloud models, the amount of sodium matters. Adding material changes which particles pass a 50 nm size selector. When we held [emitted sodium fixed](methods.md#what-transfers-to-cloud-models) at the fresh value, both fitted mechanisms gave nearly the fresh activation threshold of 0.32%. Applying the measured 0.39% to those particles could overstate the cloud effect.

## Data and methods

[Rosati et al. (2021)](https://doi.org/10.1038/s41598-021-89346-6) · [Measurement and mechanism tests](methods.md) · [Chlorine exchange](chlorine.md) · [Reproduce the figures and simulations](replay.md) · [Check the chloride budget](chloride_budget.py)
