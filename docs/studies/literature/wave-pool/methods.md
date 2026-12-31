# What the wave pool can tell us about selective loss

The [10 km prediction](index.md) depends on which drops carried magnesium away from the pool.
The optical sizer measured drop sizes, and a filter measured bulk composition.
Neither instrument measured magnesium by size.
We tested which starting mixtures could reproduce the observations, then followed each mixture downwind.

## The optical sizer sampled two short windows

[Johnson et al., Tables 1 and 2](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025JD045479) describe the instrument locations and airborne concentrations.
We used the right side of the tower at 153.7 cm because splash may have reached the lower plates and the upper filter’s magnesium signal was indistinguishable from the blank.
The [workbook](https://doi.org/10.17605/OSF.IO/649G2) contains 1,696 optical observations at the middle position on 17 September 2024 and 1,166 on 18 September.
The sizer moved between positions, so differences between heights can also reflect changes over time.

For each day, we estimated the background by averaging spectra from readings in the lowest tenth by total particle number.
We subtracted this background from the daily mean and set negative differences to zero.
We then weighted Particula’s slip-corrected settling speeds by particle volume, assuming 296.55 K, 101,325 Pa, and a particle density of 1,150 kg/m³.

Multiplying each day’s mean settling speed by the filter concentration of 18.9 µg/m³ gave 2.50 mg/m²/day on 17 September and 2.63 mg/m²/day on 18 September.
Holding total mass fixed isolates the effect of the size distribution.
Both estimates fell below the measured collector mean of 4.09 mg/m²/day.

## The model separates airborne salt from splash

Our custom Warp model uses Particula’s [air viscosity](../../../theory/properties/air-transport.md#air-viscosity) and molecular mean free path.
We tested six exponential distributions of launch height, with scales from 0.05 to 1.2 m.
The 31 size classes span radii of 0.1 to 100 µm at 80% relative humidity.
As the drops dried toward their ambient radii, we calculated settling with slip and drag corrections.

We tracked residence time and settling flux within 10 cm of each sampling height for up to 480 s.
The floor absorbed drops and the ceiling reflected them.
The model omits turbulent interception by the plates.

We sampled 64 sets of plume parameters with a Sobol sequence.
For each set, vertical diffusivity either stayed constant, increased with height, or decreased with height.
At 1.537 m, the sampled range was 0.005 to 0.3 m²/s.
For the varying profiles, we multiplied the diffusivity at that height by $1 + b \tanh[(z - 1.537\,\mathrm{m})/(1\,\mathrm{m})]$, where $z$ is height and $b$ is +0.75 or −0.75.
The random walk included drift from the diffusivity gradient.
The resulting 192 cases share parameters across profiles and therefore cannot count as independent experiments.

For each composition rule, we fitted nonnegative source weights and chose one launch scale for all sizes.
Splash could add solids and magnesium only to the 47 cm plates.
We tested three ways to account for the excess magnesium.

- With uniform airborne composition, a collector residual added 0.045–0.075 mg Mg/m²/day at all three heights without contributing to airborne mass.
- With enrichment over a size interval, magnesium made up 3.51% of solids outside the interval and 1.2 to 5 times that fraction inside it.
- With enrichment above a threshold, the same increase applied to every larger size.
  The two enrichment rules can give the same prediction if they enrich the same occupied size classes.

## The fit depends on the assumed precision of the filter

We divided each difference between model and measurement by its assumed uncertainty, squared the result, and summed across observations.
We retained scores below 9.5.
This criterion has no calibrated significance level.
More flexible source spectra have more ways to pass.

- **Total dissolved solids.** We fitted the mean flux at each of the three right-hand positions and the concentration on the middle filter.
  We used the standard error across plates at each height and assumed 10% relative uncertainty in the filter concentration.
- **Magnesium.** We compared the modeled magnesium load with the modeled solids load times the observed magnesium fraction.
  We divided the difference by the measured solids load times the standard error of the fraction.
  For each set of plates, we fitted the mean of three individual ratios.
  The [bulk comparison](index.md) instead divides the mean fluxes to match the bulk filter.
  We assumed 10% relative uncertainty in the filter fraction unless otherwise stated.
- **Optical mass.** The first splash comparison used approximate targets of 18.8 µg/m³ at 47 cm and 8.5 µg/m³ at 153.7 cm for radii below 4.95 µm.
  For transport and numerical checks, we replaced these two targets with four bands at 153.7 cm.
  The bands ended at radii of 1, 2, 3.5, and 5 µm and contained 0.714, 1.868, 1.944, and 2.774 µg/m³ of dry solids, respectively.
  Both comparisons assumed 30% uncertainty in optical mass.
  Changing the number of constraints changes the score.

To estimate the four band masses, we treated the optical readings as number concentrations per unit log₁₀ diameter and multiplied by the bin width, log₁₀(10/0.3)/16.
We assumed a dry radius half the archived radius and a dry density of 2,170 kg/m³.
Under these assumptions, the optical bins account for 7.30 µg/m³ of the 18.9 µg/m³ on the filter.

**Cases in which uniform airborne spray fit the four optical bands and the other observations, out of 192.**
We allowed splash without a collector residual and varied the airborne magnesium fraction from 3.4% to 5.6% in steps of 0.025 percentage point.
The assumed splash compositions span most of the measured range on the low plates.
The experiment did not isolate pure splash.

| Mg in splash | 10% relative filter ratio error | 12.5% | 15% | 20% |
| --- | ---: | ---: | ---: | ---: |
| 3.44% | 0 | 68 | 179 | 192 |
| 3.51% | 0 | 0 | 186 | 192 |
| 3.60% | 0 | 0 | 0 | 159 |

At 15% filter uncertainty, changing the magnesium content of splash from 3.51% to 3.60% reduced the number of passing cases from 186 to zero.
The experiment did not establish the uncertainty of the filter ratio.
Sample volume cancels from that ratio, so pump-flow variability cannot supply the missing estimate.

## Finer steps disqualify some fitted mixtures

We held the fitted sources fixed and changed the random seed in 184 cases.
For the first 24 settings of each mixing profile, we also halved the time step from 0.005 to 0.0025 s.
The finer run changes the random paths as well as the resolution.

**Fits retained at half the time step in the same 72 cases.**
All four models allow splash with 3.51% magnesium.
The first three assume 10% relative uncertainty in the filter ratio.

| Airborne composition and collector treatment | Initial fit | Still passing at half step |
| --- | ---: | ---: |
| Uniform with collector residual | 72 | 59 |
| Enriched interval | 72 | 57 |
| Enriched tail | 72 | 57 |
| Uniform without residual, 15% filter ratio uncertainty | 70 | 43 |

A case can pass at the finer step and fail when we change the random seed.
For uniform spray with a collector residual, 59 of 72 cases passed at the finer step.
Only [54 of the same 72 passed both checks](index.md), so five of the 59 failed the separate test with a new seed.
The table alone cannot tell you which cases survived both changes.

Use the initial fit column when asking how often a fit survived refinement.
For uniform spray without a residual at 15% uncertainty, 43 of the 70 initial fits survived (61%).
The other two of the 72 cases already failed at the original step.

For the [proposed filter measurement](index.md), we kept all 11,572 optimized enrichment spectra that passed both numerical checks across 62 of the 72 cases.
For each spectrum, we subtracted the magnesium mass fraction at radii up to 5 µm from the fraction above 5 µm.
The median difference of 0.46 percentage points depends on the choice and spacing of the enrichment rules we tested.

## Each size loses salt and magnesium together

For settling speed $v_i$ and mixed-layer depth $H$, the fraction of size class $i$ remaining after time $t$ is $\exp(-v_i t/H)$.
We calculated each effective speed by dividing the modeled settling flux by the airborne concentration at 153.7 cm.
Within a size class, the same fraction of magnesium and total solids survived the 2,000 s journey.
We divided the surviving magnesium by the surviving solids, then compared that share with the initial airborne fraction.

This calculation assumes constant speeds, a well-mixed layer, no fresh spray, and no chemical change.
It excludes splash and any collector residual.
The [worked example](transport.py) follows two fitted mixtures through this step.
The [reproduction guide](reproduction.md) explains how to regenerate the full comparison.
