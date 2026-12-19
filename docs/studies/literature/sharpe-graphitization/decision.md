# Can cooling create a false signal of conversion?

A particle can recover evaporated material on the way from a hot tube to a detector. In the [hot-outlet comparison](heating.md), lowering the concentration of the 400 nm particles separated two fitted models. We now give the vapor time to return. Even dilute particles can gain enough mass during cooling to reverse the interpretation.

## A second match after cooling

Keep the 200 nm feed at 1.455 mg/m³ and reduce the original 400 nm feed sixteenfold to 0.728 mg/m³. Each run uses its own initially vapor-free parcel. The 200 nm particles spend 0.9 seconds warming and holding, then 0.45 seconds cooling. The 400 nm particles spend 9.4 seconds warming and holding, then 4.7 seconds cooling. Temperature rises linearly to 300 °C over the first fifth of each heating period, stays there for the rest and returns linearly to 25 °C during cooling. Both conversion and vapor exchange continue during cooling. The separator acts only on gas.

| Model | Stable at entry | Short, hot | Long, hot | Short, cooled | Long, cooled | Long, cooled after vapor removal |
|---|---:|---:|---:|---:|---:|---:|
| Original evaporation fit | 0.426 | 0.452 | 0.439 | 0.599 | 0.700 | 0.435 |
| Evaporation refit | 0.287 | 0.310 | 0.298 | 0.454 | 0.575 | 0.294 |
| With conversion | 0.086 | 0.452 | 0.571 | 0.454 | 0.575 | 0.571 |

*Each simulated fraction uses the initial dry particle mass as its denominator. The final column removes 99% of the available vapor immediately before the long run cools. The short run keeps its vapor throughout.*

For the original evaporation model the large particles retain slightly less at the hot outlet. After cooling they retain **10.1 percentage points more**. The long cooling period outweighs the lower mass concentration. Using the cooled difference as if it described the hot particles would give the wrong sign.

We next fitted the evaporation model to the two cooled readings from the conversion model, with no vapor removal. Changing the stable fraction to 0.28715 and the accommodation coefficient to 0.88810 reproduced both targets to within $10^{-8}$. These two targets replace the earlier three hot targets. This refit has two free parameters and supplies no evidence for a particular aerosol composition.

![Both models give 45.4% and 57.5% after cooling. When 99% of the vapor is removed from the long run before cooling, evaporation gives 29.4% and conversion gives 57.1%.](../../../images/sharpe-graphitization/decision.webp)

*Left, the two matched detector readings and the additional prediction with vapor removal. Right, increasing the fraction of gas removed from just the long run. The models use their fitted parameters throughout.*

The long run after vapor removal separates this pair by **27.7 percentage points**. A stable product stays in the particle. Vapor that would have replenished a shrinking particle can instead be intercepted. Actual separators may also remove particles, shift temperature or change residence time. The interpretation needs measurements of all three effects.

## What survives another refit?

For the two-size experiment, call the small cooled reading $s$ and the large cooled reading with vapor removal $l$. The [comparison proof](bound.md) allows any number of volatile species and repeated return of the particles’ own vapor. It assumes uniform particles on individual thermal paths, an ideal mixture with a limited spread of molar masses and no outside source. Two conditions matter especially.

1. The long run needs enough time in a verified hot interval immediately before vapor removal to compensate for slower evaporation from larger particles. Temperature may fluctuate inside the allowed range.
2. During the short run the gas must remain available for return. The long run starts at lower mass concentration and can regain at most 0.01 of its inlet mass after the separator.

Under the full set of limits, dry composition differences can add at most 0.03 and independent hard measurement allowances at most another 0.04. Evaporation alone then requires

$$
l-s\le 0.03+0.01+0.04=0.08 .
$$

The conversion example gives $0.57109-0.45414=0.11695$. The excess of 0.03695 rules out every evaporation model **within those limits** for these synthetic observations. Raising the post-separator gain allowance to 0.05 loses the rejection. Removing 95% of vapor guarantees only that weaker allowance if all of the inlet mass could enter the gas phase.

This test cannot distinguish charring from other reactions, composition-dependent activity or slow transport within a particle. It misses any change in bonding that leaves the same mass response. The test does not apply to the ambient data or to a population of unknown composition.

### How different would the feeds have to be?

Allowing different inlet compositions removes the apparent advantage of the separator.
We switched off conversion, kept its parent volatility, molar mass and diffusivity, and fitted two stable fractions and one common accommodation coefficient to the three cooled observations.
The 200 nm feed needed 45.07% stable mass and the 400 nm feed 57.10%, with accommodation 0.01023.
Evaporation then reproduced **all three readings**, including 57.11% after vapor removal.
The 12.03-point difference at entry exceeds our assumed three-point allowance.

If the small reading underestimates the true fraction by 0.02 and both large readings overestimate it by 0.02, even an 8.04-point difference suffices in a new fit.
These are examples of sufficient differences, without a claim of minimality.
They make a case for using the same incoming particles at two temperatures.

## Can a hotter tube leave more mass from the same feed?

Split the 400 nm feed at 0.728 mg/m³ between two heaters with the same timing.
Both take 1.88 seconds to reach the target, hold for 7.52 seconds and cool for 4.7 seconds.
Keep the vapor in the cooler run.
Remove 99% of the hotter run’s vapor before cooling.
We chose 235 and 300 °C after examining the temperature response.
The calculation tests whether a rise is possible and supplies a prediction to check in a new experiment.

![Simulated conversion leaves 43.3% at 235 °C and 57.1% at 300 °C with vapor removal. Evaporation from the alternative 400 nm feed falls from 63.2% to the same 57.1%. The rise with conversion shrinks when less product survives or the activation energy falls.](../../../images/sharpe-graphitization/reversal.webp)

*Left, predicted retention after cooling without a separator at any temperature. Right, the change from 235 °C without vapor removal to 300 °C with removal. The intermediate orange bars change one conversion parameter at a time. Shading marks differences above eight percentage points. The [physical checks](bound.md) must also pass.*

Both models predict the same 300 °C reading because we fitted the alternative inlet compositions to it.
At 235 °C the conversion model leaves **43.3%** and the evaporation model leaves **63.2%**.
The hotter run raises retention by 13.80 points in the first case and lowers it by 6.14 in the second.
When conversion has a higher activation energy than evaporation, heating can divert more parent into a stable product before it escapes.
The calculated product fraction rises from 0.306 to 0.485, more than offsetting the loss of unconverted parent.

Under the [single-size conditions](bound.md) a rise above 8 points rules out ideal evaporation alone.
Retaining 80% of converted mass still gives a 10.31-point rise. At 60% yield, the rise is 6.95 points and even the time check fails.
Halving the conversion rate at 300 °C gives 9.68 points. Setting its activation energy to 100 kJ/mol while preserving the 300 °C rate gives just 0.16 points.
A flat temperature response therefore leaves conversion open.

Changing only temperature, with both separators bypassed, gives a 14.23-point rise with conversion. Removing vapor from both at the end of heating gives 14.31 points.
The asymmetric choice makes a positive result harder to obtain from returning vapor and allows the specific comparison proof.
It is not needed to produce the simulated rise.

### Can conversion also make a falling curve?

Yes. Varying vaporization enthalpy changes the direction of the temperature response even when most of the final residue forms during heating.
We varied the enthalpy, the activation energy for conversion, the rate at 300 °C and the accommodation coefficient independently.
We held the other properties fixed without refitting the synthetic targets.

![Simulated changes in mass retention vary in sign with temperature dependence and reaction speed. The reference case rises 13.8 points. Increasing the enthalpy of vaporization to 140 kJ/mol reverses the sign.](../../../images/sharpe-graphitization/directions.webp)

*Each cell gives the retained percentage at 300 °C with gas removal minus that at 235 °C without it. The outlined cells use the original parameters. Each panel varies only its two labeled properties. The 160 kJ/mol vaporization column lies outside the range used in the proof. The [data tables](data.md) also include a 3.1-second exposure.*

Raising vaporization enthalpy from 100 to 140 kJ/mol reverses the trend from **+13.8 to −8.6 points**. Even then, conversion produces 86.5% of the hotter residue. At the higher enthalpy the parent escapes more slowly at 235 °C, leaving much more material in the cooler run. Returning to the original parameters but shortening the heating period to 3.1 seconds gives −2.1 points. This shorter exposure falls outside the 7.3-second test.

The reversal persists across a wider range of simulated mixtures. We examined all 288 temperature pairs at 9.4 seconds with vaporization enthalpies from 80 to 140 kJ/mol. In 55 pairs, conversion made at least 80% of the hotter residue. Of those 55, **27 retained less mass at the higher temperature** and only 15 exceeded the eight-point threshold. These counts describe the chosen parameter grid. They cannot estimate how often an instrument would miss conversion in ambient particles.

The fit deliberately holds the flat-surface saturation concentration at 400 mg/m³ at 300 °C.
Extrapolating to 300 **K** with constant enthalpy 100 kJ/mol gives only 0.00385 µg/m³.
For that concentration the empirical near-room-temperature relation of [Epstein et al.](https://doi.org/10.1021/es902497z) gives about 156 kJ/mol.
That relation does not determine enthalpy at 573 K, but the discrepancy cautions against treating this effective parent as a characterized compound.
Changing the assumed enthalpy at fixed hot saturation also changes the inferred room-temperature volatility.

The 235 °C reading lies near the minimum of one simulated curve.
Choosing a favorable pair of temperatures from noisy observations would bias the contrast upward.
To test a prepared material, measure a temperature series at two exposure times, select the temperatures and tolerances in advance of a fresh comparison, then apply the decision rule only to the new measurements.
A minutes-long heating trial cannot establish whether the conversion is fast enough for either flow setting.

### Count the particles that disappear

A detector can report more mass per survivor simply because the lightest particles vanish.
For equal initial masses, multiply the surviving fraction by the mean retained fraction among survivors to recover the mean over all entrants.
If the simulated 0.43309 and 0.57109 were instead means among survivors, the total mass could stay constant if the hot run recovered only $0.43309/0.57109=75.8\%$ as many particles per entrant as the cooler run.
Record number and mass together, including losses in the separator.
This accounting check cannot make an externally mixed population satisfy the single-composition assumption.

## What changes in a tube?

The proof treats a parcel as isolated. A laminar tube gives particles near the wall more time to evaporate and lets vapor diffuse radially. We tested the original evaporation fit with a parabolic velocity profile. The entries below give the large-minus-small difference in percentage points after cooling.

| Tube calculation | Without vapor removal | With 99% removal before long cooling |
|---|---:|---:|
| Equal travel time, neutral wall | +10.09 | −16.45 |
| Laminar, neutral wall | +10.67 | −16.10 |
| Laminar, absorbing cooling wall | −3.95 | −11.70 |
| Laminar, fixed vapor at the cooling wall | −1.55 | −9.45 |
| Laminar, narrower cooling section, neutral wall | +0.71 | −3.70 |

*These are sensitivity tests outside the single-path proof. A neutral wall has zero vapor flux. The absorbing wall has zero gas concentration. The fixed boundary imposes 50 µg/m³ referred to inlet temperature. A fixed concentration can take up or release vapor.*

[Saleh et al. (2011), sections 2–3](https://doi.org/10.5194/amt-4-571-2011) describe heat and mass transfer in a thermodenuder and a 25 mm heating tube with a 6.3 mm cooling section. We borrow the diameters for a geometry check. The main tube uses a 25 mm bore throughout. For the narrower case we set cooling time to the heating time times $(6.3/25)^2$ to approximate the effect of an equal-length narrow section. This changes both radial transport and travel time. We prescribe temperature directly, without fitting a wall heat-transfer model.

The [tube calculation](../../../../studies/sharpe-graphitization/tube.py) follows annular streamlines along the tube. At each axial position all radii have the same temperature. For radius fraction $x$, speed relative to the flow mean is $2(1-x^2)$. We integrate the particle and gas balances along the mean travel time, dividing each local rate by the annulus’s relative speed. Neighboring annuli exchange vapor by Fickian diffusion with the same temperature-dependent diffusivity used for evaporation. We neglect radial particle transport and axial diffusion. Outlet means use volume-flow weights.

The fixed-composition temperature test gives a smaller reversal in the wide laminar tube. With a neutral wall, conversion raises retention from 0.471 to 0.577, a 10.59-point rise. Its evaporation rival falls from 0.670 to 0.571. Across all three wide-tube wall conditions the rise with conversion spans 10.59–10.85 points. This preserves the sign in the simulated tubes. A flow-weighted mean cannot be substituted into the single-path inequality.

An implicit backward differentiation solver closes the particle, gas, separator and wall budget to within $10^{-7}$ of inlet mass. Moving from 24 to 48 annuli changes individual fractions by less than 0.0017. At uniform speed with neutral walls the result agrees with the separate parcel solver to within 0.000002. At 45-fold dilution instead of sixteenfold, even the wide neutral laminar case gives a negative difference without removal (−5.9 points). A single tube calculation cannot establish a universal loading correction.

## A lower-loading test without a separator

At a much smaller concentration, even a generous upper bound on the number of vapor molecules that can reach a particle limits how much mass can return.
We repeated the same 400 nm comparison at **5 µg/m³**, about 124 particles/cm³ at the assumed density.
Neither run removes vapor deliberately.

| Predicted retention after cooling | 235 °C | 300 °C | Change in percentage points |
|---|---:|---:|---:|
| Evaporation with the 400 nm fit | 0.6260 | 0.5710 | −5.49 |
| Competing conversion | 0.4245 | 0.5674 | +14.28 |

*The same fitted parameters apply at this lower loading. Each parcel initially contains no parent vapor. These rows use zero wall loss.*

The [low-loading bound](bound.md) allows any irreversible vapor sink.
For the conversion example the limit on the rise from evaporation is 8.01 points.
It requires matching the inlet compositions within one point, a lower bound on molecular mass and density, and no vapor from the inlet or walls.
The margin in time is small. The rate comparison needs 7.10 of the 7.30 guaranteed hot seconds.
At 7 µg/m³ the predicted mass difference barely changes, but the required time rises to 7.44 seconds and the test is inconclusive. At 5 µg/m³, changing the gas loss coefficient on both paths from zero to 2 s⁻¹ changes the contrast by less than 0.001 percentage point. The assumed lack of outside vapor matters. Vapor released by a heated wall could supply more condensable material than the particles themselves.

## A practical sequence

Start with a single, well-mixed feed. Measure mass and composition at the actual inlet after size selection and dilution. Bracket the 300 °C run with two 235 °C runs to check drift. Remove multiply charged contaminants. Repeat a volatile standard, a stable seed and a carrier blank. Check the temperature history and residence-time distribution, including the cooldown. Quantify vapor removal at temperature and particle transmission independently. Check the assumed enthalpy and accommodation ranges with materials of known volatility. A standard alone cannot establish these properties for an unknown mixture. Then repeat the long run with the separator bypassed.

A large dependence on the bypass or wall condition would make vapor return a priority in the model. If the hotter run retains a large excess under verified conditions, test for newly absorbing carbon with [matched heating and imaging controls](evidence.md). If the inlet compositions or thermal paths cannot be bounded, report the loading and vapor responses directly and leave the model rejection open.

[Inspect the proof and uncertainty tests](bound.md) or [return to the main comparison](index.md).
