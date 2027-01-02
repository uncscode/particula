# Two smoke models match evaporation but predict 51% and 19% vapor uptake

![Both models release 49% of a particle dose in 15 minutes. The model with all host mass mobile takes up 51% of a vapor dose. The one with 60% mobile takes up 19%.](../../../images/xie-matrix/toc.svg)

How much of a smoke tracer stays on particles as a plume disperses? Slow evaporation can mean that a compound favors particles or that some of it cannot escape. We tested these explanations in Particula using a volatility estimate for a heated Douglas fir sample from [Xie et al. (2026)](https://doi.org/10.1073/pnas.2614944123) and a liquid reference for levoglucosan, a marker of biomass burning. At 298 K and 5 µg/m³ of dry organic aerosol, two models gave **the same evaporation curve**. Both released 49% of a uniform particle dose in 15 minutes. Starting the tracer in air separated them. The model with all the organic mass available for exchange took up 51% of the vapor dose. The model with only 60% available took up 19%.

If slow particles already contain more tracer per gram, even measuring both directions can mislead. We would measure the source gas fraction first, then test vapor uptake at fixed humidity before changing the volatility used in a smoke model.

## Heated mixtures give lower apparent volatility than the pure standard

Xie and colleagues asked how the surrounding material changes a compound’s tendency to evaporate. They followed the molecular formula of levoglucosan, C₆H₁₀O₅, during rapid heating. They estimated the effective saturation concentration ($C^*$, in µg/m³) from the desorption signal. Across 13 pyrolysis samples these apparent $C^*$ values at 298 K range from 0.576 to 501 µg/m³. We reproduced the Figure 2A markers from the workbook to within 0.016 log units. The pure standard gives about 11,700 µg/m³, roughly 900 times a [thermodenuder estimate for liquid levoglucosan](https://doi.org/10.1021/es302276t).

In separate WRF-Chem sensitivity runs, the authors reduced the volatility of biomass-burning products by factors of 10, 100 and 1,000. The model predicted more organic aerosol downwind. How much of the heated-sample contrast should carry over to suspended particles?

Two quartz filters give similar values of 4.79 µg/m³ for Douglas fir (W1c) and 5.25 µg/m³ for medium-density fiberboard (F11). Yet 20 of their 44 other shared formulas differ by more than a factor of ten. The filters came from different facilities. [A 767-fold contrast for a second formula](tracers.md) illustrates how compounds with the same formula could mimic a matrix effect. Heating could also break down larger molecules into the measured tracer.

## A uniform start reveals a difference in uptake

How much tracer would partition into suspended particles at equilibrium? We write $K$ for the model’s equilibrium $C^*$ (µg/m³) in a fully accessible host. We use the dry mass of absorbing organic aerosol per volume of air, $M_{\rm OA}$, to calculate the fraction of tracer in particles

$$
f_p=\frac{M_{\rm OA}}{M_{\rm OA}+K}.
$$

At the same host mass, **lower $K$ puts more tracer in particles**. Using a heated sample’s apparent $C^*$ as $K$ is an assumption we can test.

The two curves describe alternative models of **one hypothetical aerosol** at $M_{\rm OA}=5$ µg/m³. In the first, we set $K$ to the Douglas fir estimate of 4.79 µg/m³ and let all particles exchange tracer. In the second, we set $K$ to the liquid reference of 13 µg/m³, made 40% of the mass inaccessible and adjusted the transfer probability at the particle surface to match release. We chose the 60% mobile fraction to construct this comparison.

![The release curves coincide. The aerosol with lower K takes up 51% of a vapor dose in 15 minutes and the partly blocked aerosol takes up 19%.](../../../images/xie-matrix/pulses.webp)

*Simulated pulses in a closed chamber at 298 K with 200 nm particles. Each curve shows the fraction of the initial dose that reaches the opposite phase. The release experiment starts with tracer distributed in proportion to particle mass. The uptake experiment starts entirely in air.*

**Where did the rest of the dose go?** Imagine two separate injections of 100 units into the partly blocked aerosol. Starting on particles, about 49 units reach the gas and 51 stay on particles. Starting in air, only 19 reach particles and 81 stay in the gas. In the first run, about 40 of the 51 remaining units started in particles that cannot exchange. In the second run, that same material starts empty and cannot collect vapor. The [two pulse records](replay.md#check-the-two-doses-without-a-simulation) let you check each balance separately.

We then diluted the aerosol from 5 to 1.38 µg/m³ over three hours, giving each model its own equilibrium amount of initial vapor. After correcting for dilution, the two retain 44.5% and 59.3% of their initial particle tracer. The partly blocked aerosol begins with more vapor available to return to particles. Counting **all** initial tracer in the denominator reverses the ranking to 22.7% and 16.5%. [The transport calculation](transport.md) explains why the source gas fraction matters.

## An enriched start can make both pulses agree

In a second comparison both aerosols contain separate populations of fast and slow particles. We match the initial tracer inventories in vapor, fast particles and slow particles. This requires enriching the slow particles of the higher-$K$ aerosol. While the slow particles stay completely closed, both pulses and the dilution forecasts match exactly. With slow diffusion at a viscosity of $3\times10^8$ Pa s, the pulse signals differ by up to 3.75 percentage points in a closed chamber.

![The two simulations retain 79.6% and 75.0% with slow diffusion throughout. Faster diffusion for the final hour lowers those values to 44.5% and 19.2%.](../../../images/xie-matrix/access.webp)

*Both panels use the same initial tracer inventories and the same three-hour dilution. Shading marks the hour of faster diffusion inside the slow particles. Each curve tracks particle tracer per unit of conserved diluent relative to its starting value. Both partition constants stay fixed.*

When the slow particles become permeable, the two populations approach their different equilibrium fractions. They retain 22.7% and 9.8% of the **total** dose. Letting their partition constants converge as the particles soften nearly erases the difference. [The accessibility test](access.md) shows how preparation history and changes in affinity can even reverse the result.

## A vapor pulse tests capacity more readily than ideal mixing

First check the thermal calibration. We applied the cited peak-pressure estimate literally to the 1,418 records containing only carbon, hydrogen and oxygen. In 251 cases the inferred peak lies above the maximum temperature of the ramp. [The temperature audit](measurement.md) explains why the original peak records matter. [An oil and its evaporated residue](oil.md) expose a separate problem with using ion signals to measure molecular loss.

Then introduce labeled vapor into a stable, label-free aerosol. Start collecting both phases before injection and compare their time-integrated signals. If dry host mass stays below 11 µg/m³ and exchange is stationary, a reliable excess in particles would exclude bulk absorption alone with $K\ge11$ µg/m³, even when walls remove vapor. Water absorption or surface binding can also raise that signal.

In the [chamber design](experiment.md), 16 preparations give 87% simulated power to detect the fiberboard scenario against that limit. Allowing for the number of solvent molecules and a little water lowers power to 36% for a test of ideal absorption. Both calculations assume a shared calibration standard deviation of 1% of dose per channel and a combined score bias within ±3% of dose. [Missing a minute](pulse.py) can change the sign of the signal.

In [aircraft observations](field.md), the particle tracer relative to carbon monoxide fell to 68.4% of its cold value during one descent. The liquid scenario predicts 68.3%. Across 53 other crossings, instrument timing and control tracers undermine a firm assignment. We would keep distinct transport and volatility scenarios for now. A positive vapor test under verified dry conditions would justify revisiting the assumed tracer capacity. Applying one correction to total organic aerosol would require evidence across compounds.

[Reproduce the study and download the data](replay.md)
