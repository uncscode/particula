---
theorySection: true
theorySymbols:
  z: local-height-above-sea-level@theory-15.3.1-p4
  w: local-upward-air-velocity@theory-15.3.1-p4
  v: local-fall-speed-through-air@theory-15.3.1-p4
  t: local-elapsed-time@theory-15.3.1-p4
  D: diameter@theory-15.3.1-p5
  ρ: local-drop-density@theory-15.3.1-p5
  g: local-gravitational-acceleration@theory-15.3.1-p5
  μ: local-air-viscosity@theory-15.3.1-p5
  C: local-slip-correction@theory-15.3.1-p5
  π: local-circle-constant@theory-15.3.1-p7
  K: local-knudsen-number@theory-15.3.1-p8
  λ: local-mean-free-path@theory-15.3.1-p8
  M: local-total-particle-mass@theory-15.3.2-p6
  A: local-horizontal-area@theory-15.3.2-p6
  B: local-mean-mass-column@theory-15.3.2-p6
  T: local-mass-decay-time@theory-15.3.2-p9
description: Separate the motion of air from particle settling and use observations of volcanic sulfate and wildfire smoke to tell spreading from removal.
---

# 15.3 Persistent layers and stratospheric smoke

<a id="theory-15.3"></a>
<a id="theory-15.3-fig1"></a>
![Wildfire smoke and volcanic sulfate start at the same height. Sunlight strikes the smoke, which rises above its dashed starting outline. Arrows show sulfate droplets settling below the volcanic layer.](../../images/stratospheric-layers/toc.svg)

<a id="theory-15.3-p1"></a>
The volcano has stopped supplying fresh gas. What keeps a thin layer of sulfate aloft for months? Suppose a laser measures the light scattered back from each height. A week later the average height, weighted by that light, is unchanged. Could every drop have been falling all week? Yes, if the air rose just as fast. Smoke particles settle too. When they absorb sunlight they can heat the surrounding air enough to carry them higher. To tell how long either layer will last, we need to follow what enters and leaves it. Even the average *optical depth*, a measure of how strongly particles weaken a direct beam of light, can halve while every particle remains.

## Knowledge graph

<a id="theory-15.3-fig2"></a>
![Three pockets of air rise while three particles remain level. Sunlit smoke can lift air, and size affects settling. Viewed from above, eight particles spread from one square into two. The average column halves with no loss. Neither height nor fading alone tells how much remains or for how long.](../../images/stratospheric-layers/graph.svg)

<a id="theory-15.3-p2"></a>
Each of the three dark dots starts inside a blue circle marking a little parcel of air. The air rises from the dashed circles to the solid ones. The dots stayed level, so they fell through the air. We could miss that separation completely by measuring only the height of the dots.

<a id="theory-15.3-p3"></a>
Now look down on the eight dots at the bottom. Count the particles above each square of ground. This count per unit area is the *number column*. When the particles spread over twice the area, the average column halves. The total amount in the patch, its *burden*, stays the same. If a patch of smoke also mixes with clean air, the same particles have more air to heat. That can slow the ascent.

<a id="theory-15.3-p4"></a>
Size helps set how fast particles fall and which ones leave first. Follow the two crossed arrows. Height alone cannot tell us how long particles will stay aloft. Fading alone cannot tell us how much remains.

<a id="theory-15.3.1"></a>
## 15.3.1 Cross-tropopause transport

### Where did the particles enter?

<a id="theory-15.3.1-p1"></a>
The *tropopause* marks the transition from the weather systems of the troposphere to the more stable air of the stratosphere. Its height changes with latitude and season. To decide whether an eruption or a fire sent material across it, compare the plume height with the local tropopause on the day of the event. Then check again downwind. A storm above a fire can leave smoke just below the boundary, close enough for later ascent to take it across.

<a id="theory-15.3.1-p2"></a>
Once across, where does the air go? In the large-scale circulation of the stratosphere, air rises slowly in the tropics, moves poleward and sinks at higher latitudes. Air entering the lowest part of the stratosphere outside the tropics can sink back into the troposphere within months. Material injected high in the tropics, above roughly 20 km, can travel through both hemispheres over years [[1]](#kremser "Kremser et al. (2016) · §2.1, author copy p. 6, Fig. 1 · Circulation paths and typical residence by injection region."). These are typical routes. The same starting altitude in two different seasons or at two different latitudes need not put air on the same route.

<a id="theory-15.3.1-p3"></a>
The [sulfate drops that form after an eruption](../chemistry/volcanic-sulfate.md#theory-15.2.1) have another way down. Gravity pulls them through the air. Before using a measured change in layer height to estimate how fast they fall, try to predict the direction they will move.

### Can a falling drop rise?

<a id="theory-15.3.1-p4"></a>
Follow the air that surrounds a drop at noon. By noon tomorrow that air might be 20 m higher. If the drop falls 20 m through it during the day, you will find the drop at its original altitude. In the [ash example](ash-fallout.md) we counted distance down to the yard. Here we measure height $z$ **upward** in metres. Call the vertical velocity of the air $w$, positive for ascent and negative for descent. The speed $v$ of settling through the air is positive downward. With time $t$ in seconds and speeds in m s⁻¹, the drop moves at

<a id="theory-15.3.1-eq1"></a>
[Equation 15.3.1.1](#theory-15.3.1-eq1)

$$
\frac{dz}{dt} = w-v .
$$

<a id="theory-15.3.1-p5"></a>
Which drops can the air carry higher? Try a sphere of diameter $D$ in metres and density $\rho$ in kg m⁻³. Let $g$ be gravitational acceleration in m s⁻² and $\mu$ the dynamic viscosity of air in Pa s. Air molecules travel farther between collisions at lower pressure. When that distance rivals the size of the drop, air slips past its surface more easily. The dimensionless slip correction $C$ increases the steady fall speed above its value for air that sticks to the surface [[2]](#fs "Flagan & Seinfeld (1988) · pp. 296, 298, Eqs. 5.13–5.14 and 5.18–5.20 · Slip and motion under gravity.").

<a id="theory-15.3.1-eq2"></a>
[Equation 15.3.1.2](#theory-15.3.1-eq2) · Slow settling of a dense sphere

$$
v = \frac{\rho g D^2 C}{18\mu} .
$$

<a id="theory-15.3.1-p6"></a>
Use this [settling law](../properties/drag-inertia-settling.md#theory-3.3.3-eq1) once drag balances weight, when drag grows in proportion to speed and the mass of air displaced is negligible. For the drops below, air weighs less than a thousandth as much as the same volume of solution. A fluffy soot cluster of the same width could have a different mass and drag.

<details class="theory-proof">
<summary>Show full derivation · Balance the weight of one drop against drag</summary>

<a id="theory-15.3.1-p7"></a>
Multiply the volume of the sphere by its density and by gravity to get its weight. At steady speed the upward drag equals that weight. Slip reduces the drag at a given speed by a factor of $C$. With $\pi$ the circle constant,

<a id="theory-15.3.1-eq3" tabindex="-1"></a>
[Equation 15.3.1.3](#theory-15.3.1-eq3)

$$
\frac{3\pi\mu D v}{C} = \frac{\pi D^3}{6}\rho g .
$$

<a id="theory-15.3.1-p8"></a>
Cancel the common factor $\pi D$ and solve for the speed to recover [Equation 15.3.1.2](#theory-15.3.1-eq2). To evaluate the slip correction, divide the mean distance between molecular collisions $\lambda$ by the drop radius. This gives the Knudsen number $K=2\lambda/D$. The fit used here is [[2]](#fs "Flagan & Seinfeld (1988) · p. 296, Eq. 5.13 and coefficients immediately below · Empirical slip correction.")

<a id="theory-15.3.1-eq4" tabindex="-1"></a>
[Equation 15.3.1.4](#theory-15.3.1-eq4)

$$
C=1+K(1.257+0.40e^{-1.10/K}) .
$$

<a id="theory-15.3.1-p9"></a>
At 220 K and 2,500 Pa, Particula gives a mean free path of 1.814 µm and a viscosity of 1.44 × 10⁻⁵ Pa s. For a 0.7 µm drop the slip correction is 9.19. With $g$ of 9.81 m s⁻² and density 1,600 kg m⁻³, we get 0.000273 m s⁻¹. Multiply by 86,400 seconds per day to get about 24 m per day. Ignoring slip would give only 2.6 m per day.

</details>

### Which way does the drop go?

<a id="theory-15.3.1-p10"></a>
Keep the air rising at 20 m per day. Give the drops the same density as in our sulfate example, 1,600 kg m⁻³. Compare thin stratospheric air at 2,500 Pa with air at 100,000 Pa. We hold both samples at 220 K to isolate the effect of pressure. The second sample has nearly sea-level pressure but is far colder than typical air at the surface. Give Particula the physical **radius** in metres. The program reports both speeds in metres per day. A minus sign in the last column means the drop sinks relative to the ground.

```python
import particula as par

air_rise = 20.0  # m/day, upward
for pressure in (2500, 100000):  # Pa
    print(f"Pressure {pressure} Pa")
    for diameter in (0.4, 0.7, 1.0):  # µm
        speed = par.particles.get_particle_settling_velocity_via_system_state(
            particle_radius=diameter * 0.5e-6,  # m
            particle_density=1600.0,  # kg/m³
            temperature=220.0,  # K
            pressure=pressure,
        )
        fall = speed * 86400  # m/day
        rise = air_rise - fall
        print(f"{diameter:.2f} µm  fall {fall:.2f}  net {rise:+.2f}")
```

```text
Pressure 2500 Pa
0.40 µm  fall 13.07  net +6.93
0.70 µm  fall 23.56  net -3.56
1.00 µm  fall 34.69  net -14.69
Pressure 100000 Pa
0.40 µm  fall 1.08  net +18.92
0.70 µm  fall 2.98  net +17.02
1.00 µm  fall 5.83  net +14.17
```

<a id="theory-15.3.1-fig1"></a>
![Net upward speed versus diameter in air rising 20 m per day. From 0.2 to 1.2 µm the solid curve at 2,500 Pa falls from +13.6 to −22.5 m per day. It crosses zero near 0.60 µm. The dashed curve at 100,000 Pa stays positive, falling from +19.7 to +11.8 m per day.](../../images/stratospheric-layers/drift.svg)

<a id="theory-15.3.1-p11"></a>
**Figure 15.3.1.1.** In air rising 20 m per day at 220 K, the diamond marks a drop about 0.60 µm across that stays level like the dots in the [knowledge graph](#theory-15.3-fig2). At 2,500 Pa it falls through the air as fast as the air rises. Follow the dotted line at 0.7 µm. The drop sinks 3.56 m per day at 2,500 Pa but rises 17.02 m per day at 100,000 Pa. All drops have density 1,600 kg m⁻³. The six circles mark the program results. Each curve compares different sizes at one pressure.

<a id="theory-15.3.1-p12"></a>
Start the 0.4 and 1.0 µm drops side by side at 2,500 Pa. In one day the smaller rises 6.93 m and the larger sinks 14.69 m. They end up **21.62 m apart**. Now start the larger drop 40 m above the smaller. The same motion brings them closer, leaving the larger drop just 18.38 m above the smaller. Settling can thicken a layer or briefly narrow it, depending on where each size starts.

<a id="theory-15.3.1-p13"></a>
Why does the larger drop fall only 2.7 times as fast through the air when the factor $D^2$ alone would give 6.25? Slip helps the smaller drop more. To make both rise, change `air_rise` to `40.0`. At 2,500 Pa the larger now rises 5.31 m per day. Both drops get the same extra lift, so the smaller still gains 21.62 m on the larger in a day, whichever starts higher.

### How fast did the Hunga signals separate?

<a id="theory-15.3.1-p14"></a>
The eruption of Hunga Tonga–Hunga Ha’apai in January 2022 supplied a way to track the air. It injected water vapor alongside the material that formed the aerosol. Water vapor travels with the air. A satellite laser instrument, CALIOP, measured [light scattered back by particles](../measurements/elastic-lidar.md#theory-10.27.1-p3) at different heights. A separate instrument, the Microwave Limb Sounder, measured water vapor. First check [which heights the laser can resolve](../measurements/column-representativeness.md#theory-10.4.2-p1). For each profile, imagine balancing the excess signal on a fingertip. The balance point gives a weighted mean height, the *centroid*.

<a id="theory-15.3.1-p15"></a>
Read the two heights between 14° and 6° south in Martinsson and colleagues’ Figure 5e [[3]](#martinsson "Martinsson et al. (2025) · §4, Fig. 5e, right axis · Aerosol and water heights and settling fit."). From 18 February to 30 September 2022, about 224 days, the centroid of the aerosol laser signal dropped from roughly 23.5 to 21.7 km. That gives **8 m per day downward**. The water rose from about 23.8 to 26.4 km, nearly 12 m per day upward. The **gap widened by about 20 m per day**. In our example 20 m per day was the air speed. Here we can use the rise of the water as $w$ only if it follows the air around the drops. Taking the laser centroid as $z$, [Equation 15.3.1.1](#theory-15.3.1-eq1) gives $v = w - dz/dt$, or about 12 − (−8) = 20 m per day. That estimate requires the same particles to contribute in the same proportions to the signal. These are rounded averages from the graph. The authors used changes from week to week.

<a id="theory-15.3.1-p16"></a>
How long did the water trace the air around the drops? On maps spanning the tropics and southern subtropics, Legras and colleagues saw the layers separate by early June. They also used weather data to estimate air motion in two latitude bands, including 5°–15° south [[4]](#legras "Legras et al. (2022) · pp. 14958, 14960–14961 and 14966, Figs. 2–3 and Appendix A3 · Layer separation and wind corrections."). Our average extends through September. If the layers separated on the same schedule at 6°–14° south, then for about half our comparison the water could have traced different winds from those around the particles. A wind blowing part of a layer out of the latitude band can move the balance point even if every particle stays level.

<a id="theory-15.3.1-p17"></a>
Treating water as the air tracer, Martinsson and colleagues fitted the settling speed of a sphere 1.1 µm across with density 1,000 kg m⁻³. A denser sphere can fall just as fast at a smaller diameter. At densities of 1,500 to 2,000 kg m⁻³ they inferred physical diameters of about 0.81 to 0.62 µm [[3]](#martinsson "Martinsson et al. (2025) · §4, pp. 10684–10685 · Equivalent aerodynamic diameter and density sensitivity."). This fit uses the motion itself. We need another way to check the size.

<a id="theory-15.3.1-p18"></a>
In January, balloons over La Réunion carried instruments that counted particles by the light each scattered. In the wet layer at 25–28 km, the number distribution peaked near 0.56 µm in diameter [[5]](#asher "Asher et al. (2023) · p. 2, Fig. 1, and pp. 5–6, Methods · Optical sizing, assumed acid solution and possible mixed particles."). That peak lies just below the fitted range of 0.62–0.81 µm. The most numerous size need not dominate the laser signal. The team assumed sulfuric acid and water for the optical calculation. Salt or ash could also have been present.

<a id="theory-15.3.1-p19"></a>
Use `(0.56,)` in the diameter loop. Run `air_rise` first at `20.0` and then at `12.0`, the approximate rise of the water. At 2,500 Pa the drop falls through the air at 18.59 m per day in both runs. Relative to the ground it rises 1.41 m per day in the first and **sinks 6.59 m per day** in the second.

<a id="theory-15.3.1-p20"></a>
How much does pressure matter? The laser tracked a lower layer than the balloons sampled, where we would expect higher pressure. Replace `2500` with `4000` as a test, keeping the air rise at 12 m per day. The drop now falls through the air at only 12.01 m per day and nearly holds its height. At this pressure, settling alone would account for only 12 of the roughly 20 metres by which the gap widened each day. Before inferring a larger drop, we would need to check the pressure along its path and whether the water still traced the same air.

<a id="theory-15.3.2"></a>
## 15.3.2 Heating, lofting and residence

### Did the fire lift smoke all the way?

<a id="theory-15.3.2-p1"></a>
So far we have treated the motion of the air as given. Smoke can change it. A fire can drive a thunderstorm, called a *pyrocumulonimbus*. Its updraft can carry smoke across the tropopause in one burst. Over southeastern Australia the storms of 29–31 December 2019 put smoke on both sides of the boundary. Much of the smoke from a second outbreak on 4 January 2020 initially stopped below it. Large amounts crossed over the following weeks. Friberg and colleagues tracked one layer as it crossed gradually over one to two weeks [[6]](#friberg "Friberg et al. (2023) · Figs. 7–8, 11 and discussion · Two pulses and timing of entry."). An observer who saw only the later plume could easily overestimate how high the storm reached. The [injection profile](plume-rise.md#theory-13.2.2-p2) describes where smoke mass leaves the plume. Here we can follow one patch long after release.

<a id="theory-15.3.2-p2"></a>
One exceptionally dense patch from the first outbreak stayed together for over three months. Satellite laser profiles showed the top rising from about 17 to 36 km between January and early April 2020. The top climbed about 200 m per day on average, ten times the air speed in our drop example. Weather analyses put the center of the rotating air that held it together at about 16 km initially and 33 km by the end. Carbon monoxide, a gas produced in fires, rose with the patch [[7]](#khaykin "Khaykin et al. (2020) · Author manuscript, pp. 4–5 and Fig. 5a, c · Laser profiles, carbon monoxide and vortex height."). That gas helps identify the air.

<a id="theory-15.3.2-p3"></a>
How could the patch keep climbing after the storm ended? Dark particles absorb sunlight and transfer heat to the air. At the same pressure, warmer air is less dense. It rises until it meets air of similar density. If the smoke stays concentrated and keeps absorbing light, the warming can continue as the patch rises. Mixing in clean air spreads the heating over more air and can weaken the ascent.

<a id="theory-15.3.2-p4"></a>
Air expands and cools as it rises. To check for heating, compare temperatures after bringing each parcel to the same pressure without adding heat. This adjusted temperature, the *potential temperature*, rose by about 6 K per day in the vortex analysis [[7]](#khaykin "Khaykin et al. (2020) · Author manuscript, p. 5 and Fig. 7a · Potential temperature trend and inferred heating."). The rise indicates heating, likely from smoke absorbing sunlight. Which particles absorbed it? Infrared spectra of Australian smoke revealed oxygen-bearing organic groups in the particles and water adsorbed on their surfaces [[8]](#bernath "Bernath et al. (2022) · Conference abstract FC03, p. 288 · Infrared signatures of Australian smoke particles."). Those signatures identify material in the smoke but leave the contribution of black carbon to heating this patch uncertain. We should also be careful about generalizing from one spectacular climb. A dense patch is much easier to follow than smoke that disperses.

### What would count as loss?

<a id="theory-15.3.2-p5"></a>
If smoke leaves the air above a town, the town has lost smoke. If it simply blows to the next town, the stratosphere has lost none. Choose the boundary before counting losses. For the whole stratosphere, particles returning across the tropopause count as an exit. For a layer defined by two heights, crossing either height can count even when the particles remain in the stratosphere.

<a id="theory-15.3.2-p6"></a>
Give each of the eight dots in the [knowledge graph](#theory-15.3-fig2) the same mass. Now doubling the area halves the mass per square metre as well as the number per square metre. Let $M$ be the total mass of particles in the patch, its mass burden in kilograms. Let $A$ be the horizontal area in square metres. The mean column mass $B$ in kg m⁻² is

<a id="theory-15.3.2-eq1"></a>
[Equation 15.3.2.1](#theory-15.3.2-eq1)

$$
B = \frac{M}{A}.
$$

<a id="theory-15.3.2-p7"></a>
Start with 1,000 kg over 1,000 km², or 1 mg per square metre. If the area doubles and the mass stays fixed, we get 0.5 mg per square metre. Losing half the mass at fixed area gives exactly the same result. If the extinction cross section per kilogram stays the same at the measured wavelength, the average [optical depth](../chemistry/volcanic-sulfate.md#theory-15.2.2-eq1) halves in both cases. Changes in size or composition can break even that link.

<a id="theory-15.3.2-p8"></a>
Return to the eight dots. Imagine the second square was there from the start, empty. Average over both squares and you get four dots per square both times. Spreading inside a fixed region cannot lower its mean column if we sample the whole region and keep all the mass inside. Now follow the changing footprint instead. If the column drops to 0.5 mg per square metre while the patch grows to 1,500 km², multiplying the two gives 750 kg. Only a quarter of the original mass has gone.

<a id="theory-15.3.2-p9"></a>
Suppose no new particles enter or grow, and the patch loses a constant fraction of its mass per unit time. This is exponential decay. The *e-folding time* $T$ is the time for total mass to fall to about 37% of its starting value. Half the mass remains after $T \ln 2$, about 0.69 times $T$. If the area doubles over one full e-folding time, the column falls to about 18% of its starting value.

<details class="theory-proof">
<summary>Show full derivation · Separate spreading from removal</summary>

<a id="theory-15.3.2-p10"></a>
The mass loss rate is $M/T$. Divide the rate of change of mass by the mass and integrate from time zero to time $t$. Use the same time units for $t$ and $T$.

<a id="theory-15.3.2-eq2" tabindex="-1"></a>
[Equation 15.3.2.2](#theory-15.3.2-eq2)

$$
\begin{aligned}
\frac{1}{M}\frac{dM}{dt} &= -\frac{1}{T},\\
\ln\frac{M(t)}{M(0)} &= -\frac{t}{T},\\
\frac{B(t)}{B(0)} &= e^{-t/T}\frac{A(0)}{A(t)} .
\end{aligned}
$$

<a id="theory-15.3.2-p11"></a>
The last line follows by dividing the two column masses using [Equation 15.3.2.1](#theory-15.3.2-eq1). The mass halves when $t=T\ln 2$, about 0.693 times the e-folding time, however the area changes. At fixed area the mean column halves at the same time. When the area changes, measure it as well as the column to recover the mass.

</details>

### How fast did the smoke signal fade?

<a id="theory-15.3.2-p12"></a>
For the first Australian outbreak, Friberg and colleagues followed the extra optical depth above 14 km between 20° and 80° south. After subtracting the background they fitted a rapidly fading component with a half-life of 10 ± 2 days [[6]](#friberg "Friberg et al. (2023) · §3.7, p. 12565, and Fig. 9b on p. 12566 · Early decline of first-event optical depth."). For exponential decay, divide the half-life by $\ln 2$. The fast component of the **optical depth** therefore has an e-folding time of about 14 days. This need not be the mass decay time $T$. The authors propose that sunlight broke down organic material in the particles. The laser signal alone cannot tell us how much material was lost that way and how much moved outside the region.

<a id="theory-15.3.2-p13"></a>
Over Punta Arenas in southern Chile, the 532 nm optical depth faded much more slowly. Ohneiser and colleagues used a ground-based laser to sample heights of 13–30 km. They excluded the first 60 days because the signal fluctuated strongly. Their fit to days 60–560 gave an optical e-folding time of **about 20 months**. Table 3 gives an uncertainty of ±1 month and the text gives ±2 months. The fit spans only about 16 months, so the researchers inferred the rate without watching a full e-fold decline. After subtracting background aerosol and sulfate from the Ulawun eruption, they obtained an optical e-folding time of 19 ± 1 months [[9]](#ohneiser "Ohneiser et al. (2022) · pp. 7431–7432, Fig. 10 and Table 3 · Altitude limits, fitting period and background sensitivity."). The correction made little difference. The station sampled only the smoke that passed overhead.

<a id="theory-15.3.2-p14"></a>
Which outbreak dominated the later signal? In the broader satellite record, Friberg and colleagues attributed 80–90% of the smoke signal six months after injection to the second outbreak [[6]](#friberg "Friberg et al. (2023) · p. 12567 and Fig. 9a · Estimated share of the second outbreak after six months."). The 14-day estimate describes the fast decline of part of the first plume’s signal. The 20-month estimate describes a later local record. Neither gives the lifetime of all the smoke.

<a id="theory-15.3.2-p15"></a>
A comparison with volcanoes shows why labels can mislead. Look at the 750 nm records in Figure 6A-2 of the 2022 ozone assessment [[10]](#wmo "WMO (2022) · Ch. 6, p. 374, Fig. 6A-2, right panel · Changes in stratospheric optical depth between 20° and 82° in each hemisphere."). From roughly day 100 to day 300, both the extra optical depth from the 2017 Canadian fires and that from the 2015 Calbuco eruption fell to about a quarter or less of their day 100 values. The Raikoke volcanic signal retained a little under half. Starting at day 100 misses any rapid early loss. These are broad readings of curves from different seasons and hemispheres. They cannot rank the lifetimes of smoke and sulfate by composition alone.

### Back to the level layer

<a id="theory-15.3.2-p16"></a>
Slowly rising air can keep sulfate drops aloft long after the volcano stops supplying gas. Sunlit smoke can help lift the air itself. To test for settling, follow an air tracer while it still overlaps the particles. To check for loss, map the full layer and measure how its particles change.

> A level layer can be full of falling particles. A fading layer may have lost none.

<a id="theory-15.3.2-p17"></a>
Suppose some particles remain aloft in the cold of a polar winter. [What can happen on their surfaces there?](../chemistry/polar-ozone-particles.md#theory-15.4.1)

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="kremser"></a>
[1] S. Kremser and others (2016). Stratospheric aerosol—Observations, processes, and impact on climate. *Reviews of Geophysics* 54, 278–335. [doi:10.1002/2015RG000511](https://doi.org/10.1002/2015RG000511). §2.1, author copy p. 6 and Fig. 1. Return to [circulation](#theory-15.3.1-p2).

<a id="fs"></a>
[2] R. C. Flagan and J. H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice-Hall. [Caltech record](https://authors.library.caltech.edu/records/ct9b4-4jj24). Pp. 296 and 298, Eqs. 5.13–5.14 and 5.18–5.20. Return to [drag](#theory-15.3.1-p5) or [the slip correction](#theory-15.3.1-p8).

<a id="martinsson"></a>
[3] B. G. Martinsson, J. Friberg and M. K. Sporre (2025). Stratospheric aerosol formed by intense volcanism–sea interaction during the 2022 Hunga Ha’apai eruption. *Atmospheric Chemistry and Physics* 25, 10677–10690. [doi:10.5194/acp-25-10677-2025](https://doi.org/10.5194/acp-25-10677-2025). §4 and Fig. 5e. Return to [the height record](#theory-15.3.1-p15) or [the size estimate](#theory-15.3.1-p17).

<a id="legras"></a>
[4] B. Legras and others (2022). The evolution and dynamics of the Hunga Tonga–Hunga Ha’apai sulfate aerosol plume in the stratosphere. *Atmospheric Chemistry and Physics* 22, 14957–14970. [doi:10.5194/acp-22-14957-2022](https://doi.org/10.5194/acp-22-14957-2022). Pp. 14958, 14960–14961 and 14966, Figs. 2–3 and Appendix A3. Return to [the tracer limitation](#theory-15.3.1-p16).

<a id="asher"></a>
[5] E. Asher and others (2023). Unexpectedly rapid aerosol formation in the Hunga Tonga plume. *Proceedings of the National Academy of Sciences* 120, e2219547120. [doi:10.1073/pnas.2219547120](https://doi.org/10.1073/pnas.2219547120). P. 2, Fig. 1, and pp. 5–6, Methods. Return to [the balloon measurements](#theory-15.3.1-p18).

<a id="friberg"></a>
[6] J. Friberg, B. G. Martinsson and M. K. Sporre (2023). Short- and long-term stratospheric impact of smoke from the 2019–2020 Australian wildfires. *Atmospheric Chemistry and Physics* 23, 12557–12570. [doi:10.5194/acp-23-12557-2023](https://doi.org/10.5194/acp-23-12557-2023). Figs. 7–9 and 11, pp. 12563–12567. Return to [entry](#theory-15.3.2-p1), [early decay](#theory-15.3.2-p12) or [the second outbreak](#theory-15.3.2-p14).

<a id="khaykin"></a>
[7] S. Khaykin and others (2020). The 2019/20 Australian wildfires generated a persistent smoke-charged vortex rising up to 35 km altitude. *Communications Earth & Environment* 1, 22. [doi:10.1038/s43247-020-00022-5](https://doi.org/10.1038/s43247-020-00022-5). [Author manuscript](https://arxiv.org/abs/2006.07284), pp. 4–5 and Figs. 5 and 7. Return to [the rising patch](#theory-15.3.2-p2) or [heating](#theory-15.3.2-p4).

<a id="bernath"></a>
[8] P. F. Bernath, C. Boone and J. Crouse (2022). Wildfire smoke destroys stratospheric ozone. International Symposium on Molecular Spectroscopy, [conference abstract](https://isms.illinois.edu/2022/schedule/2022_Abstract_Book.pdf#page=149). Abstract FC03, p. 288. Return to [smoke composition](#theory-15.3.2-p4).

<a id="ohneiser"></a>
[9] K. Ohneiser and others (2022). Australian wildfire smoke in the stratosphere: the decay phase in 2020/2021 and impact on ozone depletion. *Atmospheric Chemistry and Physics* 22, 7417–7442. [doi:10.5194/acp-22-7417-2022](https://doi.org/10.5194/acp-22-7417-2022). Pp. 7431–7432, Table 3 and Fig. 10. Return to [the later record](#theory-15.3.2-p13).

<a id="wmo"></a>
[10] World Meteorological Organization (2022). *Scientific Assessment of Ozone Depletion: 2022*. Global Atmosphere Watch Report 278. [Chapter 6, p. 374, Fig. 6A-2](https://csl.noaa.gov/assessments/ozone/2022/downloads/2022OzoneAssessment.pdf#page=384). Return to [the comparison with volcanoes](#theory-15.3.2-p15).
