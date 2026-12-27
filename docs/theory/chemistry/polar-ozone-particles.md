---
theorySection: true
theorySymbols:
  τ: local-vertical-optical-depth@theory-15.4.1-p2
  r: radius@theory-15.4.1-p3
  π: local-circle-constant@theory-15.4.1-p3
  Q: local-extinction-efficiency@theory-15.4.1-p3
  H: local-layer-thickness@theory-15.4.1-p4
  n: local-number-concentration@theory-15.4.1-p4
  S: local-surface-area-density@theory-15.4.1-p4
  c: local-mean-molecular-speed@theory-15.4.1-p7
  γ: local-uptake-probability@theory-15.4.1-p7
  k: local-loss-rate-coefficient@theory-15.4.1-p7
  Δ: local-global-optical-depth-increase@theory-15.4.2-p5
  E: local-forcing-efficiency@theory-15.4.2-p5
  F: local-aerosol-forcing@theory-15.4.2-p5
description: Compare layers that dim green light equally to see why ozone loss and cooling require different measurements.
---

# 15.4 Polar chemistry and radiative perturbations

<a id="theory-15.4"></a>
<a id="theory-15.4-fig1"></a>
![Two equally bright beams cross layers above polar ice and emerge equally dimmed. About 27 small drops in one layer stand for each drop of twice the radius in the other. The smaller drops offer nearly seven times the surface.](../../images/polar-ozone-particles/toc.svg)

<a id="theory-15.4-p1"></a>
What happens on the surfaces of particles that [stay aloft](../dynamics/stratospheric-layers.md#theory-15.3.2-p17) through an Antarctic winter? A layer of wildfire smoke and a layer of volcanic sulfate can weaken a beam of light by the same amount. Would they also destroy the same amount of ozone or cool Earth equally? To isolate the effect of size, try two layers of the same material. Change the drop radius and adjust the number of drops to keep the dimming equal. Make the layers equally thick and imagine a gas molecule moving inside each one. It can strike a drop anywhere on its surface. Light interacts with the drop in a different way. We can match the dimming and still give the molecule nearly seven times as much surface to strike.

## Knowledge graph

<a id="theory-15.4-fig2"></a>
![Equal dimming of a green beam tells us neither ozone loss nor the change in Earth’s energy balance. About 27 small drops match one large drop and offer 6.7 times the surface. Particle size, number and composition affect both outcomes. Cold surfaces can activate chlorine that drives ozone loss when sunlight returns. Scattering, absorption, infrared radiation and atmospheric adjustments affect the energy balance.](../../images/polar-ozone-particles/graph.svg)

<a id="theory-15.4-p2"></a>
The drops in the top row scatter green light at 550 nm without absorbing it. Replace one drop of radius 200 nm with about 27 drops of radius 100 nm and the direct beam stays just as bright. The drawing exaggerates the dimming and rounds the count. The smaller drops offer 6.7 times as much surface in each cubic metre when both layers have the same thickness. Both arrows lead from that comparison. The slashes mean that equal dimming alone answers neither question.

<a id="theory-15.4-p3"></a>
Start at the bottom of the map. Particle size, number and composition matter on both sides. Follow the left arrow up to see what happens when gases meet a particle. Cold particles can bring together two gases that store chlorine and release chlorine in a form that sunlight can split apart. Follow the right arrow up to see where the light goes. A particle can send light back toward space, scatter it toward the ground or absorb it. All three can take light out of a narrow beam.

<a id="theory-15.4.1"></a>
## 15.4.1 Cold cloud surfaces and ozone chemistry

### How closely did smoke and volcanic sulfate match at 750 nm?

<a id="theory-15.4.1-p1"></a>
The 2015 Calbuco eruption and the 2019–2020 Australian fires each raised stratospheric optical depth about 0.0067 above background at their peaks. Compare the curves in the right panel of Figure 6A-2 in the 2022 ozone assessment [[1]](#wmo "WMO (2022) · p. 374, Fig. 6A-2 · Southern Hemisphere optical depths."). The graph tracks dimming at 750 nm averaged between 20° and 82° south. Count days from each event. Smoke peaks near 0.0068 on day 42. By day 98 it has fallen to about 0.0054, just as Calbuco reaches about 0.0067. The shaded ranges at the peaks overlap. The two peaks came in different seasons.

<a id="theory-15.4.1-p2"></a>
Optical depth $\tau$ measures how strongly a layer removes light from a direct beam. It has no units. A vertical beam retains a fraction $\exp(-\tau)$ of its original intensity after crossing the layer. The real layers differed in makeup as well as timing. To isolate size, set both events aside. Give two uniform layers the same vertical optical depth of 0.01 at 550 nm. Both transmit about 99% of the green beam. Fill each with a single size of spherical drop.

### How much surface can a molecule hit?

<a id="theory-15.4.1-p3"></a>
A sphere of radius $r$ in metres presents a disc of area $\pi r^2$ to the beam, where $\pi$ is the circle constant. Multiply the disc area by the dimensionless *extinction efficiency* $Q$ to get the effective area for removing light. This area depends on how the wave scatters and how much light the particle absorbs [[2]](#bh "Bohren and Huffman (1983) · pp. 80 and 103–104 · Extinction cross section and efficiency."). A light wave can interact with a drop beyond its geometric shadow, so $Q$ can exceed one. In the [sulfate example](volcanic-sulfate.md#theory-15.2.2-eq2) we knew the number of drops and found the dimming. Now work backwards.

<a id="theory-15.4.1-p4"></a>
Let $H$ be the thickness of the layer in metres and $n$ the number of drops per cubic metre. For drops that scatter independently, multiply the count above a square metre, $nH$, by the effective area per drop, $Q\pi r^2$, to get optical depth. Multiply $n$ by the curved area of one sphere, $4\pi r^2$, to get the *surface area density* $S$ in m² per m³. Combining the two gives

<a id="theory-15.4.1-eq1"></a>
[Equation 15.4.1.1](#theory-15.4.1-eq1)

$$
S = \frac{4\tau}{H Q} .
$$

<details class="theory-proof">
<summary>Show full derivation · Count the same spheres with light and with gas</summary>

<a id="theory-15.4.1-p5"></a>
Above each square metre of ground sit $nH$ drops. Each contributes its effective area to extinction. For the surface in a cubic metre, count only $n$ drops and use the whole sphere.

<a id="theory-15.4.1-eq2" tabindex="-1"></a>
[Equation 15.4.1.2](#theory-15.4.1-eq2)

$$
\begin{aligned}
\tau &= nH Q\pi r^2,\\
S &= n\,4\pi r^2,\\
\frac{S}{\tau} &= \frac{4}{H Q}.
\end{aligned}
$$

<a id="theory-15.4.1-p6"></a>
The last step requires positive optical depth. For a mixture, add the contributions from each size before dividing. This replaces $Q$ by an average weighted by each group’s share of the total surface.

</details>

<a id="theory-15.4.1-p7"></a>
The number of drops cancels when we divide the surface area density by the optical depth. At the same optical depth and thickness, only $Q$ can make the surfaces differ. Drops that remove less light for their disc area need more total surface to dim the beam equally. How fast can that surface remove a gas? Let the gas molecules move in all directions with mean speed $c$ in m s⁻¹. Let $\gamma$ be the fraction of collisions that remove a molecule from the gas. Assume the surface stays reactive and gas can reach it without significant depletion nearby. The loss rate per molecule $k$, in s⁻¹, is [[3]](#sp "Seinfeld and Pandis (2016) · p. 83, Eqs. 3.36–3.38 · Collision flux and uptake.")

<a id="theory-15.4.1-eq3"></a>
[Equation 15.4.1.3](#theory-15.4.1-eq3)

$$
k = \frac{\gamma c S}{4} .
$$

<details class="theory-proof">
<summary>Show full derivation · Where the factor of four goes</summary>

<a id="theory-15.4.1-p8"></a>
Think of a molecule travelling in a straight line past stationary drops. Its centre must pass within one drop radius for a collision. Each metre of travel sweeps out a cylinder with the drop’s projected area. Multiply by the number of drops per volume to get the expected collisions per metre, then by mean speed and uptake probability.

<a id="theory-15.4.1-eq4" tabindex="-1"></a>
[Equation 15.4.1.4](#theory-15.4.1-eq4)

$$
\begin{aligned}
k &= \gamma c n\pi r^2\\
  &= \gamma c S/4\\
  &= \frac{\gamma c\tau}{H Q}.
\end{aligned}
$$

<a id="theory-15.4.1-p9"></a>
The projected disc has one quarter of the surface area of a sphere. The product of m s⁻¹ and m² m⁻³ gives s⁻¹. If gas diffusion limits the supply, using the undisturbed gas concentration right at the surface overestimates the rate.

</details>

### Which layer removes gas faster?

<a id="theory-15.4.1-p10"></a>
Make each layer 2 km thick. At 550 nm use drops that absorb no light and have a refractive index of 1.45 in air of index one. Particula calculates the extinction efficiency from the solution for a sphere in a light wave, called Mie theory [[2]](#bh "Bohren and Huffman (1983) · pp. 101 and 103, Eqs. 4.56–4.57 and 4.62 · Sphere optics."). Enter the radii in nanometres in the list. The code passes radius and vacuum wavelength to Particula in metres. Give our hypothetical gas a mean speed of 200 m per second and let one collision in a hundred remove a molecule. We chose those inputs to test the effect of surface area.

<a id="theory-15.4.1-p11"></a>
To get drops per cubic metre, divide optical depth by layer thickness and then by the effective area of one drop. The last column gives the time $1/k$ in hours for the gas concentration to fall to about 37% of its initial value with a constant rate coefficient and no other sources or losses. The conversion from m² per m³ to µm² per cm³ multiplies $S$ by $10^{12}/10^6$, or one million.

```python
from math import pi

from particula.optics import get_mie_efficiencies

optical_depth = 0.01  # vertical optical depth at 550 nm
thickness = 2000.0  # m
speed = 200.0  # mean molecular speed, m/s
print("radius (nm)   Qext   drops/cm³   µm²/cm³   gas 1/k (h)")
for radius_nm, uptake_probability in [(100, 0.01), (200, 0.01)]:
    radius = radius_nm * 1e-9  # m
    efficiency = get_mie_efficiencies(radius, 550e-9, 1.45 + 0j).extinction
    cross_section = pi * radius**2 * efficiency  # m²
    number_concentration = optical_depth / (thickness * cross_section)  # m⁻³
    surface_density = 4 * pi * radius**2 * number_concentration  # m²/m³
    rate = uptake_probability * speed * surface_density / 4  # s⁻¹
    hours = 1 / rate / 3600
    print(
        f"{radius_nm:11} {efficiency:6.3f} "
        f"{number_concentration / 1e6:11.2f} "
        f"{surface_density * 1e6:9.2f} {hours:7.2f}"
    )
```

```text
radius (nm)   Qext   drops/cm³   µm²/cm³   gas 1/k (h)
        100  0.274      580.47     72.94    7.62
        200  1.835       21.68     10.90   50.97
```

<a id="theory-15.4.1-fig1"></a>
![Surface area density falls from 158.5 to 5.8 square micrometres per cubic centimetre as radius increases from 80 to 300 nm at fixed optical depth. A circle marks 72.9 at 100 nm and a square marks 10.9 at 200 nm.](../../images/polar-ozone-particles/surface.svg)

<a id="theory-15.4.1-p12"></a>
**Figure 15.4.1.1.** Each point represents a different 2 km layer with optical depth 0.01 at 550 nm. For these transparent spheres the small drops at 100 nm radius offer **6.7 times the surface** of the 200 nm drops. Each small drop has a quarter of the projected area and about 15% of the extinction efficiency of a large drop. We need about 27 of them to match one large drop. At equal uptake probability the gas takes about 7.6 hours to fall to 37% among the smaller drops and about 51 hours among the larger ones.

<a id="theory-15.4.1-p13"></a>
Which drops matter most in a mixture? Put four small drops in the layer for every large one. Each group now supplies half the surface, so average the two efficiencies to get $Q \approx 1.055$. At the same optical depth and thickness that gives 18.96 µm² per cm³. The large drops account for about **87% of the extinction** because their share is $1.835/(0.274+1.835)$. Beyond the plotted range, the curve for a single size turns upward. Try 700 nm in place of 100 nm. The efficiency has dipped below its value at 200 nm, so the surface rises to 11.45 µm² per cm³.

### Can we change the chemistry without changing the beam?

<a id="theory-15.4.1-p14"></a>
Double the thickness of both original layers to 4 km. Restore the original radii and set `thickness` to `4000.0`. Each column still holds the same number of drops above a square metre of ground. Spread through twice the volume, they offer only half as much surface in each cubic metre. In the 100 nm layer that gives 36.47 µm² per cm³ and doubles the gas uptake time to 15.23 hours. A molecule in the layer encounters fewer drops each second even though a beam crossing the whole layer encounters just as many.

<a id="theory-15.4.1-p15"></a>
Return to the two separate 2 km layers. Let just one collision in a thousand remove gas on the small drops. Set `thickness` to `2000.0` and the first pair to `(100, 0.001)`. Their uptake time stretches to about 76 hours, longer than the 51 hours on the large drops. Where do the rates match? At equal speed, match $\gamma S$. The small drops need an uptake probability of $0.01 \times 10.90/72.94 \approx 0.0015$. Even then, what disappears from the gas need not be ozone. Over Antarctica, gases that store chlorine can react with each other on cold particles. The rapid ozone loss comes later, when sunlight returns.

### Why does the ozone wait for spring?

<a id="theory-15.4.1-p16"></a>
In winter a ring of strong winds, the *polar vortex*, partly isolates the air over Antarctica. As the air cools, liquid sulfuric acid drops take up water and nitric acid. Polar stratospheric clouds can contain those supercooled drops, crystals of nitric acid trihydrate or ice. Look at the temperature marks for 50 hPa in Figure 4-1 of the ozone assessment. Chlorine activation can begin near 196 K, several degrees before the air reaches the ice threshold near 189 K [[1]](#wmo "WMO (2022) · p. 225, Fig. 4-1, and pp. 238–239 · Approximate thresholds and cloud phases."). The thresholds shift with pressure and gas abundances. Waiting for ice would miss reactions on cold liquid drops.

<a id="theory-15.4.1-p17"></a>
What does *activation* mean? Much of the chlorine normally resides in two relatively unreactive gases, hydrogen chloride (HCl) and chlorine nitrate (ClONO₂). A cold drop can take up HCl. When chlorine nitrate reacts with it there, the products are nitric acid and molecular chlorine [[1]](#wmo "WMO (2022) · §6.3.1, p. 350 · Reactions on sulfate particles."). This reaction can proceed in darkness [[4]](#stone "Stone et al. (2025) · §3.4, p. 7691 · Conversion of chlorine reservoirs during polar night.").

<a id="theory-15.4.1-p18"></a>
When sunlight returns it splits a chlorine molecule into two chlorine atoms. Each can take an oxygen atom from ozone, leaving ordinary oxygen and chlorine monoxide (ClO). If the two ClO molecules join, sunlight can split the pair along a path that gives back both chlorine atoms. The atoms can attack more ozone. Each successful turn of this [chlorine cycle](ozone-chemistry.md#theory-2.3.3-eq2) converts **two ozone molecules to three oxygen molecules** [[3]](#sp "Seinfeld and Pandis (2016) · §5.6, pp. 147–150 · Activation and the ClO dimer cycle."). This recycling is why a gas uptake time cannot tell us how long the ozone will last.

<a id="theory-15.4.1-p19"></a>
Chlorine activation occurs in Antarctic winters even without wildfire smoke. In 2020 much of the HCl disappeared before the main ozone decline. Follow the blue 2020 curves down the Antarctic side of Figure 4-8 [[1]](#wmo "WMO (2022) · p. 231, Fig. 4-8 · Aura Microwave Limb Sounder vortex averages near 18 km."). Around 18 km altitude, HCl fell from about two molecules per billion air molecules in early May to below 0.2 molecules per billion by August. In July ozone still stood near three molecules per million. Daytime ClO peaked around early September. By early October ozone was down to about one molecule per million. The sequence alone cannot identify the contribution of smoke. What would spring ozone have looked like with the same winds and no smoke from the fires?

<a id="theory-15.4.1-p20"></a>
We can make that comparison in a model. From 1 March 2020 onward, Stone and colleagues prescribed the same air motion with and without the wildfire contribution. Between 70° and 80° south, observations in 2020 and 2021 showed HCl disappearing up to a month earlier than usual at a pressure of 68 hPa and up to two months earlier lower down, at 100 hPa. The model with smoke captured that early change. Yet at those same levels the two runs gave nearly the same spring ozone [[4]](#stone "Stone et al. (2025) · pp. 7685 and 7691–7692, Fig. 4 · Specified dynamics and chemistry in the polar interior."). Holding the winds fixed leaves out any change in circulation caused by smoke heating.

<a id="theory-15.4.1-p21"></a>
Those runs compared ozone at two levels deep inside the vortex. Now ask about the **area** of the ozone hole. To trace its edge, draw a line where the total ozone overhead reaches 220 Dobson units, a measure of the amount in a column [[1]](#wmo "WMO (2022) · p. 232 · Ozone hole boundary and vortex edges."). Count the area with less ozone inside that line. Scientists locate the vortex edge from the motion and temperature structure of the air. The two boundaries need not coincide. The 2026 ozone assessment reports that models place extra chemical loss from the smoke near the edge of the vortex. They estimate that smoke enlarged the 2020 hole by about 2.5 million km², roughly 10% [[5]](#wmo26 "WMO (2026) · Executive Summary, p. 35 · Modelled area change near the edge of the Antarctic vortex."). Loss near the boundary can enlarge the hole without much change deep inside. The two results come from different studies, so location may not explain all of the difference. Neither result compares smoke with sulfate at equal dimming. We still cannot say which would destroy more ozone.

<a id="theory-15.4.2"></a>
## 15.4.2 Forcing, adjustments and limits of analogies

### Where did the missing light go?

<a id="theory-15.4.2-p1"></a>
The beam left a second question open. Which layer cools Earth more? In our calculation all the green light missing from the direct beam went into other directions. Some scattered light can still reach the surface. Some escapes to space. Smoke can also absorb sunlight and [warm the air around it](../dynamics/stratospheric-layers.md#theory-15.3.2-p3). To compare the cooling, we have to follow the energy beyond the beam.

<a id="theory-15.4.2-p2"></a>
Imagine looking down from above the atmosphere. Count energy entering Earth as positive. From incoming sunlight subtract reflected sunlight and outgoing infrared radiation. The result is the net downward energy flux in watts per square metre. If one extra watt per square metre of sunlight escapes while everything else stays fixed, the net flux changes by −1 W m⁻².

<a id="theory-15.4.2-p3"></a>
To isolate the effect of particles added by an eruption, compare the atmosphere with and without the added particles. At first hold temperatures, water vapor and clouds fixed. That gives the [*instantaneous radiative forcing*](../climate/aerosol-radiative-effects.md#theory-9.1.1-p16). Next let the stratosphere adjust its temperature. That gives the *stratosphere-adjusted forcing*. Let clouds, water vapor and the rest of the atmosphere adjust too, while excluding changes driven by a change in global mean surface temperature. That gives the *effective radiative forcing* [[6]](#ipcc "Forster et al. (2021) · Box 7.1, p. 931 and §7.3, p. 941 · Forcing, adjustments and response."). A satellite observing the real Earth also sees weather and the effects of any surface warming or cooling.

### What can we estimate from an eruption?

<a id="theory-15.4.2-p4"></a>
Return to the [Hunga eruption](../dynamics/stratospheric-layers.md#theory-15.3.1-p14) of 15 January 2022. From nighttime laser measurements at 532 nm, Martinsson and colleagues estimated a global average stratospheric optical depth of 0.016 over the first year. They sampled between 82° south and 82° north up to 35 km altitude, with a gap from 21 October to 7 December 2022. After subtracting the background they obtained 0.010 [[7]](#hunga "Martinsson et al. (2025) · pp. 10678 and 10684–10685 · Sampling, background and forcing estimate."). Our green beam also had an optical depth of 0.010. Here the number is an average increase over Earth at a different wavelength.

<a id="theory-15.4.2-p5"></a>
Optical depth alone cannot give the energy change. Studies of other eruptions give us an estimate of how much the energy balance changes per unit of optical depth. Write $\Delta\tau$ for the increase in global mean stratospheric optical depth above background. Multiply by a forcing efficiency $E$, in watts per square metre per unit optical depth, to estimate the aerosol contribution $F$ to effective radiative forcing. The IPCC assessed $E$ for volcanic stratospheric aerosol at −20 ± 5 W m⁻² per unit optical depth, with medium confidence [[6]](#ipcc "Forster et al. (2021) · §7.3.4.6, p. 958 · Volcanic aerosol forcing efficiency."). The assessment passage gives no wavelength for this conversion. Using the 532 nm increase as a proxy assumes that the Hunga aerosol affects sunlight and infrared radiation much like the volcanic aerosol behind the estimate. We cannot assume the same value for smoke.

<a id="theory-15.4.2-eq1"></a>
[Equation 15.4.2.1](#theory-15.4.2-eq1)

$$
F \approx E\,\Delta\tau .
$$

<details class="theory-proof">
<summary>Show full derivation · Change the forcing efficiency</summary>

<a id="theory-15.4.2-p6"></a>
The optical depth increase is positive, so the most negative efficiency gives the most negative estimate. Keep the measured input fixed and substitute the two ends and the centre of the assessed range.

<a id="theory-15.4.2-eq2" tabindex="-1"></a>
[Equation 15.4.2.2](#theory-15.4.2-eq2)

$$
\begin{aligned}
-25 \times 0.010 &= -0.25,\\
-20 \times 0.010 &= -0.20,\\
-15 \times 0.010 &= -0.15 .
\end{aligned}
$$

<a id="theory-15.4.2-p7"></a>
All three results are in W m⁻². This scaling assumes that doubling a small optical depth increase doubles the forcing if particle properties and the distribution of the haze stay the same.

</details>

<a id="theory-15.4.2-p8"></a>
We get **−0.20 W m⁻²**, ranging from −0.25 to −0.15 when we vary only the efficiency. Martinsson and colleagues reported −0.24 W m⁻² [[7]](#hunga "Martinsson et al. (2025) · pp. 10684–10685 · First-year aerosol forcing inferred from optical depth."). Dividing their reported forcing by their rounded optical depth increase of 0.010 gives an implied efficiency of −24 W m⁻² per unit optical depth. The printed values alone cannot tell us the exact coefficient they used. Our range leaves out uncertainties in the background, the conversion from laser return to extinction and how well the observed particles match those behind the IPCC estimate. Hunga also injected water vapor [[1]](#wmo "WMO (2022) · Box 5-1, p. 280 · Stratospheric water from Hunga."). Neither aerosol estimate gives the total energy effect of the eruption.

### Could we repeat Pinatubo?

<a id="theory-15.4.2-p9"></a>
After Pinatubo erupted in 1991, satellite measurements between 60° south and 60° north showed a peak monthly drop in net downward flux of about 3 W m⁻². That observed change includes the response of the atmosphere and surface, so we cannot compare it directly with our −0.20 W m⁻². Following the eruptions of both Pinatubo and Cerro Hudson that year, the tropical stratosphere warmed by as much as 3.5 K while global mean surface cooling peaked at about 0.3–0.5 K in mid-1992 [[1]](#wmo "WMO (2022) · Appendix 6A.2, p. 371 · Satellite flux anomaly and temperature changes."). The warming overhead and cooling below can happen together. Even sulfate drops that absorb very little green light can scatter sunlight back to space while absorbing near-infrared sunlight and infrared radiation from Earth [[8]](#kremser "Kremser et al. (2016) · §6, author copy p. 37 · Scattering and absorption by stratospheric particles.").

<a id="theory-15.4.2-p10"></a>
Even ozone moved in opposite directions. After Pinatubo, total ozone above southern middle latitudes increased in the second half of 1991 while the tropics lost ozone. Models indicate that transport brought ozone into the southern middle latitudes and masked chemical loss there [[1]](#wmo "WMO (2022) · §6.6.2, pp. 367–368 · Transport and chemistry after Pinatubo."). A change over one station can include ozone carried in from elsewhere, just as a [smoke column](../dynamics/stratospheric-layers.md#theory-15.3.2-p5) can change when the wind shifts.

<a id="theory-15.4.2-p11"></a>
Would maintaining a volcanic haze year after year have the same effect as a brief eruption? Fresh vapor would encounter an existing population of particles and could grow those particles instead of forming new ones [[1]](#wmo "WMO (2022) · §6.6.1, p. 367 · Sustained versus pulsed supply."). The gases available to react also change over decades. Scientists use *equivalent effective stratospheric chlorine* to express the combined potential of chlorine and bromine to destroy ozone. Under polar winter conditions this measure peaked in 2001, a decade after Pinatubo. By 2024 it had fallen 13% from that peak [[5]](#wmo26 "WMO (2026) · Executive Summary, pp. 9–10 · Equivalent effective stratospheric chlorine under polar winter conditions."). That decline measures change since 2001 and leaves the comparison with 1991 open. Repeating a peak optical depth would reproduce neither the history of particle sizes nor the conditions for ozone loss.

<a id="theory-15.4.2-p12"></a>
The [ash in the yard](../dynamics/ash-fallout.md) settled out while [sulfur gas](volcanic-sulfate.md) was still making drops. [Rising air](../dynamics/stratospheric-layers.md#theory-15.3.1-eq1) could keep those drops aloft. So an eruption can go on dimming light long after its ash has landed. To find out what reacted on those drops, measure the surface available to gases and follow the chlorine through winter into sunlight. To isolate the particles’ effect on Earth’s energy balance, compare incoming sunlight, reflected sunlight and outgoing infrared radiation at the top of the atmosphere with and without the particles. We started with a count of drops per cubic metre. At a microscope, we have to work back to that volume. [How do grains on the slide translate into a count per volume of air?](../biosphere/pollen-classes.md#theory-16.1-p1)

> A beam tells us how much light left its path. It cannot tell us where that light went or what reacted on the drops.

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="wmo"></a>
[1] World Meteorological Organization (2022). *Scientific Assessment of Ozone Depletion: 2022*. Global Atmosphere Watch Report 278. [Chapters 4 and 6](https://csl.noaa.gov/assessments/ozone/2022/downloads/2022OzoneAssessment.pdf#page=384). Return to [the two peaks](#theory-15.4.1-p1), [cloud phases](#theory-15.4.1-p16), [activation](#theory-15.4.1-p17), [the winter record](#theory-15.4.1-p19), [the ozone hole boundary](#theory-15.4.1-p21), [water vapor](#theory-15.4.2-p8), [temperature changes](#theory-15.4.2-p9), [transport](#theory-15.4.2-p10), [the analogy](#theory-15.4.2-p11).

<a id="bh"></a>
[2] C. F. Bohren and D. R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). 1998 paperback, pp. 80, 101 and 103–104. Return to [extinction](#theory-15.4.1-p3), [the sphere calculation](#theory-15.4.1-p10).

<a id="sp"></a>
[3] J. H. Seinfeld and S. N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Pp. 83 and 147–150. Return to [gas uptake](#theory-15.4.1-p7), [chlorine recycling](#theory-15.4.1-p18).

<a id="stone"></a>
[4] K. Stone and others (2025). Two-years of stratospheric chemistry perturbations from the 2019–2020 Australian wildfire smoke. *Atmospheric Chemistry and Physics* 25, 7683–7697. [doi:10.5194/acp-25-7683-2025](https://doi.org/10.5194/acp-25-7683-2025). Fig. 4 and pp. 7685 and 7691–7692. Return to [the polar night](#theory-15.4.1-p17), [the interior](#theory-15.4.1-p20).

<a id="wmo26"></a>
[5] World Meteorological Organization (2026). *Executive Summary. Scientific Assessment of Ozone Depletion: 2026*. Global Atmosphere Watch Report 327. Pp. 9–10 and [polar ozone, p. 35](https://csl.noaa.gov/assessments/ozone/2026/downloads/executivesummary.pdf#page=41). Return to [the edge](#theory-15.4.1-p21), [the polar peak](#theory-15.4.2-p11).

<a id="ipcc"></a>
[6] P. Forster and others (2021). The Earth’s energy budget, climate feedbacks, and climate sensitivity. In *Climate Change 2021: The Physical Science Basis*. [IPCC, Chapter 7](https://www.ipcc.ch/report/ar6/wg1/chapter/chapter-7/). Pp. 931, 941 and 958. Return to [adjustments](#theory-15.4.2-p3), [the efficiency](#theory-15.4.2-p5).

<a id="hunga"></a>
[7] B. G. Martinsson, J. Friberg and M. K. Sporre (2025). Stratospheric aerosol formed by intense volcanism–sea interaction during the 2022 Hunga Ha’apai eruption. *Atmospheric Chemistry and Physics* 25, 10677–10690. [doi:10.5194/acp-25-10677-2025](https://doi.org/10.5194/acp-25-10677-2025). Pp. 10678 and 10684–10685. Return to [the optical depth](#theory-15.4.2-p4), [the scaling](#theory-15.4.2-p8).

<a id="kremser"></a>
[8] S. Kremser and others (2016). Stratospheric aerosol—Observations, processes, and impact on climate. *Reviews of Geophysics* 54, 278–335. [doi:10.1002/2015RG000511](https://doi.org/10.1002/2015RG000511). §6, author copy p. 37. Return to [absorption and scattering](#theory-15.4.2-p9).
