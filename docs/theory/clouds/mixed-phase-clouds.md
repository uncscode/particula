---
theorySection: true
theorySymbols:
  e: local-vapor-pressure@theory-6.3.1-p1
  T: local-temperature@theory-6.3.1-p7
  λ: local-latent-heat@theory-6.3.1-p8
  R: local-gas-constant@theory-6.3.1-p8
  r: radius@theory-6.3.3-p1
  t: local-time@theory-6.3.3-p1
  C: local-capacitance@theory-6.3.3-p1
  m: local-particle-mass@theory-6.3.3-p1
  ρ: local-density@theory-6.3.3-p1
  π: local-circle-constant@theory-6.3.3-p1
  G: local-growth-coefficient@theory-6.3.3-p1
  w: local-updraft-speed@theory-6.3.3-p4
  N: number-concentration@theory-6.3.3-p4
  Q: local-budget-coefficient@theory-6.3.3-p4
  D: local-vapor-diffusivity@theory-6.3.3-p7
  K: local-thermal-conductivity@theory-6.3.3-p7
  s: local-supersaturation@theory-6.3.3-p8
  q: local-water-mixing-ratio@theory-6.3.3-p8
  p: local-pressure@theory-6.3.3-p8
  g: local-gravitational-acceleration@theory-6.3.3-p8
  c: local-heat-capacity@theory-6.3.3-p8
  ε: local-gas-constant-ratio@theory-6.3.3-p8
  v: local-fall-speed@theory-6.3.3-p30
  f: local-ventilation-factor@theory-6.3.3-p30
  μ: local-air-viscosity@theory-6.3.3-p31
  L: local-liquid-water-content@theory-6.3.4-p11
  k: local-positive-count@theory-6.3.4-p22
  n: local-sample-size@theory-6.3.4-p22
  z: local-normal-quantile@theory-6.3.4-p22
description: Predict whether ice or drops gain water below 0 °C, find the updraft that lets both grow, and see why counting ice-nucleating particles does not count the crystals.
---

# 6.3 Mixed-phase clouds and ice microphysics

<a id="theory-6.3"></a>
<a id="theory-6.3-fig1"></a>
![Two clouds that started at minus 15 degrees Celsius rise at the same 25 centimeters per second, shown after 20 minutes. Dashed outlines mark the starting drop size, 10 micrometers radius. The left cloud, 10 ice crystals per liter, holds one crystal, and its drops have grown just beyond the dashed outlines, to 11.2 micrometers. The right cloud, 100 crystals per liter, holds ten crystals, and its drops have shrunk far inside the outlines, to 4.2 micrometers. Drop radii are drawn to one scale and were calculated for a closed rising parcel. The crystal symbols are much smaller than they would be on the drop scale.](../../images/mixed-phase-clouds/toc.svg)

<a id="theory-6.3-p1"></a>
When ice forms among cloud drops, do the drops grow or vanish? They compete for vapor. Rising air cools, so part of the vapor it carries can condense, and ice crystals take some of it. In general the drops grow while the *updraft*, the rising motion, makes vapor available faster than the crystals take it, and shrink when it falls short. Compare two clouds that start at −15 °C and rise at 25 cm s⁻¹. Each has 100 drops per cm³ of 10 µm radius and crystals of 50 µm. Their drops are *supercooled*, still liquid below 0 °C, and with ice beside them each is a *mixed-phase cloud*. In our calculation, drops beside 10 crystals per liter of air are still growing after 20 min. Beside 100 per liter they are gone after 21. Larger crystals take more, so an updraft that feeds the drops at first can fail them later. We chose both crystal numbers and kept every crystal in its air, although real crystals fall. In a real cloud the number is hard to predict. Some particles start ice, but crystals also arrive from above and multiply, so counting those particles does not count the crystals.

## Knowledge graph

<a id="theory-6.3-fig2"></a>
<img src="../../images/mixed-phase-clouds/graph.svg" width="360" alt="Concept map for a cloud at minus 15 degrees Celsius and 650 hectopascals. At the center, a balance weighs vapor made available by rising air against vapor taken by crystals. The vapor is drawn as many small open dots. Its headline is: drops grow when supply wins. Bars below give the updraft the drops need at the start, with crystals of 50 micrometers radius: 3.7 centimeters per second for 10 crystals per liter and 37 for 100 per liter. A dashed line marks the 25 centimeters per second at which both example clouds rise. Dashed arrows on both bars show that the need climbs as the crystals grow. Above, a scale of vapor pressure asks which can gain. Its marks, 191 and 165 pascals, are the values at the start and fall as the air cools. Above 191 pascals drops and ice both gain. Between 165 and 191 drops lose and ice gains, so drops feed the ice. Below 165 both lose. An arrow says that a win for supply keeps the vapor above the falling mark for liquid. Another says that crystals grow above the mark for ice. Below, number times size sets how much vapor the crystals take. Rare particles, arrivals from above and ice making new crystals add to the number, and crystals that fall out lower it. A row of eight melted crystals has one frozen again: at one mountain site 24 of 190 melted crystals, 1 in 8, refroze by minus 17 degrees, and a crystal that started in colder air can escape this test. The closing line reads: counting particles is not counting crystals. Dashed outlines show old sizes and are schematic.">

<a id="theory-6.3-p2"></a>
The top panel shows which phase can gain at each vapor pressure, the part of the total air pressure that water vapor exerts. Its two marks, 191 and 165 Pa, are only the starting values. Both fall as the air cools. That is why drops can grow while the vapor pressure itself falls, as long as it stays above the falling mark for liquid. The center decides whether it does. Its two bars give the updraft that the drops need at the start, 3.7 or 37 cm s⁻¹, beside the 25 cm s⁻¹ of both clouds. Below, number times size sets that need. The last row asks whether rare particles started the crystals at one mountain site, and there only one melted crystal in eight refroze by −17 °C. We begin with the two marks. Why does ice need less vapor than liquid water?

<a id="theory-6.3.1"></a>
## 6.3.1 Saturation over water and ice

<a id="theory-6.3.1-p1"></a>
Molecules are bound more tightly in ice than in liquid water, so fewer escape from ice and less vapor is needed to balance them. Let $e$ be the *vapor pressure* in Pa. Throughout this section drops count as flat, pure water, which is close enough once they are micrometers in size. Such a surface neither gains nor loses when $e$ equals the saturation value $e_\text{liq}$, called $e_\text{sat}$ in Section 6.1. Ice has its own value, $e_\text{ice}$, and below 0 °C it is the smaller. At −15 °C the values are 191 and 165 Pa [[1]](#lm "Lohmann & Mahrt (2026) · p. 94, Table 3.1 · Saturation vapor pressures over liquid water and ice, 191.31 and 165.29 Pa at −15 °C."). The gap between them starts to answer the question that ended [Section 6.2](droplet-spectra-warm-rain.md#theory-6.2.4-p24), what happens to the vapor that drops share when ice crystals form beside them.

<a id="theory-6.3.1-p2"></a>
Put one drop and one ice crystal in air at −15 °C that holds 180 Pa of vapor. Divide by the saturation value of a surface and you have the *relative humidity* over it. Over liquid that is 180/191, or 94%. Which of the two gains water?

<a id="theory-6.3.1-p3"></a>
The crystal gains, although the air is too dry for the drop. Over ice the relative humidity is 180/165, or 109%. Vapor leaves the drop, spreads through the air and settles on the ice. The two never need to touch. There are three ranges [[2]](#k07 "Korolev (2007) · p. 3373, Eqs. 1–3 and Fig. 1 · Three ranges of vapor pressure and the phase that grows in each.").

<a id="theory-6.3.1-eq1"></a>
[Equation 6.3.1.1](#theory-6.3.1-eq1) · Who gains water below 0 °C

$$
\begin{aligned}
e&<e_\text{ice} &&\text{drops and ice both lose}, \\[4pt]
e_\text{ice}<e&<e_\text{liq} &&\text{ice gains, drops lose}, \\[4pt]
e&>e_\text{liq} &&\text{drops and ice both gain}.
\end{aligned}
$$

| Vapor pressure at −15 °C | Humidity over liquid | Humidity over ice | Drop | Crystal |
| ---: | ---: | ---: | --- | --- |
| 150 Pa | 78% | 91% | loses | loses |
| 180 Pa | 94% | 109% | loses | gains |
| 200 Pa | 105% | 121% | gains | gains |

<a id="theory-6.3.1-p4"></a>
Growth of ice at the expense of drops, in the middle range, is the *Wegener–Bergeron–Findeisen process*. It is often told as the fate of every mixed-phase cloud, but the last row of the table is a counterexample. At 200 Pa a drop grows with ice beside it. What sets the vapor pressure in a real cloud is the subject of Section 6.3.3.

<a id="theory-6.3.1-fig1"></a>
![Two panels, each against temperature. The upper panel plots vapor pressure, 100 to 300 pascals, against temperature from minus 20 to minus 10 degrees Celsius. The solid curve for saturation over liquid water lies above the dashed curve for saturation over ice, and the band between them is shaded. At minus 15 degrees the curves stand at 191 and 165 pascals, and three points are marked there. At 200 pascals, above both curves, drops and ice both grow. At 180 pascals, inside the band, ice grows and drops shrink. At 150 pascals, below both, both shrink. An inset shows the two curves from minus 40 to 0 degrees, where they rise from 19 and 13 pascals to meet at about 611. The lower panel plots the gap between the curves over the same full range. It rises from 6 pascals at minus 40 degrees to a peak of 26.9 at minus 11.8 degrees, then falls to nearly zero at 0 degrees.](../../images/mixed-phase-clouds/saturation.svg)

<a id="theory-6.3.1-p5"></a>
[**Figure 6.3.1.1.**](#theory-6.3.1-fig1) At −15 °C, air holding 180 Pa of vapor feeds ice while drops shrink, because the pressure lies between saturation over ice (165 Pa) and over liquid (191 Pa). The gap between the curves is widest at −11.8 °C and closes near 0 °C. The curves are the fits of Murphy and Koop as printed in [[1]](#lm "Lohmann & Mahrt (2026) · §3.4.6, p. 96, Eqs. 3.80–3.81 · Fits of saturation vapor pressure over liquid and ice."). The three pressures are chosen examples.

<a id="theory-6.3.1-p6"></a>
At what temperature does ice have the greatest advantage? Three different quantities answer. The gap $e_\text{liq}-e_\text{ice}$ peaks at 26.9 Pa near −12 °C. The ratio $e_\text{liq}/e_\text{ice}$ has no such peak. It rises steadily with cooling, from 1.05 at −5 °C to 1.16 at −15 °C and 1.34 at −30 °C. The growth of one crystal in air held at $e_\text{liq}$ peaks in between. At an air pressure of 650 hPa, about 3.5 km up, we calculate a peak near −15 °C. Colder air has the higher ratio but holds too little vapor to deliver.

<details class="theory-proof">
<summary>Show the formulas · Two saturation curves, and the error of a constant latent heat</summary>

<a id="theory-6.3.1-p7"></a>
With temperature $T$ in K and pressures in Pa, the fits are as follows [[1]](#lm "Lohmann & Mahrt (2026) · §3.4.6, p. 96, Eqs. 3.80–3.81 · Fits after Murphy and Koop (2005), liquid from 123 to 332 K and ice from 110 to 273.16 K."). The liquid one is stated for 123 to 332 K, the ice one for 110 to 273.16 K.

<a id="theory-6.3.1-eq2" tabindex="-1"></a>
[Equation 6.3.1.2](#theory-6.3.1-eq2) · Saturation over liquid and over ice

$$
\begin{aligned}
\ln e_\text{liq}={}&54.842763-\frac{6763.22}{T}-4.210\ln T+0.000367\,T \\[4pt]
&+\tanh[\,0.0415\,(T-218.8)\,] \\[4pt]
&\times\left(53.878-\frac{1331.22}{T}-9.44523\ln T+0.014025\,T\right), \\[4pt]
\ln e_\text{ice}={}&9.550426-\frac{5723.265}{T}+3.53068\ln T-0.00728332\,T .
\end{aligned}
$$

<a id="theory-6.3.1-p8"></a>
A shorter formula holds the latent heat $\lambda$, written $L$ in Section 6.1, constant. Use $\lambda_\text{v}=2.501\times10^6$ J kg⁻¹ for evaporating liquid, $\lambda_\text{s}=2.834\times10^6$ J kg⁻¹ for ice turning into vapor, and the gas constant of vapor $R_\text{vap}=461.5$ J kg⁻¹ K⁻¹.

<a id="theory-6.3.1-eq3" tabindex="-1"></a>
[Equation 6.3.1.3](#theory-6.3.1-eq3) · The same curves with constant latent heat

$$
e\approx(611.7\ \text{Pa})\,\exp\!\left[\frac{\lambda}{R_\text{vap}}\left(\frac{1}{273.16}-\frac1T\right)\right] .
$$

<a id="theory-6.3.1-p9"></a>
At −15 °C this puts $e_\text{liq}$ only 0.9% too high and $e_\text{ice}$ 0.1% too high. But ice growth depends on the excess $e_\text{liq}/e_\text{ice}-1$, a small difference between large numbers. It comes out as 0.166 instead of 0.157, which is about 5% too large. The error grows with cooling, so this section uses the fits.

</details>

<a id="theory-6.3.1-p10"></a>
The crystal in these examples was already there. Our clouds are 15 °C below freezing. Why are almost all their drops still liquid?

<a id="theory-6.3.2"></a>
## 6.3.2 Freezing and ice nucleation

<a id="theory-6.3.2-p1"></a>
Below 0 °C ice is the stable phase, but it has to start. A tiny cluster of ice costs more energy to surround with a surface than it gains by freezing, so most clusters melt away. In pure water one must grow past a critical size by chance [[1]](#lm "Lohmann & Mahrt (2026) · p. 281 · Critical size of an ice embryo."). For cloud drops a few micrometers in radius that becomes likely only near −38 °C [[1]](#lm "Lohmann & Mahrt (2026) · p. 284, Fig. 9.5 · Homogeneous freezing temperature of small pure droplets, about 235 K."). This is *homogeneous freezing*, and our clouds are 23 °C too warm for it.

<a id="theory-6.3.2-p2"></a>
A foreign surface can lower the cost. A particle that starts ice at a given temperature and humidity is an *ice-nucleating particle*, or INP. In [immersion freezing](../measurements/ice-nucleating-particles.md#theory-10.21.2-p3) it sits inside a drop as the drop cools, which is considered the most effective primary route in these clouds [[1]](#lm "Lohmann & Mahrt (2026) · §9.1.2, pp. 290–291 · Freezing modes, and immersion as the most effective primary route in mixed-phase clouds."). Four processes are easy to confuse. Only some of them add a crystal.

| Process | From | To | New crystal? |
| --- | --- | --- | --- |
| Freezing | liquid | ice | yes |
| Deposition nucleation | vapor, on a particle | ice | yes |
| Deposition | vapor, on a crystal | more ice | no |
| Multiplication | ice, or a freezing drop | more pieces of ice | yes, from existing ice or a freezing drop |

### How rare is a frozen drop?

<a id="theory-6.3.2-p3"></a>
Drops are counted per cm³ and crystals per liter, so convert first. One hundred drops per cm³ is 100,000 per liter. If each of the first cloud's 10 crystals per liter began as a drop, one drop in 10,000 froze. In the second cloud it was one in 1,000.

<a id="theory-6.3.2-p4"></a>
Could INP supply even that many? Rules of thumb for −15 °C disagree by about a factor of 100, from 0.05 per liter [[3]](#sp "Seinfeld & Pandis (2016) · p. 747, Eq. 17.94 · Fitted number of ice nuclei against temperature. The value at −15 °C, 0.046 per liter, is our calculation.") to about 4 [[4]](#stull "Stull (2017) · p. 195, Fig. 7.10 · Active nuclei near −15 °C and 15% supersaturation over ice, read by eye."). Both lie below our 10 and 100. We chose those numbers to show the two outcomes clearly.

### Is the present temperature enough?

<a id="theory-6.3.2-p5"></a>
Two parcels are at −15 °C now. One has never been colder. The other came down from −20 °C. Which can hold more crystals that began on INP?

<a id="theory-6.3.2-p6"></a>
The second can. An INP count at some temperature is [cumulative](../measurements/ice-nucleating-particles.md#theory-10.21.1-p5). It includes every particle that became active on the way down to that temperature. A crystal that formed in the cold can survive the return as long as the air stays moist enough. So the coldest temperature reached matters, and [time spent in the cold](../measurements/ice-nucleating-particles.md#theory-10.21.2-p21) can add more.

<a id="theory-6.3.2-p7"></a>
One day at Ny-Ålesund, on Svalbard, shows how much this matters. On 11 November 2019 a tethered balloon carried instruments into cloud at −4.5 °C. Air sampled at the ground held only 0.1 to 0.4 INP per cubic *meter* active at the balloon's temperature. The cloud top was colder, −11 to −13.5 °C, and at that temperature the same air held 1 to 9 per cubic meter, still less than 0.01 per liter [[5]](#pasquier "Pasquier et al. (2022) · pp. 15585–15587, Fig. 3 · INP active at the cloud-top and balloon temperatures on 11 November 2019."). A crystal that fell from the top to the balloon must be compared with the larger number.

<a id="theory-6.3.2-p8"></a>
What supplies the crystals stays an open question until Section 6.3.4. For now give each cloud its crystals and let the air rise. How fast do they use the vapor?

<a id="theory-6.3.3"></a>
## 6.3.3 Deposition and mixed-phase growth

### How fast does one crystal grow?

<a id="theory-6.3.3-p1"></a>
*Deposition* is vapor turning directly into ice on a crystal. It works like [the growth of a drop](droplet-spectra-warm-rain.md#theory-6.2.1-eq1), with saturation taken over ice. Let $m$ be the mass of the crystal, $t$ time and $\rho_\text{ice}=917$ kg m⁻³. The coefficient $G_\text{ice}$, in m² s⁻¹, combines vapor flowing in with latent heat flowing out. A crystal is rarely round, so its radius is replaced by the *capacitance* $C$, a length in m that says how well a shape collects vapor. The name is borrowed from electrostatics, and no charge is involved. For a sphere $C$ equals the radius $r_\text{ice}$ [[1]](#lm "Lohmann & Mahrt (2026) · pp. 303–304, Eqs. 9.16–9.17 · Growth of an ice crystal by deposition, with capacitance. We leave out their factor for surface uptake.").

<a id="theory-6.3.3-eq1"></a>
[Equation 6.3.3.1](#theory-6.3.3-eq1) · Growth of one crystal, and of a sphere

$$
\begin{aligned}
\frac{dm}{dt}&=4\pi C\rho_\text{ice}G_\text{ice}\left(\frac{e}{e_\text{ice}}-1\right), \\[4pt]
r_\text{ice}\frac{dr_\text{ice}}{dt}&=G_\text{ice}\left(\frac{e}{e_\text{ice}}-1\right) .
\end{aligned}
$$

<a id="theory-6.3.3-p2"></a>
At −15 °C and 650 hPa, $G_\text{ice}=3.07\times10^{-11}$ m² s⁻¹. Hold the air at $e_\text{liq}$, where the excess over ice is 0.157. A sphere then grows from 10 to 100 µm in about 17 min. A drop beside it, exactly at its own saturation, does not change at all.

<a id="theory-6.3.3-p3"></a>
Holding the air at $e_\text{liq}$ is more than a convenience. A hundred drops per cm³ of 10 µm radius respond within about 3 s, so they evaporate or condense until the air is close to saturation over liquid. In the seven runs printed below, $e$ stays within 0.3% of $e_\text{liq}$ until the drop radius has halved or the run ends. So crystals that start at one size and temperature grow at nearly the same rate in both clouds, and in slow or fast updrafts. What changes is where their water comes from.

### Which updraft feeds both?

<a id="theory-6.3.3-p4"></a>
Let the air rise at speed $w$, in m s⁻¹. Two effects compete over the *supersaturation* over liquid, $e/e_\text{liq}-1$. Each meter of ascent raises it by $Q_1$, as in [Section 6.1](kohler-activation.md#theory-6.1.3-eq1). Each kilogram of vapor that turns to ice, per kilogram of dry air, lowers it by $Q_\text{ice}$. At one speed, the *threshold updraft* $w^*$, the two cancel while the air is exactly at $e_\text{liq}$. The drops then neither grow nor shrink, and the crystals take the whole supply. Let $N_\text{ice}$ be the number of crystals per volume of air and $\rho_\text{dry}$ the density of the dry air [[6]](#km03 "Korolev & Mazin (2003) · p. 2964, Eq. 22, with Eq. 9 on p. 2959 · Threshold vertical velocity above which droplets and ice grow together. Rewritten in our symbols.").

<a id="theory-6.3.3-eq2"></a>
[Equation 6.3.3.2](#theory-6.3.3-eq2) · Supply equals uptake by ice

$$
Q_1w^*=Q_\text{ice}\,\frac{4\pi\rho_\text{ice}G_\text{ice}}{\rho_\text{dry}}\,N_\text{ice}C\left(\frac{e_\text{liq}}{e_\text{ice}}-1\right) .
$$

<a id="theory-6.3.3-p5"></a>
Start from saturation over liquid. Air that rises faster than $w^*$ becomes supersaturated, and slower air becomes subsaturated. The vapor adjusts within seconds. After that drops grow in the first case and shrink in the second, apart from small errors when the two speeds are nearly equal, while ice grows in both as long as $e>e_\text{ice}$. The crystals enter only through the product $N_\text{ice}C$, so twice as many crystals and crystals twice as large raise the threshold equally at that moment. When sizes differ, add up $C$ over all the crystals in a liter of air. For spheres that means adding their radii. At −15 °C and 650 hPa the numbers combine into a short rule.

<a id="theory-6.3.3-eq3"></a>
[Equation 6.3.3.3](#theory-6.3.3-eq3) · Threshold at −15 °C and 650 hPa

$$
w^*\approx 0.74\ \text{cm s}^{-1}\;\frac{N_\text{ice}}{1\ \text{per liter}}\;\frac{C}{100\ \text{µm}} .
$$

| Crystals per liter | $C=50$ µm | 100 µm | 300 µm |
| ---: | ---: | ---: | ---: |
| 1 | 0.37 cm s⁻¹ | 0.74 cm s⁻¹ | 2.2 cm s⁻¹ |
| 10 | 3.7 cm s⁻¹ | 7.4 cm s⁻¹ | 22 cm s⁻¹ |
| 100 | 37 cm s⁻¹ | 74 cm s⁻¹ | 2.2 m s⁻¹ |

<a id="theory-6.3.3-p6"></a>
Try 30 spherical crystals per liter of 80 µm radius in air rising at 20 cm s⁻¹. The rule gives $w^*\approx0.74\times30\times0.80=17.8$ cm s⁻¹, so the drops grow at first. With 40 per liter it gives 23.7, and they shrink.

<a id="theory-6.3.3-p34"></a>
Other air needs another factor in place of 0.74. The next two columns are for an estimate that we make later.

| Air | Factor (cm s⁻¹) | $G_\text{ice}$ (µm² s⁻¹) | $e_\text{liq}/e_\text{ice}-1$ |
| --- | ---: | ---: | ---: |
| −15 °C, 650 hPa | 0.74 | 30.7 | 0.157 |
| −10 °C, 650 hPa | 0.53 | 42.4 | 0.102 |
| −5 °C, 650 hPa | 0.29 | 55.7 | 0.050 |
| −15 °C, 850 hPa | 0.57 | 25.4 | 0.157 |

<a id="theory-6.3.3-p35"></a>
All these numbers hold for vapor moving through *still* air. Air streaming past a falling crystal delivers vapor faster and raises the threshold. Borrowing a fit made for drops, we estimate that falling solid spheres take vapor about 1.35 times as fast at 80 µm radius, 1.5 times at 100 µm and 3 times at 300 µm. So the last two columns of the first table are lower limits for crystals that fall. The example above even reverses. With the factor of 1.35 its threshold is about 24 cm s⁻¹, more than the 20 it has, and the drops shrink from the start. When the updraft beats the still-air threshold by less than such a factor, the direction stays open. For how long do drops that grow keep growing? That depends on how fast the threshold climbs, so we follow whole clouds next.

<details class="theory-proof">
<summary>Show full derivation · Two latent heats and the threshold updraft</summary>

<a id="theory-6.3.3-p7"></a>
The growth coefficient has the form of [Equation 6.1.3.6](kohler-activation.md#theory-6.1.3-eq6), with ice values. $D_\text{vap}$ is the diffusivity of vapor in m² s⁻¹ and $K$ the thermal conductivity of air in W m⁻¹ K⁻¹. $\lambda_\text{s}$ is the latent heat of sublimation and $\lambda_\text{v}$ that of evaporation, both at the temperature of the air. $D_\text{vap}$ and $K$ follow the fits of Section 6.1.

<a id="theory-6.3.3-eq5" tabindex="-1"></a>
[Equation 6.3.3.5](#theory-6.3.3-eq5) · Growth coefficient of ice

$$
\frac{1}{G_\text{ice}}=\frac{\rho_\text{ice}R_\text{vap}T}{e_\text{ice}D_\text{vap}}
+\frac{\rho_\text{ice}\lambda_\text{s}}{KT}\left(\frac{\lambda_\text{s}}{R_\text{vap}T}-1\right) .
$$

<a id="theory-6.3.3-p8"></a>
Now lift the parcel and let vapor go only to ice. Count vapor $q_\text{vap}$ and ice $q_\text{ice}$ in kg per kg of dry air. $p$ is pressure in Pa, $g=9.80665$ m s⁻², $c_\text{dry}=1005$ J kg⁻¹ K⁻¹, $R_\text{dry}=287.05$ J kg⁻¹ K⁻¹ and $\varepsilon=R_\text{dry}/R_\text{vap}$. As in Section 6.1, $e\approx q_\text{vap}\,p/\varepsilon$, and we neglect the heat capacity of the water. Let $s=e/e_\text{liq}-1$ be the supersaturation over liquid.

<a id="theory-6.3.3-eq6" tabindex="-1"></a>
[Equation 6.3.3.6](#theory-6.3.3-eq6) · Four rates while only ice takes vapor

$$
\begin{aligned}
\frac{dq_\text{vap}}{dt}&=-\frac{dq_\text{ice}}{dt}, \\[4pt]
\frac1p\frac{dp}{dt}&=-\frac{g\,w}{R_\text{dry}T}, \\[4pt]
c_\text{dry}\frac{dT}{dt}&=-g\,w+\lambda_\text{s}\frac{dq_\text{ice}}{dt}, \\[4pt]
\frac{1}{e_\text{liq}}\frac{de_\text{liq}}{dt}&=\frac{\lambda_\text{v}}{R_\text{vap}T^2}\frac{dT}{dt} .
\end{aligned}
$$

<a id="theory-6.3.3-p9"></a>
Two latent heats appear. Deposition releases $\lambda_\text{s}$, and the liquid curve responds with $\lambda_\text{v}$. The relative change of $e/e_\text{liq}$ is that of $q_\text{vap}$ plus that of $p$ minus that of $e_\text{liq}$. Set $e=e_\text{liq}$ and collect terms.

<a id="theory-6.3.3-eq7" tabindex="-1"></a>
[Equation 6.3.3.7](#theory-6.3.3-eq7) · Budget at saturation over liquid

$$
\begin{aligned}
\frac{ds}{dt}&=Q_1w-Q_\text{ice}\frac{dq_\text{ice}}{dt}, \\[4pt]
Q_1&=\frac{g}{R_\text{dry}T}\left(\frac{\varepsilon\lambda_\text{v}}{c_\text{dry}T}-1\right), \\[4pt]
Q_\text{ice}&=\frac{p}{\varepsilon e_\text{liq}}+\frac{\varepsilon\lambda_\text{v}\lambda_\text{s}}{R_\text{dry}c_\text{dry}T^2} .
\end{aligned}
$$

<a id="theory-6.3.3-p10"></a>
$N_\text{ice}/\rho_\text{dry}$ crystals per kg of dry air, each growing by Equation 6.3.3.1 at $e=e_\text{liq}$, give $dq_\text{ice}/dt$. Setting $ds/dt=0$ gives Equation 6.3.3.2. At −15 °C and 650 hPa, $Q_\text{ice}$ is the vapor removed, 546, plus the warming that raises $e_\text{liq}$, 233. Leaving out the warming would lower $w^*$ by 30%.

| At 650 hPa | −15 °C | −10 °C | −5 °C |
| --- | ---: | ---: | ---: |
| $\lambda_\text{v}$, $\lambda_\text{s}$ (10⁶ J kg⁻¹) | 2.537, 2.837 | 2.525, 2.836 | 2.513, 2.835 |
| $K$ (W m⁻¹ K⁻¹) | 0.0228 | 0.0231 | 0.0235 |
| $D_\text{vap}$ (m² s⁻¹) | $2.95\times10^{-5}$ | $3.06\times10^{-5}$ | $3.17\times10^{-5}$ |
| $\rho_\text{dry}$ (kg m⁻³) | 0.875 | 0.857 | 0.839 |
| $G_\text{ice}$ (m² s⁻¹) | $3.07\times10^{-11}$ | $4.24\times10^{-11}$ | $5.57\times10^{-11}$ |
| $e_\text{liq}/e_\text{ice}-1$ | 0.157 | 0.102 | 0.050 |
| $Q_1$ (m⁻¹) | $6.72\times10^{-4}$ | $6.41\times10^{-4}$ | $6.11\times10^{-4}$ |
| $Q_\text{ice}$ | 779 | 588 | 461 |
| $w^*/(N_\text{ice}C)$ (m³ s⁻¹) | 0.0739 | 0.0535 | 0.0287 |

</details>

### Two clouds in one updraft

<a id="theory-6.3.3-p11"></a>
Return to the pair, now with sizes. Both start at 650 hPa, saturated over liquid. The drops are 10 µm in radius, which makes 0.42 g of liquid water per m³ of air, or 0.48 g per kg of dry air, and the crystals are solid spheres of 50 µm. We follow each cloud as a *closed parcel*, air that expands as it rises but keeps its particles and exchanges no heat, vapor or air with its surroundings. We also take it as perfectly mixed, so every drop meets the same vapor pressure and all shrink or grow together. The program is printed at the end of Section 6.3.3, and every number in this comparison comes from it. Its drops count as gone when their radius falls to 0.5 µm, with about 1/8,000 of the liquid left. A real drop would leave behind the particle it formed on.

<a id="theory-6.3.3-p36"></a>
The thresholds are 3.7 and 37 cm s⁻¹, and both clouds rise at 25. Now add a third run, 100 per liter rising at 1 m s⁻¹. In which of the three do the drops grow at first, and in which are they still growing after 20 min?

<a id="theory-6.3.3-fig1"></a>
![Two stacked panels share time from 0 to 25 minutes for three rising clouds that all start with drops of 10 micrometers radius. The upper panel shows drop radius. With 10 crystals per liter at 25 centimeters per second, a thick solid curve, the drops grow steadily to 11.3 micrometers. With 100 per liter at the same updraft, a dashed curve, they shrink from the start and are gone at 21.1 minutes, marked by a cross at half a micrometer. With 100 per liter at 1 meter per second, a dash-dot curve, they pass a circle at 14.2 minutes, are largest at 14.3 minutes with 11.3 micrometers, and then slowly shrink. The lower panel shows the threshold updraft divided by the actual updraft on a logarithmic axis from 0.1 to 10, with a line at 1. Above the line, in the shaded region, drops usually shrink, and below it they usually grow. All three curves rise with time. The solid one goes from 0.15 to 0.44 and stays below the line. The dashed one starts above it at 1.5 and reaches 4.0 when the drops are gone. The dash-dot one starts at 0.37 and crosses the line at 14.2 minutes, at a second circle.](../../images/mixed-phase-clouds/race.svg)

[**Figure 6.3.3.1.**](#theory-6.3.3-fig1) Drops usually grow while the updraft exceeds the threshold set by the crystals, and they are largest about when the threshold overtakes it. The threshold climbs as the crystals grow and the air cools. With 100 crystals per liter at 1 m s⁻¹ it overtakes the constant updraft after 14.2 min (circles), and the drops are largest at 14.3 min. That difference is too small to mean anything here. At 25 cm s⁻¹ it is ahead from the start, and the drops are gone, at 0.5 µm, after 21.1 min (cross). Calculated for a closed parcel that starts saturated over liquid at −15 °C and 650 hPa, with 100 drops per cm³ and spherical crystals of 50 µm initial radius. The calculation leaves out falling crystals, mixing with other air, drops that freeze onto crystals, and new ice.

| Run | $w^*$ at the start | Drop radius at 20 min | What the drops do |
| --- | ---: | ---: | --- |
| 10 per liter, 25 cm s⁻¹ | 3.7 cm s⁻¹ | 11.2 µm | grow for about 90 min, then shrink |
| 100 per liter, 25 cm s⁻¹ | 37 cm s⁻¹ | 4.2 µm | shrink from the start, gone at 21 min |
| 100 per liter, 1 m s⁻¹ | 37 cm s⁻¹ | 11.2 µm | grow to 11.3 µm at 14 min, then shrink |

<a id="theory-6.3.3-p12"></a>
Look at 20 min. The first and third runs both have drops of 11.2 µm, but in one they are growing and in the other shrinking. A size alone does not tell you which. In all three runs the crystals reach about 119 µm at 20 min, although the vapor pressure is far from constant. It follows $e_\text{liq}$ down as the air cools, from 191 Pa to 160 Pa in the second cloud and 86 Pa in the third run. The excess over ice rises with cooling while $G_\text{ice}$ falls, so their product averages nearly the same.

<a id="theory-6.3.3-p37"></a>
Where did the water come from? When the second cloud loses its last drops, at 21 min, the crystals have gained 0.73 g per kg of dry air. The drops gave all their 0.48 g, which is 65%, and vapor from the cooling air the rest. In the first cloud, over the same 21 min, the cooling air supplied everything the crystals gained and some for the drops as well.

### Growing now is not surviving

<a id="theory-6.3.3-p13"></a>
The third run changes direction although its updraft never does. By 14.2 min the crystals have grown from 50 to 104 µm and the air has cooled by 6.5 °C. Both raise $w^*$, from 0.37 to 1.0 m s⁻¹, and it passes the updraft. (The air has also expanded, so a liter now holds 92 crystals instead of 100. The lower pressure makes up for that.) The drops are largest at nearly the same time. In air colder than about −15 °C a crystal of given size takes vapor more slowly, yet $w^*$ keeps rising. As $e_\text{liq}$ falls, each gram of new ice lowers the supersaturation more. At −25 °C and 650 hPa the factor 0.74 in Equation 6.3.3.3 becomes 1.01.

<a id="theory-6.3.3-p38"></a>
Even the first cloud turns in the end. If its crystals stay, its drops reach 12.3 µm after about 90 min, in air at −26 °C, and then shrink.

<a id="theory-6.3.3-p14"></a>
Try a warmer case. Start the second cloud, 100 per liter at 25 cm s⁻¹, at −5 °C instead, where the excess over ice is only 0.050 and $w^*$ starts at 14 cm s⁻¹. What do the drops do? They grow at first, to 10.3 µm after about 9 min, and turn around as the threshold passes 25 cm s⁻¹. By 43 min they are gone. Warmth reversed the start and only delayed the end.

<a id="theory-6.3.3-p28"></a>
Can a strong updraft prevent the turn? Keep the start at −5 °C and 100 crystals per liter of 50 µm, but let the air rise faster. At 1 m s⁻¹ the drops grow to 14.3 µm and turn after 26 min. At 2 m s⁻¹ the threshold climbs too, but it is still just below the updraft when the air reaches −38 °C. The drops grow until they freeze by themselves. A published parcel model shows the same pair [[2]](#k07 "Korolev (2007) · p. 3374, Fig. 3, and p. 3375 · Parcel model with 100 crystals per liter of 50 µm radius, at 1 and 2 m/s. The figure shades air below −40 °C."). At 1 m s⁻¹ its liquid water peaks and then falls. At 2 m s⁻¹ the liquid still increases when the air reaches −40 °C. Both are models with the same physics, so their agreement does not test real clouds.

<a id="theory-6.3.3-p29"></a>
You can estimate the time to the turn by hand, for still-air uptake. Suppose that only the crystals change and the air does not. Then $w^*$ reaches the updraft $w$ when a crystal has grown from its radius $r_\text{ice}$ to $r_\text{ice}\,w/w^*$. By Equation 6.3.3.1 that takes

<a id="theory-6.3.3-eq4"></a>
[Equation 6.3.3.4](#theory-6.3.3-eq4) · Time to the turn, on a short climb

$$
t\approx\frac{(r_\text{ice}\,w/w^*)^2-r_\text{ice}^2}{2\,G_\text{ice}\,(e_\text{liq}/e_\text{ice}-1)} .
$$

<a id="theory-6.3.3-p39"></a>
Take the 30 crystals per liter of 80 µm radius again, at 20 cm s⁻¹. They must grow to $80\times20/17.8\approx90$ µm, which takes $(90^2-80^2)/(2\times30.7\times0.157)\approx180$ s, or 3 min. In the program the drops are largest at 2.9 min, by then at 10.01 µm. The air has risen only 35 m. On longer climbs cooling raises $w^*$ as well, and the drops can turn much sooner than the estimate says. For 20 per liter of 100 µm at 30 cm s⁻¹ it gives 54 min, during which the air would rise almost 1 km, and the program gives 32. For the run from −5 °C at 1 m s⁻¹ it gives almost six hours instead of 26 min. So multiply the time by the updraft first. Use the program if the climb comes out longer than about 50 m, or if the updraft is so close to the starting threshold that a small error in either changes the answer.

<a id="theory-6.3.3-p25"></a>
In short, the threshold tells you which way the drops go once the vapor has adjusted, and not how long they will last. Equal thresholds do not mean equal lifetimes. At 25 cm s⁻¹, 50 crystals per liter of 100 µm radius start with the same $w^*$ of 37 cm s⁻¹ as 100 per liter of 50 µm. But a large crystal gains radius more slowly than a small one, and the drops beside the large ones last 32 min instead of 21. Nor does shrinking mean a quick end. In air that does not rise at all, the first cloud’s drops, 10 µm beside 10 crystals per liter of 50 µm, need 80 min to disappear.

### What does the parcel leave out?

<a id="theory-6.3.3-p15"></a>
Falling is the most serious omission. In the 21 min that the second cloud’s drops last, solid spheres would fall about 840 m relative to the air while the air rises 317 m. At 50 µm radius such a sphere already falls at 0.26 m s⁻¹, as fast as this air rises. How many crystals the cloud loses depends on its depth and on how many arrive from above. Crystals that leave take their demand for vapor with them. The long times therefore describe air that somehow keeps its crystals.

<a id="theory-6.3.3-p16"></a>
Would other choices change the answer? For the second cloud and the third run they move the clock, not the direction in which the drops start. Both lie far enough from the threshold. We changed one input of the program at a time.

| Change | Second cloud, 25 cm s⁻¹ | Third run, 1 m s⁻¹ |
| --- | --- | --- |
| none | gone in 21 min | largest at 14 min |
| crystals take vapor 1.5 times as fast | gone in 13 min | largest at 5 min, gone in 24 |
| 2.2 times as fast | gone in 8 min | largest at 1 min, gone in 13 |
| 200 drops per cm³, twice the liquid | gone in 32 min | largest at 14 min |
| drops start at 5 µm | gone in 6 min | largest at 14 min, gone in 38 |

<a id="theory-6.3.3-p40"></a>
A factor of 1.5 stands for either of two effects. A plate a tenth as thick as it is wide takes vapor about 1.5 times as fast as a sphere of the same mass, and so, by our estimate, does a falling sphere of 100 µm radius compared with one in still air. The factor 2.2 stands for both together. We kept each factor constant, although the effect of falling grows with size.

### Do real clouds show it?

<a id="theory-6.3.3-p19"></a>
In autumn 2004 radar and lidar at Barrow, Alaska, tracked layered mixed-phase clouds. The median air motion in them was upward, at 0.40 m s⁻¹. Columns with stronger updrafts generally held more liquid and more ice per unit area [[7]](#shupe "Shupe et al. (2008) · abstract, p. 1304, p. 1313, pp. 1315–1316, and p. 1317, Table 1 · Liquid and ice water paths against updraft, and the statistics of retrieved vertical motion."). That agrees with $w>w^*$ but does not test the threshold. The study does not report crystal number, and new crystals or drops would also add water. Crystal size was estimated, with a median effective radius of 46 µm. The updraft was retrieved only where liquid was present, which may bias it upward. We found no study that measured updraft, crystal number, crystal size and drop growth in the same air.

<details class="theory-proof">
<summary>Show more cases · Flat crystals, sinking air and clouds that have lost their liquid</summary>

<a id="theory-6.3.3-p26"></a>
A thin disk has $C=2r/\pi$, so it takes 0.64 as much vapor as a sphere of the same radius [[1]](#lm "Lohmann & Mahrt (2026) · p. 304 · Capacitance of a sphere and of a thin disk."). A flat crystal takes *more* than a sphere of the same mass. Take a flattened ellipsoid of radius $r$ whose thickness is a tenth of its width. Its capacitance is $C=0.995\,r/\arcsin(0.995)=0.68\,r$, where $0.995=\sqrt{1-0.1^2}$. A sphere of equal mass has a radius of $0.1^{1/3}r=0.46\,r$, so the ratio is about 1.5.

<a id="theory-6.3.3-p30"></a>
Air streaming past a falling crystal thins the layer of air that vapor must cross. For large drops the uptake rises by the factor $f$ [[1]](#lm "Lohmann & Mahrt (2026) · p. 269, Eq. 8.62 · Ventilation of drops, for values of Sc^(1/3) Re^(1/2) above 1.4."). We borrow it for solid ice spheres of radius $r$ falling at speed $v$, as an estimate and not a measured law for ice. The fit is meant for values of $\mathrm{Sc}^{1/3}\mathrm{Re}^{1/2}$ above 1.4, which our spheres reach at about 65 µm radius. At 50 µm the uptake rises by only about a tenth.

<a id="theory-6.3.3-eq8" tabindex="-1"></a>
[Equation 6.3.3.8](#theory-6.3.3-eq8) · Faster uptake by a falling sphere

$$
\begin{aligned}
v&=\frac{2\rho_\text{ice}g\,r^2}{9\mu\,(1+0.15\,\mathrm{Re}^{0.687})},\qquad \mathrm{Re}=\frac{2rv\rho_\text{air}}{\mu}, \\[4pt]
f&=0.78+0.308\,\mathrm{Sc}^{1/3}\mathrm{Re}^{1/2},\qquad \mathrm{Sc}=\frac{\mu}{\rho_\text{air}D_\text{vap}} .
\end{aligned}
$$

<a id="theory-6.3.3-p31"></a>
The first line balances weight against a standard drag fit for solid spheres. At −15 °C and 650 hPa the viscosity of air is $\mu=1.64\times10^{-5}$ Pa s, its density $\rho_\text{air}=0.877$ kg m⁻³ and $\mathrm{Sc}=0.63$. A sphere of 80 µm radius then falls at 0.54 m s⁻¹, with $f=1.35$, and one of 100 µm at 0.75 m s⁻¹, with $\mathrm{Re}=8.0$ and $f=1.53$. At 300 µm it falls at 2.6 m s⁻¹, with $f=3.2$. Multiply $w^*$ by $f$. Real plates fall more slowly.

<a id="theory-6.3.3-p17"></a>
Can both phases shrink? Set $e=e_\text{ice}$, so that ice only holds its size, and let the $N_\text{drop}$ drops per volume supply the vapor.

<a id="theory-6.3.3-eq9" tabindex="-1"></a>
[Equation 6.3.3.9](#theory-6.3.3-eq9) · Downdraft at which ice stops growing

$$
w_\text{down}=-0.0736\ \text{m}^3\,\text{s}^{-1}\;N_\text{drop}r_\text{drop} .
$$

<a id="theory-6.3.3-p27"></a>
The factor follows from the same steps as $w^*$, with the roles of drops and ice exchanged, at −15 °C and 650 hPa. For 100 drops per cm³ of 10 µm the air would have to sink at 74 m s⁻¹, because evaporating drops keep it moist. Such speeds are unrealistic for typical clouds [[6]](#km03 "Korolev & Mazin (2003) · p. 2964, Eq. 23 and text · Downdraft needed for drops and ice to evaporate together."), though a cloud with few or small drops needs less. Mixing with dry air is the likelier route [[2]](#k07 "Korolev (2007) · p. 3374 · Entrainment of dry air as the likely cause of joint evaporation.").

<a id="theory-6.3.3-p18"></a>
A cloud that has already lost its liquid must meet two conditions to form drops again. The updraft must exceed $w^*$, and the air must rise far enough to reach saturation over liquid [[8]](#kf08 "Korolev & Field (2008) · abstract, p. 66, and §2 · Two necessary conditions for activating liquid in an ice cloud.").

</details>

<details class="theory-proof">
<summary>Show the calculation · First block, the three ranges and the threshold</summary>

<a id="theory-6.3.3-p20"></a>
You need the Python packages `numpy`, `scipy` and `particula`. This block and the next also produced Figure 6.3.3.1 and its table. Particula supplies the conductivity of air, the growth rate of a sphere and Buck's formula for saturation. Below 0 °C that formula returns the value over *ice*, here the same 165.3 Pa as Equation 6.3.1.2, so the block writes out the liquid curve of Equation 6.3.1.2. Vapor diffuses at the rate used in Section 6.1.

<a id="theory-6.3.3-eq10" tabindex="-1"></a>
[Equation 6.3.3.10](#theory-6.3.3-eq10) · Diffusivity of vapor, in m² s⁻¹

$$
D_\text{vap}=2.11\times10^{-5}\left(\frac{T}{273.15\ \text{K}}\right)^{1.94}\frac{101{,}325\ \text{Pa}}{p} .
$$

```python
import numpy as np
import particula as par

gravity = 9.81  # m/s²
gas_constant_air, gas_constant_vapor = 287.05, 461.5  # J/(kg K)
heat_capacity = 1005.0  # J/(kg K), dry air
heat_condensing, heat_depositing = 2.54e6, 2.84e6  # J/kg, near −15 °C


def get_liquid_saturation(temperature):
    """Vapor pressure over liquid water (Pa), Murphy and Koop fit."""
    log_temperature = np.log(temperature)
    warm_part = 54.842763 - 6763.22 / temperature
    warm_part += -4.21 * log_temperature + 0.000367 * temperature
    cold_part = 53.878 - 1331.22 / temperature
    cold_part += -9.44523 * log_temperature + 0.014025 * temperature
    blend = np.tanh(0.0415 * (temperature - 218.8))
    return np.exp(warm_part + blend * cold_part)


def get_dry_density(temperature, air_pressure):
    """Dry air in saturated air (kg/m³)."""
    dry_pressure = air_pressure - get_liquid_saturation(temperature)
    return dry_pressure / (gas_constant_air * temperature)


def get_growth_rate(
    radius, vapor_pressure, saturation, latent_heat, temperature, air_pressure
):
    """Mass one sphere gains from vapor (kg/s), negative when it loses."""
    diffusivity = 2.11e-5 * (temperature / 273.15) ** 1.94  # m²/s
    diffusivity *= 101325 / air_pressure
    transport = par.dynamics.get_first_order_mass_transport_k(
        radius, vapor_transition=1.0, diffusion_coefficient=diffusivity
    )
    return par.dynamics.get_mass_transfer_rate_latent_heat(
        pressure_delta=vapor_pressure - saturation,
        first_order_mass_transport=transport,
        temperature=temperature,
        molar_mass=0.018015,  # kg/mol, water
        latent_heat=latent_heat,
        thermal_conductivity=par.gas.get_thermal_conductivity(temperature),
        vapor_pressure_surface=saturation,
        diffusion_coefficient=diffusivity,
    )


def get_threshold_updraft(
    crystals_per_volume, crystal_radius, temperature, air_pressure
):
    """Updraft (m/s) that supplies exactly the vapor the crystals take."""
    over_liquid = get_liquid_saturation(temperature)
    over_ice = par.gas.get_buck_vapor_pressure(temperature)
    uptake = crystals_per_volume * get_growth_rate(
        crystal_radius, over_liquid, over_ice, heat_depositing,
        temperature, air_pressure,
    )  # kg per m³ of air per s
    uptake /= get_dry_density(temperature, air_pressure)  # per kg of dry air
    step = 0.01  # K, to take the slope of the liquid curve
    warming = np.log(
        get_liquid_saturation(temperature + step)
        / get_liquid_saturation(temperature - step)
    ) / (2 * step)  # relative rise of the liquid curve, 1/K
    gain_per_meter = gravity * (
        warming / heat_capacity - 1 / (gas_constant_air * temperature)
    )
    loss_per_vapor = warming * heat_depositing / heat_capacity
    loss_per_vapor += (
        gas_constant_vapor * air_pressure / (gas_constant_air * over_liquid)
    )
    return loss_per_vapor * uptake / gain_per_meter


temperature, air_pressure = 258.15, 65000.0  # K and Pa: −15 °C, 650 hPa
over_liquid = get_liquid_saturation(temperature)
over_ice = par.gas.get_buck_vapor_pressure(temperature)  # ice below 0 °C
print(f"Saturation: liquid {over_liquid:.1f} Pa, ice {over_ice:.1f} Pa")
for vapor_pressure in (150.0, 180.0, 200.0):  # Pa
    air = (temperature, air_pressure)
    drop = get_growth_rate(
        10e-6, vapor_pressure, over_liquid, heat_condensing, *air
    )
    crystal = get_growth_rate(
        50e-6, vapor_pressure, over_ice, heat_depositing, *air
    )
    print(
        f"{vapor_pressure:.0f} Pa: drop {drop * 1e12:+.2f} ng/s, "
        f"crystal {crystal * 1e12:+.2f} ng/s"
    )

crystal_radius = 50e-6  # m, change this and run again
for crystals_per_liter in (10, 100):
    updraft = get_threshold_updraft(
        crystals_per_liter * 1000, crystal_radius, temperature, air_pressure
    )
    print(
        f"{crystals_per_liter} crystals per liter: "
        f"drops hold their size at {updraft * 100:.1f} cm/s"
    )
```

```text
Saturation: liquid 191.3 Pa, ice 165.3 Pa
150 Pa: drop -0.91 ng/s, crystal -1.64 ng/s
180 Pa: drop -0.25 ng/s, crystal +1.57 ng/s
200 Pa: drop +0.19 ng/s, crystal +3.71 ng/s
10 crystals per liter: drops hold their size at 3.7 cm/s
100 crystals per liter: drops hold their size at 36.8 cm/s
```

<a id="theory-6.3.3-p21"></a>
Notice the signs in the three middle lines. The drop changes sign between 180 and 200 Pa and the crystal between 150 and 180. The thresholds agree with the table above. To test your own cloud, change the crystal radius or the numbers per liter. The temperature and pressure above it can change too. The second block takes its own values, in the calls on its last lines.

</details>

<details class="theory-proof">
<summary>Show the calculation · Second block, seven rising parcels</summary>

<a id="theory-6.3.3-p22"></a>
The second block continues the first. Each call lifts one closed parcel until the drops shrink to 0.5 µm, the air reaches −38 °C or the time is up, after 40 min unless `minutes` says otherwise. The particles exchange vapor only with the air, so total water per kg of dry air must not change. As air expands, $N$ and $\rho_\text{dry}$ fall together, so $N/\rho_\text{dry}$, the number per kg of dry air, stays fixed. With $\rho_\text{w}=997$ kg m⁻³ for liquid water, the block checks this sum.

<a id="theory-6.3.3-eq11" tabindex="-1"></a>
[Equation 6.3.3.11](#theory-6.3.3-eq11) · Water conserved in the parcel

$$
q_\text{vap}+\frac{4\pi}{3\rho_\text{dry}}\left(\rho_\text{w}N_\text{drop}r_\text{drop}^3+\rho_\text{ice}N_\text{ice}r_\text{ice}^3\right)=\text{constant} .
$$

```python
from scipy.integrate import solve_ivp

sphere = 4 / 3 * np.pi
water_density, ice_density = 997.0, 917.0  # kg/m³
gas_ratio = gas_constant_air / gas_constant_vapor


def run_parcel(
    crystals_per_liter, updraft, temperature=258.15, pressure=65000.0,
    minutes=40, crystal_radius=50e-6, drop_radius=10e-6, drops_per_cm3=100,
    uptake=1.0,
):
    """Lift one closed parcel at a fixed updraft (m/s) and print its drops.

    Radii are in m. uptake multiplies the vapor each crystal takes, for
    crystals that are not spheres. Returns the solver result and w* (m/s).
    """
    vapor_pressure = get_liquid_saturation(temperature)
    dry_density = get_dry_density(temperature, pressure)
    drops = drops_per_cm3 * 1e6 / dry_density  # per kg of dry air
    crystals = crystals_per_liter * 1000 / dry_density  # per kg of dry air
    vapor = gas_ratio * vapor_pressure / (pressure - vapor_pressure)  # kg/kg

    def get_changes(time, state):
        temperature, pressure, vapor, drop_radius, crystal_radius = state
        vapor_pressure = pressure * vapor / (gas_ratio + vapor)
        over_liquid = get_liquid_saturation(temperature)
        over_ice = par.gas.get_buck_vapor_pressure(temperature)
        air = (temperature, pressure)
        drop_gain = get_growth_rate(
            drop_radius, vapor_pressure, over_liquid, heat_condensing, *air
        )
        crystal_gain = uptake * get_growth_rate(
            crystal_radius, vapor_pressure, over_ice, heat_depositing, *air
        )
        to_drops, to_ice = drops * drop_gain, crystals * crystal_gain
        heating = heat_condensing * to_drops + heat_depositing * to_ice
        return [
            (heating - gravity * updraft) / heat_capacity,
            -gravity * updraft * pressure / (gas_constant_air * temperature),
            -to_drops - to_ice,
            drop_gain / (3 * sphere * water_density * drop_radius**2),
            crystal_gain / (3 * sphere * ice_density * crystal_radius**2),
        ]

    def drops_gone(time, state):
        return state[3] - 0.5e-6  # m, below this the drops count as gone

    def drops_freeze(time, state):
        return state[0] - 235.15  # K, −38 °C, drops freeze by themselves

    drops_gone.terminal = drops_freeze.terminal = True
    start = [temperature, pressure, vapor, drop_radius, crystal_radius]
    seconds = np.arange(0, 60 * minutes + 1, 6)
    run = solve_ivp(
        get_changes, (0, seconds[-1]), start, method="LSODA",
        t_eval=seconds, events=(drops_gone, drops_freeze),
        rtol=1e-8, atol=1e-12,
    )
    assert run.success, run.message
    temperature, pressure, vapor, drop_radius, crystal_radius = run.y
    threshold = uptake * get_threshold_updraft(
        crystals * get_dry_density(temperature, pressure),
        crystal_radius, temperature, pressure,
    )
    water = vapor + sphere * drops * water_density * drop_radius**3
    water += sphere * crystals * ice_density * crystal_radius**3
    largest = np.argmax(drop_radius)
    gone, frozen = (times / 60 for times in run.t_events)  # min, or empty
    ahead = np.flatnonzero(threshold >= updraft)  # where w* reaches the updraft
    if ahead.size and ahead[0] > 0:
        pair = slice(ahead[0] - 1, ahead[0] + 1)
        crossing = np.interp(updraft, threshold[pair], run.t[pair]) / 60
        passes = f"after {crossing:.1f} min"
    else:
        passes = "from the start" if ahead.size else "never in this run"
    if run.t[-1] >= 1200:
        at_20_min = f"{np.interp(1200, run.t, drop_radius) * 1e6:.1f} µm"
    else:
        at_20_min = "gone" if gone.size else "outside this run"
    print(
        f"\n{crystals_per_liter} per liter, {updraft} m/s, "
        f"{start[0] - 273.15:.0f} °C\n"
        f"  drops at 20 min: {at_20_min}\n"
        "  largest sampled radius: "
        f"{drop_radius[largest] * 1e6:.2f} µm "
        f"at {run.t[largest] / 60:.1f} min\n"
        f"  threshold {threshold[0]:.2f} m/s at the start, "
        f"above the updraft {passes}\n"
        f"  drops gone: {f'{gone[0]:.1f} min' if gone.size else 'not yet'}, "
        f"water error {np.ptp(water) / water[0]:.0e}"
    )
    if frozen.size:
        trend = "growing" if largest == run.t.size - 1 else "shrinking"
        print(f"  stopped at -38 °C after {frozen[0]:.1f} min, drops {trend}")
    return run, threshold


run_parcel(10, 0.25)
run_parcel(100, 0.25)
run_parcel(100, 1.0)
run_parcel(100, 0.25, temperature=268.15, minutes=60)  # start at −5 °C
run_parcel(30, 0.2, crystal_radius=80e-6)  # the hand estimate
run_parcel(100, 1.0, temperature=268.15)  # the published pair, slower
run_parcel(100, 2.0, temperature=268.15)  # and faster, to −38 °C
```

```text

10 per liter, 0.25 m/s, -15 °C
  drops at 20 min: 11.2 µm
  largest sampled radius: 11.79 µm at 40.0 min
  threshold 0.04 m/s at the start, above the updraft never in this run
  drops gone: not yet, water error 2e-08

100 per liter, 0.25 m/s, -15 °C
  drops at 20 min: 4.2 µm
  largest sampled radius: 10.00 µm at 0.0 min
  threshold 0.37 m/s at the start, above the updraft from the start
  drops gone: 21.1 min, water error 8e-07

100 per liter, 1.0 m/s, -15 °C
  drops at 20 min: 11.2 µm
  largest sampled radius: 11.31 µm at 14.3 min
  threshold 0.37 m/s at the start, above the updraft after 14.2 min
  drops gone: not yet, water error 1e-07

100 per liter, 0.25 m/s, -5 °C
  drops at 20 min: 9.9 µm
  largest sampled radius: 10.27 µm at 9.3 min
  threshold 0.14 m/s at the start, above the updraft after 9.1 min
  drops gone: 42.7 min, water error 5e-07

30 per liter, 0.2 m/s, -15 °C
  drops at 20 min: 9.6 µm
  largest sampled radius: 10.01 µm at 2.9 min
  threshold 0.18 m/s at the start, above the updraft after 2.7 min
  drops gone: not yet, water error 2e-07

100 per liter, 1.0 m/s, -5 °C
  drops at 20 min: 14.1 µm
  largest sampled radius: 14.28 µm at 26.3 min
  threshold 0.14 m/s at the start, above the updraft after 26.1 min
  drops gone: not yet, water error 3e-07

100 per liter, 2.0 m/s, -5 °C
  drops at 20 min: 16.9 µm
  largest sampled radius: 17.37 µm at 36.4 min
  threshold 0.14 m/s at the start, above the updraft never in this run
  drops gone: not yet, water error 5e-07
  stopped at -38 °C after 36.5 min, drops growing
```

<a id="theory-6.3.3-p23"></a>
Notice the pairs of times. Wherever the threshold passes the updraft, the drops are largest within 0.2 min of that moment. Gaps that small lie within the approximations behind $w^*$. The last two runs are the pair from −5 °C. In the faster one the threshold comes close but never passes, and the drops are still growing when the program stops at −38 °C, where they would freeze by themselves.

<a id="theory-6.3.3-p32"></a>
Now change something.

- `run_parcel(10, 0.25, minutes=180)` shows the first cloud turn after about 90 min.
- `run_parcel(100, 0.25, uptake=1.5)` gives the second line of the table of changes above. Use 1.0 in place of 0.25 for its last column. For the other lines put `uptake=2.2`, `drops_per_cm3=200` or `drop_radius=5e-6` in place of `uptake=1.5`.
- `run_parcel(30, 0.2, crystal_radius=80e-6, uptake=1.35)` reverses the example, because its crystals now take vapor as fast as we estimate for falling spheres. The parcel still keeps them all.
- `pressure` and `temperature` set where the climb starts.

Each call also returns the run and the threshold at the times `run.t`. The rows of `run.y` hold temperature, pressure, vapor, drop radius and crystal radius.

<a id="theory-6.3.3-p33"></a>
How far can you trust these times? The program keeps latent heats constant and neglects the weight and heat capacity of water. We compared it with a separate, fuller program that includes them, uses the Murphy and Koop fit over ice and stops at 0.2 µm.

| Result | Printed program | Fuller program |
| --- | ---: | ---: |
| 100 per liter, 25 cm s⁻¹, drop radius at 20 min | 4.2 µm | 4.0 µm |
| the same run, drops gone | 21.1 min | 21.0 min |
| 100 per liter, 1 m s⁻¹, drops largest | 14.3 min | 14.2 min |
| 100 per liter, 25 cm s⁻¹, start at −5 °C, drops gone | 42.7 min | 42.4 min |
| 10 per liter, 25 cm s⁻¹, drops largest | 91.3 min | 90.4 min |

Particula has no functions for freezing, riming or secondary ice, so neither program makes new crystals. With its fits for conductivity and for saturation over ice, and the rounded constants of the listing, the threshold factor at −15 °C and 650 hPa is 0.0736 m³ s⁻¹, against 0.0739 in the coefficient table.

</details>

<a id="theory-6.3.3-p24"></a>
At Barrow the number of the crystals was missing, and no single drop was followed. Size follows from growth, which we can calculate. Number we simply chose for our two clouds, and it matters in direct proportion. Ten times as many crystals of one size need ten times the updraft. What sets the number in a real cloud?

<a id="theory-6.3.4"></a>
## 6.3.4 Secondary ice production and ice number budgets

<a id="theory-6.3.4-p1"></a>
Follow a parcel of air and count its crystals. Air expands as it rises, which thins the crystals without removing any. So count them per kilogram of dry air, $N_\text{ice}/\rho_\text{dry}$. This count can change in four ways.

<a id="theory-6.3.4-eq1"></a>
[Equation 6.3.4.1](#theory-6.3.4-eq1) · Budget of crystal number

$$
\frac{d}{dt}\!\left(\frac{N_\text{ice}}{\rho_\text{dry}}\right)=\text{primary}+\text{arrivals}+\text{secondary}-\text{losses} .
$$

<a id="theory-6.3.4-p2"></a>
All terms are crystals per kilogram of dry air per second. *Primary* ice starts on INP or by homogeneous freezing. *Arrivals* fall in from above, mix in from the side or blow up from a snowy surface. *Secondary* ice comes from ice that already exists, or from a drop that shatters as it freezes [[1]](#lm "Lohmann & Mahrt (2026) · §9.4, pp. 309–311 · Secondary ice from existing crystals and from freezing drops."). *Losses* include falling out, sticking together and turning to vapor. If crystals outnumber INP, which term made the difference?

<a id="theory-6.3.4-p3"></a>
The numbers alone cannot say. Two days at Ny-Ålesund, with the same instruments, show the range [[5]](#pasquier "Pasquier et al. (2022) · pp. 15584–15587, Fig. 3 · INP and crystal concentrations on 10 and 11 November 2019. INP on 10 November digitized by us.").

| Per liter of air | 10 November 2019 | 11 November 2019 |
| --- | ---: | ---: |
| Cloud-top temperature | −16.9 °C | −11 to −13.5 °C |
| INP active at cloud top | 0.003–0.018 (read from a plot) | 0.001–0.009 |
| Ice crystals | 0.025 (mean) | up to 150 |
| Crystals 25 to 106 µm long with clean shapes | none seen | up to 90 |

<a id="theory-6.3.4-p4"></a>
On the first day INP can account for the crystals within their uncertainty, a factor of 2, and the day's scatter. On the second the peak crystal count was about 17,000 times the highest INP estimate at cloud-top temperature. Do not read that as a multiplication factor. It divides a peak, averaged over at most 5 min in the cloud, by a one-hour sample taken at the ground.

<a id="theory-6.3.4-p19"></a>
The better evidence for new ice nearby is the last row, because small crystals are young. The authors take a crystal to stay near its place of origin for one or two minutes. In that time, at saturation over liquid, a plate or column can grow 50 to 150 µm long, so these had probably not come far. A solid sphere would be slower, because it adds ice on all sides instead of along one or two. By Equation 6.3.3.1 it needs about 9 min to grow from almost nothing to 106 µm across, a radius of 53 µm, at −4.5 °C, 650 hPa and saturation over liquid. At the higher pressure near the ground vapor diffuses more slowly, and it needs longer still. In drier air any crystal grows more slowly and could have traveled.

<a id="theory-6.3.4-p20"></a>
The authors infer shattering drops and colliding ice, mainly from frozen drops and crystal shapes [[5]](#pasquier "Pasquier et al. (2022) · pp. 15582–15583 and 15587 · Small clean crystals as a sign of recent local production, and the inferred mechanisms."). That is a judgment about the mechanism, not a measurement of it.

### Does each crystal hold its own INP?

<a id="theory-6.3.4-p5"></a>
Comparing two concentrations assumes that both describe the same air. Another test avoids that. Mignani and colleagues caught single branched crystals more than 1.3 mm across at Jungfraujoch, a mountain station in Switzerland. Crystals of that shape grow between −12 and −17 °C. Each was melted and cooled again. If an INP started the crystal, it should be in the melt and freeze it at about the same temperature. What fraction would you expect to freeze by −17 °C?

<a id="theory-6.3.4-p6"></a>
Only 24 of 190 did, about one in eight. Counting uncertainty alone allows 9 to 18% (a 95% interval that we calculated). Of 190 blanks of clean water, one had frozen by then [[9]](#mignani "Mignani et al. (2019) · pp. 879–882, §§2.1–3, Fig. 2 · Collection, refreezing test, blanks, assumptions and results."). The crystals may have started colder than they grew. Allowing for −20 °C raises the count to 37, about one in five.

<details class="theory-proof">
<summary>Show the calculation · The interval around one in eight</summary>

<a id="theory-6.3.4-p22"></a>
Of $n=190$ crystals, $k=24$ froze. Wilson's interval uses $z=1.96$ for 95%.

<a id="theory-6.3.4-eq2" tabindex="-1"></a>
[Equation 6.3.4.2](#theory-6.3.4-eq2) · Interval for a fraction

$$
\frac{k+z^2/2}{n+z^2}\pm\frac{z}{n+z^2}\sqrt{\frac{k(n-k)}{n}+\frac{z^2}{4}}=0.134\pm0.047 .
$$

<a id="theory-6.3.4-p13"></a>
The interval runs from 8.6 to 18.1%. It covers chance in the counting and none of the assumptions that the interpretation needs.

</details>

<a id="theory-6.3.4-fig1"></a>
![Paired bars count how many of 190 melted dendrites, filled, and of 190 blanks, hatched, froze in each 1 degree step as they were cooled from minus 12 to minus 25 degrees Celsius. Colder is to the right. From minus 12 the crystal counts are 5, 3, 6, 3, 7, 2, 3, 8, 10, 21, 20, 14 and 17. The blank counts are 0, 0, 0, 0, 1, 0, 0, 1, 1, 4, 7, 12 and 15. A solid vertical line at minus 17 degrees is labeled 24 of 190, and a dashed one at minus 20 degrees is labeled 37 of 190, the crystals frozen by those temperatures. A note states that 71 of 190 crystals did not freeze by minus 25 degrees.](../../images/mixed-phase-clouds/dendrites.svg)

[**Figure 6.3.4.1.**](#theory-6.3.4-fig1) Single branched crystals caught at Jungfraujoch were melted and cooled again. By −17 °C, 24 of 190 had frozen, about one in eight, and by −20 °C 37 of 190, about one in five. Below about −21 °C the blanks (hatched) freeze as well, so the coldest steps say little about the crystals. Counts are bar heights read from Fig. 2 of Mignani et al. (2019), CC BY 4.0, redrawn.

<a id="theory-6.3.4-p7"></a>
The authors conclude that the other seven in eight were likely secondary ice. Even counting every INP active down to −20 °C, they still assign 81% to it. This rests on four assumptions [[9]](#mignani "Mignani et al. (2019) · pp. 881–882 · Four assumptions behind the interpretation, and the estimate for riming."). First, an INP freezes water at the same temperature the second time. Second, the crystals were not frost blown off a surface. Third, they did not start colder than the test allows. Fourth, the INP they held had not been picked up later from cloud drops that froze onto them.

<a id="theory-6.3.4-p21"></a>
The authors checked the last one. At least 82% of the crystals carried such frozen drops, but by their estimate fewer than 1% gained an INP that way. Strictly, the test shows which melts refroze by −17 °C. A melt that did not could still have held an INP that had lost its activity. Nor does the test say what made the other crystals. One in eight does not carry over to our clouds either, because it describes large branched crystals at one site.

### Can we name the mechanism?

<a id="theory-6.3.4-p8"></a>
When supercooled drops strike ice and freeze onto it, which is called [*riming*](../dynamics/storm-electricity.md#theory-14.3.1-p1), they can build a heavy pellet called *graupel*. In *rime splintering*, the best-known candidate, the freezing drops throw off small splinters. It does not suit our clouds. It was reported between −3 and −8 °C, with drops larger than about 12.5 µm in radius [[1]](#lm "Lohmann & Mahrt (2026) · §9.4, pp. 309–311 · Conditions for rime splintering, and other mechanisms near −15 °C."), and ours are at −15 °C with 10 µm drops. Near −15 °C, laboratory work points to colliding crystals and large freezing drops [[1]](#lm "Lohmann & Mahrt (2026) · §9.4, pp. 310–311 · Collisional break-up most active at −16 °C, and most splinters from freezing drops at −15 °C."), and our clouds have no large drops.

<a id="theory-6.3.4-p9"></a>
Even near −5 °C, laboratories disagree on the rate of rime splintering. Work from the 1970s found about 350 splinters per milligram of the frozen drops, called rime, near −5 °C [[10]](#seidel "Seidel et al. (2024) · p. 5248 · Classic rate of Hallett and Mossop (1974), which we did not read."). Seidel and colleagues could not reproduce efficient splintering between −4 and −10 °C. Their pooled dry-growth runs at −5 °C give at most 7.6 detected particles per milligram, a value set mostly by a single run [[10]](#seidel "Seidel et al. (2024) · pp. 5253–5254, Table 3, and Supplement, p. 11, Table S3 · Pooled maximum of 7.6 per milligram and the run that sets it."). Most earlier laboratories reported maxima from zero to several hundred [[11]](#kl20 "Korolev & Leisner (2020) · Table 2, p. 11781 · Maximum rates of splinter production in earlier laboratory studies."). What would they mean for one pellet? Let it be 1 mm across, fall at 1.2 m s⁻¹ through 0.5 g of liquid per m³ and catch every drop in its path. It would then throw off about 10 splinters per minute at the classic rate or 0.2 at the recent one. We calculated both numbers for this example, and a pellet that catches half the drops makes half as many. The comparison does not show that efficient splintering never occurs.

<details class="theory-proof">
<summary>Show the calculation · Rime on one pellet</summary>

<a id="theory-6.3.4-p11"></a>
A pellet of radius $r=0.5$ mm falls at $v=1.2$ m s⁻¹ [[1]](#lm "Lohmann & Mahrt (2026) · p. 305, Table 9.2 · Fall speed of conical graupel.") through liquid water $L=0.5$ g m⁻³. If it collects every drop in its path, its mass $m$ grows at

<a id="theory-6.3.4-eq3" tabindex="-1"></a>
[Equation 6.3.4.3](#theory-6.3.4-eq3) · Rime gathered, an upper bound

$$
\frac{dm}{dt}=\pi r^2vL=4.7\times10^{-10}\ \text{kg s}^{-1}=0.028\ \text{mg min}^{-1} .
$$

<a id="theory-6.3.4-p12"></a>
Multiply by 350 or 7.6 per mg to get 9.9 or 0.21 splinters per minute. The classic yield was measured at a higher collision speed, 2.7 m s⁻¹. The run that sets the 7.6 gave more than 20 crystals from only 0.2 to 0.3 mg of rime, so by our division its own yield was above 67 per mg, and splinters smaller than 3.3 µm across could have been missed.

</details>

### Were the extra crystals really there?

<a id="theory-6.3.4-p14"></a>
Some extra crystals exist only in the instrument. A large crystal can [shatter on the tip of a probe](../measurements/airborne-cloud-probes.md#theory-10.22.2-p18) and be counted many times. On one flight through ice cloud with large branched crystals and plates between −12 and −17 °C, a standard probe recorded 300 to 1,600 particles per liter before correction. A probe with modified tips and filtering gave 20 to 80 [[12]](#kf15 "Korolev & Field (2015) · pp. 766–767 · Concentrations from a standard probe without filtering and a modified probe with filtering. The ratio is ours."). Comparing the low ends and the high ends of the two ranges gives factors of 15 and 20. Neither probe gives an exact count. This error does not touch the Jungfraujoch result, where the crystals were caught by hand.

### Do new splinters matter at once?

<a id="theory-6.3.4-p15"></a>
Real splinters start small. Put seven new spheres of 10 µm radius beside each crystal of 100 µm radius. The number rises eightfold at once, but $N_\text{ice}C$, and with it $w^*$, rises only 1.7-fold. At fixed temperature and pressure, $w^*$ reaches eight times its old value only when the eight capacitances add up to 800 µm, so the splinters must first grow.

### What can each observation tell us?

<a id="theory-6.3.4-p18"></a>
None of these observations names a process by itself. Some argue against an explanation, under stated assumptions. Others only show what was possible.

| Observation | What it argues against | What stays open |
| --- | --- | --- |
| Crystals outnumber measured active INP | Local primary ice alone, if the samples represent the same air and history | Sampling differences, colder history, arrivals, secondary ice, probe fragments |
| A crystal's melt did not refreeze by −17 °C | An INP start for it, if the four assumptions hold | Colder start, lost activity, or secondary ice |
| Many small, clean crystals | Long growth near saturation over liquid | Slow growth in drier air, transport, or production nearby |
| Cloud between −3 and −8 °C | Nothing | Whether splintering took place |
| Liquid beside ice | Nothing about $w^*$ | Growing drops, or slowly shrinking ones |

### Back to the two clouds

<a id="theory-6.3.4-p16"></a>
Which grows, the ice or the drops? In our calculation ice grows in both clouds, because the drops hold the air near saturation over liquid. At 25 cm s⁻¹ the drops grow beside 10 crystals per liter and vanish in 21 min beside 100. At 1 m s⁻¹ they grow beside 100 too, until larger crystals in colder air demand more than the updraft supplies. The same turn waits for the drops beside 10 crystals, after about 90 min. All of this assumes that the crystals stay with the air.

> Whether drops grow beside ice depends on whether rising air supplies vapor faster than the crystals take it. That demand depends on the crystals' number and size, and a count of ice-nucleating particles gives neither.

<a id="theory-6.3.4-p17"></a>
Our crystals never left the air they grew in. Real ones fall, and they carry water and particles with them. When does that clean the air, and when does it only move material lower? [Section 6.4](cloud-processing-wet-deposition.md#theory-6.4), on cloud processing, scavenging and wet deposition, takes up that question.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="lm"></a>
[1] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds: From the Microscale to Climate*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). p. 94, Table 3.1, §3.4.6, p. 96, Eqs. 3.80–3.81, p. 284, Fig. 9.5, p. 281, §9.1.2, pp. 290–291, pp. 303–305, Eqs. 9.16–9.17 and Table 9.2, p. 269, Eq. 8.62, and §9.4, pp. 309–311. The saturation fits are attributed there to D. M. Murphy and T. Koop (2005), [doi:10.1256/qj.04.94](https://doi.org/10.1256/qj.04.94), which we did not read. Return to [the two values](#theory-6.3.1-p1), [the figure](#theory-6.3.1-p5), [the fits](#theory-6.3.1-p7), [critical size and homogeneous freezing](#theory-6.3.2-p1), [immersion freezing](#theory-6.3.2-p2), [the growth of a crystal](#theory-6.3.3-p1), [the disk](#theory-6.3.3-p26), [falling drops](#theory-6.3.3-p30), [secondary ice](#theory-6.3.4-p2), [the splintering window](#theory-6.3.4-p8) or [the fall speed](#theory-6.3.4-p11).

<a id="k07"></a>
[2] Alexei Korolev (2007). “Limitations of the Wegener–Bergeron–Findeisen Mechanism in the Evolution of Mixed-Phase Clouds.” *Journal of the Atmospheric Sciences* 64, 3372–3375. [doi:10.1175/JAS4035.1](https://doi.org/10.1175/JAS4035.1). p. 3373, Eqs. 1–3 and Fig. 1, p. 3374 and Fig. 3, and p. 3375. Return to [the three ranges](#theory-6.3.1-p3), [the published parcel](#theory-6.3.3-p28) or [dry air](#theory-6.3.3-p27).

<a id="sp"></a>
[3] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). p. 747, Eq. 17.94. [Return to the low estimate](#theory-6.3.2-p4).

<a id="stull"></a>
[4] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. p. 195, Fig. 7.10. [Return to the high estimate](#theory-6.3.2-p4).

<a id="pasquier"></a>
[5] Julie Thérèse Pasquier, Jan Henneberger, Fabiola Ramelli, Annika Lauber and others (2022). “Conditions favorable for secondary ice production in Arctic mixed-phase clouds.” *Atmospheric Chemistry and Physics* 22, 15579–15601. [doi:10.5194/acp-22-15579-2022](https://doi.org/10.5194/acp-22-15579-2022). pp. 15582–15587, Fig. 3. INP were sampled at the ground. Return to [the two temperatures](#theory-6.3.2-p7), [the two days](#theory-6.3.4-p3) or [the mechanisms](#theory-6.3.4-p20).

<a id="km03"></a>
[6] Alexei V. Korolev and Ilia P. Mazin (2003). “Supersaturation of Water Vapor in Clouds.” *Journal of the Atmospheric Sciences* 60, 2957–2974. [doi:10.1175/1520-0469(2003)060&lt;2957:SOWVIC&gt;2.0.CO;2](https://doi.org/10.1175/1520-0469%282003%29060%3C2957:SOWVIC%3E2.0.CO;2). p. 2959, Eq. 9, and p. 2964, Eqs. 22–23. Return to [the threshold updraft](#theory-6.3.3-p4) or [the downdraft](#theory-6.3.3-p27).

<a id="shupe"></a>
[7] Matthew D. Shupe, Pavlos Kollias, P. Ola G. Persson and Greg M. McFarquhar (2008). “Vertical Motions in Arctic Mixed-Phase Stratiform Clouds.” *Journal of the Atmospheric Sciences* 65, 1304–1322. [doi:10.1175/2007JAS2479.1](https://doi.org/10.1175/2007JAS2479.1). Abstract, p. 1313, pp. 1315–1316, and p. 1317, Table 1. [Return to the clouds at Barrow](#theory-6.3.3-p19).

<a id="kf08"></a>
[8] Alexei Korolev and Paul R. Field (2008). “The Effect of Dynamics on Mixed-Phase Clouds: Theoretical Considerations.” *Journal of the Atmospheric Sciences* 65, 66–86. [doi:10.1175/2007JAS2355.1](https://doi.org/10.1175/2007JAS2355.1). Abstract and §2. [Return to the two conditions](#theory-6.3.3-p18).

<a id="mignani"></a>
[9] Claudia Mignani, Jessie M. Creamean, Lukas Zimmermann, Christine Alewell and Franz Conen (2019). “New type of evidence for secondary ice formation at around −15 °C in mixed-phase clouds.” *Atmospheric Chemistry and Physics* 19, 877–886. [doi:10.5194/acp-19-877-2019](https://doi.org/10.5194/acp-19-877-2019). pp. 879–882, Fig. 2. Return to [the count](#theory-6.3.4-p6) or [the assumptions](#theory-6.3.4-p7).

<a id="seidel"></a>
[10] Johanna S. Seidel, Alexei A. Kiselev, Alice Keinert, Frank Stratmann, Thomas Leisner and Susan Hartmann (2024). “Secondary ice production – no evidence of efficient rime-splintering mechanism.” *Atmospheric Chemistry and Physics* 24, 5247–5263. [doi:10.5194/acp-24-5247-2024](https://doi.org/10.5194/acp-24-5247-2024). p. 5248, pp. 5253–5254, Table 3, and Supplement, Table S3. [Return to the classic rate and the recent runs](#theory-6.3.4-p9).

<a id="kl20"></a>
[11] Alexei Korolev and Thomas Leisner (2020). “Review of experimental studies of secondary ice production.” *Atmospheric Chemistry and Physics* 20, 11767–11797. [doi:10.5194/acp-20-11767-2020](https://doi.org/10.5194/acp-20-11767-2020). p. 11780 and Table 2, p. 11781. One listed maximum, about 8,000 per milligram, may be an artifact of carbon dioxide that might have been present. [Return to earlier laboratories](#theory-6.3.4-p9).

<a id="kf15"></a>
[12] Alexei Korolev and Paul R. Field (2015). “Assessment of the performance of the inter-arrival time algorithm to identify ice shattering artifacts in cloud particle probe measurements.” *Atmospheric Measurement Techniques* 8, 761–777. [doi:10.5194/amt-8-761-2015](https://doi.org/10.5194/amt-8-761-2015). pp. 766–767. [Return to the two probes](#theory-6.3.4-p14).
