---
theorySection: true
theorySymbols:
  p: local-pressure@theory-1.4.1-p2
  z: local-height@theory-1.4.1-p2
  ρ: local-mass-density@theory-1.4.1-p2
  g: local-gravity@theory-1.4.1-p2
  Φ: local-geopotential@theory-1.4.1-p3
  Z: local-geopotential-height@theory-1.4.1-p3
  T: local-temperature@theory-1.4.1-p4
  w: local-water-mixing-ratio@theory-1.4.1-p4
  R: local-specific-gas-constant@theory-1.4.1-p4
  ε: local-gas-constant-ratio@theory-1.4.1-p4
  V: local-volume-per-dry-mass@theory-1.4.2-p2
  C: local-heat-capacity-per-dry-mass@theory-1.4.2-p2
  c: local-specific-heat-capacity@theory-1.4.2-p2
  κ: local-adiabatic-exponent@theory-1.4.2-p3
  e: local-vapor-pressure@theory-1.4.3-p1
  L: local-latent-heat@theory-1.4.3-p9
  x: local-scaled-vapor-ratio@theory-1.4.3-p16
  h: local-specific-enthalpy@theory-1.4.3-p13
  H: local-enthalpy-per-dry-mass@theory-1.4.3-p13
  B: local-buoyant-acceleration@theory-1.4.3-p25
  θ: local-potential-temperature@theory-1.4.4-p1
  Γ: local-environmental-lapse-rate@theory-1.4.4-p4
description: Follow surface air from a Miami balloon sounding up to 700 hPa, find where condensation slows its cooling, and test whether a warmer parcel is also lighter.
---

# 1.4 Hydrostatic balance and parcel thermodynamics

<a id="theory-1.4"></a>
<a id="theory-1.4-fig1"></a>
![A weather balloon and an ideal air parcel start from the same surface air at 26.7 °C. At 700 hPa, the balloon’s instrument measured 8.6 °C in the surrounding air. The parcel, calculated to expand and keep its condensed water as drops, is at 10.6 °C.](../../images/hydrostatic-balance/toc.svg)

<a id="theory-1.4-p1"></a>
On 31 May 2013 a weather balloon measured 8.6 °C about 3.2 km above Miami, at a pressure of 700 hPa (1 hPa is 100 Pa). Imagine lifting a parcel of the 26.7 °C surface air to that pressure without mixing in outside air. No heat passes in or out, so the lift is *adiabatic*. If the parcel keeps all the water that condenses, it arrives at a calculated 10.6 °C. Why does rising air cool, and why do the two temperatures differ? The balloon’s record, called a *sounding*, describes the air it passed through and leaves that air’s history unknown. Our parcel expands as the pressure falls and spends some of its internal energy pushing the surrounding air outward, so it cools. Eventually it is *saturated*, meaning that further cooling makes vapor condense. The water we followed in [§1.3](elemental-budgets.md#theory-1.3.3-p13) then releases heat, which offsets some of the cooling. Now let the condensed water fall out as it forms. The parcel arrives 0.05 °C colder, and yet it is lighter. How can the colder parcel be the lighter one?

## Knowledge graph

<a id="theory-1.4-fig2"></a>
<img src="../../images/hydrostatic-balance/graph.svg" width="510" alt="Map of why temperature alone can mislead about density in a rising parcel. Ambient pressure falls with height, so the parcel expands, and the work it does cools it. Once the parcel is saturated, condensation slows the cooling, uses up vapor and makes liquid. At fixed pressure, lower temperature, less vapor or retained liquid would each make the parcel denser on its own. A thermometer misses the last two. Below, two samples share temperature, pressure and vapor. Taking the liquid out of one makes it less dense. A separate sample of clear ambient air at that pressure has unknown temperature and vapor. Depending on both, it could be lighter than the two samples, heavier than both or between them." />

<a id="theory-1.4-p2"></a>
Start with the falling pressure. It lets the parcel expand, and the work of expanding cools it. Once the parcel is saturated, follow the three arrows from condensation. The first leads back to temperature. At a fixed pressure a lower temperature means denser air, as the map shows. Condensation slows the cooling, so it leaves the parcel warmer and lighter than it would otherwise be. The other two effects work against that. Condensation uses up vapor, whose molecules are lighter than the average for dry air. If the drops stay, they add mass to the gas while taking up almost no room. Losing vapor or keeping liquid would each make the parcel denser on its own, and a thermometer misses both. Counting arrows cannot tell us which effect wins, so we will calculate it.

<a id="theory-1.4-p3"></a>
The two samples at the bottom isolate the liquid. They share one temperature, one pressure and one amount of vapor. Take the liquid out and the density drops while the reading stays the same. Over a full ascent the temperature and vapor would shift a little too, so we have to follow each path from the start. For the surrounding air we assume there are no drops. It can differ from both samples in temperature and vapor content. It could be lighter than both samples, heavier than both or between them. What sets the pressure that the parcel and the balloon share?

<a id="theory-1.4.1"></a>
## 1.4.1 Pressure, density and geopotential

<a id="theory-1.4.1-p1"></a>
Our record comes from the NOAA radiosonde archive [[1]](#igra "Durre et al. (2016) · IGRA v2.2, station USM00072202, nominal 1 June 2013 00 UTC, released 31 May 23:01 UTC · Pressure, temperature, dew point depression and geopotential height. Supplement, §3.1.3, pp. 19–20 · How the depression is obtained."). Its surface entry gives a pressure of 1016.14 hPa, a temperature of 26.7 °C and a dew point 3.7 °C lower, or 23.0 °C. The *dew point* is the temperature at which this air would saturate if cooled at constant pressure. The archive works it out from the measured humidity, temperature and pressure. Ten balloon levels follow, up to 700 hPa, which the balloon reached 645 s after release. These values describe the surrounding air, or *environment*. Everything we say about the parcel is calculated.

<a id="theory-1.4.1-p2"></a>
The pressure falls because each layer of air has less air above it to hold up. Let $p$ be the pressure in Pa, $z$ the height in m, $\rho_\text{env}$ the density of the environment in kg m⁻³ and $g$ the acceleration of gravity in m s⁻². In a column at rest, the pressure difference across a thin layer supports the weight of that layer [[2]](#sp "Seinfeld & Pandis (2016) · §1.4.2, p. 8, Eq. 1.1 · Hydrostatic balance."), so

<a id="theory-1.4.1-eq1"></a>
[Equation 1.4.1.1](#theory-1.4.1-eq1)

$$
\frac{dp}{dz}=-\rho_\text{env}\,g.
$$

<a id="theory-1.4.1-p3"></a>
Lifting one kilogram through $dz$ against gravity takes $g\,dz$ of energy. Added up from sea level, this is the *geopotential* $\Phi$ in J kg⁻¹ [[3]](#stull "Stull (2017) · §1.5, p. 11, Eq. 1.15 and box · Geopotential as work per unit mass against gravity."). Dividing it by standard gravity, $g_0=9.80665$ m s⁻², gives the *geopotential height* $Z=\Phi/g_0$ in m [[4]](#us76 "U.S. Standard Atmosphere, 1976 · p. 8, Eqs. 13–19 · Geopotential height and its reference gravity."). The archive reports heights in this form, and we use $g_0$ for $g$ in every number below. In the standard atmosphere, geopotential and geometric height differ by about 4 m at 5 km.

<a id="theory-1.4.1-p4"></a>
To use the balance we need the density of moist air. As in [§1.1](air-composition.md#theory-1.1.2-p5), $w$ is the mass of water per mass of dry air. We now write $w_\text{vap}$ for the vapor, since liquid will need its own ratio. Temperature $T$ is in K. The gas constants per kilogram, rounded, are $R_\text{dry}=287.05$ and $R_\text{vap}=461.5$ J kg⁻¹ K⁻¹ [[3]](#stull "Stull (2017) · Appendix B, p. 880 · Gas constants of dry air and water vapor."). Their ratio is $\varepsilon=R_\text{dry}/R_\text{vap}\approx0.622$. Water molecules are lighter than the average molecule of dry air, so vapor lowers the density at a given temperature and pressure. We can account for that by pretending the air is dry and slightly warmer. Dry air at this *virtual temperature* $T_\text{vir}$ would have the same density at the same pressure [[5]](#lohmann "Lohmann & Mahrt (2026) · §3.5.4, p. 101, Eqs. 3.94–3.97 · Virtual temperature of moist air without condensate."). Adding the masses and using the gas law gives

<a id="theory-1.4.1-eq2"></a>
[Equation 1.4.1.2](#theory-1.4.1-eq2)

$$
\begin{aligned}
\rho_\text{env}&=\frac{p}{R_\text{dry}T_\text{vir}}, \\[4pt]
T_\text{vir}&=T\,\frac{1+w_\text{vap}/\varepsilon}{1+w_\text{vap}}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · From layer weights to height</summary>

<a id="theory-1.4.1-p5"></a>
Take 1 kg of dry air and $w_\text{vap}$ kg of vapor in a shared volume $V$, in m³ per kg of dry air. Their partial pressures add to $p$, so $pV=(R_\text{dry}+w_\text{vap}R_\text{vap})T$. The mass is $1+w_\text{vap}$. Divide it by $V$ and factor out $R_\text{dry}$ to get [Equation 1.4.1.2](#theory-1.4.1-eq2). Then put that density into [Equation 1.4.1.1](#theory-1.4.1-eq1), with $g\,dz=d\Phi=g_0\,dZ$.

<a id="theory-1.4.1-eq3" tabindex="-1"></a>
[Equation 1.4.1.3](#theory-1.4.1-eq3) · Thickness of the layer between pressures $p_1$ and $p_2$

$$
\begin{aligned}
g_0\,dZ&=-R_\text{dry}T_\text{vir}\,\frac{dp}{p}, \\[4pt]
Z_2-Z_1&=\frac{R_\text{dry}}{g_0}\int_{p_2}^{p_1}T_\text{vir}\,\frac{dp}{p}.
\end{aligned}
$$

<a id="theory-1.4.1-p6"></a>
Replace $T_\text{vir}$ by its mean over $\ln p$ and the integral becomes that mean times $\ln(p_1/p_2)$ [[3]](#stull "Stull (2017) · §1.8, p. 17, Eq. 1.26a · Layer thickness from mean virtual temperature.") [[9]](#wh "Wallace & Hobbs (2006) · pp. 69–70, Eqs. 3.24 and 3.28–3.29 · The layer mean weights virtual temperature by the change in log pressure."). For each of the ten Miami layers we approximate the mean by averaging the two ends. The surface to 1000 hPa layer, for example, has a mean of 302.06 K and a thickness of 141.6 m.

</details>

<a id="theory-1.4.1-p7"></a>
At Miami the density falls from 1.168 kg m⁻³ at the surface to 0.861 at 700 hPa. Adding the ten layers gives a thickness of 3,184 m, the same as the archive’s to within a metre. The match checks our arithmetic. It cannot test the balance itself, because one of the archived quantities may have been worked out from the others. Traditionally the height is worked out from pressure, temperature and humidity. In some GPS soundings the pressure is worked out from the height instead [[1]](#igra "Durre et al. (2016) · IGRA v2 Product Description Supplement, §3.1.3, pp. 19–20 · How reported heights and pressures are obtained."). The record leaves open which was done here.

<a id="theory-1.4.1-p8"></a>
The balance also says nothing about how warm the column should be. Air at any temperature can be stacked so that each layer carries the weight above it. Winds, sunlight and radiative cooling shape the temperature profile [[2]](#sp "Seinfeld & Pandis (2016) · §16.1, p. 664 · Advection, solar heating and radiative cooling as controls on the observed profile."). The parcel takes only one thing from the column. As it rises, it expands until its pressure matches that of the air around it. We therefore compare parcel and balloon at equal pressure. What does the expansion cost?

<a id="theory-1.4.2"></a>
## 1.4.2 Dry adiabatic lapse rate

<a id="theory-1.4.2-p1"></a>
In [§1.1](air-composition.md#theory-1.1.3-fig1) we specified two states of a parcel and left the path between them open. For Miami we choose the adiabatic path from the opening, with no heat passing between the parcel and its surroundings and no air mixing in. The parcel still does work, because it has to push the surrounding air aside to make room. That work draws on its internal energy, much of it the motion of its molecules, and the parcel cools.

<a id="theory-1.4.2-p2"></a>
Count everything per kilogram of dry air, since that mass stays fixed whatever the water does. Let $V$ be the parcel’s volume in m³ per kg of dry air and $C$ its heat capacity at constant pressure in J K⁻¹ per kg of dry air. A lowercase $c$ belongs to one kilogram of a single component. Vapor contributes to $C$ in proportion to its mass, so $C=c_\text{dry}+w_\text{vap}c_\text{vap}$ with $c_\text{dry}=1005$ and $c_\text{vap}=1850$ J kg⁻¹ K⁻¹, both rounded [[3]](#stull "Stull (2017) · Appendix B, p. 880 · Heat capacities of dry air at 27 °C and vapor at 0 °C."). In a small expansion the parcel does work equal to its pressure times the change in volume, and its internal energy falls by that amount. To use the pressures from the balloon, add the change in $pV$ to the change in internal energy. The expansion work cancels, leaving $V\,dp$. For a gas of fixed composition, the combined energy changes by $C\,dT$. That is why the heat capacity at constant pressure appears even as the pressure falls. The result is [[2]](#sp "Seinfeld & Pandis (2016) · §16.1, pp. 662–663, Eqs. 16.1–16.6 · First law for an adiabatic parcel in pressure form. We add vapor per mass of dry air.")

<a id="theory-1.4.2-eq1"></a>
[Equation 1.4.2.1](#theory-1.4.2-eq1)

$$
C\,dT=V\,dp.
$$

<a id="theory-1.4.2-p3"></a>
Pressure falls on the way up, so $dp$ and $dT$ are both negative. With the water still all vapor, $w_\text{vap}$ is constant and we can add up the small steps from a starting temperature $T_0$ and pressure $p_0$.

<a id="theory-1.4.2-eq2"></a>
[Equation 1.4.2.2](#theory-1.4.2-eq2) · Temperature before condensation

$$
\begin{aligned}
T&=T_0\left(\frac{p}{p_0}\right)^{\kappa}, \\[4pt]
\kappa&=\frac{R_\text{dry}+w_\text{vap}R_\text{vap}}{c_\text{dry}+w_\text{vap}c_\text{vap}}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · From expansion work to cooling per kilometre</summary>

<a id="theory-1.4.2-p4"></a>
Let $C_V$ be the heat capacity at constant volume, per kg of dry air like $C$. The parcel does work $p\,dV$, positive when it expands. With no heat supplied, its internal energy must fall by that amount. Differentiate the gas law $pV=RT$, where $R=R_\text{dry}+w_\text{vap}R_\text{vap}$ is also per kg of dry air, and use $C=C_V+R$.

<a id="theory-1.4.2-eq3" tabindex="-1"></a>
[Equation 1.4.2.3](#theory-1.4.2-eq3) · Trading volume for pressure

$$
\begin{aligned}
C_V\,dT&=-p\,dV, \\
p\,dV+V\,dp&=R\,dT, \\
(C_V+R)\,dT&=V\,dp.
\end{aligned}
$$

<a id="theory-1.4.2-p5"></a>
Replace $V$ by $RT/p$ and divide by $CT$. Then $dT/T=\kappa\,dp/p$ with $\kappa=R/C$, and integrating gives [Equation 1.4.2.2](#theory-1.4.2-eq2). Nothing here refers to height.

<a id="theory-1.4.2-p6"></a>
Height enters through the environment. Insert $dp=-\rho_\text{env}\,g\,dz$ from [Equation 1.4.1.1](#theory-1.4.1-eq1). The parcel’s mass is $1+w_\text{vap}$, so $V=(1+w_\text{vap})/\rho$ with $\rho$ its own density.

<a id="theory-1.4.2-eq4" tabindex="-1"></a>
[Equation 1.4.2.4](#theory-1.4.2-eq4) · Cooling with height before condensation

$$
\begin{aligned}
-\frac{dT}{dz}&=\frac{g\,(1+w_\text{vap})}{c_\text{dry}+w_\text{vap}c_\text{vap}}\,\frac{\rho_\text{env}}{\rho} \\[4pt]
&\rightarrow\frac{g}{c_\text{dry}}\,\frac{T}{T_\text{env}}\quad\text{(dry air)}.
\end{aligned}
$$

<a id="theory-1.4.2-p7"></a>
At equal pressure, the density ratio of dry air is the inverse ratio of temperatures, which gives the last line [[2]](#sp "Seinfeld & Pandis (2016) · §16.1, p. 665, Eq. 16.16 · Parcel cooling rate with its dependence on ambient temperature."). At the Miami launch the two densities are equal and $w_\text{vap}=0.01768$. The rate is 9.62 K km⁻¹, slightly below the dry value of 9.76.

</details>

<a id="theory-1.4.2-p8"></a>
The Miami parcel holds 17.7 g of vapor per kg of dry air. We find that amount from the dew point in the next subsection. It makes $\kappa=0.2845$, close to the 0.2856 of dry air. By 962.5 hPa the parcel has cooled from 26.7 to 22.1 °C and grown from 0.871 to 0.906 m³ per kg of dry air.

<a id="theory-1.4.2-p9"></a>
We can also quote cooling per kilometre. For dry air rising through surroundings at nearly its own temperature, combining the energy and pressure balances gives a rate of $g/c_\text{dry}$, about 9.8 K km⁻¹ [[5]](#lohmann "Lohmann & Mahrt (2026) · §4.3.1, p. 121, Eqs. 4.21–4.23 · Dry adiabatic lapse rate, distinguished from the environmental lapse rate."). This is the *dry adiabatic lapse rate*. A parcel colder than its surroundings cools a little more slowly per metre, because the denser parcel fills less volume and does less work for the same drop in pressure.

<a id="theory-1.4.2-p10"></a>
Compare that with the balloon. Between 969 and 934 hPa it recorded a fall of 2.0 °C in 323 m, an average of 6.2 K km⁻¹. That number describes how temperature varies from one layer of the environment to the next. The dry rate describes what happens to one parcel as it moves. The two need not agree. If our parcel stayed on its unsaturated path, it would reach 700 hPa at −3.5 °C, far colder than the 8.6 °C around it. Long before then, its vapor begins to condense.

<a id="theory-1.4.3"></a>
## 1.4.3 Moist ascent and latent heat

### Where can condensation begin?

<a id="theory-1.4.3-p1"></a>
Two pressures decide it. The first is the vapor’s share of the total, its partial pressure $e$. While the parcel stays unsaturated its composition is fixed, so $e$ falls in proportion to $p$. The second is the *saturation vapor pressure* $e_\text{sat}(T)$, at which vapor and a flat surface of pure liquid water are in balance. It depends on temperature and falls faster than $e$ as the parcel cools. Condensation can begin where the two meet [[2]](#sp "Seinfeld & Pandis (2016) · §16.3.2, pp. 672–673, Eqs. 16.47 and 16.55 · Vapor pressure falls with total pressure until it meets saturation."), at the pressure where

<a id="theory-1.4.3-eq1"></a>
[Equation 1.4.3.1](#theory-1.4.3-eq1)

$$
\frac{w_\text{vap}}{\varepsilon+w_\text{vap}}\,p=e_\text{sat}(T).
$$

<a id="theory-1.4.3-p2"></a>
The left side is $e$. At the launch we get it from the dew point, the temperature at which this vapor would saturate. It is $e_0=e_\text{sat}(23.0\text{ °C})=2{,}808$ Pa, well below the 3,501 Pa for saturation at the parcel’s own 26.7 °C. Rearranging the left side then gives the starting ratio $w_0=\varepsilon e_0/(p_0-e_0)$, the 17.7 g kg⁻¹ we used above. During the climb $T$ follows [Equation 1.4.2.2](#theory-1.4.2-eq2), and we search for the pressure where the two sides meet.

<details class="theory-proof">
<summary>Show full derivation · A saturation curve that matches the energy budget</summary>

<a id="theory-1.4.3-p3"></a>
Warming liquid takes more energy than warming vapor, so the heat needed to evaporate a kilogram falls as temperature rises. Call that heat $L$. With constant heat capacities it is a straight line [[6]](#ambaum "Ambaum (2020) · p. 4254, Eqs. 13–15 · Linear latent heat and the saturation pressure that follows from it. We use our own rounded constants."). The Clausius–Clapeyron relation then fixes the slope of $e_\text{sat}$. Let $T_\text{ref}=273.15$ K, where $L_\text{ref}=2.501\times10^6$ J kg⁻¹ and $e_\text{ref}=611.2$ Pa, and write $\Delta c=c_\text{liq}-c_\text{vap}$.

<a id="theory-1.4.3-eq2" tabindex="-1"></a>
[Equation 1.4.3.2](#theory-1.4.3-eq2) · Latent heat and saturation pressure from one set of constants

$$
\begin{aligned}
L&=L_\text{ref}-\Delta c\,(T-T_\text{ref}), \\[4pt]
\frac{d\ln e_\text{sat}}{dT}&=\frac{L}{R_\text{vap}T^2}, \\[4pt]
\ln\frac{e_\text{sat}}{e_\text{ref}}&=\frac{L_\text{ref}+\Delta c\,T_\text{ref}}{R_\text{vap}} \\
&\quad{}\times\left(\frac{1}{T_\text{ref}}-\frac{1}{T}\right) \\
&\quad{}-\frac{\Delta c}{R_\text{vap}}\ln\frac{T}{T_\text{ref}}.
\end{aligned}
$$

<a id="theory-1.4.3-p4"></a>
The last line is the integral of the second from $T_\text{ref}$ to $T$. We take $c_\text{liq}=4186$ J kg⁻¹ K⁻¹, so $\Delta c=2336$ and $L_\text{ref}+\Delta c\,T_\text{ref}=3{,}139{,}078.4$ J kg⁻¹. These are rounded model inputs. A standard table lists 1005 for dry air at 27 °C and, at 0 °C, 1850 for vapor, about 4218 for liquid, the same $L_\text{ref}$ and a saturation pressure of 0.611 kPa, which agrees with our $e_\text{ref}$ [[3]](#stull "Stull (2017) · Appendix B, p. 880 · Gas constants, heat capacities, latent heat and saturation pressure."). Using that liquid value would change our 700 hPa temperatures by a few thousandths of a degree.

</details>

<a id="theory-1.4.3-p5"></a>
Before running the search, predict what happens if the launch dew point is 1 °C lower. Will the parcel have to rise farther or less far? In the code, `saturation_pressure` is the last line of [Equation 1.4.3.2](#theory-1.4.3-eq2).

```python
from math import exp, log
from scipy.optimize import brentq

launch_pressure, launch_temperature = 101614.0, 299.85  # Pa, K


def saturation_pressure(temperature):  # Pa, over plane liquid water
    latent_term = 3_139_078.4 * (1 / 273.15 - 1 / temperature)
    heat_capacity_term = 2336.0 * log(temperature / 273.15)
    return 611.2 * exp((latent_term - heat_capacity_term) / 461.5)


def vapor_excess(pressure):  # Pa, zero where condensation can begin
    temperature = launch_temperature * (pressure / launch_pressure) ** exponent
    return vapor_fraction * pressure - saturation_pressure(temperature)


for dewpoint in (296.15, 295.15):  # K
    vapor_fraction = saturation_pressure(dewpoint) / launch_pressure
    vapor_ratio = 287.05 / 461.5 * vapor_fraction / (1 - vapor_fraction)  # kg/kg
    exponent = (287.05 + vapor_ratio * 461.5) / (1005 + vapor_ratio * 1850)
    onset_pressure = brentq(vapor_excess, 70_000, launch_pressure)
    cooling = (onset_pressure / launch_pressure) ** exponent
    onset_temperature = launch_temperature * cooling - 273.15  # °C
    print(f"Dew point {dewpoint - 273.15:.1f} °C: onset at "
          f"{onset_pressure / 100:.1f} hPa, {onset_temperature:.2f} °C")
```

```text
Dew point 23.0 °C: onset at 962.5 hPa, 22.11 °C
Dew point 22.0 °C: onset at 948.4 hPa, 20.87 °C
```

<a id="theory-1.4.3-p6"></a>
The drier parcel must rise farther, until the pressure is about 14 hPa lower, and it is colder when it saturates. The printed digits let you check the arithmetic. The onset itself is less certain. The archive does not identify the surface instrument, so for scale only we borrow the figures for a related radiosonde in flight, a total uncertainty of 0.5 °C and five percentage points of relative humidity [[7]](#vaisala "Vaisala (2013) · RS92-SGP datasheet B210358EN-F · Total uncertainty in sounding, k = 2. A proxy used for scale."). At this launch, five points of humidity are worth about 1 °C of dew point.

<a id="theory-1.4.3-p7"></a>
This is saturation over flat, pure water. Real droplets form on particles, whose [curvature and dissolved material](vapor-pressure.md#theory-4.1) shift the balance. [Droplet activation](kappa-kohler-activation.md) treats that step. We assume here that vapor above saturation condenses at once.

### What does condensation change?

<a id="theory-1.4.3-p8"></a>
The water budget comes first, using the method of [§1.3](elemental-budgets.md#theory-1.3.3-p12). Of the starting ratio $w_0=17.7$ g kg⁻¹, some is still vapor, some hangs in the parcel as liquid $w_\text{liq}$, and some may have left as $w_\text{out}$. The three always add up to $w_0$. Once the parcel is saturated, $w_\text{vap}$ follows from [Equation 1.4.3.1](#theory-1.4.3-eq1) at the parcel’s current temperature and pressure.

<a id="theory-1.4.3-p9"></a>
Next comes the energy. Each kilogram that condenses releases the latent heat $L$, about 2.45 million J at the onset temperature. Condensation makes $dw_\text{vap}$ negative, so the new term offsets part of the expansion cooling.

<a id="theory-1.4.3-eq3"></a>
[Equation 1.4.3.3](#theory-1.4.3-eq3) · Energy balance once vapor condenses

$$
\begin{aligned}
C\,dT+L\,dw_\text{vap}&=V\,dp, \\[4pt]
C_\text{kept}&=c_\text{dry}+w_\text{vap}c_\text{vap} \\
&\quad{}+w_\text{liq}c_\text{liq}, \\
C_\text{removed}&=c_\text{dry}+w_\text{vap}c_\text{vap}.
\end{aligned}
$$

<a id="theory-1.4.3-p10"></a>
The two heat capacities belong to two limiting assumptions. If every drop stays, the path is *reversible*, and bringing the parcel back down would evaporate the liquid again. If each drop leaves as soon as it forms, the path is *pseudoadiabatic*, because the parcel loses mass [[5]](#lohmann "Lohmann & Mahrt (2026) · §3.5.10, p. 111 · Reversible and pseudoadiabatic ascent, with the second described as more common."). The falling water carries energy out too, and a real parcel can keep some of its drops, which puts it between the two limits [[3]](#stull "Stull (2017) · §5.1.2, p. 121 · Falling water removes sensible heat. Real air parcels lie between the two extremes."). Sources differ on which limit comes closer [[8]](#peters "Peters et al. (2022) · Appendix A, p. 834 · Argues that the reversible limit is more relevant to moist convection, with a caution about simulated microphysics."), so we carry both.

<a id="theory-1.4.3-p11"></a>
Condensation shows up as a bend. Just before the onset the parcel cools by 0.087 K for each hPa of pressure drop. Just after it, the rate is 0.037. With the liquid kept, it has risen to 0.053 by 700 hPa, even though somewhat more vapor condenses per hPa there than at the onset. Why? As the parcel expands, its volume $V$ grows faster than its heat capacity $C$. At 700 hPa the ratio $V/C$ gives 0.113 K of cooling per hPa if we hold the vapor and liquid amounts fixed at their values there. Condensation offsets just over half of that cooling.

<details class="theory-proof">
<summary>Show full derivation · Both saturated paths in pressure</summary>

<a id="theory-1.4.3-p12"></a>
Enthalpy is internal energy plus $pV$. Let $U$ be the parcel’s internal energy per kg of dry air. With no heat supplied and no mass exchanged, expansion work gives $dU=-p\,dV$, as in [Equation 1.4.2.3](#theory-1.4.2-eq3). The change in $pV$ is $p\,dV+V\,dp$. Adding the two leaves $d(U+pV)=V\,dp$, so enthalpy changes by volume times the pressure change [[8]](#peters "Peters et al. (2022) · p. 823, Eq. 30, and Appendix A, p. 834, Eqs. A1–A3 · Adiabatic enthalpy balance in pressure, per total mass."). The source works per total mass. We convert to 1 kg of dry air, neglect the volume of the liquid and leave out ice.

<a id="theory-1.4.3-p13"></a>
Let $h$ be the enthalpy of one kilogram of a component and $H$ the enthalpy of the whole parcel in J per kg of dry air. Set both dry air and liquid to zero at $T_\text{ref}$. Then $h_\text{dry}=c_\text{dry}(T-T_\text{ref})$, $h_\text{liq}=c_\text{liq}(T-T_\text{ref})$ and $h_\text{vap}=L_\text{ref}+c_\text{vap}(T-T_\text{ref})$. Subtracting confirms that $L=h_\text{vap}-h_\text{liq}$ is the line in [Equation 1.4.3.2](#theory-1.4.3-eq2).

<a id="theory-1.4.3-eq4" tabindex="-1"></a>
[Equation 1.4.3.4](#theory-1.4.3-eq4) · All liquid kept, with $dw_\text{liq}=-dw_\text{vap}$

$$
\begin{aligned}
H&=h_\text{dry}+w_\text{vap}h_\text{vap}+w_\text{liq}h_\text{liq}, \\
dH&=C_\text{kept}\,dT \\
&\quad{}+(h_\text{vap}-h_\text{liq})\,dw_\text{vap} \\
&=V\,dp.
\end{aligned}
$$

<a id="theory-1.4.3-p14"></a>
If the liquid leaves, the parcel is open. The amount leaving is $dw_\text{out}=-dw_\text{vap}$, a positive number, and it carries out $h_\text{liq}$ per kilogram. That export is a loss for the parcel, so it enters with a minus sign.

<a id="theory-1.4.3-eq5" tabindex="-1"></a>
[Equation 1.4.3.5](#theory-1.4.3-eq5) · Liquid removed as it forms

$$
\begin{aligned}
H&=h_\text{dry}+w_\text{vap}h_\text{vap}, \\
dH&=V\,dp-h_\text{liq}\,dw_\text{out} \\
&=V\,dp+h_\text{liq}\,dw_\text{vap}, \\
dH&=C_\text{removed}\,dT+h_\text{vap}\,dw_\text{vap}.
\end{aligned}
$$

<a id="theory-1.4.3-p15"></a>
Equate the last two lines. The export joins $h_\text{vap}$ to make $L$, and [Equation 1.4.3.3](#theory-1.4.3-eq3) follows. A drop that leaves at the parcel’s own temperature takes energy with it but does not cool what remains. Subtracting the export again as extra cooling would count it twice. From onset to 700 hPa it amounts to 426 J per kg of dry air. That number depends on where we set liquid enthalpy to zero, and the temperature does not.

<a id="theory-1.4.3-p16"></a>
Now find $dw_\text{vap}$. From [Equation 1.4.3.1](#theory-1.4.3-eq1), $w_\text{vap}=\varepsilon e_\text{sat}/(p-e_\text{sat})$, and therefore $p/(p-e_\text{sat})=1+w_\text{vap}/\varepsilon$. Call this factor $1+x$, with $x=w_\text{vap}/\varepsilon$. Differentiate, use the Clausius–Clapeyron slope, and write $V\,dp=R_\text{dry}T(1+x)\,dp/p$.

<a id="theory-1.4.3-eq6" tabindex="-1"></a>
[Equation 1.4.3.6](#theory-1.4.3-eq6) · Saturated cooling with pressure

$$
\begin{aligned}
dw_\text{vap}&=w_\text{vap}(1+x) \\
&\quad{}\times\left(\frac{L\,dT}{R_\text{vap}T^2}-\frac{dp}{p}\right), \\[6pt]
\frac{dT}{dp}&=\frac{1+x}{p} \\
&\quad{}\times\frac{R_\text{dry}T+L\,w_\text{vap}}{C+\dfrac{L^2w_\text{vap}(1+x)}{R_\text{vap}T^2}}.
\end{aligned}
$$

<a id="theory-1.4.3-p17"></a>
Use $C_\text{kept}$ or $C_\text{removed}$ for the two paths. The block integrates each from the onset found above, written in Pa and K. It stops at 700 hPa, where both are still above freezing. To run the drier launch that we compare later, change the onset to 94,842.312 Pa and 294.023065 K. The first block prints that onset rounded, in hPa and °C.

<a id="theory-1.4.3-p34"></a>
To carry an arrival into the density calculation, copy its temperature in °C and its vapor in g per kg of dry air. If the liquid was kept, enter the condensed amount as suspended liquid. If it was removed, enter zero, because the condensed water has left the parcel. The [layer lift in §1.4.4](#theory-1.4.4-p8) follows the same steps. Run the first block with the lower level’s pressure, temperature and dew point in Pa and K. Use its unrounded onset pressure and add 273.15 to its onset temperature in °C. Replace 70,000 Pa with the upper level’s pressure in all three blocks. In the last block, replace the parcel rows with the two new arrivals. Replace the observed air row too, using 20.3 °C and the 15.173 g of vapor per kg of dry air calculated from the upper level’s dew point. Keep the surrounding air free of liquid.

```python
from math import exp, log
from scipy.integrate import solve_ivp

gas_dry, gas_vapor = 287.05, 461.5  # J/(kg K)
heat_dry, heat_vapor, heat_liquid = 1005.0, 1850.0, 4186.0  # J/(kg K)
ratio = gas_dry / gas_vapor


def latent_heat(temperature):  # J/kg
    return 2_501_000 + (heat_vapor - heat_liquid) * (temperature - 273.15)


def saturated_vapor(temperature, pressure):  # kg/kg dry air
    latent_term = 3_139_078.4 * (1 / 273.15 - 1 / temperature)
    heat_capacity_term = 2336.0 * log(temperature / 273.15)
    vapor_pressure = 611.2 * exp((latent_term - heat_capacity_term) / 461.5)
    return ratio * vapor_pressure / (pressure - vapor_pressure)


def temperature_slope(pressure, state, total_water, keep_liquid):  # K/Pa
    temperature = state[0]
    vapor = saturated_vapor(temperature, pressure)
    liquid = total_water - vapor if keep_liquid else 0.0
    heat_capacity = heat_dry + vapor * heat_vapor + liquid * heat_liquid
    latent = latent_heat(temperature)
    gas = 1 + vapor / ratio
    condensing = latent**2 * vapor * gas / (gas_vapor * temperature**2)
    return [
        gas * (gas_dry * temperature + latent * vapor)
        / (pressure * (heat_capacity + condensing))
    ]


onset_pressure, onset_temperature = 96_245.383, 295.255345  # Pa, K
total_water = saturated_vapor(onset_temperature, onset_pressure)
for keep_liquid in (True, False):
    path = solve_ivp(
        temperature_slope, (onset_pressure, 70_000.0), [onset_temperature],
        args=(total_water, keep_liquid), rtol=1e-9, atol=1e-9,
    )
    if not path.success:
        raise RuntimeError(path.message)
    temperature = path.y[0, -1]
    vapor = saturated_vapor(temperature, 70_000.0)
    print(f"Liquid kept: {keep_liquid!s:5}  {temperature - 273.15:.3f} °C  "
          f"vapor {vapor * 1000:.3f}  "
          f"condensed {(total_water - vapor) * 1000:.3f} g/kg")
```

```text
Liquid kept: True   10.594 °C  vapor 11.561  condensed 6.114 g/kg
Liquid kept: False  10.543 °C  vapor 11.522  condensed 6.154 g/kg
```

<a id="theory-1.4.3-p18"></a>
We checked these paths with a separate calculation that conserves entropy when the liquid stays and tracks the entropy lost when it leaves. Starting from unrounded values and using tighter solver tolerances than the block above, the two methods agree to better than 10⁻⁷ K at every reported level. The two methods share their constants and assumptions, so the agreement tests only the mathematics.

</details>

### Parcel and balloon on one pressure axis

<a id="theory-1.4.3-p19"></a>
Now put the measured and calculated temperatures together. Find the bend, then follow the solid and dashed lines to 700 hPa.

<a id="theory-1.4.3-fig1"></a>
<img src="../../images/hydrostatic-balance/plot.svg" width="415" alt="Temperature in degrees Celsius against pressure, with pressure falling from 1016 hectopascals near the bottom to 700 near the top. Eleven unconnected circles show observed air cooling from 26.7 to 8.6 degrees. A solid line for a parcel calculated from the same surface values reaches saturation at 962 hectopascals and 22.1 degrees. There it bends and cools more slowly, to 10.6 degrees at 700 with liquid kept or 10.5 with it removed. A dashed line shows a hypothetical parcel with condensation turned off. It continues to minus 3.5 degrees. A bracket marks the 14.1 degree difference at 700 hectopascals." />

[**Figure 1.4.3.1.**](#theory-1.4.3-fig1) Circles are archived observations at Miami, a surface reading and ten levels from the balloon released at 23:01 UTC on 31 May 2013. Lines are calculated from the surface reading. The solid line keeps all liquid. Removing the liquid would shift it by less than its own width. The largest difference, at 700 hPa, is about 0.05 °C. The dashed line keeps all water as vapor past saturation and is there for comparison only.

<a id="theory-1.4.3-p20"></a>
With condensation and its liquid kept, the parcel arrives at 10.6 °C. Without condensation, the calculation gives −3.5 °C. A quick estimate explains the gap of 14.1 °C. About 6.1 g of water condenses per kg of dry air. Multiply by 2.46 million J kg⁻¹, divide by a heat capacity near 1,040 J kg⁻¹ K⁻¹, and the heat released is worth about 14 °C.

<a id="theory-1.4.3-p21"></a>
Why, then, did the balloon report 8.6 °C? It measured the environment, and that air need not have risen from the surface as one sealed parcel. A balloon also moves with the wind, and this one climbed for almost 11 minutes, so its readings can come from a slanted path through changing air. The 2.0 °C between parcel and balloon is a contrast between two bodies of air. Both numbers can be right.

### Which parcel is denser?

<a id="theory-1.4.3-p32"></a>
Condensation warms the parcel and also loads it with liquid. Warming wins easily here. With condensation turned off, the parcel would reach 700 hPa with a density of 0.895 kg m⁻³. With condensation on and every drop kept, it is 0.859. The closer contest is between two parcels that both condensed some of their vapor.

<a id="theory-1.4.3-p22"></a>
The one that kept its liquid reaches 700 hPa at 10.59 °C and the one that lost it at 10.54 °C. The retained water cools along with the air and gives up its heat, which leaves the first parcel slightly warmer. We would expect the warmer one to be lighter. It also carries 6.1 g of liquid per kg of dry air.

<a id="theory-1.4.3-p23"></a>
Extend the virtual temperature to include that mass. The *density temperature* $T_\rho$ is the temperature at which dry air would have the parcel’s total density at the same pressure [[8]](#peters "Peters et al. (2022) · Appendix B, p. 834, Eqs. B3–B4 · Density temperature with condensate, per total mass.").

<a id="theory-1.4.3-eq7"></a>
[Equation 1.4.3.7](#theory-1.4.3-eq7) · A higher density temperature means lighter air

$$
\begin{aligned}
\rho&=\frac{p}{R_\text{dry}T_\rho}, \\[4pt]
T_\rho&=T\,\frac{1+w_\text{vap}/\varepsilon}{1+w_\text{vap}+w_\text{liq}}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · From added mass to buoyancy</summary>

<a id="theory-1.4.3-p24"></a>
The gas still fills $V=R_\text{dry}(1+w_\text{vap}/\varepsilon)T/p$. The mass in that volume is now $1+w_\text{vap}+w_\text{liq}$. Divide mass by volume to get [Equation 1.4.3.7](#theory-1.4.3-eq7). With no liquid it reduces to the virtual temperature.

<a id="theory-1.4.3-p25"></a>
A parcel surrounded by air of density $\rho_\text{env}$ at the same pressure feels a net upward acceleration $B$ in m s⁻², before drag or any other force. Substitute the density temperatures [[8]](#peters "Peters et al. (2022) · Appendix B, p. 834, Eq. B6 · Buoyancy from density temperatures at equal pressure.").

<a id="theory-1.4.3-eq8" tabindex="-1"></a>
[Equation 1.4.3.8](#theory-1.4.3-eq8) · Buoyant acceleration

$$
\begin{aligned}
B&=g\,\frac{\rho_\text{env}-\rho}{\rho} \\[4pt]
&=g\,\frac{T_\rho-T_{\rho,\text{env}}}{T_{\rho,\text{env}}}.
\end{aligned}
$$

<a id="theory-1.4.3-p26"></a>
For the two Miami parcels at 700 hPa this gives +0.025 m s⁻² with the liquid kept and +0.083 with it removed.

</details>

<a id="theory-1.4.3-p27"></a>
The next block finds the densities by adding up masses. Particula’s `get_concentration_from_pressure` supplies the dry air, as it did for ozone in [§1.1.3](air-composition.md#theory-1.1.3-p18). We supply the temperatures and water contents. For the observed air, the dew point of 6.9 °C at 700 hPa gives the vapor ratio in the same way as at the launch. Radiosondes do not usually measure liquid [[3]](#stull "Stull (2017) · §5.6.1, p. 135 · Liquid and ice are not usually measured by radiosondes."), so we assume this air has none. The first two parcels come from the ascent above.

<a id="theory-1.4.3-p28"></a>
The last two rows repeat that ascent from a launch dew point of 22 °C, with the observed air unchanged. The [ascent derivation](#theory-1.4.3-p17) gives the inputs and says what to copy. The drier parcel arrives about 0.9 °C colder than before, yet it is still 1.1 °C warmer than the air around it. Near these temperatures, [Equation 1.4.3.7](#theory-1.4.3-eq7) lets us trade grams for degrees. Hold the other properties fixed and change one water amount at a time. Each extra gram of vapor per kg of dry air raises the density temperature by about 0.17 K, and each gram of liquid lowers it by about 0.28 K. The first lines of the code list the temperatures and water amounts. Before reading the output, predict which rows will be lighter than the observed air.

```python
import particula as par

pressure = 70_000.0  # Pa
dry_molar_mass, water_molar_mass = 0.0289652, 0.0180162  # kg/mol

# Temperature (°C), then vapor and suspended liquid (g per kg dry air)
states = {
    "observed air": (8.600, 8.968, 0.0),
    "23 °C, liquid kept": (10.594, 11.561, 6.114),
    "23 °C, liquid removed": (10.543, 11.522, 0.0),
    "22 °C, liquid kept": (9.721, 10.894, 5.712),
    "22 °C, liquid removed": (9.674, 10.859, 0.0),
}
for name, (celsius, vapor_ratio, liquid_ratio) in states.items():
    temperature = celsius + 273.15  # K
    vapor_moles = vapor_ratio / 1000 / water_molar_mass  # per kg dry air
    vapor_pressure = pressure * vapor_moles / (
        vapor_moles + 1 / dry_molar_mass
    )
    dry_density = par.gas.get_concentration_from_pressure(
        pressure - vapor_pressure, dry_molar_mass, temperature
    )  # kg dry air per m³
    density = dry_density * (1 + (vapor_ratio + liquid_ratio) / 1000)
    density_temperature = pressure / (287.05 * density)  # K
    print(f"{name:22} {density:.4f} kg/m³  {density_temperature:.2f} K")
```

```text
observed air           0.8609 kg/m³  283.27 K
23 °C, liquid kept     0.8587 kg/m³  284.00 K
23 °C, liquid removed  0.8537 kg/m³  285.66 K
22 °C, liquid kept     0.8613 kg/m³  283.12 K
22 °C, liquid removed  0.8566 kg/m³  284.67 K
```

<a id="theory-1.4.3-p29"></a>
Start with the two 23 °C launches. The parcel that kept its liquid is 0.05 °C warmer and denser, 0.8587 against 0.8537 kg m⁻³. Their density temperatures differ by 1.7 K, more than thirty times the difference on a thermometer. Both are lighter than the observed air. Subtract the surroundings’ density temperature from the parcel’s to get the margin we use here. The margin is +0.7 K with the liquid and +2.4 K without it. The liquid load outweighs the small temperature advantage at 700 hPa. That advantage grew between saturation and 700 hPa, so check the ranking again before applying it at another level.

<a id="theory-1.4.3-p30"></a>
Now lower the launch dew point by 1 °C. In this calculation, the parcel that keeps its liquid becomes slightly *denser* than its surroundings, even though it is 1.1 °C warmer. Its density temperature falls 0.15 K short of theirs. It carries less liquid than the 23 °C parcel did, but it is also 0.9 °C colder, so it has less warmth to offset the load. Without its liquid it is still lighter, with 1.4 K to spare. At 700 hPa and with exactly these inputs, the direction of the push depends on whether the liquid stayed. A thermometer in the parcel would read almost the same either way.

<a id="theory-1.4.3-p31"></a>
That reversal is fragile. The 22 °C launch is our own changed case and was never observed. Suppose the air at 700 hPa were 0.5 °C cooler, with the same dew point. The loaded parcel would then be lighter, with a density temperature 0.35 K above that of its surroundings. This is a hypothetical change, the size of the instrument uncertainty we [borrowed for scale](#theory-1.4.3-p6), and we know of no such error in the reading. The launch matters as much. With the observed air unchanged, the loaded parcel would match its surroundings at a launch dew point of about 22.2 °C. That is only 0.8 °C below the recorded value, and at the surface five percentage points of relative humidity correspond to about 1 °C in dew point.

<a id="theory-1.4.3-p33"></a>
Now change the starting level. Start instead from the balloon’s first reading aloft, 24.9 °C with a dew point of 22.3 °C at 1000 hPa. The loaded parcel’s margin shrinks from the 0.7 K of the observed surface launch to 0.15 K. Without the liquid, 1.8 K remains. The choice matters because the lowest 142 m cools at 12.7 K km⁻¹, a figure that joins a ground reading to one from the balloon. We now have three launches, from the surface with dew points of 23 and 22 °C and from 1000 hPa. In all three, the parcel that lost its liquid is lighter than the assumed clear air at 700 hPa. The parcel that kept it is lighter in two and denser in one, each time by less than 1 K. Whether a loaded parcel over Miami would have been lighter than its surroundings is too close to call.

<a id="theory-1.4.4"></a>
## 1.4.4 Potential temperature and stability

<a id="theory-1.4.4-p1"></a>
So far we compared densities at one level. A related question is what happens when air is nudged up or down from where it sits. Temperature is awkward for this because it changes with every move. Remove that effect by asking how warm the air would be if we brought it, dry and without heating, to a common pressure. This is its *potential temperature* $\theta$ in K [[3]](#stull "Stull (2017) · §3.4.4, p. 61, Eq. 3.12 · Potential temperature with a 100 kPa reference."). We use $p_\text{ref}=1000$ hPa.

<a id="theory-1.4.4-eq1"></a>
[Equation 1.4.4.1](#theory-1.4.4-eq1) · Potential temperature

$$
\theta=T\left(\frac{p_\text{ref}}{p}\right)^{R_\text{dry}/c_\text{dry}}.
$$

<a id="theory-1.4.4-p2"></a>
For dry air $\theta$ stays constant on the adiabatic path. The Miami parcel carries vapor, so its $\theta$ drifts, but only by 0.02 K from 298.5 K before the onset. At the bend in the figure it starts to climb much faster. Latent heat brings it to 314.2 K at 700 hPa with the liquid kept. The observed air also has a higher $\theta$ aloft, 312.0 K at 700 hPa.

<a id="theory-1.4.4-p3"></a>
Now nudge a parcel of dry air upward. It keeps its $\theta$. If the air above has a larger one, the parcel arrives colder than its surroundings and sinks back. The layer is *stable*. If $\theta$ is the same at both heights, the parcel feels no push. If $\theta$ falls with height, the parcel arrives warmer and is pushed farther, and the layer is *unstable* [[2]](#sp "Seinfeld & Pandis (2016) · §16.2, p. 667, Eqs. 16.29–16.33 · Stable, neutral and unstable gradients of potential temperature.").

<a id="theory-1.4.4-p4"></a>
Let $\Gamma_\text{env}=-dT_\text{env}/dz$ be the rate at which the environment cools with height. In dry air the same test can be written with either quantity.

<a id="theory-1.4.4-eq2"></a>
[Equation 1.4.4.2](#theory-1.4.4-eq2) · Stable when positive, for small displacements of dry air

$$
\frac{1}{\theta_\text{env}}\frac{d\theta_\text{env}}{dz}
=\frac{1}{T_\text{env}}\left(\frac{g}{c_\text{dry}}-\Gamma_\text{env}\right).
$$

<details class="theory-proof">
<summary>Show full derivation · Two forms of the dry stability test</summary>

<a id="theory-1.4.4-p5"></a>
Take the logarithm of [Equation 1.4.4.1](#theory-1.4.4-eq1) for the environment and differentiate with height. Replace the pressure gradient using hydrostatic balance and the dry gas law, $dp/dz=-pg/(R_\text{dry}T_\text{env})$.

<a id="theory-1.4.4-eq3" tabindex="-1"></a>
[Equation 1.4.4.3](#theory-1.4.4-eq3) · From potential temperature to lapse rate

$$
\begin{aligned}
\frac{d\ln\theta_\text{env}}{dz}&=\frac{d\ln T_\text{env}}{dz}-\frac{R_\text{dry}}{c_\text{dry}}\,\frac{d\ln p}{dz} \\[4pt]
&=-\frac{\Gamma_\text{env}}{T_\text{env}}+\frac{g}{c_\text{dry}T_\text{env}}.
\end{aligned}
$$

<a id="theory-1.4.4-p6"></a>
Collect $1/T_\text{env}$ to recover [Equation 1.4.4.2](#theory-1.4.4-eq2). The dry gas law and the dry exponent both entered here, so the result holds exactly for dry air.

</details>

<a id="theory-1.4.4-p14"></a>
Moist air needs a correction, because vapor changes the density. While the air stays unsaturated, put $T_\text{vir}$ in place of $T$ in [Equation 1.4.4.1](#theory-1.4.4-eq1) and test the gradient of the result, the *virtual potential temperature* [[3]](#stull "Stull (2017) · §3.4.4, p. 61, Eq. 3.13 · Virtual potential temperature, in a linear approximation."). Keeping the dry exponent is a small approximation. It makes a layer look slightly too stable, which matters when the layer is almost neutral.

### Can a stable layer hold a buoyant parcel?

<a id="theory-1.4.4-p7"></a>
Try the test on one Miami layer. At its bottom, 969.16 hPa, the balloon recorded 22.3 °C with a dew point of 21.7 °C. At its top, 933.86 hPa, it recorded 20.3 °C with a dew point of 19.2 °C. The average cooling of 6.2 K km⁻¹ is well below 9.8, and the virtual potential temperature rises by 0.8 K from bottom to top. The average gradient suggests stability for small unsaturated displacements. Two readings 323 m apart cannot show what happens within the layer, so assume that temperature and vapor change evenly between them. A small unsaturated nudge then meets a push back.

<a id="theory-1.4.4-p8"></a>
Now lift air from the bottom of that layer all the way to the top. This is a new parcel, separate from the surface launch, and we can follow it with the [same code](#theory-1.4.3-p34). It is already humid, so it saturates at 960.6 hPa and cools slowly from there. If the parcel keeps its liquid, its density temperature at the top is 0.3 K *above* that of the surrounding air. If each drop falls out, the difference is 0.5 K. With condensation turned off, [Equation 1.4.2.2](#theory-1.4.2-eq2) would leave it 0.8 K below. The layer resists a small push and yet leaves the same air buoyant after a longer one. Something else has to do the lifting first.

<a id="theory-1.4.4-p9"></a>
A layer whose cooling rate lies between the saturated and dry rates is called *conditionally unstable* [[2]](#sp "Seinfeld & Pandis (2016) · §16.3.5, p. 679 · Conditional instability between the saturated and dry adiabatic rates."). Where the new parcel saturates, we calculate a rate of about 4.1 K km⁻¹, so the layer’s average of 6.2 falls in between. The name describes the layer. Whether anything lifts the air is a separate question.

### What the comparison leaves out

<a id="theory-1.4.4-p10"></a>
We exclude mixing. A real parcel can draw in outside air. If that air is cooler and drier, mixing cools the parcel faster and brings it closer to its environment [[5]](#lohmann "Lohmann & Mahrt (2026) · §5.2.6, p. 160, Eq. 5.26 · Added cooling of a cloudy parcel by entrainment."). We also left out ice, drag and heating by radiation, and we assumed that the air around the parcel contains no cloud. Our calculation says what would happen to a parcel that was lifted. One sounding with no measurement of liquid cannot show that this one rose or that a cloud formed.

<a id="theory-1.4.4-p11"></a>
When droplets take time to grow, vapor can run above saturation before it condenses. The [parcel guide](../../guide/processes/parcels.md) follows that growth on real particle sizes. Its built-in ascent [uses a constant latent heat and the heat capacity of dry air](parcel-dynamics.md#cooling-and-droplet-growth). Its temperatures can therefore differ from ours for reasons that have nothing to do with how fast droplets grow. When margins are this small, use one set of assumptions throughout a comparison.

<a id="theory-1.4.4-p12"></a>
We asked why rising air cools and why a balloon can disagree with it. A parcel cools because it expands and pays for the work itself. Once saturated it cools more slowly, because condensing vapor releases heat. The balloon reads the surrounding column, which other processes shape. And in our calculation at 700 hPa, the parcel that lost its liquid, though 0.05 °C colder, is the lighter one. It kept its remaining vapor and shed the weight of the drops. Start with a dew point one degree lower, and with these exact inputs a parcel that keeps its drops becomes denser than the air around it. That result rests on 0.15 K. Surrounding air half a degree cooler would reverse it.

> Compare parcel and surroundings at the same pressure. Then weigh the vapor and the liquid as well as reading the thermometer.

<a id="theory-1.4.4-p13"></a>
We borrowed the temperature of the surrounding column from a balloon and never explained it. Between 1000 and 700 hPa the Miami air cools at every step, at rates from 3.7 to 9.5 K km⁻¹. What gives the column its shape above and below these levels, and how do the ocean, land and ice below it take part? The next section, [§1.5](atmospheric-structure.md), takes up the structure of the atmosphere.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="igra"></a>
[1] Imke Durre, Xungang Yin, Russell S. Vose, Scott Applequist, Jeff Arnfield, Bryant Korzeniewski and Bruce Hundermark (2016). *Integrated Global Radiosonde Archive (IGRA), Version 2*. NOAA National Centers for Environmental Information. [doi:10.7289/V5X63K0Q](https://doi.org/10.7289/V5X63K0Q). Version 2.2, station USM00072202, nominal 1 June 2013 00 UTC, accessed 22 December 2026. [Station file](https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/USM00072202-data.txt.zip) and [Product Description Supplement](https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-product-description-supplement.pdf), §3.1.3, pp. 19–20. Dew points are the reported temperature minus the reported depression. Return to [the record](#theory-1.4.1-p1) or [the heights](#theory-1.4.1-p7).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §1.4.2, p. 8, Eq. 1.1, §16.1, pp. 662–665, Eqs. 16.1–16.6 and 16.16, §16.2, p. 667, Eqs. 16.29–16.33, and §16.3, pp. 672–673, Eqs. 16.47 and 16.55, and p. 679. On p. 662 the text gives the work done on the parcel without its minus sign. Eqs. 16.2 and 16.3 have the correct sign. Return to [hydrostatic balance](#theory-1.4.1-p2), [the environment’s temperature](#theory-1.4.1-p8), [the first law](#theory-1.4.2-p2), [cooling with height](#theory-1.4.2-p7), [the onset](#theory-1.4.3-p1), [the stability test](#theory-1.4.4-p3) or [conditional instability](#theory-1.4.4-p9).

<a id="stull"></a>
[3] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. §1.5, p. 11, Eq. 1.15, §1.8, p. 17, Eq. 1.26a, §3.4.4, p. 61, Eqs. 3.12–3.13, §5.1.2, p. 121, §5.6.1, p. 135, and Appendix B, p. 880. Return to [geopotential](#theory-1.4.1-p3), [the gas constants](#theory-1.4.1-p4), [layer thickness](#theory-1.4.1-p6), [the heat capacities](#theory-1.4.2-p2), [the reference values](#theory-1.4.3-p4), [the two limits](#theory-1.4.3-p10), [unmeasured liquid](#theory-1.4.3-p27), [potential temperature](#theory-1.4.4-p1) or [the vapor correction](#theory-1.4.4-p14).

<a id="us76"></a>
[4] NOAA, NASA and U.S. Air Force (1976). [*U.S. Standard Atmosphere, 1976*](https://ntrs.nasa.gov/citations/19770009539). p. 8, Eqs. 13–19. [Return to geopotential height](#theory-1.4.1-p3).

<a id="lohmann"></a>
[5] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §3.5.4, p. 101, Eqs. 3.94–3.97, §3.5.10, p. 111, §4.3.1, p. 121, Eqs. 4.21–4.23, and §5.2.6, p. 160, Eq. 5.26. Return to [virtual temperature](#theory-1.4.1-p4), [the dry rate](#theory-1.4.2-p9), [the two limits](#theory-1.4.3-p10) or [mixing](#theory-1.4.4-p10).

<a id="ambaum"></a>
[6] Maarten H. P. Ambaum (2020). “Accurate, simple equation for saturated vapour pressure over water and ice.” *Quarterly Journal of the Royal Meteorological Society* 146, 4252–4258. [doi:10.1002/qj.3899](https://doi.org/10.1002/qj.3899), with an [open copy](https://centaur.reading.ac.uk/93718/9/qj.3899.pdf). p. 4254, Eqs. 13–15. The accuracy reported there applies to its own constants. [Return to the saturation curve](#theory-1.4.3-p3).

<a id="vaisala"></a>
[7] Vaisala (2013). [*Vaisala Radiosonde RS92-SGP*](https://www.bodc.ac.uk/data/documents/nodb/pdf/RS92SGP-Datasheet-B210358EN-F-LOW.pdf), datasheet B210358EN-F. Its limits assume a ground check that we could not confirm for this flight. The [IGRA instrument history](https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/wmo-sonde-history.txt) and a [National Weather Service notice](https://www.weather.gov/media/notification/tins/tin13-06vaisala_rs92.pdf) indicate a related model, the RS92-NGP, at Miami from April 2013. [Return to the uncertainty](#theory-1.4.3-p6).

<a id="peters"></a>
[8] John M. Peters, Jake P. Mulholland and Daniel R. Chavas (2022). “Generalized Lapse Rate Formulas for Use in Entraining CAPE Calculations.” *Journal of the Atmospheric Sciences* 79, 815–836. [doi:10.1175/JAS-D-21-0118.1](https://doi.org/10.1175/JAS-D-21-0118.1), with an [open copy](https://par.nsf.gov/servlets/purl/10384939). p. 823, Eq. 30, and Appendices A and B, p. 834, Eqs. A1–A3, B3–B4 and B6. The dry-mass forms here are our own conversion. Return to [the two limits](#theory-1.4.3-p10), [the enthalpy balance](#theory-1.4.3-p12), [density temperature](#theory-1.4.3-p23) or [buoyancy](#theory-1.4.3-p25).

<a id="wh"></a>
[9] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 69–70, Eqs. 3.24 and 3.28–3.29. Return to [the layer mean](#theory-1.4.1-p6).
