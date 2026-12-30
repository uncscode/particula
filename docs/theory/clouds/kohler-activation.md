---
theorySection: true
theorySymbols:
  S: local-saturation-ratio@theory-6.1.1-p1
  s: local-supersaturation@theory-6.1.1-p1
  a: local-water-activity@theory-6.1.1-p2
  κ: local-hygroscopicity-parameter@theory-6.1.1-p2
  V: local-volume@theory-6.1.1-p2
  r: radius@theory-6.1.1-p3
  x: local-dry-to-wet-volume-ratio@theory-6.1.1-p8
  u: local-wet-to-dry-size-ratio@theory-6.1.2-p7
  w: local-updraft-speed@theory-6.1.3-p2
  q: local-water-mixing-ratio@theory-6.1.3-p2
  t: local-time@theory-6.1.3-p2
  Q: local-budget-coefficient@theory-6.1.3-p2
  T: local-temperature@theory-6.1.1-p4
  σ: local-surface-tension@theory-6.1.1-p4
  M: local-water-molar-mass@theory-6.1.1-p4
  L: local-latent-heat@theory-6.1.3-p4
  c: local-heat-capacity@theory-6.1.3-p4
  R: local-gas-constant@theory-6.1.1-p4
  ε: local-gas-constant-ratio@theory-6.1.3-p4
  g: local-gravitational-acceleration@theory-6.1.3-p4
  p: local-pressure@theory-6.1.3-p4
  G: local-growth-coefficient@theory-6.1.3-p7
  m: local-drop-mass@theory-6.1.3-p9
  D: local-vapor-diffusivity@theory-6.1.3-p9
  K: local-thermal-conductivity@theory-6.1.3-p9
  ρ: local-density@theory-6.1.1-p4
  π: local-circle-constant@theory-6.1.3-p9
  i: bin-index@theory-6.1.3-p12
  n: local-class-count-per-dry-air-mass@theory-6.1.3-p12
  N: local-drop-count-per-dry-air-mass@theory-6.1.3-p14
  f: local-warm-air-fraction@theory-6.1.4-p2
  l: local-weighted-transport-length@theory-6.1.3-p42
  e: local-vapor-pressure@theory-6.1.3-p1
  α: local-sticking-probability@theory-6.1.3-p42
description: Find out why one salt particle becomes a cloud droplet while a smaller one stays haze, then predict how updraft and neighboring particles change the outcome.
---

# 6.1 Köhler theory and cloud activation

<a id="theory-6.1"></a>
<a id="theory-6.1-fig1"></a>
![Two hills stand under one dashed line, the same air at 0.30 percent supersaturation. The left hill, for a particle of 20 nm dry radius, rises to 0.59 percent, above the line. A small haze drop stops on its near slope at the line. The right hill, for a particle of 50 nm dry radius, rises to only 0.15 percent, below the line. One growing drop is drawn three times along the line above that hill, each time larger, ending as a cloud droplet. Height shows supersaturation, on one scale for both hills. Wet radius increases to the right, on a separate scale for each hill. Drop sizes are schematic.](../../images/kohler-activation/toc.svg)

<a id="theory-6.1-p1"></a>
Hold air at 25 °C with 0.30% more water vapor than flat, pure water needs for balance, an excess called its *supersaturation*. An ammonium sulfate particle of 50 nm dry radius *activates* there and becomes a cloud droplet, while one of 20 nm stays *haze*, a small salty drop in balance. As a particle takes up water, its curved surface raises the supersaturation that would balance it, and its dissolved salt lowers it. At any size the drop grows if the air exceeds this balance value and shrinks if the air falls short. The highest balance value along the way is the particle’s *peak*, 0.150% for the larger particle and 0.593% for the smaller. In a cloud, rising air produces supersaturation and all the growing drops use it up. In our model of a rising parcel of air, an updraft of 0.05 m s⁻¹ brings the air to only 0.055%, and the 50 nm particle stays haze. At 1 m s⁻¹ the air reaches 0.208%, and the same particle activates. A particle activates when the supersaturation of the air exceeds its peak for long enough to carry it past the peak and keep it growing.

## Knowledge graph

<a id="theory-6.1-fig2"></a>
<img src="../../images/kohler-activation/graph.svg" width="360" alt="Concept map of when a particle activates into a cloud droplet. Two groups of ideas meet in one central comparison. The first group, one particle, sets a peak that the air must exceed. A curved surface raises the peak, and its effect fades slowly as the drop grows. Dissolved salt, set by the dry size and type of the particle, lowers the peak, and its effect fades fast as the drop grows. The second group, the shared air, sets the supersaturation available. A box titled Making supersaturation shows two separate routes, cooling in an updraft and mixing warm and cold air, and its arrow supersaturates the air. In the center, a particle activates and keeps growing if the air stays above its peak for how long?. Height shows supersaturation, on one scale for the peaks and the air. On the left, two filled humps show the two particles, each on its own wet radius scale and fading out to the right. They sit under the heading in air held at 0.30 %, and a dashed line across both humps marks that air. The brown hump, for the particle of 20 nanometer dry radius, has a peak of 0.593 percent, above the line, and this particle stays haze. The teal hump, for the particle of 50 nanometer dry radius, has a peak of 0.150 percent, below the line, and this particle activates. To the right of a thin vertical divider, a separate tinted panel is headed in a cloud the supersaturation rises, then falls. Its two blue curves show the air's supersaturation rising and then falling with time in two updrafts with the same particles, not two more particles. A fine dotted line marks the 50 nanometer particle's peak in this cooler air, 0.157 percent. The thin dashed curve is for a weak updraft of 0.05 meters per second. Its highest value, 0.055 percent, stays far below that peak, and the particle stays haze. The solid curve is for a stronger updraft of 1 meter per second. Its highest value, 0.208 percent, exceeds that peak, and the particle activates. A barred interval on the solid curve, labeled time above, shows how long that air stays above the peak. A loop on the air side joins the comparison to a box of growing drops. Activation adds growing drops. Growing drops use vapor from one shared supply, which lowers the air's supersaturation for all drops. No arrow joins the growing drops to the dissolved salt or to a particle's peak. In a changed case, halving the particles leaves fewer drops using vapor. In the updraft of 1 meter per second, a dotted curve for 500 particles per cubic centimeter, half as many, rises to 0.273 percent, above the solid curve for 1000 at 0.208 percent. The higher maximum puts more particles within reach as a fraction, 97 percent instead of 93 percent, but fewer per cubic centimeter, 486 instead of 927. The highest values of these curves are drawn at their true relative heights, and their shapes against time are schematic.">

<a id="theory-6.1-p2"></a>
The center compares each particle’s peak with the air, held at 0.30% on the left and rising then falling in a cloud on the right. The bar on the rising and falling curve marks the time above the particle’s peak. The [two trajectories](#theory-6.1.3-fig2) show what happens after that interval. Cooling or mixing can supersaturate the air, and growing drops use vapor from one shared supply. That lowers the supersaturation for every particle but leaves the peaks alone. [Section 6.1.3](#theory-6.1.3) calculates these cases.

<a id="theory-6.1.1"></a>
## 6.1.1 Water activity and curvature

<a id="theory-6.1.1-p1"></a>
Why does the balance of a salty drop have a highest point? [Section 4.1](../thermodynamics/vapor-pressure.md#theory-4.1.3-p20) held the water activity fixed. A real particle holds a fixed amount of salt, so its activity changes with every molecule of water it gains. As before, the saturation ratio $S$ is the vapor pressure divided by that over flat, pure water, and the *supersaturation* is $s=S-1$. The held air has $S=1.0030$, or $s=0.30\%$.

<a id="theory-6.1.1-p2"></a>
Hygroscopicity is a particle’s tendency to take up water from the air. Let $V_\text{s}$ be the volume of the dry salt and $V_\text{w}$ the volume of water around it. Petters and Kreidenweis relate these volumes to water activity $a$ through the dimensionless *hygroscopicity parameter* $\kappa$ [[1]](#pk "Petters & Kreidenweis (2007) · p. 1962, Eq. 2 · Definition of κ through water activity and the volumes of dry solute and water."). It has no connection with the exponent $\kappa$ in [§1.4](../thermodynamics/hydrostatic-balance.md#theory-1.4.2-p3).

<a id="theory-6.1.1-eq1"></a>
[Equation 6.1.1.1](#theory-6.1.1-eq1)

$$
\frac1a=1+\kappa\frac{V_\text{s}}{V_\text{w}} .
$$

<a id="theory-6.1.1-p12"></a>
As the drop takes up water, the solution becomes more dilute. In a nonideal solution, $\kappa$ can change with dilution. For example, Gorkowski and colleagues used the Binary Activity Thermodynamics (BAT) model to show how $\kappa$ varies with water activity even when the amount of organic material stays fixed [[2]](#bat "Gorkowski et al. (2019) · §5.3, Fig. 9b · Growth-derived κ as a function of water activity, with activation values marked at the Köhler peaks.").

<a id="theory-6.1.1-p13"></a>
The subscript tells us how we inferred the parameter. A [hygroscopic growth factor](../measurements/hygroscopic-growth.md#theory-10.19.1-p14), the wet diameter divided by the dry diameter at a specified humidity below saturation, gives $\kappa_\text{HGF}$. The [critical supersaturation for a given dry diameter](../measurements/ccn-counters.md#theory-10.20.2-p16) gives $\kappa_\text{CCN}$ for activation as a cloud condensation nucleus.

<a id="theory-6.1.1-p3"></a>
For ammonium sulfate, Petters and Kreidenweis report a mean $\kappa_\text{HGF}=0.53$ from measured growth and $\kappa_\text{CCN}=0.61$ from modeled activation [[1]](#pk "Petters & Kreidenweis (2007) · p. 1965, Table 1, (NH₄)₂SO₄, note 13 and p. 1964 · Growth measurements and a fit to modeled activation, for 0.072 J m⁻² and 298.15 K."). For this curve we assume $\kappa=0.61$ throughout growth. Let $r_\text{d}$ be the radius of the dry particle and $r$ the radius of the wet drop, both in m. Assume that the particle dissolves completely and that the volumes of salt and water add. The [drop diameter in §I.4.4](../thermodynamics/condensation-kinetics.md#theory-4.4.1-p2) spans twice the wet radius. Multiply the activity by the Kelvin factor of [Equation 4.1.3.1](../thermodynamics/vapor-pressure.md#theory-4.1.3-eq1) to get $S_\text{eq}$, the saturation ratio that balances the drop [[1]](#pk "Petters & Kreidenweis (2007) · p. 1962, Eqs. 1 and 6 · Activity times the Kelvin factor at fixed dry size, written with diameters."). Drawn against $r$, $s_\text{eq}=S_\text{eq}-1$ is the particle’s *Köhler curve*.

<a id="theory-6.1.1-eq2"></a>
[Equation 6.1.1.2](#theory-6.1.1-eq2) · Köhler curve of one particle

$$
\begin{aligned}
S_\text{eq}(r)&=a(r)\exp\!\left(\frac{r_\text{K}}{r}\right), \\[4pt]
a(r)&=\frac{r^3-r_\text{d}^3}{r^3-(1-\kappa)\,r_\text{d}^3} .
\end{aligned}
$$

<a id="theory-6.1.1-p4"></a>
The Kelvin radius is $r_\text{K}=2\sigma M/(RT\rho)$, from [Equation 4.1.3.1](../thermodynamics/vapor-pressure.md#theory-4.1.3-eq1). Here $\sigma=0.072$ N m⁻¹ is the surface tension of pure water, $M=0.01801528$ kg mol⁻¹ its molar mass and $\rho=997$ kg m⁻³ its density. With the molar gas constant $R=8.314463$ J mol⁻¹ K⁻¹ and temperature $T=298.15$ K, $r_\text{K}=1.0496$ nm.

<a id="theory-6.1.1-p10"></a>
We use radii. Our sources and the [activation page](../thermodynamics/kappa-kohler-activation.md) use diameters, where the curvature length is $2r_\text{K}$. At a single dry diameter, can averaging the composition change how many particles qualify? [Compare two groups of seeds at the same supersaturation](../thermodynamics/kappa-kohler-activation.md#when-does-averaging-composition-change-the-count). Now [work backward from the count](../measurements/ccn-counters.md#theory-10.20.2-p16) and look for the assumption about composition.

<a id="theory-6.1.1-p5"></a>
Where water far outweighs salt, the logarithm splits into one term for each effect [[3]](#sp "Seinfeld & Pandis (2016) · §17.1.3, pp. 713–714, Eqs. 17.12–17.21 · Fixed moles of solute, and the dilute curve with one curvature and one solute term, written with diameters.").

<a id="theory-6.1.1-eq3"></a>
[Equation 6.1.1.3](#theory-6.1.1-eq3) · Dilute drop, $r_\text{d}^3\ll r^3$

$$
\ln S_\text{eq}\approx\frac{r_\text{K}}{r}-\kappa\,\frac{r_\text{d}^3}{r^3} .
$$

<a id="theory-6.1.1-p6"></a>
Double the wet radius and the curvature term halves, while the salt term falls to an eighth. In a small, concentrated drop the salt wins. In a large, dilute one curvature wins. The table follows the 20 nm particle along the full curve. Its middle columns are contributions to $100\ln S_\text{eq}$.

| Wet radius (nm) | Curvature raises (%) | Salt lowers (%) | Balance $s_\text{eq}$ (%) |
| ---: | ---: | ---: | ---: |
| 60 | 1.749 | 2.319 | −0.568 |
| 77.76 | 1.350 | 1.050 | +0.300 |
| 118.5 | 0.886 | 0.294 | +0.593 |
| 336 | 0.312 | 0.013 | +0.300 |
| 1,000 | 0.105 | <0.001 | +0.105 |

<details class="theory-proof">
<summary>Show full derivation · From volumes to the two competing terms</summary>

<a id="theory-6.1.1-p7"></a>
Both volumes carry the factor $4\pi/3$, which cancels in their ratio. Put them into [Equation 6.1.1.1](#theory-6.1.1-eq1) and invert.

<a id="theory-6.1.1-eq4" tabindex="-1"></a>
[Equation 6.1.1.4](#theory-6.1.1-eq4) · Activity at fixed salt

$$
\begin{aligned}
\frac{V_\text{s}}{V_\text{w}}&=\frac{r_\text{d}^3}{r^3-r_\text{d}^3}, \\[4pt]
a&=\frac{V_\text{w}}{V_\text{w}+\kappa V_\text{s}}
=\frac{r^3-r_\text{d}^3}{r^3-r_\text{d}^3+\kappa r_\text{d}^3} .
\end{aligned}
$$

<a id="theory-6.1.1-p8"></a>
As $r$ approaches $r_\text{d}$ the activity goes to zero, and as $r$ grows without limit it goes to one. Write $x=r_\text{d}^3/r^3$, a pure number, and expand the logarithm for small $x$.

<a id="theory-6.1.1-eq5" tabindex="-1"></a>
[Equation 6.1.1.5](#theory-6.1.1-eq5) · Expansion for a dilute drop

$$
\begin{aligned}
\ln a&=\ln(1-x)-\ln\bigl(1-(1-\kappa)x\bigr) \\
&=-\kappa x-\tfrac12\kappa(2-\kappa)x^2-\dots
\end{aligned}
$$

<a id="theory-6.1.1-p9"></a>
Keep the first term and add $r_\text{K}/r$ to recover [Equation 6.1.1.3](#theory-6.1.1-eq3). The first term dropped is negative, so the dilute form places the balance slightly too high.

</details>

<a id="theory-6.1.1-p11"></a>
So the balance has a highest point because the salt’s effect fades faster than that of curvature.

<a id="theory-6.1.2"></a>
## 6.1.2 Critical radius and supersaturation

<a id="theory-6.1.2-p1"></a>
Which particles can get past the peak in given air? The wet radius there is the *critical radius* $r_\text{c}$, and the supersaturation is the *critical supersaturation* $s_\text{c}=S_\text{c}-1$. For a dilute drop the slope of [Equation 6.1.1.3](#theory-6.1.1-eq3) vanishes at [[3]](#sp "Seinfeld & Pandis (2016) · §17.1.3, pp. 715–716, Eqs. 17.22–17.26 · Critical diameter and critical saturation ratio of the dilute curve.") [[4]](#lm "Lohmann & Mahrt (2026) · §7.5, p. 226, Eq. 7.31 · The same two results written with radii and S − 1.")

<a id="theory-6.1.2-eq1"></a>
[Equation 6.1.2.1](#theory-6.1.2-eq1)

$$
\begin{aligned}
r_\text{c}&=\sqrt{\frac{3\kappa r_\text{d}^3}{r_\text{K}}}, \\[4pt]
\ln S_\text{c}&=\frac{2r_\text{K}}{3r_\text{c}}
=\sqrt{\frac{4r_\text{K}^3}{27\kappa r_\text{d}^3}} .
\end{aligned}
$$

<a id="theory-6.1.2-p2"></a>
At the peak the salt cancels one third of the curvature term. Going from 20 to 50 nm divides $\ln S_\text{c}$ by $2.5^{3/2}=3.95$. Since $r_\text{K}\propto1/T$ and $\ln S_\text{c}\propto r_\text{K}^{3/2}$, cooling from 25 to 15 °C at fixed $\sigma$ raises $s_\text{c}$ by about 5%.

| Dry radius (nm) | $r_\text{c}$ dilute (nm) | $r_\text{c}$ full (nm) | $s_\text{c}$ dilute (%) | $s_\text{c}$ full (%) |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 118.1 | 118.5 | 0.594 | 0.593 |
| 50 | 466.8 | 467.2 | 0.150 | 0.150 |

<a id="theory-6.1.2-p3"></a>
For a positive supersaturation $s$ held steady, invert the second formula to find the dry radius at the threshold. A haze drop crosses only if its dry radius exceeds that threshold. At equality the growth rate vanishes at the peak.

<a id="theory-6.1.2-eq2"></a>
[Equation 6.1.2.2](#theory-6.1.2-eq2) · Dry radius at the activation threshold, dilute

$$
r_\text{d,min}=r_\text{K}\left(\frac{4}{27\,\kappa\,[\ln(1+s)]^2}\right)^{1/3} .
$$

<a id="theory-6.1.2-p4"></a>
At $s=0.30\%$ this gives 31.5 nm, and so does the full curve. For small $s$, $\ln(1+s)\approx s$ and the threshold varies as $\kappa^{-1/3}s^{-2/3}$. Doubling the supersaturation lowers it by 37%, doubling $\kappa$ by only 21%.

<details class="theory-proof">
<summary>Show full derivation · The highest point, exact and dilute</summary>

<a id="theory-6.1.2-p5"></a>
Differentiate [Equation 6.1.1.3](#theory-6.1.1-eq3) and set the slope to zero. Then differentiate again and use the result.

<a id="theory-6.1.2-eq3" tabindex="-1"></a>
[Equation 6.1.2.3](#theory-6.1.2-eq3) · Slope and curvature at the dilute peak

$$
\begin{aligned}
\frac{d\ln S_\text{eq}}{dr}&=-\frac{r_\text{K}}{r^2}
+\frac{3\kappa r_\text{d}^3}{r^4}=0, \\[4pt]
\kappa\,\frac{r_\text{d}^3}{r_\text{c}^3}&=\frac{r_\text{K}}{3r_\text{c}}, \\[4pt]
\left.\frac{d^2\ln S_\text{eq}}{dr^2}\right|_{r_\text{c}}
&=-\frac{2r_\text{K}}{r_\text{c}^3}<0 .
\end{aligned}
$$

<a id="theory-6.1.2-p6"></a>
The first line gives $r_\text{c}$. The second says that the salt term is a third of the curvature term, which leaves $\ln S_\text{c}=2r_\text{K}/(3r_\text{c})$. The third confirms a maximum. Setting $S_\text{c}=1+s$ and solving for $r_\text{d}$ gives [Equation 6.1.2.2](#theory-6.1.2-eq2).

<a id="theory-6.1.2-p7"></a>
For the full curve, take the derivative of $\ln a$ from [Equation 6.1.1.4](#theory-6.1.1-eq4), set it equal to $r_\text{K}/r^2$ and write $u=r/r_\text{d}$.

<a id="theory-6.1.2-eq4" tabindex="-1"></a>
[Equation 6.1.2.4](#theory-6.1.2-eq4) · Condition for the peak of the full curve, $u>1$

$$
\frac{3\kappa r_\text{d}}{r_\text{K}}\,u^4=(u^3-1)(u^3-1+\kappa) .
$$

<a id="theory-6.1.2-p8"></a>
For large $u$ the right side tends to $u^6$ and the dilute radius returns. Let $x_\text{c}=[r_\text{K}/(3\kappa r_\text{d})]^{3/2}$, the value of $r_\text{d}^3/r^3$ at the dilute peak. The dilute formula makes $\ln S_\text{c}$ too large by a fraction of about $(2-\kappa)x_\text{c}/4$. That is 0.17% for the smaller particle and 0.04% for the larger.

</details>

### The two sides of the peak

<a id="theory-6.1.2-fig1"></a>
![Equilibrium supersaturation in percent, from −0.6 to 0.8, against wet radius from 20 to 5000 nanometers on a logarithmic axis. Two curves share κ = 0.61 at 298.15 kelvin. Each rises steeply from below zero, passes one peak and then falls slowly toward zero. Filled circles mark the two peaks. The dash-dot curve, for a dry radius of 20 nanometers, peaks at 0.593 percent at a wet radius of 118.5 nanometers. The solid curve, for a dry radius of 50 nanometers, peaks lower and at a larger size, 0.150 percent at 467.2 nanometers. A dashed horizontal line marks air at 0.30 percent. It meets the 20 nanometer curve twice. A filled diamond on the rising side, at 77.8 nanometers, marks the stable size where the haze drop stays. An open diamond on the falling side, at 336 nanometers, marks an unstable balance. The dashed line passes above the whole 50 nanometer curve. A thin line marks zero, where the air is exactly saturated.](../../images/kohler-activation/plot.svg)

[**Figure 6.1.2.1.**](#theory-6.1.2-fig1) Supersaturation that balances a drop of wet radius $r$ grown on one dry particle, with $\kappa=0.61$ at 298.15 K. The dashed line is air at 0.30%. Filled circles mark the peaks. Diamonds mark the balances of the 20 nm particle with this air, stable (filled) and unstable (open).

<a id="theory-6.1.2-p9"></a>
A drop gains water where the air lies above its curve and loses water where it lies below. Follow the 20 nm particle from the left. It grows until its curve meets the air at 77.8 nm. Push it a little either way and it returns. This stable drop is *haze*. The falling side crosses the same air at 336 nm, but that balance is unstable. A slightly larger drop keeps growing, and a slightly smaller one shrinks back to haze.

<a id="theory-6.1.2-p10"></a>
The curve of the 50 nm particle lies below the air everywhere. It finds no balance, passes its critical radius and keeps growing. That is *activation* [[3]](#sp "Seinfeld & Pandis (2016) · §17.1.3.1, pp. 715–716 · Stable rising branch, unstable falling branch, and no equilibrium size above the critical ratio."). In air held for long enough, a peak below the supersaturation is all it takes.

### Change the composition

<a id="theory-6.1.2-p11"></a>
Suppose the same two particles were less hygroscopic, with $\kappa=0.10$. Predict whether the 50 nm particle still activates at 0.30%. The code finds the highest point of the full curve on a grid of wet radii. It also asks Particula for the threshold dry diameter. Compare unrounded values because rounding can hide a small difference near the peak.

```python
import numpy as np
import particula as par

cloud_supersaturation = 0.0030  # 0.30%, saturation ratio minus one
dry_radius = np.array([20e-9, 50e-9])  # m
density = np.array([997.0, 1770.0])  # kg/m³, water and dry salt
molar_mass = np.array([0.01801528, 0.13214])  # kg/mol

kelvin_radius = par.particles.get_kelvin_radius(
    effective_surface_tension=0.072,  # N/m
    effective_density=density[0],
    molar_mass=molar_mass[0],
    temperature=298.15,  # K
)
size_ratio = np.geomspace(1.001, 200.0, 20001)  # wet radius / dry radius

print("kappa   dry nm   peak at nm   peak %   activates")
for kappa in (0.61, 0.10):
    for radius in dry_radius:
        wet_radius = radius * size_ratio  # m
        dry_volume = 4 / 3 * np.pi * radius**3  # m³, fixed solute
        water_volume = 4 / 3 * np.pi * wet_radius**3 - dry_volume
        volume = np.column_stack(
            [water_volume, np.full_like(water_volume, dry_volume)]
        )
        water_activity = par.particles.get_kappa_activity(
            mass_concentration=volume * density,  # only volume ratios matter
            kappa=np.array([0.0, kappa]),
            density=density,
            molar_mass=molar_mass,
            water_index=0,
        )[:, 0]
        saturation_ratio = water_activity * par.particles.get_kelvin_term(
            wet_radius, kelvin_radius
        )
        peak = np.argmax(saturation_ratio)
        critical_supersaturation = saturation_ratio[peak] - 1
        activates = critical_supersaturation < cloud_supersaturation
        print(
            f"{kappa:.2f}    {radius * 1e9:6.0f}   "
            f"{wet_radius[peak] * 1e9:10.0f}   "
            f"{100 * critical_supersaturation:6.3f}   "
            f"{'yes' if activates else 'no'}"
        )
    threshold_dry_diameter = (
        par.particles.get_kappa_kohler_critical_dry_diameter(
            kappa=kappa,
            saturation_ratio=1 + cloud_supersaturation,
            kelvin_diameter=2 * kelvin_radius,  # m, diameter convention
        )
    )
    print(f"  threshold dry radius: {threshold_dry_diameter / 2 * 1e9:.1f} nm")
```

```text
kappa   dry nm   peak at nm   peak %   activates
0.61        20          118    0.593   no
0.61        50          467    0.150   yes
  threshold dry radius: 31.5 nm
0.10        20           51    1.429   no
0.10        50          192    0.368   no
  threshold dry radius: 57.3 nm
```

<a id="theory-6.1.2-p12"></a>
It does not. Its peak rises to 0.368%, above the air, and the threshold dry radius to 57.3 nm.

### How far to trust the digits

<a id="theory-6.1.2-p13"></a>
Check whether a formula expects radius or diameter. Use $2r_\text{K}$ with a dry radius in [Equation 6.1.2.1](#theory-6.1.2-eq1) and the 50 nm particle seems to need 0.42% and fails. For particles that are both small and weakly hygroscopic, search the full curve. The paper that introduced $\kappa$ gives its formula for $\kappa>0.2$ [[1]](#pk "Petters & Kreidenweis (2007) · p. 1964, Eq. 10 · Closed approximation relating κ, dry diameter and critical ratio, and its range.").

<a id="theory-6.1.2-p15"></a>
The inputs are less certain than the formula. A model with $\kappa$ fixed at 0.61 gave critical supersaturations between 5% above and 8% below those of a detailed activity model [[5]](#rose "Rose et al. (2008) · §3.7.2, p. 1167 · Deviation of a constant-κ model from a reference activity model for ammonium sulfate."). Errors of that size would change neither answer at 0.30%. In measurements at 0.1%, most points showed fewer activated particles than predicted for pure ammonium sulfate [[3]](#sp "Seinfeld & Pandis (2016) · §17.5, p. 732, Fig. 17.15 · Measured and predicted cloud condensation nuclei at 0.1% supersaturation.").

<a id="theory-6.1.2-p16"></a>
In held air, then, dry size and $\kappa$ decide. At 0.30%, ammonium sulfate particles above 31.5 nm get past their peak.

<a id="theory-6.1.3"></a>
## 6.1.3 Parcel activation and vapor competition

### Produce it and use it up

<a id="theory-6.1.3-p1"></a>
What sets the supersaturation in a cloud, and does the 50 nm particle still activate there? A parcel is a body of air that rises without mixing. It [expands and cools](../thermodynamics/hydrostatic-balance.md#theory-1.4.3-p1). As its temperature $T$ falls, so does $e_\text{sat}(T)$, the vapor pressure in Pa that balances flat, pure water, until the vapor is saturated. Section 1.4 [assumed](../thermodynamics/hydrostatic-balance.md#theory-1.4.3-p7) that any vapor above saturation condenses at once. Now that vapor must wait for the drops.

<a id="theory-6.1.3-p2"></a>
Let the parcel rise at a steady updraft speed $w$, in m s⁻¹. Its liquid water is $q_\text{liq}$, in kg per kg of dry air. (Section 1.4 used $w$ for mixing ratios. Here those are $q$.) Let $t$ be time in s, and $s$ a fraction close to zero. The supersaturation then follows a budget with two coefficients, $Q_1$ and $Q_2$ [[3]](#sp "Seinfeld & Pandis (2016) · §17.4, pp. 728–729, Eqs. 17.57–17.62 · Derivation of the supersaturation balance in a closed parcel.") [[4]](#lm "Lohmann & Mahrt (2026) · §8.1.5, p. 251, Eqs. 8.32–8.34 · The same balance and its two coefficients.").

<a id="theory-6.1.3-eq1"></a>
[Equation 6.1.3.1](#theory-6.1.3-eq1) · Supersaturation budget

$$
\frac{ds}{dt}=Q_1w-Q_2\frac{dq_\text{liq}}{dt} .
$$

<a id="theory-6.1.3-p3"></a>
The first term is production by cooling. The second is loss to condensation. At 288.15 K and 850 hPa, $Q_1=5.09\times10^{-4}$ m⁻¹. Each meter of ascent would add 0.051% of supersaturation if nothing condensed. $Q_2=238$ is a pure number. Condensing 0.01 g of water per kg of dry air takes away 0.24%.

<details class="theory-proof">
<summary>Show full derivation · Cooling, expansion and latent heat in the budget</summary>

<a id="theory-6.1.3-p4"></a>
Use the constants of [§1.4](../thermodynamics/hydrostatic-balance.md#theory-1.4.1-p4). $p$ is pressure in Pa, $g=9.80665$ m s⁻² and $L=2.466\times10^6$ J kg⁻¹ the latent heat at 288.15 K. The saturation curve of that section gives $e_\text{sat}(288.15\ \text{K})\approx1{,}705$ Pa. The gas constants per kilogram are $R_\text{dry}=287.05$ and $R_\text{vap}=461.5$ J kg⁻¹ K⁻¹, with $\varepsilon=R_\text{dry}/R_\text{vap}$, and the heat capacity of dry air is $c_\text{dry}=1005$ J kg⁻¹ K⁻¹. The parcel exchanges no heat with its surroundings, and we neglect the heat capacity of the water. Its vapor $q_\text{vap}$ is small compared with $\varepsilon$, so the vapor pressure is $e\approx q_\text{vap}\,p/\varepsilon$. Hydrostatic balance gives the pressure, and Clausius–Clapeyron the slope of saturation. In the energy balance, the third line, expansion takes $g\,w$ and condensation adds $L\,dq_\text{liq}/dt$.

<a id="theory-6.1.3-eq2" tabindex="-1"></a>
[Equation 6.1.3.2](#theory-6.1.3-eq2) · Four rates during ascent

$$
\begin{aligned}
\frac{dq_\text{vap}}{dt}&=-\frac{dq_\text{liq}}{dt}, \\[4pt]
\frac1p\frac{dp}{dt}&=-\frac{g\,w}{R_\text{dry}T}, \\[4pt]
c_\text{dry}\frac{dT}{dt}&=-g\,w+L\frac{dq_\text{liq}}{dt}, \\[4pt]
\frac{1}{e_\text{sat}}\frac{de_\text{sat}}{dt}&=\frac{L}{R_\text{vap}T^2}\frac{dT}{dt} .
\end{aligned}
$$

<a id="theory-6.1.3-p5"></a>
Since $S=e/e_\text{sat}$, its relative rate of change is that of $q_\text{vap}$ plus that of $p$ minus that of $e_\text{sat}$. Substitute the four rates. In the coefficients set $S\approx1$, so that $q_\text{vap}\approx\varepsilon e_\text{sat}/p$, and collect the terms in $w$ and in $dq_\text{liq}/dt$.

<a id="theory-6.1.3-eq3" tabindex="-1"></a>
[Equation 6.1.3.3](#theory-6.1.3-eq3) · The two coefficients

$$
\begin{aligned}
Q_1&=\frac{g}{R_\text{dry}T}\left(\frac{\varepsilon L}{c_\text{dry}T}-1\right), \\[4pt]
Q_2&=\frac{p}{\varepsilon e_\text{sat}}+\frac{\varepsilon L^2}{R_\text{dry}c_\text{dry}T^2} .
\end{aligned}
$$

<a id="theory-6.1.3-p6"></a>
$Q_1$ is cooling, $6.28\times10^{-4}$ m⁻¹, less the thinning of the vapor by expansion, $1.19\times10^{-4}$. $Q_2$ is the vapor removed, 80, plus the warming that raises $e_\text{sat}$, 158.

</details>

<a id="theory-6.1.3-p7"></a>
The budget still needs the rate at which liquid forms. A drop much larger than the mean free path of vapor grows at the rate of [Section 4.4](../thermodynamics/condensation-kinetics.md#theory-4.4.1-eq1), slowed by [the heat it releases](../thermodynamics/condensation-kinetics.md#theory-4.4.2-eq1). Written for its radius, with the Köhler curve as the need of its surface, that rate is [[4]](#lm "Lohmann & Mahrt (2026) · §8.1.3, pp. 247–249, Eqs. 8.23–8.30 · Growth by steady diffusion of vapor and heat, with the curvature and solute terms.").

<a id="theory-6.1.3-eq4"></a>
[Equation 6.1.3.4](#theory-6.1.3-eq4) · Growth of one drop

$$
r\frac{dr}{dt}=G\,[\,s-s_\text{eq}(r)\,] .
$$

<a id="theory-6.1.3-p8"></a>
The coefficient $G$ combines the diffusion of vapor to the drop with the conduction of latent heat away from it. It is $1.14\times10^{-10}$ m² s⁻¹ at 288.15 K and 850 hPa.

<details class="theory-proof">
<summary>Show full derivation · Vapor in, heat out</summary>

<a id="theory-6.1.3-p9"></a>
Let $m$ be the mass of the drop, $D_\text{vap}$ the diffusivity of vapor in air in m² s⁻¹ and $K$ the thermal conductivity of air in W m⁻¹ K⁻¹. (Section 4.4 writes $\kappa_\text{g}$ and $k_\text{a}$ for these two and uses $K$ for something else.) Let $\rho_\text{vap}$ be the vapor density far from the drop, $\rho_\text{surf}$ that at its surface and $\rho=997$ kg m⁻³ the density of liquid water. In steady state the total flow through every sphere around the drop is the same, which gives the factors $4\pi r$. The latent heat must leave by conduction, which holds the drop at a temperature $T_\text{drop}$ slightly above that of the air.

<a id="theory-6.1.3-eq5" tabindex="-1"></a>
[Equation 6.1.3.5](#theory-6.1.3-eq5) · Steady flows of vapor and heat

$$
\begin{aligned}
\frac{dm}{dt}&=4\pi r D_\text{vap}\,(\rho_\text{vap}-\rho_\text{surf}), \\[4pt]
L\frac{dm}{dt}&=4\pi r K\,(T_\text{drop}-T) .
\end{aligned}
$$

<a id="theory-6.1.3-p10"></a>
With $\rho_\text{sat}=e_\text{sat}/(R_\text{vap}T)$, the air holds $\rho_\text{vap}=(1+s)\rho_\text{sat}(T)$, and the surface holds $\rho_\text{surf}=(1+s_\text{eq})\rho_\text{sat}(T_\text{drop})$. The drop is only slightly warmer, so expand $\rho_\text{sat}(T_\text{drop})$ to first order. Its relative slope is $[L/(R_\text{vap}T)-1]/T$. Take $T_\text{drop}-T$ from the second line, set $1+s_\text{eq}\approx1$ where it multiplies that difference, and use $dm/dt=4\pi r^2\rho\,dr/dt$. The result is [Equation 6.1.3.4](#theory-6.1.3-eq4) with

<a id="theory-6.1.3-eq6" tabindex="-1"></a>
[Equation 6.1.3.6](#theory-6.1.3-eq6)

$$
\frac1G=\frac{\rho R_\text{vap}T}{e_\text{sat}D_\text{vap}}
+\frac{\rho L}{KT}\left(\frac{L}{R_\text{vap}T}-1\right) .
$$

<a id="theory-6.1.3-p11"></a>
Both terms are in s m⁻². The table lists what they need. $e_\text{sat}$ and $L$ follow [Equation 1.4.3.2](../thermodynamics/hydrostatic-balance.md#theory-1.4.3-eq2). The other two are fits, with $T$ in K, $p$ in Pa and results in the units above: $D_\text{vap}=2.11\times10^{-5}\,(T/273.15)^{1.94}\,(101{,}325/p)$ and $K=4.1868\times10^{-3}\,[5.69+0.0168\,(T-273.15)]$ [[4]](#lm "Lohmann & Mahrt (2026) · §8.1.3, p. 248, Eqs. 8.25 and 8.28 · Conductivity of air and diffusivity of water vapor, fitted against temperature and pressure.").

| Quantity | 288.15 K, 850 hPa | 285.15 K, 1000 hPa |
| --- | ---: | ---: |
| $e_\text{sat}$ (Pa) | 1,705 | 1,402 |
| $L$ (J kg⁻¹) | $2.466\times10^6$ | $2.473\times10^6$ |
| $D_\text{vap}$ (m² s⁻¹) | $2.79\times10^{-5}$ | $2.32\times10^{-5}$ |
| $K$ (W m⁻¹ K⁻¹) | 0.0249 | 0.0247 |
| Vapor term (s m⁻²) | $2.79\times10^9$ | $4.03\times10^9$ |
| Heat term (s m⁻²) | $6.02\times10^9$ | $6.24\times10^9$ |
| $G$ (m² s⁻¹) | $1.14\times10^{-10}$ | $9.74\times10^{-11}$ |

<a id="theory-6.1.3-p36"></a>
Removing the heat is the slower step in both. The first column serves this subsection, the second the [mixing tunnel](#theory-6.1.4-p16) of Section 6.1.4. The heat factor of Section 4.4 is the sum of our two terms divided by the vapor term, 3.2 in the first column.

</details>

### Why the supersaturation stops rising

<a id="theory-6.1.3-p12"></a>
Sort the particles into size classes $i$, with $n_i$ particles per kg of dry air. Each class adds liquid at the rate $4\pi\rho\,n_ir_i^2\,dr_i/dt$, where $\rho$ is the density of water. At the highest supersaturation $s_\text{max}$ the budget is momentarily in balance.

<a id="theory-6.1.3-eq7"></a>
[Equation 6.1.3.7](#theory-6.1.3-eq7) · Production equals uptake at $s_\text{max}$

$$
Q_1w=4\pi\rho\,GQ_2\sum_i n_ir_i\,[\,s_\text{max}-s_\text{eq}(r_i)\,] .
$$

<a id="theory-6.1.3-p13"></a>
The left side is nearly constant during the first tens of meters. The right side starts small and grows with the drops, so it catches up. After that the supersaturation falls. A faster updraft raises the left side and fewer particles shrink the right side. Either way the supersaturation climbs higher first.

<details class="theory-proof">
<summary>Show full derivation · How strongly the highest supersaturation depends on updraft and number</summary>

<a id="theory-6.1.3-p14"></a>
A rough scaling shows the powers. Take $N$ equal drops per kg of dry air and neglect their starting size and $s_\text{eq}$. Before uptake matters, $s\approx Q_1wt$, and integrating [Equation 6.1.3.4](#theory-6.1.3-eq4) gives $r^2\approx GQ_1wt^2$. Put both into the right side of [Equation 6.1.3.7](#theory-6.1.3-eq7), drop numerical factors and solve for the time at which it matches the left.

<a id="theory-6.1.3-eq8" tabindex="-1"></a>
[Equation 6.1.3.8](#theory-6.1.3-eq8) · Rough scaling of $s_\text{max}$

$$
\begin{aligned}
Q_1w&\sim\rho\,Q_2N\,G^{3/2}(Q_1w)^{3/2}t^2, \\[4pt]
s_\text{max}&\sim Q_1wt\propto w^{3/4}N^{-1/2} .
\end{aligned}
$$

<a id="theory-6.1.3-p15"></a>
By this estimate doubling the updraft raises $s_\text{max}$ by 68% and halving the number raises it by 41%. The [fit to the parcel below](#theory-6.1.3-eq9) gives 39% and 31%. Its response is weaker because its drops start with a finite size and more of them activate as $s_\text{max}$ rises.

</details>

### Let the parcel decide: neighbors set the supersaturation

<a id="theory-6.1.3-p16"></a>
Now put a whole population into the parcel. The particles, pressure and temperature follow a textbook’s modeled case [[4]](#lm "Lohmann & Mahrt (2026) · §8.1.5–8.1.6, pp. 251–253, Figs. 8.5–8.6 · Particle population and starting state of a modeled parcel ascent."). There are 1,000 ammonium sulfate particles per cm³ of starting air, [lognormally distributed](../properties/modes-moments.md) with a median dry radius of 75 nm and a geometric standard deviation of 1.5. The parcel starts at 850 hPa, 15 °C and, by our choice, 98% relative humidity, with every particle already a haze drop in balance.

<a id="theory-6.1.3-p21"></a>
Two changes from Section 6.1.2 shift the peaks. The air is cooler at its highest supersaturation, about 287.7 K, which raises every $s_\text{c}$ by about 5.5%. The model takes a water density of 1000 kg m⁻³, which lowers it by about 0.5%. We call the result the particle’s *need*, its critical supersaturation in the parcel. The 50 nm particle needs 0.157% instead of 0.150%. Particula’s [parcel model](../thermodynamics/parcel-dynamics.md#cooling-and-droplet-growth) also has its own saturation curve, latent heat and transport coefficients, slightly different from those above. What changes if we [prescribe the vapor history](../thermodynamics/parcel-dynamics.md#replaying-prescribed-water-vapor) instead of letting the drops and the air set it together?

<a id="theory-6.1.3-p22"></a>
The code prints two tables. In the first, `s_max %` is the highest supersaturation and `height m` its height above the level where the air first saturates. Three columns count particles per cm³:

- `meet` counts those that *can* activate. Their peak lies below `s_max %`, so their dry radius exceeds `threshold nm`.
- `passed` counts those that grew past their critical radius at any time.
- `grown` counts those whose wet radius is past their own critical radius at the end of the 100 m run. The largest dry particles are still growing toward very large critical radii then, and are not counted.

<a id="theory-6.1.3-p37"></a>
Follow the 50 nm test particle in the second table. It consumes no vapor from the parcel. In the weak updraft we also follow a 100 nm particle. Compare `above s`, the time above the peak, with `limit s`, the estimated time bound for reaching the critical radius with the peak and uncorrected growth coefficient held fixed. Under those assumptions a longer interval ensures passage. A shorter one leaves it uncertain. Then compare `largest` and `end`, the maximum and final wet radii in units of the final critical radius. At 100 m, `end` at or below 1 means haze. Above 1 the last step distinguishes a growing droplet from a shrinking one.

```python
import numpy as np
import particula as par
from particula.dynamics.parcel import ParcelInitialState, run_parcel
from scipy.stats import norm

median_radius, spread = 75e-9, 1.5  # m, geometric standard deviation
edges = np.geomspace(15e-9, 375e-9, 41)  # m, edges of 40 dry radius classes
dry_radius = np.sqrt(edges[1:] * edges[:-1])  # m, one per class
class_fraction = np.diff(
    norm.cdf(np.log(edges / median_radius) / np.log(spread))
)
test_radius = np.array([50e-9, 100e-9])  # m, followed without using vapor

humidity, temperature, pressure = 0.98, 288.15, 85000.0  # -, K, Pa
saturation_pressure = 611.2 * np.exp(
    2.5e6 / 461.5 * (1 / 273.15 - 1 / temperature)
)  # Pa, the parcel model's own curve
vapor_pressure = humidity * saturation_pressure  # Pa
dry_air_density = (pressure - vapor_pressure) / (287.05 * temperature)
vapor = vapor_pressure / (461.5 * temperature) / dry_air_density  # kg/kg
growth = 1.10e-10  # m²/s, G with the parcel model's own coefficients


def kohler_peak(dry, kappa, kelvin_radius):
    """Return critical radius (m) and supersaturation of the full curve."""
    cube = dry**3
    wet = dry * np.geomspace(1.001, 200.0, 20001)  # m
    activity = (wet**3 - cube) / (wet**3 - (1 - kappa) * cube)
    ratio = activity * np.exp(kelvin_radius / wet)  # Köhler ratio
    peak = np.argmax(ratio)
    return wet[peak], ratio[peak] - 1


particle_lines = []
print(
    "w m/s  N cm-3  kappa  s_max %  height m  threshold nm  meet  passed  grown"
)
for updraft, number, kappa in (
    (0.05, 1000, 0.61),
    (1.0, 1000, 0.61),
    (3.0, 1000, 0.61),
    (0.05, 500, 0.61),
    (1.0, 500, 0.61),
    (1.0, 1000, 0.10),
    (2.0, 500, 0.61),
    (0.7, 1000, 0.61),
):
    fraction = np.append(class_fraction, [0.0, 0.0])  # test particles last
    start = ParcelInitialState(
        dry_radius=np.append(dry_radius, test_radius),
        number=number * 1e6 / dry_air_density * fraction,  # per kg
        kappa=kappa,
        pressure=pressure,
        temperature=temperature,
        vapor=vapor,  # kg per kg dry air
    )
    # 5000 steps of 0.02 m: the run stops after 100 m of ascent,
    # about 61 m of it above saturation.
    timestep = 0.02 / updraft  # s
    ascent = run_parcel(start, updraft=updraft, timestep=timestep, steps=5000)
    excess = ascent.supersaturation  # S - 1, as a fraction
    top = np.argmax(excess)  # highest supersaturation of the air
    assert top < len(excess) - 1, "no maximum within 100 m: add steps"
    base = np.interp(0.0, excess[: top + 1], ascent.height[: top + 1])
    kelvin_radius, final_kelvin_radius = (
        par.particles.get_kelvin_radius(
            effective_surface_tension=0.072,  # N/m, as in the parcel
            effective_density=1000.0,  # kg/m³, as in the parcel
            molar_mass=0.01801528,  # kg/mol
            temperature=ascent.temperature[index],
        )
        for index in (top, -1)
    )
    threshold = 0.5 * par.particles.get_kappa_kohler_critical_dry_diameter(
        kappa, 1 + excess[top], 2 * kelvin_radius
    )  # m, dry radius
    meet = number * norm.sf(np.log(threshold / median_radius) / np.log(spread))
    critical_radius = np.array(
        [
            kohler_peak(dry, kappa, final_kelvin_radius)[0]
            for dry in start.dry_radius
        ]
    )
    size = ascent.wet_radius / critical_radius  # one row per time
    beyond = size[:, :-2] > 1  # size classes only
    passed = number * class_fraction[beyond.any(axis=0)].sum()
    grown = number * class_fraction[beyond[-1]].sum()  # end of the run
    print(
        f"{updraft:5.2f}  {number:6.0f}  {kappa:5.2f}  {100 * excess[top]:7.3f}"
        f"  {ascent.height[top] - base:8.1f}  {threshold * 1e9:12.1f}"
        f"  {meet:4.0f}  {passed:6.0f}  {grown:5.0f}"
    )
    for index, dry in zip((-2, -1), test_radius, strict=True):
        if index == -1 and updraft > 0.05:
            continue  # show the 100 nm particle in the weak updraft only
        wet_critical, need = kohler_peak(dry, kappa, kelvin_radius)
        indices = np.flatnonzero(excess > need)
        if np.any(np.diff(indices) > 1):
            raise ValueError("Separate pulses require separate time checks")
        above = excess[indices] - need
        times = "      -        -"
        if above.size:
            limit = wet_critical**2 / (2 * growth * above.mean())  # s
            times = f"{above.size * timestep:7.1f}  {limit:7.1f}"
        largest, final = size[:, index].max(), size[-1, index]
        rising = size[-1, index] > size[-2, index]
        outcome = "haze" if final <= 1 else ("droplet" if rising else "shrinking")
        particle_lines.append(
            f"{updraft:5.2f}  {number:6.0f}  {kappa:5.2f}  {dry * 1e9:6.0f}"
            f"  {100 * need:6.3f}  {times}  {largest:7.2f}  {final:5.2f}"
            f"  {outcome}"
        )

print()
print(
    "w m/s  N cm-3  kappa  dry nm  need %  above s  limit s"
    "  largest    end  outcome"
)
print("\n".join(particle_lines))
```

```text
w m/s  N cm-3  kappa  s_max %  height m  threshold nm  meet  passed  grown
 0.05    1000   0.61    0.055       4.0         100.9   232     214    117
 1.00    1000   0.61    0.208       7.6          41.6   927     913    913
 3.00    1000   0.61    0.393      13.4          27.2   994     986    983
 0.05     500   0.61    0.069       3.1          86.5   181     173    107
 1.00     500   0.61    0.273       8.8          34.7   486     487    480
 1.00    1000   0.10    0.300       7.9          59.3   719     724    724
 2.00     500   0.61    0.410      13.4          26.4   497     496    496
 0.70    1000   0.61    0.172       6.6          47.1   874     837    837

w m/s  N cm-3  kappa  dry nm  need %  above s  limit s  largest    end  outcome
 0.05    1000   0.61      50   0.157        -        -     0.63   0.60  haze
 0.05    1000   0.61     100   0.056        -        -     0.87   0.65  haze
 1.00    1000   0.61      50   0.157     10.8      3.2     6.05   6.05  droplet
 3.00    1000   0.61      50   0.158     19.4      0.9     6.51   6.51  droplet
 0.05     500   0.61      50   0.157        -        -     0.64   0.60  haze
 0.05     500   0.61     100   0.056    116.0    101.5     1.88   0.65  haze
 1.00     500   0.61      50   0.157     21.8      1.7     8.28   8.28  droplet
 1.00    1000   0.10      50   0.386        -        -     0.74   0.62  haze
 2.00     500   0.61      50   0.158     29.2      0.8     8.32   8.32  droplet
 0.70    1000   0.61      50   0.157      6.8     10.1     1.35   0.64  haze
```

<a id="theory-6.1.3-p23"></a>
The last column gives the verdicts. At 0.05 m s⁻¹ with 1,000 particles per cm³ the air reaches 0.055%, about a third of what the 50 nm particle needs. The particle swells to 0.63 of its critical radius and stays haze. At 1 m s⁻¹ the air reaches 0.208%, about 32% more than the need, and the particle ends at six times its critical radius, a growing droplet. The 20 nm particle needs 0.62% in this air. At 1 m s⁻¹ that is three times what the air reaches, and it stays haze.

<a id="theory-6.1.3-p18"></a>
With 1,000 particles per cm³, look first at the updraft. From 0.05 to 1 m s⁻¹ the highest supersaturation rises almost fourfold. The number that can activate rises from 232 to 927 per cm³.

<a id="theory-6.1.3-p32"></a>
Now change the number of particles. Halve it at 1 m s⁻¹ and the air climbs from 0.208% to 0.273%, because fewer drops share the vapor. The threshold falls from 41.6 to 34.7 nm, so smaller particles can activate. Yet the total falls: 486 of 500 per cm³ can activate, against 927 of 1,000.

<a id="theory-6.1.3-fig1"></a>
![Modeled supersaturation of the air in percent against height above the level where a rising parcel first reaches saturation, from 0 to 60 meters. All four curves start at zero, rise to one highest value and then fall while staying above zero. Filled circles mark the highest values. Three dark blue curves have 1000 particles per cubic centimeter. The dash-dot one, for a 3 meter per second updraft, is highest at 0.393 percent at 13.4 meters and falls to 0.19 percent at 60 meters. The solid one, for 1 meter per second, is highest at 0.208 percent at 7.6 meters and falls to 0.09 percent. The dashed one, for 0.05 meters per second, is highest at 0.055 percent at 4.0 meters and falls to 0.03 percent. The dotted gray curve, for 1 meter per second with 500 particles per cubic centimeter, is highest at 0.273 percent at 8.8 meters and falls to 0.11 percent. A thin teal long-dashed horizontal line marks 0.157 percent, the supersaturation that a particle of 50 nanometer dry radius needs to activate in this air. The dashed curve stays far below this line. The other three rise above it.](../../images/kohler-activation/parcel.svg)

[**Figure 6.1.3.1.**](#theory-6.1.3-fig1) Modeled supersaturation in a rising parcel, from Particula’s `run_parcel`, against height above the level where the air first saturates. Filled circles mark the highest supersaturation. The horizontal line is what the 50 nm particle needs. The small step in the lowest curve near 52 m is an effect of the 40 size classes: one whole class shrinks back to haze there.

### Why fewer have grown than can: passing the peak is not enough

<a id="theory-6.1.3-p17"></a>
A peak below the highest supersaturation is necessary, not sufficient. At 0.05 m s⁻¹ with 1,000 particles per cm³, 232 per cm³ can activate, but only 117 are beyond their critical radius at the end. After its maximum the supersaturation falls, and the size at which a drop is [balanced but unstable](#theory-6.1.2-p9) moves outward. Some drops just above the threshold never reach their critical radius. Others pass it, but the unstable size overtakes them and they shrink back to haze. At 1 m s⁻¹ a few particles above about 220 nm dry radius are missing for another reason. [Their critical radii](#theory-6.1.2-eq1) exceed 4 µm, and they are still growing when the run ends.

<a id="theory-6.1.3-p38"></a>
Two test particles show the second fate. At 0.7 m s⁻¹ the air climbs above the 50 nm particle’s need, to 0.172%, and the particle grows to 1.35 times its critical radius. It ends at 0.64 of it, as haze. At 0.05 m s⁻¹ with 500 particles per cm³ the 100 nm particle reaches 1.88 times its critical radius and also ends as haze. So activation in a cloud takes two steps: reach the critical radius, then stay larger than the unstable size as the supersaturation falls.

<a id="theory-6.1.3-fig2"></a>
![Wet radius divided by the critical radius at the end of the ascent, from 35 to 100 m above launch. Both curves cross the horizontal line at one near 45 m. The solid blue curve for 1 m/s climbs to 6.05. The dash-dotted orange curve for 0.7 m/s peaks at 1.35 at 50 m, falls below one near 54 m and ends at 0.64.](../../images/kohler-activation/trajectory.svg)

[**Figure 6.1.3.2.**](#theory-6.1.3-fig2) Two updrafts carry the same 50 nm test particle past its critical radius. Only the faster one keeps it growing. Dots mark the largest radius in each run. The curves plot `size[:, -2]` against `ascent.height` for 1,000 particles per cm³ and $\kappa=0.61$. Height is measured from launch here, about 39 m below the saturation level used in [Figure 6.1.3.1](#theory-6.1.3-fig1).

<a id="theory-6.1.3-p33"></a>
The counts add up whole size classes, so a count can exceed `meet` by a few particles. The error is small at 1 m s⁻¹ and large at 0.05 m s⁻¹. For 1,000 particles per cm³ in the weak updraft, increasing the number of classes from 40 to 240 changes `grown` from 117 to 137 per cm³. Read the smaller count as a rough estimate. The test particles are not classes. With 80 classes instead of 40, every outcome in the second table is the same and no size ratio moves by more than 0.03.

### Change the composition of every particle

<a id="theory-6.1.3-p31"></a>
In held air, lowering $\kappa$ changed only the particle. Now give every particle $\kappa=0.10$. The drops take up less water, so at 1 m s⁻¹ with 1,000 particles per cm³ the air climbs to 0.300% instead of 0.208%. But the need grows as $\kappa^{-1/2}$, by [Equation 6.1.2.1](#theory-6.1.2-eq1), and rises more. For the 50 nm particle it is now 0.386%, and in this model the particle stays haze. To try another case, edit the rows of `(updraft, number, kappa)`.

### One formula for this population

<a id="theory-6.1.3-p24"></a>
A power law summarizes the first five rows of the first table, all with $\kappa=0.61$. We chose its three constants to make the largest percentage error on those five cases as small as possible.

<a id="theory-6.1.3-eq9"></a>
[Equation 6.1.3.9](#theory-6.1.3-eq9) · Fitted to five cases, for this population only

$$
\begin{aligned}
s_\text{max}&\approx0.219\%\times\left(\frac{w}{1\ \text{m s}^{-1}}\right)^{0.48} \\[4pt]
&\quad{}\times\left(\frac{N_\text{cm}}{1{,}000\ \text{cm}^{-3}}\right)^{-0.39} .
\end{aligned}
$$

<a id="theory-6.1.3-p29"></a>
Here $N_\text{cm}$ is particles per cm³ of starting air. Predict a case that the fit did not use, 2 m s⁻¹ with 500 particles per cm³. The formula gives 0.400%, more than twice what the 50 nm particle needs. The model gives 0.410%. The trajectory supplies a second piece of information. The particle ends at 8.32 times its critical radius and is still growing.

<a id="theory-6.1.3-p34"></a>
Use the fit to estimate the air’s maximum for this distribution at $\kappa=0.61$. Across 13 updrafts from 0.05 to 3 m s⁻¹ with 500, 700 or 1,000 particles per cm³, the estimate was within about 9% of the modeled maximum. That is a check on 39 cases, not an error bound. For a first estimate of the particle’s need, multiply the 25 °C result from [Equation 6.1.2.1](#theory-6.1.2-eq1) by [about 1.05](#theory-6.1.3-p21).

| Question | What to check |
| --- | --- |
| Can the particle pass its peak? | Compare the air’s maximum with the need. Check close calls with the model. |
| Did it pass? | Look for `largest` above 1 in the particle table. |
| Is it still a growing drop at 100 m? | Check that `end` exceeds 1 and the last step shows growth. |

<a id="theory-6.1.3-p39"></a>
Try a 75 nm dry particle. Replace the first entry in `test_radius` with `75e-9` and add `(0.26, 1000, 0.61)` to the runs. The fit gives 0.115%, about 34% above the need of 0.086%. Even the modeled maximum of 0.106% exceeds that need. Yet the particle reaches 1.97 times its critical radius and falls back to 0.67 by 100 m. A margin above the peak cannot decide the final size.

### What the growth law leaves out

<a id="theory-6.1.3-p20"></a>
Very small drops grow more slowly than the continuum law in the listing predicts, because [the surface and the last steps through the air](../thermodynamics/condensation-kinetics.md#theory-4.4.1-p8) hinder the vapor. Particula’s single-water CPU parcel can [include resistance to vapor and heat transfer](../../guide/processes/parcels.md#slow-vapor-and-heat-transfer-at-small-drops). If every vapor molecule that strikes a drop sticks, [the correction below](#theory-6.1.3-eq10) cuts the diffusivity of vapor to 34% at a wet radius of 0.1 µm. At the same driving supersaturation, the drop grows at 33% of the uncorrected rate. If only one molecule in ten sticks, that falls to 12%. The equilibrium peak stays put. Slower uptake also leaves more vapor in the air, so the parcel maximum can rise. How far it rises depends on the whole population.

<a id="theory-6.1.3-p43"></a>
To test the 50 nm particle, add `(0.5, 1000, 0.61)` to the runs in the listing. The air reaches 0.145% supersaturation. Repeat with `mass_accommodation=0.1` and `thermal_accommodation=1.0` in `run_parcel`. The maximum rises to 0.187%. The particle reaches 1.54 times its final critical radius, then shrinks to 0.64 times that radius by 100 m. Use `largest` and `end` for this comparison. The time bound in `limit s` assumes the original constant growth coefficient and does not apply to the corrected run.

<a id="theory-6.1.3-p41"></a>
We ran a separate calculation with 1,000 particles per cm³ and $\kappa=0.61$. At 0.5 and 3 m s⁻¹, the correction raised the maximum by about 8% and 11% when every molecule stuck, or 29% and 39% when one in ten stuck. These are sensitivity tests with full heat exchange. A textbook’s figure of a similar parcel, read by eye, shows maxima somewhat more than twice ours, and fewer droplets [[4]](#lm "Lohmann & Mahrt (2026) · §8.1.6, p. 253, Fig. 8.6 · Modeled highest supersaturation at two updrafts, read by eye from the figure."). That difference is unexplained. We have not established whether the correction omitted from the listing contributes to it.

<a id="theory-6.1.3-p35"></a>
How far, then, can the verdicts be trusted? Ask what happens if the true maximum is 2.5 times ours, a little more than the gap to the textbook’s figure, and nothing else changes. For the 50 nm particle with 1,000 particles per cm³, this leaves the comparison with the peak unchanged. At 0.05 m s⁻¹ the maximum would have to rise by a factor of $0.157/0.055\approx2.9$. At 1 m s⁻¹ it already exceeds the need, but slower uptake could still delay growth. The Particula listing uses uncorrected growth throughout. In the following cases even the comparison with the peak could change.

- 50 nm: 0.05 m s⁻¹ with 500 particles per cm³ and 1 m s⁻¹ with $\kappa=0.10$.
- 100 nm: 0.05 m s⁻¹ with 1,000 particles per cm³.
- 20 nm: 3 m s⁻¹ with 1,000 particles per cm³, and 1 or 2 m s⁻¹ with 500.

<a id="theory-6.1.3-p40"></a>
Both particles that [return to haze](#theory-6.1.3-p38) already experience air above their peaks. Multiplying the maximum alone tells us nothing about how long they grow. The textbook’s smaller number of droplets is a second disagreement, which a higher maximum by itself would not produce, and we have not resolved it.

<details class="theory-proof">
<summary>Show full derivation · Slower vapor and heat flow near small drops</summary>

<a id="theory-6.1.3-p26"></a>
For this sensitivity test we set the vapor and thermal jump lengths to zero. The correction replaces $D_\text{vap}$ and $K$ in [Equation 6.1.3.6](#theory-6.1.3-eq6) with smaller values that depend on drop radius [[3]](#sp "Seinfeld & Pandis (2016) · §17.3, p. 723, Eq. 17.45, and p. 726, Eqs. 17.54–17.55 · Diffusivity and conductivity corrected for gas-kinetic effects near small drops, written with diameters.").

<a id="theory-6.1.3-eq10" tabindex="-1"></a>
[Equation 6.1.3.10](#theory-6.1.3-eq10) · Transport coefficients near a small drop

$$
\begin{aligned}
D_\text{vap}'&=\frac{D_\text{vap}}{1+\dfrac{D_\text{vap}}{\alpha r}\sqrt{\dfrac{2\pi}{R_\text{vap}T}}}, \\[4pt]
K'&=\frac{K}{1+\dfrac{K}{r\,\rho_\text{air}c_\text{dry}}\sqrt{\dfrac{2\pi}{R_\text{dry}T}}} .
\end{aligned}
$$

<a id="theory-6.1.3-p30"></a>
For the separate parcel calculation we advanced the [supersaturation budget](#theory-6.1.3-eq1), temperature, pressure and the logarithm of each wet radius together. We used the same starting air and dry distribution as the listing, with 480 equal intervals in log radius spanning five standard deviations on each side of the median. Each class started in equilibrium at 98% relative humidity. We used the transport fits [above](#theory-6.1.3-p11), liquid density 997 kg m⁻³ and a backward differentiation solver with relative tolerance $10^{-7}$. We changed only the transport coefficients between columns, recalculating them at each step.

| Updraft (m s⁻¹) | Maximum without correction | Full sticking | One in ten sticks |
| ---: | ---: | ---: | ---: |
| 0.5 | 0.142% | 0.153% | 0.183% |
| 3 | 0.381% | 0.424% | 0.530% |

<a id="theory-6.1.3-p42"></a>
Here $\alpha$ is the fraction of striking vapor molecules that stick, the [mass accommodation coefficient](../thermodynamics/condensation-kinetics.md#theory-4.4.1-p8) of Section 4.4, and $\rho_\text{air}=p/(R_\text{dry}T)$ is the density of air. The heat flow assumes that every striking air molecule exchanges its heat fully. Setting the vapor jump length to zero keeps the air-path term in [Equation 4.4.1.3](../thermodynamics/condensation-kinetics.md#theory-4.4.1-eq3) at one. At 0.1 µm and full sticking, the Fuchs–Sutugin expression there gives $D_\text{vap}' / D_\text{vap}=0.39$ instead of 0.34. How much does our simpler correction slow the drop itself? Each term in $1/G$ gains a part proportional to $1/r$. Weight the two lengths from the denominators above by the vapor and heat resistances in [Equation 6.1.3.6](#theory-6.1.3-eq6). Their weighted mean $\ell$ (m), written as `length` below, gives $G'/G=1/(1+\ell/r)$. The two choices of $\alpha$ test sensitivity at 288.15 K and 850 hPa.

```python
import numpy as np

temperature, pressure = 288.15, 85000.0  # K, Pa
diffusivity = 2.11e-5 * (temperature / 273.15) ** 1.94 * 101325 / pressure
conductivity = 0.0249  # W/(m K)
density = pressure / (287.05 * temperature)  # kg/m³
# Vapor and heat transfer lengths in m for full exchange.
vapor_length = diffusivity * np.sqrt(2 * np.pi / (461.5 * temperature))
heat_length = conductivity / (density * 1005) * np.sqrt(
    2 * np.pi / (287.05 * temperature)
)
# Weight the lengths by the vapor and heat resistances.
full_length = (2.79 * vapor_length + 6.02 * heat_length) / 8.81
print(f"Full sticking length: {full_length * 1e6:.3f} um")
print("wet um   D'/D   G'/G   G'/G")
print("alpha     1      1     0.1")
for radius in (0.1e-6, 0.3e-6, 1e-6, 5e-6):
    factor = 1 / (1 + vapor_length / radius)
    print(f"{radius * 1e6:4.1f}    {factor:5.2f}", end="")
    for alpha in (1, 0.1):
        length = (2.79 * vapor_length / alpha + 6.02 * heat_length) / 8.81
        print(f"  {1 / (1 + length / radius):5.2f}", end="")
    print()
```

```text
Full sticking length: 0.204 um
wet um   D'/D   G'/G   G'/G
alpha     1      1     0.1
 0.1     0.34   0.33   0.12
 0.3     0.61   0.59   0.29
 1.0     0.84   0.83   0.57
 5.0     0.96   0.96   0.87
```

</details>

<a id="theory-6.1.3-p28"></a>
Return to the two runs with 1,000 particles per cm³. In the Particula model the 50 nm particle stays haze at 0.05 m s⁻¹ and activates at 1 m s⁻¹. The updraft supplies the cooling in both. Can air reach the same state without rising?

<a id="theory-6.1.4"></a>
## 6.1.4 Saturation by isobaric mixing

### Two saturated airs make a supersaturated one

<a id="theory-6.1.4-p1"></a>
Can air become supersaturated without rising? If so, do its drops have time to use it? Mix warm air with cold air at constant pressure. The warm part cools and the cold part warms, yet the mixture gains supersaturation. Your breath does this on a winter day.

<a id="theory-6.1.4-p2"></a>
Take two saturated masses of air, cold at $T_1$ and warm at $T_2$, in K. Let $f$ be the fraction of the mixture’s mass that comes from the warm air. Before condensation, equal heat capacities give a mass-weighted mean temperature. For dilute water vapor at fixed pressure, vapor pressure is approximately proportional to the vapor mass fraction, so it too averages by mass to first order [[4]](#lm "Lohmann & Mahrt (2026) · §5.1, pp. 145–146, Eqs. 5.1 and 5.4–5.5, and Fig. 5.1 · Mass-weighted temperature and humidity, and condensation where the mixing line lies above saturation."). The saturation ratio of the mixture is

<a id="theory-6.1.4-eq1"></a>
[Equation 6.1.4.1](#theory-6.1.4-eq1)

$$
S_\text{mix}=\frac{f\,e_\text{sat}(T_2)+(1-f)\,e_\text{sat}(T_1)}
{e_\text{sat}\bigl(f\,T_2+(1-f)\,T_1\bigr)} .
$$

<a id="theory-6.1.4-p3"></a>
The numerator lies on a straight line between two points of the saturation curve, the denominator on the curve. Saturation pressure rises ever more steeply with temperature, so the line lies above the curve and the mixture is supersaturated. For equal masses a small difference $\Delta T=T_2-T_1$ gives, with $e_\text{sat}$ and its second derivative taken at the mean temperature,

<a id="theory-6.1.4-eq2"></a>
[Equation 6.1.4.2](#theory-6.1.4-eq2)

$$
s_\text{mix}\approx\frac{(\Delta T)^2}{8}\,
\frac{1}{e_\text{sat}}\frac{d^2e_\text{sat}}{dT^2} .
$$

<a id="theory-6.1.4-p4"></a>
At 10 °C the last two factors together are $3.95\times10^{-3}$ K⁻². The 0.30% of our held air then needs a difference of only 2.47 K.

| Equal masses at | Mixture (°C) | $S_\text{mix}$ |
| --- | ---: | ---: |
| 8.77 and 11.23 °C | 10 | 1.0030 |
| 0 and 20 °C | 10 | 1.20 |

<a id="theory-6.1.4-p5"></a>
The 20% in the second row is a pre-condensation estimate. How much a drop experiences depends on how fast the air mixes and the drops consume vapor. Even masses below saturation can mix to a state above it [[4]](#lm "Lohmann & Mahrt (2026) · §5.1, pp. 146–147, Fig. 5.1 and worked example · Two masses below saturation mix to a state above it.").

<details class="theory-proof">
<summary>Show full derivation · Why the line lies above the curve</summary>

<a id="theory-6.1.4-p6"></a>
Mixing conserves water and, at constant pressure with no heat exchanged, enthalpy. With equal heat capacities the second gives $T=fT_2+(1-f)T_1$. Vapor pressure is nearly proportional to the mixing ratio when $e\ll p$, so it averages in the same way. For the curve, differentiate Clausius–Clapeyron, $de_\text{sat}/dT=e_\text{sat}L/(R_\text{vap}T^2)$, once more. $\Delta c=2336$ J kg⁻¹ K⁻¹ is the fall of latent heat per kelvin from [§1.4](../thermodynamics/hydrostatic-balance.md#theory-1.4.3-eq2).

<a id="theory-6.1.4-eq3" tabindex="-1"></a>
[Equation 6.1.4.3](#theory-6.1.4-eq3) · Curvature of the saturation curve

$$
\frac{1}{e_\text{sat}}\frac{d^2e_\text{sat}}{dT^2}
=\frac{1}{T^2}\left[\left(\frac{L}{R_\text{vap}T}\right)^2
-\frac{2L}{R_\text{vap}T}-\frac{\Delta c}{R_\text{vap}}\right] .
$$

<a id="theory-6.1.4-p7"></a>
At 10 °C, $L/(R_\text{vap}T)$ is about 19, so the bracket is positive and the curve bends upward. Expand $e_\text{sat}$ to second order about the mean temperature. At $T\pm\Delta T/2$ the first-order terms cancel in the average.

<a id="theory-6.1.4-eq4" tabindex="-1"></a>
[Equation 6.1.4.4](#theory-6.1.4-eq4) · Average of two points on the curve

$$
\begin{aligned}
\frac{e_\text{sat}(T_2)+e_\text{sat}(T_1)}{2}
&\approx e_\text{sat}(T) \\
&\quad{}+\frac{(\Delta T)^2}{8}\frac{d^2e_\text{sat}}{dT^2} .
\end{aligned}
$$

<a id="theory-6.1.4-p8"></a>
Divide by $e_\text{sat}(T)$ and subtract one to recover [Equation 6.1.4.2](#theory-6.1.4-eq2). For the 0 and 20 °C pair the expansion gives an excess $s_\text{mix}\approx0.197$. Adding one gives the saturation ratio $S_\text{mix}\approx1.197$, compared with 1.201 from [Equation 6.1.4.1](#theory-6.1.4-eq1).

</details>

### Enough supersaturation, too little time

<a id="theory-6.1.4-p9"></a>
Turbulent mixing makes supersaturation in patches that come and go. How long must one last for a drop to reach its critical radius? Until then, $s_\text{eq}$ never exceeds $s_\text{c}$. Replace it by $s_\text{c}$ in [Equation 6.1.3.4](#theory-6.1.3-eq4), start from zero size and integrate. In steady air with $s>s_\text{c}$, the time $t_\text{c}$ to reach the critical radius is, by this growth law, at most

<a id="theory-6.1.4-eq5"></a>
[Equation 6.1.4.5](#theory-6.1.4-eq5)

$$
t_\text{c}<\frac{r_\text{c}^2}{2G\,(s-s_\text{c})} .
$$

<a id="theory-6.1.4-p10"></a>
For air held at 0.30%, 25 °C and 1,000 hPa, use the uncorrected value $G=1.42\times10^{-10}$ m² s⁻¹ from [Equation 6.1.3.6](#theory-6.1.3-eq6). Our 50 nm particle reaches its critical radius within about 0.51 s. With slower uptake the [corrected bound](#theory-6.1.4-eq6) rises to 0.92 s for full sticking and 1.74 s for $\alpha=0.1$. The air stays above its curve, so it keeps growing and is activated.

<a id="theory-6.1.4-p20"></a>
If only $s$ varies, average its excess over the peak over one uninterrupted interval above it. In a cooling parcel the peak and $G$ also change, so this gives an estimate. In the parcel at 1 m s⁻¹ with 1,000 particles per cm³ that average is 0.030%, measured from the need of 0.157%. The critical radius there is 460 nm and the model’s own $G$ is $1.10\times10^{-10}$ m² s⁻¹. The limit is then about 3 s and the air stays above the need for 10.8 s, so we expect the particle to reach its critical radius. That it also stays beyond it is a result of [the model run](#theory-6.1.3-p23), not of the limit.

<a id="theory-6.1.4-p11"></a>
So the limit answers one question only, and in one direction. With a fixed curve and constant, uncorrected growth coefficient, one interval above the peak longer than the limit guarantees passage. Air that lasts less long may or may not. Neither tells whether the particle stays there once the supersaturation falls. The [second table of the parcel](#theory-6.1.3-p37) has an example of each:

- The 50 nm particle at 0.7 m s⁻¹ has 6.8 s against a limit of about 10 s. It passes its critical radius anyway, then returns to haze.
- The 100 nm particle at 0.05 m s⁻¹ with 500 particles per cm³ has 116 s against a limit of 101.5 s. It passes its critical radius and returns to haze. Slower uptake could lengthen the crossing time even if we held the air history fixed.

<a id="theory-6.1.4-p17"></a>
Can a particle have too little time even to get that far? A wind tunnel called LACIS-T mixes warm and cold saturated air around sodium chloride particles of selected size [[6]](#nied "Niedermeier et al. (2020) · §2, p. 2017, and §5.2, pp. 2026–2027 · Supersaturation by mixing, temperatures and humidity of the two streams, and dry particle diameters."). The authors’ simulation gives a mean supersaturation of 1.5% for about 0.5 s [[6]](#nied "Niedermeier et al. (2020) · §5.2, p. 2027, and Fig. 11, p. 2028 · Simulated mean humidity, critical wet diameters, activation at 80 cm and the time available."). They compare measured drop sizes with critical sizes. This is indirect evidence, because the sizes alone could not separate activated drops from large haze [[6]](#nied "Niedermeier et al. (2020) · §5.2, pp. 2027–2028 · Measured sizes alone do not separate activated from unactivated drops.").

| Dry radius (nm) | Critical radius (µm) | Limit (s) | Corrected limit ($\alpha=0.1$, s) | Uncorrected times for saturated and nearly dry starts (s) | Reported by the authors after about 0.5 s |
| ---: | ---: | ---: | ---: | ---: | --- |
| 50 | 0.62 | 0.14 | 0.48 | 0.09–0.12 | most activated |
| 100 | 1.75 | 1.1 | 1.99 | 0.71–0.99 | most activated |
| 150 | 3.21 | 3.6 | 5.24 | 2.4–3.4 | most did not |
| 200 | 4.95 | 8.5 | 10.98 | 5.6–8.1 | most did not |

<a id="theory-6.1.4-p16"></a>
The table gives times to reach the critical radius in steady air at 1.5%, 12 °C and 1000 hPa. Only the corrected limit includes slower uptake. The calculations use $G=9.74\times10^{-11}$ m² s⁻¹, $\sigma$ and $\rho$ as in [6.1.1](#theory-6.1.1-p4), and $\kappa=1.12$ for sodium chloride [[1]](#pk "Petters & Kreidenweis (2007) · p. 1965, Table 1, NaCl, growth-factor-derived mean · Fitted value of κ for sodium chloride."). We use this value, fitted to measured growth, because it comes within about 2% of the critical sizes the authors give. The same table’s activation-derived value is 1.28. Dry radii are half the authors’ diameters. The growth times integrate [Equation 6.1.3.4](#theory-6.1.3-eq4) from two starting sizes, because we do not know the wet size at which the particles entered the mixed air. The longer time starts from a nearly dry particle. The shorter one starts from a haze drop in balance with exactly saturated air, 1.0 µm in radius for the 100 nm particle.

<details class="theory-proof">
<summary>Show the calculation · Growth coefficient, limits and growth times</summary>

<a id="theory-6.1.4-p18"></a>
The `corrected limit s` column tests slower uptake with $\alpha=0.1$ and full heat exchange. With the [weighted length](#theory-6.1.3-p42) in the correction, the time integral contains $r+\ell$ in place of $r$. Integrating from zero to $r_\text{c}$ gives the corrected bound in steady air above the peak.

<a id="theory-6.1.4-eq6" tabindex="-1"></a>
[Equation 6.1.4.6](#theory-6.1.4-eq6) · Time bound with slower uptake

$$
t_\text{c}<\frac{r_\text{c}^2}{2G(s-s_\text{c})}
\left(1+\frac{2\,\ell}{r_\text{c}}\right) .
$$

<a id="theory-6.1.4-p21"></a>
With the same air history but slower uptake, even the time comparison can reverse. At full sticking the [weighted length](#theory-6.1.3-p42) is about 0.204 µm. For a critical radius of 1.30 µm the [corrected bound](#theory-6.1.4-p18) becomes $101.5(1+2\times0.204/1.30)\approx133$ s. The 116 s interval would then be inconclusive.

<a id="theory-6.1.4-p19"></a>
The code computes $G$ from the fits [listed above](#theory-6.1.3-p11), then the limit and the two growth times for each particle. Try `supersaturation = 0.001` (0.10%). The 50 nm seed needs about 0.118%, so the code skips the time integral for that seed. At or below the peak there is no finite crossing time from haze in steady air.

```python
import numpy as np

kappa, supersaturation = 1.12, 0.015  # sodium chloride, 1.5%


def growth_and_length(temperature, pressure, alpha):
    """Return G (m²/s) and weighted length (m) for T in K and p in Pa."""
    warmer = temperature - 273.15  # K above the reference
    latent = 2.501e6 - 2336 * warmer  # J/kg
    saturation = 611.2 * np.exp(
        (
            (2.501e6 + 2336 * 273.15) * (1 / 273.15 - 1 / temperature)
            - 2336 * np.log(temperature / 273.15)
        )
        / 461.5
    )  # Pa, saturation vapor pressure
    diffusivity = 2.11e-5 * (temperature / 273.15) ** 1.94 * 101325 / pressure
    conductivity = 4.1868e-3 * (5.69 + 0.0168 * warmer)  # W/(m K)
    vapor_term = 461.5 * temperature / (saturation * diffusivity)
    heat_term = latent / (conductivity * temperature)
    heat_term *= latent / (461.5 * temperature) - 1
    density = pressure / (287.05 * temperature)
    vapor_length = diffusivity * np.sqrt(2 * np.pi / (461.5 * temperature)) / alpha
    heat_length = conductivity / (density * 1005) * np.sqrt(
        2 * np.pi / (287.05 * temperature)
    )
    total = vapor_term + heat_term
    length = (vapor_term * vapor_length + heat_term * heat_length) / total
    return 1 / (997 * total), length


for alpha in (1.0, 0.1):
    held, length = growth_and_length(298.15, 100000, alpha)
    bound = (467e-9)**2 / (2 * held * (0.003 - 0.00150))
    corrected = bound * (1 + 2 * length / 467e-9)
    print(f"25 C, alpha {alpha}: G {held:.3g}, limits {bound:.2f} and {corrected:.2f} s")
print(f"G, 15 C and 850 hPa:  {growth_and_length(288.15, 85000, 1)[0]:.3g} m2/s")
temperature, pressure = 285.15, 100000  # K, Pa in the tunnel
growth, length = growth_and_length(temperature, pressure, 0.1)
print(f"G, {temperature - 273.15:g} C and {pressure / 100:g} hPa: {growth:.3g} m2/s")
kelvin_radius = 2 * 0.072 * 0.01801528 / (8.314463 * temperature * 997)  # m

print("dry nm  critical um  limit s  from dry s  from saturated s  corrected limit s")
for dry in (50e-9, 100e-9, 150e-9, 200e-9):  # m
    wet = dry * np.geomspace(1.0001, 200.0, 200001)  # m
    activity = (wet**3 - dry**3) / (wet**3 - (1 - kappa) * dry**3)
    balance = activity * np.exp(kelvin_radius / wet) - 1
    peak = np.argmax(balance)
    if peak == 0 or peak == len(wet) - 1:
        raise ValueError("Resolve the peak inside the wet radius grid")
    if supersaturation <= balance[peak]:
        print(f"{dry * 1e9:6.0f}  no crossing from haze in steady air")
        continue
    limit = wet[peak] ** 2 / (2 * growth * (supersaturation - balance[peak]))
    times = []
    for first in (0, np.argmax(balance >= 0)):  # nearly dry, or s_eq = 0
        path = slice(first, peak + 1)
        slowness = wet[path] / (growth * (supersaturation - balance[path]))
        times.append(np.trapezoid(slowness, wet[path]))  # s
    print(
        f"{dry * 1e9:6.0f}  {wet[peak] * 1e6:11.2f}  {limit:7.2f}"
        f"  {times[0]:10.2f}  {times[1]:16.2f}"
        f"  {limit * (1 + 2 * length / wet[peak]):17.2f}"
    )
```

```text
25 C, alpha 1.0: G 1.42e-10, limits 0.51 and 0.92 s
25 C, alpha 0.1: G 1.42e-10, limits 0.51 and 1.74 s
G, 15 C and 850 hPa:  1.14e-10 m2/s
G, 12 C and 1000 hPa: 9.74e-11 m2/s
dry nm  critical um  limit s  from dry s  from saturated s  corrected limit s
    50         0.62     0.14        0.12              0.09               0.48
   100         1.75     1.08        0.99              0.71               1.99
   150         3.21     3.59        3.37              2.39               5.24
   200         4.95     8.46        8.06              5.63              10.98
```

</details>

<a id="theory-6.1.4-p12"></a>
In steady air the limit would settle only the 50 nm row. Allowing just one in ten vapor molecules to stick raises its bound from 0.14 to 0.48 s, barely within the available 0.5 s. The same correction raises the 100 nm bound from 1.08 to 1.99 s. These are upper limits, not predicted travel times. For the two largest even the faster growth takes several times too long, and most did not activate, although the air was far above their peaks. The 100 nm row is not explained. Most of those particles activated, yet at a steady 1.5% our growth law needs 0.7 to 1.0 s. The real humidity was not steady. In the simulation the relative humidity fluctuates with a standard deviation of about 4% [[6]](#nied "Niedermeier et al. (2020) · §5.2, p. 2028 · Simulated fluctuation of relative humidity."), more than the mean supersaturation itself, and we have not modeled that. For the larger particles the authors give the same reason as we do, too little time. They estimate that activation would need several tens of seconds, far longer than our times, and we cannot explain the difference [[6]](#nied "Niedermeier et al. (2020) · §5.2, p. 2027 · Time available and time the authors estimate for activation of the larger particles.").

<a id="theory-6.1.4-p15"></a>
Mixing, then, can supersaturate air without lifting it, but a low peak is no help to a particle whose critical radius is too large to reach in time.

### Back to the two particles: one answer per air

<a id="theory-6.1.4-p13"></a>
In air held at 0.30%, the 50 nm particle becomes a droplet and the 20 nm particle stays haze. In the modeled cloud, the same 50 nm particle needs the stronger updraft. For another particle starting as haze on the small-radius side of its peak, ask three questions in order.

1. Does the highest supersaturation of the air exceed the particle’s peak? If not, it stays haze.
2. Does the air stay above the peak long enough to reach the critical radius? For a fixed curve and constant, uncorrected growth coefficient, a single interval longer than [the limit](#theory-6.1.4-eq5) suffices. Otherwise integrate the growth law.
3. Does it keep growing after it crosses? In air held above the peak it does. As supersaturation falls, check the drop’s size and whether it is still growing at the height of interest. The [three checks](#theory-6.1.3-p34) separate a high enough maximum from passage and continued growth. For the direction of growth, check the last steps of the trajectory or the sign of [the growth rate](#theory-6.1.3-eq4).

> A particle activates when the supersaturation of the air exceeds the peak of its curve for long enough to carry it past its critical radius and keep it growing. Dry size and composition set that peak, while updraft or mixing supplies the supersaturation and all the drops together use it up.

[Section 6.2](droplet-spectra-warm-rain.md#theory-6.2) follows the activated drops and asks which cloud makes drizzle first. For particles that stay airborne, compare how fast different sizes [settle and reach dry ground](dry-deposition.md#theory-6.5.3-p1).

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="pk"></a>
[1] M. D. Petters and S. M. Kreidenweis (2007). “A single parameter representation of hygroscopic growth and cloud condensation nucleus activity.” *Atmospheric Chemistry and Physics* 7, 1961–1971. [doi:10.5194/acp-7-1961-2007](https://doi.org/10.5194/acp-7-1961-2007). p. 1962, Eqs. 1, 2 and 6, p. 1964, Eq. 10, and Table 1, p. 1965. The paper uses diameters. Return to [the definition of κ](#theory-6.1.1-p2), [the value for ammonium sulfate and the curve](#theory-6.1.1-p3), [the range of the dilute formula](#theory-6.1.2-p13) or [the value for sodium chloride](#theory-6.1.4-p16).

<a id="bat"></a>
[2] K. Gorkowski, T. C. Preston and A. Zuend (2019). “Relative-humidity-dependent organic aerosol thermodynamics via an efficient reduced-complexity model.” *Atmospheric Chemistry and Physics* 19, 13383–13407. [doi:10.5194/acp-19-13383-2019](https://doi.org/10.5194/acp-19-13383-2019). §5.3, Fig. 9b. [Return to the effect of dilution](#theory-6.1.1-p12).

<a id="sp"></a>
[3] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §17.1.3, pp. 713–716, Eqs. 17.12–17.26, §17.3, pp. 723–726, Eqs. 17.45 and 17.54–17.55, §17.4, pp. 728–729, Eqs. 17.57–17.62, and §17.5, p. 732, Fig. 17.15. The Köhler equations use diameters. Return to [the dilute curve](#theory-6.1.1-p5), [the peak](#theory-6.1.2-p1), [the two branches](#theory-6.1.2-p10), [measured particles](#theory-6.1.2-p15), [the supersaturation budget](#theory-6.1.3-p2) or [the small-drop correction](#theory-6.1.3-p26).

<a id="lm"></a>
[4] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds: From the Microscale to Climate*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §5.1, pp. 145–147, Eqs. 5.1–5.5 and Fig. 5.1, §7.5, p. 226, Eq. 7.31, §8.1.3, pp. 247–249, Eqs. 8.23–8.30, §8.1.5, p. 251, Eqs. 8.32–8.34, and §8.1.5–8.1.6, pp. 251–254, Figs. 8.5–8.6. The equations use radii. Return to [the peak](#theory-6.1.2-p1), [the supersaturation budget](#theory-6.1.3-p2), [the growth law](#theory-6.1.3-p7), [the transport coefficients](#theory-6.1.3-p11), [the parcel case](#theory-6.1.3-p16), [the book’s figure](#theory-6.1.3-p41), [the mixture](#theory-6.1.4-p2) or [mixing below saturation](#theory-6.1.4-p5).

<a id="rose"></a>
[5] D. Rose, S. S. Gunthe, E. Mikhailov, G. P. Frank, U. Dusek, M. O. Andreae and U. Pöschl (2008). “Calibration and measurement uncertainties of a continuous-flow cloud condensation nuclei counter (DMT-CCNC): CCN activation of ammonium sulfate and sodium chloride aerosol particles in theory and experiment.” *Atmospheric Chemistry and Physics* 8, 1153–1179. [doi:10.5194/acp-8-1153-2008](https://doi.org/10.5194/acp-8-1153-2008). §3.7.2, p. 1167. [Return to the uncertainty of a constant κ](#theory-6.1.2-p15).

<a id="nied"></a>
[6] Dennis Niedermeier, Jens Voigtländer, Silvio Schmalfuß, Daniel Busch, Jörg Schumacher, Raymond A. Shaw and Frank Stratmann (2020). “Characterization and first results from LACIS-T: a moist-air wind tunnel to study aerosol–cloud–turbulence interactions.” *Atmospheric Measurement Techniques* 13, 2015–2033. [doi:10.5194/amt-13-2015-2020](https://doi.org/10.5194/amt-13-2015-2020). §2, p. 2017, and §5.2, pp. 2026–2028, Fig. 11. Return to [the tunnel, its particles and what the sizes can show](#theory-6.1.4-p17) or [the authors’ explanation](#theory-6.1.4-p12).
