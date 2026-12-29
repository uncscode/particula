---
theorySection: true
theorySymbols:
  g: local-growth-factor@theory-10.19.1-p2
  D: diameter@theory-10.19.1-p2
  S: local-saturation-ratio@theory-10.19.1-p4
  a: local-water-activity@theory-10.19.1-p4
  V: local-particle-volume@theory-10.19.1-p5
  κ: local-hygroscopicity-parameter@theory-10.19.1-p5
  A: local-kelvin-length@theory-10.19.1-p7
  σ: local-surface-tension@theory-10.19.1-p7
  M: local-molar-mass@theory-10.19.1-p7
  R: local-molar-gas-constant@theory-10.19.1-p7
  T: local-temperature@theory-10.19.1-p7
  ρ: local-material-density@theory-10.19.1-p7
  τ: local-response-time@theory-10.19.2-p14
  δ: local-diffusivity@theory-10.19.2-p13
  L: local-latent-heat@theory-10.19.2-p14
  k: local-thermal-conductivity@theory-10.19.2-p14
  π: local-circle-constant@theory-10.19.2-p19
  F: local-completed-uptake-fraction@theory-10.19.2-p21
  t: local-time@theory-10.19.2-p14
  c: local-mass-concentration@theory-10.19.2-p13
  r: local-distance-from-center@theory-10.19.2-p21
  u: local-scaled-deficit@theory-10.19.2-p22
  n: local-mode-number@theory-10.19.2-p22
  f: local-transition-factor@theory-10.19.2-p13
  m: local-particle-mass@theory-10.19.2-p34
  α: local-accommodation-coefficient@theory-10.19.2-p12
  w: local-mean-molecular-speed@theory-10.19.2-p15
  H: local-vaporization-enthalpy@theory-10.19.2-p36
  χ: local-shape-factor@theory-10.19.1-p28
  C: local-slip-correction@theory-10.19.1-p32
  λ: local-mean-free-path@theory-10.19.1-p35
description: Find out why two salt particles in the same humid air can differ in size, then work out what a humidified or heated size measurement can and cannot tell you.
---

# 10.19 Hygroscopic growth and volatility measurements

<a id="theory-10.19"></a>
<a id="theory-10.19-fig1"></a>
![Two ammonium sulfate particles sit in the same air at 60% relative humidity. The one that came from dry air is an angular crystal 100 nm across. The one that came from 90% relative humidity is a round solution drop about 121 nm across by calculation. A dashed line at 100 nm shows how far the drop rises above the crystal.](../../images/hygroscopic-growth/toc.svg)

<a id="theory-10.19-p1"></a>
Two particles of ammonium sulfate each measured 100 nm across when dry. Now they sit in the same air, at 60% *relative humidity* (RH). That means the water vapor pressure is 60% of the value in balance with a flat surface of pure water. One came from dry air and is still a 100 nm crystal, because this salt does not dissolve until about 80% RH. The other came from 90% RH and is a solution drop, about 121 nm across by a first estimate. Does changing humidity reversibly change particle size? It does while the particle stays a solution, has time to respond and loses nothing but water. The crystal breaks the first condition, but air above 80% RH would dissolve it and make it match the drop again. A viscous particle read too soon breaks the second, and a longer wait repairs it. Heat can break the third by driving off material, more of it the higher the *volatility*, or readiness to evaporate. Humidity cannot put that back.

<a id="theory-10.19-p2"></a>
The 121 nm is an estimate for a *compact* sphere, one with no voids or irregular shape, for which we hold the hygroscopicity parameter κ fixed as humidity changes. A measured loop will suggest about 5 nm more for such a sphere. Most humidified readings are taken near 90% RH, where they cannot tell our two particles apart. The same estimate makes both of them drops of 174 nm. The instruments infer size from the drag of the air, so an irregular dry crystal reads larger than its salt warrants and seems to grow less. This section measures the change on humidifying and on heating, corrects it for dry shape, and shows [how to tell which of the three conditions failed](#theory-10.19.2-p27).

## Knowledge graph

<a id="theory-10.19-fig2"></a>
<img src="../../images/hygroscopic-growth/graph.svg" width="400" alt="Concept map of what sets a particle’s size after conditioning, the quantity at the center. Two ammonium sulfate particles sit at 60% relative humidity, a crystal of 100 nm and a solution drop of about 121 nm by calculation. Composition decides whether a particle can crystallize and sets how much water a solution takes up at this humidity. The sizes are read as mobility diameters, which dry shape biases. Humidity history, marked as the place to start, selects the phase state, crystal or solution, between about 35 and 80% relative humidity for ammonium sulfate. Phase state allows or blocks growth, so one humidity can go with two sizes. Heat removes material that is volatile enough, and composition sets what can leave through its vapor pressure. Time in the instrument sets how much leaves during heating, limits how closely the size approaches its final value, and decides whether drying is completed. A viscous phase needs more of that time.">

<a id="theory-10.19-p3"></a>
*Conditioning* means holding a particle at a set humidity or temperature before it is sized. Start at humidity history and follow the heavy arrows. Between about 35 and 80% RH, history selects the *phase state* of ammonium sulfate, which here means crystal or solution, and only the solution grows. Composition decides whether a particle can crystallize at all, how much water its solution holds and what heating can remove. We will write the water uptake as one number, κ. Now start again at time in the instrument. It decides whether drying finishes, how far water gets into a viscous particle and how much vapor leaves a heated one. Heat changes the size by removing material. Raise the humidity to 90% and history no longer matters for this salt, but time and heat still do. The sizes themselves are [mobility diameters](#theory-10.19.1-p1), inferred from drag and biased by dry shape. How do we measure one?

<a id="theory-10.19.1"></a>
## 10.19.1 HTDMA and growth factors

### What does the second classifier add?

<a id="theory-10.19.1-p1"></a>
A *differential mobility analyzer* (DMA) is a size classifier. It passes charged particles within a narrow range of [electrical mobility](../properties/electrical-mobility.md#theory-3.6.3-eq1), their drift speed per unit electric field. We report the result as a [mobility diameter](../properties/equivalent-diameters.md#theory-3.4.2-p10), the diameter of a sphere that air slows equally. The conversion assumes one charge per particle. Put two DMAs in series with a humidifier between them and you have a *humidified tandem differential mobility analyzer*, or HTDMA. The first DMA [selects a dry size](mobility-scans.md#theory-10.7.1-p3). The second scans the sizes that come out of the humidifier, while a counter records how many particles arrive at each one [[1]](#uin "Uin (2024) · §4.0, p. 1 · One DMA selects a dry size, the second scans the humidified sizes and a particle counter counts them."). Most of the field data in one review were taken at 90% RH [[2]](#swietlicki "Swietlicki et al. (2008) · P. 439 · Most of the reviewed data were acquired at 90% RH, some as low as 80%.").

<a id="theory-10.19.1-p2"></a>
Let $D_\text{dry}$ be the diameter selected and $D_\text{wet}$ the diameter found after humidifying, both in m. Their ratio is the *growth factor* $g$, a pure number.

<a id="theory-10.19.1-eq1"></a>
[Equation 10.19.1.1](#theory-10.19.1-eq1)

$$
g=\frac{D_\text{wet}}{D_\text{dry}} .
$$

<a id="theory-10.19.1-p3"></a>
We select 100 nm throughout. A real selection is a narrow band, and it also admits [larger particles that carry more than one charge](../properties/equivalent-diameters.md#theory-3.4.2-p11). The resulting error in $g$ is probably small for ambient particles below 400 nm, but it can matter more for the narrow size distributions common in laboratories [[2]](#swietlicki "Swietlicki et al. (2008) · §2.3.2, p. 437 · Multiply charged particles in the selected sample and when they matter."). The second DMA also has a finite width. It smears and skews the distribution of growth factors, so that distribution has to be recovered by an inversion [[3]](#gysel "Gysel et al. (2009) · Abstract and §1, accepted manuscript pp. 1–2 and 4 · The measured distribution as a skewed and smoothed version of the true one."). We leave both effects aside and follow one sharp peak of particle number against size.

### What sets the wet size?

<a id="theory-10.19.1-p4"></a>
At 90% RH our salt crystal has dissolved, and the particle is a drop of solution. It stops growing when its water is in balance with the vapor. [Section 4.1](../thermodynamics/vapor-pressure.md#theory-4.1.3-eq1) split that balance in two. The [water activity](../thermodynamics/vapor-pressure.md#theory-4.1.2-eq1) $a$ describes the solution. It is the vapor pressure over a flat surface of that solution, divided by the value for pure water. The *Kelvin factor* describes curvature, which raises the vapor pressure a small drop needs. Their product must equal the [saturation ratio](../thermodynamics/vapor-pressure.md#theory-4.1.1-eq1) $S$ of the air, which is RH written as a fraction.

<a id="theory-10.19.1-p5"></a>
How far does the salt lower the activity? We need one number that says how much water a given dry volume holds at a given activity. Let $V_\text{s}$ be the volume of dry material and $V_\text{w}$ the volume of water taken up, both in m³. The *hygroscopicity parameter* $\kappa$ is defined by $1/a=1+\kappa V_\text{s}/V_\text{w}$ [[4]](#pk "Petters & Kreidenweis (2007) · p. 1962, Eq. 2 · Definition of κ from dry volume, water volume and water activity."). At the same water activity and dry volume, twice the $\kappa$ means twice the water volume. A fit to growth below saturation can differ from a [fit to droplet activation](../clouds/kohler-activation.md#theory-6.1.1-p3). We use $\kappa=0.53$ for ammonium sulfate, the mean value derived from growth-factor measurements [[4]](#pk "Petters & Kreidenweis (2007) · Table 1, p. 1965 · Growth-factor-derived mean of 0.53, range 0.33–0.72.").

<a id="theory-10.19.1-p6"></a>
Suppose the dry and wet particles are both compact spheres. For such a sphere the mobility and geometric diameters agree, so the reading gives the volume. Suppose also that all the salt is dissolved and at equilibrium with the vapor, that the volumes of salt and water add, and that only water moves in or out. The water then occupies $g^3-1$ times the dry volume. A length $A$ sets the strength of the curvature effect [[4]](#pk "Petters & Kreidenweis (2007) · p. 1962, Eq. 6 · Saturation ratio over a drop from its wet and dry diameters. We rewrite it with the growth factor."). The balance becomes

<a id="theory-10.19.1-eq2"></a>
[Equation 10.19.1.2](#theory-10.19.1-eq2)

$$
S=\frac{g^3-1}{g^3-1+\kappa}\,
\exp\!\left(\frac{A}{g\,D_\text{dry}}\right),\qquad
A=\frac{4\sigma M_\text{w}}{RT\rho_\text{w}} .
$$

<a id="theory-10.19.1-p7"></a>
The fraction is the water activity and the exponential is the Kelvin factor. The *Kelvin length* $A$ goes with diameters, so it is [twice the Kelvin radius](../thermodynamics/vapor-pressure.md#theory-4.1.3-p18) of Section 4.1. We take the surface tension $\sigma=0.072$ N m⁻¹ and density $\rho_\text{w}=997$ kg m⁻³ of pure water, its molar mass $M_\text{w}=0.018015$ kg mol⁻¹ and a temperature $T=298.15$ K. With the molar gas constant $R=8.314$ J mol⁻¹ K⁻¹, these give $A=2.10$ nm. We keep additive volumes throughout. Any error in them is folded into $\kappa$, because $\kappa$ is fitted to measured sizes. Later parts drop the other assumptions one at a time.

<a id="theory-10.19.1-p8"></a>
Near 90% RH a small change in activity goes with a large change in water, so even the slight curvature of a 100 nm drop matters. At $S=0.90$ and $D_\text{dry}=100$ nm the solution is $g=1.738$, a wet diameter of 173.8 nm. The drop then holds about 4.25 times its dry volume in water, and its Kelvin factor of 1.0121 leaves a water activity of only 0.889. Without curvature we would predict a growth factor of 1.794, so a 1.2% change in vapor pressure moves the size by 3%.

<a id="theory-10.19.1-p9"></a>
For each RH below 100% this equation has one solution, whichever way the humidity arrived. That is why a drop can retrace its steps. Take the RH from 90 to 85% and back, and the calculated diameter of our compact sphere goes from 174 to 155 and back to 174 nm, as long as it stays dissolved, reaches balance and keeps its salt.

<details class="theory-proof">
<summary>Show full derivation · From volumes to a growth factor</summary>

<a id="theory-10.19.1-p10"></a>
Write the volumes of the two spheres and subtract. The factor $\pi/6$ cancels in the ratio. Then put the ratio into the definition of $\kappa$ and solve for the activity.

<a id="theory-10.19.1-eq3" tabindex="-1"></a>
[Equation 10.19.1.3](#theory-10.19.1-eq3) · Water volume and water activity

$$
\begin{aligned}
\frac{V_\text{w}}{V_\text{s}}&=\frac{D_\text{wet}^3-D_\text{dry}^3}{D_\text{dry}^3}=g^3-1, \\[4pt]
\frac{1}{a}&=1+\frac{\kappa}{g^3-1}, \\[4pt]
a&=\frac{g^3-1}{g^3-1+\kappa} .
\end{aligned}
$$

<a id="theory-10.19.1-p11"></a>
Multiply by the [Kelvin factor](../thermodynamics/vapor-pressure.md#theory-4.1.3-eq1) at the wet size. In terms of the wet radius the exponent is $2\sigma M_\text{w}/(RT\rho_\text{w})$ divided by $D_\text{wet}/2$, which equals $A/D_\text{wet}$. Replace $D_\text{wet}$ by $g\,D_\text{dry}$ to recover [Equation 10.19.1.2](#theory-10.19.1-eq2).

<a id="theory-10.19.1-p12"></a>
The right side is zero at $g=1$. It climbs above 1, passes a peak, and falls back toward 1 from above. For any $S$ between 0 and 1 there is therefore one solution, which we find numerically. For a very large particle the Kelvin factor tends to 1 and the activity equals $S$. The equation can then be solved by hand.

<a id="theory-10.19.1-eq4" tabindex="-1"></a>
[Equation 10.19.1.4](#theory-10.19.1-eq4) · Limit without curvature

$$
\begin{aligned}
g_\text{flat}&=\left(1+\frac{\kappa S}{1-S}\right)^{1/3}, \\[4pt]
g_\text{flat}(0.90)&=(1+0.53\times9)^{1/3}=1.794 .
\end{aligned}
$$

</details>

<a id="theory-10.19.1-p13"></a>
Particula supplies the Kelvin factor and the water volume, and its functions take radii. The code divides RH by the Kelvin factor to get the water activity and converts that to a water volume. A root finder then adjusts $g$ until this volume equals $g^3-1$.

```python
import particula as par
from scipy.optimize import brentq

kappa = 0.53
relative_humidity = 0.90
kelvin_radius = par.particles.get_kelvin_radius(
    effective_surface_tension=0.072,  # N/m
    effective_density=997.0,  # kg/m³
    molar_mass=0.018015,  # kg/mol
    temperature=298.15,  # K
)


def volume_error(growth_factor, dry_diameter):
    wet_radius = growth_factor * dry_diameter / 2
    kelvin_term = par.particles.get_kelvin_term(wet_radius, kelvin_radius)
    water_per_dry_volume = par.particles.get_water_volume_from_kappa(
        1.0, kappa, relative_humidity / kelvin_term
    )
    return growth_factor**3 - 1 - water_per_dry_volume


growth_factor = brentq(volume_error, 1.0, 5.0, args=(100e-9,))
print(f"100 nm growth factor: {growth_factor:.3f}")
```

```text
100 nm growth factor: 1.738
```

### What κ does a measured size imply?

<a id="theory-10.19.1-p14"></a>
From the measured hygroscopic growth factor $g$ at a given relative humidity we infer the hygroscopicity parameter $\kappa_\text{HGF}$, written $\kappa$ below. The wet diameter is measured, so the Kelvin factor is known and no root finder is needed.

<a id="theory-10.19.1-eq5"></a>
[Equation 10.19.1.5](#theory-10.19.1-eq5)

$$
a=S\exp\!\left(-\frac{A}{g\,D_\text{dry}}\right),\qquad
\kappa=(g^3-1)\,\frac{1-a}{a} .
$$

<a id="theory-10.19.1-p15"></a>
If we skip the first step and use RH as the activity, our 100 nm salt appears to have $\kappa=0.473$ instead of 0.53. The inversion also requires a dissolved particle. A crystal at 60% RH has $g=1$ and returns $\kappa=0$, which says nothing about its composition. Now suppose a dry particle of 30 nm measures 48.8 nm at 90% RH. Its growth factor is 1.627, well below 1.738. Is it made of something less hygroscopic? Decide before you read the output.

<a id="theory-10.19.1-p16"></a>
Run this block after the first one. To analyze your own particle, change the two diameters and the RH here. The code takes RH as a fraction. The first block assumes 298.15 K (25 °C), so change that too if your humidified air differs.

```python
dry_diameter = 30e-9  # m, measured
wet_diameter = 48.8e-9  # m, measured
relative_humidity = 0.90  # measured, 90% RH

growth_factor = wet_diameter / dry_diameter
kelvin_term = par.particles.get_kelvin_term(wet_diameter / 2, kelvin_radius)
water_per_dry_volume = growth_factor**3 - 1
corrected_kappa = par.particles.get_kappa_from_volumes(
    1.0, water_per_dry_volume, relative_humidity / kelvin_term
)
uncorrected_kappa = par.particles.get_kappa_from_volumes(
    1.0, water_per_dry_volume, relative_humidity
)
print(f"growth factor: {growth_factor:.3f}")
print(f"κ with curvature: {corrected_kappa:.3f}")
print(f"κ without curvature: {uncorrected_kappa:.3f}")
```

```text
growth factor: 1.627
κ with curvature: 0.529
κ without curvature: 0.367
```

<a id="theory-10.19.1-p17"></a>
It is the same salt. We chose 48.8 nm by solving [Equation 10.19.1.2](#theory-10.19.1-eq2) for a 30 nm particle with $\kappa=0.53$, which gives a growth factor of 1.628. Getting 0.53 back, to within the rounding of the diameter, therefore checks only the algebra. A lower growth factor at a smaller size is not, by itself, evidence of a different composition, and skipping the curvature step makes it look like one.

### How far does an RH error move κ?

<a id="theory-10.19.1-p18"></a>
Now let the RH be wrong. One *point* here means one percentage point of RH. If you hold one measured growth factor and doubt the RH, you want the *range of true κ behind the reading*. For our reading of 1.738, that is the $\kappa$ it implies if the true RH was not the displayed 90%. A different question is the *error in the reported κ*. There the particle is our salt, it grows to match the true RH, and we analyze it at 90%.

| True RH, display at 90% | True κ behind g = 1.738 | Our salt’s growth factor | Its reported κ |
| ---: | ---: | ---: | ---: |
| 86% | 0.752 | 1.584 | 0.374 |
| 89% | 0.583 | 1.693 | 0.481 |
| 90% | 0.530 | 1.738 | 0.530 |
| 91% | 0.477 | 1.790 | 0.589 |
| 94% | 0.326 | 2.005 | 0.868 |

<a id="theory-10.19.1-p19"></a>
With the RH known only to ±4 points, our one reading allows any $\kappa$ between 0.33 and 0.75. If the air was drier than displayed, the true $\kappa$ is higher, because the particle grew as much with less water vapor. The reported $\kappa$ of our salt errs the other way: in air drier than displayed the salt grows less, so $\kappa$ comes out too low. Near 90% RH either one shifts by about 10% per point. At 85% it is about 7%.

<a id="theory-10.19.1-p20"></a>
For your own particle, rerun the second code block at your lowest and highest possible `relative_humidity`, with both diameters fixed. The two values of $\kappa$ with curvature are the ends of your range.

<a id="theory-10.19.1-p21"></a>
Is the diameter or the humidity the larger worry? The handbook for one HTDMA used at long-term field sites shows that it can be either. In one place it gives uncertainties of about 1% in size and 4% in RH [[1]](#uin "Uin (2024) · §7.6, p. 5 · Manufacturer’s uncertainty for sizing and for RH."). In another it gives accuracies of 10 nm and 1% [[1]](#uin "Uin (2024) · §§7.3–7.4, pp. 4–5 · Accuracy and repeatability of sizing and of RH."). We read the RH figures as points and put each size error on the wet diameter.

| Quoted pair | Shift in κ from size | Shift in true κ behind the reading, from RH |
| --- | ---: | ---: |
| 1% in size, 4 points in RH | 3.6% | about 40% |
| 10 nm in size, 1 point in RH | about 20% | about 10% |

<a id="theory-10.19.1-p22"></a>
With the first pair, improve the humidity first; with the second, the sizing. A sizing error matters less if both DMAs share it. A shared 1% error cancels in $g$ and moves $\kappa$ by less than 0.001. The humidity in turn depends on temperature. At 90% RH a change of 0.1 K shifts the RH by about 0.6 points [[5]](#duplissy "Duplissy et al. (2009) · §2.2.2, p. 366 · Effect of a 0.1 K temperature change at 90% RH.").

<details class="theory-proof">
<summary>Show full derivation · Why κ is so sensitive near 90% RH</summary>

<a id="theory-10.19.1-p23"></a>
The reported $\kappa$ takes two steps, from RH to size and from size to $\kappa$. The first line below is the first step. Take the logarithm of [Equation 10.19.1.2](#theory-10.19.1-eq2), differentiate with respect to $g$ and invert, to find how fast the particle grows with humidity. The second line gives the range of true $\kappa$ in a single step. Take the logarithm of $\kappa$ in [Equation 10.19.1.5](#theory-10.19.1-eq5) and hold the measured $g$ fixed, so that $a$ is proportional to $S$.

<a id="theory-10.19.1-eq6" tabindex="-1"></a>
[Equation 10.19.1.6](#theory-10.19.1-eq6) · Sensitivity of size and of the inferred hygroscopicity parameter

$$
\begin{aligned}
\frac{dg}{dS}&=\frac{1}{S}\left[\frac{3g^2\kappa}{(g^3-1)(g^3-1+\kappa)}-\frac{A}{g^2D_\text{dry}}\right]^{-1}, \\[4pt]
\frac{d\ln\kappa}{d\ln S}&=-\frac{a}{1-a}-1=-\frac{1}{1-a} .
\end{aligned}
$$

<a id="theory-10.19.1-p24"></a>
At 100 nm and 90% RH the first line gives 0.048 per point, which is 2.8% of $g$. For the step from size to $\kappa$, differentiate the logarithm of [Equation 10.19.1.5](#theory-10.19.1-eq5) at the displayed $S$. The result is $d\ln\kappa/d\ln g=3g^3/(g^3-1)-A/[g\,D_\text{dry}(1-a)]$, about 3.6 here. The reported $\kappa$ therefore shifts by 2.8% × 3.6 ≈ 10% per point, and a 1% error in the wet diameter shifts it by 3.6%.

<a id="theory-10.19.1-p25"></a>
In the second line, $1-a=0.111$, so a 1% relative error in $S$ becomes a 9% error in $\kappa$, and one point, 1.1% of $S$, becomes 10%. The minus sign means that assuming too high an RH gives too low a $\kappa$. For errors as large as four points these slopes are only a guide. The two $\kappa$ columns of the [table of true RH](#theory-10.19.1-p18) solve the full equations.

</details>

### Does the salt give the expected answer?

<a id="theory-10.19.1-p26"></a>
A salt of known behavior tests the whole instrument at once, and our constant $\kappa$ gives a growth factor within 1% of the reference for this salt. In a comparison of HTDMAs, that reference, from a thermodynamic model, was 1.722 for 100 nm ammonium sulfate at 90% RH. The three instruments with data at that humidity reported 1.72, 1.69 and 1.67, each ± 0.03 [[5]](#duplissy "Duplissy et al. (2009) · §4.1.4 and Table 2, p. 373 · Modeled reference and measured growth factors for 100 nm ammonium sulfate at 90% RH."). Our 1.738 is 0.9% above the reference, as much as a third of a point of RH would add. Inverting 1.722 gives $\kappa=0.51$ rather than 0.53. Check a salt against a reference made for that salt, and keep the single $\kappa$ for comparing particles.

<a id="theory-10.19.1-p27"></a>
You may also meet $\kappa_\text{CCN}=0.61$ for ammonium sulfate, as in our [activity guide](../../guide/processes/activity/kappa.md). Petters and Kreidenweis inferred $\kappa_\text{HGF}=0.53$ from measured growth. They obtained 0.61 by fitting the activation of cloud condensation nuclei (CCN) predicted by a thermodynamic model [[4]](#pk "Petters & Kreidenweis (2007) · Table 1 and its note 13, p. 1965 · Activation-derived value of 0.61, calculated with an inorganic thermodynamic model."). The drop is more dilute at activation. [Section II.1.1](../clouds/kohler-activation.md#theory-6.1.1-p12) explains why the fitted values can differ.

### What if the dry particle is not a sphere?

<a id="theory-10.19.1-p28"></a>
One more error in $\kappa$ can hide in the dry diameter. Every volume so far came from the cube of a mobility diameter, as if the dry particle were a sphere. An irregular crystal feels more drag than a sphere of the same volume, so its mobility diameter $D_\text{dry}$ is larger than the size its volume would give. Once dissolved, it is a sphere and is sized correctly. The measured $g$ therefore comes out low. The ratio of the two drags is the *dynamic shape factor* $\chi$, which is 1 for a sphere.

<a id="theory-10.19.1-p29"></a>
Let $D_\text{vol}$ be the diameter of a sphere with the particle’s true dry volume, and let $g_\text{vol}=D_\text{wet}/D_\text{vol}$ be the growth that this volume undergoes. The symbol $g$ still means the ratio that the instrument measures.

<a id="theory-10.19.1-p32"></a>
$D_\text{vol}$ is the [volume-equivalent diameter](../properties/equivalent-diameters.md), written $D_v$ in Section 3.4. The DMA reports the sphere that feels the same drag. Drag at a given speed is proportional to $\chi D/C(D)$, where the [slip correction](../properties/drag-inertia-settling.md#theory-3.3.1-eq1) $C(D)$ allows for gas slipping past a small particle. Equal drag then gives

<a id="theory-10.19.1-eq7"></a>
[Equation 10.19.1.7](#theory-10.19.1-eq7)

$$
\begin{aligned}
\frac{D_\text{dry}}{C(D_\text{dry})}&=\chi\,\frac{D_\text{vol}}{C(D_\text{vol})}, \\[4pt]
g&=g_\text{vol}\,\frac{D_\text{vol}}{D_\text{dry}} .
\end{aligned}
$$

<a id="theory-10.19.1-p35"></a>
Slip depends on the *Knudsen number* $\text{Kn}$, which is the mean free path $\lambda$ of the gas molecules, the distance they travel between collisions, divided by the particle’s radius. As in Section 3.3, we set $\lambda=66$ nm for air and use the fit

<a id="theory-10.19.1-eq8"></a>
[Equation 10.19.1.8](#theory-10.19.1-eq8)

$$
C(D)=1+\text{Kn}\left[1.257+0.400\exp\!\left(-\frac{1.10}{\text{Kn}}\right)\right],\qquad
\text{Kn}=\frac{2\lambda}{D} .
$$

<a id="theory-10.19.1-p36"></a>
$D_\text{vol}$ appears on both sides of its own slip correction, so we solve for it numerically. It lies between $D_\text{dry}/\chi$ and $D_\text{dry}$. Run this block after the first two. It takes $\kappa$ and RH from them to predict the measured growth factor.

```python
mobility_diameter = 100e-9  # m, selected dry size
air_mean_free_path = 66e-9  # m


def slip_scaled(diameter):
    knudsen_number = 2 * air_mean_free_path / diameter
    slip = par.particles.get_cunningham_slip_correction(knudsen_number)
    return diameter / slip


def drag_error(volume_diameter, shape_factor):
    irregular = shape_factor * slip_scaled(volume_diameter)
    return irregular - slip_scaled(mobility_diameter)


for shape_factor in (1.03, 1.08):
    volume_diameter = brentq(
        drag_error,
        mobility_diameter / shape_factor,
        mobility_diameter,
        args=(shape_factor,),
        xtol=1e-14,  # m
    )
    volume_growth = brentq(volume_error, 1.0, 5.0, args=(volume_diameter,))
    measured_growth = volume_growth * volume_diameter / mobility_diameter
    print(
        f"χ = {shape_factor}: volume diameter {volume_diameter * 1e9:.2f} nm, "
        f"measured growth factor {measured_growth:.3f}"
    )
```

```text
χ = 1.03: volume diameter 98.30 nm, measured growth factor 1.708
χ = 1.08: volume diameter 95.64 nm, measured growth factor 1.660
```

<a id="theory-10.19.1-p37"></a>
To correct your own reading, set `mobility_diameter` and the shape factor, then use the volume diameter as `dry_diameter` in the second code block. Leave the wet diameter as measured. A crystal with χ = 1.08 that reads 100 nm dry and 166.0 nm at 90% RH then gives $\kappa=0.53$. The last column of the table shows what you would infer without the correction.

| Shape factor χ | Diameter from volume (nm) | Growth of that volume | Measured growth factor | Inferred κ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 100.0 | 1.738 | 1.738 | 0.530 |
| 1.03 | 98.3 | 1.737 | 1.708 | 0.497 |
| 1.08 | 95.6 | 1.736 | 1.660 | 0.448 |

<a id="theory-10.19.1-p30"></a>
Shape can matter as much as an RH error of one point, lowering $\kappa$ by 6% at χ = 1.03 and 15% at 1.08. The larger value belongs to a perfect cube, which dry sodium chloride can approach [[2]](#swietlicki "Swietlicki et al. (2008) · p. 436 · Shape factor of a cube, 1.08, for dry sodium chloride, and the resulting low growth factor."). For ammonium sulfate, a reported value is 1.03 at 160 nm, rising with size [[6]](#biskos "Biskos et al. (2006) · Appendix A, p. 4640 · Shape factors of dry ammonium sulfate, quoted from an earlier study."). The authors of the HTDMA comparison judged this salt close enough to spherical to need no correction [[5]](#duplissy "Duplissy et al. (2009) · §4.1.4, p. 373 · Approximately spherical ammonium sulfate, with no shape correction."). But particles of the same salt in [Section 10.19.2](#theory-10.19.2-p9) shrank by 3.8% when humidified and dried. If all of that is shape, their effective shape factor was χ ≈ 1.07.

<a id="theory-10.19.1-p31"></a>
If an irregular particle collapses toward a sphere without taking up water, its growth factor falls below 1 with no loss of material. Growth factors of 0.98 to 0.99 have been measured between 20 and 60% RH for ammonium sulfate particles of 6 to 60 nm, and the authors explain them by such restructuring [[6]](#biskos "Biskos et al. (2006) · p. 4639 and Fig. 6 · Growth factors below 1 from restructuring of dry ammonium sulfate, most clearly below 10 nm."). Humidity does not undo this *compaction*.

<details class="theory-proof">
<summary>Show full derivation · Size error of an irregular particle</summary>

<a id="theory-10.19.1-p38"></a>
A DMA selects by electrical mobility, which for equal charge means equal drift speed per unit force. That mobility is $C/(3\pi\mu\chi D)$, with $\mu$ the viscosity of air and $\pi$ the circle constant. The sphere used to report the size has $\chi=1$. Set the two mobilities equal and cancel $3\pi\mu$ to get the first line. Solve it for the ratio of diameters to get the second. The larger sphere slips less, so $C(D_\text{vol})\ge C(D_\text{dry})$ and the ratio is at least $1/\chi$. It cannot exceed 1, because $D/C$ grows with $D$. These are the limits that the code searches between. The last line holds because the wet drop is a sphere, so both ratios share one $D_\text{wet}$.

<a id="theory-10.19.1-eq9" tabindex="-1"></a>
[Equation 10.19.1.9](#theory-10.19.1-eq9) · Equal mobility and the range of the volume diameter

$$
\begin{aligned}
\frac{C(D_\text{dry})}{D_\text{dry}}&=\frac{C(D_\text{vol})}{\chi\,D_\text{vol}}, \\[4pt]
\frac{D_\text{vol}}{D_\text{dry}}&=\frac{1}{\chi}\,\frac{C(D_\text{vol})}{C(D_\text{dry})},\qquad
\frac{1}{\chi}\le\frac{D_\text{vol}}{D_\text{dry}}\le1, \\[4pt]
g&=\frac{D_\text{wet}}{D_\text{dry}}=\frac{D_\text{wet}}{D_\text{vol}}\,\frac{D_\text{vol}}{D_\text{dry}} .
\end{aligned}
$$

<a id="theory-10.19.1-p33"></a>
For $D_\text{dry}=100$ nm and $\chi=1.08$ this gives $D_\text{vol}=95.64$ nm. The water taken up depends on the true volume, so solve [Equation 10.19.1.2](#theory-10.19.1-eq2) with $D_\text{vol}$ in place of $D_\text{dry}$. The root is $g_\text{vol}=1.736$, slightly below 1.738 because the particle is smaller. The instrument divides by 100 nm and reports $g=1.736\times0.9564=1.660$. We hold $\chi$ constant and use the volume-equivalent size in $C$, which is an approximation at this scale.

</details>

### Why record the whole humidity curve?

<a id="theory-10.19.1-p34"></a>
A salt check at one humidity can pass by luck, because errors can cancel. An irregular dry shape makes $\kappa$ too low, and air moister than the display makes it too high. The authors of the comparison recommend recording a full curve of growth against RH, including the jump where the salt dissolves [[5]](#duplissy "Duplissy et al. (2009) · §3.2, p. 369, and §5.3, p. 376 · Weakness of a check at a single RH, and the recommended full hydration curve."). Why should there be a jump?

<a id="theory-10.19.2"></a>
## 10.19.2 Hysteresis, thermal conditioning and residual size

### Which way did the humidity change?

<a id="theory-10.19.2-p1"></a>
Raise the humidity around a dry ammonium sulfate crystal and its size hardly changes at first. The crystal cannot dissolve bit by bit as the air grows moister. The first solution it can form is a saturated one, and that solution is in balance only with air near 80% RH [[7]](#sp "Seinfeld & Pandis (2016) · §10.2, p. 411, and §10.2.1, p. 412, Eq. 10.64 · Formation of a saturated solution, and the deliquescence RH as its water activity."). There the crystal dissolves and takes up its water all at once. This is *deliquescence*. Now lower the humidity again. The drop shrinks smoothly past 80% and stays liquid. A crystal is now the stable form, but a first crystal has to form inside the drop before the salt can solidify [[7]](#sp "Seinfeld & Pandis (2016) · §10.2, p. 411, and Fig. 10.5 · Lower free energy of the solid below the deliquescence RH, and the need for salt nuclei."). That happens only near 35% RH, where the drop crystallizes by *efflorescence*.

<a id="theory-10.19.2-p47"></a>
At 298 K a standard text lists 79.9 ± 0.5% for the first and 35 ± 2% for the second [[7]](#sp "Seinfeld & Pandis (2016) · Table 10.1, p. 410, and Table 10.5, p. 419 · Deliquescence and efflorescence RH of ammonium sulfate near 298 K."). Between them, RH does not tell you the state of the particle without its history [[7]](#sp "Seinfeld & Pandis (2016) · §10.2.4, p. 419 · Need for the RH history between efflorescence and deliquescence."). This dependence on history is *[hysteresis](../thermodynamics/nonideal-mixtures.md#theory-4.2.5-p1)*, and the rising and falling paths together form a *loop*.

<a id="theory-10.19.2-p2"></a>
Let $S_\text{del}$ and $S_\text{eff}$ be the saturation ratios at the two transitions, and $g_\text{sol}(S)$ the solution of [Equation 10.19.1.2](#theory-10.19.1-eq2). We set the transitions to 0.80 and 0.35 and make each one sudden. The crystal is assumed to hold no water. The growth factor then has two branches. The rising one applies to a particle that starts as a crystal, the falling one to a particle that starts as a solution. A crystal taken from dry air to 70% RH and back to 60% never dissolves, so it still has $g=1$.

<a id="theory-10.19.2-eq1"></a>
[Equation 10.19.2.1](#theory-10.19.2-eq1)

$$
\begin{aligned}
g_\text{rising}&=\begin{cases}1,&S\lt S_\text{del}\\ g_\text{sol}(S),&S\ge S_\text{del}\end{cases}\\[6pt]
g_\text{falling}&=\begin{cases}g_\text{sol}(S),&S\gt S_\text{eff}\\ 1,&S\le S_\text{eff}\end{cases}
\end{aligned}
$$

<a id="theory-10.19.2-p3"></a>
In [Figure 10.19.2.1](#theory-10.19.2-fig1), compare the two branches at 60% RH and then at 90%.

<a id="theory-10.19.2-fig1"></a>
![Calculated growth factor against relative humidity from 0 to 95%. For a 100 nm dry particle the rising branch stays at 1 until 80% relative humidity, then jumps to 1.438. The falling branch follows the solution curve down to 35% before dropping to 1, and below 80% it is marked as an extrapolation of constant κ. At 60% the branches are at 1.000 and 1.208. Above 80% they are the same curve, and a marker at 90% shows 1.738. A dashed curve for a 30 nm dry particle lies lower and reaches 1.628 at 90%.](../../images/hygroscopic-growth/growth.svg)

[**Figure 10.19.2.1.**](#theory-10.19.2-fig1) Calculated growth of ammonium sulfate, with no measured points. We use κ = 0.53 at 298.15 K and set the transitions at 80 and 35% RH. The red and teal curves are for 100 nm dry. The dashed indigo curve is for 30 nm and is drawn only from 80% RH upward, where the salt is dissolved. Arrows show the direction of the humidity change, and shading marks where size depends on history. Below 80% RH the falling branch, drawn broken, extrapolates a constant κ found near 90%, which makes it too low for a compact sphere.

<a id="theory-10.19.2-p4"></a>
Between 35 and 80% RH, the size records whether the particle has been above 80% since it was last below 35%.

<a id="theory-10.19.2-p5"></a>
“Reversible” can therefore mean two things. A size is *path-independent* if it is the same whichever way the humidity arrived. It is *recoverable* if some change of humidity, ending at the same RH, brings the earlier size back. As long as the particle never leaves the solution branch, its size is both. Crystallization makes the size depend on the path, yet the drop’s size is still recoverable. A detour above 80% RH dissolves the crystal, and no salt was lost.

<a id="theory-10.19.2-p6"></a>
Which branch does an instrument follow? In the field instrument described earlier, the sample passes a dryer before the first DMA and a humidifier after it [[1]](#uin "Uin (2024) · Fig. 3, p. 6 · Flow path from the dryer through the first DMA and the humidifier to the second DMA."). A salt that crystallizes in the dryer therefore meets only rising humidity, so this instrument alone cannot reveal the loop. To reach the falling branch, first dissolve the particles above 80% RH and then dry them to the RH of interest. Experiments that map the loop run the two directions as separate modes [[8]](#mikhailov "Mikhailov et al. (2009) · §3.2 and Table 1, p. 9497 · Separate hydration and dehydration modes of an HTDMA.").

<a id="theory-10.19.2-p7"></a>
“Dry” also needs a check. The HTDMA comparison recommends holding the sample below 15% RH for at least 10 s before the first DMA [[5]](#duplissy "Duplissy et al. (2009) · §5.1, p. 376 · Recommended drying before the first DMA."). Even then, some salts, such as ammonium nitrate, were not observed to crystallize on drying [[7]](#sp "Seinfeld & Pandis (2016) · Table 10.5, p. 419 · Salts for which efflorescence was not observed."). These salts, and some organic mixtures, may enter the first DMA still holding a little water [[2]](#swietlicki "Swietlicki et al. (2008) · p. 437 · Compounds that may escape efflorescence and keep water when dried."). A particle that never crystallizes stays on one branch, so it shows no loop. Its selected “dry” diameter also includes water, so $g$ and the $\kappa$ inferred from it come out low.

<a id="theory-10.19.2-p8"></a>
Measured deliquescence is close to the 80% we set: 79.5% for particles of 6 to 60 nm [[6]](#biskos "Biskos et al. (2006) · Abstract, p. 4633, and p. 4639 · Prompt transitions of ammonium sulfate nanoparticles, and the limits on detecting an effect of size.") and about 80% near 100 nm [[8]](#mikhailov "Mikhailov et al. (2009) · §4.1.1, p. 9499, and Table 2, p. 9500 · Transitions of ammonium sulfate particles near 100 nm."). Efflorescence was 35% in the first study but about 30% in the second, below the 35 ± 2% quoted above. It can shift with impurities, size and the time allowed [[7]](#sp "Seinfeld & Pandis (2016) · §10.2.4, p. 419 · Dependence of efflorescence on impurities, size and observation time.").

<a id="theory-10.19.2-p9"></a>
How good is our falling branch? The 121 nm of our opening is too low for a compact sphere, for which about 126 nm is likelier. An irregular crystal that read 100 nm when dry would become a drop of about 121 nm after all, but only because two errors cancel. The evidence is a measured loop, in which particles selected at 99.5 nm shrank to 95.7 nm after being humidified and dried, and we take that as their compact size. At 59% RH on the way down they measured 1.25 ± 0.01 times the compact size, by our reading of the plot [[8]](#mikhailov "Mikhailov et al. (2009) · §3.3, p. 9498, §4.1.2, p. 9499, Table 2, p. 9500, and Fig. 4a, p. 9501 · Growth relative to the minimum mobility diameter, with 1.25 our reading of the plot at 59% RH, and the compaction from the selected size."). That gives κ ≈ 0.69, with a range of 0.66 to 0.72 from the plot reading alone. To bring it down to 0.53, the true RH would have to be about 65%, not 59%.

<a id="theory-10.19.2-p10"></a>
The measured particles were not compact when selected, so shape matters too. If all the compaction is [shape](#theory-10.19.1-p29), the selected crystals had χ ≈ 1.07. The table gives calculated sizes for particles that read 100 nm when dry. Its 60% column uses the κ found at 59%.

| Dry particle | 60% RH, falling, κ ≈ 0.69 | 90% RH, κ = 0.53 |
| --- | ---: | ---: |
| Compact 100 nm sphere | about 126 nm | 174 nm |
| Crystal selected at 100 nm (χ ≈ 1.07) | about 121 nm | about 167 nm |

<a id="theory-10.19.2-p11"></a>
A $\kappa$ found near 90% RH gives the concentrated drop at 60% too little water, and treating a crystal as a compact sphere gives it too much salt. For the crystal these errors nearly cancel at 60%. At 90% only the shape error is left, so it would read about 167 nm and not the 174 nm of our opening.

### Did the particle have time?

<a id="theory-10.19.2-p12"></a>
So far each particle reached its final size at once. For dissolved salt that is reasonable. We estimate that our drop at 90% RH responds in about 0.4 ms, the time vapor needs to diffuse to it and the released heat needs to escape. This assumes that every water molecule striking the surface sticks. The probability of sticking is the *accommodation coefficient* $\alpha$. With $\alpha=0.1$ instead of 1 the time is about 1 ms, and with 0.01 about 7 ms. All are far below the seconds for which an instrument holds the particle.

<details class="theory-proof">
<summary>Show full derivation · How fast a dissolved salt particle responds</summary>

<a id="theory-10.19.2-p13"></a>
Suppose the drop is too small for the air around it by a small missing diameter $\Delta D$. Three quantities set how fast vapor arrives, all for water vapor and the wet drop. The saturation concentration $c_\text{v}$ is the mass of water vapor per volume of saturated air, in kg m⁻³. The diffusivity $\delta_\text{v}$ describes the spreading of that vapor through air, in m² s⁻¹. The *transition factor* $f$, a pure number between 0 and 1, lowers the flux to a drop that is not much larger than the distance a molecule travels between collisions. (Throughout this section $c$ is a mass per volume and $\delta$ a diffusivity. The subscript says of what.)

<a id="theory-10.19.2-p14"></a>
The first line below is the growth of the wet diameter over time $t$. It is driven by the gap $\Delta S$ between the saturation ratio of the air and that over the drop. Condensing water releases the latent heat $L$, in J kg⁻¹, and warms the drop by $\Delta T$. A small warming raises the vapor pressure over the drop by the fraction $LM_\text{w}\Delta T/(RT^2)$, which narrows the gap. The second line is the heat balance: the heat released is conducted away through air of thermal conductivity $k$, in W m⁻¹ K⁻¹. The factor $f_\text{h}$ lowers this conduction as $f$ lowers the vapor flux, and $\alpha$ does not affect it. The third line turns the missing diameter into a gap, with the slope $dg/dS$ of [Equation 10.19.1.6](#theory-10.19.1-eq6). Use the second and third lines to remove $\Delta T$ and $\Delta S$ from the first. The missing diameter then decays exponentially with the time constant $\tau_\text{drop}$, in s, on the last line.

<a id="theory-10.19.2-eq2" tabindex="-1"></a>
[Equation 10.19.2.2](#theory-10.19.2-eq2) · Response time of a solution drop

$$
\begin{aligned}
\frac{dD_\text{wet}}{dt}&=\frac{4\,\delta_\text{v}\,c_\text{v}\,f}{\rho_\text{w}\,D_\text{wet}}\left(\Delta S-\frac{S\,L\,M_\text{w}\,\Delta T}{R\,T^2}\right), \\[4pt]
k\,f_\text{h}\,\Delta T&=\frac{L\,\rho_\text{w}\,D_\text{wet}}{4}\,\frac{dD_\text{wet}}{dt}, \\[4pt]
\Delta S&=\frac{\Delta D}{D_\text{dry}}\left(\frac{dg}{dS}\right)^{-1}, \\[4pt]
\tau_\text{drop}&=\frac{\rho_\text{w}\,D_\text{wet}\,D_\text{dry}}{4\,\delta_\text{v}\,c_\text{v}\,f}\,\frac{dg}{dS}
\left(1+\frac{L^2M_\text{w}\,\delta_\text{v}\,c_\text{v}\,S}{k\,R\,T^2}\,\frac{f}{f_\text{h}}\right) .
\end{aligned}
$$

<a id="theory-10.19.2-p15"></a>
The bracket is the slowing caused by the released heat. Use the drop at 90% RH, with $D_\text{wet}=174$ nm and $dg/dS=4.85$. This is the earlier 0.048 per point of RH, because one point is 0.01 in $S$. We take these values for water at 298 K: $\delta_\text{v}=2.5\times10^{-5}$ m² s⁻¹, $c_\text{v}=0.023$ kg m⁻³, $L=2.44\times10^6$ J kg⁻¹ and, for air, $k=0.026$ W m⁻¹ K⁻¹. The factor $f$ depends on $\alpha$ and on the Knudsen number $\text{Kn}$, the distance a molecule travels between collisions divided by the radius of the drop. We take $f$ from [Equation 10.19.2.10](#theory-10.19.2-eq10), with $\text{Kn}=6\,\delta_\text{v}/(w\,D_\text{wet})$, where $w=592$ m s⁻¹ is the mean speed of water molecules. Then $\text{Kn}=1.46$, and $f$ is 0.39, 0.050 and 0.0051 for $\alpha=1$, 0.1 and 0.01.

<a id="theory-10.19.2-p16"></a>
For $f_\text{h}$ we use the same form with a thermal accommodation coefficient of 1, keeping the 0.75 factor. We put in the thermal diffusivity of air, $2.2\times10^{-5}$ m² s⁻¹, and the mean speed of air molecules, 467 m s⁻¹. The Knudsen number for heat is then 1.6 and $f_\text{h}$ is 0.36. With $\alpha=1$ the part before the bracket is 0.094 ms and the bracket is 4.1, so $\tau_\text{drop}=0.39$ ms. With $\alpha=0.1$ they are 0.73 ms and 1.4, which gives 1.0 ms, and with 0.01 they are 7.1 ms and 1.04, which gives 7.4 ms. As $\alpha$ falls the bracket tends to 1, because a drop that takes up vapor slowly barely warms. Using one form for vapor and heat is an approximation, so read the results as a scale.

<a id="theory-10.19.2-p17"></a>
An earlier estimate for particles of 100 and 500 nm at 90% RH, quoted in a review, runs from 0.008 ms to 0.1 s for $\alpha$ between 0.001 and 1 and temperatures of 0 and 25 °C [[9]](#chan "Chan & Chan (2005) · p. 2706 · Estimated times for water equilibrium, quoted from an earlier study."). Our time at $\alpha=1$ is about 50 times its lower end, and the review does not say which conditions give that end. We claim agreement only on the scale, well below 1 s.

</details>

<a id="theory-10.19.2-p18"></a>
A viscous particle, such as a glassy or gel-like one, can be far slower, because water has to diffuse through it [[8]](#mikhailov "Mikhailov et al. (2009) · Abstract, p. 9491, and §2, p. 9494 · Kinetic limits to water uptake and release in amorphous particles.").

<a id="theory-10.19.2-p19"></a>
For a scale, replace the salt with an assumed viscous particle of diameter $D=100$ nm, and hold its size and its water diffusivity $\delta_\text{w}$, in m² s⁻¹, constant. Set the surface to its final water content at once. The slowest part of the uptake then decays with a time constant $\tau$, in s. With the circle constant $\pi$, it is

<a id="theory-10.19.2-eq3"></a>
[Equation 10.19.2.3](#theory-10.19.2-eq3)

$$
\tau=\frac{D^2}{4\pi^2\delta_\text{w}} .
$$

<a id="theory-10.19.2-p20"></a>
In a liquid with $\delta_\text{w}=10^{-9}$ m² s⁻¹, $\tau$ is 0.25 µs. Choose $10^{-18}$ m² s⁻¹ for our viscous particle and it is 253 s. That particle completes 7% of its uptake in 1 s, 20% in 10 s and 45% in 60 s. An instrument that raises the RH and waits 10 s would report a growth factor that is too low, and nothing in a single peak would warn us. If the RH is lowered after the first DMA instead, the same delay leaves extra water in the wet size and makes $g$ too high. Poor drying *before* the first DMA does the opposite, because it enlarges the [dry size](#theory-10.19.2-p7). Real water uptake also softens the particle and speeds up the rest.

<details class="theory-proof">
<summary>Show full derivation · How much uptake is complete</summary>

<a id="theory-10.19.2-p21"></a>
Let $c(r,t)$ be the mass of water per volume of particle, in kg m⁻³ (not per volume of air, as for $c_\text{v}$), at distance $r$ from the center and time $t$. This water starts at $c_0$ everywhere, and the surface at $r=D/2$ is held at $c_1$ from $t=0$. We want $F$, the fraction of the final uptake completed by time $t$. Fick’s law with constant $\delta_\text{w}$ gives the diffusion equation in a sphere.

<a id="theory-10.19.2-eq4" tabindex="-1"></a>
[Equation 10.19.2.4](#theory-10.19.2-eq4) · Diffusion into a sphere

$$
\frac{\partial c}{\partial t}=\frac{\delta_\text{w}}{r^2}\frac{\partial}{\partial r}\!\left(r^2\frac{\partial c}{\partial r}\right) .
$$

<a id="theory-10.19.2-p22"></a>
Substitute $u=r\,(c_1-c)/(c_1-c_0)$, the missing water scaled by the distance from the center. The equation becomes ordinary diffusion along a line. Now $u$ is zero at $r=0$ and at $r=D/2$, and it starts as $u=r$. Expand it in sine waves numbered $n=1,2,3,\dots$ that vanish at both ends.

<a id="theory-10.19.2-eq5" tabindex="-1"></a>
[Equation 10.19.2.5](#theory-10.19.2-eq5) · Decaying modes

$$
\begin{aligned}
\frac{\partial u}{\partial t}&=\delta_\text{w}\frac{\partial^2u}{\partial r^2}, \\[4pt]
u&=\sum_{n=1}^{\infty}\frac{D\,(-1)^{n+1}}{n\pi}\sin\!\left(\frac{2n\pi r}{D}\right)e^{-n^2t/\tau} .
\end{aligned}
$$

<a id="theory-10.19.2-p23"></a>
Each wave decays at the rate $\delta_\text{w}(2n\pi/D)^2=n^2/\tau$, which defines the $\tau$ of [Equation 10.19.2.3](#theory-10.19.2-eq3). The unfinished fraction is the average of $u/r$ over the volume of the sphere. Integrate each term.

<a id="theory-10.19.2-eq6" tabindex="-1"></a>
[Equation 10.19.2.6](#theory-10.19.2-eq6) · Completed fraction

$$
\begin{aligned}
1-F&=\frac{24}{D^3}\int_0^{D/2}r\,u\,dr, \\[4pt]
F(t)&=1-\frac{6}{\pi^2}\sum_{n=1}^{\infty}\frac{1}{n^2}\,e^{-n^2t/\tau} .
\end{aligned}
$$

<a id="theory-10.19.2-p24"></a>
At $t=0$ the sum is $\pi^2/6$ and $F=0$. At $t=\tau$ the uptake is 77% complete, more than the 63% of a single exponential, because the faster waves have already died away. With $\tau=253$ s, times of 1, 10 and 60 s give 0.067, 0.202 and 0.452.

</details>

### Was the change slow, or was something lost?

<a id="theory-10.19.2-p25"></a>
For a real sample of unknown makeup, how long should the instrument wait? A salt check cannot tell you, since reported times are below 1 s for pure salts and above 40 s for some mixtures of organics and salts [[5]](#duplissy "Duplissy et al. (2009) · §2.2.4, p. 367 · Equilibration times reported in earlier studies of salts and mixtures."). But one review cites sodium chloride and ammonium sulfate data that stopped depending on time only after 10 s [[9]](#chan "Chan & Chan (2005) · p. 2707 · Growth factors of two salts independent of residence time only above 10 s, quoted from an earlier study."). Since our drop needs only milliseconds, we suspect that the humidified air, not the particle, was slow to settle. The recommended practice is at least 10 s at the target RH, but no more than about 40 s, because semivolatile material, which evaporates partly under these conditions, can be lost meanwhile [[5]](#duplissy "Duplissy et al. (2009) · §5.1, p. 376 · Recommended residence times, and evaporation of semivolatile material such as ammonium nitrate.").

<a id="theory-10.19.2-p26"></a>
The time spent at the set humidity is the *residence time*. A size that still changes with it is not an equilibrium size. Report such a size with its time, as a bound. If only one process is at work, the final size is larger if the particle is still growing and smaller if it is still shrinking. A size that seems level within 40 s may be at equilibrium, may be what evaporation left after running to completion, or may be changing too slowly to notice. Waiting alone cannot tell these apart.

### Which condition failed?

<a id="theory-10.19.2-p27"></a>
Each test changes one thing, using fresh particles of one selected size. The last test is our suggestion, and the studies cited here do not report it.

| Suspected failure | Effect on $g$ | Test | What would support it |
| --- | --- | --- | --- |
| Water kept *before* the first DMA | Too low | Dry for longer or at a lower RH, then select the same size | $g$ rises |
| Slow uptake after the RH is raised | Too low | Hold longer at the target RH | The wet size grows |
| Slow drying after the RH is lowered | Too high | Hold longer at the target RH | The wet size shrinks |
| Still a crystal | Near 1 | Go above the deliquescence RH, then return to the target RH | The size at the target RH is now larger |
| Material lost | Often too low if κ stays fixed | Expose one of two samples to the suspected heat or delay, then bring both to one RH where they are solutions | The exposed sample settles at a smaller size, wet and again when both are dried alike |

<a id="theory-10.19.2-p48"></a>
For the last test, choose an RH that dissolves the sample, above about 80% for ammonium sulfate, so that dry shape cannot affect the wet sizes. A smaller wet size alone is still ambiguous, because the exposure may have lowered κ instead. At 90% RH a fall in κ from 0.30 to 0.25 shrinks the drop from a 100 nm particle from 150 to 144 nm, as much as losing 12% of its dry volume would. Compare dry sizes only if both samples are equally dry and have the same shape and density. If those sizes agree, the smaller drop suggests a lower κ, with no detectable loss of dry volume.

<a id="theory-10.19.2-p49"></a>
Some results leave doubt. A size that shrinks during a longer hold may be drying or losing material, so run the last test as well. Equal sizes in that test mean only that no loss from the exposure was detected. Both samples may have lost material earlier, or a rise in κ may hide a loss from the wet size. If either size still drifts at 40 s, or the particle may be too viscous to show its change in that time, there is no verdict.

### What does heat leave behind?

<a id="theory-10.19.2-p28"></a>
To provoke such a loss, apply heat. Replace the humidifier with a heater, and the second DMA measures what survives this thermal conditioning. The instrument is then a *volatility tandem DMA* [[10]](#tritscher "Tritscher et al. (2011) · p. 11481 · A heater in place of the humidifier between two mobility analyzers."). A heated tube followed by a section that takes up the vapor is called a *thermodenuder* [[11]](#cappa "Cappa (2010) · §2, p. 580 · Two-stage thermodenuder, a heated tube followed by a denuder."). By *volatility* we mean how readily a compound evaporates. We measure it by the saturation concentration $c_\text{sat}$ at a stated temperature, the mass of vapor per volume of gas in balance with the compound, in kg m⁻³.

<a id="theory-10.19.2-p29"></a>
Our salt is a poor example here. In one instrument with 15 to 24 s of heating it began to shrink only above about 100 °C, and other instruments report different temperatures [[10]](#tritscher "Tritscher et al. (2011) · pp. 11481–11483 and Fig. 3 · Residence times, ammonium sulfate reference scan and comparison with other instruments."). So we leave our two salt particles until the end and follow one assumed organic compound, again selected as a compact sphere of 100 nm. The selected size $D_\text{dry}$ is now the size before heating. If the particle stays a compact sphere of the same density, its *volume fraction remaining* is [[10]](#tritscher "Tritscher et al. (2011) · p. 11481, Eq. 3, and p. 11482 · Volume fraction remaining as the cube of the diameter ratio after heating.")

<a id="theory-10.19.2-eq7"></a>
[Equation 10.19.2.7](#theory-10.19.2-eq7)

$$
\text{VFR}=\left(\frac{D_\text{hot}}{D_\text{dry}}\right)^3 .
$$

<a id="theory-10.19.2-p50"></a>
Here $D_\text{hot}$ is the residual size, the diameter after heating. Because of the cube, an 11% smaller diameter means 30% less volume. An irregular particle that compacts in the heater would also lower this ratio without losing material.

<a id="theory-10.19.2-p30"></a>
How quickly the particle shrinks depends on [how fast vapor escapes](../thermodynamics/condensation-kinetics.md#theory-4.4.1-p2). From here on $T$ is the temperature of the heater, and the particle takes that temperature as soon as it enters. For one pure compound evaporating into vapor-free gas, with curvature neglected, the diameter $D$ changes with time $t$ at the rate [[11]](#cappa "Cappa (2010) · §2, p. 580, Eqs. 3 and 7 · Evaporation from particles by gas-phase diffusion with a transition-regime factor. We reduce it to one compound in vapor-free gas.")

<a id="theory-10.19.2-eq8"></a>
[Equation 10.19.2.8](#theory-10.19.2-eq8)

$$
\frac{dD}{dt}=-\frac{4\,\delta_\text{g}\,c_\text{sat}(T)}{\rho_\text{o}\,D}\,f .
$$

<a id="theory-10.19.2-p31"></a>
Here $\delta_\text{g}$ is the diffusivity of the vapor in the gas, $\rho_\text{o}$ the density of the compound and $f$ the *transition factor*. It lies between 0 and 1 and slows the escape from a particle that is not much larger than the *mean free path*, the distance a vapor molecule travels between collisions. We give our compound these properties. The accommodation coefficient now describes its own vapor, not water.

| Assumed property | Value |
| --- | --- |
| Saturation concentration at 25 °C | 1 µg m⁻³ |
| Enthalpy of vaporization $\Delta H$, which sets how steeply $c_\text{sat}$ rises with temperature | 100 kJ mol⁻¹ |
| Vapor diffusivity $\delta_\text{g}$ | 5 × 10⁻⁶ m² s⁻¹ at 25 °C, growing as $T^{1.75}$ |
| Molar mass $M_\text{o}$, which sets how fast the vapor molecules move | 0.2 kg mol⁻¹ |
| Density $\rho_\text{o}$ | 1400 kg m⁻³ |
| Accommodation coefficient $\alpha$ | 1 |
| Mean free path of the vapor, where $w$ is its mean molecular speed | $3\delta_\text{g}/w$ |

<a id="theory-10.19.2-p32"></a>
These values show the scale and describe no measured aerosol. At 50 °C the saturation concentration has risen to 20.9 µg m⁻³. Curvature, which we neglect, would speed the loss. With an assumed surface tension of 0.03 to 0.05 N m⁻¹, the volume left after 10 s at 50 °C falls only from 0.70 to between 0.67 and 0.68 for a 100 nm particle, but from 0.17 to 0.06 or less for one of 30 nm.

<a id="theory-10.19.2-p33"></a>
A lower accommodation coefficient lowers $f$. In equilibrium as many molecules must leave as stick, so a surface that catches few molecules also releases few. The factor also depends on the *Knudsen number*, the mean free path divided by the particle’s radius. At 50 °C the mean free path is 93 nm, so the Knudsen number is 1.9 and $f=0.32$. This is the [transition regime](../dynamics/condensation-equations.md#first-order-condensation-coefficient), where the vapor neither diffuses smoothly nor flies freely away. It leaves at about a third of the rate for diffusion alone, and the particle first shrinks at 1.1 nm s⁻¹.

<details class="theory-proof">
<summary>Show full derivation · From escaping vapor to a residue</summary>

<a id="theory-10.19.2-p34"></a>
Let $m$ be the mass of the particle in kg. Diffusion carries vapor away from a sphere at $2\pi D\,\delta_\text{g}\,c_\text{sat}$ when the distant gas holds none, and $f$ corrects that rate. A sphere that shrinks by $dD$ loses the mass on the second line. Set the two equal to recover [Equation 10.19.2.8](#theory-10.19.2-eq8).

<a id="theory-10.19.2-eq9" tabindex="-1"></a>
[Equation 10.19.2.9](#theory-10.19.2-eq9) · Mass balance of an evaporating sphere

$$
\begin{aligned}
\frac{dm}{dt}&=-2\pi D\,\delta_\text{g}\,c_\text{sat}\,f, \\[4pt]
dm&=\rho_\text{o}\,\frac{\pi}{2}\,D^2\,dD .
\end{aligned}
$$

<a id="theory-10.19.2-p35"></a>
The factor depends on the Knudsen number $\text{Kn}$ and on $\alpha$ [[11]](#cappa "Cappa (2010) · p. 580, Eqs. 3–6 · Transition-regime factor, Knudsen number and mean free path. The paper calls the speed root mean square, but its formula is the mean speed used here."). This is the form we used for the solution drop, now for an organic vapor. We set the mean free path to $3\delta_\text{g}/w$, where $w$ is the mean molecular speed and $M_\text{o}$ the molar mass of the compound.

<a id="theory-10.19.2-eq10" tabindex="-1"></a>
[Equation 10.19.2.10](#theory-10.19.2-eq10) · Transition-regime factor

$$
\begin{aligned}
f&=\frac{0.75\,\alpha\,(1+\text{Kn})}{\text{Kn}^2+\text{Kn}+0.283\,\text{Kn}\,\alpha+0.75\,\alpha}, \\[4pt]
\text{Kn}&=\frac{6\,\delta_\text{g}}{w\,D},\qquad w=\sqrt{\frac{8RT}{\pi M_\text{o}}} .
\end{aligned}
$$

<a id="theory-10.19.2-p36"></a>
For a large particle $f$ tends to 1. For a very small one it tends to $0.75\,\alpha/\text{Kn}$, and the shrink rate becomes $\alpha\,w\,c_\text{sat}/(2\rho_\text{o})$, independent of diameter. That is the rate at which molecules can leave a surface. The saturation concentration follows from a constant enthalpy of vaporization $\Delta H$, in J mol⁻¹, and the ideal gas law, with $T_0=298.15$ K [[11]](#cappa "Cappa (2010) · p. 580, Eq. 8 · Saturation concentration as a function of temperature."). Then separate the variables in [Equation 10.19.2.8](#theory-10.19.2-eq8) and integrate over the heated time $t$.

<a id="theory-10.19.2-eq11" tabindex="-1"></a>
[Equation 10.19.2.11](#theory-10.19.2-eq11) · Temperature, time and residue

$$
\begin{aligned}
c_\text{sat}(T)&=c_\text{sat}(T_0)\,\frac{T_0}{T}\exp\!\left[-\frac{\Delta H}{R}\left(\frac{1}{T}-\frac{1}{T_0}\right)\right], \\[4pt]
\int_{D_\text{hot}}^{D_\text{dry}}\frac{D}{f}\,dD&=\frac{4\,\delta_\text{g}\,c_\text{sat}(T)}{\rho_\text{o}}\,t .
\end{aligned}
$$

<a id="theory-10.19.2-p37"></a>
Time and saturation concentration appear only as a product. We evaluate the integral numerically, with $\delta_\text{g}$ proportional to $T^{1.75}$ and the particle at the temperature of the gas from the moment it enters.

<a id="theory-10.19.2-p38"></a>
The mean free path is a choice inside the model. Particula’s is based on viscosity, and with this molar mass it is 28 nm at 50 °C, not 93 nm. With 28 nm the diameter lost in 10 s roughly doubles, from 11 to 24 nm.

</details>

<a id="theory-10.19.2-p39"></a>
The next block integrates [Equation 10.19.2.8](#theory-10.19.2-eq8) at 50 °C with the properties in the table. It runs on its own and stops at a diameter of 1 nm, which we count as fully evaporated.

```python
import numpy as np
from scipy.integrate import solve_ivp

gas_constant = 8.314462618  # J/(mol K)
reference_temperature, heater_temperature = 298.15, 323.15  # K
dry_diameter = 100e-9  # m
molar_mass, density, accommodation = 0.2, 1400.0, 1.0  # kg/mol, kg/m³, none
temperature_ratio = heater_temperature / reference_temperature
diffusivity = 5e-6 * temperature_ratio**1.75  # m²/s
scaled_enthalpy = 100e3 / (gas_constant * reference_temperature)
saturation_concentration = (  # kg/m³
    1e-9 / temperature_ratio * np.exp(scaled_enthalpy * (1 - 1 / temperature_ratio))
)
mean_speed = np.sqrt(8 * gas_constant * heater_temperature / (np.pi * molar_mass))
mean_free_path = 3 * diffusivity / mean_speed  # m


def diameter_rate(time, diameter):
    knudsen = 2 * mean_free_path / diameter
    transition_factor = (0.75 * accommodation * (1 + knudsen)) / (
        knudsen * (knudsen + 1 + 0.283 * accommodation) + 0.75 * accommodation
    )
    vapor_loss = 4 * diffusivity * saturation_concentration * transition_factor
    return -vapor_loss / (density * diameter)


def evaporated(time, diameter):
    return diameter[0] - 1e-9  # zero at 1 nm


evaporated.terminal = True


for seconds in (1, 10):
    solution = solve_ivp(
        diameter_rate,
        (0, seconds),
        [dry_diameter],
        events=evaporated,
        rtol=1e-8,
        atol=0,
    )
    diameter = solution.y[0, -1]
    volume_fraction = (diameter / dry_diameter) ** 3
    print(f"{seconds} s: {diameter * 1e9:.2f} nm, VFR {volume_fraction:.3f}")
```

```text
1 s: 98.88 nm, VFR 0.967
10 s: 88.70 nm, VFR 0.698
```

<a id="theory-10.19.2-p40"></a>
[Figure 10.19.2.2](#theory-10.19.2-fig2) repeats this over a range of temperatures. The compound loses half its volume at 77 °C when heated for 1 s and at 55 °C when heated for 10 s. A volatility read from the temperature alone would be wrong for at least one of them.

<a id="theory-10.19.2-fig2"></a>
![Calculated volume fraction remaining against heater temperature from 25 to 100 °C for an assumed organic compound. The curve for 10 seconds of heating falls at lower temperatures than the curve for 1 second. At 50 °C the fraction is 0.967 after 1 second and 0.698 after 10 seconds. Half the volume is left at 77 °C after 1 second and at 55 °C after 10 seconds.](../../images/hygroscopic-growth/heated.svg)

[**Figure 10.19.2.2.**](#theory-10.19.2-fig2) Calculated residue of our assumed organic compound, starting at 100 nm, with no measured points. The solid curve is for 1 s of heating and the dash-dotted curve for 10 s. Open markers show the two residues at 50 °C. Filled markers show where half the volume is left.

<a id="theory-10.19.2-p41"></a>
The rate in [Equation 10.19.2.8](#theory-10.19.2-eq8) is proportional to $c_\text{sat}$, so at a fixed temperature ten times the time does the same as ten times the saturation concentration. It also depends on the mean free path assumed for the vapor, so state that choice with any derived volatility.

<a id="theory-10.19.2-p42"></a>
Knowing the time is still not enough. Lower $\alpha$ to 0.1, heat for 1 s at 100 °C, and 54% of the volume remains. A compound with $\alpha=1$ and about a ninth of the saturation concentration leaves the same residue. One residue cannot separate the two.

<a id="theory-10.19.2-p43"></a>
In a real heater, unlike our vapor-free case, the vapor builds up in the gas, and evaporation stops when particle and vapor reach equilibrium. Particles of dicarboxylic acids came close to equilibrium within 15 to 30 s at laboratory concentrations, but size distributions typical of ambient air would need longer than such instruments allow [[12]](#saleh "Saleh et al. (2011) · Abstract, p. 571, and §5, p. 580 · Equilibration of laboratory and ambient aerosols in heated tubes.").

<a id="theory-10.19.2-p44"></a>
Can the particle recover the evaporated compound? Only if the vapor is still present. If the vapor remains, some can condense again as the gas cools, and the second DMA would then read too large a residue. Experiments and simulations found this effect unimportant for typical laboratory and ambient aerosols, though it grows with the amount of aerosol surface competing with the tube walls [[12]](#saleh "Saleh et al. (2011) · §4.5, p. 579, and §5, p. 580 · Recondensation in the cooling section and when it is negligible."). Water uptake can mask a loss in the size reading, but it cannot replace the compound that escaped.

### Back to the two particles

<a id="theory-10.19.2-p45"></a>
Does changing humidity reversibly change particle size? Return to the 100 nm crystal and the drop at 60% RH. For compact salt, our first estimate of 121 nm for the drop becomes [about 126 nm](#theory-10.19.2-p10) when we account for the concentrated solution. Take both particles to 90% RH and both reach 174 nm. Bring them back to 60% and both are now drops of about 126 nm. Take them down to 20% and back to 60% and both are 100 nm crystals. Their sizes depend on the path, but humidity can turn the crystal into the drop again.

<a id="theory-10.19.2-p51"></a>
Heat is different. We expect this pair to survive 10 s at 50 °C, since the salt [began to shrink only above about 100 °C](#theory-10.19.2-p29) in the instrument we quoted. Our assumed organic keeps only 70% of its volume under the same treatment. Carry its vapor away, and no humidity brings the other 30% back.

> While a particle stays a solution, has time to respond and loses only water, its size is path-independent and recoverable. Crystallization costs the first property but not the second. Slow response costs neither, but the particle must be held longer before it is read. Once vapor escapes, recovering the same size need not mean recovering the same material. With every growth factor, report the dry diameter and how it was dried, any shape correction, the humidity and its history, and the time in the instrument.

<a id="theory-10.19.2-p46"></a>
The limit of our result is the single $\kappa$. We took it from growth near 90% RH and it already strained near 60%, where the drop is more concentrated. Cloud formation asks us to stretch it the other way, to drops far more dilute than any in this section. A $\kappa$ measured below saturation is only a prediction there. The two values for ammonium sulfate, 0.53 and 0.61, already hint that one number may not serve both. Does it predict which particles [activate above saturation](../thermodynamics/kappa-kohler-activation.md)? The next section, on [cloud condensation nuclei counters](ccn-counters.md), tests that prediction by counting them.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="uin"></a>
[1] Janek Uin (2024). *3002 Humidified Tandem Differential Mobility Analyzer (HTDMA) Instrument Handbook*. DOE/SC-ARM-TR-161, U.S. Department of Energy, Atmospheric Radiation Measurement user facility. [doi:10.2172/1251403](https://doi.org/10.2172/1251403). §4.0, p. 1, §§7.3–7.4, pp. 4–5, §7.6, p. 5, and Fig. 3, p. 6. Return to [the two classifiers](#theory-10.19.1-p1), [the quoted uncertainties](#theory-10.19.1-p21) or [the flow path](#theory-10.19.2-p6).

<a id="swietlicki"></a>
[2] E. Swietlicki, H.-C. Hansson, K. Hämeri and coauthors (2008). “Hygroscopic properties of submicrometer atmospheric aerosol particles measured with H-TDMA instruments in various environments: a review.” *Tellus B* 60, 432–469. [doi:10.1111/j.1600-0889.2008.00350.x](https://doi.org/10.1111/j.1600-0889.2008.00350.x). P. 436, §2.3.2, p. 437, and p. 439. Return to [the usual humidity](#theory-10.19.1-p1), [multiple charges](#theory-10.19.1-p3), [the shape of dry salt](#theory-10.19.1-p30) or [particles that keep water](#theory-10.19.2-p7).

<a id="gysel"></a>
[3] M. Gysel, G. B. McFiggans and H. Coe (2009). “Inversion of tandem differential mobility analyser (TDMA) measurements.” *Journal of Aerosol Science* 40, 134–151. [doi:10.1016/j.jaerosci.2008.07.013](https://doi.org/10.1016/j.jaerosci.2008.07.013). Checked in the [accepted manuscript](https://www.dora.lib4ri.ch/psi/dload/psi:24993/PDF2/view), abstract and §1, manuscript pp. 1–2 and 4. [Return to the smeared distribution](#theory-10.19.1-p3).

<a id="pk"></a>
[4] M. D. Petters and S. M. Kreidenweis (2007). “A single parameter representation of hygroscopic growth and cloud condensation nucleus activity.” *Atmospheric Chemistry and Physics* 7, 1961–1971. [doi:10.5194/acp-7-1961-2007](https://doi.org/10.5194/acp-7-1961-2007). P. 1962, Eqs. 2 and 6, and Table 1, p. 1965. Return to [the definition of κ](#theory-10.19.1-p5), [the balance of a drop](#theory-10.19.1-p6) or [the two values for ammonium sulfate](#theory-10.19.1-p27).

<a id="duplissy"></a>
[5] J. Duplissy, M. Gysel, S. Sjogren and coauthors (2009). “Intercomparison study of six HTDMAs: results and recommendations.” *Atmospheric Measurement Techniques* 2, 363–378. [doi:10.5194/amt-2-363-2009](https://doi.org/10.5194/amt-2-363-2009). §2.2.2, p. 366, §2.2.4, p. 367, §3.2, p. 369, §4.1.4 and Table 2, p. 373, and §§5.1 and 5.3, p. 376. Return to [the effect of temperature](#theory-10.19.1-p22), [the reference salt](#theory-10.19.1-p26), [the full curve](#theory-10.19.1-p34), [drying the sample](#theory-10.19.2-p7), [the residence time](#theory-10.19.2-p25) or [the shape of the salt](#theory-10.19.1-p30).

<a id="biskos"></a>
[6] G. Biskos, D. Paulsen, L. M. Russell, P. R. Buseck and S. T. Martin (2006). “Prompt deliquescence and efflorescence of aerosol nanoparticles.” *Atmospheric Chemistry and Physics* 6, 4633–4642. [doi:10.5194/acp-6-4633-2006](https://doi.org/10.5194/acp-6-4633-2006). Abstract, p. 4633, text and Fig. 6, p. 4639, and Appendix A, p. 4640. Return to [the transitions of nanoparticles](#theory-10.19.2-p8), [reported shape factors](#theory-10.19.1-p30) or [growth factors below 1](#theory-10.19.1-p31).

<a id="sp"></a>
[7] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Table 10.1, p. 410, §10.2 with Fig. 10.5, p. 411, Eq. 10.64, p. 412, and §10.2.4 with Table 10.5, p. 419. Return to [dissolving and crystallizing](#theory-10.19.2-p1), [the two transitions](#theory-10.19.2-p47), [salts that stay wet](#theory-10.19.2-p7) or [what shifts efflorescence](#theory-10.19.2-p8).

<a id="mikhailov"></a>
[8] E. Mikhailov, S. Vlasenko, S. T. Martin, T. Koop and U. Pöschl (2009). “Amorphous and crystalline aerosol particles interacting with water vapor: conceptual framework and experimental evidence for restructuring, phase transitions and kinetic limitations.” *Atmospheric Chemistry and Physics* 9, 9491–9522. [doi:10.5194/acp-9-9491-2009](https://doi.org/10.5194/acp-9-9491-2009). Abstract, p. 9491, §2, p. 9494, §3.2 and Table 1, p. 9497, §3.3, p. 9498, §§4.1.1 and 4.1.2, p. 9499, Table 2, p. 9500, and Fig. 4a, p. 9501. Return to [the two modes](#theory-10.19.2-p6), [the transitions near 100 nm](#theory-10.19.2-p8), [the measured falling branch and its compaction](#theory-10.19.2-p9) or [slow uptake](#theory-10.19.2-p18).

<a id="chan"></a>
[9] M. N. Chan and C. K. Chan (2005). “Mass transfer effects in hygroscopic measurements of aerosol particles.” *Atmospheric Chemistry and Physics* 5, 2703–2712. [doi:10.5194/acp-5-2703-2005](https://doi.org/10.5194/acp-5-2703-2005). Pp. 2706–2707. Return to [the response of dissolved salt](#theory-10.19.2-p17) or [salts that settled slowly](#theory-10.19.2-p25).

<a id="tritscher"></a>
[10] T. Tritscher, J. Dommen, P. F. DeCarlo and coauthors (2011). “Volatility and hygroscopicity of aging secondary organic aerosol in a smog chamber.” *Atmospheric Chemistry and Physics* 11, 11477–11496. [doi:10.5194/acp-11-11477-2011](https://doi.org/10.5194/acp-11-11477-2011). Pp. 11481–11483, Eq. 3 and Fig. 3. Return to [the instrument](#theory-10.19.2-p28) or [heated ammonium sulfate and the volume fraction remaining](#theory-10.19.2-p29).

<a id="cappa"></a>
[11] C. D. Cappa (2010). “A model of aerosol evaporation kinetics in a thermodenuder.” *Atmospheric Measurement Techniques* 3, 579–592. [doi:10.5194/amt-3-579-2010](https://doi.org/10.5194/amt-3-579-2010). §2, p. 580, Eqs. 3–8. Return to [the thermodenuder](#theory-10.19.2-p28), [the evaporation rate](#theory-10.19.2-p30), [the transition-regime factor](#theory-10.19.2-p35) or [the effect of temperature](#theory-10.19.2-p36).

<a id="saleh"></a>
[12] R. Saleh, A. Shihadeh and A. Khlystov (2011). “On transport phenomena and equilibration time scales in thermodenuders.” *Atmospheric Measurement Techniques* 4, 571–581. [doi:10.5194/amt-4-571-2011](https://doi.org/10.5194/amt-4-571-2011). Abstract, p. 571, §4.5, p. 579, and §5, p. 580. Return to [laboratory and ambient aerosols](#theory-10.19.2-p43) or [recondensation](#theory-10.19.2-p44).
