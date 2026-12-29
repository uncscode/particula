---
theorySection: true
theorySymbols:
  α: local-sticking-probability@theory-10.20-p3
  S: local-saturation-ratio@theory-10.20.1-p2
  D: diameter@theory-10.20.1-p2
  κ: local-hygroscopicity-parameter@theory-10.20.1-p2
  A: local-kelvin-length@theory-10.20.1-p3
  s: local-supersaturation@theory-10.20.1-p1
  N: number-concentration@theory-10.20.2-p1
  F: local-activated-fraction@theory-10.20.2-p2
  σ: local-geometric-standard-deviation@theory-10.20.2-p1
  Φ: local-normal-cumulative-distribution@theory-10.20.2-p2
  n: number-spectrum@theory-10.20.2-p3
  u: natural-log-size@theory-10.20.2-p3
  π: local-circle-constant@theory-10.20.2-p3
  z: local-standardized-log-size@theory-10.20.2-p3
description: Predict how many particles can become cloud droplets from their growth in humid air, then find out what a droplet count can and cannot tell you about that prediction.
---

# 10.20 Cloud condensation nuclei counters

<a id="theory-10.20"></a>
<a id="theory-10.20-fig1"></a>
![Top: in a model at 0.20% supersaturation and κ = 0.53, dry particles larger than 86.5 nm can activate and smaller ones stay haze. Bottom: an example counter’s light beam registers a wet drop larger than 1 µm but not a smaller one. The two halves have different scales.](../../images/ccn-counters/toc.svg)

<a id="theory-10.20-p1"></a>
Take 1000 dry particles in each cubic centimeter of air. Give them a lognormal size distribution with a median diameter of 80 nm and a geometric standard deviation of 1.5. About two thirds lie between 53 and 120 nm. For this calculation, give every particle the same hygroscopicity parameter κ = 0.53, the [published mean from the growth of ammonium sulfate in humid air](hygroscopic-growth.md#theory-10.19.1-p5). Now raise the water vapor to 0.20% above saturation and hold it there. Small particles swell to a stable size and stop, as *haze*. Large ones can *activate*, which means that they grow past the point where haze stops and keep growing for as long as the vapor lasts. How many can activate? Before looking at any droplet count, we can commit to an answer of 424 per cubic centimeter, or 42.4%. Those are the particles larger than 86.5 nm when dry. So growth below saturation can predict the activated fraction, provided that the particles take up water above saturation as they did below it, and that we know their dry sizes and the supersaturation.

<a id="theory-10.20-p2"></a>
This population is synthetic, and 424 is a calculation. To test it on real air we would need a *cloud condensation nuclei* (CCN) counter, an instrument that exposes particles to a set supersaturation and counts the drops that grow. Its supersaturation is usually assigned with the help of a salt and a model. And it counts drops above a chosen size, which is not the same as counting activated ones. Keep three questions apart for each particle. Is it large enough to activate? Has it grown past its critical size yet? Is its drop wide enough to be counted? This section predicts the first, follows the other two into the counter, and ends with two field sites where growth and droplets were both measured.

## Knowledge graph

<a id="theory-10.20-fig2"></a>
<img src="../../images/ccn-counters/graph.svg" width="400" alt="Concept map of how a predicted activation cutoff relates to a droplet count, using model values. Start at κ from growth, 0.53 from water uptake near 90% relative humidity. Beside it is supersaturation, 0.20%, assigned by salt calibration. Each lowers the activation cutoff as it rises, and the two trade off in one count. The cutoff, the quantity at the center, is a dry diameter of 86.5 nm at 0.20% and 137 nm at 0.10%. It splits a synthetic distribution of dry sizes, with 42% of the particles above it at 0.20%. Particles above the cutoff can activate, and an activated drop is counted once it grows wider than 1 µm. Particles below the cutoff stay haze, and at 0.10% some haze is also wider than 1 µm. Two model examples at the bottom show that counted and activated can disagree. At 0.10% the haze example is at equilibrium. The 130 nm particle stays haze at 1.058 µm, below its critical 1.291 µm. At 0.20% a 90 nm particle grows past its critical 0.744 µm to 0.885 µm in 6 seconds from 95% RH with a sticking probability of 0.1. It has activated but is still too small to count.">

<a id="theory-10.20-p3"></a>
Start at the *hygroscopicity parameter* κ and follow the heavy arrows. For this prediction we assume that the value inferred from the growth factor, $\kappa_\text{HGF}$, also applies at activation. It joins the supersaturation to set a cutoff in dry size, and either one lowers the cutoff as it rises. The cutoff splits the population, and the part above it, 42% here, can activate. Follow the arrow from activation to counting. A drop must grow past 1 µm before leaving the tube. At 0.10% the cutoff moves to 137 nm and a second route appears. Some haze is wider than 1 µm and is counted although it never activated. The two drops at the bottom are exceptions. The rings mark their critical wet sizes. On the right, the sticking probability $\alpha$ is 0.1. One in ten water molecules striking the drop sticks. The dotted line at the top is the harder problem. One count cannot tell a higher κ from a higher supersaturation. So we need to know how the supersaturation is assigned.

<a id="theory-10.20.1"></a>
## 10.20.1 Supersaturation calibration

### Which particles activate?

<a id="theory-10.20.1-p1"></a>
The *supersaturation* $s$ is the excess of the water vapor pressure over its saturation value, as a fraction of that value. A setting of 0.20% means $s=0.002$. In a common design, the sample flows down the center of a tube with a wet wall that gets warmer along the way. Water vapor diffuses inward faster than heat, which keeps the centerline supersaturated [[1]](#rose "Rose et al. (2008) · §2.1, p. 1154 · Design of the continuous-flow counter and origin of the centerline supersaturation."). No sensor reads that excess directly. Calibration infers it from the size at which a known salt activates, so we first need the rule that links the two.

<a id="theory-10.20.1-p2"></a>
A particle in that air takes up water until its vapor pressure matches the surroundings, if a stable size exists. Let $D_\text{dry}$ and $D_\text{wet}$ be its dry and wet diameters. The [balance of Section 10.19](hygroscopic-growth.md#theory-10.19.1-eq2) gives the *saturation ratio* $S_\text{eq}$, the vapor pressure over the drop divided by the saturation value, from these diameters and the hygroscopicity parameter $\kappa$ [[2]](#pk "Petters & Kreidenweis (2007) · p. 1962, Eq. 6 · Saturation ratio over a drop, with the critical supersaturation at its maximum.").

<a id="theory-10.20.1-eq1"></a>
[Equation 10.20.1.1](#theory-10.20.1-eq1)

$$
S_\text{eq}(D_\text{wet})=
\frac{D_\text{wet}^3-D_\text{dry}^3}{D_\text{wet}^3-D_\text{dry}^3+\kappa D_\text{dry}^3}\,
\exp\!\left(\frac{A}{D_\text{wet}}\right) .
$$

<a id="theory-10.20.1-p3"></a>
The *Kelvin length* $A=2.10$ nm carries the effect of curvature, with the [same surface tension, density and temperature as before](hygroscopic-growth.md#theory-10.19.1-p7). It depends on temperature. Changing only the temperature from 25 °C to 15 °C multiplies the Kelvin length and each dry cutoff by 298.15/288.15, an increase of 3.5%. In real water the surface tension and density also change. For each dry size the curve rises to a peak above saturation and then falls. The wet diameter at the peak is the *critical wet diameter*. If the peak lies above the surrounding vapor, the particle stops at a stable size on the rising side and stays haze. If the peak lies below it, there is no size at which to stop. The particle *can activate*, and it *has activated* once it grows past its critical wet diameter. The [activation calculation in terms of radius](../clouds/kohler-activation.md#theory-6.1.2-p1) locates the same peak. Here we report its wet diameter.

<a id="theory-10.20.1-p4"></a>
A larger dry particle has a lower peak. Each supersaturation therefore has a boundary in dry size, the *critical dry diameter* $D_\text{c}$. Particles larger than $D_\text{c}$ can activate, and smaller ones stay haze. At the boundary itself the peak just touches the surrounding vapor,

<a id="theory-10.20.1-eq2"></a>
[Equation 10.20.1.2](#theory-10.20.1-eq2)

$$
1+s=\max_{D_\text{wet}}\,S_\text{eq}(D_\text{wet})
\quad\text{at}\quad D_\text{dry}=D_\text{c} .
$$

<a id="theory-10.20.1-p5"></a>
For $\kappa=0.53$ and $s=0.002$ the solution is $D_\text{c}=86.5$ nm. The peak for that dry size lies at a wet diameter of 701 nm, where nearly all of the drop is water. For drops this dilute, the condition reduces to an approximate formula [[2]](#pk "Petters & Kreidenweis (2007) · p. 1964, Eq. 10 · Approximate relation between dry diameter, critical saturation and the hygroscopicity parameter, for κ above 0.2.").

<a id="theory-10.20.1-eq3"></a>
[Equation 10.20.1.3](#theory-10.20.1-eq3)

$$
D_\text{c}\approx A\left[\frac{4}{27\,\kappa\,\ln^2(1+s)}\right]^{1/3} .
$$

<a id="theory-10.20.1-p6"></a>
It gives 86.53 nm instead of 86.49. We use it to see how the inputs trade against each other, and the full curve for every number. To this approximation, only the product $\kappa\ln^2(1+s)$ matters. So a less hygroscopic particle at a suitably higher supersaturation has the same cutoff.

<details class="theory-proof">
<summary>Show full derivation · The dilute limit of the peak</summary>

<a id="theory-10.20.1-p7"></a>
Take the logarithm of [Equation 10.20.1.1](#theory-10.20.1-eq1). When the drop is much larger than its dry particle, $D_\text{wet}^3\gg D_\text{dry}^3$, the first factor contributes $-\kappa D_\text{dry}^3/D_\text{wet}^3$. Set the derivative with respect to $D_\text{wet}$ to zero to find the wet diameter $D_\text{peak}$ at the maximum, and put it back.

<a id="theory-10.20.1-eq4" tabindex="-1"></a>
[Equation 10.20.1.4](#theory-10.20.1-eq4) · Position and height of the peak

$$
\begin{aligned}
\ln S_\text{eq}&\approx\frac{A}{D_\text{wet}}-\frac{\kappa D_\text{dry}^3}{D_\text{wet}^3}, \\[4pt]
D_\text{peak}^2&=\frac{3\kappa D_\text{dry}^3}{A}, \\[4pt]
\ln S_\text{eq}(D_\text{peak})&=\frac{A}{D_\text{peak}}-\frac{A}{3D_\text{peak}}=\frac{2A}{3D_\text{peak}} .
\end{aligned}
$$

<a id="theory-10.20.1-p8"></a>
Square the last line and substitute the second to get $\ln^2 S_\text{eq}=4A^3/(27\kappa D_\text{dry}^3)$. Set this equal to $\ln^2(1+s)$ and solve for the dry diameter to recover [Equation 10.20.1.3](#theory-10.20.1-eq3). In our case $(701/86.5)^3\approx530$, so the assumption holds. Its authors recommend the formula for $\kappa$ above 0.2. For very small $\kappa$ it diverges and the full curve does not. At 0.20% it puts the cutoff 0.05% too high for $\kappa=0.53$ and 3% too high for $\kappa=0.01$. The [activation page](../thermodynamics/kappa-kohler-activation.md) solves the full condition.

</details>

### Where does the 0.20% come from?

<a id="theory-10.20.1-p9"></a>
The operator sets a temperature difference along the tube. To learn which supersaturation it produces, select dry salt particles of one size, count all of them with one instrument and the drops with the CCN counter, and repeat for other sizes. The counted fraction climbs from near 0 to near 1. Fit a curve to it. The dry diameter halfway up is taken as the critical dry diameter of the salt, and a Köhler model like [Equation 10.20.1.2](#theory-10.20.1-eq2) converts it to a supersaturation [[1]](#rose "Rose et al. (2008) · §2.3.1, p. 1155, Eq. 1, and §2.3.2, p. 1158 · Fit of the activation diameter and its conversion to an effective supersaturation.").

<a id="theory-10.20.1-p10"></a>
Suppose the halfway diameter for ammonium sulfate is 82.533 nm. We keep the extra digits here to compare two models. With $\kappa=0.61$, the [activation value from a thermodynamic model](hygroscopic-growth.md#theory-10.19.1-p27), the setting is 0.200%. With 0.53 it is 0.2145%. The column is the same and so are the counts. Only the label has changed, by 7%.

<a id="theory-10.20.1-p11"></a>
How large are such errors in practice? One laboratory characterized a single counter in detail. Five of its twelve entries follow. They apply above 0.1% supersaturation and are relative, so 5% of a 0.20% setting is 0.01 percentage points [[1]](#rose "Rose et al. (2008) · Table 4, p. 1170 · Characteristic uncertainties of the effective supersaturation above 0.1%.").

| Source | Effect on the supersaturation |
| --- | ---: |
| Repeats within one experiment | ±1% |
| Conditions during a field campaign, weeks | ±5% |
| Change of the instrument over months | −10% |
| Doubly charged salt particles | up to +3% |
| Choice of water activity model for ammonium sulfate | −16 to +21% |

<a id="theory-10.20.1-p12"></a>
The first two rows are standard deviations and the others are largest deviations, so do not add them as if they were alike. The last row includes models that the authors advise against. It is a reason to report the model, and not an error bar for a careful calibration. A handbook for a similar counter quotes 3% above 0.1% supersaturation, citing an earlier version of the same study [[3]](#uin "Uin & Enekwizu (2024) · §7.3, p. 5 · Accuracy of supersaturation above and below 0.1%."). In that study, 3% is about how far a straight line in temperature difference misses the calibration points [[1]](#rose "Rose et al. (2008) · §3.3, p. 1161, and Table 1 · Linear calibration fit, four higher settings and the lowest row at a temperature difference of 1.84 K."). At the lowest setting the line gave 0.044% against a salt calibration of 0.062%. With the salt value as the reference, the line was about 29% low. We will use ±3% to see how sensitive the count is. It leaves out field variability, drift and the choice of salt model.

<a id="theory-10.20.1-p13"></a>
The upper end of the salt model range, +21%, comes from fitting water activity to growth below saturation. Extended upward, that model put the critical supersaturation of ammonium sulfate 8 to 21% above a reference thermodynamic model [[1]](#rose "Rose et al. (2008) · §3.7.2, p. 1167, model AP2, and Eq. A8, p. 1172 · Critical supersaturation from a water activity fitted to humidified growth, relative to the reference model AP3."). If the reference is right, growth data for this salt make it look harder to activate than it is. This compares two models. No drops were counted to decide between them.

<a id="theory-10.20.1-p14"></a>
Two consequences follow. Using the same ammonium sulfate particles and model at the calibration setting returns the $\kappa$ we assumed. That checks consistency, but gives no independent test of the salt model. For any other particle, the supersaturation carries the salt model with it. With that recorded, we can make the prediction.

<a id="theory-10.20.2"></a>
## 10.20.2 Activated fraction and inferred hygroscopicity parameter

### How many particles lie above the cutoff?

<a id="theory-10.20.2-p1"></a>
Let $N_\text{tot}=1000$ cm⁻³ be the number of dry particles per volume of air. Our synthetic population is one [lognormal mode](../properties/modes-moments.md#theory-3.2.2-p2) with a median dry diameter $D_\text{g}=80$ nm and a geometric standard deviation $\sigma_\text{g}=1.5$. All particles share $\kappa=0.53$. They are compact spheres with one charge each, so the [mobility diameter](../properties/equivalent-diameters.md#theory-3.4.2-p10) that a sizing instrument reports is also the diameter that sets their volume.

<a id="theory-10.20.2-p2"></a>
Let $N_\text{act}$ be the number that can activate, the part of the distribution above $D_\text{c}$. Dividing by the total gives the *activated fraction* $F$. It is a prediction for particles held at the supersaturation long enough, and does not yet say what a counter reports. For a lognormal mode it needs only $\Phi$, the cumulative distribution of a standard normal variable.

<a id="theory-10.20.2-eq1"></a>
[Equation 10.20.2.1](#theory-10.20.2-eq1)

$$
F=\frac{N_\text{act}}{N_\text{tot}}
=\Phi\!\left(\frac{\ln(D_\text{g}/D_\text{c})}{\ln\sigma_\text{g}}\right) .
$$

<details class="theory-proof">
<summary>Show full derivation · The tail of a lognormal mode</summary>

<a id="theory-10.20.2-p3"></a>
Measure size by $u=\ln(D/D_\text{g})$ and let $n_u$ be the number concentration per unit $u$. It is a normal curve centered at zero with standard deviation $\ln\sigma_\text{g}$, and $\pi$ is the circle constant. Integrate from the cutoff upward and substitute $z=u/\ln\sigma_\text{g}$.

<a id="theory-10.20.2-eq2" tabindex="-1"></a>
[Equation 10.20.2.2](#theory-10.20.2-eq2) · Integral above the cutoff

$$
\begin{aligned}
n_u&=\frac{N_\text{tot}}{\sqrt{2\pi}\,\ln\sigma_\text{g}}
\exp\!\left(-\frac{u^2}{2\ln^2\sigma_\text{g}}\right), \\[4pt]
N_\text{act}&=\int_{\ln(D_\text{c}/D_\text{g})}^{\infty}n_u\,du
=\frac{N_\text{tot}}{\sqrt{2\pi}}\int_{\ln(D_\text{c}/D_\text{g})/\ln\sigma_\text{g}}^{\infty}e^{-z^2/2}\,dz .
\end{aligned}
$$

<a id="theory-10.20.2-p4"></a>
Divide the second line by $N_\text{tot}$. What remains, $1/\sqrt{2\pi}$ times the integral, is one minus $\Phi$ at the lower limit. By symmetry that equals $\Phi$ at the limit with its sign reversed, which gives [Equation 10.20.2.1](#theory-10.20.2-eq1). A cutoff at the median gives $F=1/2$, as it should.

</details>

<a id="theory-10.20.2-p5"></a>
At 0.20% the argument is $\ln(80/86.49)/\ln1.5=-0.192$, so $F=0.424$. What happens if you halve the supersaturation? Decide before you read the output.

```python
import numpy as np
import particula as par
from scipy.stats import norm

number_concentration = 1000.0  # cm⁻³, all dry particles
median_dry_diameter = 80e-9  # m
geometric_standard_deviation = 1.5
growth_kappa = 0.53  # from growth near 90% RH

kelvin_radius = par.particles.get_kelvin_radius(
    effective_surface_tension=0.072,  # N/m
    effective_density=997.0,  # kg/m³
    molar_mass=0.01801528,  # kg/mol
    temperature=298.15,  # K
)


def get_cutoff(kappa, supersaturation_percent):
    return par.particles.get_kappa_kohler_critical_dry_diameter(
        kappa,
        saturation_ratio=1 + supersaturation_percent / 100,
        kelvin_diameter=2 * kelvin_radius,  # this function takes diameters
    )


for supersaturation_percent in (0.10, 0.20, 0.40):
    cutoff = get_cutoff(growth_kappa, supersaturation_percent)
    activated_fraction = norm.cdf(
        np.log(median_dry_diameter / cutoff)
        / np.log(geometric_standard_deviation)
    )
    eligible = number_concentration * activated_fraction
    print(
        f"{supersaturation_percent:.2f}%: cutoff {cutoff * 1e9:.1f} nm, "
        f"{eligible:.0f} cm⁻³ can activate"
    )
```

```text
0.10%: cutoff 137.3 nm, 91 cm⁻³ can activate
0.20%: cutoff 86.5 nm, 424 cm⁻³ can activate
0.40%: cutoff 54.5 nm, 828 cm⁻³ can activate
```

<a id="theory-10.20.2-p6"></a>
Halving the supersaturation cuts the number by more than a factor of four, because the cutoff moves from near the median into the thin upper tail. To predict for your own aerosol, replace $\kappa$ and the three numbers that describe the population, and use the surface tension and density at the column temperature. If your instrument reports number per decade, multiply by the width of each bin in $\log_{10}D_\text{dry}$ above the cutoff, including the part of the bin the cutoff splits. Sum those contributions. If κ varies with size, compare each size with the cutoff for its own κ.

<a id="theory-10.20.2-fig1"></a>
![Calculated activation of a synthetic population of 1000 dry particles per cubic centimeter, on a logarithmic dry diameter axis. Upper panel: a bell-shaped number distribution centered at 80 nm. At 0.20% supersaturation and κ = 0.53 the cutoff is 86.5 nm, and the shaded part above it holds 424 per cubic centimeter, 42.4%. Lower panel: the number that can activate falls as the cutoff grows. For κ = 0.53, circles mark 828 at 0.40%, 424 at 0.20% and 91 at 0.10%. A diamond marks 469 for κ = 0.61 at 0.20%, the same eligible number as κ = 0.53 at 0.2145%.](../../images/ccn-counters/activation.svg)

[**Figure 10.20.2.1.**](#theory-10.20.2-fig1) Calculated activation of our synthetic population, with no measured points and no counter. Above, the curve gives the number per decade of dry diameter $D_\text{dry}$. The shaded tail holds the *eligible* particles, those large enough to activate at 0.20%. The tail continues beyond the right edge at 250 nm, and the 424 includes it. Below, the curve gives the number of all particles larger than a chosen cutoff. Circles show three settings for κ = 0.53, and the diamond shows κ = 0.61 at 0.20%. Every case lies on one curve, because the predicted number depends on κ and supersaturation only through the cutoff.

<a id="theory-10.20.2-p7"></a>
Which input should we worry about most? Change one at a time at 0.20%. We calculate the shifts before rounding.

| Change at 0.20% | Can activate (cm⁻³) | Shift (cm⁻³) |
| --- | ---: | ---: |
| Supersaturation 3% lower, 0.194% | 404 | −20 |
| Supersaturation 3% higher, 0.206% | 443 | +19 |
| κ = 0.61, the modeled activation value | 469 | +46 |
| κ = 0.33, lowest from growth | 281 | −143 |
| κ = 0.72, highest from growth | 524 | +100 |

<a id="theory-10.20.2-p8"></a>
The last two rows use the range of $\kappa$ published for the growth of ammonium sulfate, 0.33 to 0.72 [[2]](#pk "Petters & Kreidenweis (2007) · Table 1, p. 1965 · Growth-factor-derived mean of 0.53, range 0.33–0.72."). Here that range shifts the prediction more than a 3% change in supersaturation. The choice of salt model can matter just as much as κ. The extremes of −16% and +21% in the first table would shift the number by −108 and +124 cm⁻³. These shifts belong to a cutoff near the median. Far out in a tail, the same errors would give different ones.

### Is every counted drop activated?

<a id="theory-10.20.2-p9"></a>
So far we have asked which particles can grow past the peak. Whether they do so in the time available is a different question, and a counter answers neither. It sees only the size of the drop at the end of the tube. In the instrument we quoted, particles spend about 6 to 12 s in the column, and drops larger than 1 µm are taken as activated [[1]](#rose "Rose et al. (2008) · §2.1, p. 1154 · Residence time and the 1 µm criterion for activated drops."). Being counted and being activated can disagree in either direction.

<a id="theory-10.20.2-p10"></a>
Rose and colleagues usually found unactivated particles far smaller than 1 µm [[1]](#rose "Rose et al. (2008) · §2.1, p. 1154 · Usual size of unactivated particles."). At 0.10%, however, haze can be large. A dry particle of 130 nm with $\kappa=0.53$ needs 0.109% to activate. At 0.10% it settles at 1.06 µm, so a 1 µm threshold would count it although it has not activated. In our population the dry sizes from 127.5 to 137.3 nm behave this way. If every particle reached its equilibrium size, and every one that can activate grew past 1 µm, the counter would report 125 cm⁻³ where 91 can activate. Read as activation, that count implies $\kappa=0.66$. This is a model case that shows what a size threshold can do, and not a reported fault of any instrument.

<a id="theory-10.20.2-p11"></a>
When should you suspect haze? The largest haze at any setting comes from a particle just under the cutoff, and its width is close to $2A/[3\ln(1+s)]$ in the dilute limit. That is 1.40 µm at 0.10% and 0.70 µm at 0.20%. It drops below 1 µm at settings above about 0.14%.

<a id="theory-10.20.2-p12"></a>
At 0.20% the error can run the other way. A dry particle of 90 nm needs only 0.188%, and its critical wet diameter is 0.744 µm. Between there and 1 µm it has activated and is not yet counted. How long that lasts depends on [how fast water enters the drop](../thermodynamics/condensation-kinetics.md). We grew this particle at a constant 0.20%, starting in equilibrium at 95% RH. If every water molecule that strikes the drop sticks, it is 1.45 µm wide after 6 s and would be counted. If one in ten sticks ($\alpha=0.1$), it is 0.885 µm wide, the drop drawn in the map, and passes 1 µm before 12 s. A particle just 0.1% larger than the cutoff reaches only 700.3 nm after 12 s even if every molecule sticks. Its critical wet diameter is 702.0 nm. It can activate but has yet to do so. The supersaturation in a real column varies along the tube, so take these times as a guide only.

<details>
<summary>How to reproduce the growth times</summary>

<a id="theory-10.20.2-p13"></a>
Use SI units and the water properties at 25 °C in the example above. Start the wet diameter $D_\text{wet}$ on the rising side of [Equation 10.20.1.1](#theory-10.20.1-eq1) at $S_\text{eq}=0.95$. Integrate $dD_\text{wet}/dt=4(1.002-S_\text{eq})/(D_\text{wet} R_\text{total})$, updating the equilibrium ratio at each step. The resistance to vapor diffusion and heat loss is $R_\text{total}=\rho/(f \delta_\text{v} c)+\rho L/(k T)\,[L M/(R T)-1]$. Here $\rho$ and $M$ are liquid density and water molar mass, $T=298.15$ K and $R$ is the gas constant. Use vapor diffusivity $\delta_\text{v}=2.5\times10^{-5}$ m²/s, saturated vapor density $c=0.023$ kg/m³, latent heat $L=2.44\times10^6$ J/kg and air thermal conductivity $k=0.026$ W/(m K).

<a id="theory-10.20.2-p14"></a>
For the correction to vapor diffusion use the Knudsen number $\text{Kn}=6\delta_\text{v}/(592\,D_\text{wet})$ with molecular speed 592 m/s, and $f=0.75\alpha(1+\text{Kn})/(\text{Kn}^2+\text{Kn}+0.283\alpha\,\text{Kn}+0.75\alpha)$. This is the Fuchs–Sutugin correction with sticking probability $\alpha$. Heat transfer here uses the continuum limit. Keep the air temperature and vapor supply fixed throughout. For another temperature, update the transport and water properties, including the saturated vapor density.

</details>

<a id="theory-10.20.2-p15"></a>
The *counted fraction*, drops above the threshold divided by all particles, is therefore a separate quantity from $F$. It also contains the [losses](inlet-sampling.md#theory-10.1.1) and [counting efficiencies](inlet-sampling.md#theory-10.1.2) of two instruments. For the total particle count, check [which sizes the condensation counter detects](condensation-counters.md#theory-10.6.1). The [guide to size-resolved CCN experiments](../../guide/processes/ccn-retrieval.md) adds growth time to the calculation.

### What κ does a count imply?

<a id="theory-10.20.2-p16"></a>
For the forward calculation, see [when averaging composition changes the count](../thermodynamics/kappa-kohler-activation.md#when-does-averaging-composition-change-the-count). Now reverse the calculation. To isolate one problem, assume every eligible particle has time to grow past the detection threshold, no haze reaches it and every drop above it is counted. Start with a count and a dry size distribution. Add up particles from the largest downward until the sum equals the count. The size where you stop is taken as $D_\text{c}$, and together with the supersaturation it gives the activation parameter $\kappa_\text{CCN}$. One routine data product documents this method, which assumes that all particles have the same composition [[4]](#kulkarni "Kulkarni et al. (2023) · §2.1, pp. 1–2 · Integration from the largest size downward until the number matches the CCN count, with uniform composition assumed."). If you follow its report by hand, note that Equation 2 as printed contains the factor 1/27 twice. For our cutoff it gives 0.020 instead of 0.53 [[4]](#kulkarni "Kulkarni et al. (2023) · §2.1, p. 2, Eq. 2 · Printed inversion, with 27 in the denominator and 3 inside the cubed bracket. We compared the printed formula only."). Solve [Equation 10.20.1.3](#theory-10.20.1-eq3) for κ instead.

<a id="theory-10.20.2-p17"></a>
Run this block after the first one. It takes our own prediction as if it were a count and asks what $\kappa$ it implies at three supersaturations that differ by 7%.

```python
from scipy.optimize import brentq

droplet_count = 424.0  # cm⁻³, our own prediction used as a count
implied_cutoff = median_dry_diameter * geometric_standard_deviation ** (
    -norm.ppf(droplet_count / number_concentration)
)


def cutoff_error(kappa, supersaturation_percent):
    return get_cutoff(kappa, supersaturation_percent) - implied_cutoff


print(f"implied cutoff: {implied_cutoff * 1e9:.1f} nm")
for supersaturation_percent in (0.186, 0.200, 0.214):
    implied_kappa = brentq(
        cutoff_error, 0.05, 2.0, args=(supersaturation_percent,)
    )
    print(f"if {supersaturation_percent:.3f}%: κ = {implied_kappa:.2f}")
```

```text
implied cutoff: 86.5 nm
if 0.186%: κ = 0.61
if 0.200%: κ = 0.53
if 0.214%: κ = 0.46
```

<a id="theory-10.20.2-p18"></a>
The middle line returns 0.53, which was the input. That checks the algebra. It would return whatever $\kappa$ matched the count, right or wrong, so using it to “predict” the same count tests nothing. The other two lines show what one count leaves open. A count and a dry distribution fix one cutoff, and the cutoff fixes only a combination of $\kappa$ and supersaturation.

<a id="theory-10.20.2-p19"></a>
Would more settings separate the two? Hardly, if the calibration is off by the same factor at each of them. Let the true supersaturation be $s_\text{true}$ while the counter displays $s_\text{set}$, and let $\kappa_\text{app}$ be the apparent hygroscopicity parameter we would infer when the model uses $\kappa$. Then

<a id="theory-10.20.2-eq3"></a>
[Equation 10.20.2.3](#theory-10.20.2-eq3)

$$
\frac{\kappa_\text{app}}{\kappa}\approx
\left(\frac{s_\text{true}}{s_\text{set}}\right)^2,\qquad
\frac{\kappa_\text{app}}{\kappa_\text{salt}}\approx
\left(\frac{D_\text{salt}}{D_\text{c}}\right)^3 .
$$

<a id="theory-10.20.2-p20"></a>
Both forms rest on the dilute formula, so they are close approximations and not identities. In the second, $D_\text{salt}$ is the halfway diameter of the calibration salt at the same setting and $\kappa_\text{salt}$ the value assumed for it. This comparison assumes the same Kelvin length for sample and salt. For the last column below, multiply every displayed supersaturation by $\sqrt{0.61/0.53}\approx 1.07282$. At these higher settings, particles with $\kappa=0.53$ give the same numbers as $\kappa=0.61$, to within 1 cm⁻³ at all three settings.

| Displayed setting | κ = 0.53 | κ = 0.61 | κ = 0.53, about 7.3% higher |
| ---: | ---: | ---: | ---: |
| 0.10% | 91 | 112 | 112 |
| 0.20% | 424 | 469 | 469 |
| 0.40% | 828 | 856 | 856 |

<details class="theory-proof">
<summary>Show full derivation · What a biased supersaturation does to κ</summary>

<a id="theory-10.20.2-p21"></a>
For small $s$, $\ln(1+s)\approx s$. The particles activate at a cutoff set by the true $\kappa$ and $s_\text{true}$. The analysis explains the same cutoff with $\kappa_\text{app}$ and $s_\text{set}$. By [Equation 10.20.1.3](#theory-10.20.1-eq3) the two products must agree. The salt obeys the same formula at the same setting.

<a id="theory-10.20.2-eq4" tabindex="-1"></a>
[Equation 10.20.2.4](#theory-10.20.2-eq4) · One cutoff, two descriptions

$$
\begin{aligned}
\kappa\,s_\text{true}^2&\approx\frac{4A^3}{27D_\text{c}^3}\approx\kappa_\text{app}\,s_\text{set}^2, \\[4pt]
\kappa_\text{salt}\,s_\text{set}^2&\approx\frac{4A^3}{27D_\text{salt}^3} .
\end{aligned}
$$

<a id="theory-10.20.2-p22"></a>
The first line gives the first form of [Equation 10.20.2.3](#theory-10.20.2-eq3). Divide $\kappa_\text{app}s_\text{set}^2$ by the second line and the supersaturation cancels, which gives the second form. Check: $0.53\times1.073^2\approx 0.61$. If the salt itself is the sample, $D_\text{c}=D_\text{salt}$ and $\kappa_\text{app}=\kappa_\text{salt}$, whatever the true supersaturation was.

</details>

<a id="theory-10.20.2-p23"></a>
More settings do help with other explanations. Suppose a tenth of the particles at each dry size never activate over these settings and the rest have $\kappa=0.613$. At 0.20% the count is again 424. At 0.10% it is 101 instead of 91, and at 0.40% it is 771 instead of 828. A prediction for a setting that was kept out of the fit can expose this mixture. It barely registers a calibration error shared by all settings, as the table showed. A second salt with known drying history and shape provides a cross-check, though the calibrations can share errors.

### What happened in the field?

<a id="theory-10.20.2-p24"></a>
Two field records let us compare a prediction from growth with counted drops. What does the growth measurement add? Compare it first with one κ for all sizes and hours. That changes both the average κ and its variation with size. To isolate the value of tracking changes over time, keep a separate mean κ for each dry size and use those means every hour.

<a id="theory-10.20.2-p25"></a>
On Jeju Island, Korea, in 2008, researchers converted growth at about 90% RH to $\kappa$ and applied it to dry size distributions measured at the same time. The table gives the average miss, each one taken without its sign and divided by its own measured count [[5]](#kim "Kim et al. (2011) · §4.3, p. 12638, and Table 5, p. 12639, Methods 1-GF, 3-GF and AR08 · Mean relative deviation of predicted from measured CCN.").

| Supersaturation | Growth, hour by hour | Growth, campaign mean at each size | Fixed κ = 0.3 |
| ---: | ---: | ---: | ---: |
| 0.2% | 28% | 28% | 30% |
| 0.6% | 25% | 26% | 41% |
| 1.0% | 19% | 23% | 28% |

<a id="theory-10.20.2-p26"></a>
At 0.2%, hourly growth and the mean at each size both missed by 28% on average. Yet the standard deviation of those misses fell from 38 percentage points to 20 with hourly measurements. Averages alone hide that gain. The comparison with a single κ changes both the mean and the size dependence. At the higher settings, assigning 0.3 to every size gave larger errors. The authors traced much of the overprediction to particles smaller than 100 nm, for which 0.3 was too high [[5]](#kim "Kim et al. (2011) · Table 5, p. 12639, and §4.3, pp. 12640–12641 · Spread of absolute relative deviations and the role of sub-100 nm particles.").

<a id="theory-10.20.2-p27"></a>
The second record is open data from King Sejong Station, on an island off the Antarctic Peninsula [[6]](#xu "Xu, Yoon & Ceburnis, data set · Hourly growth at 90% RH, dry size distributions and CCN counts, screened for local pollution. Our own selection, prediction and averages."). We used the 373 screened hours, on 104 dates between January 2023 and February 2024, that have growth at five dry sizes, a complete size distribution and all five counter settings. No droplet count was used to choose κ. We compared growth with two constants, our 0.53 and the 0.3 used on Jeju. Here we measure the miss in cm⁻³, so hours with small counts do not carry extra weight in the error. All concentrations below are in cm⁻³. The first two numbers are means over hours. The three errors are mean absolute differences from the count, giving each hour equal weight.

| Setting | Count | From growth | Error, growth | Error, κ = 0.53 | Error, κ = 0.30 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2% | 61.4 | 58.9 | 10.8 | 10.4 | 17.9 |
| 0.4% | 107.5 | 95.3 | 16.8 | 16.3 | 29.0 |
| 0.6% | 128.0 | 122.0 | 16.7 | 15.6 | 28.6 |
| 0.8% | 146.7 | 147.5 | 16.5 | 16.5 | 27.3 |
| 1.0% | 162.2 | 169.4 | 20.0 | 19.9 | 25.4 |

<a id="theory-10.20.2-p28"></a>
Growth beat 0.30 at every setting and did about as well as 0.53. Why did 0.53 work so well here? The five means from growth ranged from 0.51 to 0.55. Using those five means instead of hourly κ gave errors of 10.5, 16.3, 15.8, 16.5 and 19.4 cm⁻³ in order of increasing supersaturation. Tracking κ hour by hour changed the average error by less than 1 cm⁻³ at every setting.

<a id="theory-10.20.2-p29"></a>
The averages hide a good deal. At 0.2% the two means differ by only 4%, yet the mean absolute hourly error is 18% of the mean count, because errors of opposite sign cancel in the mean. The sign also changes with the setting, from 11% too few at 0.4% to 4% too many at 1.0%. At the two highest settings the cutoff falls to about 35 nm and below, the smallest size at which growth was measured, so κ there is an extrapolation.

<a id="theory-10.20.2-p30"></a>
How much of that comparison depends on which hours we have? Hours on one date can share the same air. We drew 104 dates with replacement 10,000 times, keeping each hour paired across methods and the five means fixed. For hourly growth minus the size-specific means, the middle 95% of the resampled differences in mean absolute error included zero at every setting. Against 0.30 the advantage was clearer at 0.2% (−10.5 to −4.0 cm⁻³) than at 1.0% (−12.1 to +1.2). Giving each date equal weight instead of each hour even reversed the last comparison, with errors of 26.7 and 25.6 cm⁻³. This check assumes independent dates. This was a retrospective comparison. Only eight hours fell in June through August. The counter sampled settings in sequence, so the air could change between them.

<details>
<summary>Show the full calculation · From hourly growth to a predicted count</summary>

<a id="theory-10.20.2-p31"></a>
The growth record gives, for each hour and each of five dry diameters (35, 50, 75, 110 and 165 nm), a distribution of growth factors at 90% RH. Set growth factors below 1 to 1. Convert each to $\kappa$ with [Equation 10.20.1.1](#theory-10.20.1-eq1) at $S_\text{eq}=0.9$, and average with the normalized distribution as weights. Interpolate the five means linearly in the logarithm of dry diameter, and hold the end values constant outside the range.

<a id="theory-10.20.2-p32"></a>
A dry size can activate if its $\kappa$ exceeds the value whose peak just touches the surrounding vapor. Because $\kappa$ varies with size, this condition can switch more than once along the size axis. At 21:00 on 30 August 2023, $\kappa$ is zero at 165 nm, and at 0.2% only sizes from 83 to 156 nm can activate. A second interval opens above 263 nm at 0.8% and extends down to 211 nm at 1.0%. Even with $\kappa=0$, the model allows a water film to grow there because $\exp(A/D_\text{dry})$ is below 1.008 at 0.8% and 1.010 at 1.0%, respectively. This assumes a wettable surface. Find every crossing instead of assuming a single cutoff.

<a id="theory-10.20.2-p33"></a>
Add the number between crossings, from 20 nm to the upper edge of the last bin at 305 nm. Treat the number per decade as constant within a bin, with bin edges halfway between centers on the logarithmic axis, and count the fraction of a bin that a crossing leaves. Finally, average the absolute differences with equal weight for each hour. For a fixed κ, replace the interpolated values and keep every other step.

</details>

<a id="theory-10.20.2-p34"></a>
On Jeju, κ inferred from activation was usually larger than κ from simultaneous growth measurements at the same dry size [[5]](#kim "Kim et al. (2011) · §4.2, Fig. 9, p. 12637 · Paired comparisons at 50 and 100 nm in Gosan, 2008."). Even that direct comparison leaves several explanations open. Predictions can come out too low if $\kappa$ rises between 90% RH and activation, if the true supersaturation is higher than displayed, or if dry sizes read too small. The Jeju supersaturation was itself inferred from sodium chloride and a Köhler model [[5]](#kim "Kim et al. (2011) · §2.1, pp. 12628–12629 · Calibration with sodium chloride and the Köhler model used."), and the King Sejong data give only the nominal settings. Each count tests the whole chain at once.

<a id="theory-10.20.2-p35"></a>
To reproduce the table from the [prepared hours](https://github.com/uncscode/particula/blob/main/docs/data/antarctic-ccn/inputs.npz), run [the calculation](https://github.com/uncscode/particula/blob/main/scripts/antarctic_ccn/growth_counts.py) from the repository root with `python scripts/antarctic_ccn/growth_counts.py`. Add `--hour 2023-08-30T21:00` to see an unusual hour. Growth implies κ falls to zero at 165 nm, so within the 20–305 nm calculation range only dry diameters from 83 to 156 nm can activate at 0.2%, giving 22.74 cm⁻³. The [data guide](https://github.com/uncscode/particula/blob/main/scripts/antarctic_ccn/README.md) explains the selection. The [study of the same data](../../studies/literature/antarctic-ccn/index.md) keeps the full spread of $\kappa$ at each size, so its results differ from these.

### What should you check when counts disagree?

<a id="theory-10.20.2-p36"></a>
Suppose you have now counted drops in real air and compared them with a prediction written down beforehand. The pattern across settings suggests what to check first.

| What you find | What could explain it | What to check first |
| --- | --- | --- |
| Agreement at every setting | The chain works, or errors cancel | Repeat with size-selected particles |
| The same shift in implied κ at every setting | κ changes above saturation, or a shared error in supersaturation or dry size | Check dry diameter against a size standard and calibrate with a second salt |
| Too many drops only near 0.1% | Haze above the size threshold, or a straight-line calibration used where it fails | Look at the measured drop sizes |
| Too few drops, with many just under the size threshold | Slow growth or too little time | Allow more time, and recalibrate for the new flow |
| Too few drops at the highest setting | Losses or particles that do not activate | Compare the drop count with the total count |

<a id="theory-10.20.2-p37"></a>
Can subsaturated growth predict the activated fraction? For our salt-like population it gives a definite number before any drop is counted, 424 of 1000 at 0.20%. In real air the prediction was useful but not exact. At 0.2% it missed by 28% on average on Jeju, and by 10.8 cm⁻³ against a mean count of 61.4 at King Sejong. On Jeju it mattered which sizes were assigned a low κ. At King Sejong a single value near the site mean worked well. At both sites, tracking κ hour by hour changed average errors little, though it narrowed the spread of errors on Jeju at 0.2%. These errors describe two sites. They do not set an uncertainty for other air.

> Growth, dry sizes and a supersaturation predict how many particles can activate. A counter reports how many drops grew wide enough in the time they had. The count tests the prediction only if it had no part in choosing κ, and even then it tests κ, dry size, supersaturation, growth time and detection together. With every CCN number, report the supersaturation, the salt and model that assigned it, the drop size threshold and the dry size distribution.

<a id="theory-10.20.2-p38"></a>
For our synthetic population, one dry diameter separated particles that could activate from those that could not. Can we draw a similar line for freezing? If only a few drops freeze, how do we distinguish the effect of the particles from freezing in a blank? The next section, on [ice-nucleating particle measurements](ice-nucleating-particles.md), takes up that question.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="rose"></a>
[1] D. Rose, S. S. Gunthe, E. Mikhailov and coauthors (2008). “Calibration and measurement uncertainties of a continuous-flow cloud condensation nuclei counter (DMT-CCNC): CCN activation of ammonium sulfate and sodium chloride aerosol particles in theory and experiment.” *Atmospheric Chemistry and Physics* 8, 1153–1179. [doi:10.5194/acp-8-1153-2008](https://doi.org/10.5194/acp-8-1153-2008). §2.1, p. 1154, §2.3.1, p. 1155, Eq. 1, §2.3.2, p. 1158, §3.3 and Table 1, p. 1161, §3.7.2, p. 1167, Table 4, p. 1170, and Eq. A8, p. 1172. Return to [the counter](#theory-10.20.1-p1), [the calibration](#theory-10.20.1-p9), [the uncertainties](#theory-10.20.1-p11), [the straight-line fit](#theory-10.20.1-p12), [the growth-based model](#theory-10.20.1-p13), [the 1 µm criterion](#theory-10.20.2-p9) or [the haze example](#theory-10.20.2-p10).

<a id="pk"></a>
[2] M. D. Petters and S. M. Kreidenweis (2007). “A single parameter representation of hygroscopic growth and cloud condensation nucleus activity.” *Atmospheric Chemistry and Physics* 7, 1961–1971. [doi:10.5194/acp-7-1961-2007](https://doi.org/10.5194/acp-7-1961-2007). P. 1962, Eq. 6, p. 1964, Eq. 10, and Table 1, p. 1965. Return to [the curve of a drop](#theory-10.20.1-p2), [the dilute formula](#theory-10.20.1-p5) or [the range of κ from growth](#theory-10.20.2-p8).

<a id="uin"></a>
[3] J. Uin and O. Y. Enekwizu (2024). *Cloud Condensation Nuclei Particle Counter Instrument Handbook*. DOE/SC-ARM-TR-168, U.S. Department of Energy, Atmospheric Radiation Measurement user facility. [OSTI 1251411](https://www.osti.gov/biblio/1251411). §7.3, p. 5. [Return to the quoted accuracy](#theory-10.20.1-p12).

<a id="kulkarni"></a>
[4] G. Kulkarni, M. S. Levin and J. E. Shilling (2023). *Cloud Condensation Nuclei Hygroscopicity Value-Added Product Report*. DOE/SC-ARM-TR-272, U.S. Department of Energy, Atmospheric Radiation Measurement user facility. [Open the report](https://www.arm.gov/publications/tech_reports/doe-sc-arm-tr-272.pdf). §2.1, pp. 1–2. [Return to the inferred κ and Equation 2](#theory-10.20.2-p16).

<a id="kim"></a>
[5] J. H. Kim, S. S. Yum, S. Shim and coauthors (2011). “On aerosol hygroscopicity, cloud condensation nuclei (CCN) spectra and critical supersaturation measured at two remote islands of Korea between 2006 and 2009.” *Atmospheric Chemistry and Physics* 11, 12627–12645. [doi:10.5194/acp-11-12627-2011](https://doi.org/10.5194/acp-11-12627-2011). §2.1, pp. 12628–12629, §4.2, Fig. 9, p. 12637, §4.3, pp. 12638–12641, and Table 5, p. 12639. Return to [the comparison](#theory-10.20.2-p25), [the effect of time](#theory-10.20.2-p26) or [the calibration](#theory-10.20.2-p34).

<a id="xu"></a>
[6] W. Xu, Y. J. Yoon and D. Ceburnis (2026). *Aerosol measurement KSJ station*. Zenodo, CC BY 4.0. [doi:10.5281/zenodo.22008294](https://doi.org/10.5281/zenodo.22008294). We selected hours and calculated predictions and averages from the archived measurements. [Companion article by Xu et al. (2026)](https://doi.org/10.1029/2026GL125204). Return to [the station](#theory-10.20.2-p27).
