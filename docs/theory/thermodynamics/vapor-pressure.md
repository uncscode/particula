---
theorySection: true
theorySymbols:
  e: local-vapor-pressure@theory-4.1.1-p1
  S: local-saturation-ratio@theory-4.1.1-p3
  μ: local-chemical-potential@theory-4.1.1-p5
  R: local-molar-gas-constant@theory-4.1.3-p3
  T: local-temperature@theory-4.1.1-p2
  a: local-water-activity@theory-4.1.2-p1
  γ: local-activity-coefficient@theory-4.1.2-p2
  x: local-mole-fraction@theory-4.1.2-p2
  r: radius@theory-4.1.3-p2
  σ: local-surface-tension@theory-4.1.3-p2
  M: local-water-molar-mass@theory-4.1.3-p3
  ρ: local-liquid-density@theory-4.1.3-p3
  p: local-total-pressure@theory-4.1.3-p5
  V: local-partial-molar-volume@theory-4.1.3-p6
description: Find out why one of two drops of the same solution loses water while the other gains it in the same air, then predict what a change of composition does to both.
---

# 4.1 Vapor pressure, activity and curvature

<a id="theory-4.1"></a>
<a id="theory-4.1-fig1"></a>
![Two drops of the same solution sit in the same humid air. The small drop, 50 nm in radius, loses water to the air. The large drop, 200 nm in radius, gains water from it. No arrow links the drops.](../../images/vapor-pressure/toc.svg)

<a id="theory-4.1-p1"></a>
At 99% relative humidity, how can one drop evaporate while another drop of the same solution grows? Consider two drops at 25 °C with wet radii of 50 and 200 nm. In this example, dissolved material lowers the vapor pressure over a flat pool by 2%. Curvature raises the pressure needed for balance, especially over the smaller drop. The water vapor pressure in the air is 3,137.31 Pa. The large drop needs only 3,121.96 Pa and gains water. The small drop needs 3,171.50 Pa and loses water. A drop of about 103 nm radius would neither gain nor lose water overall.

## Knowledge graph

<a id="theory-4.1-fig2"></a>
<img src="../../images/vapor-pressure/graph.svg" width="360" alt="Concept map of what sets the equilibrium vapor pressure over a drop. Four ideas surround one comparison of two drops made of the same solution, with wet radii of 50 and 200 nanometres. Levels are vapor pressures divided by that of flat pure water at 298.15 kelvin. Flat pure water sets level 1.000, has a higher vapor pressure if warmer, and is also the reference for the air, whose vapor pressure is 0.990 times that of flat pure water. Composition, a water activity of 0.980 in both drops, lowers the level. A curved surface raises it, more for the smaller drop. The 50 nanometre drop ends at 1.001, above the air, and starts to lose water. The 200 nanometre drop ends at 0.985, below the air, and starts to gain water. Composition can also alter surface tension, which changes the effect of curvature. These are starting directions, because moving water changes both activity and size. In a separate schematic with its own scale, more dissolved material lowers the activity from 0.980 to 0.960 at the same radii and surface tension. The levels become 0.980 for the 50 nanometre drop and 0.965 for the 200 nanometre drop. Both are below the air, so both drops gain water. Curved arrows show water moving between a drop and the air. Matching fill marks the same solution, and the dots in the Composition sketch are illustrative.">

<a id="theory-4.1-p2"></a>
Start at the line marked 1.000, the vapor pressure in balance with flat, pure water. Divide each vapor pressure by that reference to read its level on the map. The air is at 0.990. Straight arrows show a level changing. Dissolved material lowers both drops to 0.980, then curvature lifts the 200 nm drop to 0.985 and the 50 nm drop to 1.001. Curved blue arrows show water moving between a drop and the air. The deciding line is the air at 0.990, so the large drop gains and the small one loses. In the lower strip, on its own scale, more dissolved material brings both levels below the air. Only the small drop reverses direction. How can we find each step in pascals?

<a id="theory-4.1.1"></a>
## 4.1.1 Pure-component saturation

<a id="theory-4.1.1-p1"></a>
[Section 1.4](hydrostatic-balance.md#theory-1.4.3-p7) compared the vapor in rising air with flat, pure water and left real drops for later. We pick up there. Water molecules leave a liquid surface and return to it all the time. At balance they keep crossing, but as many return as leave. Call the partial pressure of water vapor $e$, in Pa. Over flat, pure water, balance occurs at the [saturation vapor pressure](hydrostatic-balance.md#theory-1.4.3-p1) $e_\text{sat}$, which rises steeply with temperature.

<a id="theory-4.1.1-p2"></a>
Air and drops share one temperature, $T=298.15$ K, throughout this section. For this example we set $e_\text{sat}=3{,}169$ Pa. A standard table lists 3,169.9 Pa [[1]](#nist "Harvey (1998) · NISTIR 5078, Table 1, p. 4, 25 °C row · Saturation pressure and liquid density of pure water."), and the curve in §1.4, with its own rounded constants, gives 3,166. At fixed relative humidity, changing this reference scales the air and surface vapor pressures together. The direction of water exchange stays the same.

<a id="theory-4.1.1-p3"></a>
Divide the vapor pressure in the air by this reference to get the *saturation ratio* $S$, a pure number. Relative humidity is the same ratio in percent.

<a id="theory-4.1.1-eq1"></a>
[Equation 4.1.1.1](#theory-4.1.1-eq1)

$$
S=\frac{e}{e_\text{sat}} .
$$

<a id="theory-4.1.1-p4"></a>
At $S=0.990$ the air holds water vapor at 0.990 × 3,169 = 3,137.31 Pa. That is 31.69 Pa too little to balance flat, pure water, so a pool of it would start to evaporate. At the temperature of the air, flat, pure water never gains from air below 100% humidity. Yet our large drop does.

<details class="theory-proof">
<summary>Show full derivation · What balance means for a molecule</summary>

<a id="theory-4.1.1-p5"></a>
Let $\mu$ be the *chemical potential* of water, in J mol⁻¹. It is the rate at which a phase’s Gibbs energy changes per mole of water added, at fixed temperature, pressure and other amounts. Water tends to pass from higher $\mu$ to lower, and at balance the vapor and liquid values are equal [[2]](#sp "Seinfeld & Pandis (2016) · §10.1.3, p. 401, Eq. 10.28, applied in §10.1.5, p. 404 · Equal chemical potentials of a species in the gas and the liquid."). Treat the vapor as an ideal gas, with the [molar gas constant](air-composition.md#theory-1.1.1-p2) $R=8.314462618$ J mol⁻¹ K⁻¹. The gas constants in §1.4 were per kilogram. At fixed temperature the ideal vapor obeys $d\mu=RT\,de/e$. Integrate from $e_\text{sat}$ to $e$.

<a id="theory-4.1.1-eq2" tabindex="-1"></a>
[Equation 4.1.1.2](#theory-4.1.1-eq2) · Vapor measured from saturation

$$
\begin{aligned}
\mu_\text{vap}-\mu_\text{ref}&=\int_{e_\text{sat}}^{e}RT\,\frac{de'}{e'} \\[4pt]
&=RT\ln S .
\end{aligned}
$$

<a id="theory-4.1.1-p6"></a>
Here $\mu_\text{ref}$ belongs to flat, pure water at the same temperature. At $S=1$ the difference is zero, as it should be. At $S=0.990$ the vapor sits 24.9 J mol⁻¹ below the pure liquid, so the liquid starts to evaporate.

<a id="theory-4.1.1-p7"></a>
The flat reference water, the flat solution and the drops all sit under the same air pressure. Tables usually give $e_\text{sat}$ for water under its own vapor alone. The pressure of the surrounding air raises it slightly [[3]](#devoe "DeVoe (2020) · §12.8.1, p. 400, Eq. 12.8.3 · Pressure on a liquid raises the vapor pressure that balances it."). We neglect that small change and use 3,169 Pa for the humidity, the activity and both drops. We keep the much larger pressure jump across a curved surface.

</details>

<a id="theory-4.1.2"></a>
## 4.1.2 Solution activity

<a id="theory-4.1.2-p1"></a>
Now dissolve something that does not evaporate, and keep the surface flat. A lower vapor pressure is enough to balance the water in this solution. We measure how much lower with the *water activity* $a$, a pure number that equals 1 for pure water [[4]](#tb "Zuend (2022), in Topping & Bane, eds. · §3.1, pp. 81–82, Eqs. 3.6–3.9 · Activity with the pure liquid as reference, and its ratio of vapor pressures over a flat surface."). Over the flat solution, balance occurs at

<a id="theory-4.1.2-eq1"></a>
[Equation 4.1.2.1](#theory-4.1.2-eq1)

$$
e_\text{flat}=a\,e_\text{sat},\qquad a=\gamma x .
$$

<a id="theory-4.1.2-p2"></a>
Here $x$ is the mole fraction of water in the liquid and $\gamma$ is its *activity coefficient*, which accounts for departures from ideal mixing [[2]](#sp "Seinfeld & Pandis (2016) · §10.1.5, p. 407, Eqs. 10.48–10.51 · Activity as activity coefficient times mole fraction, with vapor pressure over a flat solution."). If the mixture is ideal, $\gamma=1$ and activity equals mole fraction, which is Raoult’s law [[3]](#devoe "DeVoe (2020) · §9.4.1, pp. 248–249, Eqs. 9.4.1–9.4.2 · Raoult’s law, with the pure liquid at the temperature and pressure of the mixture. Nonelectrolytes."). Salt solutions can depart strongly from it, so their activity is usually measured or [modeled](equilibria-theory.md#from-aiomfac-activities-to-coexisting-liquids). We simply set $a=0.980$ in both drops. That does not mean that 2% of the molecules are solute.

<a id="theory-4.1.2-p3"></a>
The flat solution balances at 0.980 × 3,169 = 3,105.62 Pa. The air holds 31.69 Pa more than that, so a flat pool of this solution would gain water at 99% humidity. Dissolved material has reversed the direction.

<details class="theory-proof">
<summary>Show full derivation · From activity to vapor pressure</summary>

<a id="theory-4.1.2-p4"></a>
Activity states how far the solute lowers the chemical potential of water in the liquid, at the temperature and pressure of the reference water. Set that equal to the vapor’s value from [Equation 4.1.1.2](#theory-4.1.1-eq2), taken at the balance pressure $e_\text{flat}$.

<a id="theory-4.1.2-eq2" tabindex="-1"></a>
[Equation 4.1.2.2](#theory-4.1.2-eq2) · Balance over the flat solution

$$
\begin{aligned}
\mu_\text{ref}+RT\ln a&=\mu_\text{ref}+RT\ln\frac{e_\text{flat}}{e_\text{sat}}, \\[4pt]
a&=\frac{e_\text{flat}}{e_\text{sat}} .
\end{aligned}
$$

<a id="theory-4.1.2-p5"></a>
Our $a$ describes composition alone. Some texts also put the effect of pressure on the liquid into the activity [[3]](#devoe "DeVoe (2020) · §9.7, p. 271, Eq. 9.7.1, and Table 9.5, p. 274 · Activity that depends on pressure through a pressure factor."). The liquid in a small drop is under extra pressure, and we account for that next. Using an activity that already includes it would count curvature twice.

</details>

<a id="theory-4.1.2-p6"></a>
It is tempting to stop here and compare humidity with activity. Since 0.990 exceeds 0.980, both drops should gain. That rule holds for a flat surface. Both drops have the same activity, so any difference between them must come from their size.

<a id="theory-4.1.3"></a>
## 4.1.3 Kelvin curvature correction

### Squeeze the liquid

<a id="theory-4.1.3-p1"></a>
A drop’s surface pulls inward, a little like the skin of a balloon, so the liquid inside is under more pressure than the air outside. Extra pressure on a liquid slightly raises the vapor pressure needed to balance it.

<a id="theory-4.1.3-p2"></a>
As in [§3.4](../properties/equivalent-diameters.md#theory-3.4.1-p1), say which size you mean. Let $r$ be the radius of the wet, spherical drop in m, water and solute together, and $\sigma$ its surface tension in N m⁻¹. The extra pressure inside is $2\sigma/r$ [[3]](#devoe "DeVoe (2020) · §8.1.5, p. 200, Eq. 8.1.16 · Laplace equation for the pressure inside a drop. Page 201 extends it to mixtures."). With $\sigma=0.072$ N m⁻¹, the value for pure water near 25 °C [[2]](#sp "Seinfeld & Pandis (2016) · §10.3, p. 422, Table 10.6 · Surface tension of water at 298 K, 72 dyn/cm."), that comes to 0.72 MPa in the large drop and 2.88 MPa in the small one, about 28 atmospheres. The effect on the vapor is far milder. Those 28 atmospheres raise the balancing vapor pressure by 2.1%.

<a id="theory-4.1.3-p3"></a>
Let $M=0.01801528$ kg mol⁻¹ be the molar mass of water, and let $\rho=997$ kg m⁻³ be the density of liquid water [[1]](#nist "Harvey (1998) · NISTIR 5078, Table 1, p. 4, 25 °C row · Liquid density, 997.00 kg/m³."). The molar gas constant is $R=8.314462618$ J mol⁻¹ K⁻¹. Curvature multiplies the flat-solution pressure by the *Kelvin factor*, the exponential below. The vapor pressure in balance with the drop is [[2]](#sp "Seinfeld & Pandis (2016) · §17.1.3, p. 712, Eq. 17.10 · Solution drop with activity and curvature as separate factors, written with diameter. Eq. 10.86, p. 421, gives the radius form for a pure drop.") [[5]](#rose "Rose et al. (2008) · Appendix A, pp. 1170–1171, Eqs. A1 and A3 · Saturation ratio as water activity times the Kelvin term, written with wet diameter.")

<a id="theory-4.1.3-eq1"></a>
[Equation 4.1.3.1](#theory-4.1.3-eq1)

$$
e_\text{eq}=a\,e_\text{sat}\exp\!\left(\frac{r_\text{K}}{r}\right),\qquad
r_\text{K}=\frac{2\sigma M}{RT\rho} .
$$

<a id="theory-4.1.3-p4"></a>
This form treats the vapor as an ideal gas and the drop as one uniform liquid at the temperature of the air. The activity $a$ is the value for a flat surface under the same air pressure. Two values for pure water stand in for those of the solution. They are the surface tension $\sigma$ and the molar volume $M/\rho$.

<details class="theory-proof">
<summary>Show full derivation · From surface tension to vapor pressure</summary>

<a id="theory-4.1.3-p5"></a>
Cut the drop in half in your mind. Write $p$ for total pressure, $p_\text{liq}$ inside the drop and $p_\text{air}$ outside. The excess pressure pushes the halves apart over the area $\pi r^2$ of the cut. Surface tension holds them together along its edge, of length $2\pi r$. The two forces balance, and dividing by $\pi r^2$ gives the first line below.

<a id="theory-4.1.3-p6"></a>
At fixed temperature and composition, each pascal raises the chemical potential of water by $V$, the *partial molar volume*. This is the rate at which the solution’s volume grows per mole of water added, in m³ mol⁻¹. Treat it as constant while the liquid is squeezed [[3]](#devoe "DeVoe (2020) · §12.8.1, pp. 399–400, Eqs. 12.8.1–12.8.3 · Effect of liquid pressure on the vapor in balance with it, at constant temperature, composition and partial molar volume.").

<a id="theory-4.1.3-eq2" tabindex="-1"></a>
[Equation 4.1.3.2](#theory-4.1.3-eq2) · Pressure and chemical potential inside the drop

$$
\begin{aligned}
p_\text{liq}-p_\text{air}&=\frac{2\sigma}{r}, \\[4pt]
\mu_\text{drop}&=\mu_\text{ref}+RT\ln a \\
&\quad+V\,(p_\text{liq}-p_\text{air}) .
\end{aligned}
$$

<a id="theory-4.1.3-p7"></a>
Substitute the first line into the second. At balance the vapor has the same value, $\mu_\text{ref}+RT\ln(e_\text{eq}/e_\text{sat})$. Cancel $\mu_\text{ref}$ and divide by $RT$.

<a id="theory-4.1.3-eq3" tabindex="-1"></a>
[Equation 4.1.3.3](#theory-4.1.3-eq3) · Balance over the curved solution

$$
\ln\frac{e_\text{eq}}{e_\text{sat}}=\ln a+\frac{2\sigma V}{RT\,r} .
$$

<a id="theory-4.1.3-p8"></a>
Take the exponential of both sides and replace $V$ by $M/\rho$, the molar volume of pure water, to recover [Equation 4.1.3.1](#theory-4.1.3-eq1). The replacement is an approximation for a solution. The error is generally negligible for dilute salt drops near saturation [[5]](#rose "Rose et al. (2008) · Appendix A, p. 1171 · Molar volume of pure water in place of the partial molar volume, for dilute ammonium sulfate and sodium chloride drops."). We assume that it stays small here. A 1% error in $V$ changes $r_\text{K}$ by 1%.

<a id="theory-4.1.3-p9"></a>
We can also check the direction using chemical potential. The difference between vapor in the air and water in the drop is $RT\ln(S/a)-2\sigma V/r$. The first term is 25.2 J mol⁻¹ for both drops. The second is 52.0 J mol⁻¹ at 50 nm and 13.0 at 200 nm. Using unrounded values, the differences are −26.9 and +12.2 J mol⁻¹, so the small drop starts to lose water and the large one to gain.

</details>

<a id="theory-4.1.3-p10"></a>
The length $r_\text{K}$ is the *Kelvin radius*, 1.0496 nm here. It sets the strength of the curvature effect. Both drops have the same Kelvin radius. The Kelvin factor is $\exp(1.0496/200)=1.0053$ for the large drop and $\exp(1.0496/50)=1.0212$ for the small one. Compare each rise with the gap it has to close. The air holds 1.0% more vapor than the flat solution needs. Curvature raises that need by 0.5% for the large drop and 2.1% for the small one.

| Surface | Kelvin factor | Balance (Pa) | Air − balance (Pa) |
| --- | ---: | ---: | ---: |
| Flat pure water | 1.0000 | 3,169.00 | −31.69 |
| Flat solution | 1.0000 | 3,105.62 | +31.69 |
| 200 nm radius | 1.0053 | 3,121.96 | +15.35 |
| 50 nm radius | 1.0212 | 3,171.50 | −34.19 |

<a id="theory-4.1.3-p11"></a>
A positive difference means water enters the liquid. A negative one means water leaves. Compare the last two rows with the 3,137.31 Pa in the air. Curvature uses up about half of the large drop’s margin. It uses up all of the small drop’s margin and more, leaving the air 34.19 Pa short. The air sets the threshold. A drop that balanced at a ratio of 0.995 would need less vapor than pure water, yet it would still lose water to air at 0.990.

### Find the size in balance

<a id="theory-4.1.3-p12"></a>
Somewhere between the two drops lies a radius with no net exchange. Set $e_\text{eq}$ equal to the vapor pressure in the air and solve for $r$.

<a id="theory-4.1.3-eq4"></a>
[Equation 4.1.3.4](#theory-4.1.3-eq4) · Radius in balance, for $S>a$

$$
r_\text{bal}=\frac{r_\text{K}}{\ln(S/a)} .
$$

<a id="theory-4.1.3-p13"></a>
Our inputs give 103.4 nm. At this activity, smaller drops start by losing water and larger ones by gaining it. For a pure liquid, $a=1$, the same formula gives the [critical radius of a new cluster](../dynamics/nucleation-survival.md#theory-5.1.1). [Figure 4.1.3.1](#theory-4.1.3-fig1) shows where the curve crosses the air.

<a id="theory-4.1.3-fig1"></a>
![Water equilibrium saturation ratio against wet radius from 30 to 1000 nanometers, on a logarithmic radius axis, at fixed water activity 0.980. A solid curve falls steeply and then flattens toward a dotted line at 0.980, the large-radius limit. A dashed horizontal line marks the surrounding air at 0.990. The curve crosses it at a diamond at 103.4 nanometers. To the left the curve lies above the air line, the gap is hatched, and drops initially lose water. The 50 nanometer drop is there, at 1.0008. To the right the curve lies below the air line, the gap is dotted, and drops initially gain water. The 200 nanometer drop is there, at 0.9852.](../../images/vapor-pressure/plot.svg)

[**Figure 4.1.3.1.**](#theory-4.1.3-fig1) The curve is $e_\text{eq}/e_\text{sat}$ at 298.15 K, with activity fixed at 0.980 and surface tension at 0.072 N m⁻¹. It meets the air at 103.4 nm. Every point is a separate drop of the same composition, so the curve is not the path of one drop as it grows or shrinks. The radius axis is logarithmic and the vertical axis starts at 0.970.

<a id="theory-4.1.3-p14"></a>
Follow the curve to the right. At 1 µm, the edge of the plot, the ratio is 0.9810. Extending the calculation to 10 µm gives 0.9801. At fixed activity the large-radius limit is 0.980, the activity itself, because a very large drop acts like a flat surface of the same solution. The limit is 1 only for pure water.

<a id="theory-4.1.3-p15"></a>
A balance at finite radius needs air that is moister than the flat solution. If $S=a$, only a flat surface balances and every drop starts by losing water. If $S<a$, even the flat solution loses. When $S$ is only slightly above $a$, the balancing radius is very sensitive. Raise our activity by 0.001 and it moves from 103 to 115 nm. Lower it by 0.001 and it moves to 94 nm.

### Change the activity

<a id="theory-4.1.3-p16"></a>
The map showed that both drops gain at an activity of 0.960. Now keep the air and both radii, and raise the activity from 0.980 to 0.985. Does either drop change direction? Decide before you read the output. Particula takes the flat-solution pressure and the Kelvin factor separately and returns the vapor pressure in the air minus the balancing pressure at the drop. A plus sign means that water starts to condense, and a minus sign that it starts to evaporate.

```python
import numpy as np
import particula as par

flat_pure_pressure = 3169.0  # Pa, over flat pure water at 298.15 K
vapor_pressure = 0.990 * flat_pure_pressure  # Pa, in the air
wet_radius = np.array([50e-9, 200e-9])  # m, wet radii

kelvin_radius = par.particles.get_kelvin_radius(
    effective_surface_tension=0.072,  # N/m
    effective_density=997.0,  # kg/m³, liquid water
    molar_mass=0.01801528,  # kg/mol, water
    temperature=298.15,  # K
)
kelvin_factor = par.particles.get_kelvin_term(wet_radius, kelvin_radius)

print("Air minus drop (Pa)")
print("activity   50 nm   200 nm")
for activity in (0.985, 0.980, 0.960):
    flat_solution_pressure = par.particles.get_surface_partial_pressure(
        flat_pure_pressure, activity
    )
    small, large = par.particles.get_partial_pressure_delta(
        vapor_pressure, flat_solution_pressure, kelvin_factor
    )
    print(f"{activity:.3f}     {small:+6.1f}   {large:+6.1f}")
```

```text
Air minus drop (Pa)
activity   50 nm   200 nm
0.985      -50.4     -0.6
0.980      -34.2    +15.3
0.960      +30.5    +79.1
```

<a id="theory-4.1.3-p17"></a>
At an activity of 0.985 the balance radius moves out to 207 nm. Both drops now lose water. The 200 nm drop needs a saturation ratio of about 0.99018, calculated before rounding the Kelvin factor. At 0.9900 the air falls short by just 0.6 Pa. At 0.9902 the same drop would gain water. This prediction is sensitive to the last digits of the inputs. The middle row gives the original result. At 0.960 both gain, because the air holds 3.1% more vapor than the flat solution needs and curvature takes back only 2.1% at 50 nm. The balancing radius is then 34 nm, smaller than either drop. In this air the two drops disagree only for activities between about 0.9694 and 0.9848.

<a id="theory-4.1.3-p18"></a>
Check which size a formula expects. For a wet diameter $D=2r$, the exponent is $r_\text{K}/r=2r_\text{K}/D=4\sigma M/(RT\rho D)$. The [activation page](kappa-kohler-activation.md) uses this form, so its length is $2r_\text{K}$, or 2.1 nm. Put our radii into it by mistake and the exponent doubles. The 200 nm drop then appears to need 0.9903, just above the air, and its direction flips. The opposite mistake, passing diameters to the function above, gives two wrong pressures but leaves both directions correct. Compare a number as well as a sign.

### What stays fixed, and what does not

<a id="theory-4.1.3-p19"></a>
We compared two separate drops at one instant. As soon as water moves, each drop keeps its solute and changes its composition. The small drop becomes more concentrated as it shrinks, so its activity falls while its curvature rises. The large drop becomes more dilute as it grows, so its activity rises while its curvature falls. In both, the two effects work against each other. To find where either drop ends up, we would fix the amount of solute and recalculate $a$ at every size.

<a id="theory-4.1.3-p20"></a>
For the same reason, 103 nm is not an activation size. [Activation](kappa-kohler-activation.md) follows one particle with a fixed amount of solute and asks whether humid air can carry it past the highest point on its own curve. [Section 6.1](../clouds/kohler-activation.md#theory-6.1) works that out for two particles. Our crossing compares prepared drops of equal activity in air below saturation, and it shifts when the humidity of that air changes. Nor does a pressure difference give a rate. That also depends on how fast vapor and heat travel to and from the drop.

<a id="theory-4.1.3-p21"></a>
Surface tension was fixed as well, at the value for pure water. With activity held at 0.980, the small drop would change direction only if $\sigma$ fell below about 0.035 N m⁻¹. Some solutes gather at the surface and lower it, and by how much can depend on the size of the drop. In trapped droplets about 7–9 µm in radius, containing glutaric acid and a surfactant, surface tension was up to about 15 mN m⁻¹ higher than in a bulk solution with the same total surfactant concentration. A larger fraction of the surfactant occupied the droplet’s surface, which left less in the liquid inside [[6]](#bzdek "Bzdek et al. (2020) · Results, Figs. 2A and 3 · Surface tension of coalesced, optically trapped droplets compared with bulk solution at equal total surfactant, and its change with radius."). Those experiments did not measure vapor pressure, so they do not test our two drops. They do warn against carrying a value from a beaker to a small drop.

### Back to the two drops

<a id="theory-4.1.3-p22"></a>
Yes, two drops of the same solution can start in opposite directions in the same air. At 99% humidity and an activity of 0.980, the air holds 15.3 Pa more than the 200 nm drop needs, so that drop gains water. It holds 34.2 Pa less than the 50 nm drop needs, so that drop loses water.

> Multiply the saturation vapor pressure over flat, pure water by the water activity and the Kelvin factor. If the vapor pressure in the air exceeds that product, the drop gains water. If it falls short, the drop loses water.

<a id="theory-4.1.3-p23"></a>
We assumed that each drop holds one uniform liquid, and we simply chose its activity. Real mixtures of water, salts and organic compounds can do something else. When would one liquid separate into two? [Section 4.2](nonideal-mixtures.md#theory-4.2) takes up that question.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="nist"></a>
[1] Allan H. Harvey (1998). [*Thermodynamic Properties of Water: Tabulation from the IAPWS Formulation 1995*](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir5078.pdf). NISTIR 5078, National Institute of Standards and Technology. Table 1, p. 4. Return to [the saturation pressure](#theory-4.1.1-p2) or [the density of water](#theory-4.1.3-p3).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §10.1.3, p. 401, Eq. 10.28, applied in §10.1.5, p. 404, with Eqs. 10.48–10.51 on p. 407, §10.3, pp. 421–422, Eq. 10.86 and Table 10.6, and §17.1.3, p. 712, Eq. 17.10. Return to [equal chemical potentials](#theory-4.1.1-p5), [the activity coefficient](#theory-4.1.2-p2), [the surface tension of water](#theory-4.1.3-p2) or [the drop’s vapor pressure](#theory-4.1.3-p3).

<a id="devoe"></a>
[3] Howard DeVoe (2020). [*Thermodynamics and Chemistry*](https://commons.wikimedia.org/wiki/File:DeVoe,_Howard._%C2%ABThermodynamics_and_Chemistry%C2%BB.pdf), 2nd ed., version 10. §8.1.5, pp. 200–201, Eq. 8.1.16, §9.4.1, pp. 248–249, Eqs. 9.4.1–9.4.2, §9.7, pp. 271 and 274, Eq. 9.7.1 and Table 9.5, and §12.8.1, pp. 399–400, Eqs. 12.8.1–12.8.3. Equation 4.1.3.3 combines Eqs. 8.1.16 and 12.8.3, a step the book does not print. Return to [air pressure on the reference water](#theory-4.1.1-p7), [Raoult’s law](#theory-4.1.2-p2), [pressure in the activity](#theory-4.1.2-p5), [the pressure inside a drop](#theory-4.1.3-p2) or [the effect of squeezing](#theory-4.1.3-p6).

<a id="tb"></a>
[4] Andreas Zuend (2022). “Thermodynamics, Nonideal Mixing, and Phase Separation.” In David Topping and Michael Bane, eds., *Introduction to Aerosol Modelling: From Theory to Code*, Chapter 3, pp. 78–132. Wiley. [doi:10.1002/9781119625728.ch3](https://doi.org/10.1002/9781119625728.ch3). §3.1, pp. 81–82, Eqs. 3.6–3.9. [Return to water activity](#theory-4.1.2-p1).

<a id="rose"></a>
[5] D. Rose, S. S. Gunthe, E. Mikhailov, G. P. Frank, U. Dusek, M. O. Andreae and U. Pöschl (2008). “Calibration and measurement uncertainties of a continuous-flow cloud condensation nuclei counter (DMT-CCNC): CCN activation of ammonium sulfate and sodium chloride aerosol particles in theory and experiment.” *Atmospheric Chemistry and Physics* 8, 1153–1179. [doi:10.5194/acp-8-1153-2008](https://doi.org/10.5194/acp-8-1153-2008). Appendix A, pp. 1170–1171, Eqs. A1 and A3. Return to [the drop’s vapor pressure](#theory-4.1.3-p3) or [the molar volume](#theory-4.1.3-p8).

<a id="bzdek"></a>
[6] Bryan R. Bzdek, Jonathan P. Reid, Jussi Malila and Nønne L. Prisle (2020). “The surface tension of surfactant-containing, finite volume droplets.” *Proceedings of the National Academy of Sciences* 117, 8335–8343. [doi:10.1073/pnas.1915660117](https://doi.org/10.1073/pnas.1915660117). Results, Figs. 2A and 3. [Return to the measured droplets](#theory-4.1.3-p21).
