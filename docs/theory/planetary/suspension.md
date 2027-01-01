---
theorySection: true
theorySymbols:
  H: local-gas-scale-height@theory-21.1.1-p1
  R: local-molar-gas-constant@theory-21.1.1-p1
  T: local-gas-temperature@theory-21.1.1-p1
  M: local-gas-molar-mass@theory-21.1.1-p1
  g: local-gravitational-acceleration@theory-21.1.1-p1
  ρ: local-gas-density@theory-21.1.1-p1
  z: local-height-above-base@theory-21.1.1-p1
  e: local-natural-base@theory-21.1.1-p1
  w: local-downward-fall-speed@theory-21.1.1-p2
  τ: local-relaxation-time@theory-21.1.1-p2
  λ: local-gas-mean-free-path@theory-21.1.2-p1
  r: radius@theory-21.1.2-p1
  μ: local-gas-viscosity@theory-21.1.2-p1
  c: local-mean-molecular-speed@theory-21.1.2-p1
  π: local-circle-constant@theory-21.1.2-p1
  G: local-slip-factor@theory-21.1.2-p1
  S: local-sutherland-temperature@theory-21.1.2-p38
  δ: local-reflection-factor@theory-21.1.2-p22
  q: local-dust-mass-mixing-ratio@theory-21.1.2-p6
  K: local-particle-eddy-diffusivity@theory-21.1.2-p6
  j: local-archive-row-index@theory-21.1.2-p34
description: Predict how steeply dust thins with height when mixing balances settling. See why weaker gravity gives no advantage per scale height, and when a fall speed that grows with height changes the answer.
---

# 21.1 Suspension in other atmospheres

<a id="theory-21.1"></a>
<a id="theory-21.1-fig1"></a>
![Two dust grains of equal radius fall through the same atmosphere above dusty ground. High up, gas molecules are sparse, few strike the grain, and it drops a long way. Lower down, molecules are crowded, many strike the grain, and it drops a short way in the same time.](../../images/planetary-suspension/toc.svg)

<a id="theory-21.1-p1"></a>
Mars pulls on a dust grain with less than half of Earth’s gravity. **Does that help dust stay mixed high above the ground?** Weaker gravity slows the fall, but it also deepens the atmosphere the grain falls through. Thin gas matters too. When gas molecules travel much farther between collisions than the grain’s radius, separate impacts set its drag. Higher up, fewer molecules strike the grain and it falls farther in the same short time, as the sketch shows at uniform temperature. We compare the dust mass per unit gas mass at the top and base of a layer once upward mixing balances settling. This steady contrast says nothing about how long one grain stays up. We call the dust *well retained* if the ratio of top to base exceeds $1/e$, about 37%. That cutoff is our choice.

## Knowledge graph

<a id="theory-21.1-fig2"></a>
<img src="../../images/planetary-suspension/map.svg" width="400" alt="Gas density and grain radius set drag, and grain radius also sets weight. Drag, weight and gravity set fall speed. Gravity shrinks the gas scale height, which controls how quickly the gas thins upward. Fall speed and scale height feed a comparison of mixing with settling. Drag also grows with the fall speed itself. Two rectangles of equal area, one tall and narrow and one short and wide, show base fall speed times scale height at two gravities. One scale height above the base, 82% of the dust mixing ratio remains with stronger assumed mixing and 18% with weaker assumed mixing.">

<a id="theory-21.1-p2"></a>
Start in the lower panel. Mixing (up-and-down arrows) opposes settling (downward arrows). No net flux means that at every height mixing carries as much dust up as settling carries down. Each box holds the same gas mass, and the percentages compare the dust in the top box with the base, one *scale height* $H$ below. With the fall speed updated as the gas thins, stronger assumed mixing leaves 82% and weaker mixing 18%. Neither mixing strength $K$ is a measurement.

<a id="theory-21.1-p3"></a>
Next, find drag. On the left, individual molecular impacts supply the drag, so drag weakens as the gas thins. On the right, crowded molecules act as a continuous fluid, and low-speed Stokes drag at fixed viscosity and speed is independent of density. Follow the arrow from drag to fall speed. One scale height up, the gas is thinner by a factor $e\approx2.718$ and the grain in sparse gas falls 2.7 times faster.

<a id="theory-21.1-p4"></a>
Now turn to gravity. It speeds the fall and shrinks $H$. Each rectangle is as tall as the base fall speed $w_0$ and as wide as $H$. Stronger gravity gives the tall, narrow one and weaker gravity the short, wide one. Why do their areas match?

<a id="theory-21.1.1"></a>
## 21.1.1 Gas properties, gravity and scale height

<a id="theory-21.1.1-p1"></a>
Take a column at rest with uniform temperature $T$ in K, molar mass $M$ in kg mol⁻¹ and gravity $g$ in m s⁻². Combine [hydrostatic balance](../thermodynamics/hydrostatic-balance.md#theory-1.4.1-eq1) with the ideal gas law, where $R=8.314$ J mol⁻¹ K⁻¹ is the molar gas constant. The gas density $\rho$ in kg m⁻³ then falls exponentially, by a factor $e$ over each scale height $H$ in m, as height $z$ increases in m above a chosen base, where its value is $\rho_0$. This scale height describes the gas [[1]](#wh "Wallace & Hobbs (2006) · pp. 69–70 · For a gas at uniform temperature, scale height depends on temperature, molar mass and gravity."). To find how quickly the dust thins with height, we also need the settling speed and the strength of mixing. We reset $z=0$ at the base of each layer we study. Here $e$ is the base of natural logarithms.

<a id="theory-21.1.1-eq1"></a>
[Equation 21.1.1.1](#theory-21.1.1-eq1) · Scale height of an isothermal gas

$$
\rho(z)=\rho_0e^{-z/H},
\qquad
H=\frac{RT}{Mg}.
$$

<a id="theory-21.1.1-p2"></a>
Let $w$ be the grain’s steady fall speed through the gas in m s⁻¹, positive **downward**. When drag grows in proportion to speed and buoyancy is negligible, [Equation 3.3.3.1](../properties/drag-inertia-settling.md#theory-3.3.3-eq1) reduces to $w=\tau g$. The relaxation time $\tau$ in s depends on the grain and the gas around it. Gravity does not enter it. With zero marking the base, multiply the fall speed there by the scale height.

<a id="theory-21.1.1-eq2"></a>
[Equation 21.1.1.2](#theory-21.1.1-eq2) · Gravity cancels over one scale height

$$
w_0H=(\tau_0g)\frac{RT}{Mg}=\frac{\tau_0RT}{M}.
$$

<a id="theory-21.1.1-p3"></a>
This product, in m² s⁻¹ like a diffusivity, estimates the settling that mixing must overcome **if the fall speed never changes**. In thin gas the speed grows on the way up, so we will have to add it up over height. [Section 21.1.2](#theory-21.1.2-p6) shows why that sum is the one to compare with mixing. The cancellation holds for the same grain, gas composition, temperature and base density, across one scale height. Across a layer of **fixed** thickness, weaker gravity still slows the fall.

### What changes for a grain of equal radius?

<a id="theory-21.1.1-p4"></a>
Bertrand and colleagues compared dust in two gas states, each representing roughly 20 km altitude. Mars has carbon dioxide at 220 K and 0.002 kg m⁻³. Earth has air at 298 K and 0.2 kg m⁻³ [[2]](#bertrand "Bertrand et al. (2022) · Accepted manuscript, PDF 36, Table B-1 and Fig. B-1 · Gas states and grain density for Mars and Earth."). We keep their states, although 298 K is far warmer than typical air at that height on Earth. Follow a sphere of **radius** 1 µm and density 2,500 kg m⁻³ in each, then put Earth’s gravity into the Martian gas. We assume molar masses of 0.02897 kg mol⁻¹ for air and 0.04401 kg mol⁻¹ for carbon dioxide.

| Gas state | Gravity (m s⁻²) | $w_0$ (mm s⁻¹) | $H$ (km) | $w_0H$ (m² s⁻¹) |
| --- | ---: | ---: | ---: | ---: |
| Earth | 9.81 | 0.448 | 8.72 | 3.90 |
| Mars | 3.71 | 10.7 | 11.2 | 119.6 |
| Mars gas, Earth gravity | 9.81 | 28.2 | 4.24 | 119.6 |

<a id="theory-21.1.1-p5"></a>
The last two rows confirm the cancellation. Between the first two rows, the grain falls 24 times *faster* on Mars despite the weaker pull, and $w_0H$ grows about 31 times. Gravity dropped out. The gas did not. What makes thin gas so poor at holding up a grain?

<a id="theory-21.1.2"></a>
## 21.1.2 Rarefaction and vertical mixing

<a id="theory-21.1.2-p1"></a>
Compare the gas mean free path $\lambda$, the average distance a molecule travels between collisions, with the grain radius $r$, both in m. Their ratio is the Knudsen number, $\mathrm{Kn}=\lambda/r$. This equals the $2\lambda/D$ of [§3.3](../properties/drag-inertia-settling.md#theory-3.3.1-p1), where $D$ is diameter [[3]](#sp "Seinfeld & Pandis (2016) · §9.1, p. 362, Eq. 9.1 · Knudsen number from diameter or radius."). Let $\mu$ be the gas viscosity in Pa s, $\bar c$ the mean molecular speed in m s⁻¹, $\rho_\text{p}$ the grain density in kg m⁻³ and $\pi$ the circle constant. *Continuum drag* is the resistance found by treating the gas as a continuous fluid. Separate molecular impacts resist less, so we divide continuum drag by a slip factor $G>1$. Setting $G=1$ would make the fall too slow. Bertrand and colleagues use [[2]](#bertrand "Bertrand et al. (2022) · Accepted manuscript, PDF 34, Appendix A · Mean free path, Knudsen number, fall speed and slip factor.")

<a id="theory-21.1.2-eq1"></a>
[Equation 21.1.2.1](#theory-21.1.2-eq1)

$$
\begin{aligned}
\lambda &= \frac{2\mu}{\rho\bar c},
\qquad
\bar c=\sqrt{\frac{8RT}{\pi M}},\\
G &= 1+\mathrm{Kn}\left[1.246+0.42e^{-0.87/\mathrm{Kn}}\right],\\
w &= \frac{2r^2\rho_\text{p} g}{9\mu}\,G.
\end{aligned}
$$

<a id="theory-21.1.2-p2"></a>
We take the viscosity from the Sutherland law in Bertrand’s Appendix A. In the Martian state $\lambda=34$ µm, so $\mathrm{Kn}\approx34$ for our grain. In the Earth state the Knudsen number is 0.39. Without slip the grain would fall at 0.186 mm s⁻¹ on Mars, 57 times too slowly, and 0.297 mm s⁻¹ on Earth. That ranks the two planets in the wrong order.

<a id="theory-21.1.2-p38"></a>
The Sutherland law is $\mu=\mu_0(T/273)^{3/2}(273+S)/(T+S)$ with temperatures in kelvin. At 273 K the reference viscosity $\mu_0$ is $1.716\times10^{-5}$ Pa s for air and $1.37\times10^{-5}$ Pa s for carbon dioxide. The corresponding temperature constants $S$ are 111 and 222 K. For carbon dioxide at 220 K this gives $1.11\times10^{-5}$ Pa s.

<a id="theory-21.1.2-p3"></a>
The program below repeats the Martian case with the rounded gas state printed in the paper. It compares Bertrand’s slip fit with Particula’s. Pass gravity explicitly. The system-state shortcut assumes air and Earth gravity, so we supply the gas properties and gravity directly. For another height, first recompute the viscosity and mean molecular speed from the local temperature and molar mass. Use both, with the local gas density, to recompute the mean free path. Changing `gas_density` alone alters only the buoyancy.

```python
import numpy as np
import particula as par

particle_radius = 1.0e-6  # m
particle_density = 2500.0  # kg/m3
gas_density = 0.002  # kg/m3
dynamic_viscosity = 1.11e-5  # Pa s, carbon dioxide at 220 K
mean_free_path = 3.41e-5  # m
mars_gravity = 3.71  # m/s2

knudsen_number = par.particles.get_knudsen_number(
    mean_free_path, particle_radius
)
bertrand_slip = 1 + knudsen_number * (
    1.246 + 0.42 * np.exp(-0.87 / knudsen_number)
)
library_slip = par.particles.get_cunningham_slip_correction(knudsen_number)


def settling_speed(slip_correction):
    """Return the downward fall speed in m/s."""
    return par.particles.get_particle_settling_velocity(
        particle_radius=particle_radius,
        particle_density=particle_density,
        slip_correction_factor=slip_correction,
        dynamic_viscosity=dynamic_viscosity,
        gravitational_acceleration=mars_gravity,
        fluid_density=gas_density,  # buoyancy, below 1 part in a million
    )


bertrand_speed = settling_speed(bertrand_slip)  # use this one below
library_speed = settling_speed(library_slip)
no_slip_speed = settling_speed(1.0)

print(f"Bertrand slip: {1000 * bertrand_speed:.3f} mm/s")
print(f"Particula slip: {1000 * library_speed:.3f} mm/s")
print(f"No slip: {1000 * no_slip_speed:.3f} mm/s")
```

<a id="theory-21.1.2-p21"></a>
The code gives 10.668 mm/s with Bertrand’s fit, 10.597 mm/s with Particula’s and 0.186 mm/s without slip. The two slip fits differ by 0.7%. The paper’s table gives 10.7 mm/s [[2]](#bertrand "Bertrand et al. (2022) · Accepted manuscript, PDF 36, Table B-1, Mars column · Printed fall speed of 0.0107 m/s."). Agreement here checks the arithmetic, not the fall of real Martian dust. Reuse `bertrand_speed` for $w_0$. Our tables use unrounded inputs, so last digits can differ.

### Does the slip fit survive in very thin gas?

<a id="theory-21.1.2-p4"></a>
Epstein worked from the other end in 1924. When $\lambda\gg r$ and the grain moves much more slowly than the molecules, he added up the momentum of separate molecular impacts [[4]](#epstein "Epstein (1924) · p. 720, Eq. 30, cases 2 and 4b · Free molecular drag for specular and for diffuse reflection at gas temperature."). Balancing his drag against weight gives

<a id="theory-21.1.2-eq2"></a>
[Equation 21.1.2.2](#theory-21.1.2-eq2)

$$
w=\frac{r\rho_\text{p} g}{\delta\rho\bar c}.
$$

<a id="theory-21.1.2-p22"></a>
The factor $\delta$ describes how molecules leave the grain’s surface. It is 1 for mirror-like reflection. It is $1+\pi/8\approx1.39$ for fully diffuse reflection from a sphere held at the gas temperature, where molecules leave in random directions.

<a id="theory-21.1.2-p5"></a>
Our grain would fall at 10.2 mm s⁻¹ with diffuse and 14.3 mm s⁻¹ with mirror-like reflection. The slip formula lies 4% above the diffuse case, but we have no measured reflection for Martian dust. All three agree on what happens higher up. Viscosity has disappeared from Epstein’s result and gas density sits in the denominator. **As the gas thins upward, the grain falls faster.**

<details class="theory-proof">
<summary>Show full derivation · Equations 21.1.2.3 and 21.1.2.4 · From molecular drag to a fall speed</summary>

<a id="theory-21.1.2-p16"></a>
Epstein’s drag at low speed is $\delta(4\pi/3)\rho\bar c r^2w$. Set it equal to the weight of the sphere, with buoyancy omitted.

<a id="theory-21.1.2-eq3" tabindex="-1"></a>
[Equation 21.1.2.3](#theory-21.1.2-eq3) · Drag balances weight

$$
\delta\frac{4\pi}{3}\rho\bar c r^2w=\frac{4\pi}{3}r^3\rho_\text{p} g.
$$

<a id="theory-21.1.2-p17"></a>
Divide by the factors multiplying $w$ to recover [Equation 21.1.2.2](#theory-21.1.2-eq2). For comparison, take $\mathrm{Kn}\to\infty$ in [Equation 21.1.2.1](#theory-21.1.2-eq1). Then $G/\mathrm{Kn}\to1.666$. Substituting $\lambda=2\mu/(\rho\bar c)$ cancels the viscosity.

<a id="theory-21.1.2-eq4" tabindex="-1"></a>
[Equation 21.1.2.4](#theory-21.1.2-eq4) · Large Knudsen number limit of the slip fit

$$
w\to\frac{4(1.666)}{9}\,\frac{r\rho_\text{p} g}{\rho\bar c}
=0.740\,\frac{r\rho_\text{p} g}{\rho\bar c}.
$$

<a id="theory-21.1.2-p18"></a>
Diffuse reflection gives a coefficient of $1/1.393=0.718$. The limits differ by 3%, and at $\mathrm{Kn}=34$ the full slip formula differs from the diffuse case by 4%. Epstein’s result fails for large grains. At $r=100$ µm in this gas $\mathrm{Kn}=0.34$, and it would predict a slower fall than continuum drag without slip.

</details>

### How much mixing balances the fall?

<a id="theory-21.1.2-p6"></a>
As grains settle, eddies can carry dust back up. Let $q$ be the *mass mixing ratio*, the mass of dust per mass of gas. Eddies can [carry heat even when the mean vertical wind is zero](../dynamics/boundary-layer.md#theory-7.2.2-p1). Here the rising and sinking parcels carry different amounts of dust per mass of gas. The exchange evens out $q$ rather than dust mass per volume. Take a positive, constant particle [eddy diffusivity](../clouds/dry-deposition.md#theory-6.5.2-p20) $K$ in m² s⁻¹, with no mean vertical wind or dust sources in the layer. Diffusion from random molecular impacts, about 10⁻⁹ m² s⁻¹ here, is far too weak to matter.

<a id="theory-21.1.2-p23"></a>
With $z$ upward, mixing carries dust at $-\rho K\,dq/dz$ and settling carries it at $-\rho wq$. In a **steady state with no net vertical flux** the two add to zero [[5]](#conrath "Conrath (1974) · NASA preprint, print pp. 7–10, Eqs. 15–16 and 20 · Flux of dust by settling and eddy mixing, and the balance with no net flux. Conrath counts particles per mass of gas and takes downward velocity as negative."). Dividing the balance by $\rho$ and integrating from a base with $q(0)>0$ gives

<a id="theory-21.1.2-eq5"></a>
[Equation 21.1.2.5](#theory-21.1.2-eq5)

$$
\begin{aligned}
K\frac{dq}{dz} &= -wq,\\
\frac{q(z)}{q(0)} &= \exp\left[-\int_0^z\frac{w(z')}{K}\,dz'\right].
\end{aligned}
$$

<a id="theory-21.1.2-p31"></a>
Conrath counts grains per mass of gas. Multiplying that number per gas mass by the fixed mass of a grain gives $q$. The grain mass cancels in $q(z)/q(0)$.

<a id="theory-21.1.2-p24"></a>
The dust is well retained if $q(z)/q(0)$ is strictly greater than $1/e\approx0.368$, so the exponent in [Equation 21.1.2.5](#theory-21.1.2-eq5) must be smaller than one in size. **Multiply each thin layer’s average fall speed by its thickness and add the results. The dust is well retained only if $K$ exceeds that total.** For example, 1 km at 0.01 m s⁻¹ and 2 km at 0.02 m s⁻¹ total 50 m² s⁻¹. With $K=50$ m² s⁻¹ the ratio is exactly $1/e$ and the dust fails.

<a id="theory-21.1.2-p7"></a>
How large is the total over one scale height? Holding the base speed gives $w_0H$, or 119.6 m² s⁻¹ for the Martian state. The updated speed instead rises 2.70 times over one $H$, and the total reaches 204.5 m² s⁻¹, or 1.71 times $w_0H$. Updating means taking the gas density at each height and recomputing $\lambda$, $\mathrm{Kn}$, $G$ and $w$. If temperature or molar mass changes, recompute $\mu$ and $\bar c$ first. Conrath’s rarefied limit, with speed growing as fast as the gas thins [[5]](#conrath "Conrath (1974) · NASA preprint, print pp. 9–10, Eqs. 21–23 · Fall speed growing as gas density falls, and the resulting mixing ratio."), would give 1.72 times $w_0H$. Gravity cancels from the updated total too. Stronger gravity raises the speed and shortens the distance by the same factor.

<details class="theory-proof">
<summary>Show full derivation · Equation 21.1.2.6 · Settling added up over one scale height</summary>

<a id="theory-21.1.2-p19"></a>
In the free molecular limit $w=w_0\rho_0/\rho=w_0e^{z/H}$ at constant temperature and gravity.

<a id="theory-21.1.2-eq6" tabindex="-1"></a>
[Equation 21.1.2.6](#theory-21.1.2-eq6) · Total settling in the rarefied limit

$$
\int_0^H w_0e^{z/H}\,dz=(e-1)w_0H=1.718\,w_0H.
$$

<a id="theory-21.1.2-p20"></a>
Conrath gives the same exponential solution for Mars [[5]](#conrath "Conrath (1974) · NASA preprint, print pp. 9–10, Eqs. 21–23 · Fall speed growing as gas density falls, and the resulting mixing ratio."). At finite $\mathrm{Kn}$ we integrate [Equation 21.1.2.1](#theory-21.1.2-eq1) numerically with $\mathrm{Kn}=\mathrm{Kn}_0e^{z/H}$. The factor is 1.710 for the Martian state and 1.277 for the Earth state. It tends to 1 in dense gas, where drag no longer depends on density. Each factor depends only on $\mathrm{Kn}_0$, so gravity cancels from the full total and not just from $w_0H$.

</details>

<a id="theory-21.1.2-p8"></a>
Now assign the same $K$ to both planets to isolate settling. Real atmospheres need not mix equally. The table gives $q(H)/q(0)$ after each state’s own scale height, for the 1 µm sphere.

| Gas state | $K$ (m² s⁻¹) | Base speed held | Speed updated | Well retained? |
| --- | ---: | ---: | ---: | --- |
| Earth | 100 | 0.962 | 0.951 | Both |
| Mars | 100 | 0.302 | 0.129 | Neither |
| Mars | 120 | 0.369 | 0.182 | Base speed only |
| Mars | 1,000 | 0.887 | 0.815 | Both |

<a id="theory-21.1.2-p9"></a>
At $K=100$ m² s⁻¹, dust of equal radius stays nearly uniform in the Earth state and thins to about an eighth of its base mixing ratio in the Martian one. **At $K=120$ m² s⁻¹ the two treatments disagree.** This $K$ lies just above $w_0H$, so the base speed barely passes at 0.369. The updated total, 204.5, exceeds it, and the ratio drops to 0.182. The last two updated ratios are the 18% and 82% on the map.

<a id="theory-21.1.2-p25"></a>
Holding the base speed always overstates the ratio here, by 134% at $K=100$ m² s⁻¹ but only 9% at 1,000. The absolute gap widens slightly before it narrows.

<a id="theory-21.1.2-p32"></a>
These ratios compare dust per *mass* of gas. Dust per *volume* falls by another factor of $e$ because the gas itself thins, so 0.129 becomes 0.048.

### Holding the fall speed fixed overstates retention in a Pathfinder gas profile

<a id="theory-21.1.2-p10"></a>
Mars Pathfinder’s accelerometers recorded its entry on 4 July 1997. The archive derives density from the deceleration, pressure from density, then temperature from both [[6]](#pathfinder "Mars Pathfinder ASI/MET derived profiles · EDL_DDR.TAB, columns 3 and 6–9, and dataset description, Processing · Density, pressure, temperature and molar mass from entry accelerations."). It supplies only the gas profile. The dust, zero net flux and $K$ remain our assumptions. Our layer runs from 20.004 to 24.955 km above the landing site. We reset $z=0$ at its base, so $z$ reaches 4,951 m. On the way up, density falls 37%, from $2.60\times10^{-3}$ to $1.64\times10^{-3}$ kg m⁻³, and temperature falls from 192 to 183 K. The layer is only about half a scale height deep.

<a id="theory-21.1.2-p11"></a>
At each archived height we recompute $\mu$, $\bar c$, $\lambda$, $\mathrm{Kn}$, $G$ and $w$ for the 1 µm sphere from the archived gas state and local gravity [[7]](#jpl "JPL Solar System Dynamics · Astrodynamic parameters, Mars system GM · Gravitational parameter, used here in a spherical, nonrotating approximation."). We approximate the viscosity by that of pure carbon dioxide.

<a id="theory-21.1.2-p26"></a>
The fall speed rises from 8.71 to 14.0 mm s⁻¹. It starts below the earlier 10.7 mm s⁻¹ mainly because this gas is denser, which outweighs the effect of its lower temperature. Holding the base speed gives a total of 43.1 m² s⁻¹ and updating it gives 55.2 m² s⁻¹. For $K$ above the smaller total and no greater than the larger one (both rounded here), the dust passes with the speed held and fails with it updated. We pick $K=50$ m² s⁻¹ to show the split.

<details class="theory-proof">
<summary>Show full calculation · Equations 21.1.2.7 and 21.1.2.8 · Local gravity and the layer total</summary>

<a id="theory-21.1.2-p33"></a>
The archive follows the spacecraft downward. Select the 69 rows of the layer, sort them by increasing height and convert kilometers to meters. The archived molar mass is 0.04349 kg mol⁻¹ throughout. Gravity varies inversely with the square of the distance from the planet’s center. That distance is the landing-site radius of 3,389,720 m, plus 20,004 m to the base of the layer, plus $z$. The gravitational parameter is $4.2828\times10^{13}$ m³ s⁻² [[7]](#jpl "JPL Solar System Dynamics · Astrodynamic parameters, Mars system GM · Gravitational parameter, used here in a spherical, nonrotating approximation."). With $z$ in m and $g$ in m s⁻²,

<a id="theory-21.1.2-eq7" tabindex="-1"></a>
[Equation 21.1.2.7](#theory-21.1.2-eq7)

$$
g(z)=\frac{4.2828\times10^{13}}{(3\,389\,720+20\,004+z)^2}.
$$

<a id="theory-21.1.2-p34"></a>
This gives 3.684 m s⁻² at the base and 3.673 at the top. Number the rows from $j=0$ at the base to $j=68$ at the top, with height $z_j$ and fall speed $w_j$. Multiply each of the 68 height steps by the average fall speed at its two ends, then add.

<a id="theory-21.1.2-eq8" tabindex="-1"></a>
[Equation 21.1.2.8](#theory-21.1.2-eq8) · Layer total from archived rows

$$
\int_0^{4951\,\text{m}}w\,dz\approx
\sum_{j=1}^{68}(z_j-z_{j-1})\frac{w_{j-1}+w_j}{2}.
$$

<a id="theory-21.1.2-p35"></a>
The sum is 55.16 m² s⁻¹. Holding the base speed gives $4{,}951\times0.00871243\approx43.14$ m² s⁻¹. Using every second row changes the updated sum by less than 0.001 m² s⁻¹. The same steps over 113 rows, up to 29.878 km, give 86.0 m² s⁻¹ with the base speed held and 145.3 with it updated.

</details>

<a id="theory-21.1.2-fig1"></a>
<img src="../../images/planetary-suspension/column.svg" width="355" alt="Height above the landing site from 20 to 25 km against the relative dust mixing ratio q(z)/q(0), for an assumed K of 50 m²/s. Both curves start at 1. The solid curve, with fall speed updated with height, crosses 1/e at 24.6 km and ends at 0.332. The dashed curve, with fall speed fixed at its base value, ends at 0.422 without crossing 1/e.">

**Figure 21.1.2.1.** Updating the fall speed carries the dust below $1/e$, into the shaded region. The entry reconstruction supplies neither dust nor mixing measurements. Both curves are our calculation for 1 µm radius spheres of 2,500 kg m⁻³, with no net flux and an assumed constant $K=50$ m² s⁻¹. The dashed curve holds the base speed. The solid curve updates it with Bertrand’s slip law and crosses at the open circle. The vertical axis shows height above the landing site. In $q(z)/q(0)$, $z$ is measured from the base of the layer at 20.004 km. The horizontal axis starts at 0.1.

<a id="theory-21.1.2-p36"></a>
Could errors in the archived gas undo the split? The archive lists three-standard-deviation offsets for density and temperature [[6]](#pathfinder "Mars Pathfinder ASI/MET derived profiles · EDL_DDR.LBL, columns 10–11 and 14–15 · Positive and negative 3 sigma offsets for density and temperature."). We applied the full offsets to every row, with one sign for density and one for temperature throughout the layer. Across all four sign pairs, the top ratio stays within 0.412–0.431 with the speed held and 0.322–0.341 with it updated, so the split survives. These four shifts are not a joint confidence interval. They leave out errors that vary with height and errors in the drag law, viscosity and $K$.

### What changes with depth, grain size and drag?

<a id="theory-21.1.2-p27"></a>
Each row keeps the Pathfinder profile and base, and gives $q(z)/q(0)$ at the top of the layer.

| Top of layer (km) | Radius (µm) | Assumed $K$ (m² s⁻¹) | Base speed held | Speed updated | Well retained? |
| ---: | ---: | ---: | ---: | ---: | --- |
| 24.955 | 1 | 50 | 0.422 | 0.332 | Base speed only |
| 24.955 | 1 | 100 | 0.650 | 0.576 | Both |
| 29.878 | 1 | 100 | 0.423 | 0.234 | Base speed only |
| 24.955 | 2 | 100 | 0.416 | 0.327 | Base speed only |

<a id="theory-21.1.2-p12"></a>
Compare the last two rows with the second. Raising only the top of the layer to 29.878 km lowers the updated ratio from 0.576 to 0.234 and restores the split. Doubling only the radius roughly doubles the totals and does the same. The earlier 0.129, also at $K=100$ m² s⁻¹, does not isolate depth because its gas state differs too.

<a id="theory-21.1.2-p28"></a>
How molecules leave the grain matters as well. Take the 1 µm grain in the original layer with $K=60$ m² s⁻¹. The updated total is 55.2 m² s⁻¹ with slip, 52.8 with Epstein’s diffuse reflection and 73.6 with mirror-like reflection. The first two pass and the third fails. Until we know more about the grain’s surface, the verdict stays unresolved.

### What would settle the question on Mars?

<a id="theory-21.1.2-p13"></a>
Could a dust measurement reveal which treatment is right? Consider two paired assumptions, each a fall speed with its own constant $K$. The first updates the speed and takes $K=50$ m² s⁻¹. The second holds the base speed and takes $K\approx39.1$ m² s⁻¹. We chose the second diffusivity to match the first prediction at the top. Both round to 0.332. Partway up, 22.497 km above the landing site, the updated speed with $K=50$ gives 0.613 and the held speed with $K=39.1$ gives 0.574. A precise measurement there could separate the pairs.

<a id="theory-21.1.2-p37"></a>
It could not separate them from every alternative. The balance holds at each height, so a changing $K(z)$ can go straight inside the integral of [Equation 21.1.2.5](#theory-21.1.2-eq5). A held speed with $K(z)=50\,w_0/w(z)$ in m² s⁻¹ then reproduces the entire updated curve. Under this balance, a dust profile constrains only the ratio $w/K$.

<a id="theory-21.1.2-p29"></a>
Published values of $K$ can carry the same ambiguity. Chassefière and colleagues inferred about 100 m² s⁻¹ near 20–25 km, within a factor of three either way, from dust observed by another spacecraft at another season [[8]](#chassefiere "Chassefière et al. (1992) · pp. 55–56, Eqs. 2–6 and following text · Eddy diffusivity inferred from the dust scale height and an assumed fall speed."). They balanced settling against mixing and assumed fall speeds of 20–30 mm s⁻¹ for a 1 µm radius, 2.3 to 3.4 times our base speed. Using their $K$ to confirm the same balance would be circular. As a range to explore, 33 to 300 m² s⁻¹ would leave 0.19 to 0.83 of the base ratio at 24.955 km for our 1 µm grain with the slip speed updated.

<a id="theory-21.1.2-p30"></a>
A gas tracer that does not settle could supply independent evidence, free of any assumed fall speed. We would need its nonzero vertical flux and its mixing-ratio gradient in the same layer. At zero flux its uniform profile would tell us nothing about $K$. Applying that gas $K$ to dust also requires evidence that these grains follow the turbulent motions of the gas.

<a id="theory-21.1.2-p14"></a>
> Weaker gravity slows settling across a fixed distance. Over one scale height that advantage disappears for the same grain, base gas state and mixing strength in our isothermal model. For constant $K$ and zero net flux, multiply each thin layer’s average fall speed by its thickness and add, letting the speed grow as the gas thins. The top keeps more than $1/e$ of the base mixing ratio only if $K$ exceeds that total. If plausible totals straddle $K$, the answer is unresolved.

<a id="theory-21.1.2-p15"></a>
Each curve describes one size of sphere with no mean vertical wind. Its base sits near 20 km, and we never asked how dust left the ground far below. On Earth, [wind-driven sand can knock dust loose](../dynamics/dust-emission.md#theory-12.2.1-p3) as it lands. What could [lift a grain from the ground on Mars](martian-dust-cycles.md#theory-21.2.1-p1), where the air is so thin?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="wh"></a>
[1] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 69–70. Return to [the gas scale height](#theory-21.1.1-p1).

<a id="bertrand"></a>
[2] T. Bertrand, M. A. Kahre, R. Urata, A. Määttänen and others (2022). Impact of the coagulation of dust particles on Mars during the 2018 global dust storm. *Icarus* 388, 115239. [doi:10.1016/j.icarus.2022.115239](https://doi.org/10.1016/j.icarus.2022.115239). Pages refer to the [accepted manuscript](https://arxiv.org/abs/2208.12374v2), PDF 34, Appendix A, and PDF 36, Table B-1 and Fig. B-1. The scale heights and the case with exchanged gravity are ours.
Return to [the two gas states](#theory-21.1.1-p4), [the drag law](#theory-21.1.2-p1) or [the printed speed](#theory-21.1.2-p21).

<a id="sp"></a>
[3] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §9.1, p. 362, Eq. 9.1.
[Return to the Knudsen number](#theory-21.1.2-p1).

<a id="epstein"></a>
[4] Paul S. Epstein (1924). On the resistance experienced by spheres in their motion through gases. *Physical Review* 23, 710–733. [doi:10.1103/PhysRev.23.710](https://doi.org/10.1103/PhysRev.23.710). [Caltech copy](https://authors.library.caltech.edu/5522). P. 720, Eq. 30, cases 2 and 4b.
[Return to molecular drag](#theory-21.1.2-p4).

<a id="conrath"></a>
[5] Barney J. Conrath (1974). *Thermal structure of the Martian atmosphere during the dissipation of the dust storm of 1971*. NASA Goddard preprint X-622-74-111, NASA-TM-X-70654. [NTRS 19740018179](https://ntrs.nasa.gov/citations/19740018179). Print pp. 7–10, Eqs. 15–16 and 20–23.
Return to [the balance](#theory-21.1.2-p23) or [the growing fall speed](#theory-21.1.2-p7), with [its derivation](#theory-21.1.2-p20).

<a id="pathfinder"></a>
[6] Mars Pathfinder ASI/MET EDL derived data. NASA Planetary Data System, MPFL-M-ASIMET-4-DDR-EDL-V1.0. [Table](https://pds.nasa.gov/data/mpfl-m-asimet-4-ddr-edl-v1.0/mpam_0001/edl_ddr/edl_ddr.tab), columns 3, 6–11 and 14–15. The layer uses spacecraft clock 1246726410.50 to 1246726427.50, and the extension to 29.878 km starts at 1246726399.50. [Label](https://pds.nasa.gov/data/mpfl-m-asimet-4-ddr-edl-v1.0/mpam_0001/edl_ddr/edl_ddr.lbl), column definitions. [Dataset description](https://pds.nasa.gov/data/mpfl-m-asimet-4-ddr-edl-v1.0/mpam_0001/document/edlddrds.htm), Processing and Limitations.
Return to [the entry profile](#theory-21.1.2-p10) or [its error envelopes](#theory-21.1.2-p36).

<a id="jpl"></a>
[7] Jet Propulsion Laboratory, Solar System Dynamics. [Astrodynamic parameters](https://ssd.jpl.nasa.gov/astro_par.html), Mars system GM, 42,828.375816 km³ s⁻². Accessed 26 December 2026. We use 4.2828 × 10¹³ m³ s⁻² and the landing-site radius of 3,389.72 km from [5].
Return to [local gravity](#theory-21.1.2-p11) or [its formula](#theory-21.1.2-p33).

<a id="chassefiere"></a>
[8] E. Chassefière, J. E. Blamont, V. A. Krasnopolsky, O. I. Korablev and others (1992). Vertical structure and size distributions of Martian aerosols from solar occultation measurements. *Icarus* 97, 46–69. [doi:10.1016/0019-1035(92)90056-D](https://doi.org/10.1016/0019-1035%2892%2990056-D). [Author copy](https://public.websites.umich.edu/~atreya/Articles/1992_Vertical_Structure_Size.pdf), pp. 55–56, Eqs. 2–6.
[Return to the inferred diffusivity](#theory-21.1.2-p29).
