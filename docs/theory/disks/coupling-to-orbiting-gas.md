---
theorySection: true
theorySymbols:
  a: local-pebble-radius@theory-23.1.1-p1
  λ: local-gas-mean-free-path@theory-23.1.1-p1
  ρ: local-density@theory-23.1.1-p2
  v: local-speed@theory-23.1.1-p2
  t: local-time@theory-23.1.1-p2
  μ: local-gas-viscosity@theory-23.1.1-p3
  w: local-relative-velocity@theory-23.1.1-p3
  m: local-pebble-mass@theory-23.1.1-p4
  π: local-circle-constant@theory-23.1.1-p7
  Ω: local-orbital-angular-frequency@theory-23.1.1-p6
  Σ: local-gas-column@theory-23.1.1-p7
  H: local-scale-height@theory-23.1.1-p7
  c: local-sound-speed@theory-23.1.1-p7
  C: local-slip-correction@theory-23.1.1-p21
  P: local-gas-pressure@theory-23.1.1-p15
  s: local-pressure-slope@theory-23.1.1-p15
  U: local-signed-gas-lag@theory-23.1.1-p15
  r: local-orbital-radius@theory-23.1.1-p15
  φ: local-forward-direction-subscript@theory-23.1.1-p17
  z: local-height-above-midplane@theory-23.1.1-p7
  k: local-decay-rate@theory-23.1.2-p2
  D: local-eddy-diffusivity@theory-23.1.2-p4
  δ: local-mixing-strength@theory-23.1.2-p4
  q: local-dust-to-gas-ratio@theory-23.1.2-p5
  J: local-vertical-dust-flux@theory-23.1.2-p5
description: Compare a pebble's stopping time with its orbit, predict how thin its layer is relative to the gas, and see why that layer cannot show which way the pebble drifts.
---

# 23.1 Coupling to orbiting gas

<a id="theory-23.1"></a>
<a id="theory-23.1-fig1"></a>
![Calculated schematic of a star and its flared gas disk, cut at 1 au and 30 au. At equal relative mixing, each cut uses its own gas scale height. Bands mark one scale height either side of the midplane, and some pebbles lie beyond them. For pebbles 2 cm across the dust band is thick at 1 au, 0.55 of the gas height, and thin at 30 au, 0.12 of it.](../../images/coupling-to-orbiting-gas/toc.svg)

<a id="theory-23.1-p1"></a>
An [infrared spectrum](../grains/interstellar-extinction.md#theory-22.4.2-p18) can leave the amount of dust uncertain. What if we could also see how tightly the grains crowd together? Imagine identical pebbles, each 2 cm across, orbiting a young star. Gravity draws them toward the *midplane*, the flat middle of the gas disk, while *eddies*, swirling motions of the gas, stir them back up. Together these motions give the pebbles a layer of their own within the gas. Compare two places in a model disk, 1 au (about the Earth–Sun distance, $1.496\times10^{11}$ m) and 30 au. Where do the pebbles occupy a smaller fraction of the gas layer?

<a id="theory-23.1-p2"></a>
In our first model the gas and dust each form a bell-shaped, or *Gaussian*, layer. Density peaks at the midplane and falls to 61% of its peak one *scale height* away. The dashed lines mark one gas scale height on either side of the midplane. The rust bands mark one dust scale height on either side. About a third of the pebbles lie outside those bands.

<a id="theory-23.1-p5"></a>
Measure stirring against the local sound speed and gas scale height. For the same relative stirring strength, the dust fills 0.55 of the gas scale height at 1 au and only 0.12 at 30 au. Drag is the force that draws a pebble’s velocity toward the gas velocity. Farther out, this adjustment takes a larger fraction of an orbit. With less braking by the gas, a pebble starting at the same fraction of the gas height settles through more of the layer per orbit. Yet the outer dust layer is 15 times taller in kilometres because the gas layer expands so much. As pebbles settle, they can also drift toward the star or away from it. Can the thickness tell us which way they drift?

## Knowledge graph

<a id="theory-23.1-fig2"></a>
<img src="../../images/coupling-to-orbiting-gas/map.svg" width="400" alt="Seen from above, orbiting gas with no radial flow acts on a pebble in three ways, through its pressure slope, its drag and its eddies. The pressure slope sets drift direction and influences speed. Stopping time compared with the orbit, St = 0.07, affects both drift speed and settling. Eddies lift the grains that settle. At 30 au, hold the grain, local gas density, temperature and mixing fixed. Each frame spans ±1 gas scale height. The dust band stays at ±0.12 gas scale heights about the midplane. With pressure falling outward the pebble drifts inward at 6.5 m/s. With only the slope reversed it drifts outward at 6.5 m/s.">

<a id="theory-23.1-p3"></a>
At the top we look down on the disk. The arrows follow the gas around the star. Read the three boxes below from left to right. The first is the pressure slope. Where pressure falls outward, the gas orbits a little more slowly than a pebble would, and the pebble feels a headwind. Where pressure rises outward, faster gas gives it a tailwind.

<a id="theory-23.1-p6"></a>
The middle box compares stopping with the orbit. The *stopping time* is how long drag alone takes to cut a pebble's speed relative to the gas to 37%. The pale sector spans one radian of the orbit. The orange wedge shows the 0.07 radian the pebble turns in one stopping time at 30 au. This angle is the orbital Stokes number $\mathrm{St}$, and it affects both settling and drift speed.

<a id="theory-23.1-p7"></a>
In the last box, a mixing strength of 0.001 measures the eddies against the local sound speed and gas scale height.

<a id="theory-23.1-p4"></a>
Look at the lower rows edge-on. In the dust frames, orange arrows show settling toward the midplane and green arrows show mixing away from it. The gas has no radial flow. Reverse just the pressure slope, keeping the pebble, gas density, temperature and mixing fixed. The midplane drift changes from inward to outward at about 6.5 m s⁻¹ each way. The dust band stays at ±0.12 of the gas scale height. Its thickness alone cannot tell us the drift direction.

<a id="theory-23.1.1"></a>
## 23.1.1 Stopping time and orbital scaling

### Which drag law applies?

<a id="theory-23.1.1-p1"></a>
To find the stopping time, first ask how the gas transfers momentum to the pebble. Our pebble is a solid sphere without pores. Its radius is half the 2 cm width, $a=0.01$ m. Gas molecules travel a mean free path $\lambda$, in metres, between collisions with each other. As in [Section 3.3](../properties/drag-inertia-settling.md#theory-3.3.1-p1), the Knudsen number compares the two lengths, $\mathrm{Kn}=\lambda/a$. When it is large, molecules strike the pebble one by one, which is *Epstein drag*. When it is small, the gas flows around the pebble as a fluid. At low speed that is *Stokes drag*.

<a id="theory-23.1.1-p2"></a>
The stopping time $t_\text{stop}$ is the pebble's momentum relative to the gas divided by the drag force. If nothing else acts, the relative speed falls to 37% in that time. Let $\rho_\text{pebble}$ and $\rho_\text{gas}$ be the densities of the pebble and the gas, in kg m⁻³, and $\bar v$ the mean speed of the gas molecules, in m s⁻¹. Epstein drag gives the first line below [[1]](#birnstiel "Birnstiel (2024) · preprint p. 6, Eqs. 1–2 · Stopping time defined with relative velocity, and its Epstein form."). The second line is Stokes drag, written with the same quantities [[2]](#weidenschilling "Weidenschilling (1977) · p. 59, Eqs. 11a and 12 · Stokes and Epstein response times for a sphere of given radius.").

<a id="theory-23.1.1-eq1"></a>
[Equation 23.1.1.1](#theory-23.1.1-eq1) · Two stopping times and where they match

$$
\begin{aligned}
t_\text{Epstein} &= \frac{\rho_\text{pebble}\,a}{\rho_\text{gas}\,\bar v},\\
t_\text{Stokes} &= \frac{4}{9\,\mathrm{Kn}}\,t_\text{Epstein}.
\end{aligned}
$$

<a id="theory-23.1.1-p3"></a>
The two times are equal at $\mathrm{Kn}=4/9$ [[2]](#weidenschilling "Weidenschilling (1977) · p. 59, text after Eq. 9 · Equal forces at a mean free path of 4/9 of the radius, taken as the transition."). We use Epstein drag above this value and Stokes drag below it. Each law also needs slow motion through the gas, but the test differs. Let $w$ be the speed of the pebble relative to the gas. Epstein drag needs $w$ far below $\bar v$, and for this example we choose the cutoff $w/\bar v<0.1$. Stokes drag needs a low *particle Reynolds number*, $\mathrm{Re}=2a\rho_\text{gas}w/\mu$, where $\mu$ is the gas viscosity in Pa s. We require $\mathrm{Re}<1$ [[2]](#weidenschilling "Weidenschilling (1977) · p. 59, Eqs. 7–8a and 11a · Reynolds number from diameter and relative speed, with Stokes drag below 1."). Kinetic theory gives $\mu\approx\tfrac12\rho_\text{gas}\bar v\lambda$ [[3]](#whipple "Whipple (1972) · p. 225, text after Eq. A2 · Viscosity from gas density, mean molecular speed and mean free path."), so $\mathrm{Re}=4w/(\bar v\,\mathrm{Kn})$. The Knudsen number chooses the law. The speed test tells us whether we may use it.

<details class="theory-proof">
<summary>Show full derivation · Why the drag laws match at 4/9</summary>

<a id="theory-23.1.1-p4"></a>
Stokes drag on a sphere has magnitude $6\pi\mu a w$, where $\pi$ is the circle constant. The pebble's mass is $m=\tfrac43\pi a^3\rho_\text{pebble}$. Divide momentum by drag and substitute the viscosity relation [above](#theory-23.1.1-p3).

<a id="theory-23.1.1-eq2" tabindex="-1"></a>
[Equation 23.1.1.2](#theory-23.1.1-eq2)

$$
\begin{aligned}
t_\text{Stokes} &= \frac{mw}{6\pi\mu a w}
=\frac{2\rho_\text{pebble}\,a^2}{9\mu}\\
&= \frac{4\rho_\text{pebble}\,a^2}{9\rho_\text{gas}\bar v\lambda}
=\frac{4a}{9\lambda}\,t_\text{Epstein}.
\end{aligned}
$$

<a id="theory-23.1.1-p5"></a>
Since $\lambda/a=\mathrm{Kn}$, this is the second line of [Equation 23.1.1.1](#theory-23.1.1-eq1). The factor is 1 at $\mathrm{Kn}=4/9$. The number belongs to this viscosity relation and to a Knudsen number built on radius. With diameter in place of radius it would be 2/9.

</details>

### How long is a long time?

<a id="theory-23.1.1-p6"></a>
A stopping time of a few hours is short for a pebble that takes a year to go around. Let $\Omega$ be the Keplerian angular frequency in radians per second. A body on a circular Kepler orbit turns through one radian in a time $1/\Omega$, about a sixth of an orbit. The orbital Stokes number $\mathrm{St}$ measures the stopping time against this clock. Small values mean tight coupling. The name is shared with Stokes drag, but the number applies under either drag law.

<a id="theory-23.1.1-p7"></a>
Write $\mathrm{St}_0$ for the value of $\mathrm{St}$ at the midplane. Under Epstein drag we can find it from the gas column. Let $\Sigma$ be the gas mass per area through both faces of the disk, in kg m⁻², and let $z$ be height above the midplane, in metres and negative below it. We assume that the gas has the same temperature at every height and that its pressure holds it up against the star's vertical pull. Near the midplane that pull grows in proportion to $z$. This *hydrostatic balance* makes the density fall from its midplane value $\rho_\text{gas}(0)$ as a Gaussian with scale height $H_\text{gas}=c/\Omega$, where $c$ is the isothermal sound speed, set by the temperature. With $\pi$ the circle constant, we obtain [[1]](#birnstiel "Birnstiel (2024) · preprint p. 5, box, and p. 6, inline and Eq. 3 · Gaussian gas column, orbital Stokes number and its midplane Epstein form.")

<a id="theory-23.1.1-eq3"></a>
[Equation 23.1.1.3](#theory-23.1.1-eq3)

$$
\mathrm{St}_0=\Omega\,t_\text{stop}(0)
=\frac{\pi}{2}\,\frac{\rho_\text{pebble}\,a}{\Sigma}.
$$

<details class="theory-proof">
<summary>Show full derivation · From the gas column to the Stokes number</summary>

<a id="theory-23.1.1-p8"></a>
At height $z$ the vertical pull per unit mass is $\Omega^2z$ and the gas pressure is $\rho_\text{gas}c^2$. Balancing them gives $d\ln\rho_\text{gas}/dz=-\Omega^2z/c^2=-z/H_\text{gas}^2$, whose solution is a Gaussian. Integrating it over all heights gives $\Sigma=\sqrt{2\pi}\,H_\text{gas}\,\rho_\text{gas}(0)$. Molecules with a thermal spread of speeds have the mean speed $\bar v=\sqrt{8/\pi}\,c$. Put both into the midplane Epstein time.

<a id="theory-23.1.1-eq4" tabindex="-1"></a>
[Equation 23.1.1.4](#theory-23.1.1-eq4)

$$
\begin{aligned}
\rho_\text{gas}(0)\,\bar v &= \frac{\Sigma\,\Omega}{\sqrt{2\pi}\,c}\sqrt{\frac{8}{\pi}}\,c
=\frac{2}{\pi}\,\Sigma\,\Omega,\\
\Omega\,t_\text{Epstein} &= \frac{\Omega\,\rho_\text{pebble}\,a}{(2/\pi)\,\Sigma\,\Omega}
=\frac{\pi}{2}\,\frac{\rho_\text{pebble}\,a}{\Sigma}.
\end{aligned}
$$

<a id="theory-23.1.1-p9"></a>
Sound speed and orbital frequency cancel. A warmer disk is thicker and less dense, but its molecules move faster by the same factor.

</details>

<a id="theory-23.1.1-p10"></a>
Now give the disk numbers. We chose simple power laws of orbital radius for the gas. The pebble has density 1500 kg m⁻³. A gas molecule has mass $3.9\times10^{-27}$ kg and an effective cross section of $2\times10^{-19}$ m², values used before for such disks [[4]](#youdin "Youdin & Lithwick (2007) · preprint p. 14, Eq. A1 · Mean molecular mass and molecular cross section."). The mean free path is the mass divided by the product of gas density and cross section. We include no extra factor of $1/\sqrt{2}$ with this effective cross section.

| At the midplane | 1 au | 30 au | Power of radius |
| --- | ---: | ---: | ---: |
| Gas column $\Sigma$ (kg m⁻²) | 10,000 | 333 | −1 |
| Sound speed $c$ (m s⁻¹) | 1000 | 427 | −1/4 |
| Orbital frequency $\Omega$ (s⁻¹) | $2.00\times10^{-7}$ | $1.22\times10^{-9}$ | −3/2 |
| Gas density (kg m⁻³) | $7.98\times10^{-7}$ | $3.79\times10^{-10}$ | −9/4 |
| Mean free path (m) | 0.0244 | 51.5 | 9/4 |
| Knudsen number | 2.44 | 5150 | 9/4 |
| Stopping time, Epstein drag | 3.27 hours | 672 days | 5/2 |
| One orbit | 1.0 year | 164 years | 3/2 |
| Orbital Stokes number, Epstein drag | 0.00236 | 0.0707 | 1 |

<a id="theory-23.1.1-p11"></a>
The powers for stopping time and orbital Stokes number assume Epstein drag. From 1 to 30 au the stopping time grows about 4,900 times and the orbit 164 times, so their ratio grows 30 times. [Equation 23.1.1.3](#theory-23.1.1-eq3) reaches the same result from the column alone. At 1 au it gives $\tfrac{\pi}{2}\times1500\times0.01/10000=0.00236$. At 30 au the column is 30 times thinner, so $\mathrm{St}_0$ is 30 times larger.

<a id="theory-23.1.1-p12"></a>
Run all three examples in order in one Python session. We used Particula 0.5.0 and NumPy 2.3.4. Which law works at each radius? Include a point farther in, at 0.2 au. Choose the law from the mean free path and try its $\mathrm{St}_0$ in the [steady drift calculation](#theory-23.1.1-p15). Combine the radial drift and the difference in orbital speeds in quadrature. If the resulting speed through the gas is too high for that law, reject the result. We use Particula for the Knudsen number and calculate $\mathrm{St}_0$ ourselves because Particula's `get_stokes_number` uses an eddy clock instead of the orbit.

```python
import numpy as np
from particula import particles

orbital_radius_au = np.array([0.2, 1.0, 30.0])
pebble_radius = 0.01  # m
pebble_density = 1500.0  # kg/m^3
molecule_mass = 3.9e-27  # kg
molecule_cross_section = 2e-19  # m^2, effective value

gas_column = 1.0e4 / orbital_radius_au  # kg/m^2
sound_speed = 1000.0 * orbital_radius_au**-0.25  # m/s
orbital_frequency = 2e-7 * orbital_radius_au**-1.5  # 1/s
gas_height = sound_speed / orbital_frequency  # m
gas_density = gas_column / (np.sqrt(2 * np.pi) * gas_height)  # kg/m^3
molecular_speed = np.sqrt(8 / np.pi) * sound_speed  # m/s
mean_free_path = molecule_mass / (gas_density * molecule_cross_section)  # m

knudsen_number = np.array([
    particles.get_knudsen_number(path, pebble_radius)
    for path in mean_free_path
])
epstein_time = pebble_density * pebble_radius / (gas_density * molecular_speed)  # s
stokes_time = 4 / (9 * knudsen_number) * epstein_time  # s
uses_epstein = knudsen_number >= 4 / 9
stopping_time = np.where(uses_epstein, epstein_time, stokes_time)  # s
stokes_number = orbital_frequency * stopping_time

# Midplane speed test, using the steady drift solution derived below.
astronomical_unit = 1.496e11  # m
pressure_slope = -9 / 4 - 2 / 4  # d ln P / d ln r, density and sound speed squared
kepler_speed = orbital_frequency * orbital_radius_au * astronomical_unit  # m/s
gas_lag = -pressure_slope * sound_speed**2 / (2 * kepler_speed)  # m/s, + is headwind
relative_speed = (
    np.abs(gas_lag) * stokes_number * np.sqrt(4 + stokes_number**2)
    / (1 + stokes_number**2)
)  # m/s
speed_ratio = relative_speed / molecular_speed
reynolds_number = 4 * speed_ratio / knudsen_number  # 2 a rho w / viscosity

for index, radius in enumerate(orbital_radius_au):
    if uses_epstein[index]:
        drag_law, slow_enough = "Epstein", speed_ratio[index] < 0.1
    else:
        drag_law, slow_enough = "Stokes", reynolds_number[index] < 1
    print(
        f"{radius:4.1f} au  Kn {knudsen_number[index]:.4g}  {drag_law}"
        f"  w {relative_speed[index]:.2g} m/s"
        f"  w/v {speed_ratio[index]:.2g}  Re {reynolds_number[index]:.2g}"
    )
    if not slow_enough:
        print("  REJECTED, too fast for this drag law, no prediction")
        continue
    print(
        f"  stop {stopping_time[index]:.4g} s  St {stokes_number[index]:.5f}"
        f"  Epstein only {orbital_frequency[index] * epstein_time[index]:.5f}"
    )
```

<a id="theory-23.1.1-p13"></a>
Read the test that belongs to each law. At 0.2 au the pebble moves through the gas at 0.29 m s⁻¹ and $\mathrm{Re}=0.0076$, so Stokes drag passes. At 1 and 30 au Epstein drag passes, with $w/\bar v$ at most 0.0095. These tests cover steady drift at the midplane, without turbulent gusts. We add settling to the speed test for [Stokes drag](#theory-23.1.2-p27) and [Epstein drag](#theory-23.1.2-p22) below.

<a id="theory-23.1.1-p25"></a>
The matched law and the Epstein formula give the same $\mathrm{St}_0$ at 1 and 30 au, 0.00236 and 0.0707 respectively. At 0.2 au the code prints 0.00320, against 0.00047 for Epstein drag alone.

<a id="theory-23.1.1-p24"></a>
Try a radius of 6 cm. At 0.2 au the block rejects Stokes drag because $\mathrm{Re}=1.6$. Restore `pebble_radius = 0.01` and rerun to compare the two laws.

### Does thinner gas always loosen the grip?

<a id="theory-23.1.1-p20"></a>
No. Going outward from 0.2 to 0.47 au the gas thins, yet $\mathrm{St}_0$ falls and the grip tightens. Thinner gas loosens the grip only beyond 0.47 au, where the two drag laws match. Look for that minimum in the plot.

<a id="theory-23.1.1-fig1"></a>
![Log-log plot of the midplane orbital Stokes number of a pebble 2 cm across from 0.2 to 30 au. A solid Stokes line falls from 0.0032 at 0.2 au to a model minimum of 0.0011 at 0.47 au, where a square marks the point at which the two limiting drag laws meet. A solid Epstein line then rises through 0.0024 at 1 au to 0.071 at 30 au. A dashed line extends the Epstein law inward, where it is not valid, down to 0.00047 at 0.2 au.](../../images/coupling-to-orbiting-gas/drag.svg)

<a id="theory-23.1.1-p14"></a>
**Figure 23.1.1.1.** Calculated midplane orbital Stokes number $\mathrm{St}_0$ for the 1 cm radius pebble. The solid lines use the drag law that applies on each side of the square, where the two laws match. The dashed line carries the Epstein formula inward to where it no longer applies.

<a id="theory-23.1.1-p22"></a>
Go inward from the square to see why. The gas gets denser and the mean free path shrinks in proportion, so their product in the viscosity does not change. Viscosity then depends only on molecular speed, and it rises in the warmer gas near the star. By 0.2 au this has cut the Stokes stopping time by 19%, but the orbital period is shorter by a factor of 3.6. Stopping therefore takes up 2.9 times as much of an orbit. On this branch the stopping time varies as radius to the power 1/4 and $\mathrm{St}_0$ as radius to the power −5/4. Extending the Epstein formula to 0.2 au would make $\mathrm{St}_0$ too small by a factor of 6.8. The gas would seem to hold the pebble much more tightly than it does.

<a id="theory-23.1.1-p21"></a>
The sharp corner comes from switching laws. The [slip correction of Section 3.3](../properties/drag-inertia-settling.md#theory-3.3.1-eq1) bends smoothly instead. Its factor $C$ multiplies the Stokes time, giving $C\,t_\text{Stokes}=4C\,t_\text{Epstein}/(9\,\mathrm{Kn})$. It was fitted to particles in air, so we use it only to see how much the choice matters. Compared with our two-law model, the corrected stopping time is 57% longer at the corner, 15% shorter at 1 au and 26% shorter at 30 au.

<a id="theory-23.1.1-p26"></a>
The gap at 30 au has a different cause from the one at the corner. At $\mathrm{Kn}=5150$ there is no doubt that molecules strike one by one, and both formulas give a stopping time proportional to $\rho_\text{pebble}\,a/(\rho_\text{gas}\bar v)$. Only their coefficients differ. At large $\mathrm{Kn}$ the air fit approaches $C=1.657\,\mathrm{Kn}$, so the ratio of the two times approaches $4\times1.657/9=0.74$. A larger $\mathrm{Kn}$ cannot close that gap. The smooth correction shifts the minimum from 0.47 to 0.59 au. Among the three samples at 0.2, 1 and 30 au, both models give the tightest coupling at 1 au and the weakest at 30 au. Treat the 1 au value as approximate, since $\mathrm{Kn}=2.44$ is not far above the match. The match itself moves with the effective cross section, but $\mathrm{St}_0$ under Epstein drag does not.

<a id="theory-23.1.1-p27"></a>
Even in the molecular limit, the drag depends on how molecules leave the surface. Whipple gives an alternative force 1.4 times as large as the one we use [[3]](#whipple "Whipple (1972) · pp. 225–226, Eqs. A3d and A4d · Alternative molecular drag coefficient and stopping time."). At 30 au that would divide the stopping time by 1.4 and lower $\mathrm{St}_0$ from 0.071 to 0.050. This is a separate test of the coefficient. We keep the original law for the calculations below.

### Why does the pebble drift toward the star?

<a id="theory-23.1.1-p15"></a>
The stopping time tells us how tightly the gas holds a pebble. The pressure slope tells us which way drag moves it. A free pebble would orbit at the *Kepler speed* $\Omega r$ at orbital radius $r$. Gas also feels its own pressure $P$. Let $U$ be the gas lag, the Kepler speed minus the gas speed. Where pressure falls outward it carries part of the gas's weight, so the gas orbits more slowly and $U$ is positive. The pebble meets a headwind, loses angular momentum and drifts inward. Where pressure rises outward, $U$ is negative and every step reverses. Let $s=d\ln P/d\ln r$ be the pressure slope at the midplane. We assume that the gas has no radial flow of its own and that there is too little dust to push the gas. We keep only terms of first order in the small ratio $U/(\Omega r)$. With $v_r$ the pebble's radial velocity, positive outward [[1]](#birnstiel "Birnstiel (2024) · preprint pp. 8–9, Eqs. 11–13 · Pressure support and radial dust velocity. Our U is the product of eta and the Kepler speed, with a negligible dust-to-gas ratio."),

<a id="theory-23.1.1-eq5"></a>
[Equation 23.1.1.5](#theory-23.1.1-eq5)

$$
U=-\frac{s\,c^2}{2\,\Omega r},
\qquad
v_r=-2U\,\frac{\mathrm{St}}{1+\mathrm{St}^2}.
$$

<a id="theory-23.1.1-p23"></a>
The speed through the gas used in the first example includes both radial and orbital motion, $w=\lvert U\rvert\,\mathrm{St}\sqrt{4+\mathrm{St}^2}/(1+\mathrm{St}^2)$. Radial drift is fastest at $\mathrm{St}=1$, where its speed equals $\lvert U\rvert$. For much smaller $\mathrm{St}$ the pebble moves with the gas, and for much larger $\mathrm{St}$ it hardly feels the gas.

<details class="theory-proof">
<summary>Show full derivation · A steady drift from two force balances</summary>

<a id="theory-23.1.1-p16"></a>
For gas on a circular orbit at speed $\Omega r-U$, the pressure force makes up the difference between gravity and the pull needed to turn. Pressure is $P=\rho_\text{gas}c^2$. Drop $U^2/r$, which is tiny when $U\ll\Omega r$.

<a id="theory-23.1.1-eq6" tabindex="-1"></a>
[Equation 23.1.1.6](#theory-23.1.1-eq6) · Gas balance

$$
\begin{aligned}
\frac{(\Omega r-U)^2}{r} &= \Omega^2r+\frac{1}{\rho_\text{gas}}\frac{dP}{dr},\\
-2\,\Omega U &= \frac{c^2 s}{r}.
\end{aligned}
$$

<a id="theory-23.1.1-p17"></a>
For the pebble, let $v_r$ and $v_\varphi$ be its small radial and forward velocities relative to a circular Kepler orbit. In this frame the gas moves at 0 and $-U$. In steady drift, the turning of the frame balances drag in each direction. The factor $\Omega/2$ comes from the radial change in Keplerian angular momentum per unit mass, $d(r^2\Omega)/dr=r\Omega/2$.

<a id="theory-23.1.1-eq7" tabindex="-1"></a>
[Equation 23.1.1.7](#theory-23.1.1-eq7) · Pebble balance

$$
\begin{aligned}
0 &= 2\,\Omega\,v_\varphi-\frac{v_r}{t_\text{stop}},\\
0 &= -\frac{\Omega}{2}\,v_r-\frac{v_\varphi+U}{t_\text{stop}}.
\end{aligned}
$$

<a id="theory-23.1.1-p18"></a>
The first line gives $v_\varphi=v_r/(2\,\mathrm{St})$. Put it in the second and multiply by $t_\text{stop}$ to get $v_r(\mathrm{St}+1/\mathrm{St})=-2U$, which is [Equation 23.1.1.5](#theory-23.1.1-eq5). The factor $\mathrm{St}/(1+\mathrm{St}^2)$ peaks at $\mathrm{St}=1$ with the value 1/2, so the fastest drift is $\lvert U\rvert$. The pebble's velocity relative to the gas has a radial part $v_r$ and a forward part $v_\varphi+U$. Together they give $w=\lvert U\rvert\,\mathrm{St}\sqrt{4+\mathrm{St}^2}/(1+\mathrm{St}^2)$, the speed in the first block.

</details>

<a id="theory-23.1.1-p19"></a>
The table supplies the pressure slope. Pressure is $P=\rho_\text{gas}c^2$, so the powers of density and sound speed give $s=-\tfrac94-2\times\tfrac14=-2.75$. At 1 au the Kepler speed is $\Omega r=2\times10^{-7}\times1.496\times10^{11}=29920$ m s⁻¹, and the lag is $U=2.75\times1000^2/(2\times29920)=46$ m s⁻¹. It is the same at 30 au because $c^2$ and $\Omega r$ fall with radius at the same rate, a result of the power laws we chose. The pebble drifts at −0.22 m s⁻¹ at 1 au and −6.46 m s⁻¹ at 30 au. Both are far below the peak of 46 m s⁻¹ because both Stokes numbers are far below 1. Drift is proportional to the slope, so halving $s$ at 30 au would halve the speed to 3.23 m s⁻¹.

<a id="theory-23.1.2"></a>
## 23.1.2 Settling and turbulent redistribution

### Why does the pebble fall to the middle?

<a id="theory-23.1.2-p1"></a>
Drift carries a pebble toward or away from the star. The same stopping time also governs its vertical motion. At height $z$ the star's gravity pulls the pebble toward the midplane with acceleration $\Omega^2z$, for heights much smaller than the orbital radius. For $\mathrm{St}\ll1$, drag quickly brings the pebble to its local terminal velocity, the acceleration times the stopping time [[1]](#birnstiel "Birnstiel (2024) · preprint p. 7, Eq. 7 and following line · Terminal settling velocity toward the midplane."). Weaker drag means a longer stopping time and a faster fall. We take the vertical velocity $v_z$ as positive upward.

<a id="theory-23.1.2-eq1"></a>
[Equation 23.1.2.1](#theory-23.1.2-eq1) · Settling velocity for small St

$$
v_z=-\Omega^2z\,t_\text{stop}=-\mathrm{St}\,\Omega\,z.
$$

<details class="theory-proof">
<summary>Show full derivation · When settling is a steady fall</summary>

<a id="theory-23.1.2-p2"></a>
With constant stopping time and no mixing, the height obeys the equation of a damped spring. Try $z\propto e^{kt}$, with $t$ the elapsed time and $k$ a rate.

<a id="theory-23.1.2-eq2" tabindex="-1"></a>
[Equation 23.1.2.2](#theory-23.1.2-eq2)

$$
\begin{aligned}
0 &= \frac{d^2z}{dt^2}+\frac{1}{t_\text{stop}}\frac{dz}{dt}+\Omega^2z,\\
k &= \frac{-1\pm\sqrt{1-4\,\mathrm{St}^2}}{2\,t_\text{stop}}.
\end{aligned}
$$

<a id="theory-23.1.2-p3"></a>
For $\mathrm{St}\ll1$ the slower rate is $k=-\mathrm{St}\,\Omega$, as in [Equation 23.1.2.1](#theory-23.1.2-eq1). At our 30 au value the exact rate is only 0.5% faster. At $\mathrm{St}=1/2$ the two rates coincide. A pebble released from rest approaches the midplane without crossing it. The settling formula must not be carried to the drift peak at $\mathrm{St}=1$.

</details>

<a id="theory-23.1.2-p21"></a>
This steady fall requires a stopping time short enough for the pebble to adjust as gravity weakens. At constant stopping time, motion is critically damped at $\mathrm{St}=1/2$. Above that value the pebble overshoots the midplane and oscillates about it. We stay well below it.

### What holds the layer up?

<a id="theory-23.1.2-p4"></a>
Eddies do. Compare the [exchange of heat by rising and sinking air](../dynamics/boundary-layer.md#theory-7.2.2-p1). In the disk, eddies carry pebbles both up and down, and more come from where pebbles are plentiful. We describe this with an [eddy diffusivity](../dynamics/plume-dispersion.md#theory-7.3.2-p5) $D$, in m² s⁻¹, which Section 7.3 writes as $K$. In a disk it is natural to measure it in units of sound speed times gas height, $D_\text{gas}=\delta\,c\,H_\text{gas}$. The number $\delta$ is the vertical *mixing strength*. We set $\delta=0.001$ at every height and radius. Equal $\delta$ does not mean equal $D_\text{gas}$, because $c\,H_\text{gas}$ changes with radius. The ratio $\mathrm{Sc}=D_\text{gas}/D_\text{dust}$ of gas diffusivity to dust diffusivity is the Schmidt number. Our baseline is $\mathrm{Sc}=1$, which gives the pebbles the diffusivity of the gas.

<a id="theory-23.1.2-p29"></a>
Can we study settling at one radius while the pebbles drift? With the midplane stopping time held constant, the time to fall to 37% of the initial height is $1/(\mathrm{St}_0\Omega)$. That takes about 67 years at 1 au and 370 years at 30 au. At both places the local drift time $r/\lvert v_r\rvert$ is about 22,000 years. This separation gives the pebbles time to settle before they drift far, provided the disk changes slowly.

<a id="theory-23.1.2-p5"></a>
Let $\rho_\text{dust}$ be the mass of dust per volume. Use the local densities and $\mathrm{St}$ at height $z$ when calculating the vertical flux. We write midplane values as $\rho_\text{gas}(0)$, $\rho_\text{dust}(0)$ and $\mathrm{St}_0$. Mixing evens out the dust-to-gas ratio $q=\rho_\text{dust}/\rho_\text{gas}$, not the dust density itself. With no settling, the dust would therefore be as deep as the gas. Let $J$ be the upward dust flux in kg m⁻² s⁻¹. Treat each column locally, neglecting radial redistribution while the vertical profile settles into balance. In a steady column without sources or sinks, this flux is constant with height. We assume no dust crosses the top or bottom boundary, so the constant is zero. Settling and mixing must then cancel at every height [[1]](#birnstiel "Birnstiel (2024) · preprint p. 11, Eqs. 18–20 · Schmidt number, and vertical transport with mixing of the dust-to-gas ratio.").

<a id="theory-23.1.2-eq3"></a>
[Equation 23.1.2.3](#theory-23.1.2-eq3) · Settling against mixing

$$
J=-\mathrm{St}\,\Omega z\,\rho_\text{dust}
-D_\text{dust}\,\rho_\text{gas}\frac{dq}{dz}=0.
$$

<a id="theory-23.1.2-p6"></a>
If $\mathrm{St}$ keeps its midplane value $\mathrm{St}_0$ at every height, the dust density is also a Gaussian in height. Its scale height follows [[1]](#birnstiel "Birnstiel (2024) · preprint p. 11, Eq. 22 · Dust scale height near the midplane for equal gas and dust diffusivity. The constant factor Sc is our extension."),

<a id="theory-23.1.2-eq4"></a>
[Equation 23.1.2.4](#theory-23.1.2-eq4)

$$
\frac{H_\text{dust}}{H_\text{gas}}=\sqrt{\frac{\delta}{\delta+\mathrm{Sc}\,\mathrm{St}_0}}.
$$

<details class="theory-proof">
<summary>Show full derivation · From zero flux to a scale height</summary>

<a id="theory-23.1.2-p7"></a>
Divide [Equation 23.1.2.3](#theory-23.1.2-eq3) by $\rho_\text{dust}=q\,\rho_\text{gas}$. Set $\mathrm{St}=\mathrm{St}_0$ and use $D_\text{dust}=\delta cH_\text{gas}/\mathrm{Sc}$ and $c=\Omega H_\text{gas}$. Integrate from the midplane, then multiply by the Gaussian gas density.

<a id="theory-23.1.2-eq5" tabindex="-1"></a>
[Equation 23.1.2.5](#theory-23.1.2-eq5)

$$
\begin{aligned}
\frac{d\ln q}{dz} &= -\frac{\mathrm{St}_0\,\Omega z}{D_\text{dust}}
=-\frac{\mathrm{Sc}\,\mathrm{St}_0}{\delta}\,\frac{z}{H_\text{gas}^2},\\
\ln\frac{q(z)}{q(0)} &= -\frac{\mathrm{Sc}\,\mathrm{St}_0}{\delta}\,\frac{z^2}{2H_\text{gas}^2},\\
\ln\frac{\rho_\text{dust}(z)}{\rho_\text{dust}(0)} &=
-\left(1+\frac{\mathrm{Sc}\,\mathrm{St}_0}{\delta}\right)\frac{z^2}{2H_\text{gas}^2}.
\end{aligned}
$$

<a id="theory-23.1.2-p8"></a>
The last line is a Gaussian with $1/H_\text{dust}^2=(1+\mathrm{Sc}\,\mathrm{St}_0/\delta)/H_\text{gas}^2$. For $\mathrm{Sc}\,\mathrm{St}_0\ll\delta$ the dust is as deep as the gas. For $\mathrm{Sc}\,\mathrm{St}_0\gg\delta$ the ratio approaches $\sqrt{\delta/(\mathrm{Sc}\,\mathrm{St}_0)}$.

</details>

<a id="theory-23.1.2-p9"></a>
With $\mathrm{Sc}=1$, compare $\mathrm{St}_0$ with $\delta$. At 1 au it is 2.36 times larger, so the height ratio is $1/\sqrt{1+2.36}=0.55$. At 30 au it is 70.7 times larger and the ratio is $1/\sqrt{71.7}=0.12$. This answers the opening question. It also shows what would overturn the answer, because in this baseline the ratio depends only on $\mathrm{St}_0/\delta$. Raise $\delta$ to 0.03 at 30 au alone and both places have the same fraction. Raise it to 0.04 and the outer ratio becomes 0.60, so the ranking reverses. The midplane drift speeds stay the same because we change only the mixing and keep radial gas flow at zero.

<a id="theory-23.1.2-p10"></a>
Thinner relative to the gas does not mean thinner in kilometres. The gas height grows from 5.0 million km at 1 au to 351 million km at 30 au. The dust scale heights are 2.7 and 41 million km, so the relatively thin layer is 15 times taller.

<a id="theory-23.1.2-p23"></a>
Settling also concentrates dust at the midplane. The column of a Gaussian layer is $\sqrt{2\pi}$ times its scale height times its midplane density. Dividing the dust column by the gas column shows that $q(0)$ exceeds the ratio of the columns by the factor $H_\text{gas}/H_\text{dust}$. That factor is 1.8 at 1 au and 8.5 at 30 au. If dust made up 0.01 of the gas column, the midplane ratio at 30 au would be 0.085. This example tests the assumption that dust has little effect on the gas. We do not use that loading in the drift calculation. At such concentrations the dust could push the gas enough to change the drift speed.

<a id="theory-23.1.2-p11"></a>
The drag law matters here too. At 0.2 au the matched model's $\mathrm{St}_0$ gives a ratio of 0.49. The Epstein value would give 0.82 and hide most of the settling.

<a id="theory-23.1.2-p27"></a>
A pebble can pass the speed test at the midplane and fail higher up, where settling adds to the slip. At 0.2 au the pebble stays in the Stokes regime over one dust scale height, so its stopping time is independent of gas density. Take the same horizontal slip as at the midplane. At $z=H_\text{dust}$ the falling speed is $\mathrm{St}_0\Omega H_\text{dust}=2.3$ m s⁻¹. Combining the unrounded falling speed and horizontal slip in quadrature gives 2.36 m s⁻¹, or 2.4 m s⁻¹ to two significant figures. Using this speed and the local density $\rho_\text{gas}(0)\exp[-(H_\text{dust}/H_\text{gas})^2/2]$ gives $\mathrm{Re}=0.05$, still low enough for Stokes drag. A 4 cm radius pebble passes at the midplane with $\mathrm{Re}=0.48$ but reaches about 1.2 at its own dust scale height, just 0.14 of the gas scale height.

### How much do the assumptions matter?

<a id="theory-23.1.2-p12"></a>
Three choices went into our height ratios. We joined two limiting drag laws, set $\mathrm{Sc}=1$ and held $\mathrm{St}$ at its midplane value. The slip correction tests the first. It shortens the stopping time at 1 and 30 au, so both layers thicken. Test the second with two other forms, $1+\mathrm{St}_0$ and $1+\mathrm{St}_0^2$. One review gives the first for vertical mixing and the second for motion with orbital effects [[1]](#birnstiel "Birnstiel (2024) · preprint p. 11, text after Eq. 18 · The two Schmidt number forms, credited there to Dubrulle and coauthors (1995) and to Youdin and Lithwick (2007). We did not read the first of these.").

<a id="theory-23.1.2-p13"></a>
Neither form is an established vertical law here, so we use both only to test sensitivity. Youdin and Lithwick offer the second as an order-of-magnitude estimate, and their detailed Schmidt number describes *radial* diffusion [[4]](#youdin "Youdin & Lithwick (2007) · preprint p. 4, Eq. 5, and p. 10, Eq. 37 · Order-of-magnitude estimate, and the radial result for isotropic turbulence. Their symbol tau_s is our St."). They find the vertical height separately [[4]](#youdin "Youdin & Lithwick (2007) · preprint pp. 6–7, Eqs. 21–24 · Vertical scale height of particles stirred in a potential well.").

<a id="theory-23.1.2-p14"></a>
The third choice was to hold $\mathrm{St}$ constant with height. Where drag is Epstein at the midplane, it stays Epstein in the thinner gas above, and the stopping time grows as $\mathrm{St}(z)=\mathrm{St}_0\exp(z^2/2H_\text{gas}^2)$. Settling then strengthens with height and the dust density falls faster than a Gaussian. For $\mathrm{Sc}=1$ and Epstein drag at every height [[1]](#birnstiel "Birnstiel (2024) · preprint p. 11, Eq. 21 and following text · Dust profile when the Stokes number rises with height."),

<a id="theory-23.1.2-eq6"></a>
[Equation 23.1.2.6](#theory-23.1.2-eq6)

$$
\begin{aligned}
\ln\frac{\rho_\text{dust}(z)}{\rho_\text{dust}(0)}
&=-\frac{z^2}{2H_\text{gas}^2}\\
&\quad-\frac{\mathrm{St}_0}{\delta}
\left[\exp\left(\frac{z^2}{2H_\text{gas}^2}\right)-1\right].
\end{aligned}
$$

<a id="theory-23.1.2-p15"></a>
Do not use this profile at 0.2 au. The pebble there starts on the Stokes branch, where gas density cancels. Its $\mathrm{St}$ stays constant until $\mathrm{Kn}$ reaches 4/9 at about two gas scale heights, above nearly all the dust. At 1 and 30 au the profile applies, but it has no single Gaussian height. Square each pebble’s height, average the squares and take the square root. This *root-mean-square height* gives extra weight to distant pebbles. For a Gaussian it equals the scale height.

| Root-mean-square dust height divided by gas scale height | 1 au | 30 au |
| --- | ---: | ---: |
| $\mathrm{Sc}=1$, $\mathrm{St}=\mathrm{St}_0$ at every height (baseline) | 0.5459 | 0.1181 |
| Slip correction, otherwise baseline | 0.5762 | 0.1373 |
| $\mathrm{Sc}=1+\mathrm{St}_0^2$ | 0.5459 | 0.1178 |
| $\mathrm{Sc}=1+\mathrm{St}_0$ | 0.5454 | 0.1142 |
| $\mathrm{Sc}=1$, $\mathrm{St}(z)$ rising with height | 0.4827 | 0.1169 |

<a id="theory-23.1.2-p16"></a>
Each alternative changes one choice from the baseline. At 1 au the height assumption matters most. Letting $\mathrm{St}$ rise lowers the ratio by 12%, the slip correction raises it by 6%, and the Schmidt number changes it by less than 0.1%. At 30 au the coefficient of the drag law matters most. The slip correction raises the ratio by 16% and would slow the drift from 6.46 to 4.77 m s⁻¹. Changing the Schmidt number shifts the ratio by up to 3.3%. Letting $\mathrm{St}$ rise changes it by just 1% because most of the dust lies close to the midplane. The ranking survives every row. These are differences between approximations, not measured errors, and all of them keep $\delta$ constant with height.

<a id="theory-23.1.2-p22"></a>
How much do the highest pebbles matter? First integrate to six gas scale heights. Then keep only dust below 90% of the height where the local $\mathrm{St}$ reaches the constant-stopping-time damping threshold of 1/2. Finally try a stricter cut where the combined speed from settling and horizontal slip reaches $0.1\bar v$. At each height recompute $\mathrm{St}$ and both speed components, keeping only the gas lag fixed at its original value. Add the speeds in quadrature. Each cut measures sensitivity by averaging over the dust we retain. Neither predicts where the excluded pebbles go.

<a id="theory-23.1.2-p25"></a>
Run this after the first block with the original 1 cm radius. To test stronger mixing, change only key `2` in `mixing_strength` to 0.032 and then 0.04. Compare `St rises` with `Speed cut`.

```python
# Continue from the first block, run with a radius of 1 cm.
baseline_stokes = np.pi / 2 * 1500 * 0.01 / np.array([1.0e4, 1.0e4 / 30])
if pebble_radius != 0.01 or not np.allclose(stokes_number[1:], baseline_stokes):
    raise ValueError("Set pebble_radius = 0.01 and rerun the first block.")

mixing_strength = {1: 0.001, 2: 0.001}  # array positions of 1 and 30 au

for index, mixing in mixing_strength.items():
    midplane_stokes = stokes_number[index]
    print(f"{orbital_radius_au[index]:.0f} au")

    slip = particles.get_cunningham_slip_correction(knudsen_number[index])
    slip_stokes = orbital_frequency[index] * slip * stokes_time[index]
    for label, schmidt_number, orbital_stokes in (
        ("Sc = 1", 1.0, midplane_stokes),
        ("Slip correction", 1.0, slip_stokes),
        ("Sc = 1 + St^2", 1 + midplane_stokes**2, midplane_stokes),
        ("Sc = 1 + St", 1 + midplane_stokes, midplane_stokes),
    ):
        height_ratio = np.sqrt(mixing / (mixing + schmidt_number * orbital_stokes))
        print(f"  {label:16s} height ratio {height_ratio:.4f}")

    # Compare two cuts of the same extrapolated profile.
    height_limit = np.sqrt(2 * np.log(0.5 / midplane_stokes))
    x = np.linspace(0, height_limit, 60001)  # height / gas height
    st = midplane_stokes * np.exp(x**2 / 2)
    settling = sound_speed[index] * x * st
    drift_slip = gas_lag[index] * st * np.sqrt(4 + st**2) / (1 + st**2)
    slow = np.hypot(settling, drift_slip) < 0.1 * molecular_speed[index]
    speed_limit = x[slow][-1]
    for label, top in (
        ("St rises", 6.0),
        ("Damping cut", 0.9 * height_limit),
        ("Speed cut", speed_limit),
    ):
        height_grid = np.linspace(0, top, 60001)  # height / gas height
        exponent = height_grid**2 / 2
        dust_profile = np.exp(-exponent - midplane_stokes / mixing * np.expm1(exponent))
        mass = np.trapezoid(dust_profile, height_grid)
        if label == "St rises":
            full_mass = mass
        omitted = max(0.0, 1 - mass / full_mass)
        mean_square_height = np.trapezoid(
            height_grid**2 * dust_profile, height_grid
        ) / mass
        print(
            f"  {label:16s} top {top:.3f} Hgas  omitted {omitted:.2%}"
            f"  retained RMS / Hgas {np.sqrt(mean_square_height):.4f}"
        )
```

<a id="theory-23.1.2-p24"></a>
All three calculations give 0.4827 and 0.1169. That tells us the upper tail contributes little. They could still agree on a wrong answer because all assume terminal settling. What supports that assumption here is how small $\mathrm{St}$ remains even two dust scale heights up, 0.004 at 1 au and 0.073 at 30 au.

<a id="theory-23.1.2-p26"></a>
Now increase only vertical mixing at 30 au. Keep the same gas profile and zero radial gas flow. The speed test still excludes turbulent gusts. At 30 au with $\delta=0.04$, the speed cut removes 2.2% of the extrapolated dust mass and lowers the outer ratio from 0.525 to 0.495. Both exceed the inner 0.483. With $\delta=0.032$ the cut removes just 1.3% but takes us from 0.492 to 0.473, crossing the inner value. This crossing shows how much distant pebbles count in the average. Discarding them tells us nothing about whether changing their drag would reverse the ranking.

### Which way does a thin layer drift?

<a id="theory-23.1.2-p17"></a>
Restore `mixing_strength[2]` to 0.001 in the second block and rerun it. Keep the gas column and temperature fixed and reverse only the pressure slope, from $s=-2.75$ to $+2.75$. Gas can have such a slope on the inner side of a pressure bump. Which way does the pebble move at each place, and what happens to its layer?

<a id="theory-23.1.2-p28"></a>
Compare the two signs with a flat pressure profile. Run this last block after the first two, still using the 1 cm radius.

```python
for index in (1, 2):
    midplane_stokes = stokes_number[index]
    print(f"{orbital_radius_au[index]:.0f} au")
    for slope in (-2.75, 0.0, 2.75):
        lag = -slope * sound_speed[index] ** 2 / (2 * kepler_speed[index])  # m/s
        radial_velocity = -2 * lag * midplane_stokes / (1 + midplane_stokes**2)
        print(f"  slope {slope:+.2f}      drift {radial_velocity:+.3f} m/s")
```

<a id="theory-23.1.2-p18"></a>
The midplane drift becomes +0.22 m s⁻¹ at 1 au and +6.46 m s⁻¹ at 30 au, now away from the star. The gas orbits faster than the pebble would, and the tailwind pushes it outward. The height ratios do not change, because $s$ appears nowhere in [Equation 23.1.2.4](#theory-23.1.2-eq4). In that equation a thin layer tells us about $\mathrm{Sc}\,\mathrm{St}_0/\delta$, which is $\mathrm{St}_0/\delta$ in our baseline. It does not tell us the direction of drift. Nor does it fix the speed. At 30 au a grain of 1 mm radius in gas mixed ten times more weakly would have the same ratio of 0.12, yet drift about ten times more slowly. With no slope there is no drift now, but that says nothing about the past. A pebble at a pressure peak may have drifted there.

> The same thin dust layer can have either inward or outward drift at the midplane. Settling competes with mixing to set its thickness. The local pressure slope sets the drift direction when gas has no radial flow.

<a id="theory-23.1.2-p19"></a>
The answer holds for a population of compact spheres of fixed size in a smooth synthetic disk. The quoted drift speeds apply at the midplane. Higher up, the gas density and even its radial pressure slope can differ, so these speeds need not represent the whole layer. Pores, growth and enough dust to push back on the gas would each need more physics. So would radial gas flow. With the slope reversed, gas flowing inward at 0.30 m s⁻¹ would outweigh the outward drift of 0.22 m s⁻¹ at 1 au and carry the pebble inward. Drag must be proportional to relative speed, which needs $w$ far below $\bar v$ for Epstein drag and $\mathrm{Re}<1$ for Stokes drag. The settling result also needs $\mathrm{St}$ well below 1/2 wherever most of the dust lies.

<a id="theory-23.1.2-p20"></a>
Return to the original disk, where pressure falls outward, and add a smaller neighbor in the same gas with the same mixing. At 30 au a solid grain of 1 mm radius has a tenth of the pebble's $\mathrm{St}_0$ and drifts inward at 0.65 m s⁻¹. The pebble drifts inward at 6.46 m s⁻¹. The local difference in radial speed is 5.8 m s⁻¹ even before turbulence contributes. If their paths bring them into contact, do they [stick, bounce or break](collision-outcomes.md#theory-23.2.2-p18)?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="birnstiel"></a>
[1] Tilman Birnstiel (2024). “Dust Growth and Evolution in Protoplanetary Disks.” *Annual Review of Astronomy and Astrophysics* 62, 157–202. [doi:10.1146/annurev-astro-071221-052705](https://doi.org/10.1146/annurev-astro-071221-052705). Pages and equations are those of the [preprint, arXiv 2312.13287v1](https://arxiv.org/abs/2312.13287v1). pp. 5–9 and 11, Eqs. 1–3, 7, 11–13 and 18–22. Return to [the Epstein time](#theory-23.1.1-p2), [the column formula](#theory-23.1.1-p7), [the drift](#theory-23.1.1-p15), [settling](#theory-23.1.2-p1), [the flux balance](#theory-23.1.2-p5), [the dust height](#theory-23.1.2-p6), [the Schmidt forms](#theory-23.1.2-p12) or [the profile with height](#theory-23.1.2-p14).

<a id="weidenschilling"></a>
[2] S. J. Weidenschilling (1977). “Aerodynamics of solid bodies in the solar nebula.” *Monthly Notices of the Royal Astronomical Society* 180, 57–70. [doi:10.1093/mnras/180.2.57](https://doi.org/10.1093/mnras/180.2.57). [Scanned article](https://articles.adsabs.harvard.edu/pdf/1977MNRAS.180...57W). p. 59, Eqs. 7–8a, 11a and 12 and text after Eq. 9. Return to [the two drag laws](#theory-23.1.1-p2) or [the match at 4/9 and the speed test](#theory-23.1.1-p3).

<a id="whipple"></a>
[3] F. L. Whipple (1972). “On certain aerodynamic processes for asteroids and comets.” In *From Plasma to Planet*, Nobel Symposium 21, 211–232. [Scanned chapter](https://articles.adsabs.harvard.edu/pdf/1972fpp..conf..211W). pp. 225–226, text after Eq. A2 and Eqs. A3d and A4d. Return to the [viscosity relation](#theory-23.1.1-p3) or the [alternative drag coefficient](#theory-23.1.1-p27).

<a id="youdin"></a>
[4] Andrew N. Youdin and Yoram Lithwick (2007). “Particle stirring in turbulent gas disks: Including orbital oscillations.” *Icarus* 192, 588–604. [doi:10.1016/j.icarus.2007.07.012](https://doi.org/10.1016/j.icarus.2007.07.012). Pages and equations are those of the [preprint, arXiv 0707.2975v1](https://arxiv.org/abs/0707.2975v1). pp. 4, 6–7, 10 and 14, Eqs. 5, 21–24, 37 and A1. Return to [the molecular values](#theory-23.1.1-p10) or [the radial Schmidt number](#theory-23.1.2-p13).
