---
theorySection: true
theorySymbols:
  D: diameter@theory-3.5.1-p1
  κ: local-particle-diffusivity@theory-3.5.1-p3
  k: local-boltzmann-constant@theory-3.5.1-p2
  T: local-temperature@theory-3.5.1-p2
  B: local-mechanical-mobility@theory-3.5.1-p1
  C: local-slip-correction@theory-3.5.1-p3
  μ: local-air-viscosity@theory-3.5.1-p3
  π: local-circle-constant@theory-3.5.1-p3
  m: local-particle-mass@theory-3.5.1-p1
  τ: local-response-time@theory-3.5.1-p1
  x: local-centered-displacement@theory-3.5.1-p2
  v: local-centered-velocity@theory-3.5.1-p2
  t: local-lag@theory-3.5.1-p2
  f: local-thermal-force@theory-3.5.1-p5
  s: local-earlier-time@theory-3.5.1-p6
  h: local-step-duration@theory-3.5.2-p9
  q: local-step-variance@theory-3.5.2-p9
  y: local-trap-position@theory-3.5.2-p14
  ω: local-trap-frequency@theory-3.5.2-p14
  R: local-contact-distance@theory-3.5.3-p2
  K: local-pair-rate@theory-3.5.3-p5
  n: local-partner-concentration@theory-3.5.3-p6
  r: local-pair-separation@theory-3.5.3-p6
description: Calculate how far identical particles spread about their mean path, see why twice the time can give four times or twice the mean-square displacement, and check when diffusion can supply a collision rate.
---

# 3.5 Brownian motion and particle diffusion

<a id="theory-3.5"></a>
<a id="theory-3.5-fig1"></a>
![Two predicted bell curves of sideways position after 1 second in air, each centered on its own mean and drawn on one distance scale. Particles 1 µm in diameter form a low, wide curve with an rms spread of 7.44 µm to either side. Particles 10 µm in diameter, marked by a gold ring, form a tall, narrow curve with an rms spread of 2.20 µm. The tails extend beyond the marked distances.](../../images/brownian-motion/toc.svg)

<a id="theory-3.5-p1"></a>
How far does a particle wander from its mean path? After one second in still air, dry, neutral spheres 1 µm across spread 7.44 µm sideways, compared with 2.20 µm for spheres 10 µm across. The spread is the root-mean-square (rms) distance from the mean along one horizontal axis. We assume free motion, thermal starting velocities and, for the picture, a Gaussian distribution. Each curve encloses the same total probability, so the narrower one stands taller. The smaller spheres spread farther in one second because they move more easily through air. Now give each size just one [response time](drag-inertia-settling.md#theory-3.3.2-p2), the time for drag to reduce a velocity difference to 37% of its initial value. The large spheres get 312 µs against 3.58 µs, about 87 times as long. The order flips. They spread 23.5 nm against 8.53 nm for the small spheres.

## Knowledge graph

<a id="theory-3.5-fig2"></a>
![Drift and late spread share one mobility. Two sizes of free, dry, neutral sphere in still air at 293 K, 1 µm and a gold-ringed 10 µm. Icons are schematic. Both sizes have the same density. Each spread panel has its own scale. One mobility, 11.5 times larger for the small sphere, sets drift under a steady push and widens the late spread around that drift. The ringed sphere has 1,000 times the mass. Mass times mobility gives the response time, 3.6 µs at 1 µm and 312 µs at 10 µm. At lags much shorter than the response time, paths are nearly straight and twice the lag gives twice the width. At much longer lags, paths are jagged and twice the lag gives about 1.41 times the width. Gas collisions drive both, and mass narrows the early spread. At 1 s the spreads are 7.4 and 2.2 µm to either side of the mean.](../../images/brownian-motion/graph.svg)

<a id="theory-3.5-p2"></a>
Start at Mobility. Under the same steady push, the small sphere drifts 11.5 times as fast. Its greater mobility also widens the late spread. Now follow Mass. The gold-ringed 10 µm sphere from [Section 3.3](drag-inertia-settling.md#theory-3.3-p2) has 1,000 times the mass and a lower thermal speed. Mass times mobility gives the response time. Well before that time the path is nearly straight, or ballistic. Much later, many changes of direction give the jagged path of diffusion. Compare the widths as time doubles, using each panel’s own scale. Gas molecules slow the drift, and their uneven impacts sustain the random motion called **Brownian motion**. How can the same mobility govern both steady drift and late spread?

<a id="theory-3.5.1"></a>
## 3.5.1 Mobility and diffusivity

<a id="theory-3.5.1-p1"></a>
A steady push gives a sphere of physical diameter $D$ a [steady drift](drag-inertia-settling.md#theory-3.3.3-p1) through the air. The [mechanical mobility](drag-inertia-settling.md#theory-3.3.1-p3) $B$ is that drift speed per unit force, in m s⁻¹ N⁻¹. We again take drag to be proportional to velocity, so $B$ is constant. Multiplying it by the sphere’s mass $m$ gives the [response time](drag-inertia-settling.md#theory-3.3.2-p2) $\tau=mB$. The spheres still have density 1000 kg m⁻³, and they carry no charge. For this calculation we set the temperature to 293.15 K. The air is still, with dynamic viscosity $1.81\times10^{-5}$ Pa s and mean free path 66 nm. We use the [same slip correction](drag-inertia-settling.md#theory-3.3.1-eq1).

<a id="theory-3.5.1-p2"></a>
Drag alone would bring every sphere to exactly the mean velocity. Gas molecules prevent this because they strike unevenly from moment to moment. Let $v$ be one sphere’s horizontal velocity minus the mean, and let $x$ be its horizontal displacement minus the mean displacement during a lag $t$. The lag is the time between two looks at the same sphere. At absolute temperature $T$, thermal equilibrium fixes the average of $v^2$ along one axis at $k_\mathrm{B}T/m$, where $k_\mathrm{B}$ is the Boltzmann constant in J K⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · §9.5, pp. 378–379, Eqs. 9.59–9.60 and 9.66 · Thermal kinetic energy in three dimensions, one third along each axis."). The square root of the mean-square velocity, the rms thermal speed, is 2.78 mm s⁻¹ for the small sphere and 0.0879 mm s⁻¹ for the large one. We start the clock once the spheres have reached this equilibrium.

<a id="theory-3.5.1-p3"></a>
A sphere moving to the right tends to keep moving that way for a while. To measure this memory, multiply each sphere’s velocity now by its velocity a lag $t$ later, average over many spheres and divide by the mean-square velocity. The result, the normalized velocity memory, starts at one. Assume that future random kicks from the gas are uncorrelated with the velocity now. They then add nothing to the average product, and only drag changes it. With linear drag the memory therefore inherits the exponential decay of the velocity gap in Section 3.3, $e^{-t/\tau}$. The area under this curve over time is $\tau$. Define the diffusivity $\kappa$ as half the long-lag growth rate of the average of $x^2$, in m² s⁻¹. Many books print it as $D$, which we reserve for diameter. Multiplying the mean-square velocity $k_\mathrm{B}T/m$ by the memory time $mB$ cancels the mass and leaves $k_\mathrm{B}TB$ [[2]](#fuks "Fuks (1958 translation) · §35, p. 201, Eq. 35.2 · Diffusivity from thermal energy and mechanical mobility.") [[3]](#fs "Flagan & Seinfeld (1988) · §5.4, pp. 311–312, Eqs. 5.67 and 5.70–5.71 · Diffusivity of a sphere with slip and its relation to mobility."). The second form uses the slip correction $C$, the air viscosity $\mu$ and the circle constant $\pi$.

<a id="theory-3.5.1-eq1"></a>
[Equation 3.5.1.1](#theory-3.5.1-eq1) · Diffusivity along one axis

$$
\kappa = k_\mathrm{B}TB=\frac{k_\mathrm{B}TC}{3\pi\mu D}.
$$

| Diameter (µm) | $B$ (m s⁻¹ N⁻¹) | $\tau$ (µs) | $\kappa$ (m² s⁻¹) |
| ---: | ---: | ---: | ---: |
| 1 | 6.83 × 10⁹ | 3.58 | 2.77 × 10⁻¹¹ |
| 10 | 5.96 × 10⁸ | 312 | 2.41 × 10⁻¹² |

<a id="theory-3.5.1-p4"></a>
The small sphere has 11.5 times the mobility, so it also has 11.5 times the diffusivity. Double the density at fixed diameter and the mean-square thermal velocity halves. The memory time doubles, leaving the diffusivity unchanged.

<details class="theory-proof">
<summary>Show full derivation · From velocity memory to diffusivity</summary>

<a id="theory-3.5.1-p5"></a>
Start with Newton’s second law for the velocity about the mean. Linear drag exerts the force $-v/B$, and $f$ is the fluctuating thermal force with zero mean [[1]](#sp "Seinfeld & Pandis (2016) · §9.5, p. 377, Eqs. 9.52–9.53 · Linear drag plus a fluctuating force."). Assume that later values of $f$ are uncorrelated with the velocity now. Multiply the equation at time $t$ by the earlier velocity $v(0)$ and average over many spheres, which we write with angle brackets. The force term drops out.

<a id="theory-3.5.1-eq2" tabindex="-1"></a>
[Equation 3.5.1.2](#theory-3.5.1-eq2) · Velocity memory

$$
\begin{aligned}
m\frac{dv}{dt} &= -\frac{v}{B}+f(t),\\
\frac{d}{dt}\langle v(0)v(t)\rangle &= -\frac{1}{\tau}\langle v(0)v(t)\rangle,\\
\langle v(0)v(t)\rangle &= \frac{k_\mathrm{B}T}{m}\exp(-t/\tau).
\end{aligned}
$$

<a id="theory-3.5.1-p6"></a>
The last line uses the equilibrium value at $t=0$. Now integrate the velocity to get the displacement, which starts at zero. Let $s$ be the time counted back from $t$. In equilibrium the correlation between two velocities depends only on the time between them, so $\langle v(t-s)v(t)\rangle=\langle v(0)v(s)\rangle$.

<a id="theory-3.5.1-eq3" tabindex="-1"></a>
[Equation 3.5.1.3](#theory-3.5.1-eq3) · Growth rate of the mean-square displacement

$$
\begin{aligned}
x(t) &= \int_0^t v(t-s)\,ds,\\
\frac{d\langle x^2\rangle}{dt} &= 2\langle x(t)v(t)\rangle
=2\int_0^t\langle v(0)v(s)\rangle\,ds\\
&=\frac{2k_\mathrm{B}T\tau}{m}\left[1-\exp(-t/\tau)\right].
\end{aligned}
$$

<a id="theory-3.5.1-p7"></a>
At long lags the exponential vanishes. By definition the remaining rate is $2\kappa$, so $\kappa=k_\mathrm{B}T\tau/m$. Substitute $\tau=mB$ to recover [Equation 3.5.1.1](#theory-3.5.1-eq1). The units are J × m s⁻¹ N⁻¹, which reduce to m² s⁻¹. For the small sphere, $1.381\times10^{-23}\times293.15\times6.835\times10^9=2.77\times10^{-11}$ m² s⁻¹.

<a id="theory-3.5.1-p8"></a>
A second argument reaches the same result without following any velocity. In still air at equilibrium, the concentration falls with height according to the Boltzmann distribution. Settling carries particles down while diffusion carries them back up. The two flows balance at every height only if $\kappa=k_\mathrm{B}TB$ [[2]](#fuks "Fuks (1958 translation) · §35, p. 205, Eqs. 35.8–35.10 · Balance of settling and diffusion in an equilibrium height profile.").

</details>

<a id="theory-3.5.1-p9"></a>
How long must we wait before the mean square grows nearly as $2\kappa t$?

<a id="theory-3.5.2"></a>
## 3.5.2 Mean-square displacement

<a id="theory-3.5.2-p1"></a>
Square each sphere’s displacement from the mean and average the squares. The result $\langle x^2\rangle$ is the mean-square displacement (MSD), and its square root is the rms spread. Soon after the clock starts, each sphere still has nearly its initial thermal velocity. Twice the lag then gives twice the distance and four times the MSD. Much later, twice the lag gives only twice the MSD. One expression covers both ends and the change between them [[2]](#fuks "Fuks (1958 translation) · §35, p. 204, Eqs. 35.5–35.7 · One-axis displacement at any lag and its early limit.") [[4]](#lr "Li & Raizen (2012 preprint) · p. 3, Eqs. 5–6 · Displacement of a free particle in thermal equilibrium.").

<a id="theory-3.5.2-eq1"></a>
[Equation 3.5.2.1](#theory-3.5.2-eq1) · Free MSD along one axis

$$
\begin{aligned}
\langle x^2\rangle &= 2\kappa\left[t-\tau\left(1-e^{-t/\tau}\right)\right],\\
\langle x^2\rangle &\simeq \frac{k_\mathrm{B}T}{m}t^2 && \text{for }t\ll\tau,\\
\langle x^2\rangle &\simeq 2\kappa t && \text{for }t\gg\tau.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · The MSD at any lag</summary>

<a id="theory-3.5.2-p2"></a>
[Equation 3.5.1.3](#theory-3.5.1-eq3) gives the growth rate at every lag. Replace $k_\mathrm{B}T\tau/m$ with $\kappa$ and integrate from zero, where the displacement is zero.

<a id="theory-3.5.2-eq2" tabindex="-1"></a>
[Equation 3.5.2.2](#theory-3.5.2-eq2)

$$
\begin{aligned}
\langle x^2\rangle &= 2\kappa\int_0^t\left(1-e^{-s/\tau}\right)ds\\
&=2\kappa\left[t-\tau\left(1-e^{-t/\tau}\right)\right].
\end{aligned}
$$

<a id="theory-3.5.2-p3"></a>
For a short lag, expand the exponential to second order.

<a id="theory-3.5.2-eq3" tabindex="-1"></a>
[Equation 3.5.2.3](#theory-3.5.2-eq3)

$$
\begin{aligned}
1-e^{-t/\tau} &\simeq \frac{t}{\tau}-\frac{t^2}{2\tau^2},\\
\langle x^2\rangle &\simeq \frac{\kappa t^2}{\tau}=\frac{k_\mathrm{B}T}{m}t^2 .
\end{aligned}
$$

<a id="theory-3.5.2-p4"></a>
For a long lag the exponential vanishes and the MSD tends to $2\kappa(t-\tau)$. The missing $2\kappa\tau$ stays constant while the leading term $2\kappa t$ keeps growing, so its share shrinks as $\tau/t$. Set the early form equal to this leading term and they meet at $t=2\tau$. At $t=\tau$ the full expression gives $2\kappa\tau/e$. Doubling that lag multiplies the MSD by $e+1/e=3.09$.

</details>

<a id="theory-3.5.2-p5"></a>
From one response time to two, the width grows by a factor of 1.76 and the MSD by 3.09. At the same positive lag the small sphere always has the wider spread in this model. Its $\kappa$ is larger and its $\tau$ is shorter, so both factors in the growth rate $2\kappa(1-e^{-t/\tau})$ are larger. The order in the opening flips because the large sphere’s response time is 87 times as long, and it covers more distance in that extra time.

| Lag | 1 µm sphere, rms spread | 10 µm sphere, rms spread |
| --- | ---: | ---: |
| Its own $\tau$ | 8.53 nm | 23.5 nm |
| Twice its own $\tau$ | 15.0 nm | 41.3 nm |
| 1 s | 7.44 µm | 2.20 µm |

<a id="theory-3.5.2-p6"></a>
Divide each lag by $\tau$ and each MSD by $2\kappa\tau$, and both sizes fall on one curve. Follow the solid curve from lower left to upper right. How close is it to the diffusion line after ten response times?

<a id="theory-3.5.2-fig1"></a>
![Model curve for free particles on logarithmic axes. Scaled one-axis mean-square displacement rises as lag squared at short lags and in proportion to lag at long lags. At one response time the curve is 0.368. The limiting lines cross at two response times, at height 2, where the curve is 1.135. An upper strip shows the curve reaching 37% of the diffusion line at one response time, 90% at ten and 99% at one hundred, with no sharp cutoff.](../../images/brownian-motion/spread.svg)

**Figure 3.5.2.1.** Calculated one-axis MSD of a free sphere against lag, both scaled. The height is a mean square, so the rms width follows its square root. The dotted line is the early limit and the dashed line is diffusion. They cross at $2\tau$, where the solid curve reaches only 57% of either. The upper strip gives the MSD as a share of the diffusion line. A lag of 1 s lies far beyond the right edge, at about 279,000 $\tau$ for the 1 µm sphere and 3,200 $\tau$ for the 10 µm sphere. The figure contains no measurements.

<a id="theory-3.5.2-p7"></a>
The change is gradual. The simple form $2\kappa t$ overestimates the MSD by a factor of 2.72 at $\tau$, by 11% at $10\tau$ and by 1% at $100\tau$. Choose the lag from the error you can accept. The early part also depends on how the spheres start. Its $t^2$ growth comes from the range of thermal starting velocities. Spheres released with one shared velocity would at first spread less about their mean, then approach the same diffusivity.

<a id="theory-3.5.2-p18"></a>
Particula’s `get_aerodynamic_mobility` returns the mechanical mobility $B$ used here. Pass radius to the Knudsen number and mobility functions. The last lines evaluate [Equation 3.5.2.1](#theory-3.5.2-eq1), using `np.expm1` to compute $e^{-t/\tau}-1$. At extremely short lags the sum still loses precision. Use the early limit there.

```python
import numpy as np
from particula import particles

particle_diameter = np.array([1e-6, 10e-6])  # m
particle_radius = particle_diameter / 2  # m
particle_density = 1000.0  # kg/m^3
air_temperature = 293.15  # K
air_dynamic_viscosity = 1.81e-5  # Pa s
air_mean_free_path = 66e-9  # m

knudsen_number = particles.get_knudsen_number(
    air_mean_free_path, particle_radius
)
slip_correction = particles.get_cunningham_slip_correction(knudsen_number)
mechanical_mobility = particles.get_aerodynamic_mobility(
    particle_radius, slip_correction, air_dynamic_viscosity
)  # m/s per N
particle_diffusivity = particles.get_diffusion_coefficient(
    air_temperature, mechanical_mobility
)  # m^2/s, along one axis
particle_mass = particle_density * np.pi * particle_diameter**3 / 6  # kg
response_time = particle_mass * mechanical_mobility  # s

for lag_time in (response_time, 2 * response_time, 1.0):  # s
    lag_ratio = lag_time / response_time
    mean_square_displacement = (
        2
        * particle_diffusivity
        * response_time
        * (lag_ratio + np.expm1(-lag_ratio))
    )  # m^2
    root_mean_square_spread = np.sqrt(mean_square_displacement)  # m
    print("rms spread (nm):", np.round(root_mean_square_spread * 1e9, 2))
```

<a id="theory-3.5.2-p19"></a>
The rows give the table values in nanometres, with the 1 µm sphere first. The last row, 7,438 and 2,196 nm, is the spread after 1 s. Before you replace `1.0` with `2.0`, predict the new last row. At such long lags both spreads should grow by approximately $\sqrt2$, and the code gives 10,519 and 3,106 nm. Next try `1e-4`, or 0.1 ms, and predict which sphere $2\kappa t$ describes better. The spreads are 73.04 and 8.35 nm. To compare, divide $2\kappa t$ by the computed MSD in m² before taking the square root. The ratio is 1.04 for the small sphere, which has had 28 response times, and 6.92 for the large one, which has had a third of one.

### Why do some books write 6 where we write 2?

<a id="theory-3.5.2-p8"></a>
They count three directions. Picture the path as a series of steps, each lasting much longer than $\tau$, so that one step says almost nothing about the next. When the steps are uncorrelated their mean squares add, and the MSD grows in proportion to the number of steps [[5]](#feynman "Feynman, Leighton & Sands · Vol. I, §41–4, Eqs. 41.17–41.18 · Mean square of a sum of uncorrelated steps."). Each axis contributes $2\kappa t$, so the squared straight-line distance in three dimensions averages $6\kappa t$. Feynman’s result $6k_\mathrm{B}Tt/\mu$ says the same thing, with his $\mu$ standing for $1/B$ [[5]](#feynman "Feynman, Leighton & Sands · Vol. I, §41–4, Eq. 41.21 · Mean-square distance in three dimensions."). The diffusivity is the same in both formulas. The three-dimensional rms distance after 1 s is $\sqrt3$ times ours, or 12.9 µm for the 1 µm sphere.

<details class="theory-proof">
<summary>Show full derivation · Adding steps, then adding axes</summary>

<a id="theory-3.5.2-p9"></a>
Let each step last a time $h$, in s, and let $q$ be its mean-square length along one axis, in m². Square the sum of $t/h$ steps. Products of two different steps average to zero when the steps are uncorrelated, which leaves one $q$ per step. Compare with $2\kappa t$, then add three equivalent axes $x_1$, $x_2$ and $x_3$.

<a id="theory-3.5.2-eq4" tabindex="-1"></a>
[Equation 3.5.2.4](#theory-3.5.2-eq4) · One axis and three

$$
\begin{aligned}
\langle x^2\rangle &= \frac{t}{h}q=2\kappa t,
\qquad \kappa=\frac{q}{2h},\\
\langle x_1^2+x_2^2+x_3^2\rangle &= 3\times2\kappa t=6\kappa t.
\end{aligned}
$$

<a id="theory-3.5.2-p10"></a>
Real steps keep a trace of memory. Take $h=10\tau$. [Equation 3.5.2.1](#theory-3.5.2-eq1) gives $q=0.90\times2\kappa h$, so over many steps the squares alone add up to about 90% of the long-lag estimate $2\kappa t$. Almost all the missing 10% of $2\kappa t$ comes from neighboring steps. Integrating [Equation 3.5.1.2](#theory-3.5.1-eq2) over two adjacent steps gives

<a id="theory-3.5.2-eq5" tabindex="-1"></a>
[Equation 3.5.2.5](#theory-3.5.2-eq5)

$$
\langle x(\text{one step})\,x(\text{next step})\rangle
=\kappa\tau\left(1-e^{-h/\tau}\right)^2 .
$$

<a id="theory-3.5.2-p11"></a>
Each step has two neighbors, and each pair of neighbors is shared by two steps. Over many steps this adds about $2\kappa\tau$ per step, or about $0.10\times2\kappa h$ when $h=10\tau$. The total returns to approximately $2\kappa h$ per step. The fractional correction shrinks as $\tau/h$, so the uncorrelated walk becomes accurate at long lags.

</details>

### Does a real bead follow the free curve?

<a id="theory-3.5.2-p12"></a>
Return to the MSD along one axis. Li and coauthors tracked a single silica bead in air at two pressures [[6]](#li2010 "Li et al. (2010) · pp. 1674–1675, Fig. 3 · Displacement of one trapped bead at two pressures."). They inferred a diameter of 2.79 µm from its response time at 99.8 kPa [[4]](#lr "Li & Raizen (2012 preprint) · p. 6 · Inferred diameter of the bead."). A laser trap pulled the bead back toward the center. We compare many starting times along one track with many spheres by assuming that the track samples the equilibrium motion fairly. The table compares displacements we read from the replotted figure with calculations at the same lags, with and without the trap [[4]](#lr "Li & Raizen (2012 preprint) · p. 3, Eqs. 5 and 11, and p. 5, Fig. 4 · Free and trapped laws and the replotted observations."). The authors set the displacement scale at each pressure by fitting the trapped curve [[6]](#li2010 "Li et al. (2010) · p. 1674 · Position calibration from the displacement fit."), so compare how the MSD changes when the lag doubles.

| Pressure (kPa) | Lag (µs) | Lag ÷ $\tau$ | Observed MSD (nm²) | With trap (nm²) | Free (nm²) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 99.8 | 50 | 1.03 | 311 | 312 | 336 |
| 99.8 | 100 | 2.06 | 778 | 788 | 1,030 |
| 2.75 | 150 | 1.02 | 1,450 | 1,460 | 3,030 |
| 2.75 | 300 | 2.04 | 661 | 642 | 9,320 |

<a id="theory-3.5.2-p13"></a>
At 99.8 kPa the observed MSD grows by a factor of about 2.5 when the lag doubles, against a calculated 3.1 for a free bead. At 2.75 kPa the free prediction again grows by 3.1, but the observed MSD falls to about 0.46 of its earlier value. Each ratio compares two lags at one pressure, so the fitted displacement scale cancels. Thinner air gives the bead a longer memory, and the trap has more time to turn it around before one $\tau$ has passed. If we also accept the fitted scales, the observed MSD near one response time is 93% of the free value at the higher pressure and 48% at the lower one. Matching $t/\tau$ is therefore not enough to make a trapped bead comparable to a free one. A curve that levels off may show confinement and says little by itself about $\kappa$.

<details class="theory-proof">
<summary>Show full derivation · Inputs and the trapped curve</summary>

<a id="theory-3.5.2-p14"></a>
Let $y$ be the bead’s position from the trap center and $\omega_0$ the natural angular frequency of the trap. Add the pull $-m\omega_0^2y$ to the equation of motion. Multiply by the starting position $y(0)$ and average. Later thermal kicks are uncorrelated with this earlier position, so the random force drops out. At equilibrium $\langle y^2\rangle=k_\mathrm{B}T/(m\omega_0^2)$, and position and velocity at the same instant are uncorrelated, so the position memory starts with zero slope [[4]](#lr "Li & Raizen (2012 preprint) · p. 3, Eqs. 10–12 · Linear restoring force and the trapped displacement law.").

<a id="theory-3.5.2-eq6" tabindex="-1"></a>
[Equation 3.5.2.6](#theory-3.5.2-eq6) · Displacement in a trap

$$
\begin{aligned}
0 &= \left(\frac{d^2}{dt^2}+\frac{1}{\tau}\frac{d}{dt}+\omega_0^2\right)\langle y(0)y(t)\rangle,\\
\langle y(0)y(t)\rangle &= \frac{k_\mathrm{B}T}{m\omega_0^2}\,e^{-t/(2\tau)}
\left[\cos\omega_1t+\frac{\sin\omega_1t}{2\omega_1\tau}\right],\\
\langle x^2\rangle &= 2\langle y^2\rangle-2\langle y(0)y(t)\rangle,
\qquad \omega_1^2=\omega_0^2-\frac{1}{4\tau^2}.
\end{aligned}
$$

<a id="theory-3.5.2-p15"></a>
Here $\omega_1$ is the damped angular frequency. The last line follows by squaring $x=y(t)-y(0)$ and using the same position variance at both times. Only the sine and cosine solution requires $\omega_0\tau>1/2$, which both pressures satisfy. At long lags the MSD settles at $2k_\mathrm{B}T/(m\omega_0^2)$, about 990 nm² at 99.8 kPa and 930 nm² at 2.75 kPa.

<a id="theory-3.5.2-p16"></a>
From the velocity memory of the same bead, the authors fitted $\tau=48.5$ µs and $\omega_0/(2\pi)=3064$ Hz at 99.8 kPa, and 147.3 µs and 3168 Hz at 2.75 kPa [[6]](#li2010 "Li et al. (2010) · p. 1675 · Fitted response times and trap frequencies."). The system was at 297 K [[6]](#li2010 "Li et al. (2010) · p. 1674 · System temperature."). We use these fits with the calculated rms thermal speed $\sqrt{k_\mathrm{B}T/m}$ of 0.429 mm s⁻¹ [[4]](#lr "Li & Raizen (2012 preprint) · p. 6 · Calculated thermal speed of the bead.") in both the trapped and the free expressions.

</details>

<a id="theory-3.5.2-p17"></a>
The four points read from the graph lie within about 3% of the trapped curve. This comparison checks the shape of the curve. The 3% describes the four differences and gives no uncertainty estimate. Because the displacement scale was fitted to the same curve, the absolute size of the MSD is not an independent test. The free column is a calculation, since no free bead was measured. The experiment used a different bead at 297 K and leaves our 1 and 10 µm spheres untested.

<a id="theory-3.5.3"></a>
## 3.5.3 Diffusion and collision rates

<a id="theory-3.5.3-p1"></a>
A trap turns a particle back. Contact can remove a pair altogether. Let two free spheres approach each other. Could they cross the last diameter before either forgets its velocity?

<a id="theory-3.5.3-p2"></a>
Take two identical spheres that move independently. Their common settling motion cancels when we track their separation. They touch when their centers are $R=D$ apart. Their random displacements are uncorrelated, so the mean squares add and the separation spreads with diffusivity $\kappa_1+\kappa_2$ [[1]](#sp "Seinfeld & Pandis (2016) · §13.3, pp. 545–546, Eqs. 13.35–13.38 · Relative diffusivity of independent particles."). Measure distance in units of $R$ in the diffusion equation and its natural unit of time is $R^2/(\kappa_1+\kappa_2)$. We use this as the diffusion time over $R$. In the diffusion model the rms change along one axis reaches $R$ in half that time, because the MSD carries a factor of two. Neither time predicts when a given pair first meets. Compare the diffusion time with the common response time $\tau$. Alongside the 1 µm pair, consider a pair of 10 nm spheres of the same density in the same air. For them we extrapolate the slip fit to $\mathrm{Kn}=13.2$. This is the [Knudsen number](drag-inertia-settling.md#theory-3.3.1-p1), the gas mean free path of 66 nm divided by the sphere’s radius of 5 nm.

| Pair of spheres | $\tau$ | $R^2/(\kappa_1+\kappa_2)$ | Diffusion time over $R$ ÷ $\tau$ |
| --- | ---: | ---: | ---: |
| 1 µm and 1 µm | 3.58 µs | 18.1 ms | 5,050 |
| 10 nm and 10 nm | 6.89 ns | 0.939 ns | 0.14 |

<a id="theory-3.5.3-p3"></a>
The 1 µm pair has thousands of response times to forget its velocity on this scale. For the 10 nm pair the diffusion estimate gives only one seventh of $\tau$, when paths are still nearly straight. Watching for a full second covers 150 million response times but leaves the last stretch just as short. Diffusion theory breaks down within roughly one velocity-memory distance of an absorbing surface [[1]](#sp "Seinfeld & Pandis (2016) · §13.3.1.2, p. 547 · Time and distance limits of the diffusion description near an absorbing particle.") [[2]](#fuks "Fuks (1958 translation) · §49, pp. 333–334 · Layer at an absorbing surface where diffusion theory fails."). That distance, the rms thermal speed along one axis times $\tau$, is 9.95 nm for the 1 µm sphere and 19.2 nm for the 10 nm sphere, about twice its diameter. The last column of the table makes the same comparison. Because $\kappa$ is the mean-square speed along one axis times $\tau$, the time ratio is $\tfrac12(R/\text{memory distance})^2$ for identical spheres. For the 1 µm pair, $R$ is 100.5 memory distances and the time ratio is 5,050. A time ratio of 50 would leave only ten memory distances across $R$, so the tolerances we found for a single particle’s lag do not carry over to contact.

<a id="theory-3.5.3-p4"></a>
A constant collision rate needs a second condition. Treat contact as a perfect sink, where every pair that touches is removed. Start with partners spread uniformly around one particle and hold their concentration far away constant. From here on, $t$ is the time since that uniform start. The flow toward contact begins high and settles to a steady value.

<a id="theory-3.5.3-p5"></a>
The continuum pair rate $K$, in m³ s⁻¹, is that steady flow of partners toward one particle divided by their concentration far away [[1]](#sp "Seinfeld & Pandis (2016) · §13.3, pp. 546–547, Eqs. 13.39–13.46 · Transient and steady diffusion to contact.").

<a id="theory-3.5.3-eq1"></a>
[Equation 3.5.3.1](#theory-3.5.3-eq1) · Continuum pair rate

$$
K=4\pi R(\kappa_1+\kappa_2)
\quad\text{for}\quad
\frac{R^2}{\kappa_1+\kappa_2}\gg\tau
\quad\text{and}\quad
t\gg\frac{R^2}{\pi(\kappa_1+\kappa_2)}.
$$

<details class="theory-proof">
<summary>Show full derivation · Diffusion to an absorbing contact</summary>

<a id="theory-3.5.3-p6"></a>
Place one sphere at the origin. Let $r$ be the distance from its center to a partner’s center, in m. Other sections use $r$ for particle radius. Let $n(r,t)$ be the number of partners per cubic metre of air at its actual temperature and pressure. It starts at the uniform value $n_\infty$ and absorption sets $n=0$ at $r=R$. The product $rn$ obeys the ordinary one-dimensional diffusion equation, whose solution uses the complementary error function erfc [[1]](#sp "Seinfeld & Pandis (2016) · §13.3, p. 546, Eqs. 13.39–13.42 · Partner concentration with erfc and the flow at contact.").

<a id="theory-3.5.3-eq2" tabindex="-1"></a>
[Equation 3.5.3.2](#theory-3.5.3-eq2) · Partners around one sphere

$$
\begin{aligned}
\frac{\partial (rn)}{\partial t} &= (\kappa_1+\kappa_2)\frac{\partial^2(rn)}{\partial r^2},\\
n(r,t) &= n_\infty\left[1-\frac{R}{r}\,\mathrm{erfc}\!\left(\frac{r-R}{2\sqrt{(\kappa_1+\kappa_2)t}}\right)\right].
\end{aligned}
$$

<a id="theory-3.5.3-p7"></a>
At $r=R$ erfc equals one and $n=0$. As $t$ approaches zero from above, erfc tends to zero for every $r>R$, giving $n_\infty$ there. The slope of erfc at zero is $-2/\sqrt\pi$, which gives the concentration gradient at contact. Multiply that gradient by the area $4\pi R^2$ and the relative diffusivity to get the inward flow. Divide by $n_\infty$ to compare it with $K$.

<a id="theory-3.5.3-eq3" tabindex="-1"></a>
[Equation 3.5.3.3](#theory-3.5.3-eq3) · Approach to the steady rate

$$
\begin{aligned}
\left.\frac{\partial n}{\partial r}\right|_{r=R}
&=n_\infty\left[\frac1R+\frac{1}{\sqrt{\pi(\kappa_1+\kappa_2)t}}\right],\\
\frac{4\pi R^2(\kappa_1+\kappa_2)}{n_\infty}\left.\frac{\partial n}{\partial r}\right|_{r=R}
&=4\pi R(\kappa_1+\kappa_2)\left[1+\frac{R}{\sqrt{\pi(\kappa_1+\kappa_2)t}}\right].
\end{aligned}
$$

<a id="theory-3.5.3-p8"></a>
The last term fades as $1/\sqrt t$ and leaves $K$. It becomes small only after the second time in [Equation 3.5.3.1](#theory-3.5.3-eq1). As $t$ approaches zero the expression grows without limit, because the model places a perfect sink in a uniform concentration all at once. Diffusion also fails to describe the motion itself at times comparable with $\tau$.

</details>

<a id="theory-3.5.3-p9"></a>
How long is long enough for a steady flow? Divide the calculated flow by $n_\infty$, the partner concentration far away. The result exceeds $K$ by the fraction $R/\sqrt{\pi(\kappa_1+\kappa_2)t}$, which fades only as $1/\sqrt t$. For the 1 µm pair, $K=6.95\times10^{-16}$ m³ s⁻¹. One second after the uniform start the excess is still 7.6%, and it takes 57.5 s to fall to 1%. The gold-ringed 10 µm sphere shows why the two conditions need separate checks. For a pair of them the diffusion time over $R$ is 66,400 $\tau$, which easily passes the memory test. After the same second the flow divided by $n_\infty$ is still 3.6 times $K$.

<a id="theory-3.5.3-p10"></a>
For the 10 nm pair the formula returns $1.34\times10^{-14}$ m³ s⁻¹, which is 6.8 times the most that thermal motion can supply in our model. To find that limit, suppose partners fill the space uniformly with thermal, or Maxwellian, velocities and no force steers them toward contact. For independent partners the variance of each relative velocity component is $2k_\mathrm{B}T/m$. Count every inward crossing per second, even by partners that an earlier contact would have removed. Divided by concentration, this rate is $\pi R^2$ times the mean relative speed $\sqrt{16k_\mathrm{B}T/(\pi m)}$ [[2]](#fuks "Fuks (1958 translation) · §49, p. 335, Eqs. 49.16–49.17 · Thermal flow through a surface and the mean relative speed of equal particles.") [[1]](#sp "Seinfeld & Pandis (2016) · §13.3, p. 548, Eq. 13.51 · Free-molecule pair rate."). Removing pairs at first contact can only reduce the number of crossings. The mean relative speed is 6.27 m s⁻¹, so the limit is $1.97\times10^{-15}$ m³ s⁻¹. The slip correction inside $\kappa$ does not remove the excess. It adjusts the drag on each particle and leaves the last stretch before contact untreated.

<a id="theory-3.5.3-p11"></a>
The page on [Brownian coagulation](../dynamics/brownian-coagulation.md#two-relative-motion-quantities) joins the straight and diffusive parts of the approach and explains how to count pairs. Its $d$, $D$ and $D_{ij}$ are our $D$, $\kappa$ and $\kappa_1+\kappa_2$. Our $K$ is the continuum limit of its $K_{ij}$, before counting distinct pairs. That page uses the mean three-dimensional speed times $\tau$ for the particle jump length, a factor of $\sqrt{8/\pi}$ longer than our one-axis estimate. For the geometry of that jump, see the [single-particle collection distance](../dynamics/brownian-coagulation.md#the-single-particle-collection-distance). Both calculations leave out charge, attraction between surfaces and the air squeezed from between approaching spheres.

> The mobility that sets steady drift also sets the late spread. After one second a free 1 µm sphere has an rms spread of 7.44 µm along one axis and a 10 µm sphere 2.20 µm. Estimate the one-axis MSD as $2\kappa t$ when the lag is much longer than the response time and nothing confines the particle. Before turning that diffusivity into a collision rate, check that the velocity-memory distance is much shorter than the contact distance and that the flow toward contact has become steady.

<a id="theory-3.5.3-p12"></a>
So far our model spheres have been neutral, and the two sizes spread at different rates. Could different charges make them drift at the same speed in one electric field? [Section 3.6](electrical-mobility.md#theory-3.6) takes up charge and electrical mobility.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §9.5, pp. 377–379, Eqs. 9.52–9.53, 9.59–9.60 and 9.66, and §13.3, pp. 545–548, Eqs. 13.35–13.46 and 13.51. Return to [thermal speed](#theory-3.5.1-p2), [the equation of motion](#theory-3.5.1-p5), [relative diffusivity](#theory-3.5.3-p2), [the limit near contact](#theory-3.5.3-p3), [the pair rate](#theory-3.5.3-p5), [the concentration around one sphere](#theory-3.5.3-p6) or [the crossing rate](#theory-3.5.3-p10).

<a id="fuks"></a>
[2] N. A. Fuks (1958). *The Mechanics of Aerosols*. Translated by E. Lachowicz from the 1955 original, CWL Special Publication 4-U. [DTIC AD0227876](https://archive.org/download/DTIC_AD0227876/DTIC_AD0227876.pdf). §35, pp. 201–205, Eqs. 35.2, 35.5–35.7 and 35.8–35.10, and §49, pp. 333–335, Eqs. 49.16–49.17. Return to [diffusivity](#theory-3.5.1-p3), [the settling balance](#theory-3.5.1-p8), [MSD at any lag](#theory-3.5.2-p1), [the limit near contact](#theory-3.5.3-p3) or [the thermal crossing limit](#theory-3.5.3-p10).

<a id="fs"></a>
[3] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice-Hall. ISBN 0133325377. [Caltech record](https://authors.library.caltech.edu/records/ct9b4-4jj24). §5.4, pp. 311–312, Eqs. 5.67 and 5.70–5.71. Return to [diffusivity](#theory-3.5.1-p3).

<a id="lr"></a>
[4] Tongcang Li and Mark G. Raizen (2012). *Brownian motion at short time scales*. Preprint. [arXiv:1211.1458v1](https://arxiv.org/abs/1211.1458v1). P. 3, Eqs. 5–6 and 10–12, p. 5, Fig. 4, and p. 6. Return to [MSD at any lag](#theory-3.5.2-p1), [the bead comparison](#theory-3.5.2-p12), [the trap model](#theory-3.5.2-p14) or [the calculation inputs](#theory-3.5.2-p16).

<a id="feynman"></a>
[5] Richard P. Feynman, Robert B. Leighton and Matthew Sands. *The Feynman Lectures on Physics*, Vol. I, New Millennium online edition. [§41–4](https://www.feynmanlectures.caltech.edu/I_41.html#Ch41-S4), Eqs. 41.17–41.18 and 41.21. Return to [steps and dimensions](#theory-3.5.2-p8).

<a id="li2010"></a>
[6] Tongcang Li, Simon Kheifets, David Medellin and Mark G. Raizen (2010). *Measurement of the instantaneous velocity of a Brownian particle*. Science 328, 1673–1675. [DOI 10.1126/science.1189403](https://doi.org/10.1126/science.1189403). Pp. 1674–1675 and Fig. 3. Return to [the bead comparison and calibration](#theory-3.5.2-p12) or [the fitted values and temperature](#theory-3.5.2-p16).
