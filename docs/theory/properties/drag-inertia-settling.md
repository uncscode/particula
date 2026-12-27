---
theorySection: true
theorySymbols:
  D: diameter@theory-3.3.1-p1
  λ: local-mean-free-path@theory-3.3.1-p1
  C: local-slip-correction@theory-3.3.1-p2
  B: local-mechanical-mobility@theory-3.3.1-p3
  μ: local-air-viscosity@theory-3.3.1-p9
  π: local-circle-constant@theory-3.3.1-p3
  m: local-particle-mass@theory-3.3.2-p1
  v: local-particle-velocity@theory-3.3.2-p1
  u: local-air-velocity@theory-3.3.2-p1
  w: local-relative-velocity@theory-3.3.2-p1
  t: local-elapsed-time@theory-3.3.2-p2
  τ: local-relaxation-time@theory-3.3.2-p2
  ρ: local-density@theory-3.3.1-p9
  p: local-particle-subscript@theory-3.3.1-p9
  a: local-air-subscript@theory-3.3.1-p9
  s: local-settling-subscript@theory-3.3.3-p2
  g: local-gravitational-acceleration@theory-3.3.1-p9
  F: local-net-non-drag-force@theory-3.3.3-p1
description: Calculate how quickly a sphere catches up with moving air, how fast it settles through that air, and why the same updraft can lift one sphere while another falls. See when other forces make particles drift.
---

# 3.3 Drag, inertia and settling

<a id="theory-3.3"></a>
<a id="theory-3.3-fig1"></a>
![Calculated mean motion relative to the ground. In the same 1 mm/s updraft, a 1 µm sphere rises while a gold-ringed 10 µm sphere of equal density descends.](../../images/drag-settling/toc.svg)

<a id="theory-3.3-p1"></a>
When does a particle follow the air? Two dry spheres, 1 and 10 µm across, are settling steadily through air rising at 1 mm s⁻¹. Both move downward through the air, yet only the larger one falls relative to the ground. Now the air suddenly starts moving sideways at 10 mm s⁻¹ and holds that speed. Drag opposes motion through the air in proportion to the relative speed. Call a sphere caught up when at most 5% of the initial sideways speed gap remains. At 0.1 ms our model predicts that the small sphere has already passed, while the large one retains 73% of its gap. By 2 ms both pass. Drag closes the sideways gap. Gravity keeps a vertical one open.

## Knowledge graph

<a id="theory-3.3-fig2"></a>
![Model of mean motion with drag proportional to relative speed and constant airflow after the step. Size sets mass as the cube of diameter, 1,000 to 1 between the two spheres, and raises drag at equal lag. Drag shrinks a sideways velocity lag and mass prolongs it. At 0.1 ms after a 10 mm/s sideways step in air speed, the 1 µm sphere has caught up with the air and the gold-ringed 10 µm sphere keeps 73% of its sideways lag. At 2 ms it keeps 0.2%. Gravity drives steady settling and drag limits it. For each sphere, one response time links lag and settling. Through the air the spheres settle at 0.035 and 3.06 mm/s. Relative to the ground, in a 1 mm/s updraft, the small one rises at 0.965 mm/s and the ringed one falls at 2.06 mm/s.](../../images/drag-settling/graph.svg)

<a id="theory-3.3-p2"></a>
Follow the gold ring around the 10 µm sphere from [Section 3.2](modes-moments.md#theory-3.2.4-p5). It has 1,000 times the mass of its small neighbor. For the same speed gap between sphere and air, drag grows much less than mass, so the larger sphere takes longer to catch up. As the air overtakes the ringed sphere, drag pulls it sideways with the flow. As the sphere settles through the air, drag also pushes it up and balances net weight, the weight left after buoyancy. How strongly does air resist each sphere?

<a id="theory-3.3.1"></a>
## 3.3.1 How smooth does the air look to a small sphere?

<a id="theory-3.3.1-p1"></a>
Air resists a sphere through molecular collisions. The mean free path $\lambda$ is the average distance a gas molecule travels between collisions with other molecules. Compare it with the sphere’s radius. For a sphere of [physical diameter](size-distributions.md#theory-3.1.1-p2) $D$, the ratio is the Knudsen number $\mathrm{Kn}=2\lambda/D$ [[1]](#sp "Seinfeld & Pandis (2016) · §9.1, p. 362, Eq. 9.1 · Knudsen number from mean free path and particle size."). We prescribe $\lambda=66$ nm, near the value [calculated at 298 K and one atmosphere](air-transport.md#check-the-pressure-and-length-scales). Then $\mathrm{Kn}=0.132$ at 1 µm and 0.0132 at 10 µm. To change atmospheres, [keep the radius convention and use the local gas properties](../planetary/suspension.md#theory-21.1.2-p1).

<a id="theory-3.3.1-p2"></a>
As $\mathrm{Kn}$ approaches zero, the air acts as a continuous fluid that sticks to the surface. At larger values the gas slips past, and the drag falls below the continuum prediction. Divide the no-slip drag by the slip correction $C$, often called the Cunningham correction, to get the drag at the same relative speed. We use the fit that Davies recommended in 1945 [[2]](#davies "Davies (1945) · Abstract · Recommended slip correction and its coefficients."). Written with $\mathrm{Kn}=2\lambda/D$, its coefficients are 1.257, 0.400 and 1.10 [[3]](#fs "Flagan & Seinfeld (1988) · §5.2.2, pp. 295–296, Eqs. 5.12–5.13 · Slip correction and selected coefficients.").

<a id="theory-3.3.1-p9"></a>
Treat the spheres as rigid, well separated and far from walls. Both have density $\rho_p=1000$ kg m⁻³. The air has density $\rho_a=1.20$ kg m⁻³ and dynamic viscosity $\mu=1.81\times10^{-5}$ Pa s. Gravitational acceleration is $g=9.80665$ m s⁻². These prescribed values predict mean motion, without random thermal motion. We assume the flow around each sphere adjusts immediately to its current relative velocity.

<a id="theory-3.3.1-p3"></a>
For slow flow of a continuous fluid around such a sphere, Stokes’ no-slip drag has magnitude $3\pi\mu D$ times the relative speed. Here $D$ is in metres and $\pi$ is the circle constant. Slip divides this drag by $C$ [[1]](#sp "Seinfeld & Pandis (2016) · p. 372, Eqs. 9.33–9.34 · Stokes drag divided by the slip correction."). Mechanical mobility $B$ is the relative speed divided by the magnitude of the corrected drag, in m s⁻¹ N⁻¹.

<a id="theory-3.3.1-eq1"></a>
[Equation 3.3.1.1](#theory-3.3.1-eq1) · Slip correction and mechanical mobility

$$
\begin{aligned}
C &= 1+\mathrm{Kn}\left[1.257+0.400\exp(-1.10/\mathrm{Kn})\right],\\
B &= \frac{C}{3\pi\mu D}.
\end{aligned}
$$

<a id="theory-3.3.1-p4"></a>
Slip raises mobility above its no-slip value by 16.6% at 1 µm and by 1.66% at 10 µm. This mobility is a speed per force. [Electrical mobility](electrical-mobility.md#theory-3.6.3-p2), a speed per electric field, also depends on charge.

<details class="theory-proof">
<summary>Show full derivation · Check both ends of the slip correction</summary>

<a id="theory-3.3.1-p5"></a>
The corrected drag is $3\pi\mu D/C$ times the relative speed. Dividing the speed by this force gives $B$. For large spheres $\mathrm{Kn}\to0$, the exponential vanishes and $C\to1$. For $\mathrm{Kn}\to\infty$ the exponential tends to one, so

<a id="theory-3.3.1-eq2" tabindex="-1"></a>
[Equation 3.3.1.2](#theory-3.3.1-eq2) · Limits of the fitted mobility

$$
\begin{aligned}
B &\to \frac{1}{3\pi\mu D} && \text{as }\mathrm{Kn}\to0,\\
B &\sim \frac{1.657\,\mathrm{Kn}}{3\pi\mu D}
=\frac{1.657\times2\lambda}{3\pi\mu D^2} && \text{as }\mathrm{Kn}\to\infty.
\end{aligned}
$$

<a id="theory-3.3.1-p6"></a>
In the first limit mobility varies as $1/D$ and does not depend on the mean free path. In the second it varies as $\lambda/D^2$. These are limits of a fitted curve. They do not extend the drag law to a vacuum or to high speeds.

</details>

### Does the correction survive a change in pressure?

<a id="theory-3.3.1-p7"></a>
Lower the pressure at fixed temperature and the mean free path grows while viscosity barely changes. Kim and coauthors used this to test the slip correction, which they inferred from the electrical mobility of polystyrene latex spheres 100.7 nm across [[4]](#kim "Kim et al. (2005) · p. 42, Table 7a, first row and first 13.87 kPa row · Knudsen number and slip correction at 98.80 and 13.87 kPa."). The rows below differ by 2 K, and each calculation uses its row’s own conditions. Kim’s fit has the Davies form with coefficients 1.165, 0.483 and 0.997 [[4]](#kim "Kim et al. (2005) · p. 48, Eq. 34 · Pooled fit to the slip measurements.").

<a id="theory-3.3.1-p10"></a>
Both calculations infer the mean free path from viscosity, temperature and pressure, but their conventions differ. Kim’s printed $\mathrm{Kn}$ values of 1.367 and 9.822 imply paths of 68.8 and 494.5 nm. Particula gives 67.4 and 484 nm, or $\mathrm{Kn}=1.339$ and 9.619, and uses the Davies fit in [Equation 3.3.1.1](#theory-3.3.1-eq1). Percentages give calculated minus measured $C$, divided by measured $C$.

| Pressure (kPa) | Temperature (K) | Measured $C$ | Kim fit | Particula |
| ---: | ---: | ---: | ---: | ---: |
| 98.80 | 295.5 | 2.897 | 2.911 (+0.5%) | 2.918 (+0.7%) |
| 13.87 | 297.5 | 16.672 | 16.729 (+0.3%) | 16.523 (−0.9%) |

<a id="theory-3.3.1-p8"></a>
Both calculations fall within the reported expanded uncertainty of about 2% for these spheres [[4]](#kim "Kim et al. (2005) · Abstract, p. 31 · Expanded uncertainty of the slip correction at 95% confidence."). These rows helped set the Kim fit, so its agreement is a consistency check. The Davies coefficients predate the data. Keep each fit with its own mean free path. Putting Kim’s $\mathrm{Kn}$ into the Davies fit changes the difference from +0.7% to +2.3% at 98.80 kPa and from −0.9% to +1.1% at 13.87 kPa. The experiment tests slip, not the settling speeds calculated below.

<a id="theory-3.3.2"></a>
## 3.3.2 How long does a sphere lag behind the air?

<a id="theory-3.3.2-p1"></a>
Return to the 1 and 10 µm spheres in the original air, with its 66 nm mean free path. Mobility tells us how hard the air pulls for a given lag. The response also depends on the sphere’s mass $m$ in kilograms. For a uniform sphere this is $\rho_p\pi D^3/6$, as in [Section 3.2](modes-moments.md#theory-3.2.3-p1). Choose one fixed direction and measure velocity components along it from the ground, in m s⁻¹. Let $v$ be the sphere’s component. Let $u$ be the component the air would have at the sphere’s position without it. Section 3.2 used $u$ for the logarithm of size. Here it is an air velocity. Drag acts on the relative component $w=v-u$ and always opposes it. Take the direction of the sideways step as positive. Just after the step the sphere still has no sideways velocity, so $w=-0.010$ m s⁻¹, or −10 mm s⁻¹.

<a id="theory-3.3.2-p2"></a>
After the step the sideways air velocity is constant and no other sideways force acts, so drag shrinks as the gap closes. Let $w_0$ be the nonzero gap just after the step, in m s⁻¹, and $t$ the time since then, in s. The gap decays exponentially with relaxation time $\tau$, also called the response time [[3]](#fs "Flagan & Seinfeld (1988) · §5.3, pp. 297–299, Eqs. 5.15–5.25 · Relaxation time and approach to the air velocity."). In $\tau=mB$, one power of $D$ in the mobility cancels one of the three in the mass.

<a id="theory-3.3.2-eq1"></a>
[Equation 3.3.2.1](#theory-3.3.2-eq1) · Decay of a velocity gap

$$
\begin{aligned}
w(t) &= w_0\exp(-t/\tau),\\
\tau &= mB=\frac{\rho_p\pi D^3}{6}\,\frac{C}{3\pi\mu D}
=\frac{\rho_pD^2C}{18\mu}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · From drag to an exponential</summary>

<a id="theory-3.3.2-p3"></a>
Drag is $-w/B$. Because $u$ is constant after the step, $dv/dt=dw/dt$. For $w_0\ne0$, Newton’s second law becomes

<a id="theory-3.3.2-eq2" tabindex="-1"></a>
[Equation 3.3.2.2](#theory-3.3.2-eq2)

$$
\begin{aligned}
m\frac{dw}{dt} &= -\frac{w}{B},\\
\frac{dw}{w} &= -\frac{dt}{mB},\\
\ln\frac{w(t)}{w_0} &= -\frac{t}{mB}.
\end{aligned}
$$

<a id="theory-3.3.2-p4"></a>
Exponentiate to recover [Equation 3.3.2.1](#theory-3.3.2-eq1). The product $mB$ has units of kg × m s⁻¹ N⁻¹, which reduce to seconds. After one $\tau$ a fraction $1/e$, about 37%, remains. If $w_0=0$ the gap stays zero and no remaining percentage is defined. Integrating $w$ over all time gives the sphere’s final displacement relative to the air, $w_0\tau$. With $w_0=-10$ mm s⁻¹ this is −3.1 µm for the 10 µm sphere. The minus sign means that it ends up behind the air, by less than a third of its own diameter.

</details>

<a id="theory-3.3.2-p5"></a>
The factor $D^2$ in $\tau$ makes the larger sphere respond far more slowly. Without slip the ratio of times would be 100. Slip lengthens the small sphere’s response time by a larger fraction, so the ratio drops to 87. The gap first reaches 5% after $\tau\ln20$, about three relaxation times.

| Diameter (µm) | $\tau$ (µs) | Model gap at 0.1 ms | Model gap at 2 ms | Gap first reaches 5% |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.58 | negligible | negligible | 10.7 µs |
| 10 | 312 | 72.6% | 0.16% | 0.93 ms |

<a id="theory-3.3.2-p6"></a>
These are predictions for the mean motion. The 0.16% is a model prediction, not a measurement. The size of the step drops out of the percentages as long as drag stays proportional to $w$. Particula gives the same values from the prescribed inputs. Its functions take radius, so halve each diameter. The function `get_cunningham_slip_correction` returns $C$, and `get_aerodynamic_mobility` returns the mechanical mobility $B$.

```python
import numpy as np
from particula import particles

particle_diameter = np.array([1e-6, 10e-6])  # m
particle_radius = particle_diameter / 2  # m
particle_density = 1000.0  # kg/m^3
air_density = 1.20  # kg/m^3
air_dynamic_viscosity = 1.81e-5  # Pa s
air_mean_free_path = 66e-9  # m
gravitational_acceleration = 9.80665  # m/s^2

knudsen_number = particles.get_knudsen_number(
    air_mean_free_path, particle_radius
)
slip_correction = particles.get_cunningham_slip_correction(knudsen_number)
mechanical_mobility = particles.get_aerodynamic_mobility(
    particle_radius, slip_correction, air_dynamic_viscosity
)  # m/s per N
particle_mass = particle_density * np.pi * particle_diameter**3 / 6  # kg
response_time = particle_mass * mechanical_mobility  # s

elapsed_time = np.array([0.1e-3, 2e-3])  # s
remaining_fraction = np.exp(-elapsed_time[:, np.newaxis] / response_time)

print("slip correction:", np.round(slip_correction, 4))
print("response time (microseconds):", np.round(response_time * 1e6, 2))
for time, fractions in zip(elapsed_time, remaining_fraction, strict=True):
    print(f"gap left after {time * 1e3:.1f} ms (%):", np.round(fractions * 100, 2))
print("time to 5% (microseconds):", np.round(response_time * np.log(20) * 1e6, 1))
```

<a id="theory-3.3.2-p7"></a>
The code prints `0.` for the small sphere, listed as negligible in the table, because the model’s remaining lag falls below the rounding precision. We multiply mass by mobility because `get_particle_inertia_time` leaves out slip. On its own it would give the small sphere a relaxation time 14% shorter than the slip-corrected value.

### When does the exponential fail?

<a id="theory-3.3.2-p8"></a>
Drag stays proportional to speed when the particle Reynolds number $\mathrm{Re}=\rho_aD|v-u|/\mu$ is small. A common working limit is 0.1 [[1]](#sp "Seinfeld & Pandis (2016) · p. 373, Eqs. 9.36–9.37 · Linear drag for Re below 0.1 and quasi-steady assumption."). Here $|v-u|$ means the total relative speed in all directions, not one component. For the large sphere the 10 mm s⁻¹ sideways gap alone gives 0.0066. Settling at right angles, calculated in the next section, raises the total to 10.5 mm s⁻¹ and keeps $\mathrm{Re}$ below 0.007. A 10 m s⁻¹ step would give 6.6 and needs a different drag law.

<a id="theory-3.3.2-p10"></a>
The simple decay also assumes that the air velocity at the moving sphere stays constant after the step. Even a steady flow can fail this test if it varies from place to place. If the sideways air velocity at the moving sphere keeps changing, the gap obeys $dw/dt=-w/\tau-du/dt$. In steadily accelerating air it approaches $-\tau\,du/dt$ instead of zero. Only air that changes little over several $\tau$ can be treated as constant.

<a id="theory-3.3.2-p9"></a>
Finally, the model assumes that the flow around the sphere adjusts at once. It omits the air accelerated along with the sphere and the memory of earlier motion [[1]](#sp "Seinfeld & Pandis (2016) · §9.6, p. 385, Eq. 9.90 · Pressure gradient, added mass and history terms neglected for particles in air."). For a sphere much denser than air these effects are usually small, but they can outlast the exponential. Random thermal motion also continues after the mean gap has closed.

<a id="theory-3.3.3"></a>
## 3.3.3 If both spheres sink, why does one go up?

<a id="theory-3.3.3-p1"></a>
The sideways gap closed because drag was the only sideways force. Drag proportional to velocity lets us treat the vertical motion separately. Now let $v$, $u$ and $w=v-u$ be vertical components, with downward positive. Let $F$ be the signed sum of all vertical forces except drag, in N. With $B$, $F$ and the air velocity along the path all constant, the sphere approaches the relative velocity at which drag equals $-F$. That velocity is $BF$.

<a id="theory-3.3.3-p2"></a>
For our spheres $F$ is net weight, or weight minus buoyancy. It equals $(\rho_p-\rho_a)g$ times the sphere’s volume and is positive, or downward, for a sphere denser than air. Multiplying it by mobility gives the settling velocity $w_s$ through the air. Flagan and Seinfeld give this result for dense spheres without buoyancy [[3]](#fs "Flagan & Seinfeld (1988) · §5.3.1, p. 299, Eq. 5.30 · Terminal settling velocity for a dense sphere, buoyancy omitted."). We retain buoyancy here.

<a id="theory-3.3.3-eq1"></a>
[Equation 3.3.3.1](#theory-3.3.3-eq1) · Settling through air and motion relative to the ground

$$
\begin{aligned}
w_s &= B(\rho_p-\rho_a)\frac{\pi D^3}{6}g
=\tau g\left(1-\frac{\rho_a}{\rho_p}\right),\\
v &= u+w_s .
\end{aligned}
$$

<a id="theory-3.3.3-p3"></a>
Buoyancy trims only 0.12% here. If the densities were equal, $w_s$ would be zero. The second line gives the steady velocity relative to the ground. Our spheres were already settling before the sideways step, so their vertical relative velocity stays at $w_s$. After a vertical disturbance, use $v(t)=u+w(t)$. If the air velocity stays constant along the path, the difference $w(t)-w_s$ decays exponentially with time constant $\tau$ ([Equation 3.3.3.2](#theory-3.3.3-eq2)). Once $|w(t)-w_s|<|u+w_s|$, the steady velocity gives the correct direction relative to the ground. Near hover, the updraft almost cancels settling, so this can take many response times. At exact balance, $u+w_s=0$ and the ground velocity is just the decaying difference $w(t)-w_s$. For our 1 mm s⁻¹ updraft, $u=-1$ mm s⁻¹.

| Diameter (µm) | Through the air, $w_s$ (mm s⁻¹) | Relative to the ground, $v$ (mm s⁻¹) | Seen from the ground |
| ---: | ---: | ---: | --- |
| 1 | 0.0351 | −0.965 | rises |
| 10 | 3.06 | +2.06 | falls |

<a id="theory-3.3.3-p4"></a>
Both spheres sink through the air. The updraft outruns the small one and carries it up. Seeing a particle rise therefore does not show that it has stopped settling. Now set the vertical tolerance to 5% of the updraft speed. The small sphere settles through the air at 3.5% of that speed and passes. The large sphere settles at three times that speed, and waiting longer will not help.

<details class="theory-proof">
<summary>Show full derivation · A gap that decays to a constant drift</summary>

<a id="theory-3.3.3-p5"></a>
Hold $F$, $B$ and the air velocity along the sphere’s path constant in the equation of motion. The combination $w-BF$ then decays exactly as $w$ did before.

<a id="theory-3.3.3-eq2" tabindex="-1"></a>
[Equation 3.3.3.2](#theory-3.3.3-eq2)

$$
\begin{aligned}
m\frac{dw}{dt} &= F-\frac{w}{B},\\
\tau\frac{d}{dt}(w-BF) &= -(w-BF),\\
w(t) &= BF+(w_0-BF)\exp(-t/\tau).
\end{aligned}
$$

<a id="theory-3.3.3-p6"></a>
At $t=0$ this returns $w_0$, now the vertical relative velocity at the start. For $t\gg\tau$ it tends to $BF$, whatever the starting velocity. Our spheres start with $w_0=BF$, so the exponential term is zero and nothing changes vertically. If the air along the path instead accelerates steadily, the limit is $BF-\tau\,du/dt$. A downward acceleration of 1 m s⁻² would cut the 10 µm drift from 3.06 to 2.74 mm s⁻¹. With constant air velocity, setting $F=0$ recovers [Equation 3.3.2.1](#theory-3.3.2-eq1). For gravity with buoyancy, $F=(\rho_p-\rho_a)(\pi D^3/6)g$. Since $m=\rho_p\pi D^3/6$, this is $mg(1-\rho_a/\rho_p)$, and $mB=\tau$ gives the second form of $w_s$. Written out,

<a id="theory-3.3.3-eq3" tabindex="-1"></a>
[Equation 3.3.3.3](#theory-3.3.3-eq3)

$$
w_s=\frac{(\rho_p-\rho_a)gD^2C}{18\mu}.
$$

<a id="theory-3.3.3-p7"></a>
As a check, put in the 10 µm sphere with $C=1.0166$. The numerator is $998.8\times9.80665\times10^{-10}\times1.0166=9.957\times10^{-7}$ and the denominator is $3.258\times10^{-4}$, both in SI units. The ratio is $3.056\times10^{-3}$ m s⁻¹.

</details>

<a id="theory-3.3.3-p8"></a>
At fixed densities and gravity, [Equation 3.3.3.1](#theory-3.3.3-eq1) makes settling speed proportional to relaxation time. Here $w_s/\tau=g(1-\rho_a/\rho_p)=9.795$ m s⁻², so one curve serves both vertical scales. The left scale gives speed through the air. Read the updraft against it. Where does the sphere hover above the ground?

<a id="theory-3.3.3-fig1"></a>
![Model curve for spheres of 1,000 kg/m³. Settling speed through the air and relaxation time rise together with diameter on logarithmic axes. The curve passes 0.0351 mm/s and 3.58 µs at 1 µm, and 3.06 mm/s and 312 µs at 10 µm. It meets the 1 mm/s updraft, read on the left axis, at 5.68 µm and 102 µs. Smaller spheres rise relative to the ground and larger ones fall. A gold ring marks the 10 µm sphere.](../../images/drag-settling/response.svg)

**Figure 3.3.3.1.** Calculated settling speed through the air (left) and relaxation time (right) against physical diameter, for dry spheres of 1,000 kg m⁻³ in the prescribed air. The dashed line marks a 1 mm s⁻¹ updraft on the left axis. The steady hover diameter is about 5.68 µm, with $\tau=102$ µs. The strip above the plot shows which diameters rise or fall relative to the ground in this updraft. Now consider a second curve for 2,650 kg m⁻³, omitted from the plot. Greater net weight at the same mobility raises that curve, which would cross the updraft at 3.46 µm. The plotted curve is a model and contains no settling measurements.

<a id="theory-3.3.3-p9"></a>
Continue the calculation in Particula. Pass the air density, since the default of zero omits buoyancy. The function returns the signed velocity $w_s$, positive downward.

```python
# Continue from the first block. Positive is downward.
settling_velocity = particles.get_particle_settling_velocity(
    particle_radius=particle_radius,
    particle_density=particle_density,
    slip_correction_factor=slip_correction,
    dynamic_viscosity=air_dynamic_viscosity,
    gravitational_acceleration=gravitational_acceleration,
    fluid_density=air_density,  # include buoyancy, which the default omits
)
air_velocity = -1e-3  # m/s, an updraft
ground_velocity = air_velocity + settling_velocity

print("settling through air (mm/s):", np.round(settling_velocity * 1e3, 4))
print("motion relative to the ground (mm/s):", np.round(ground_velocity * 1e3, 4))
```

### What changes at low pressure or large size?

<a id="theory-3.3.3-p10"></a>
Cut the original pressure to one tenth at the same temperature. The mean free path grows from 66 to 660 nm, the air density falls tenfold and we hold viscosity fixed. The small sphere settles 2.48 times as fast and the large one only 1.15 times. Their relaxation times grow by nearly the same factors, with a 0.11% difference because the thinner air also provides less buoyancy. Neither of these two changes direction in the updraft. A sphere between them can. The hover diameter falls from 5.68 to 4.99 µm, so a 5.2 µm sphere that rose at the original pressure now falls.

<a id="theory-3.3.3-p11"></a>
We cannot follow this trend to zero pressure. At high $\mathrm{Kn}$ the fitted $C$ grows in proportion to $\lambda$. Both $C$ and $\tau$ then vary as the inverse of pressure, so a falling sphere needs ever more time and distance to reach $w_s$. With no gas there is [no drag and no terminal speed](../airless/regolith-and-ballistic-motion.md#theory-24.1.2-p21). At the other extreme, the formula reaches $\mathrm{Re}=0.1$ at 37 µm in our air. Beyond that size, linear drag increasingly overestimates the settling speed.

<a id="theory-3.3.4"></a>
## 3.3.4 Can a particle drift without gravity?

<a id="theory-3.3.4-p1"></a>
Nothing in the force balance singles out gravity. Return to the original air, with its 66 nm mean free path, moving at constant velocity. Impose a steady sideways force of 1 fN, or $10^{-15}$ N, on each sphere. After several relaxation times, the mean drift through the air approaches $BF$ in the direction of the force. Here $F$ is the sideways force, and the drift speed is 6.83 µm s⁻¹ at 1 µm and 0.596 µm s⁻¹ at 10 µm. Gradients in temperature or vapor also push particles, because molecules arriving from different sides deliver different momentum. That push depends on $\mathrm{Kn}$, the gas and the surface, so sources often report a drift velocity directly. Check which gas velocity it is measured from.

<a id="theory-3.3.4-p2"></a>
**Temperature gradients.** With a positive thermophoretic coefficient, the case considered here, a particle drifts toward the cooler gas. When $\mathrm{Kn}$ is large, molecules from the warm side strike harder. When it is small, gas creeps along the surface toward the warm side and the particle is pushed the other way. In that regime the drift also depends on how well the particle conducts heat relative to the gas [[3]](#fs "Flagan & Seinfeld (1988) · §5.4.3, pp. 313–314, Eqs. 5.78–5.79 · Thermophoretic drift, force and the two regimes."). Knowing $B$ alone does not supply the speed. This drift is relative to the gas, so a current toward the warm side can still carry the particle there.

<a id="theory-3.3.4-p3"></a>
**Vapor gradients.** Now take a separate case with particles much smaller than the mean free path, in a binary mixture of water vapor and dry air at uniform temperature and pressure. Above evaporating water, vapor diffuses outward and dry air diffuses inward. Take the net dry-air flux through the surface to be zero. Outward gas motion must then offset the inward diffusion of dry air. Measure this Stefan flow of the gas itself from the water surface with the molar-average velocity, which weights molecules equally [[3]](#fs "Flagan & Seinfeld (1988) · Ch. 1, Appendix B, pp. 30–31, Eqs. B.4 and B.11 · Binary diffusion and a stagnant carrier."). It carries particles outward.

<a id="theory-3.3.4-p7"></a>
A second effect, diffusiophoresis, moves the particle relative to that flow. Fuks treats particles much smaller than the mean free path, so $\mathrm{Kn}\gg1$. For them the relative drift follows the diffusion of the heavier molecules, provided both gases interact with the surface in similar ways [[5]](#fuks "Fuks (1968 translation) · pp. 19–21, Eqs. 2.12–2.14 · Small-particle limit, Stefan flow and drift in the frame of zero net molecular flux."). Dry air is heavier than water vapor. Relative to the Stefan flow, the particle therefore drifts back toward the water.

| Contribution | Evaporating water | Condensing water |
| --- | --- | --- |
| Stefan flow of the gas | away from the surface | toward the surface |
| Drift relative to that flow | toward the surface | away from the surface |

<a id="theory-3.3.4-p4"></a>
Above evaporating water, the particle still moves outward, just more slowly than the gas. Flagan and Seinfeld give one migration velocity that already includes the gas motion. It contains a composition factor of 0.80 to 0.88 for water vapor in air at vapor mole fractions between 0.1 and 0.5 [[3]](#fs "Flagan & Seinfeld (1988) · §5.4.3, pp. 314–315, Eqs. 5.80–5.81 · Combined migration velocity and composition factor."). They state no Knudsen number limit there. We keep the small-particle assumption from Fuks [[5]](#fuks "Fuks (1968 translation) · p. 20 · Particles much smaller than the mean free path."). Dividing their expression by the molar-average Stefan velocity from Flagan and Seinfeld’s Appendix B, we obtain that same composition factor [[3]](#fs "Flagan & Seinfeld (1988) · Ch. 1, Appendix B, pp. 30–31, Eq. B.11 · Stefan flow used in our comparison.").

Take a molar-average Stefan velocity of 1 mm s⁻¹ away from the water and a factor of 0.84. Relative to the water surface, the particle moves away at 0.84 mm s⁻¹. Subtract the molar-average gas velocity and its drift is 0.16 mm s⁻¹ toward the water. A gas velocity averaged by mass would give a different relative drift. The 0.84 mm s⁻¹ already includes the gas motion, so adding Stefan flow again would count it twice.

<a id="theory-3.3.4-p5"></a>
Our two spheres have $\mathrm{Kn}$ of 0.132 and 0.0132 in the original air. Neither the small-particle drift nor the ratio of 0.80 to 0.88 transfers to them. Stefan flow would still carry them, but their drift relative to it needs a calculation for low $\mathrm{Kn}$. For a known force, multiply by the mechanical mobility $B$ when drag is proportional to relative speed and the force, $B$ and the air velocity along the path stay nearly constant over several relaxation times. If any of them changes faster, follow the acceleration.

> When drag is proportional to relative speed and both mobility and the air velocity along the path stay constant, drag alone reduces a mean velocity gap to about 5% in three relaxation times. A steady force instead keeps a gap open, equal to mobility times force. In still air with the original properties, the 1 µm sphere takes about 8 hours to settle one metre and the 10 µm sphere about 5.5 minutes. To find motion relative to the ground, add the air’s velocity to the drift through the air, with signs. An updraft opposes settling.

<a id="theory-3.3.4-p6"></a>
These paths describe the mean motion of single spheres. [Section 3.4](equivalent-diameters.md#theory-3.4.2) uses settling speed to define an equivalent diameter. What diameter would we assign to a dense sphere if we knew only its settling speed? We return to the [spread around the mean path](brownian-motion.md#theory-3.5) in §I.3.5.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §9.1, p. 362, Eq. 9.1, §§9.2–9.3, pp. 372–373, Eqs. 9.33–9.41, and §9.6, p. 385, Eq. 9.90. Return to [the Knudsen number](#theory-3.3.1-p1), [corrected drag](#theory-3.3.1-p3), [linear drag](#theory-3.3.2-p8) or [omitted terms](#theory-3.3.2-p9).

<a id="davies"></a>
[2] C. N. Davies (1945). *Definitive equations for the fluid resistance of spheres*. Proceedings of the Physical Society 57(4), 259–270. [DOI 10.1088/0959-5309/57/4/301](https://doi.org/10.1088/0959-5309/57/4/301). Abstract. Return to [the slip fit](#theory-3.3.1-p2).

<a id="fs"></a>
[3] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice-Hall. ISBN 0133325377. [Caltech record](https://authors.library.caltech.edu/records/ct9b4-4jj24). Ch. 1, Appendix B, pp. 30–31, Eqs. B.4 and B.11, §5.2.2, pp. 295–296, Eqs. 5.12–5.13, §5.3, pp. 297–299, Eqs. 5.15–5.25 and 5.30, and §5.4.3, pp. 313–315, Eqs. 5.78–5.81. Return to [the slip coefficients](#theory-3.3.1-p2), [relaxation](#theory-3.3.2-p2), [settling](#theory-3.3.3-p2), [thermophoresis](#theory-3.3.4-p2), [Stefan flow](#theory-3.3.4-p3) or [combined vapor drift](#theory-3.3.4-p4).

<a id="kim"></a>
[4] Jung Hyeun Kim, George W. Mulholland, Scott R. Kukuck and David Y. H. Pui (2005). *Slip Correction Measurements of Certified PSL Nanoparticles Using a Nanometer Differential Mobility Analyzer (Nano-DMA) for Knudsen Number From 0.5 to 83*. Journal of Research of the National Institute of Standards and Technology 110(1), 31–54. [DOI 10.6028/jres.110.005](https://doi.org/10.6028/jres.110.005). Abstract, p. 31, p. 42, Table 7a, first row and first 13.87 kPa row, and p. 48, Eq. 34. Return to [the two pressures and the fit](#theory-3.3.1-p7) or [the uncertainty](#theory-3.3.1-p8).

<a id="fuks"></a>
[5] N. A. Fuks (1968). *Advances in the Mechanics of Aerosols*. Edited machine translation of the 1961 original, Foreign Technology Division, FTD-MT-24-4-68. [DTIC AD0682062](https://archive.org/details/DTIC_AD0682062). Pp. 19–21, Eqs. 2.12–2.14. Return to [the relative drift](#theory-3.3.4-p7) or [the small-particle assumption](#theory-3.3.4-p4).
