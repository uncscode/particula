---
theorySection: true
theorySymbols:
  F: local-force@theory-22.2.1-p2
  S: local-solar-irradiance@theory-22.2.1-p1
  c: local-speed-of-light@theory-22.2.1-p1
  A: local-projected-area@theory-22.2.1-p2
  Q: local-efficiency@theory-22.2.1-p2
  g: local-mean-scattering-cosine@theory-22.2.1-p2
  a: local-acceleration@theory-22.2.1-p8
  m: local-grain-mass@theory-22.2.1-p8
  β: local-pressure-to-gravity-ratio@theory-22.2.1-p10
  G: local-gravitational-constant@theory-22.2.1-p10
  M: local-solar-mass@theory-22.2.1-p10
  R: local-solar-distance-and-radial-direction@theory-22.2.1-p10
  T: local-tangential-direction@theory-22.2.1-p16
  s: local-plasma-species@theory-22.2.2-p13
  λ: local-screening-length@theory-22.2.2-p13
  k: local-boltzmann-constant@theory-22.2.2-p13
  n: local-number-density@theory-22.2.2-p13
  e: local-elementary-charge@theory-22.2.2-p13
  N: local-normal-direction@theory-22.2.1-p16
  v: local-grain-velocity@theory-22.2.1-p16
  q: local-signed-charge@theory-22.2.2-p2
  I: local-signed-current@theory-22.2.2-p2
  j: local-charging-process@theory-22.2.2-p2
  t: local-time@theory-22.2.2-p2
  τ: local-charge-relaxation-time@theory-22.2.2-p5
  Φ: local-surface-potential@theory-22.2.2-p10
  r: radius@theory-22.2.1-p12
  ρ: local-solid-density@theory-22.2.1-p12
  ε: local-vacuum-permittivity@theory-22.2.2-p10
  π: local-circle-constant@theory-22.2.2-p10
  x: local-distance-from-grain-center@theory-22.2.2-p12
  E: local-electric-field@theory-22.2.2-p16
  B: local-magnetic-field@theory-22.2.2-p16
  u: local-wind-velocity@theory-22.2.2-p16
description: Compare the pushes of sunlight and the solar wind’s field on a dust grain, one direction at a time, and see why neither area per mass nor a large push gives its path.
---

# 22.2 Radiation forces and charged grains

<a id="theory-22.2"></a>
<a id="theory-22.2-fig1"></a>
![Two dust grains near the Sun, viewed edge-on to the orbital plane, share the same position, sunlight and solar wind field. Radiation pressure points outward for both. Electromagnetic acceleration points up from the plane for the positive grain and down for the negative grain. Wind and magnetic field lie in the plane. Arrow lengths are schematic. Gravity and drag are omitted.](../../images/grain-forces/toc.svg)

<a id="theory-22.2-p1"></a>
Turn the [two grains of §22.1](cosmic-dust.md#theory-22.1.2-p22) face-on to the Sun. Both show a circular outline 10 µm across, but grain 2 is flattened and porous and has ten times the area per mass. Does sunlight accelerate it ten times as much? It does if both grains take up the beam’s momentum equally well. The force on each is then the same, and grain 2 has a tenth of the mass. That settles only the push directly away from the Sun. Sunlight also pushes weakly against the grain’s orbital motion. If the grain carries charge, the solar wind’s field can push it out of the orbital plane, to a side that depends on the sign of the charge. Area per mass cannot tell us which.

<a id="theory-22.2-p2"></a>
We will compare accelerations (force per unit mass) one direction at a time, at a single instant and at 1 au, roughly Earth’s distance from the Sun. When we compare grains, a larger *push* means a larger acceleration. At the end we ask what else we would need to know to predict where the grain goes.

## Knowledge graph

<a id="theory-22.2-p3"></a>
Start with the dark band. Compare two solid spheres of the same density at the same location and velocity. Give them the same efficiency for taking up light’s momentum and the same nonzero surface voltage relative to the surrounding plasma (the gas of charged particles). At that voltage a smaller sphere holds less charge. Divide the radius by ten. Gravity gives the same acceleration, light gives ten times as much as before, and the field gives a hundred times as much. Why does the electromagnetic force, also called the Lorentz force, produce so much more acceleration? The smaller grain carries one tenth of the charge but only one thousandth of the mass.

<a id="theory-22.2-fig2"></a>
<img src="../../images/grain-forces/graph.svg" width="350" alt="A map with two linked columns, light and Lorentz force. Dividing radius by ten multiplies acceleration by 10 for light, 1 for gravity and 100 for the Lorentz force at fixed field and velocity relative to the wind. Area per mass varies as one over radius at fixed density. Light acceleration follows that ratio at fixed pressure efficiency. Charge per mass varies as one over radius squared at the same density and surface potential. Below, a view of the orbit plane from above shows gravity toward the Sun, pressure away from it and a far weaker drag against the motion. These directions stay put when the charge flips. An edge-on view, for the first field in §22.2.2, shows a positive grain pushed to one side of the orbit plane and a negative grain to the other. Flipping the charge or the field flips that force. Grain motion sets the radiation drag. Motion relative to the wind and the field direction set the side for a given charge. A field along the relative motion gives no charge force. Arrows are not to scale." />

<a id="theory-22.2-p4"></a>
Now compare the two views below the band. Light acts within the orbital plane and ignores the sign of the charge. The force on the charge points out of the plane here because the grain velocity, wind velocity and magnetic field all lie in it. The arrow for a positive grain points up in the drawing for the first field direction we try in §22.2.2. Turn the field and the same grain can be pushed down. Drag depends on how the grain moves around the Sun, while the charge responds to how the grain moves relative to the wind. We begin with light.

<a id="theory-22.2.1"></a>
## 22.2.1 Radiation momentum and orbital drag

### How much of the beam’s momentum does a grain take?

<a id="theory-22.2.1-p1"></a>
Light carries momentum as well as energy. Let $S$ be the irradiance, the power crossing each square metre that faces the beam, and let $c$ be the speed of light. The beam then delivers momentum at a rate $S/c$ per unit area, which is a pressure. We use the nominal $S=1361$ W m⁻² at 1 au [[1]](#iau "IAU 2015 Resolution B3 · arXiv:1510.07674, PDF pp. 3–4, Explanation 3 · Nominal total solar irradiance, 1361 W m⁻², at 1 au."), so $S/c=4.54$ µPa.

<a id="theory-22.2.1-p2"></a>
How much of that reaches the grain depends on what the grain does with the light. Absorbed light gives up all its forward momentum. Scattered light keeps whatever part it still carries forward. Let $A$ be the projected area. The efficiencies $Q_{\mathrm{abs}}$ and $Q_{\mathrm{sca}}$ are the [absorption and scattering cross sections divided by that area](../optics/cross-sections.md#theory-8.1.2-p2), and $g$ is the [mean cosine of the scattering angle](../optics/phase-functions.md#theory-8.4.2-p2), measured from the forward direction. The **pressure efficiency** $Q_{\mathrm{pr}}$ combines them, and the pressure force $F_{\mathrm{pr}}$ follows [[2]](#bh "Bohren & Huffman (1983) · §4.5, p. 120, unnumbered displays · Momentum flux of a beam and the efficiency for radiation pressure.") [[3]](#burns "Burns, Lamy & Soter (1979) · p. 6, Eq. 4 · Radiation pressure coefficient from absorption, scattering and the mean cosine."):

<a id="theory-22.2.1-eq1"></a>
[Equation 22.2.1.1](#theory-22.2.1-eq1)

$$
\begin{aligned}
F_{\mathrm{pr}}&=\frac{S}{c}\,A\,Q_{\mathrm{pr}},\\
Q_{\mathrm{pr}}&=Q_{\mathrm{abs}}+(1-g)\,Q_{\mathrm{sca}}.
\end{aligned}
$$

| Where the scattered light goes | $g$ | $Q_{\mathrm{pr}}$ |
| --- | ---: | --- |
| All straight ahead | 1 | $Q_{\mathrm{abs}}$ |
| Evenly in all directions | 0 | $Q_{\mathrm{abs}}+Q_{\mathrm{sca}}$ |
| All straight back | −1 | $Q_{\mathrm{abs}}+2Q_{\mathrm{sca}}$ |

<a id="theory-22.2.1-p3"></a>
Light scattered straight ahead keeps its momentum and gives no push. Light sent straight back gives twice the push of the same amount absorbed. An efficiency compares areas, so $Q_{\mathrm{pr}}$ can exceed 1. For a sphere in unpolarized light the sideways contributions cancel, leaving a force along the beam. An irregular grain can feel a sideways force too. For sunlight, average $Q_{\mathrm{pr}}$ over the solar spectrum, weighted by irradiance.

<details class="theory-proof">
<summary>Show full derivation · Momentum taken from the beam</summary>

<a id="theory-22.2.1-p4"></a>
**Remove the light.** Per unit time, the grain takes energy $S A Q_{\mathrm{abs}}$ out of the beam by absorption and $S A Q_{\mathrm{sca}}$ by scattering. Dividing the removed power by $c$ gives the momentum removed per second, so the beam loses forward momentum at the rate $S A(Q_{\mathrm{abs}}+Q_{\mathrm{sca}})/c$.

<a id="theory-22.2.1-p5"></a>
**Return what scattering keeps.** Each bit of scattered light has a forward share equal to the cosine of its scattering angle. The average is $g$, so the scattered light carries $S A\,g\,Q_{\mathrm{sca}}/c$ onward. The sideways parts cancel for a sphere in unpolarized light.

<a id="theory-22.2.1-p6"></a>
**Balance the two.** We assume that the grain stays at a steady temperature and re-emits the absorbed energy evenly in all directions, which carries no net momentum. The difference goes to the grain.

<a id="theory-22.2.1-eq2" tabindex="-1"></a>
[Equation 22.2.1.2](#theory-22.2.1-eq2) · Momentum budget for a grain at rest

$$
\begin{aligned}
F_{\mathrm{pr}}&=\frac{S A}{c}\left(Q_{\mathrm{abs}}+Q_{\mathrm{sca}}\right)-\frac{S A}{c}\,g\,Q_{\mathrm{sca}}\\
&=\frac{S A}{c}\left[Q_{\mathrm{abs}}+(1-g)Q_{\mathrm{sca}}\right].
\end{aligned}
$$

<a id="theory-22.2.1-p7"></a>
**Check it.** Setting $g=1$, 0 and −1 returns the three rows of the table. This budget treats light as a stream of momentum. Bohren and Huffman call the argument heuristic and credit Debye with the rigorous electromagnetic derivation [[2]](#bh "Bohren & Huffman (1983) · §4.5, p. 120 · The derivation is heuristic. A rigorous one integrates the electromagnetic stress tensor over a surrounding sphere.").

</details>

### Does ten times the area per mass give ten times the acceleration?

<a id="theory-22.2.1-p8"></a>
Divide the force by the grain mass $m$ to get the acceleration $a_{\mathrm{pr}}$:

<a id="theory-22.2.1-eq3"></a>
[Equation 22.2.1.3](#theory-22.2.1-eq3)

$$
a_{\mathrm{pr}}=\frac{S}{c}\,Q_{\mathrm{pr}}\,\frac{A}{m}.
$$

<a id="theory-22.2.1-p9"></a>
Grain 1 has $A/m=50$ m² kg⁻¹ and grain 2 has 500. If each has $Q_{\mathrm{pr}}=1$, they accelerate outward at $2.27\times10^{-4}$ and $2.27\times10^{-3}$ m s⁻². There is the factor of ten. Now suppose grain 2 had $Q_{\mathrm{pr}}=0.1$. The two accelerations would match. These efficiencies are assumed. Neither outline nor porosity alone tells us the efficiency.

<a id="theory-22.2.1-p10"></a>
Is either push strong? Solar gravity acts along the same line, inward. At distance $R$ from the Sun its acceleration is $GM/R^2$, where $G$ is the gravitational constant and $M$ the Sun’s mass. At 1 au ($R\approx1.496\times10^{11}$ m) that is $5.93\times10^{-3}$ m s⁻² for every grain, from the nominal value of $GM$ [[1]](#iau "IAU 2015 Resolution B3 · arXiv:1510.07674, PDF p. 3 · Nominal solar mass parameter, 1.3271244 × 10²⁰ m³ s⁻²."). The ratio of the two is written $\beta$ [[3]](#burns "Burns, Lamy & Soter (1979) · p. 14, Eqs. 18–19 · Ratio of radiation force to solar gravity, independent of distance. Our form uses area per mass."):

<a id="theory-22.2.1-eq4"></a>
[Equation 22.2.1.4](#theory-22.2.1-eq4)

$$
\beta=\frac{a_{\mathrm{pr}}}{GM/R^2}=\frac{S R^2}{c\,GM}\,Q_{\mathrm{pr}}\,\frac{A}{m}.
$$

<a id="theory-22.2.1-p11"></a>
Sunlight spreads as $1/R^2$, so $SR^2$ is constant and distance cancels while the grain and the Sun stay the same. With $Q_{\mathrm{pr}}=1$, $\beta$ is 0.038 for grain 1 and 0.38 for grain 2. Gravity still wins, and the net pull is inward for both. Note that $\beta$ compares light with the *Sun’s* gravity. A grain circling a planet needs a separate comparison.

### Can we keep the same efficiency for a smaller grain?

<a id="theory-22.2.1-p12"></a>
The 10 µm diameter of grain 1 corresponds to a radius of 5 µm. A compact sphere of radius $r$ and density $\rho$ has $A/m=3/(4\rho r)$. At fixed $Q_{\mathrm{pr}}$, one tenth of the radius therefore means ten times the acceleration. When the grain size approaches or falls below the wavelength, the efficiency itself can change sharply. Particula can calculate the efficiencies of a sphere. Its *extinction efficiency* is the sum of the absorption and scattering efficiencies. It measures power removed from the direct beam divided by the power incident on the projected area. We pick one wavelength, 550 nm, and an illustrative refractive index of $1.5+0.02i$, where the positive imaginary part means absorption.

```python
"""Pressure efficiency of three spheres at one wavelength."""

import numpy as np
from particula.optics import get_mie_efficiencies

grain_radius = np.array([0.1e-6, 1e-6, 5e-6])  # m
wavelength = 550e-9  # m, in vacuum
refractive_index = 1.5 + 0.02j  # illustrative, not a measured dust

optics = get_mie_efficiencies(grain_radius, wavelength, refractive_index)
pressure_efficiency = (
    optics.absorption + (1 - optics.asymmetry) * optics.scattering
)
np.testing.assert_allclose(pressure_efficiency, optics.radiation_pressure)
print("Extinction efficiency:", np.round(optics.extinction, 3))
print("Mean cosine:", np.round(optics.asymmetry, 3))
print("Pressure efficiency:", np.round(pressure_efficiency, 3))
```

```text
Extinction efficiency: [0.401 2.72  2.127]
Mean cosine: [0.27  0.859 0.947]
Pressure efficiency: [0.312 1.028 1.037]
```

<a id="theory-22.2.1-p13"></a>
At 5 µm radius the extinction efficiency is 2.127, yet the pressure efficiency is only 1.037. The mean cosine of 0.947 tells us why. Most of the scattered light continues forward, carrying much of its initial momentum. From 1 µm to 0.1 µm the pressure efficiency falls to 0.312, so at this wavelength the acceleration rises by a factor of 3.0 instead of 10. The material never changed.

<a id="theory-22.2.1-p14"></a>
One wavelength is not sunlight, so we will not put 0.312 into $\beta$. A solar value needs the refractive index of the real material across the spectrum. In published calculations for seven materials, $\beta$ reaches a maximum that depends on the material and falls for smaller grains. The peaks span roughly 0.07 to 0.3 µm [[3]](#burns "Burns, Lamy & Soter (1979) · pp. 16–17, Figs. 7a–b · Approximate peak radii read from the calculated curves for homogeneous spheres.").

<a id="theory-22.2.1-p15"></a>
**From here on we use a “gray” model grain.** It is a compact sphere with $\rho=3000$ kg m⁻³ and $Q_{\mathrm{pr}}=1$ at every size and wavelength. At a radius of 5 µm it is grain 1, with the same 50 m² kg⁻¹. We now shrink that grain and leave porous grain 2 until the end, so that only size changes. The calculation above shows why this is a reference line and not a prediction for a real 0.1 µm grain. Holding the efficiency fixed isolates the effect of projected area per mass on the radiation acceleration.

### Why does a push ten thousand times weaker matter?

<a id="theory-22.2.1-p16"></a>
Radiation pressure and gravity act along one line, so we could subtract one from the other. Now look in the direction tangent to a circle around the Sun. Gravity has no component in that direction, so it cannot cancel even a tiny push there. Seen from a grain moving across the beam, the incoming light tilts slightly backward. This change of apparent direction, called *aberration*, gives the light a component of momentum against the motion. To calculate it, fix three directions at the grain’s position. $\hat{\mathbf R}$ points away from the Sun, $\hat{\mathbf T}$ points forward along a reference circular orbit and $\hat{\mathbf N}=\hat{\mathbf R}\times\hat{\mathbf T}$ is normal to that reference plane. Keep these axes fixed when comparing velocities. The grain has velocity $\mathbf v$, with components $v_R$, $v_T$ and $v_N$. To first order in speed divided by $c$, light accelerates the grain by [[3]](#burns "Burns, Lamy & Soter (1979) · p. 8, Eq. 5, formally derived on pp. 10–11 · Force on a moving, scattering particle to first order in v/c."):

<a id="theory-22.2.1-eq5"></a>
[Equation 22.2.1.5](#theory-22.2.1-eq5)

$$
\mathbf a_{\mathrm{light}}=a_{\mathrm{pr}}\left[\left(1-\frac{v_R}{c}\right)\hat{\mathbf R}-\frac{\mathbf v}{c}\right].
$$

<a id="theory-22.2.1-p17"></a>
We call the part that remains at zero velocity *radiation pressure* and everything proportional to velocity *Poynting–Robertson drag*, or P–R drag. Authors divide the two in different ways [[3]](#burns "Burns, Lamy & Soter (1979) · p. 8, below Eq. 6 · Three conventions for separating radiation pressure from Poynting–Robertson drag."), so check the convention before comparing numbers. The radial drag component is $-2a_{\mathrm{pr}}v_R/c$ because both terms in the bracket depend on radial motion. In our example $v_R=0$, leaving only tangential drag.

<details class="theory-proof">
<summary>Show full derivation · Sunlight seen from a moving grain</summary>

<a id="theory-22.2.1-p18"></a>
**Ride with the grain.** Keep only first powers of $\mathbf v/c$. A grain moving outward meets the light less often, and each bit of light arrives with less energy. Each effect lowers the irradiance by the factor $1-v_R/c$. The direction of the light also tilts against the sideways motion, as falling rain does for someone running. Mark quantities seen from the grain with a prime.

<a id="theory-22.2.1-eq6" tabindex="-1"></a>
[Equation 22.2.1.6](#theory-22.2.1-eq6) · Irradiance and beam direction seen by the grain

$$
\begin{aligned}
S'&=S\left(1-\frac{2v_R}{c}\right),\\
\hat{\mathbf R}'&=\left(1+\frac{v_R}{c}\right)\hat{\mathbf R}-\frac{\mathbf v}{c}.
\end{aligned}
$$

<a id="theory-22.2.1-p19"></a>
**Apply the result for a grain at rest.** In its own frame the grain feels the force of [Equation 22.2.1.1](#theory-22.2.1-eq1) along $\hat{\mathbf R}'$. Its even re-emission exerts no net force there. For constant mass, returning to the Sun’s frame changes the acceleration only at second order. Multiply and drop second-order terms.

<a id="theory-22.2.1-eq7" tabindex="-1"></a>
[Equation 22.2.1.7](#theory-22.2.1-eq7) · Back to the Sun’s frame, then by component

$$
\begin{aligned}
\mathbf a_{\mathrm{light}}&=a_{\mathrm{pr}}\,\frac{S'}{S}\,\hat{\mathbf R}'\\
&=a_{\mathrm{pr}}\left[\left(1-\frac{v_R}{c}\right)\hat{\mathbf R}-\frac{\mathbf v}{c}\right]\\
&=a_{\mathrm{pr}}\left[\left(1-\frac{2v_R}{c}\right)\hat{\mathbf R}-\frac{v_T}{c}\hat{\mathbf T}-\frac{v_N}{c}\hat{\mathbf N}\right].
\end{aligned}
$$

<a id="theory-22.2.1-p20"></a>
**Check the signs.** At rest only the outward push remains. Reverse $v_T$ in the same axes and the tangential part reverses too, so it always opposes the motion. If $Q_{\mathrm{pr}}=0$, pressure and drag vanish together.

<a id="theory-22.2.1-p21"></a>
**Where it stops.** We assumed a sphere, a distant Sun and $v\ll c$. We also ignored the slight change in $Q_{\mathrm{pr}}$ as motion shifts the wavelength, which a gray grain does not have.

</details>

<a id="theory-22.2.1-p22"></a>
Let the grain move along $\hat{\mathbf T}$ at 30 km s⁻¹, close to Earth’s orbital speed. We give every grain this speed, so we can compare accelerations at a single instant. For a circular orbit under gravity and pressure alone, the speed would be lower for $0<\beta<1$. No such orbit exists for $\beta\geq1$. At our chosen speed, $v_T/c\approx1.0007\times10^{-4}$, and the tangential acceleration is $-a_{\mathrm{pr}}v_T/c$. The minus sign means backward. For a gray grain of radius 1 µm the outward push is $1.135\times10^{-3}$ m s⁻² and the drag is $-1.136\times10^{-7}$ m s⁻².

<a id="theory-22.2.1-p23"></a>
Compared with gravity, this drag looks negligible. But gravity and radiation pressure both point along the line to the Sun, so neither can change the grain’s orbital angular momentum. Drag can. It removes angular momentum, per unit mass, at the rate $R\,a_{\mathrm{pr}}v_T/c$. A steady loss can add up over many orbits, however small it is at any moment.

<a id="theory-22.2.1-p24"></a>
So far we have needed light, outline, mass and motion, and every push has stayed in the orbital plane. What could lift a grain out of it?

<a id="theory-22.2.2"></a>
## 22.2.2 Charge balance in a plasma

### What sets the sign of the charge?

<a id="theory-22.2.2-p1"></a>
A charged grain can be pushed out of the plane, because the solar wind carries a magnetic field past it. The side depends on the sign of the charge, so we start there. The solar wind is a *plasma*, a gas of free electrons and positive ions, mostly protons. A grain in it collects both. Ultraviolet sunlight also knocks out *photoelectrons*, and incoming particles can release *secondary electrons*. Each process carries charge to or from the grain.

| Process | Current to the grain |
| --- | :---: |
| Electrons collected from the plasma | − |
| Positive ions collected from the plasma | + |
| Photoelectrons that escape | + |
| Secondary electrons that escape | + |

<a id="theory-22.2.2-p2"></a>
Let $q$ be the signed charge of the grain and $I_j$ the signed current from process $j$, positive when it makes $q$ more positive. The charge changes with time $t$ as the currents add up [[4]](#ma "Ma, Matthews, Land & Hyde (2013) · arXiv:1210.0459v2, PDF pp. 5–6, Eq. 1 · Charge as a sum of currents, with equilibrium when they sum to zero."):

<a id="theory-22.2.2-eq1"></a>
[Equation 22.2.2.1](#theory-22.2.2-eq1)

$$
\frac{dq}{dt}=\sum_j I_j,\qquad
\sum_j I_j=0\ \text{at equilibrium}.
$$

<a id="theory-22.2.2-p3"></a>
At equilibrium electrons still arrive and leave, but the currents cancel. The balance can correct itself. Make the grain more positive and it holds back more of its photoelectrons and attracts more electrons from the plasma. Both changes pull the charge back down.

<a id="theory-22.2.2-p4"></a>
Which sign wins? Strong photoemission favors a positive grain and strong electron collection a negative one. One model kept the plasma fixed, with densities and temperatures typical of 1 au, and varied only the photoemission. A compact sphere stayed positive at each of three strengths. After 20 minutes the mean charge of six porous clusters of that same mass was positive at the two higher strengths. At the lowest strength it was negative and still decreasing [[4]](#ma "Ma, Matthews, Land & Hyde (2013) · arXiv:1210.0459v2, PDF p. 20, §3.2, and p. 22, Fig. 8 · Modeled charge of 13-sphere aggregates and of an equal-mass sphere at three photoemission strengths."). So the plasma’s density and temperature alone do not give the sign. We also need the light, the material and the shape.

<a id="theory-22.2.2-p5"></a>
Equilibrium says where the charge settles, not how soon. When the restoring current is proportional to the small displacement from equilibrium, about 37% of the initial charge difference remains after one relaxation time $\tau$ (see the [relaxation derivation](#theory-22.2.2-eq3)). The more strongly the current responds to a small excess charge, the faster the grain recovers. If light and plasma conditions change faster than that, the grain carries a charge left over from earlier conditions.

<details class="theory-proof">
<summary>Show full derivation · How fast a grain approaches equilibrium</summary>

<a id="theory-22.2.2-p6"></a>
**Expand near the balance.** Call the equilibrium charge $q_{\mathrm{eq}}$. The total current is zero there. Assume the current has a nonzero slope there. For stability that slope must be negative, so a small excess charge brings a restoring current proportional to $q-q_{\mathrm{eq}}$.

<a id="theory-22.2.2-eq2" tabindex="-1"></a>
[Equation 22.2.2.2](#theory-22.2.2-eq2) · Relaxation time from the slope of the total current

$$
\frac{dq}{dt}\approx-\frac{q-q_{\mathrm{eq}}}{\tau},\qquad
\frac{1}{\tau}=-\left.\frac{d}{dq}\sum_j I_j\right|_{q_{\mathrm{eq}}}.
$$

<a id="theory-22.2.2-p7"></a>
**Solve it.** Start from charge $q_0$ at $t=0$ and hold the surroundings fixed.

<a id="theory-22.2.2-eq3" tabindex="-1"></a>
[Equation 22.2.2.3](#theory-22.2.2-eq3) · Approach to equilibrium

$$
q(t)=q_{\mathrm{eq}}+\left(q_0-q_{\mathrm{eq}}\right)e^{-t/\tau}.
$$

<a id="theory-22.2.2-p8"></a>
**Check the sign.** A grain starting below equilibrium has a negative initial offset. The exponential stays positive, so the grain approaches equilibrium from below. Even in a steady plasma the initial charge matters until that offset has decayed.

<a id="theory-22.2.2-p9"></a>
**Where it stops.** A large departure need not relax exponentially. Charge arrives in whole electrons and ions, so a real grain also fluctuates around equilibrium. Current per area can depend on size too, for example when the photoelectric yield changes in very small grains.

</details>

### How much charge does a given potential mean?

<a id="theory-22.2.2-p10"></a>
The *surface potential* $\Phi$ is the voltage of the grain’s surface relative to the surrounding plasma. For an isolated sphere of radius $r$ and density $\rho$, with vacuum permittivity $\varepsilon_0$ and circle constant $\pi$,

<a id="theory-22.2.2-eq4"></a>
[Equation 22.2.2.4](#theory-22.2.2-eq4)

$$
q=4\pi\varepsilon_0 r\Phi,\qquad
\frac{q}{m}=\frac{3\varepsilon_0\Phi}{\rho r^2}.
$$

<a id="theory-22.2.2-p11"></a>
The sphere must be much smaller than the distance to nearby grains and the *screening length*, the distance over which the plasma weakens the grain’s electric field. Our [static screening estimate](#theory-22.2.2-eq5) gives 7.2 m, far larger than our grains. We assume that neighboring grains are far away too. We lack the currents to predict the sphere’s voltage. We try +5, 0 and −5 V, inside the −10 to 10 V range used in one study of grain orbits [[5]](#lhotka "Lhotka, Bourdin & Narita (2016) · arXiv:1608.07040v1, PDF p. 20, Table 1 · Model potentials for radii of 0.5 to 10 µm and the sphere charge relation."). That study used radii of 0.5 to 10 µm. We assume the same test voltages at 0.1 µm radius.

<details class="theory-proof">
<summary>Show full derivation · Charge and charge per mass of a sphere</summary>

<a id="theory-22.2.2-p12"></a>
**Add up the field.** Outside a uniformly charged sphere, the electric field at distance $x$ from its center is $q/(4\pi\varepsilon_0x^2)$. The potential of the surface relative to a distant point is the integral of that field.

<a id="theory-22.2.2-eq5" tabindex="-1"></a>
[Equation 22.2.2.5](#theory-22.2.2-eq5) · Surface potential, then division by mass

$$
\begin{aligned}
\Phi&=\int_r^\infty\frac{q}{4\pi\varepsilon_0x^2}\,dx=\frac{q}{4\pi\varepsilon_0r},\\
\frac{q}{m}&=\frac{4\pi\varepsilon_0r\Phi}{\tfrac43\pi\rho r^3}=\frac{3\varepsilon_0\Phi}{\rho r^2}.
\end{aligned}
$$

<a id="theory-22.2.2-p13"></a>
**When is the sphere isolated?** Plasma screens a charge over the *Debye length*. We take 5 electrons and 5 protons per cm³ at $1.2\times10^5$ and $1.0\times10^5$ K. We set the electron density equal to the proton density for a neutral plasma. The proton density and both temperatures fall within the middle 90% of measurements at 1 au [[6]](#kasper "Kasper (2012) · PDF p. 39, Table 1, credited to J. Gosling · 5–95% ranges of proton density and of electron and proton temperature at 1 AU."). For a static estimate, each species contributes a screening length $\lambda$ with $\lambda^2=\varepsilon_0 k_{\mathrm B}T_s/(ne^2)$. Here $k_{\mathrm B}$ is Boltzmann’s constant, $T_s$ is the temperature of species $s$, $n=5\times10^6$ m⁻³ is its number density and $e$ is the elementary charge. The electron and proton lengths are 10.69 and 9.76 m. Adding their inverse squares gives a combined length of $(10.69^{-2}+9.76^{-2})^{-1/2}$ m, or 7.2 m, over a million times the radius of even our largest grain. This estimate neglects the flow of plasma past the grain. Even counting only the electron response gives 10.7 m, still far larger than the grain.

</details>

<a id="theory-22.2.2-p14"></a>
Start at +5 V with a sphere of radius 1 µm. It carries $5.56\times10^{-16}$ C, or about 3470 [elementary charges](../properties/electrical-mobility.md#theory-3.6.1-p1). One tenth of the radius holds one tenth of the charge in one thousandth of the mass. Charge per mass rises a hundredfold, provided the potential stays the same.

<a id="theory-22.2.2-p15"></a>
If we halve the radius, how fast does the charge recover? Suppose the current per unit area follows the same curve of surface voltage for both spheres. For the same small voltage offset from equilibrium, the smaller sphere has half the excess charge but only a quarter of the restoring current. Their magnitude ratio, the relaxation time, doubles.

### Which way does the Lorentz force point?

<a id="theory-22.2.2-p16"></a>
In air, an electric field pulls a charged particle until [gas drag balances it](../properties/electrical-mobility.md#theory-3.6.3-p2). In the solar wind we calculate the acceleration directly. An electric field $\mathbf E$ acts on the charge even at rest. Motion across a magnetic field $\mathbf B$ adds a second force. The solar wind carries its magnetic field along with it at velocity $\mathbf u$. In an ideal, perfectly conducting wind the electric field in the Sun’s frame is $\mathbf E=-\mathbf u\times\mathbf B$. The two forces then combine into the electromagnetic force on the charge, called the **Lorentz force** [[5]](#lhotka "Lhotka, Bourdin & Narita (2016) · arXiv:1608.07040v1, PDF pp. 7–8, last term of Eq. 2 and the text below Eq. 4 · Acceleration from velocity relative to the wind, with a frozen-in field."):

<a id="theory-22.2.2-eq6"></a>
[Equation 22.2.2.6](#theory-22.2.2-eq6)

$$
\mathbf F_{\mathrm{em}}=q\left(\mathbf E+\mathbf v\times\mathbf B\right)=q\,(\mathbf v-\mathbf u)\times\mathbf B.
$$

<a id="theory-22.2.2-p17"></a>
What counts is velocity *relative to the wind*. Reverse the charge or the field and the force reverses. It vanishes if the grain has no charge, moves with the wind or moves relative to the wind along the field. A strong field and a large charge do not guarantee a push.

<a id="theory-22.2.2-p18"></a>
**We choose a wind speed and field strength from observed ranges.** The wind blows outward at 400 km s⁻¹ and the field has a strength of 5 nT. The middle 90% of measurements at 1 au span 320 to 710 km s⁻¹ and 2.2 to 9.9 nT [[6]](#kasper "Kasper (2012) · PDF p. 39, Table 1, credited to J. Gosling · 5–95% ranges of solar wind speed and magnetic field strength at 1 AU."). These ranges describe each quantity separately. We chose the combination and the field direction for this example. In the order $\hat{\mathbf R}$, $\hat{\mathbf T}$, $\hat{\mathbf N}$, let

- grain velocity $\mathbf v=(0,30,0)$ km s⁻¹
- wind velocity $\mathbf u=(400,0,0)$ km s⁻¹
- magnetic field $\mathbf B=(3,-4,0)$ nT.

<a id="theory-22.2.2-p19"></a>
All three vectors lie in the orbital plane, so their cross products point along $\hat{\mathbf N}$. The wind’s electric field gives +1.60 mV m⁻¹. The grain’s own motion gives −0.09 mV m⁻¹. Together they make +1.51 mV m⁻¹, so a positive grain is pushed along $+\hat{\mathbf N}$ and a negative grain along $-\hat{\mathbf N}$. Omit the wind and you predict the wrong side. The normal force tilts the orbital angular momentum without changing its magnitude at this instant.

<details class="theory-proof">
<summary>Show full derivation · The cross products, with signs</summary>

<a id="theory-22.2.2-p20"></a>
**Take the normal component.** For vectors in the plane, only one combination of components survives. One km s⁻¹ times one nT is $10^{-6}$ V m⁻¹, or 0.001 mV m⁻¹.

<a id="theory-22.2.2-eq7" tabindex="-1"></a>
[Equation 22.2.2.7](#theory-22.2.2-eq7) · Force per charge along the normal, in mV m⁻¹

$$
\begin{aligned}
(-\mathbf u\times\mathbf B)_N&=-u_RB_T=-(400)(-4)/1000=+1.60,\\
(\mathbf v\times\mathbf B)_N&=-v_TB_R=-(30)(3)/1000=-0.09,\\
[(\mathbf v-\mathbf u)\times\mathbf B]_N&=+1.51.
\end{aligned}
$$

<a id="theory-22.2.2-p21"></a>
**Check it in the wind’s frame.** There the ideal electric field is zero and the grain moves at $\mathbf v-\mathbf u=(-400,30,0)$ km s⁻¹. The normal part of $(\mathbf v-\mathbf u)\times\mathbf B$ is $[(-400)(-4)-(30)(3)]/1000=+1.51$. Use one route or the other. Adding $\mathbf E$ to the relative-velocity form counts the wind twice.

</details>

### Can turning the field make its effect weaker than gravity?

<a id="theory-22.2.2-p22"></a>
Yes. For the 0.1 µm gray grain at +5 V, the normal acceleration drops from just above solar gravity to below it when we turn the 5 nT field. The program first adds gravity, light and the Lorentz acceleration as vectors. It then compares the normal component for the two field directions.

```python
"""Signed accelerations of one charged, gray grain at 1 au."""

import numpy as np

# Components are radial (away from the Sun), tangential and normal.
speed_of_light = 299792458.0  # m/s
vacuum_permittivity = 8.8541878128e-12  # F/m
solar_irradiance = 1361.0  # W/m²
solar_gravity = 0.00593  # m/s²
grain_density = 3000.0  # kg/m³
pressure_efficiency = 1.0  # assumed at every size
grain_velocity = np.array([0.0, 30e3, 0.0])  # m/s
wind_velocity = np.array([400e3, 0.0, 0.0])  # m/s
first_field = np.array([3e-9, -4e-9, 0.0])  # T
turned_field = np.array([4e-9, -3e-9, 0.0])  # T, same strength


def accelerations(grain_radius, surface_potential, magnetic_field):
    """Return light and Lorentz acceleration vectors in m/s²."""
    area_per_mass = 3 / (4 * grain_density * grain_radius)
    pressure = (solar_irradiance / speed_of_light
                * pressure_efficiency * area_per_mass)
    radial = np.array([1.0, 0.0, 0.0])
    light = pressure * (
        (1 - grain_velocity[0] / speed_of_light) * radial
        - grain_velocity / speed_of_light)
    charge_per_mass = (3 * vacuum_permittivity * surface_potential
                       / (grain_density * grain_radius**2))
    lorentz = charge_per_mass * np.cross(
        grain_velocity - wind_velocity, magnetic_field)
    return light, lorentz


print("At +5 V, first field, in m/s²")
for grain_radius in (0.1e-6, 1e-6, 5e-6):
    light, lorentz = accelerations(grain_radius, 5.0, first_field)
    net = light + lorentz - np.array([solar_gravity, 0.0, 0.0])
    print(f"{grain_radius * 1e6:.1f} µm: net radial "
          f"{net[0]:+.2e}, tangential {net[1]:+.2e}, "
          f"normal {net[2]:+.2e}")

print("Normal acceleration at 0.1 µm, in m/s²")
for surface_potential in (5.0, 0.0, -5.0):
    normal = [accelerations(0.1e-6, surface_potential, field)[1][2] + 0.0
              for field in (first_field, turned_field)]
    print(f"{surface_potential:+.0f} V: first field {normal[0]:+.2e}, "
          f"turned field {normal[1]:+.2e}")
```

```text
At +5 V, first field, in m/s²
0.1 µm: net radial +5.42e-03, tangential -1.14e-06, normal +6.68e-03
1.0 µm: net radial -4.80e-03, tangential -1.14e-07, normal +6.68e-05
5.0 µm: net radial -5.70e-03, tangential -2.27e-08, normal +2.67e-06
Normal acceleration at 0.1 µm, in m/s²
+5 V: first field +6.68e-03, turned field +4.78e-03
+0 V: first field +0.00e+00, turned field +0.00e+00
-5 V: first field -6.68e-03, turned field -4.78e-03
```

<a id="theory-22.2.2-fig1"></a>
![Log–log plot of acceleration magnitude in metres per second squared against grain radius from 0.1 to 5 µm, for a gray model grain at 1 au. Solar gravity is a flat solid line at 0.0059. Radial pressure, dashed, falls from 0.011 to 0.00023 as one over radius and crosses gravity near 0.19 µm. The Lorentz acceleration at plus or minus 5 V, dash-dotted, falls from 0.0067 to 0.0000027 as one over radius squared. P–R drag, dotted, stays ten thousand times below pressure.](../../images/grain-forces/plot.svg)

**Figure 22.2.2.1.** Acceleration magnitudes for a compact 3000 kg m⁻³ sphere at 1 au with $Q_{\mathrm{pr}}=1$ at every radius, calculated for the grain, wind and first field above. The lines do not show direction. Gravity points inward, pressure outward, drag backward and the Lorentz push along $+\hat{\mathbf N}$ at +5 V or $-\hat{\mathbf N}$ at −5 V. Compare slopes first. For these inputs the Lorentz and gravity lines cross near the left edge, at a radius of 0.106 µm. At the same density and speed, a pressure efficiency below 1 would put both light terms below their plotted lines.

<a id="theory-22.2.2-p23"></a>
Grain 1 sits at the right edge of the plot, at 5 µm radius. From 1 to 0.1 µm radius the pressure acceleration rises tenfold and the Lorentz acceleration a hundredfold. At 1 µm the normal acceleration is only about 1% of gravity. At 0.1 µm it exceeds gravity, but only just. Raising the density from 3000 to 3500 kg m⁻³ alone would put it below gravity again. Even at equal magnitudes these accelerations cannot cancel because they are perpendicular. The gray grain’s net radial acceleration points outward at 0.1 µm because its pressure efficiency exceeds the value needed to balance gravity, about 0.52 at the original density.

<a id="theory-22.2.2-p24"></a>
**Can we tell whether the field turned?** For the same 0.1 µm radius at the original density and +5 V, turning the field from (3, −4, 0) to (4, −3, 0) nT reduces the normal force per charge from 1.51 to 1.08 mV m⁻¹. Keep the first field instead and lower the voltage to $5\times1.08/1.51\approx3.58$ V. Both changes give the same normal acceleration of $4.78\times10^{-3}$ m s⁻². A single deflection cannot distinguish them. We need the charge per mass, motion relative to the wind and the field’s strength and direction.

### Try a changed case

<a id="theory-22.2.2-p25"></a>
Start each time from the gray grain of radius 0.1 µm at +5 V with the first field. Predict the change before reading on.

1. The potential becomes −5 V. Which components change?
2. The grain becomes neutral. What still pushes it?
3. The pressure efficiency halves. What happens to the net radial acceleration?
4. The radius is 1 µm and the 5 nT field points along $+\hat{\mathbf N}$. Is the push still out of the plane?

<a id="theory-22.2.2-p26"></a>
*Answers.*

1. Only the normal one. It changes from $+6.68\times10^{-3}$ to $-6.68\times10^{-3}$ m s⁻².
2. Gravity, radiation pressure and P–R drag. Only the Lorentz force needs charge.
3. Pressure drops from $1.135\times10^{-2}$ to $5.675\times10^{-3}$ m s⁻², just below gravity. The net radial acceleration changes from outward to slightly inward, $-2.6\times10^{-4}$ m s⁻². Drag halves as well. The Lorentz push stays the same.
4. No. The push now lies in the plane, mostly along $+\hat{\mathbf T}$, at $8.9\times10^{-5}$ m s⁻². That is forward, and nearly 800 times the drag. At this instant the grain gains angular momentum. To check, run `light, em = accelerations(1e-6, 5.0, np.array([0., 0., 5e-9]))` and compare `em[1]` with `abs(light[1])`.

### From a push to a path

<a id="theory-22.2.2-p27"></a>
Consider a grain released without a kick from a much larger body on a circular orbit. Neglect radiation pressure on the parent, so solar gravity sets its speed $\sqrt{GM/R}$. The grain inherits that speed. With gravity and a constant pressure ratio $\beta$ alone, its energy per unit mass is $GM/(2R)-(1-\beta)GM/R=(\beta-1/2)GM/R$. Escape becomes possible at zero energy, when $\beta=1/2$ [[3]](#burns "Burns, Lamy & Soter (1979) · p. 20, Eqs. 21–23 · Escape after release from a parent body, with the limit of one half for a circular orbit."). At $\beta=1$ the forces cancel and above 1 the acceleration points outward. Yet for $1/2\leq\beta<1$ the grain can escape even though its acceleration at release points *inward*. The path depends on velocity as well as force.

<a id="theory-22.2.2-p28"></a>
We left out the drag from solar wind particles that strike the grain, which can be significant beside P–R drag [[3]](#burns "Burns, Lamy & Soter (1979) · p. 12, Eq. 17″ · Solar wind particles add little pressure but can add significant drag."). The solar magnetic field changes polarity during its roughly 22-year cycle. A grain can cross between regions of opposite polarity, a feature omitted from the cited model [[5]](#lhotka "Lhotka, Bourdin & Narita (2016) · arXiv:1608.07040v1, PDF p. 10, Eqs. 8–9, and p. 27 · Solar cycle and omission of magnetic sectors."). A large normal push can change sign and partly cancel, while a tiny drag keeps acting backward. For a grain above the Moon, ask [when the electric force is small enough to leave out](../airless/regolith-and-ballistic-motion.md#theory-24.1.2-p18) of a flight calculation.

| To find | We need |
| --- | --- |
| Outward radiation pressure acceleration at rest | Irradiance, area per mass and $Q_{\mathrm{pr}}$ averaged over the spectrum |
| Tangential P–R drag | The radiation pressure acceleration and the tangential velocity divided by $c$ |
| Lorentz push at this instant | Signed charge per mass, velocity relative to the wind and the field vector |
| Charge at this instant | Balance the currents if the grain has relaxed to equilibrium. Otherwise follow them from the earlier charge. |
| Path, escape or capture | Starting position and velocity, and every push followed through time |

> Ask first which way a push acts, then what opposes it in that direction. Area per mass gives the radiation push only once the pressure efficiency is known. It cannot give the Lorentz push, which needs signed charge, motion relative to the wind and the direction of the field. A push at one instant is where a path calculation starts.

### What one efficiency hides

<a id="theory-22.2.2-p29"></a>
Grain 2 is flattened and porous. Its area per mass of 500 m² kg⁻¹ tells us neither its charge nor how much charge it holds at a given voltage. The isolated-sphere formula does not apply to that shape. Sunlight accelerates grain 2 ten times as much as grain 1 only if their pressure efficiencies match. The scattering term in that efficiency keeps only the total scattered power and the mean cosine of the scattering angle. An instrument looking at a cloud or ring of grains receives only the light sent its way. Compare two idealized grains with the same projected area in the same beam. One grain absorbs with $Q_{\mathrm{abs}}=1$ and scatters nothing, while another absorbs nothing and scatters evenly with $Q_{\mathrm{sca}}=1$. Both have $Q_{\mathrm{pr}}=1$, but only the second sends sunlight our way. What if scattering favors some directions over others? How will the grain’s brightness change with the viewing angle? Watch what happens when [a ring passes in front of a star](ring-occultation.md#theory-22.3-p1).

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="iau"></a>
[1] E. E. Mamajek and others (2015). *IAU 2015 Resolution B3 on Recommended Nominal Conversion Constants for Selected Solar and Planetary Properties*. Read as [arXiv:1510.07674](https://arxiv.org/abs/1510.07674). PDF pp. 3–4, nominal irradiance and solar mass parameter. Return to [the irradiance](#theory-22.2.1-p1) or [solar gravity](#theory-22.2.1-p10).

<a id="bh"></a>
[2] C. F. Bohren and D. R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). §4.5, p. 120, momentum flux and pressure efficiency. Return to [the pressure efficiency](#theory-22.2.1-p2) or [the momentum budget](#theory-22.2.1-p7).

<a id="burns"></a>
[3] J. A. Burns, P. L. Lamy and S. Soter (1979). Radiation forces on small particles in the solar system. *Icarus* 40, 1–48. [doi:10.1016/0019-1035(79)90050-2](https://doi.org/10.1016/0019-1035%2879%2990050-2). P. 6, pressure coefficient. Pp. 8 and 10–11, moving grains. P. 12, solar wind drag. P. 14, ratio to gravity. Pp. 16–17, calculated materials. P. 20, escape. The paper uses cgs units and writes $s$ for radius. Return to [the pressure efficiency](#theory-22.2.1-p2), [the ratio to gravity](#theory-22.2.1-p10), [size and material](#theory-22.2.1-p14), [the moving grain](#theory-22.2.1-p16), [the naming of drag](#theory-22.2.1-p17), [release and escape](#theory-22.2.2-p27) or [solar wind drag](#theory-22.2.2-p28).

<a id="ma"></a>
[4] Q. Ma, L. S. Matthews, V. Land and T. W. Hyde (2013). Charging of aggregate grains in astrophysical environments. *The Astrophysical Journal* 763, 77. [doi:10.1088/0004-637X/763/2/77](https://doi.org/10.1088/0004-637X/763/2/77). Page numbers refer to the version read, [arXiv:1210.0459v2](https://arxiv.org/abs/1210.0459v2). PDF pp. 5–6, Eq. 1. PDF pp. 20 and 22, §3.2 and Fig. 8. These are model results. Return to [the current balance](#theory-22.2.2-p2) or [the sign of the charge](#theory-22.2.2-p4).

<a id="lhotka"></a>
[5] C. Lhotka, P. Bourdin and Y. Narita (2016). Charged dust grain dynamics subject to solar wind, Poynting–Robertson drag, and the interplanetary magnetic field. *The Astrophysical Journal* 828, 10. [doi:10.3847/0004-637X/828/1/10](https://doi.org/10.3847/0004-637X/828/1/10). Page numbers refer to the version read, [arXiv:1608.07040v1](https://arxiv.org/abs/1608.07040v1). PDF pp. 7–8, Eq. 2. PDF p. 10, Eqs. 8–9. PDF p. 20, Table 1. PDF p. 27, magnetic sectors. Return to [the potential](#theory-22.2.2-p11), [the Lorentz force](#theory-22.2.2-p16) or [the changing field](#theory-22.2.2-p28).

<a id="kasper"></a>
[6] J. C. Kasper (2012). *The Solar Wind*. Lecture slides, Heliophysics Summer School. [PDF](https://heliophysics.ucar.edu/sites/default/files/heliophysics/resources/presentations/2012_Kasper_SolarWind.pdf#page=39). PDF p. 39, Table 1, credited there to Jack Gosling. The table gives a separate range for each quantity, not simultaneous values. Return to [the screening length](#theory-22.2.2-p13) or [the wind and field](#theory-22.2.2-p18).
