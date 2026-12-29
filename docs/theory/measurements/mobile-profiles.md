---
theorySection: true
theorySymbols:
  c: local-particle-concentration@theory-10.33.1-p1
  z: local-height@theory-10.33.1-p1
  w: local-vertical-speed@theory-10.33.1-p1
  p: local-air-pressure@theory-10.33.1-p4
  θ: local-air-temperature@theory-10.33.1-p4
  T: local-total-delay@theory-10.33.1-p22
  V: local-volume@theory-10.33.1-p4
  U: local-horizontal-speed@theory-10.33.2-p2
  a: local-opening-area@theory-10.33.1-p15
  A: local-aspiration-ratio@theory-10.33.1-p9
  τ: local-response-time@theory-10.33.1-p21
  t: local-time@theory-10.33.1-p21
  Q: local-line-flow@theory-10.33.1-p19
  s: local-extra-delay@theory-10.33.1-p23
  x: local-horizontal-distance@theory-10.33.2-p2
  D: local-leg-difference@theory-10.33.2-p7
  M: local-leg-mean@theory-10.33.2-p13
  β: local-time-trend@theory-10.33.2-p7
  h: local-layer-growth-rate@theory-10.33.2-p18
description: Fly up and down through one layer, find how far the sampling delay moves its top, and learn which differences between the legs mean that the air has changed.
---

# 10.33 Aircraft, tethered profiles and mobile sampling

<a id="theory-10.33"></a>
<a id="theory-10.33-fig1"></a>
![One layer boundary seen twice from a moving platform. The true mixing height is 1000 m. The record from the upward leg, labeled Climb, is displaced upward and puts the boundary at 1025 m. The record from the descent is displaced downward and puts it at 975 m. The true height lies midway between them, and the gap is 50 m. The width of each flight track shows the recorded number, wide inside the layer and narrow above it.](../../images/mobile-profiles/toc.svg)

<a id="theory-10.33-p1"></a>
In a calculated example, an aircraft climbs out of a polluted layer into cleaner air, turns, and comes back down. Its particle counter places the top of the layer at 1025 m on the way up and at 975 m on the way down. Did the layer sink? Nothing in this air moved. The sample took a few seconds to reach the detector, and the aircraft kept moving while it did. Shift each leg, one pass up or down, by 25 m and the two records agree on 1000 m. That works because we know the delay and hold the air still. Real air can also change between the legs. A layer top that sinks looks just like a delay, and one that rises can hide it. When you see a vertical gradient in a record like this, does it reflect height or changing air?

## Knowledge graph

<a id="theory-10.33-fig2"></a>
<img src="../../images/mobile-profiles/graph.svg" width="400" alt="Concept map around a central node, the recorded profile, in which a climb puts the layer top at 1025 m, a descent puts it at 975 m and the truth is 1000 m. Three groups feed it. Platform motion holds true airspeed, ground speed and vertical speed. Vertical speed times delay plus response displaces the record, and airspeed changes the inlet cut-off. The sampling system holds the inlet, the volume basis, the line delay and the response time, and its thick arrow to the record is labeled delays + smooths. The atmosphere holds change in time, change over distance and change with height. Its pressure also changes the volume basis and the line delay. The change with height is the signal. Change in time mixes in over the time between legs, which is longer if the climb is slower, and change over distance mixes in on a straight track. A test node, two legs plus a fixed reference, checks the record, and a synchronized tower tracks change in time. Shifting the legs and averaging them gives the profile at one moment if the trend is steady and the legs share one place. The test can fail if a plume passes between the legs or the layer top moves. A sinking top mimics delay and a rising top hides it." />

<a id="theory-10.33-p2"></a>
Start with platform motion and follow the arrow from it to the recorded profile in the middle. Its label, $w\times T$, is the vertical speed multiplied by a total delay, and that product is the error in height. The delay comes from the sampling system. It adds the line delay, the time air spends in the tube to the detector, to the response, the detector’s own smoothing. Airspeed also moves the inlet’s cut-off, the size at which the sampled fraction falls to half. At smaller sizes an inlet can even over-count. Next, look at the atmosphere. The change with height is the signal, and the dashed “mixes in” arrows mark change in time and change over distance, which enter the same record because the platform crosses all three at once. Pressure in that air changes the volume a count refers to and the line delay. End at the test. A second leg flown the other way reverses the error in height, and a tower that stays in place supplies the fixed reference. The “can fail if” box names what two legs can miss, a layer top that moves or a plume, a parcel of different air drifting through between them. We take the volume and the inlet first.

<a id="theory-10.33.1"></a>
## 10.33.1 Airspeed, inlets and residence time

<a id="theory-10.33.1-p1"></a>
Let $c$ be the number of particles per cubic centimeter of air and $z$ the height above the ground. Our layer is a synthetic teaching case. It holds 2000 cm⁻³ near the ground and 300 cm⁻³ in the cleaner air above. The change is centered at 1000 m and is smooth, following a hyperbolic tangent with a half-width of 50 m, so most of it happens between 950 and 1050 m. The layer top is the height where the count is halfway between the two levels, 1150 cm⁻³. Here that is 1000 m, and we also call it the mixing height. In general, the mixing height is the height of the unstable layer in contact with the surface, typically of order 1 km [[1]](#sp "Seinfeld & Pandis (2016) · ch. 16, p. 668 · Mixed layer, mixing height and its typical range."). The aircraft climbs from the ground to 2000 m at a vertical speed $w=5$ m s⁻¹, turns at once and descends at the same speed. We take $w$ as positive on both legs and say which leg we mean. The aircraft flies a tight spiral over one ground point at a ground speed of 100 m s⁻¹, and in calm wind that is also its airspeed. We ignore the width of the spiral, so both legs cross each height above the same point. All of these values were chosen for the example.

### Count per volume of what?

<a id="theory-10.33.1-p4"></a>
Suppose the air is so well mixed that every kilogram holds the same number of particles. Climb through it and the count per cubic centimeter still falls, because the air expands. This is a real change in concentration, but it says nothing about sources, losses or layers. To remove it, report the particles per standard volume, the volume that the same air would fill at a fixed reference pressure and temperature. Let $p$ and $\theta$ be the pressure and absolute temperature of the outside air, and $p_0$ and $\theta_0$ the reference values. (Section 1.1 writes temperature as $T$. We keep that letter for the delay.) For an ideal gas with a fixed amount of air, volume $V$ goes as $\theta/p$ [[1]](#sp "Seinfeld & Pandis (2016) · ch. 1, p. 11, Eq. 1.7 · Molar concentration of air from pressure and temperature."). The concentration per ambient volume, $c_{\mathrm{amb}}$, follows from the one per standard volume, $c_{\mathrm{std}}$,

<a id="theory-10.33.1-eq1"></a>
[Equation 10.33.1.1](#theory-10.33.1-eq1)

$$
c_{\mathrm{amb}}=c_{\mathrm{std}}\,\frac{p}{p_0}\,\frac{\theta_0}{\theta}.
$$

<a id="theory-10.33.1-p5"></a>
We use $\theta_0=273.15$ K and $p_0=101325$ Pa. For this table only, let the air be well mixed all the way to 3 km, with 2000 cm⁻³ in standard volume. We assume dry air with 1000 hPa and 288 K at the ground and a temperature that falls by 6.5 K per kilometer. The ratio is ambient to standard concentration, and the last column is the ambient concentration.

| Height (km) | p (hPa) | θ (K) | Ratio | Ambient (cm⁻³) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1000 | 288.0 | 0.936 | 1872 |
| 1 | 887 | 281.5 | 0.849 | 1699 |
| 2 | 784 | 275.0 | 0.769 | 1538 |
| 3 | 692 | 268.5 | 0.695 | 1389 |

<a id="theory-10.33.1-p6"></a>
By 3 km the ambient count is 25.8% below its surface value, and no particle has gone missing. Always state the reference, because other networks use 293.15 or 298.15 K. An instrument that counts warm cabin air needs the pressure and temperature of its own sample to make the conversion. [Section 1.1](../thermodynamics/air-composition.md#theory-1.1.3-p20) treats these volumes in more detail. From here on, every concentration in our example is per standard cubic centimeter at 273.15 K and 101325 Pa.

<details class="theory-proof">
<summary>Show full derivation · The same particles in a larger volume</summary>

<a id="theory-10.33.1-p7"></a>
Follow a parcel with a fixed amount of air and a fixed number of particles. No particles form, grow into view, coagulate or stick to a wall. The ideal gas law at the two states gives the ratio of volumes, and the particle number $c\,V$ is the same in both. Eliminate the volumes below and you have [Equation 10.33.1.1](#theory-10.33.1-eq1). It leaves out water vapor and the volume of the particles.

<a id="theory-10.33.1-eq2" tabindex="-1"></a>
[Equation 10.33.1.2](#theory-10.33.1-eq2) · Fixed air, fixed particles

$$
\frac{V_{\mathrm{amb}}}{V_{\mathrm{std}}}=\frac{\theta}{\theta_0}\,\frac{p_0}{p},\qquad c_{\mathrm{amb}}V_{\mathrm{amb}}=c_{\mathrm{std}}V_{\mathrm{std}}.
$$

</details>

### Fast air can change the count of large particles

<a id="theory-10.33.1-p9"></a>
Next the air has to enter the inlet. If airspeed biases the count here and both legs fly the same airspeed at each height, the bias repeats, so comparing legs cannot reveal it. That is why we treat it before the delay. Let $U_0$ be the true airspeed, the speed of the platform through the air, and $U_{\mathrm{in}}$ the mean speed inside the probe. If they differ, the air bends as it enters, and heavy particles cannot follow. The aspiration ratio $A$ is the concentration just inside the probe divided by the concentration outside. Small particles go with the air, so $A$ is close to 1. Very heavy particles go straight ahead, and $A$ approaches $U_0/U_{\mathrm{in}}$. The Stokes number, $\mathrm{Stk}$, tells us where a particle lies between those limits. It compares the particle’s [relaxation time](../properties/drag-inertia-settling.md#theory-3.3.2-eq1) $\tau_{\mathrm{part}}$ with the time the air takes to cross the probe’s inner diameter $d_{\mathrm{in}}$. Aspiration covers only the entrance. [Section 3.4](../properties/equivalent-diameters.md#theory-3.4.3-p3) separates it from losses after entry.

<a id="theory-10.33.1-p10"></a>
Belyaev and Levin fitted a curve between the limits for a thin-walled probe pointed straight into the flow. We use it as reproduced in a report on airborne inlets [[2]](#ncar "Baumgardner et al. (1991) · contribution by Pui, p. 164, Fig. 29 · Belyaev and Levin aspiration formula."),

<a id="theory-10.33.1-eq3"></a>
[Equation 10.33.1.3](#theory-10.33.1-eq3)

$$
\begin{aligned}
\mathrm{Stk}&=\frac{\tau_{\mathrm{part}}U_0}{d_{\mathrm{in}}},\\
A&=1+\left(\frac{U_0}{U_{\mathrm{in}}}-1\right)\frac{\left(2+0.62\,U_{\mathrm{in}}/U_0\right)\mathrm{Stk}}{1+\left(2+0.62\,U_{\mathrm{in}}/U_0\right)\mathrm{Stk}} .
\end{aligned}
$$

<a id="theory-10.33.1-p11"></a>
The formula is stated to be valid for Stokes numbers from 0.05 to 2.03 and speed ratios $U_0/U_{\mathrm{in}}$ from 0.17 to 5.6 [[3]](#vdw "von der Weiden et al. (2009) · p. 482, text after Eq. 5 · Range of validity in Stokes number and velocity ratio."). If the two speeds match, the sampling is called isokinetic and $A=1$ for every size. For illustration, take an airspeed of 100 m s⁻¹ and a 4 mm probe that draws air at 50 m s⁻¹. How badly does it miscount spheres with the density of water? Particula supplies the air properties, the slip correction and the settling speed. Divide the settling speed by gravity and you have the relaxation time with slip included. The last lines apply [Equation 10.33.1.3](#theory-10.33.1-eq3).

```python
import numpy as np
import particula as par

temperature = 288.15  # K
pressure = 100000.0  # Pa
true_airspeed = 100.0  # m/s
probe_speed = 50.0  # m/s, mean air speed inside the probe
probe_diameter = 0.004  # m
particle_density = 1000.0  # kg/m³
particle_diameter = np.array([0.1, 1.0, 3.0, 10.0]) * 1e-6  # m
particle_radius = particle_diameter / 2  # Particula takes the radius

viscosity = par.gas.get_dynamic_viscosity(temperature)
mean_free_path = par.gas.get_molecule_mean_free_path(
    temperature=temperature, pressure=pressure
)
knudsen_number = par.particles.get_knudsen_number(
    mean_free_path, particle_radius
)
slip_correction = par.particles.get_cunningham_slip_correction(knudsen_number)
settling_speed = par.particles.get_particle_settling_velocity(
    particle_radius, particle_density, slip_correction, viscosity
)
relaxation_time = settling_speed / par.util.constants.STANDARD_GRAVITY
stokes_number = relaxation_time * true_airspeed / probe_diameter

speed_ratio = true_airspeed / probe_speed
inertia_term = (2 + 0.62 / speed_ratio) * stokes_number
aspiration = 1 + (speed_ratio - 1) * inertia_term / (1 + inertia_term)

print("diameter (µm)  Stokes number  sampled/ambient")
for size, stokes, ratio in zip(
    particle_diameter * 1e6, stokes_number, aspiration
):
    note = "" if 0.05 <= stokes <= 2.03 else "  outside stated range"
    print(f"{size:13.1f}  {stokes:13.2g}  {ratio:15.3f}{note}")
```

```text
diameter (µm)  Stokes number  sampled/ambient
          0.1         0.0022            1.005  outside stated range
          1.0           0.09            1.172
          3.0           0.74            1.630
         10.0            7.9            1.948  outside stated range
```

<a id="theory-10.33.1-p12"></a>
The 0.1 µm particles are counted almost correctly. The 1 µm particles read 17% high and the 3 µm particles 63% high. The 10 µm value lies beyond the stated range, so read it only as a sign that the heavy limit of 2 is near. Do not use these numbers to correct a real aircraft inlet. The formula knows nothing of blunt lips, misalignment, compression of the air or losses farther in, and at these sizes the drag is also above the Stokes value that the relaxation time assumes.

<a id="theory-10.33.1-p13"></a>
Now set the carried flight aside and let the aircraft fly faster as it climbs, as it would at constant dynamic pressure. At 3 km the airspeed is 116 m s⁻¹. Keep the probe at 50 m s⁻¹ and give the air the same 3 µm particles at every height. The ratio rises from 1.63 to 1.89, so the record shows 16% more particles aloft. That gradient belongs to the airspeed, and a descent at the same speeds would repeat it.

<details class="theory-proof">
<summary>Show full derivation · Why heavy particles approach the speed ratio</summary>

<a id="theory-10.33.1-p15"></a>
Let the probe’s opening have area $a_{\mathrm{in}}$, and let $c_{\mathrm{in}}$ be the concentration just inside it. The air that enters came from a stream tube of area $a_{\mathrm{tube}}$ far ahead, and it keeps its volume flow if its density stays the same. Particles that move with the air enter in the same proportion as the air. Particles that move straight ahead enter across the whole opening at speed $U_0$, whatever the air does.

<a id="theory-10.33.1-eq4" tabindex="-1"></a>
[Equation 10.33.1.4](#theory-10.33.1-eq4) · Light and heavy limits

$$
\begin{aligned}
U_0\,a_{\mathrm{tube}}&=U_{\mathrm{in}}\,a_{\mathrm{in}},\\
\mathrm{light:}\quad c_{\mathrm{in}}&=\frac{c\,U_0\,a_{\mathrm{tube}}}{U_{\mathrm{in}}\,a_{\mathrm{in}}}=c,\\
\mathrm{heavy:}\quad c_{\mathrm{in}}&=\frac{c\,U_0\,a_{\mathrm{in}}}{U_{\mathrm{in}}\,a_{\mathrm{in}}}=c\,\frac{U_0}{U_{\mathrm{in}}}.
\end{aligned}
$$

<a id="theory-10.33.1-p16"></a>
[Equation 10.33.1.3](#theory-10.33.1-eq3) has both limits. Set $\mathrm{Stk}=0$ and its last fraction vanishes, so $A=1$. Let $\mathrm{Stk}$ grow without bound and the fraction tends to 1, so $A=U_0/U_{\mathrm{in}}$. If the probe draws air faster than the airspeed, that ratio is below 1 and heavy particles are undercounted.

</details>

### One aircraft, four cut-offs

<a id="theory-10.33.1-p17"></a>
Has this been seen in flight? Schöberl and colleagues compared the particles inside the cabin of a Falcon research aircraft with the full size distribution, which included data from a probe on the wing. They found the 50% cut-off of the whole system, the diameter at which half the particles still reach the cabin counter, in mineral dust [[4]](#schoberl "Schöberl et al. (2024) · p. 2770, Table 3 · System 50% cut-off diameters by true airspeed for mineral dust.").

| True airspeed (m s⁻¹) | Cut-off of the whole system, geometric diameter (µm) |
| --- | ---: |
| Below 130 | 2.4 |
| 130 to 160 | 2.6 |
| 160 to 190 | 4.4 |
| 190 and above | 5.8 |

<a id="theory-10.33.1-p18"></a>
The cut-off rises with airspeed, but that does not mean the sampling improves. At low speed this inlet took in too few coarse particles. At high speed it took in too many, which partly offset the losses in the lines, and the system efficiency peaked at 122% [[4]](#schoberl "Schöberl et al. (2024) · pp. 2770 and 2774 · Efficiency above 100% at the highest airspeeds and its explanation."). The values hold for this inlet, line and dust, and the two largest rest on a fitted curve [[4]](#schoberl "Schöberl et al. (2024) · §§2.4.2–2.4.3 and 4.2.3 · Cabin data to about 3 µm, extended with a log-normal fit."). The airspeed ran from about 70 m s⁻¹ near the ground to about 220 m s⁻¹ near 12 km [[4]](#schoberl "Schöberl et al. (2024) · p. 2764 · True airspeed from ground level to nearly 12 km."). Speed and height rise together, so an inlet effect could pass for a gradient in coarse dust. That step is our inference, since the authors flew these sequences at constant altitude. Section 10.1 covers [inlets and line losses](inlet-sampling.md#theory-10.1.1-eq1) in general. In practice, compare profiles only in a size range that the inlet passes at all the airspeeds you flew, or correct them with that inlet’s own measured curve.

### The record arrives late

<a id="theory-10.33.1-p19"></a>
Leave the coarse particles there. Suppose our carried layer holds only small ones that enter and pass through without loss. They still need time to reach the detector. If a line holds a volume $V_{\mathrm{line}}$ and air flows through it at a volume rate $Q$, the mean residence time of the air in the line, which we call the line delay, is

<a id="theory-10.33.1-eq5"></a>
[Equation 10.33.1.5](#theory-10.33.1-eq5)

$$
t_{\mathrm{lag}}=\frac{V_{\mathrm{line}}}{Q}.
$$

<a id="theory-10.33.1-p20"></a>
A line 4 m long and 4.6 mm across, at 1 L min⁻¹, holds the air for 3.99 s on average. We use 4 s and assume plug flow, in which all the air takes exactly this long. That is an idealization. The flow in this line is laminar, with a Reynolds number near 312. Without mixing across the line, the air at its center arrives after half the mean delay and the air near the wall trails behind. The mean still sets the shift for a broad transition, but the smearing is larger than in plug flow.

<a id="theory-10.33.1-p21"></a>
The detector also takes time to settle on a new value. We model it as a first-order response with a response time $\tau$, the time needed to close all but $1/e$ of a sudden gap. Let $c(t)$ be the concentration at the inlet at time $t$ and $c_{\mathrm{rec}}$ the recorded one. Then

<a id="theory-10.33.1-eq6"></a>
[Equation 10.33.1.6](#theory-10.33.1-eq6)

$$
\tau\,\frac{dc_{\mathrm{rec}}}{dt}=c(t-t_{\mathrm{lag}})-c_{\mathrm{rec}} .
$$

<a id="theory-10.33.1-p22"></a>
We assume $\tau=1$ s to illustrate the effect. It is not a value for any particular counter, and logging once a second does not make the response one second. Measure the delay and the response together on your own line, at the flow and pressure you fly with. Here the total delay is $T=t_{\mathrm{lag}}+\tau=5$ s. In that time the platform moves on, and the reading is plotted at the wrong height.

<a id="theory-10.33.1-p37"></a>
A reading at time $t$ describes the air the platform met, on average, at $t-T$. To correct a record, assign each reading to the position the platform held at $t-T$. If you leave the record uncorrected, a constant vertical speed displaces it in height by a fixed amount,

<a id="theory-10.33.1-eq7"></a>
[Equation 10.33.1.7](#theory-10.33.1-eq7)

$$
\Delta z=+wT\ \mathrm{on\ the\ ascent},\qquad\Delta z=-wT\ \mathrm{on\ the\ descent}.
$$

<a id="theory-10.33.1-p34"></a>
At 5 m s⁻¹ that is 25 m. The ascent plots the layer top too high and the descent too low, 50 m apart. Move each leg back by 25 m and they meet. The horizontal position is late too, by the ground speed times the same total delay, measured along the track. Compare three platforms with the same line and counter, at speeds chosen for illustration.

| Platform | Vertical speed (m s⁻¹) | Ground speed (m s⁻¹) | Height error (m) | Horizontal error (m) |
| --- | ---: | ---: | ---: | ---: |
| Aircraft | 5 | 100 | 25 | 500 |
| Tethered balloon | 1 | 0 | 5 | 0 |
| Van | 0 | 15 | 0 | 75 |

<details class="theory-proof">
<summary>Show full derivation · From a slow counter to a shift in height</summary>

<a id="theory-10.33.1-p23"></a>
Multiply [Equation 10.33.1.6](#theory-10.33.1-eq6) by $e^{t/\tau}$ and integrate, long after the start. The record is a weighted average of past air. Let $s$ be the extra delay beyond $t_{\mathrm{lag}}$.

<a id="theory-10.33.1-eq8" tabindex="-1"></a>
[Equation 10.33.1.8](#theory-10.33.1-eq8) · An average over past air

$$
c_{\mathrm{rec}}(t)=\int_0^{\infty}\frac{e^{-s/\tau}}{\tau}\,c(t-t_{\mathrm{lag}}-s)\,ds .
$$

<a id="theory-10.33.1-p24"></a>
The weights add up to 1. The mean of $s$ is $\tau$ and its variance is $\tau^2$, so the mean delay is $T=t_{\mathrm{lag}}+\tau$. Write $c_{\mathrm{up}}$ and $c_{\mathrm{down}}$ for the records of the two legs. On the ascent, air that entered a time $t_{\mathrm{lag}}+s$ ago came from $w(t_{\mathrm{lag}}+s)$ lower down. On the descent it came from higher up. Expand an unchanged profile $c(z)$ about the height reached at the mean delay. The first-order term averages to zero.

<a id="theory-10.33.1-eq9" tabindex="-1"></a>
[Equation 10.33.1.9](#theory-10.33.1-eq9) · Shift first, then a small smoothing

$$
\begin{aligned}
c_{\mathrm{up}}(z)&\approx c(z-wT)+\tfrac12w^2\tau^2\,\frac{\partial^2c}{\partial z^2},\\
c_{\mathrm{down}}(z)&\approx c(z+wT)+\tfrac12w^2\tau^2\,\frac{\partial^2c}{\partial z^2}.
\end{aligned}
$$

<a id="theory-10.33.1-p25"></a>
The shift is [Equation 10.33.1.7](#theory-10.33.1-eq7). For a straight-line profile the last term is zero and the shift is exact. In our layer the curvature is at most 0.262 cm⁻³ m⁻², so with plug flow the smoothing term reaches $\tfrac12(5)^2(1)^2(0.262)=3.3$ cm⁻³. A shift cannot remove it.

<a id="theory-10.33.1-p26"></a>
A sharp step is different. Let the concentration jump from $c_{\mathrm{below}}$ to $c_{\mathrm{above}}$ at $z_{\mathrm{mix}}$. On the ascent the record holds at $c_{\mathrm{below}}$ until the new air arrives, then relaxes. It is halfway at $z_{\mathrm{half}}$.

<a id="theory-10.33.1-eq10" tabindex="-1"></a>
[Equation 10.33.1.10](#theory-10.33.1-eq10) · Ascent through a step

$$
\begin{aligned}
c_{\mathrm{up}}(z)&=c_{\mathrm{above}}+(c_{\mathrm{below}}-c_{\mathrm{above}})\,\exp\!\left[-\frac{z-z_{\mathrm{mix}}-w\,t_{\mathrm{lag}}}{w\,\tau}\right],\\
z_{\mathrm{half}}-z_{\mathrm{mix}}&=w\left(t_{\mathrm{lag}}+\tau\ln2\right).
\end{aligned}
$$

<a id="theory-10.33.1-p28"></a>
The first line holds above $z_{\mathrm{mix}}+w\,t_{\mathrm{lag}}$. The halfway point is 23.5 m too high, not 25, and the halfway points of the two legs are 46.9 m apart. Use this limit if the transition is much thinner than $w\tau$, here 5 m. If the two are comparable, the displacement lies between the limits and a shift leaves a large error.

</details>

<a id="theory-10.33.1-p29"></a>
Try it on the layer. The program flies up and down through air that never changes. It delays the sample by 4 s, applies the 1 s response, and finds the height where each leg crosses 1150 cm⁻³, halfway between 300 and 2000. Then it assigns each reading the height the platform had one total delay earlier, as the correction above asks, and compares again with the true profile.

```python
import numpy as np

vertical_speed = 5.0  # m/s, up and then down
turnaround_height = 2000.0  # m
line_delay = 4.0  # s
response_time = 1.0  # s, assumed for illustration
time_step = 0.01  # s
total_delay = line_delay + response_time


def true_profile(height):
    """Number per standard cubic centimeter, unchanged in time."""
    return 300 + 850 * (1 - np.tanh((height - 1000) / 50))


def platform_height(time):
    """Climb from the ground, then descend at once at the same speed."""
    return turnaround_height - np.abs(vertical_speed * time - turnaround_height)


flight_time = 2 * turnaround_height / vertical_speed
time = np.arange(round(flight_time / time_step) + 1) * time_step
height = platform_height(time)

# Air reaching the detector entered the inlet line_delay seconds earlier.
entry_time = np.maximum(time - line_delay, 0)
arriving = true_profile(platform_height(entry_time))

# First-order response, with the mean input held over each short step.
kept_share = np.exp(-time_step / response_time)
recorded = arriving.copy()
for step in range(1, time.size):
    mean_input = 0.5 * (arriving[step - 1] + arriving[step])
    recorded[step] = mean_input + kept_share * (recorded[step - 1] - mean_input)

# Each reading belongs to the height held one total delay earlier.
corrected_height = np.interp(time - total_delay, time, height)

climbing = time <= flight_time / 2
away_from_ends = (height > 200) & (height < 1800)
for leg, on_leg in (("ascent", climbing), ("descent", ~climbing)):
    selected = on_leg & away_from_ends
    leg_record = recorded[selected]
    order = np.argsort(leg_record)
    for label, assigned in (("raw", height), ("corrected", corrected_height)):
        leg_height = assigned[selected]
        midpoint = np.interp(1150, leg_record[order], leg_height[order])
        error = np.abs(leg_record - true_profile(leg_height)).max()
        print(f"{leg:8s}{label:10s} top {midpoint:6.1f} m, error {error:5.1f}")
```

```text
ascent  raw        top 1025.0 m, error 414.1
ascent  corrected  top 1000.0 m, error   3.2
descent raw        top  975.0 m, error 414.1
descent corrected  top 1000.0 m, error   3.2
```

<a id="theory-10.33.1-p30"></a>
The program prints the crossing height and the largest error in cm⁻³. Before the correction the record is wrong by as much as 414 cm⁻³, although every particle was counted. After it, the largest error is 3.2 cm⁻³, close to the 3.3 cm⁻³ of smoothing estimated from [Equation 10.33.1.9](#theory-10.33.1-eq9). Set `vertical_speed` to 2.5 and the raw heights become 1012.5 and 987.5 m. Halve the climb rate and you halve the error.

<a id="theory-10.33.1-fig1"></a>
<img src="../../images/mobile-profiles/legs.svg" width="430" alt="Concentration against height from 800 to 1200 m. The true profile falls from 2000 to 300 per cubic centimeter through a layer top at 1000 m. The raw ascent record crosses the halfway value at 1025 m and the raw descent record at 975 m. Moved by 25 m, both sets of markers lie on the true profile." />

[Figure 10.33.1.1](#theory-10.33.1-fig1) · Calculated records from air that does not change, sampled at 5 m s⁻¹ with a 4 s line delay and an assumed 1 s response. Markers show each record after a shift of 25 m.

<a id="theory-10.33.1-p31"></a>
Figure 10.33.1.1 shows only the delay at work. The two raw records straddle the true profile, and the shift puts both sets of markers back on it. No shift can undo smearing. The correction works here because the transition is broad compared with $w\tau$, which is 5 m against a half-width of 50 m. Keep the total delay at 5 s but make it 1 s of line and 4 s of response, and the largest error left grows from 3.2 to 44 cm⁻³. If the laminar line had no mixing across it, the error left would be close to 40 cm⁻³, not the 3.2 of plug flow. Real lines lie between those limits, so measure the smearing in yours.

<a id="theory-10.33.1-p35"></a>
Two cases need more than a fixed shift. Near a turnaround, correct by time. For the first 40 m or so of descent, $w$ times $t_{\mathrm{lag}}$ plus several $\tau$, the record still contains air from the ascent. A fixed height shift misplaces the first readings after the turn and would put some of them above the top of the flight. The correction by time does not. Put the layer top at 1980 m, just under the turnaround, and the largest error falls from 414 cm⁻³ raw to 56 after the correction by time. The other case is a line delay that drifts. Our example holds the volume flow constant, so $T$ is 5 s at every height. If a controller holds the mass flow constant instead, the volume flow grows as the pressure drops, and the air spends less time in the line. In our 4 m line, with the air at outside temperature, the line delay falls from 3.99 s at the ground to 2.96 s at 3 km. Use the ground value at 3 km and you misplace the record by 5.1 m.

<a id="theory-10.33.1-p36"></a>
With the right delay for each height, we can correct a record from still air. What if the layer changes while we climb?

<a id="theory-10.33.2"></a>
## 10.33.2 Collocation and time-varying profiles

<a id="theory-10.33.2-p2"></a>
At 5 m s⁻¹, the climb to 2000 m takes 400 s, so the top of the profile is sampled almost seven minutes after the bottom. In that time the aircraft flies 40 km. Our spiral winds this path around one ground point. On a straight track the top would be 40 km from the bottom. The plot shows only height. Matching records from different places and times is called collocation, and the parts of a single flight need it too. Let $x$ be the horizontal distance along the track and $U$ the ground speed. In a short time the platform moves up by $w\,dt$ and along by $U\,dt$, and the air at each fixed point changes as well. On the ascent, the chain rule adds the three effects,

<a id="theory-10.33.2-eq1"></a>
[Equation 10.33.2.1](#theory-10.33.2-eq1)

$$
\left.\frac{dc}{dt}\right|_{\mathrm{platform}}=\frac{\partial c}{\partial t}+w\,\frac{\partial c}{\partial z}+U\,\frac{\partial c}{\partial x}.
$$

<a id="theory-10.33.2-p3"></a>
On a descent the middle term changes sign. The total derivative in meteorology has this form but follows a parcel and uses the wind [[5]](#stull "Stull (2017) · p. 872 · Total derivative written with the wind components."). Here we follow the platform, so use its ground speed in this equation and its true airspeed at the inlet. They differ by the wind. On a straight track the profile is a slant, and what matters is the ratio $U/w$, here 20 m along for every meter up. A tether removes the last term, because $U=0$, but it does not stop the wind. In a 5 m s⁻¹ wind, 10 km of air passes the cable during a climb to 2000 m at 1 m s⁻¹. Any pattern in that air shows up as $\partial c/\partial t$.

### Read the second leg

<a id="theory-10.33.2-p5"></a>
One leg gives a single number at each height and cannot divide it among three causes. So come back down over the same ground point. In your own data, shift first, then compare. Here we start with the raw legs, because they are what the flight delivers and they show what the delay does. With a turnaround at height $z_{\mathrm{turn}}$, the two legs pass height $z$ at times separated by

<a id="theory-10.33.2-eq2"></a>
[Equation 10.33.2.2](#theory-10.33.2-eq2)

$$
\Delta t(z)=\frac{2\,(z_{\mathrm{turn}}-z)}{w}.
$$

<a id="theory-10.33.2-p7"></a>
At 1000 m that is 400 s. Near the ground it is almost 800 s, and at the turnaround it is zero. With equal speeds up and down, the two passes of every height are centered on the turnaround. Let the concentration at each fixed point grow steadily at a rate $\beta$, and let both legs sample the same horizontal position. Take the descent minus the ascent and call it $D$. Take the slope from the profile one total delay before the turnaround. If it changes little over the height error, then

<a id="theory-10.33.2-eq3"></a>
[Equation 10.33.2.3](#theory-10.33.2-eq3)

$$
D(z)\approx 2wT\,\frac{\partial c}{\partial z}+\beta(z)\,\Delta t(z).
$$

<a id="theory-10.33.2-p8"></a>
We call the first term the delay part. It exists only where the profile has a slope, and it grows with the climb rate. The second is the trend part. It is there even where the profile is flat, and it shrinks as the climb rate grows. Unlike the shift, this split needs a transition broader than about $wT$ and a height well below the turnaround. Our half-width is only twice $wT$, so expect a remainder at the layer top.

<a id="theory-10.33.2-p9"></a>
Now let the air change. Inside the layer the concentration rises by 10% of its first value in 10 minutes, so $\beta=0.333$ cm⁻³ s⁻¹. Above the layer it stays at 300. Look first at 500 m, where the profile is flat and the passes are 600 s apart. To reproduce this case, add `+ entry_time / 6 * (1 - np.tanh((platform_height(entry_time) - 1000) / 50))` to the line of the program above that sets `arriving`. Ignore the printed tops and errors then, because 1150 cm⁻³ and `true_profile` still describe the unchanged layer, and read `recorded` on each leg. The ascent reads 2032 cm⁻³ and the descent 2232. The difference of +200 is all trend, and dividing it by those 600 s returns $\beta$.

<a id="theory-10.33.2-p28"></a>
At 1000 m the profile is steep and the delay part takes over. The descent reads 773 less than the ascent, although the air there gained particles. The trend fades across the transition as the layer does, so at the center it is half the layer value, 0.167 cm⁻³ s⁻¹. Raw readings describe air met one total delay earlier, so the two legs are centered on 395 s, not on the turnaround at 400 s. The slope at 395 s is −18.3 cm⁻³ per meter. Multiply it by $2wT=50$ m for the delay part, and multiply the trend by 400 s for the trend part. The two do not add up to the calculated difference. The slope is steepest at the center and weaker 25 m to either side, so the delay part is overstated and a remainder is left. In cm⁻³,

<a id="theory-10.33.2-eq4"></a>
[Equation 10.33.2.4](#theory-10.33.2-eq4) · Delay part, trend part and remainder at 1000 m

$$
\underbrace{-916}_{\mathrm{delay\ part}}+\underbrace{67}_{\mathrm{trend\ part}}+\underbrace{76}_{\mathrm{remainder}}=-773 .
$$

<a id="theory-10.33.2-p33"></a>
The remainder of +76 is larger than the trend we were looking for. Shift each leg by 25 m first, and the delay part and the remainder all but vanish. The corrected difference at 1000 m is +68 cm⁻³, against a trend part of +67.

### Shift, then compare

<a id="theory-10.33.2-p11"></a>
Correct each leg first. Away from the turnaround, that moves the ascent down by $wT$ and the descent up by the same distance. The mean of the corrected legs then matches the profile at the turnaround, 400 s, to within 3.4 cm⁻³, and their difference matches the trend part to within 1.2. Both comparisons leave out the ends of the flight. Averaging the raw legs is no substitute, because it does not cancel the errors around a curved layer top ([Equation 10.33.2.6](#theory-10.33.2-eq6)). In this example the raw mean is wrong by up to 94 cm⁻³, even against the profile at 395 s that it should describe.

<a id="theory-10.33.2-p35"></a>
The corrected mean works here because the concentration changes steadily in time at every height and the ascent and descent speeds are equal. With unequal speeds $w_{\mathrm{up}}$ and $w_{\mathrm{down}}$, $\Delta t=(z_{\mathrm{turn}}-z)(1/w_{\mathrm{up}}+1/w_{\mathrm{down}})$, and the time midway between the passes lies $(z_{\mathrm{turn}}-z)(1/w_{\mathrm{down}}-1/w_{\mathrm{up}})/2$ after the turnaround. If this aircraft came down at 2 m s⁻¹, that would be 225 s at 500 m, and the mean there would read 75 cm⁻³ above the profile at 400 s.

<details class="theory-proof">
<summary>Show full derivation · What the two legs share and what they do not</summary>

<a id="theory-10.33.2-p12"></a>
Start the climb from the ground at $t=0$. The passes are at $t_{\mathrm{up}}=z/w$ and $t_{\mathrm{down}}=2t_{\mathrm{turn}}-z/w$, with $t_{\mathrm{turn}}=z_{\mathrm{turn}}/w$. Their mean is $t_{\mathrm{turn}}$, and their difference is [Equation 10.33.2.2](#theory-10.33.2-eq2). [Equation 10.33.1.8](#theory-10.33.1-eq8) holds for changing air too. The reading at time $t$ averages air met at $t-t_{\mathrm{lag}}-s$, and the mean of that time is $t-T$. To first order, each record is therefore the true field at the height and the time of $t-T$.

<a id="theory-10.33.2-eq5" tabindex="-1"></a>
[Equation 10.33.2.5](#theory-10.33.2-eq5) · Each leg as shifted air

$$
\begin{aligned}
c_{\mathrm{up}}(z)&\approx c(z-wT,\,t_{\mathrm{up}}-T),\\
c_{\mathrm{down}}(z)&\approx c(z+wT,\,t_{\mathrm{down}}-T).
\end{aligned}
$$

<a id="theory-10.33.2-p13"></a>
Expand both about height $z$ and time $t_{\mathrm{turn}}-T$. The two times lie $\Delta t/2$ before and after it. Let $M$ be the mean of the legs, and let $c$ change linearly in time.

<a id="theory-10.33.2-eq6" tabindex="-1"></a>
[Equation 10.33.2.6](#theory-10.33.2-eq6) · Difference and mean

$$
\begin{aligned}
D&=c_{\mathrm{down}}-c_{\mathrm{up}}\approx2wT\frac{\partial c}{\partial z}+\beta\,\Delta t,\\
M&=\tfrac12\left(c_{\mathrm{down}}+c_{\mathrm{up}}\right)\\
&\approx c+\tfrac12wT\,\Delta t\,\frac{\partial\beta}{\partial z}+\tfrac12w^2\left(T^2+\tau^2\right)\frac{\partial^2c}{\partial z^2}.
\end{aligned}
$$

<a id="theory-10.33.2-p14"></a>
The first line is [Equation 10.33.2.3](#theory-10.33.2-eq3). In the mean, the first-order errors cancel but two others stay. One appears where the trend depends on height, through $\partial\beta/\partial z$. The other is the curvature term, which carries $T^2+\tau^2=26$ s². Now shift first. Read the ascent at $z+wT$ and the descent at $z-wT$, and the delay in time cancels as well.

<a id="theory-10.33.2-eq7" tabindex="-1"></a>
[Equation 10.33.2.7](#theory-10.33.2-eq7) · Shift, then compare

$$
\begin{aligned}
c_{\mathrm{up}}(z+wT)&\approx c(z,\,t_{\mathrm{up}}),\qquad c_{\mathrm{down}}(z-wT)\approx c(z,\,t_{\mathrm{down}}),\\
c_{\mathrm{down}}(z-wT)-c_{\mathrm{up}}(z+wT)&\approx\beta\,\Delta t,\\
\tfrac12\left[c_{\mathrm{down}}(z-wT)+c_{\mathrm{up}}(z+wT)\right]&\approx c(z,\,t_{\mathrm{turn}}).
\end{aligned}
$$

<a id="theory-10.33.2-p29"></a>
The $\partial\beta/\partial z$ error is gone, and the curvature term keeps only $\tau^2=1$ s². The last line needs $c$ to change linearly in time at height $z$, and equal speeds up and down.

</details>

### Swap the aircraft for a tether

<a id="theory-10.33.2-p15"></a>
Now send the same counter and line up a tether at 1 m s⁻¹, through the same layer with the same trend. The trend at 1000 m is again 0.167 cm⁻³ s⁻¹, and the slope, taken at 1995 s, is a little steeper, −23.7 cm⁻³ per meter. The table again compares the raw (unshifted) legs. Before you read it, predict the sign of the difference at 1000 m.

| At 1000 m | Aircraft, 5 m s⁻¹ | Aircraft, 2.5 m s⁻¹ | Tether, 1 m s⁻¹ |
| --- | ---: | ---: | ---: |
| Height error (m) | 25 | 12.5 | 5 |
| Time between passes (s) | 400 | 800 | 2000 |
| Delay part (cm⁻³) | −916 | −491 | −237 |
| Trend part (cm⁻³) | +67 | +133 | +333 |
| Left over (cm⁻³) | +76 | +11 | +1 |
| Descent minus ascent (cm⁻³) | −773 | −347 | +98 |

<a id="theory-10.33.2-p16"></a>
The sign flips. The tether’s height error is five times smaller, but its passes are five times farther apart. The slow climb trades an error in height for an error in time. The delay part does not shrink by a full factor of five, because the tether turns around later, when the top is steeper. This tether flight lasts 67 minutes, and a real layer need not keep one trend for that long. Figure 10.33.2.1 carries the table to other heights. The aircraft’s delay part stands out around 1000 m and dies away on both sides, while the trend part carries on down into the layer. For the tether the trend part wins at 1000 m, and it keeps growing below.

<a id="theory-10.33.2-fig1"></a>
<img src="../../images/mobile-profiles/difference.svg" width="430" alt="Descent minus ascent against height from 800 to 1200 m, with its delay part and trend part. For the aircraft the difference is minus 773 per cubic centimeter at 1000 m, mostly from the delay. For the tether it is plus 98 at 1000 m and grows to about 800 at 800 m, mostly from the trend." />

[Figure 10.33.2.1](#theory-10.33.2-fig1) · Descent minus ascent for the raw (unshifted) legs, calculated for the layer whose concentration rises by 10% in 10 minutes. The aircraft moves at 5 m s⁻¹ and the tether at 1 m s⁻¹. Both turn at 2000 m. In this figure color marks the platform, aircraft or tether, and line style marks the part. The delay and trend parts are the two terms of [Equation 10.33.2.3](#theory-10.33.2-eq3).

### A rising layer can hide the delay

<a id="theory-10.33.2-p18"></a>
So far we have known the delay. Could the legs tell us what it is? In still air, yes. Halve the gap between the two layer tops and divide by the vertical speed to get $T$. In real air, take care. [Mixed layers grow during the day](../dynamics/boundary-layer.md#theory-7.2.3-p3) [[5]](#stull "Stull (2017) · p. 694 · Daytime growth of the mixed layer by entrainment."). A layer whose top moves between the passes produces a difference in exactly the place where the delay does. To see how, switch the 10% trend off. Let the top be at 1000 m at takeoff, and let the whole transition rise without changing shape at a rate $h$ that stays constant over both legs. The ascent record crosses the halfway value when the platform is $wT$ above the place where the top was a time $T$ earlier. The descent record crosses it $wT$ below that place. Call the crossing heights $z_{\mathrm{up}}$ and $z_{\mathrm{down}}$ and the crossing times $t_{\mathrm{cross,up}}$ and $t_{\mathrm{cross,down}}$, with $z_{\mathrm{mix}}=1000$ m the top at takeoff. Subtract the second condition from the first,

<a id="theory-10.33.2-eq8"></a>
[Equation 10.33.2.8](#theory-10.33.2-eq8)

$$
\begin{aligned}
z_{\mathrm{up}}&=z_{\mathrm{mix}}+h\,(t_{\mathrm{cross,up}}-T)+wT,\\
z_{\mathrm{down}}&=z_{\mathrm{mix}}+h\,(t_{\mathrm{cross,down}}-T)-wT,\\
z_{\mathrm{up}}-z_{\mathrm{down}}&=2wT-h\,\Delta t .
\end{aligned}
$$

<a id="theory-10.33.2-p19"></a>
The left side of the last line is the gap, the ascent crossing minus the descent crossing, so it is positive when the ascent crosses higher. That is the opposite order to $D$. Take $\Delta t$ at the mean height of the two crossings. [Equation 10.33.2.2](#theory-10.33.2-eq2) is linear in height, so its value there is exactly the time between them. One pair of legs gives you the gap, never its two parts. While the gap is small compared with the transition, $D$ is about the gap times the slope, so a moving top shows up exactly where the delay does. A sinking top, with $h$ negative, widens the gap. For the aircraft, sinking at about 430 m per hour doubles it, with $\Delta t$ taken at the crossings. A rising top narrows it, and rising at 474 m per hour closes it, so the delay is hidden. For the tether, 18 m per hour is enough. Let the top rise faster still and the gap turns negative. The layer top then rose farther between the two crossings than the delay displaced them, so the descent crossing lies above the ascent crossing. At an illustrative 100 m per hour the tether’s gap is −42.5 m. Blame that on the delay alone and you get a negative delay.

<a id="theory-10.33.2-p34"></a>
Set the gap to zero and $h=2wT/\Delta t$. With $\Delta t=400$ s at 1000 m, that is 50 m in 400 s, or 450 m per hour. At that rate, though, the calculated records cross at 1050.6 m on the ascent and 1048.2 m on the descent. Up there the passes are only about 380 s apart, so a gap of 2.4 m is left. At 474 m per hour both records cross at 1052 m, about 379 s apart, and the gap is closed. For a sinking top the crossings lie lower and farther apart in time. At 430 m per hour they are at 1002 m and 902 m, 419 s apart, and the gap is 100 m, twice the 50 m of still air.

<a id="theory-10.33.2-p20"></a>
There are two ways out. One is to measure the total delay separately, by sending a short pulse of particles into the inlet at flight flow and pressure. Subtract the background from the record. The mean arrival time of the pulse, weighted by the signal and counted from its mean release time, is $T=t_{\mathrm{lag}}+\tau$. The first arrival is not a substitute. It gives $t_{\mathrm{lag}}$ in plug flow, but only half of it in a laminar line without mixing. Time the release on the clock that stamps the height and the arrival on the counter’s clock, as in flight. An offset between the counter’s clock and the height record adds directly to the apparent delay, and 1 s moves each leg by 5 m here.

<a id="theory-10.33.2-p30"></a>
The other is to fly a second climb rate, since the delay term $2wT$ grows with $w$ and the motion term $h\,\Delta t$ shrinks. This separates the two only while the top’s speed stays constant. Test it on the layer that rises at 100 m per hour. The gap, ascent crossing height minus descent crossing height, is 39.0 m for the aircraft and −42.5 m for the tether. Set each equal to $2wT-h\,\Delta t$, with $\Delta t$ at the mean height of its two crossings, 1011 m and 1055 m,

<a id="theory-10.33.2-eq9"></a>
[Equation 10.33.2.9](#theory-10.33.2-eq9) · Aircraft, then tether, in meters and seconds

$$
\begin{aligned}
10\,T-396\,h&=39.0,\\
2\,T-1890\,h&=-42.5 .
\end{aligned}
$$

<a id="theory-10.33.2-p31"></a>
The solution is $T=5.0$ s and $h=0.028$ m s⁻¹, or 100 m per hour, the values we put in. This $T$ includes any clock offset. But two equations for two unknowns leave no residual. If the top’s speed changes within or between the two profiles, the solved $T$ is wrong and nothing warns you. Check it by repeating one climb rate, or by measuring $T$ with a pulse at flight flow and pressure.

### Hold one point fixed

<a id="theory-10.33.2-p21"></a>
Horizontal gradients set a similar trap. If the aircraft turns around in height but carries on along a straight track, its two passes at 500 m are 60 km apart. A gradient of only 3.33 cm⁻³ per kilometer, 0.17% of the layer value, then produces the same difference as our trend. A tether or a spiral stays over one ground point, and if the field does not change, the horizontal term drops out of the profile. If the aircraft instead retraces a straight track, the horizontal term changes sign with the direction of travel. The legs then meet the same slanted air and can agree on a profile that is not vertical. In that case the delay leaves the raw records $2UT=1$ km apart along the track, worth 3.3 cm⁻³ for this gradient. For a van the whole profile is horizontal, and the delay alone puts the edge of a plume 75 m too far along the road.

<a id="theory-10.33.2-p22"></a>
Field teams have met this problem. In one study of pollutant gradients in three dimensions, horizontal flights with gradual climbs made horizontal and vertical gradients hard to tell apart. The teams changed to spirals over airports, up or down between the surface and the air above the mixed layer, and repeated them at the same places several times a day [[6]](#blumenthal "Blumenthal (2011) · pp. 302–304 · Ambiguous gradients and the change to repeated spirals over airports."). A van measured continuously at an airport on the route, which gave the short flights a context in time [[6]](#blumenthal "Blumenthal (2011) · p. 305 · Continuous surface measurements from a van."). The pages cited here do not describe a correction for sampling delay.

### Two legs can agree and both be wrong

<a id="theory-10.33.2-p23"></a>
Why keep a fixed instrument running when you already have two legs? Test the assumption that the air changes steadily. Take the layer at 500 m without a trend, and let a plume pass that adds up to 1000 cm⁻³ and rises and falls as a Gaussian in time with a standard deviation of 100 s. The aircraft passes this height at 100 s and 700 s. The table gives the raw (unshifted) legs, so the last column is the true concentration at 395 s, the turnaround less the 5 s total delay. All concentrations are in cm⁻³.

| Plume peaks at | Ascent | Descent | Mean of the legs | True value at 395 s |
| --- | ---: | ---: | ---: | ---: |
| 400 s | 2010 | 2013 | 2011 | 2999 |
| 700 s | 2000 | 2999 | 2499 | 2010 |

<a id="theory-10.33.2-p24"></a>
In the first row the legs agree to within 4 cm⁻³ and both miss the plume. In the second row they differ by 999. If the aircraft turns at the ground and climbs again, it passes 500 m at 900 s. A steady trend through the first two legs predicts 3332 there, and the reading is 2149. A third leg can expose a bad straight line in this case. In the first row it would not, because by 900 s the plume has gone. An instrument that runs throughout would record the plume if the plume reaches it. Its clock must agree with the aircraft’s to better than the seconds you are trying to correct.

<a id="theory-10.33.2-p32"></a>
A fixed instrument vouches only for the air at its own height. A surface record can stay perfectly flat while the layer top moves far above it, and a tower sees the top only if it reaches that high. The mean of the shifted legs is the profile at the turnaround only if the concentration changes steadily, linearly in time, at each height you sampled. Take the tether and a top that rises at 100 m per hour. Even after a perfect shift, the mean misses that profile by almost 90 cm⁻³, because at a fixed height the change is not steady as the transition passes. It finds the middle of the transition correctly but smears it. A lidar or a third leg can check the heights that a tower cannot reach.

### Match a flight to a remote profile

<a id="theory-10.33.2-p25"></a>
A remote instrument needs the same matching. An [elastic lidar](elastic-lidar.md#theory-10.27.1-p14), the subject of Section 10.27, has a lowest range at which its signal can be used, and an aircraft or a tether can fill in the air below. First shift each leg. Then match the remote profile to the time of each height, not to the takeoff time, and state how far apart the two samples were on the ground. Match the volume basis and the humidity too. One airborne nephelometer heats the air it draws and normally kept its sample at or below 40% relative humidity [[7]](#neph "Uin & Goldberger (2020) · p. 1 · Heater upstream and internal relative humidity normally at or below 40%."), while a lidar sees particles at the humidity of the air around them.

### Reading the two legs

<a id="theory-10.33.2-p26"></a>
Work in this order. The pattern in the last step tells you what to check next.

1. Before the flight, plan both legs over one ground point, a continuous record at a fixed height, and a second climb rate with one rate repeated.
2. Measure the total delay $T$ at flight flow and pressure, on the clock that stamps the height. Under constant mass flow it changes with height, as the drop in line delay from 3.99 to 2.96 s showed.
3. Convert counts to standard volume and keep to sizes the inlet passes at every airspeed flown.
4. Assign each reading to the position the platform held one total delay earlier.
5. Compare the two legs over one ground point, then read the table.

| The corrected legs show | Likely cause | Check |
| --- | --- | --- |
| Agreement, and the raw legs agreed too | A flat profile, a delay too small to see, or a plume that both legs missed | Compare $wT$ with the width of the transition. Look for a plume in a continuous record at that height or a third pass |
| Agreement only after the shift | Unchanged air, a plume that passed between, or a slanted track flown back through a horizontal gradient | Both legs over one ground point, and a continuous record at that height |
| A difference where the profile is flat | Change in time, or a horizontal gradient | A fixed reference and a return to one ground point |
| A difference only where the profile is steep | A wrong total delay, a layer top that moved, or a slow response that smears the transition | A measured delay, or two climb rates with one repeated. Compare $w\tau$ with the width of the transition |
| A difference where the raw legs agreed on a steep profile | A rising top that hid the delay | A measured delay, or two climb rates with one repeated |
| The same gradient on both legs, only in coarse particles | A real layer, or airspeed at the inlet | Repeat the height at another airspeed |
| A leg difference in coarse particles only | Unequal airspeed or attitude between the legs, which changes the inlet cut-off | Compare airspeed at matched heights, or use sizes well below the cut-off |

### Height or changing air?

> A gradient reflects height if, first, the count is per standard volume. Second, the inlet passes that size range alike at every airspeed flown. Third, each reading sits where the platform was one separately measured total delay earlier. Fourth, corrected legs over one ground point agree, with a continuous record vouching at the heights it reaches. One pair of legs cannot separate an unmeasured delay from a moving top. A second climb rate can while the top’s speed stays constant.

<a id="theory-10.33.2-p27"></a>
None of the sources we used gives a repeated climb and descent with a measured line delay and synchronized surface data, so our numbers show how the errors scale, not how large they are on a given aircraft. A profile tells you how much is there at each height. How fast are the particles moving up or down? Section 10.34, on [turbulent fluxes and deposition measurements](turbulent-fluxes.md#theory-10.34-p1), takes up that question.

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Ch. 1, p. 11, Eq. 1.7. Ch. 16, p. 668. Return to [the mixing height](#theory-10.33.1-p1) or [the volume basis](#theory-10.33.1-p4).

<a id="ncar"></a>
[2] D. Baumgardner, B. Huebert and C. Wilson (1991). Meeting Review: Airborne Aerosol Inlet Workshop. NCAR Technical Note NCAR/TN-362+1A. [Record at NASA](https://ntrs.nasa.gov/citations/19920008175). Contribution by Pui, p. 164, Fig. 29. The formula originates with Belyaev and Levin (1974). We cite it as reproduced here. [Return to the aspiration formula](#theory-10.33.1-p10).

<a id="vdw"></a>
[3] S.-L. von der Weiden, F. Drewnick and S. Borrmann (2009). Particle Loss Calculator – a new software tool for the assessment of the performance of aerosol inlet systems. *Atmospheric Measurement Techniques* 2, 479–494. [doi:10.5194/amt-2-479-2009](https://doi.org/10.5194/amt-2-479-2009). P. 482, Eq. 5 and the text after it. This paper writes the coefficient 0.62 as 0.617. [Return to the tested range](#theory-10.33.1-p11).

<a id="schoberl"></a>
[4] Manuel Schöberl, Maximilian Dollner, Josef Gasteiger, Petra Seibert, Anne Tipka and Bernadett Weinzierl (2024). Characterization of the airborne aerosol inlet and transport system used during the A-LIFE aircraft field experiment. *Atmospheric Measurement Techniques* 17, 2761–2776. [doi:10.5194/amt-17-2761-2024](https://doi.org/10.5194/amt-17-2761-2024). P. 2764. §§2.4.2–2.4.3 and 4.2.3. P. 2770, Table 3. P. 2774. Return to [the cut-offs](#theory-10.33.1-p17) or [their explanation, limits and range of airspeeds](#theory-10.33.1-p18).

<a id="stull"></a>
[5] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. ISBN 978-0-88865-283-6. P. 694 and p. 872. Return to [the total derivative](#theory-10.33.2-p3) or [the growing layer](#theory-10.33.2-p18).

<a id="blumenthal"></a>
[6] D. L. Blumenthal (2011). Measurements of the Three-Dimensional Distribution and Transport of Aerosols: Precedents Set by the Three-Dimensional Pollutant Gradient Study in Cooperation with ACHEX. Ch. 10 in D. S. Ensor (ed.), *Aerosol Science and Technology: History and Reviews*. RTI Press. [doi:10.3768/rtipress.2011.bk.0003.1109](https://doi.org/10.3768/rtipress.2011.bk.0003.1109). Pp. 302–305. [Return to the spirals](#theory-10.33.2-p22).

<a id="neph"></a>
[7] J. Uin and L. Goldberger (2020). *Nephelometer Aboard Aircraft Instrument Handbook*. DOE/SC-ARM-TR-248. [Record at OSTI](https://www.osti.gov/biblio/3018452). P. 1. [Return to the heated sample](#theory-10.33.2-p25).
