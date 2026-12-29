---
theorySection: true
theorySymbols:
  D: diameter@theory-10.8.1-p1
  m: local-particle-mass-and-mobility-subscript@theory-10.8.1-p1
  f: local-drag-coefficient@theory-10.8.1-p3
  C: local-slip-correction@theory-10.8.1-p3
  λ: local-mean-free-path@theory-10.8.1-p3
  μ: local-air-viscosity@theory-10.8.1-p3
  π: local-circle-constant@theory-10.8.1-p3
  τ: local-response-time@theory-10.8.1-p3
  u: local-air-speed@theory-10.8.1-p5
  v: local-particle-speed-and-volume-subscript@theory-10.8.1-p5
  x: local-distance-past-the-step@theory-10.8.1-p5
  t: local-time@theory-10.8.1-p5
  a: local-aerodynamic-subscript@theory-10.8.1-p15
  ρ: local-density@theory-10.8.1-p15
  p: local-particle-density-subscript@theory-10.8.2-p5
  χ: local-dynamic-shape-factor@theory-10.8.2-p5
description: Time two particles with equal drag through accelerating air, turn each time into an aerodynamic diameter, and learn what that size says about mass, density and shape.
---

# 10.8 Aerodynamic time of flight

<a id="theory-10.8"></a>
<a id="theory-10.8-fig1"></a>
![Two particles with the same mobility are carried by faster air past two timing planes. The light porous particle reaches plane 2 while the compact particle, with eight times the mass, is still between the planes. The enlarged particles are shown 50.38 µs after their respective first crossings. The heavy one has covered 73% of the gap. Bars show 66 µs between planes for the heavy particle and 50 µs for the light one.](../../images/aerodynamic-time-of-flight/toc.svg)

<a id="theory-10.8-p1"></a>
Why can two particles with the same mobility settle at different speeds? Choose a solid sphere and a porous cluster with the same known charge that drift equally fast in an electric field. Their electrical mobility, drift speed divided by field strength, is the same. Both have the drag of a 2 µm sphere, so the [electrical classifier](mobility-scans.md#theory-10.7.1-p3) gives them the same mobility diameter. Gravity pulls eight times as hard on the heavier sphere. It settles faster, yet takes longer to catch up when the air speeds up. With the same entry speed, flow and timing planes, the sphere takes 66.3 µs and the cluster 50.4 µs in our example. Under linear drag and negligible buoyancy, a reference sphere of density 1000 kg m⁻³ that matches the time also matches the settling speed. This gives an **aerodynamic diameter** of 4.08 µm for the solid sphere and 1.39 µm for the cluster.

## Knowledge graph

<a id="theory-10.8-fig2"></a>
<img src="../../images/aerodynamic-time-of-flight/graph.svg" width="460" alt="Knowledge graph. In a slow-flow example, compact particle A and porous particle B have the same drag coefficient, but A has eight times the mass. Response time is mass divided by drag coefficient, 53.2 µs for A and 6.65 µs for B. It shapes a different quantity, the interval between two planes 20 µm apart. Both enter 0.4 m/s air at 0.1 m/s. Dots along a distance axis mark every 10 µs. The interval is 66.3 µs for A, 50.4 µs for B and 50 µs for the air. A calibration curve matches each interval to a sphere of density 1000 kg/m³, 4.08 µm for A and 1.39 µm for B. Using this size with the 2 µm drag-match size gives mass. A light solid sphere with B&#x27;s mass and drag coefficient has the same interval and size, so the interval cannot show shape. A simple timer sees four crossings when B enters 20 µs after A. Time runs to the right and distance runs down between the planes. If A&#x27;s first crossing is paired with B&#x27;s second, the interval is 58.0 µs and the false size is 3.01 µm, which fits neither particle. A real APS, model 3321, is a separate case. It times two light crests 0.8 to 4.1 µs apart, needs its own curve and drops signals with three or more crests. Four crests would be rejected. Two particles could each contribute one visible crest." />

<a id="theory-10.8-p2"></a>
Follow the left side of the map down from the solid sphere A and the porous cluster B. Both match the dashed 2 µm circle in drag. The circle marks a drag match. It tells us nothing about the space between grains. In the opening picture each clock starts at its own first crossing. Here the dots start earlier, where the air speeds up. Read across each row, allowing 10 µs per step and counting partial steps at the planes.

<a id="theory-10.8-p3"></a>
Pair each diameter on the curve with the shared 2 µm mobility diameter to recover mass. Near B the curve flattens, so a small timing error matters. The right branch shows why a light solid sphere can mimic B. Now look at the lower left, where the horizontal direction shows time. What happens if the first crossing comes from A and the second from B? A commercial aerodynamic particle sizer (APS) uses two laser beams. It must decide whether both crests of scattered light came from one particle.

<a id="theory-10.8.1"></a>
## 10.8.1 Acceleration and transit time

<a id="theory-10.8.1-p1"></a>
Particle A is the [solid sphere of Section 3.4](../properties/equivalent-diameters.md#theory-3.4.2-p2), with a diameter $D$ of 2 µm and a density of 4000 kg m⁻³. Its mass $m$ is 16.8 pg. Particle B is a porous cluster of 2.09 pg, one eighth as much. We invent B so that air resists it exactly as it resists A, averaged over the cluster's orientations.

<a id="theory-10.8.1-p2"></a>
Equal drag means an equal **mobility diameter** $D_m$, the diameter of the sphere with the same drag at the same relative speed [[1]](#decarlo "DeCarlo et al. (2004) · p. 1190, Eqs. 24–25 · Mobility diameter as the sphere with equal drag at equal charge."). Both particles have $D_m=2$ µm. An electrical classifier reports this size only if we know the charge. If B carried two charges and we assumed one, it would be reported as smaller.

<a id="theory-10.8.1-p3"></a>
The drag law from [Section 3.3](../properties/drag-inertia-settling.md#theory-3.3.2-eq1) describes how a particle follows the air. Here $f$ denotes the drag coefficient, the force per unit of relative speed in N s m⁻¹. Mechanical mobility, the steady drift speed per unit force, is its reciprocal. Dividing mass by $f$ gives the *response time* $\tau$, a particle property. In Section 10.7 the same symbol described the voltage ramp. We use viscosity $\mu=1.81\times10^{-5}$ Pa s and mean free path $\lambda=66$ nm. The slip correction $C$ allows for gas slipping past a small sphere, and $\pi D_m$ is the circumference of the mobility sphere [[2]](#sp "Seinfeld & Pandis (2016) · pp. 372–373, Eqs. 9.33–9.38 · Slip-corrected drag and the response of a particle to moving air.").

<a id="theory-10.8.1-eq1"></a>
[Equation 10.8.1.1](#theory-10.8.1-eq1) · Response time from mass and drag

$$
\begin{aligned}
f&=\frac{3\pi\mu D_m}{C(D_m)},\qquad \tau=\frac{m}{f},\\
C(D)&=1+\frac{2\lambda}{D}\left[1.257+0.400\exp\left(-\frac{1.10\,D}{2\lambda}\right)\right].
\end{aligned}
$$

<a id="theory-10.8.1-p4"></a>
At 2 µm, $C=1.083$ and $f=3.15\times10^{-10}$ N s m⁻¹ for both. The response times are 53.18 µs for A and 6.65 µs for B. Their ratio is the mass ratio, 8.

### How long does each particle take?

<a id="theory-10.8.1-p5"></a>
Let the air speed jump from 0.10 to $u=0.40$ m s⁻¹ at distance $x=0$. A particle arrives at $v_0=0.10$ m s⁻¹, and its speed $v$ then rises toward $u$. Time $t$ starts at the jump. Two ideal planes stand at $x_1=5$ µm and $x_2=25$ µm. In this idealization only drag acts along the flow. We take it proportional to relative speed and ignore random motion, beam width and the [memory of earlier motion](../properties/drag-inertia-settling.md#theory-3.3.2-p9).

<a id="theory-10.8.1-eq2"></a>
[Equation 10.8.1.2](#theory-10.8.1-eq2) · Speed and position after the step

$$
\begin{aligned}
v(t)&=u-(u-v_0)\exp(-t/\tau),\\
x(t)&=ut-(u-v_0)\,\tau\left[1-\exp(-t/\tau)\right].
\end{aligned}
$$

<a id="theory-10.8.1-p6"></a>
The last term is the distance by which the particle trails the air. It grows to at most $(u-v_0)\tau$, which is 16 µm for A and 2 µm for B. Solve $x(t_1)=x_1$ and $x(t_2)=x_2$ for the two crossing times. The instrument sees only their difference, $t_{\text{b}}=t_2-t_1$, the time *between* planes.

<a id="theory-10.8.1-p7"></a>
The code finds both crossings. Particula supplies the slip correction and the mobility. Its function `get_aerodynamic_mobility` returns the mechanical mobility $1/f$. The step and the timing are ours, because Particula has no flight-time instrument model.

```python
import numpy as np
from particula import particles
from scipy.optimize import brentq

dynamic_viscosity = 1.81e-5  # Pa s
mean_free_path = 66e-9  # m
mobility_diameter = 2e-6  # m, shared by both particles
initial_speed, gas_speed = 0.10, 0.40  # m/s, before and after the step
plane_1, plane_2 = 5e-6, 25e-6  # m downstream of the step
speed_step_fraction = (gas_speed - initial_speed) / gas_speed

knudsen_number = particles.get_knudsen_number(
    mean_free_path, mobility_diameter / 2
)
mechanical_mobility = particles.get_aerodynamic_mobility(
    mobility_diameter / 2,
    particles.get_cunningham_slip_correction(knudsen_number),
    dynamic_viscosity,
)  # m/s per N
compact_mass = 4000.0 * np.pi / 6 * mobility_diameter**3  # kg
response_times = {
    "compact": compact_mass * mechanical_mobility,  # s
    "porous": compact_mass / 8 * mechanical_mobility,  # s
}


def crossing_time(position, response_time):
    """Return the time in s to reach a position in m beyond the step."""
    scaled_position = position / (gas_speed * response_time)

    def position_error(scaled_time):
        lag = -speed_step_fraction * np.expm1(-scaled_time)
        return scaled_time - lag - scaled_position

    # The particle moves no faster than the gas and no slower than it entered.
    earliest = scaled_position
    latest = scaled_position * gas_speed / initial_speed
    return response_time * brentq(position_error, earliest, latest)


intervals_us = {}
for name, response_time in response_times.items():
    first = crossing_time(plane_1, response_time)
    second = crossing_time(plane_2, response_time)
    intervals_us[name] = (second - first) * 1e6
    print(
        f"{name}: response {response_time * 1e6:.2f} µs, "
        f"planes at {first * 1e6:.3f} and {second * 1e6:.3f} µs, "
        f"interval {intervals_us[name]:.2f} µs"
    )
```

```text
compact: response 53.18 µs, planes at 29.468 and 95.804 µs, interval 66.34 µs
porous: response 6.65 µs, planes at 17.106 and 67.486 µs, interval 50.38 µs
```

<a id="theory-10.8.1-p8"></a>
Air covers the gap in 50 µs. A takes 16.34 µs longer, B only 0.38 µs longer. Keep the two clocks separate. After one **response time**, 53.18 µs for A, the original speed gap has fallen to $\exp(-1)$, about 37%. A’s **flight time** starts when it crosses plane 1 and lasts 66.34 µs. Its response time is eight times B’s, but its flight time is only 1.32 times B’s.

### Does it matter where the planes stand?

<a id="theory-10.8.1-p9"></a>
Move both planes 45 µm downstream, still 20 µm apart. Which particle loses more microseconds of delay? Which loses the greater fraction of its delay?

<a id="theory-10.8.1-fig1"></a>
<img src="../../images/aerodynamic-time-of-flight/flight.svg" width="460" alt="Two charts of a compact and a porous particle after an air-speed step. Between planes at 5 and 25 µm, the compact one takes 66.3 µs, the porous one 50.4 µs and air 50.0 µs. From 50 to 70 µm both move at nearly the air speed, so their extra times shrink from 16.3 and 0.4 µs to 1.1 and less than 0.001 µs." />

**Figure 10.8.1.1.** Near the step, A takes 16.0 µs longer than B to cross the gap. From 50 to 70 µm the difference falls to 1.1 µs, because both have nearly reached the air speed. Circles track compact A and diamonds track porous B. This is an ideal calculation, not a commercial instrument.

<a id="theory-10.8.1-p10"></a>
A loses about 15 µs of delay. B loses less than 0.4 µs, yet that is almost its entire delay. Subtract the air’s travel time to see why.

<a id="theory-10.8.1-eq3"></a>
[Equation 10.8.1.3](#theory-10.8.1-eq3) · Extra time compared with the air

$$
t_{\text{b}}-\frac{x_2-x_1}{u}=\frac{(u-v_0)\,\tau}{u}\left[\exp(-t_1/\tau)-\exp(-t_2/\tau)\right].
$$

<a id="theory-10.8.1-p11"></a>
Far downstream the intervals still differ, but the difference can fall below the clock's resolution. Between 155 and 175 µm the same calculation gives 50.008 µs for A and 50.000 µs for B. A clock that resolves 0.1 µs cannot separate them reliably.

<details class="theory-proof">
<summary>Show full derivation · From drag to the time between planes</summary>

<a id="theory-10.8.1-p12"></a>
Take drag proportional to relative speed and no other force along the flow. The air pushes the particle with a force $f(u-v)$. Divide by $m$ and use $\tau=m/f$. The gap $u-v$ then decays from $u-v_0$, as in [Section 3.3](../properties/drag-inertia-settling.md#theory-3.3.2-eq1), and integrating the speed from $x=0$ gives the position.

<a id="theory-10.8.1-eq4" tabindex="-1"></a>
[Equation 10.8.1.4](#theory-10.8.1-eq4) · Force balance, speed gap and position

$$
\begin{aligned}
\frac{dv}{dt}&=\frac{u-v}{\tau},\\
u-v&=(u-v_0)\exp(-t/\tau),\\
x&=\int_0^t v\,dt'=ut-(u-v_0)\,\tau\left[1-\exp(-t/\tau)\right].
\end{aligned}
$$

<a id="theory-10.8.1-p13"></a>
Write the last line at $t_1$ and at $t_2$, then subtract. The constant inside the bracket cancels.

<a id="theory-10.8.1-eq5" tabindex="-1"></a>
[Equation 10.8.1.5](#theory-10.8.1-eq5) · Distance between the planes

$$
\begin{aligned}
x_2-x_1 &= u\,(t_2-t_1)\\
&\quad -(u-v_0)\,\tau\left[\exp(-t_1/\tau)-\exp(-t_2/\tau)\right].
\end{aligned}
$$

<a id="theory-10.8.1-p14"></a>
Divide by $u$ and rearrange to get [Equation 10.8.1.3](#theory-10.8.1-eq3). Two limits check it. A particle with $\tau\to0$ moves with the air and takes 50 µs. One with $\tau\to\infty$ never speeds up and takes 20 µm divided by 0.10 m s⁻¹, or 200 µs. Every possible time lies between them.

</details>

### Which sphere takes the same time?

<a id="theory-10.8.1-p15"></a>
Give every particle the same entry speed and the same air-speed step. Then $\tau$ is the only particle property in the motion. Two particles with equal $\tau$ therefore take equal times, whatever their size or density. They also settle equally fast, because the settling speed is $\tau$ times the acceleration of gravity if buoyancy is neglected. For a sphere, insert the mass $\rho_0\pi D_a^3/6$ and drag coefficient $3\pi\mu D_a/C(D_a)$ into $\tau=m/f$. The matching sphere of reference density $\rho_0=1000$ kg m⁻³ is the one that defines the [aerodynamic diameter](../properties/equivalent-diameters.md#theory-3.4.2-p1) $D_a$ [[1]](#decarlo "DeCarlo et al. (2004) · p. 1191, Eqs. 26–29 · Equal settling speed at the reference density, slip evaluated at each diameter.").

<a id="theory-10.8.1-eq6"></a>
[Equation 10.8.1.6](#theory-10.8.1-eq6) · The reference sphere with the same response time

$$
\rho_0D_a^2\,C(D_a)=18\mu\tau.
$$

<a id="theory-10.8.1-p16"></a>
Return to the planes at 5 and 25 µm. A larger reference sphere responds more slowly. It travels more slowly at every position after the step, so it takes longer between the planes. Every interval strictly between **50 and 200 µs** therefore picks out one reference diameter in this model. The limits correspond to moving at the air speed or staying at the entry speed. Reject either endpoint and any time outside them.

| Reference sphere, $D_a$ (µm) | Time between planes (µs) |
| ---: | ---: |
| 1.0 | 50.04 |
| 1.4 | 50.39 |
| 2.0 | 52.12 |
| 3.0 | 57.97 |
| 4.0 | 65.68 |
| 5.0 | 73.93 |

<a id="theory-10.8.1-p17"></a>
Use this table only for the same gas, entry speed, air-speed step and planes. A's 66.34 µs lies between the 4 and 5 µm rows, B's 50.38 µs between 1 and 1.4 µm. A straight line misses the curvature near B. Instead, vary the trial diameter until the calculated time matches the measurement. Widen the bracket if needed. For example, 80 µs falls between the times for 5 and 10 µm spheres. Run this search after the first block.

```python
def reference_time(diameter_um):
    """Return the interval in µs for a reference sphere in the same flow."""
    diameter = diameter_um * 1e-6  # m
    kn = particles.get_knudsen_number(mean_free_path, diameter / 2)
    slip = particles.get_cunningham_slip_correction(kn)
    response = 1000.0 * diameter**2 * slip / (18 * dynamic_viscosity)
    first = crossing_time(plane_1, response)
    second = crossing_time(plane_2, response)
    return (second - first) * 1e6


def matching_diameter(interval_us, lower_um, upper_um, *, uncertainty_us=0.0):
    """Match a time with a known absolute error bound, both in µs."""
    if not np.isfinite(uncertainty_us) or uncertainty_us < 0:
        raise ValueError("Use a finite, nonnegative timing error bound")
    gap_um = (plane_2 - plane_1) * 1e6
    # Subtracting two long flight times can erase a tiny delay.
    margin_us = uncertainty_us + 1e-12 * plane_2 * 1e6 / initial_speed
    fastest = gap_um / gas_speed
    slowest = gap_um / initial_speed
    if not fastest + margin_us < interval_us < slowest - margin_us:
        raise ValueError("Cannot resolve a time inside the transit limits")
    if not reference_time(lower_um) <= interval_us <= reference_time(upper_um):
        raise ValueError("Widen the diameter bracket to cover this time")
    return brentq(
        lambda diameter: reference_time(diameter) - interval_us,
        lower_um,
        upper_um,
    )


print(f"A: {matching_diameter(66.34, 4, 5):.2f} µm")
print(f"B: {matching_diameter(50.38, 1, 1.4):.2f} µm")
print(f"80 µs: {matching_diameter(80, 5, 10):.2f} µm")
```

```text
A: 4.08 µm
B: 1.39 µm
80 µs: 5.73 µm
```

<a id="theory-10.8.1-p18"></a>
The function returns one diameter. The optional error bound `uncertainty_us` checks whether the time is distinguishable from both limits. To find a size range, convert the earliest and latest possible times separately. With a ±0.1 µs error bound, A spans 4.07 to 4.09 µm. For B, pass 50.28 and 50.48 µs with a 1–2 µm bracket. The same timing error spans 1.32 to 1.45 µm because the curve is nearly flat. If the clock reads 0.4 µs low, B appears to beat the air and has no size at all. Reject such a time. Do not round it up to the smallest channel.

<details class="theory-proof">
<summary>Show full derivation · Why each time gives one size</summary>

<a id="theory-10.8.1-p19"></a>
For accelerating flow with $0 < v_0 < u$, follow the speed as a function of position. Since $dt=dx/v$, the force balance in [Equation 10.8.1.4](#theory-10.8.1-eq4) becomes the first line below, and the time between planes is the second.

<a id="theory-10.8.1-eq7" tabindex="-1"></a>
[Equation 10.8.1.7](#theory-10.8.1-eq7) · Speed along the path and time between planes

$$
\begin{aligned}
\frac{dv}{dx}&=\frac{u-v}{\tau v},\\
t_{\text{b}}&=\int_{x_1}^{x_2}\frac{dx}{v(x)}.
\end{aligned}
$$

<a id="theory-10.8.1-p20"></a>
Two particles enter at the same speed. Wherever their speeds are equal, the one with the larger $\tau$ gains speed more gradually. It falls behind at the step and can never draw level, so it is slower at every later point and $t_{\text{b}}$ is longer. Because the speed stays positive and varies continuously with $\tau$, so does the integral. A longer time therefore means a larger $\tau$. By [Equation 10.8.1.6](#theory-10.8.1-eq6) it also means a larger $D_a$, because $D^2C(D)$ [rises steadily with diameter](../properties/equivalent-diameters.md#theory-3.4.2-p5).

</details>

<a id="theory-10.8.1-p21"></a>
The curve assumes a common entry speed. What if A enters at 0.399 m s⁻¹ while B still enters at 0.10 m s⁻¹? A now takes only 50.06 µs and beats B. Applying the original curve would make the heavier particle look smaller. Even with equal entry speeds the order reverses if the air slows down, because A keeps its speed longer.

<a id="theory-10.8.1-p22"></a>
Plane position matters too. In [Figure 10.8.1.1](#theory-10.8.1-fig1) the far gap takes A just 50.0 + 1.1 = 51.1 µs. On the near-gap curve that would put A below 2 µm. Moving both planes the same distance changes the curve but preserves the transit limits. The code assumes accelerating air with a positive entry speed. To try the far gap, keep the gas and speeds fixed.

1. Set `plane_1, plane_2 = 50e-6, 70e-6` and rerun the first block. If you also change the gas or flow, update the viscosity, mean free path and both speeds first.
2. In the second block replace the three sample calls with `matching_diameter(intervals_us["compact"], 4, 5)` and `matching_diameter(intervals_us["porous"], 1, 2)`. Run the block again.

<a id="theory-10.8.1-p23"></a>
In the far gap the stored intervals give back 4.08 and 1.39 µm. B takes about 50.000000016 µs. A clock that rounds the interval to the nearest 0.1 µs reads 50.0 µs, indistinguishable from air. Pass `uncertainty_us=0.05` for that rounding alone. If the error range touches either transit limit, report no single size. We can still bound B from above. Use `matching_diameter(50.05, 2, 3)` to get 2.76 µm. That latest possible time already includes the rounding allowance, so leave `uncertainty_us` at zero.

<a id="theory-10.8.2"></a>
## 10.8.2 Reference density, shape and false events

<a id="theory-10.8.2-p1"></a>
A resolved flight time gives the response time $\tau$ through the calibration. The mobility diameter $D_m$ gives the drag coefficient $f$. Together they give mass, $m=\tau f$. Pair the aerodynamic diameter $D_a$ and $D_m$ for the same particle or a narrow class with a common mass and drag. Keep the gas and average orientation the same. The first line below gives mass directly. Divide by the mobility sphere’s volume to get the [effective density](particle-mass-classifiers.md#theory-10.17.2-p2) $\rho_{\text{eff}}$ [[1]](#decarlo "DeCarlo et al. (2004) · pp. 1197–1198, Eqs. 38–40 · Effective density based on mass and mobility diameter.").

<a id="theory-10.8.2-eq1"></a>
[Equation 10.8.2.1](#theory-10.8.2-eq1) · From two diameters to mass and effective density

$$
\begin{aligned}
m&=\frac{\pi\rho_0 D_a^2 C(D_a) D_m}{6 C(D_m)},\\
\rho_{\text{eff}}&=\frac{6m}{\pi D_m^3},\\
\rho_0D_a^2\,C(D_a)&=\rho_{\text{eff}}D_m^2\,C(D_m).
\end{aligned}
$$

<a id="theory-10.8.2-p2"></a>
Both mobility spheres have the same volume. B has one eighth of A’s mass, so its effective density is $4000/8=500$ kg m⁻³. At $D_m=2$ µm the rounded aerodynamic diameters of 4.08 and 1.39 µm give back 16.75 and 2.09 pg. For B the recovered density is about 499 kg m⁻³, close to the original 500. To predict aerodynamic diameter, use the last line. A’s density of 4000 kg m⁻³ puts $D_a$ above $D_m$ and B’s puts it below. The two diameters agree at the reference density of 1000 kg m⁻³.

<a id="theory-10.8.2-p3"></a>
To check the numbers, run the code of [Section 3.4](../properties/equivalent-diameters.md#theory-3.4.2-p8) and call `aerodynamic_diameter(2e-6, 4000.0)` and `aerodynamic_diameter(2e-6, 500.0)`. Multiply the results in metres by a million to get 4.080 and 1.391 µm.

<a id="theory-10.8.2-p4"></a>
Now change the case. Take a solid particle with twice A's mass and twice its drag coefficient. What happens to its time? The response time is the same, so the time stays at 66.34 µs and $D_a$ at 4.08 µm. By [Equation 10.8.1.1](#theory-10.8.1-eq1), doubling the drag coefficient doubles $D_m/C(D_m)$. Solving gives 3.85 µm for the new mobility diameter. Flight time alone gives neither mass nor drag, only their ratio.

### Where does shape enter?

<a id="theory-10.8.2-p5"></a>
Suppose we know how much solid B contains. In the *volume-equivalent diameter* $D_v$, the subscript stands for volume. This diameter belongs to a sphere with [the same enclosed volume](../properties/equivalent-diameters.md#theory-3.4.1-p2), and the particle density $\rho_p$ is mass divided by that volume. Count sealed cavities in that volume, but leave out gaps open to the air [[1]](#decarlo "DeCarlo et al. (2004) · p. 1187 · Particle volume includes internal voids."). The *dynamic shape factor* $\chi$ is the drag on the particle divided by the drag on that sphere at the same speed [[2]](#sp "Seinfeld & Pandis (2016) · p. 389, Eq. 9.103 · Dynamic shape factor relative to the volume-equivalent sphere.").

<a id="theory-10.8.2-eq2"></a>
[Equation 10.8.2.2](#theory-10.8.2-eq2) · The same match written with shape

$$
\begin{aligned}
\chi&=\frac{D_m\,C(D_v)}{D_v\,C(D_m)},\\
\rho_0D_a^2\,C(D_a)&=\frac{\rho_pD_v^2\,C(D_v)}{\chi}.
\end{aligned}
$$

<a id="theory-10.8.2-p6"></a>
If B is made of the same solid as A and has no sealed voids, its solid fills a sphere of $D_v=1.00$ µm. Then $\chi=2.15$, and the second line again gives 1.39 µm. This is no independent check, since we calculated $\chi$ from $D_m$.

<a id="theory-10.8.2-p7"></a>
**Pair each density with its own diameter.** Use $\rho_{\text{eff}}$ with $D_m$, or $\rho_p$ with $D_v$ and $\chi$. Mixing them for B, using 4000 kg m⁻³ with 2 µm and $\chi=1$, gives 4.08 µm and turns the cluster into A.

<details class="theory-proof">
<summary>Show full derivation · One response time, two descriptions</summary>

<a id="theory-10.8.2-p8"></a>
Write the drag coefficient $f$ in two ways. The first uses the mobility sphere. The second takes the drag on the volume-equivalent sphere and multiplies it by $\chi$.

<a id="theory-10.8.2-eq3" tabindex="-1"></a>
[Equation 10.8.2.3](#theory-10.8.2-eq3) · Drag per unit speed, then response time

$$
\begin{aligned}
f&=\frac{3\pi\mu D_m}{C(D_m)}=\frac{3\pi\mu\,\chi D_v}{C(D_v)},\\
18\mu\tau&=\frac{6m\,C(D_m)}{\pi D_m}=\frac{6m\,C(D_v)}{\pi\chi D_v}.
\end{aligned}
$$

<a id="theory-10.8.2-p9"></a>
The first line gives $\chi$. In the second, put $m=\rho_{\text{eff}}\pi D_m^3/6$ into the middle expression and $m=\rho_p\pi D_v^3/6$ into the last. Both equal $\rho_0D_a^2C(D_a)$ by [Equation 10.8.1.6](#theory-10.8.1-eq6). For B, in units of kg m⁻³ µm², the middle is $500\times4\times1.0830=2166$, and the last is $4000\times1\times1.1659/2.153=2166$.

</details>

<a id="theory-10.8.2-p10"></a>
Both diameter and density pairings assume the same gas and the same average particle orientation in the mobility classifier and the flight-time sizer. A strong field or flow can line up an irregular particle and change its drag.

### Can the time reveal the pores?

<a id="theory-10.8.2-p11"></a>
No. Each particle below has B's mass and B's drag, so each has a mobility diameter of 2 µm, takes 50.38 µs and reads 1.39 µm.

| Possible B | $\rho_p$ (kg m⁻³) | $D_v$ (µm) | $\chi$ |
| --- | ---: | ---: | ---: |
| Solid sphere of a light material | 500 | 2.00 | 1.00 |
| Sphere of dense material around a sealed void | 500 | 2.00 | 1.00 |
| Open cluster of dense material | 4000 | 1.00 | 2.15 |

<a id="theory-10.8.2-p12"></a>
Knowing the solid has density 4000 kg m⁻³ would rule out the first row. An image could separate the other two. Repeating the timing in the same gas and orientation cannot distinguish them while their linear drag coefficients remain equal.

### What changes in a commercial instrument?

<a id="theory-10.8.2-p13"></a>
An electrical classifier supplies $D_m$. An aerodynamic particle sizer (APS) supplies the other size, but on a much faster clock than ours. One widely used unit, the TSI Model 3321, draws the sample through a nozzle inside a sheath of clean air. Each particle then crosses two overlapping laser beams 90 to 100 µm apart, and a successful crossing gives two crests of scattered light. The time from crest to crest runs from about 0.8 to 4.1 µs. A stored curve made with latex spheres turns that time into a size from 0.5 to 20 µm [[3]](#tsi "TSI (2004) · Model 3321 manual, pp. 5-1 to 5-3 and 5-6 · Nozzle flows, beam spacing, crest-to-crest time and latex calibration."). Call it the *apparent* aerodynamic diameter. It equals the low-speed $D_a$ of [Equation 10.8.1.6](#theory-10.8.1-eq6) only if the particle responds to the fast flow as the calibration allows.

<a id="theory-10.8.2-p14"></a>
Dividing the beam spacing by those times gives average *particle* speeds of 22 to 125 m s⁻¹. To find the speed relative to the air we also need the local air speed. In flows this fast, drag can grow faster than the relative speed. Check with the *Reynolds number* $\mathrm{Re}$, the air density times the particle's diameter times its speed relative to the air, divided by $\mu$. In our slow example, with air of 1.2 kg m⁻³ and an initial speed difference of 0.30 m s⁻¹, it is 0.040 for A and 0.081 for A's 4.08 µm reference sphere. At $\mathrm{Re}=1$, proportional drag is already 13% below the actual drag on a sphere [[2]](#sp "Seinfeld & Pandis (2016) · §9.2.1, p. 371 · Error of Stokes' law at a Reynolds number of 1."). DeCarlo and coauthors note that APS sizes need further correction above about 0.5 [[1]](#decarlo "DeCarlo et al. (2004) · p. 1192 · Non-Stokesian drag corrections in the APS for Reynolds numbers above 0.5.").

<a id="theory-10.8.2-p15"></a>
Which way would A's reading shift? Send A and its 4.08 µm reference sphere into the same faster flow at the same entry speed. Calculate a new curve from reference spheres, applying the same steady drag law to A and all the spheres. Suppose the correction increases with Reynolds number and the new curve still rises with diameter across both transit times. Both now accelerate more than proportional drag predicts. The reference sphere is about twice as wide as A, so at the same relative speed it has the higher Reynolds number and gains more. A lags behind it, takes longer and reads above 4.08 µm. On a curve that kept proportional drag, A could instead read too small, because the extra drag shortens its time. This prediction omits unsteady forces. It gives no numerical correction for the Model 3321, or for an irregular particle whose orientation can change.

<a id="theory-10.8.2-p16"></a>
Latex is a weak test of this shift, because its density is close to the reference. Nor does a correct size prove a correct count. In a comparison of fifteen Model 3321 units, most sized latex spheres from 0.7 to 3 µm within 10%. Their counts spread more widely. Around the average of the central nine values in each bin, the mean relative deviation was about 60% in the smallest channels and 10–20% from 0.9 to 3 µm [[4]](#pfeifer "Pfeifer et al. (2016) · pp. 1547–1549, Figs. 3–4 · Latex sizing and unit-to-unit variability of fifteen APS 3321 units, with the three highest and three lowest values removed from each bin."). Small particles can also scatter too little light to be timed. An empty channel alone cannot establish that particles of that size were absent.

### When does a time belong to no particle?

<a id="theory-10.8.2-p17"></a>
Return to the slow example, with planes at 5 and 25 µm, and let B enter 20 µs after A. B reaches plane 1 at 37.11 µs, only 7.64 µs after A. It overtakes A between the planes. That makes four crossings, A then B at plane 1, and B then A at plane 2. Suppose a simple timer pairs the first crossing at each plane. It takes A's at 29.47 µs and B's at 87.49 µs, and reports 58.02 µs, a perfectly plausible time. The curve turns it into **3.01 µm**, a particle that was never there.

<a id="theory-10.8.2-p18"></a>
The Model 3321 would reject four crests in a single signal. It counts the crests in each signal before accepting a time [[3]](#tsi "TSI (2004) · Model 3321 manual, pp. 1-3, 5-7 to 5-10 and C-26 · Timer range, four event classes and treatment of coincidence.").

| Signal | Likely origin | Treatment |
| --- | --- | --- |
| One crest | Particle bright enough in only one beam | Recorded without a time |
| Two crests | One particle crossing both beams | Timed and sized |
| Three or more | A second particle arrives too early | Flagged, excluded from sizes |
| Time beyond 4.096 µs | Very large or recirculating particle | Flagged, excluded from sizes |

<a id="theory-10.8.2-p19"></a>
The manual calls one-crest signals *phantom particles*, but many can be real particles without a measured size. In raw data from the U.S. Atmospheric Radiation Measurement (ARM) facility they fall into the lowest channel, below 0.523 µm, which its quality-controlled product removes [[5]](#arm "Singh et al. (2026) · DOE/SC-ARM-TR-343, pp. 2–5 · Event types, raw lowest channel and its removal at level b1."). Leave that channel out of any comparison with mobility sizes.

<a id="theory-10.8.2-p20"></a>
Could two particles still pass as one? The manual says that overlapping particles are not missized [[3]](#tsi "TSI (2004) · Model 3321 manual, pp. 5-7 to 5-10 · Treatment of coincident particles."). We see one possible exception. Suppose each particle shows only one crest, and the combined signal stays above the trigger threshold between them. Crest count alone could then miss the coincidence.

<a id="theory-10.8.2-p21"></a>
If a coarse peak looks suspicious, dilute the sample and measure again. Keep the flow, sampling time and particle sizes the same. Halving the concentration halves the expected count of single particles. For rare, independent arrivals in a fixed timing window, it cuts the expected count of chance pairs to a quarter. A peak that drops fourfold is therefore suspect.

<a id="theory-10.8.2-p22"></a>
A peak that only halves is not cleared. If a fixed fraction of particles returned through the beams, their false signals would halve too. Dilution also reduces the overlaps that the instrument rejects, so fewer real particles go uncounted.

### Can overlapping spectra test the density?

<a id="theory-10.8.2-p23"></a>
Even when every time belongs to one particle, two spectra may not describe the same population. A scanning mobility particle sizer and an APS report different diameters, so we need $\rho_{\text{eff}}$ to put both on one axis. Agreement can test that density only if it came from somewhere else. ARM's merged product instead chooses the density that makes the two curves join [[6]](#merged "Shilling & Levin (2023) · DOE/SC-ARM-TR-294, pp. 1–3, steps 9–11 and note after step 16 · Spherical conversion, penalty for fewer than three overlapping bins, and effective density chosen by minimizing the difference where the spectra overlap."). It treats particles as spheres and divides each APS diameter by $\sqrt{\rho_{\text{eff}}/\rho_0}$. Interpreting the apparent APS size as the low-speed diameter assumes that fast flow and particle alignment do not shift it. Under that assumption the conversion uses [Equation 10.8.2.1](#theory-10.8.2-eq1) with the slip ratio $C(D_a)/C(D_m)$ set to one. Compare what happens when we [fit the refractive index to overlapping optical bins](electrical-and-optical-sizing.md#theory-10.2.4-p8).

<a id="theory-10.8.2-p24"></a>
How much overlap is enough? The mobility scan ends at 514 nm and the APS data start at 523 nm. The converted ranges just touch at $1000(523/514)^2\approx1035$ kg m⁻³. ARM penalizes fits with fewer than three overlapping bins, raising the practical floor to about 1500 kg m⁻³ for this binning. It rejects fits outside 1500–3000 kg m⁻³ [[6]](#merged "Shilling & Levin (2023) · p. 1, pp. 2–3, steps 9b.i and 10d and note after step 16 · Size ranges, overlap penalty and accepted densities."). B, at 500 kg m⁻³, could never be recovered. A smooth join cannot show that the particles have the fitted density.

<a id="theory-10.8.2-p25"></a>
Saharan dust shows the same trap with shape. Kaaden and coauthors selected dust at a mobility diameter of 1.00 µm and sized it with an earlier model, the APS 3320. They took a mineral density of 2450 kg m⁻³ (±15%) from electron microscopy and solved for a mean $\chi=1.19$ [[7]](#kaaden "Kaaden et al. (2009) · pp. 53–54, Eqs. 2–4, and p. 56, Figs. 4–5 · Shape factor solved from mobility and APS diameters, slip neglected."). They neglected slip, so $D_v=D_m/\chi$ and [Equation 10.8.2.2](#theory-10.8.2-eq2) becomes $D_a=D_m\sqrt{\rho_p/(\rho_0\chi^3)}$. We calculate 1.57 µm for a sphere and 1.21 µm for $\chi=1.19$, 23% lower. Sealed voids would lower $\rho_p$ and could account for part of that drop. Because $\chi$ came from the APS itself, it cannot also confirm the APS.

<a id="theory-10.8.2-p26"></a>
How much does slip matter? Treat the apparent diameter as a low-speed match and keep the unrounded $D_a=\sqrt{2.45/1.19^3}$ µm in the gas of our example. [Equation 10.8.2.1](#theory-10.8.2-eq1) gives $\rho_{\text{eff}}=1420$ kg m⁻³. Equal mass then gives $D_v=D_m(\rho_{\text{eff}}/\rho_p)^{1/3}=0.833$ µm. [Equation 10.8.2.2](#theory-10.8.2-eq2) returns $\chi=1.234$, 3.7% above the reported mean. At fixed $D_a$, varying the assumed mineral density by ±15% gives $\chi$ from 1.16 to 1.30, a wider spread than the slip correction.

### What would a fair test look like?

<a id="theory-10.8.2-p27"></a>
Fix the prediction before anyone sees the APS peak.

1. Estimate $D_a$ from the target mobility diameter and a plausible effective density. Go on only if the APS can time particles of that size.
2. Select particles by mobility and resolve how many charges they carry.
3. Weigh the selected particles with a [mass classifier](particle-mass-classifiers.md#theory-10.17.2-p13), keeping their condition the same for the APS. For each resolved mass class, calculate $D_a$ separately from [Equation 10.8.2.1](#theory-10.8.2-eq1). For our pair at fixed mobility, a 10% mass error shifts $D_a$ by about 5%.
4. Calibrate the APS with latex.
5. Estimate the shift from faster flow with a separately tested response curve for that flow and particle type. Without one, report the uncorrected difference and leave its cause open.
6. Record the predicted range for each class, including timing, mass and calibration uncertainties. Decide what discrepancy would rule the prediction out. Only then look at the measured peaks. Repeat the [dilution test](#theory-10.8.2-p21) and compare counts as well as peak positions.

<a id="theory-10.8.2-p28"></a>
The first step can end the test. Gysel and coauthors weighed fullerene soot of 824 nm mobility diameter at 97.1 fg, an effective density of 331 kg m⁻³ [[8]](#gysel "Gysel et al. (2011) · supplement, Table S1 · Mass and effective density of fullerene soot selected at 824 nm."). With the gas of our example and a single charge, we predict a low-speed aerodynamic diameter of about 0.44 µm. That falls below the 0.5 µm lower limit for timed sizing [[3]](#tsi "TSI (2004) · p. 5-1 · Aerodynamic size range and smaller particles detected by light scattering."). The particle might register by scattering light. Without independent evidence that its apparent diameter lies in the timed range, we would stop here.

<a id="theory-10.8.2-p29"></a>
None of the evidence above completes this test for irregular or porous particles. Latex checks spheres near the reference density. ARM's density and the dust's shape factor were both fitted with APS data. The numbers for A and B check the calculation. Instrument accuracy needs its own measurement.

> For equal drag coefficients, the heavier particle settles faster and takes longer to catch up with accelerating air. To read a size from the time, match the entry speed, flow and planes to the calibration and check that one particle made both signals. With known charge and the same linear drag in both measurements, paired mobility and aerodynamic diameters give mass. Several shapes can still fit.

<a id="theory-10.8.2-p30"></a>
A settles eight times as fast as B, yet takes only 16 µs longer between the planes. The speed gap shrinks as each particle catches up. The same lag can do more than delay a particle. If the air turns sharply in front of a plate, A is more likely than B to keep going and strike it. The next section uses that to [collect particles by size](impactors-cyclones-and-electrical-collection-stages.md#theory-10.9-p1), and asks how sharp the cut can be.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="decarlo"></a>
[1] Peter F. DeCarlo et al. (2004). “Particle Morphology and Density Characterization by Combined Mobility and Aerodynamic Diameter Measurements. Part 1: Theory.” *Aerosol Science and Technology* 38, 1185–1205. [doi:10.1080/027868290903907](https://doi.org/10.1080/027868290903907). [Author copy](https://cires1.colorado.edu/jimenez/Papers/DeCarlo_AST_2004_Published.pdf). P. 1187, p. 1190, Eqs. 24–25, p. 1191, Eqs. 26–29, p. 1192, and pp. 1197–1198, Eqs. 38–40. For the APS corrections it cites earlier papers that we have not read. Return to [mobility diameter](#theory-10.8.1-p2), [aerodynamic diameter](#theory-10.8.1-p15), [effective density](#theory-10.8.2-p1), [sealed internal voids](#theory-10.8.2-p5) or [faster flow](#theory-10.8.2-p14).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §9.2.1, p. 371, pp. 372–373, Eqs. 9.33–9.38, and p. 389, Eq. 9.103. Return to [response time](#theory-10.8.1-p3), [the shape factor](#theory-10.8.2-p5) or [the limit of proportional drag](#theory-10.8.2-p14).

<a id="tsi"></a>
[3] TSI Incorporated (January 2004). *Model 3321 Aerodynamic Particle Sizer Spectrometer Instruction Manual*, P/N 1930092, Rev. E. [Copy hosted by NOAA](https://downloads.psl.noaa.gov/psd3/cruises/CAPRICORN_2016/Investigator/CAPRICORN/CAPRICORN_Aerosols/Manuals/APS%203321%20manual.pdf). Pp. 1-3, 5-1 to 5-3, 5-6 to 5-10 and C-26. Later revisions exist, which we have not read. Return to [the beams](#theory-10.8.2-p13), [the event classes](#theory-10.8.2-p18), [overlapping particles](#theory-10.8.2-p20) or [the lower limit](#theory-10.8.2-p28).

<a id="pfeifer"></a>
[4] Sascha Pfeifer et al. (2016). “Intercomparison of 15 aerodynamic particle size spectrometers (APS 3321): uncertainties in particle sizing and number size distribution.” *Atmospheric Measurement Techniques* 9, 1545–1551. [doi:10.5194/amt-9-1545-2016](https://doi.org/10.5194/amt-9-1545-2016). Pp. 1547–1549, Figs. 3–4. Return to [the latex check](#theory-10.8.2-p16).

<a id="arm"></a>
[5] A. Singh, D. Campos and T. Subba (August 2026). *Aerodynamic Particle Sizer (APS) Instrument Handbook*. [DOE/SC-ARM-TR-343](https://www.osti.gov/biblio/3628757). U.S. Department of Energy, Atmospheric Radiation Measurement user facility. Pp. 2–5. Return to [the lowest channel](#theory-10.8.2-p19).

<a id="merged"></a>
[6] J. E. Shilling and M. S. Levin (December 2023). *Scanning Mobility Particle Sizer (SMPS) Aerodynamic Particle Sizer (APS) Merged Size Distribution (mergedsmpsaps) Value-Added Product Report*. DOE/SC-ARM-TR-294. [OSTI record](https://www.osti.gov/biblio/2234267). Pp. 1–3. Step 9 converts the diameters without a slip ratio and penalizes trials with fewer than three overlapping bins. The note after step 16 says this sets a floor near 1500 kg m⁻³ for these ranges and bins. Return to [the fitted density](#theory-10.8.2-p23) or [the overlap rule](#theory-10.8.2-p24).

<a id="kaaden"></a>
[7] N. Kaaden et al. (2009). “State of mixing, shape factor, number size distribution, and hygroscopic growth of the Saharan anthropogenic and mineral dust aerosol at Tinfou, Morocco.” *Tellus B* 61, 51–63. [doi:10.1111/j.1600-0889.2008.00388.x](https://doi.org/10.1111/j.1600-0889.2008.00388.x). Pp. 53–54, Eqs. 2–4, and p. 56, Figs. 4–5. Return to [Saharan dust](#theory-10.8.2-p25).

<a id="gysel"></a>
[8] M. Gysel et al. (2011). “Effective density of Aquadag and fullerene soot black carbon reference materials used for SP2 calibration.” *Atmospheric Measurement Techniques* 4, 2851–2858. [doi:10.5194/amt-4-2851-2011](https://doi.org/10.5194/amt-4-2851-2011). [Supplement](https://amt.copernicus.org/articles/4/2851/2011/amt-4-2851-2011-supplement.zip), Table S1. Return to [the weighed soot](#theory-10.8.2-p28).
