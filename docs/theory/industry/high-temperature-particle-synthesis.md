---
theorySection: true
theorySymbols:
  N: local-spheres-per-gas-volume@theory-18.2.1-p5
  d: local-grain-diameter@theory-18.2.1-p6
  ρ: local-solid-density@theory-18.2.1-p6
  T: local-temperature@theory-18.2.1-p6
  k: local-boltzmann-constant@theory-18.2.1-p6
  K: local-collision-kernel@theory-18.2.1-p6
  π: local-circle-constant@theory-18.2.1-p6
  t: local-time@theory-18.2.1-p7
  m: local-sphere-mass@theory-18.2.1-p6
  V: local-solid-volume@theory-18.2.2-p3
  A: local-geometric-area@theory-18.2.2-p3
  n: local-grains-per-cluster@theory-18.2.2-p7
  x: local-excess-area-left@theory-18.2.2-p10
  τ: local-relaxation-time@theory-18.2.2-p10
description: Follow two touching silica spheres through cooling to see why grains stop growing while the clusters they belong to keep collecting more of them.
---

# 18.2 High-temperature particle synthesis

<a id="theory-18.2"></a>
<a id="theory-18.2-fig1"></a>
![Eight 10 nm spheres touching in one open cluster are compared with one fully fused 20 nm sphere with the same solid volume. Bars show geometric surface area falling by half, from 2,513 to 1,257 nm².](../../images/high-temperature-particle-synthesis/toc.svg)

<a id="theory-18.2-p1"></a>
In one experiment, silica particles made in a hot tube formed chains and clumps of tiny spheres. A second furnace then *reheated* them. Between furnace settings of 900 and 1,750 °C, the average sphere went from about 10 to 40 nanometers (nm, billionths of a meter) across. The average diameter reported for a whole cluster fell from about 66 to 50 nm [[1]](#shekar "Shekar et al. (2010) · Fig. 7, printed p. 19, PDF p. 21 · Rounded readings of the experimental points, which the authors take from Seto et al. (1997)."). That second number is the diameter of a sphere standing in for the cluster, not the length of a chain. Shekar and colleagues explain both changes by fusion. As neighboring spheres merge, an open cluster draws in.

<a id="theory-18.2-p2"></a>
Now take a different case, in which the gas *cools* while its particles go on colliding. When two of them stick and travel on as one airborne particle, that is *aggregation*. The spheres inside such a cluster are its *primaries*, or grains. **What sets primary size when aggregation continues during cooling?** Follow two 10 nm silica spheres that touch 1 millisecond (ms) before the gas cools, and two more that touch just after. In our worked example the first pair loses 89% of the surface that fusing could remove, and the second pair almost none. If no new solid arrives, the size of the grains reflects how hot their contacts were, and for how long. The number of grains in a cluster also records the meetings that came later.

## Knowledge graph

<a id="theory-18.2-fig2"></a>
<img src="../../images/high-temperature-particle-synthesis/graph.svg" width="360" alt="Why small grains build big clusters. For 10 nm silica spheres at 10¹⁶ per cubic meter, cooling from 1500 to 1200 K raises the contact relaxation time from 0.45 to 64,000 ms. The collision wait of a separate sphere rises only from 33 to 37 ms. Smoothing starts only after contact. Grain size affects both times. Hot contacts can smooth into one sphere. Cool grains can stay 10 nm across as two eight-grain clusters join. At equal solid volume, eight touching grains have 2,513 nm² of geometric surface and a fully fused 20 nm sphere has 1,257 nm². Cluster width alone cannot tell the area. After 10 ms at 1200 K, the pair that touched 1 ms before cooling has 11% of its excess area left. The pair that touched just after cooling retains nearly all of it. The outlines illustrate the difference. The calculation gives area, not shape.">

<a id="theory-18.2-p3"></a>
Start with the two clocks at the top of the map. *Contact relaxation* is the time scale on which touching grains smooth into each other. The *collision wait* is the average time before one separate sphere meets another. We give gas temperatures in kelvins (K), which are degrees Celsius plus 273, so 1500 K is about 1,227 °C. Take a gas at 1200 K instead, and the first clock goes from less than a millisecond to 64,000 ms, about a minute. The second hardly moves. So in the cooler gas, 10 nm grains keep arriving but almost stop merging.

<a id="theory-18.2-p4"></a>
The two clocks act on different things. Fusing changes the grain, on the left. Meeting changes the cluster, on the right, where the white grains have just joined and the brackets mark the width as drawn. A larger grain also fuses more slowly, even if the gas stays hot. Below them, two shapes hold the same solid, yet one has twice the surface, and a cluster’s width cannot tell you which you have. The bottom box follows our two pairs. *Excess area* is the surface a pair would lose if it fused completely, so losing 89% of it leaves the 11% shown. (Each box has its own drawing scale. The rounded outline of the early pair is a sketch, because we calculate its area and not its shape.) We take the meeting clock first.

<a id="theory-18.2.1"></a>
## 18.2.1 Nucleation and hot residence

### When does a particle begin?

<a id="theory-18.2.1-p1"></a>
In the [dryer](industrial-sprays-and-drying.md#theory-18.1.2-p36), we could start by counting drops. Where should the count begin when the solid forms from vapor? A silicon-bearing vapor enters a hot tube and reacts. Three events follow. First, the reactions make *molecules* that can condense. Next, some of those molecules join into a particle that lasts, which is [*nucleation*](../dynamics/nucleation-survival.md#theory-5.1-p1). Later, that particle *meets* another. The gas may have been hot for some time before the third event.

<a id="theory-18.2.1-p2"></a>
The second event is partly a choice. The silica model we use below counts a pair of joined silicic acid molecules as its first particle [[1]](#shekar "Shekar et al. (2010) · §3.2, printed pp. 14–15, PDF pp. 16–17, Eqs. 17–18 · Inception from two silicic acid molecules, treated as a coagulation event."). We start later, with a cloud of separate 10 nm spheres whose size, concentration and composition we choose.

<a id="theory-18.2.1-p3"></a>
Suppose that a parcel of gas spends 50 ms at 1500 K and then cools. Spheres present 10 ms after it enters have 40 ms of heat left. Spheres that appear at 40 ms have 10 ms. The tube is the same, but the *hot residence* of the particles is not, because their clock starts when they do.

### How long until two spheres meet?

<a id="theory-18.2.1-p4"></a>
Is 10 ms long enough to meet anyone? That depends on how many spheres are there to meet, and a formation rate alone cannot say. Start with particle-free gas at fixed volume. Suppose $10^{18}$ new spheres appear in each cubic meter every second, with no losses or collisions during that interval. After 10 ms the gas holds $10^{16}$ spheres per cubic meter. After 40 ms it holds $4\times10^{16}$. The *rate* is the same, but the *concentration* is four times as high, so the next meeting comes sooner.

<a id="theory-18.2.1-p5"></a>
So tag one sphere and let it fly through a gas that already holds $N$ spheres per cubic meter. We take $N=10^{16}$ and keep it fixed. That is our choice, not a value from the experiment. We also assume the *free molecular* limit for particle collisions, in which each sphere travels nearly straight over the last few diameters of an encounter.

<a id="theory-18.2.1-p6"></a>
The tagged sphere touches any other whose center comes within one diameter $d$ of its own, so it sweeps a circular target of area $\pi d^2$, where $\pi\approx3.14$. For 10 nm that is 314 nm². Multiply by the average *relative* speed of two spheres to get the volume swept per second, the *collision kernel* $K$, in m³/s. (The upright K after a number is still the kelvin.) The speed rises with absolute temperature $T$ and falls with the mass of each sphere, $m=\rho\pi d^3/6$, where $\rho$ is the density of the solid. The Boltzmann constant $k$ converts temperature to energy. For equal spheres that always stick, the kernel and the mean wait $t_\text{meet}$ are [[2]](#sp "Seinfeld & Pandis (2016) · §13.3.1.3, p. 550, Eq. 13.53 · The source gives the kernel for equal spheres. We use it to calculate the mean wait.")

<a id="theory-18.2.1-eq1"></a>
[Equation 18.2.1.1](#theory-18.2.1-eq1)

$$
K=4\sqrt{\frac{6kT\,d}{\rho}},
\qquad
t_\text{meet}=\frac{1}{KN}.
$$

<a id="theory-18.2.1-p7"></a>
Take $\rho=2{,}200$ kg/m³ and 1500 K. The relative speed is 9.6 m/s, $K$ is $3.01\times10^{-15}$ m³/s, and the tagged sphere waits **33 ms** on average. Let $t$ be the time since we began to watch. With $N$ fixed, the chance that it has met another by then is $1-e^{-t/t_\text{meet}}$, which is 70% after 40 ms but only 26% after 10 ms. A late start leaves most spheres still alone when cooling begins.

<a id="theory-18.2.1-p8"></a>
How much does temperature matter? Speed goes as the square root of $T$, so at the *same size and the same $N$* the wait is 37 ms at 1200 K. That is the case we use from here on. A real gas held at constant pressure shrinks as it cools, which crowds the spheres by 25% and brings the wait down to 30 ms. Either way, cooling does not stop the meetings.

<details class="theory-proof">
<summary>Show full derivation · From a swept volume to a wait</summary>

<a id="theory-18.2.1-p9"></a>
Two spheres of mass $m$ in thermal motion have the mean relative speed of a single body with half that mass. Multiply it by the target area.

<a id="theory-18.2.1-eq2" tabindex="-1"></a>
[Equation 18.2.1.2](#theory-18.2.1-eq2) · Target area times relative speed

$$
\begin{aligned}
K&=\pi d^2\sqrt{\frac{8kT}{\pi(m/2)}}\\[5pt]
&=4d^2\sqrt{\frac{\pi kT}{m}}
=4\sqrt{\frac{6kT\,d}{\rho}}.
\end{aligned}
$$

<a id="theory-18.2.1-p10"></a>
**Check the units.** Energy over mass is a speed squared, so the first line is an area times a speed, in m³/s. For $d=10$ nm at 1500 K, $m=1.15\times10^{-21}$ kg and the speed is 9.57 m/s.

<a id="theory-18.2.1-p11"></a>
In a gas of fixed $N$, the chance of a meeting in the next instant is the same however long the sphere has waited. The share still alone after a time $t$ is then $e^{-KNt}$, with mean wait $1/(KN)$. At 40 and 10 ms it is 0.30 and 0.74.

</details>

### One sphere’s wait is not the cloud’s

<a id="theory-18.2.1-p12"></a>
Has the number of airborne particles halved after 33 ms? No, for two reasons. Each collision involves *two* particles but lowers the count by only one. And as spheres pair up, fewer partners remain. If every pair in a closed cloud kept the same kernel, the count would [halve after $2/(KN_0)$](../dynamics/coagulation-statistics.md#theory-5.2.1-eq1), where $N_0$ is the starting count per cubic meter. That is 67 ms, twice the first wait.

<a id="theory-18.2.1-p14"></a>
Real clusters depart from a constant kernel, since an open cluster is larger and heavier than one grain. [Equation 18.2.1.1](#theory-18.2.1-eq1) covers only the first meetings of separate spheres, and it gives the *chance* of a contact. From here on we *prescribe* the contact and choose the moment our two spheres touch. Halve $N$ and every wait doubles, but a pair that has already touched smooths exactly as before. How does it smooth?

<a id="theory-18.2.2"></a>
## 18.2.2 Sintering and aggregate area

### Touching is not fusing

<a id="theory-18.2.2-p1"></a>
Two spheres collide and stick. The gas now carries one particle instead of two, but nothing has happened yet to the solid. Hot silica then moves toward the contact and a neck fills in. This smoothing is *sintering*. Taken to the end it gives one larger sphere, which is *full coalescence*, but it may stop anywhere on the way.

<a id="theory-18.2.2-p2"></a>
We follow solid that only collides, sticks and sinters. For now, no vapor condenses or reacts on the grains, none evaporates and nothing breaks. The grains contain no voids. Then the solid volume is fixed and the surface area can only fall. How far?

<a id="theory-18.2.2-p3"></a>
Take the eight spheres in the opening picture. Let $V$ be the solid volume and $A$ the *geometric area*, the outside surface of the idealized shape. The two ends compare like this.

| Same solid, 4,189 nm³ | Eight touching spheres | One fused sphere |
| --- | ---: | ---: |
| Grain diameter | 10 nm | 20 nm |
| Geometric area | 2,513 nm² | 1,257 nm² |
| Area per gram | 273 m² | 136 m² |

<a id="theory-18.2.2-p4"></a>
Complete fusion would halve the area, though eight such spheres may never get that far. Solid volume alone cannot tell the two shapes apart, but volume divided by area can.

<a id="theory-18.2.2-eq1"></a>
[Equation 18.2.2.1](#theory-18.2.2-eq1)

$$
d_\text{area}=\frac{6V}{A}.
$$

<a id="theory-18.2.2-p5"></a>
For equal spheres that touch at points, $d_\text{area}$ is the grain diameter, here 10 nm. For one sphere it is the sphere’s own diameter, here 20 nm. Otherwise it is only an average. Touch a 10 nm sphere to a 20 nm one and $d_\text{area}$ is 18 nm, a size that neither grain has, though neither has grown.

### Why joining leaves the grain size alone

<a id="theory-18.2.2-p6"></a>
Now two *identical* open eight-grain clusters, the *parents*, collide and stick at a point. Their volumes add, and so do their areas. The joined cluster has 16 grains and the same ratio $V/A$ as each parent, so $d_\text{area}$ stays at 10 nm. *Meeting adds grains. Only fusing makes them larger*, as long as no new solid arrives.

<a id="theory-18.2.2-p7"></a>
What did change is the size of the whole cluster, and there are several ways to state it. A *mobility* diameter is that of the sphere that drags through the gas in the same way. A *collision* diameter describes the target the cluster offers to others. The silica model estimates the second as $d_\text{area}\,n^{1/1.8}$, where $n$ is the number of grains and 1.8 is an assumed measure of how openly they are packed [[1]](#shekar "Shekar et al. (2010) · printed p. 16, PDF p. 18, Eq. 24 · Collision diameter from volume, area, grain count and an assumed fractal dimension of 1.8.").

| Cluster | Grains | $6V/A$ | Collision diameter |
| --- | ---: | ---: | ---: |
| Each parent | 8 | 10 nm | 32 nm |
| Joined | 16 | 10 nm | 47 nm |

<a id="theory-18.2.2-p8"></a>
The last column comes from the model’s assumed packing, not from an instrument or from the brackets on the map. Geometric area is an idealization too. If area is measured by letting a gas coat the surface, necks and closed gaps can hide some of it.

### One contact, two histories

<a id="theory-18.2.2-p9"></a>
Return to the pair. Before fusing, two 10 nm spheres have 628 nm² of surface. Fused into one sphere of 12.6 nm they would have 499 nm². The difference, about 130 nm², is the *excess* area. It is only a fifth of the total, and it is all that sintering can remove.

<a id="theory-18.2.2-p10"></a>
A common model lets the excess decay at a rate proportional to what is left [[1]](#shekar "Shekar et al. (2010) · printed pp. 16–17, PDF pp. 18–19, Eq. 26 · Exponential decay of excess surface for each pair of neighboring primaries."). Let $x$ be the fraction of the initial excess that remains, and $\tau$ the *relaxation time*, which depends on temperature. After a time $\tau$ at constant temperature, 37% is left. Now restart the clock and count the time $t$ from the moment the two spheres *touch*. Heat that the gas had before then does nothing for this contact. If the temperature changes on the way, the contributions of each short interval add up:

<a id="theory-18.2.2-eq2"></a>
[Equation 18.2.2.2](#theory-18.2.2-eq2)

$$
x=\exp\!\left(-\int\frac{dt}{\tau}\right).
$$

<a id="theory-18.2.2-p11"></a>
For $\tau$ we borrow a formula that Shekar and colleagues fitted to the furnace data in our opening paragraph [[1]](#shekar "Shekar et al. (2010) · printed pp. 17–18, PDF pp. 19–20, Eqs. 27–30 and Table 3 · Sintering time and its three parameters, fitted to average grain and cluster diameters from Seto et al. Shekar credits the formula to Tsantilis et al."). With $d_\text{small}$ the diameter of the *smaller* of two touching grains, in meters, and $T$ in kelvins, it gives a time in seconds:

<a id="theory-18.2.2-eq3"></a>
[Equation 18.2.2.3](#theory-18.2.2-eq3)

$$
\begin{aligned}
\tau&=\left(1.16\times10^{-16}\right)d_\text{small}\\[3pt]
&\quad{}\times\exp\!\left[\frac{1.27\times10^{5}}{T}\left(1-\frac{4.4\times10^{-9}}{d_\text{small}}\right)\right].
\end{aligned}
$$

<a id="theory-18.2.2-p12"></a>
The three constants belong to this fit. In order, their units are seconds per meter, kelvins and meters. Below 4.4 nm the model fuses grains at once. For our 10 nm pair, $\tau$ is 0.45 ms at 1500 K and 64 s at 1200 K. Compare the waits of 33 and 37 ms at our fixed $N$.

<a id="theory-18.2.2-fig1"></a>
<img src="../../images/high-temperature-particle-synthesis/clocks.svg" width="360" alt="Time on a logarithmic axis against temperature from 1200 to 1800 K, for 10 nm silica spheres at a fixed 10¹⁶ per cubic meter. The solid line, the mean wait of one sphere for an encounter, is almost flat, from 0.037 s to 0.030 s. The dashed line, the time for a contact’s excess area to fall to 1/e in the Shekar fit, drops steeply from 64 s at 1200 K to 4.5 × 10⁻⁴ s at 1500 K and 1.7 × 10⁻⁷ s at 1800 K. The curves cross near 1370 K, only for these chosen inputs.">

**Figure 18.2.2.1.** Two reference times for 10 nm silica spheres. Each labeled step up the time axis is a factor of 100. The solid line is the mean wait of one sphere from [Equation 18.2.1.1](#theory-18.2.1-eq1), if every encounter sticks. The dashed line is the relaxation time from the [fitted formula](#theory-18.2.2-eq3). Every point is a separate calculation at a fixed temperature, so the lines do not trace a cooling particle.

<a id="theory-18.2.2-p32"></a>
The lines cross near 1370 K, but grains do not stop fusing there. At 1400 K, on the hot side, a 10 nm contact still keeps 93% of its excess after 1 ms. And with ten times fewer spheres per cubic meter the crossing moves to about 1315 K, although the contact itself is unchanged.

<a id="theory-18.2.2-p13"></a>
Now cool the gas. To keep the arithmetic plain, we invent a sudden drop from 1500 to 1200 K, followed by 10 ms at 1200 K. The *early* pair touches 1 ms before the drop, the *late* pair just after it. Each pair is alone, with no further collisions or added solid. As the silica model does, keep $d_\text{small}$ at 10 nm and the final sphere’s area fixed while the contact smooths. In the table, area lost is a share of the *whole* starting surface.

| Pair | Time at 1500 K | Excess left | Area lost | $6V/A$ |
| --- | ---: | ---: | ---: | ---: |
| Early | 1 ms | 11% | 18% | 12.2 nm |
| Late | none | 99.98% | under 0.01% | 10.0 nm |

<a id="theory-18.2.2-p14"></a>
Both pairs end at the same temperature with the same solid. A millisecond of hot contact made the difference. The early pair lost **89% of its excess** area, but only **18% of its total** area, because most of the surface was never removable. Its $6V/A$ rose to 12.2 nm. That number restates volume and area. It is not a width to look for in an image, nor a new $d_\text{small}$ for the fit.

<a id="theory-18.2.2-p37"></a>
Is the early pair one grain yet? Not in this model, which replaces a pair by a single grain once about 4% of the excess is left [[1]](#shekar "Shekar et al. (2010) · Eq. 25 and the criterion after Eq. 27, printed pp. 16–17, PDF pp. 18–19 · Model rule for replacing a pair once its sintering level exceeds 0.95."). At a steady temperature, reaching 4% takes about $3.2\,\tau$, or 1.46 ms for our pair at 1500 K, and the early pair had only 1 ms. Once a pair is replaced, its decay formula no longer applies. The new grain has its own size and clock.

<details class="theory-proof">
<summary>Show full derivation · Excess area through a change of temperature</summary>

<a id="theory-18.2.2-p15"></a>
Write $A_\text{open}$ for the area of the two separate spheres and $A_\text{fused}$ for that of one sphere with their volume. The model says that the excess shrinks in proportion to itself.

<a id="theory-18.2.2-eq4" tabindex="-1"></a>
[Equation 18.2.2.4](#theory-18.2.2-eq4) · Decay toward a fixed target

$$
\begin{aligned}
\frac{dA}{dt}&=-\frac{A-A_\text{fused}}{\tau},\\[5pt]
x&=\frac{A-A_\text{fused}}{A_\text{open}-A_\text{fused}},
\qquad
\frac{dx}{dt}=-\frac{x}{\tau}.
\end{aligned}
$$

<a id="theory-18.2.2-p16"></a>
Integrate from first contact, where $x=1$, to get [Equation 18.2.2.2](#theory-18.2.2-eq2). This needs a target that does not move, so it holds for one isolated pair. For the early pair, with the areas from the spheres,

<a id="theory-18.2.2-eq5" tabindex="-1"></a>
[Equation 18.2.2.5](#theory-18.2.2-eq5) · The early pair

$$
\begin{aligned}
x&=\exp\!\left(-\frac{1\ \text{ms}}{0.453\ \text{ms}}-\frac{10\ \text{ms}}{63{,}600\ \text{ms}}\right)=0.110,\\[5pt]
A&=499+0.110\times130=513\ \text{nm}^2.
\end{aligned}
$$

<a id="theory-18.2.2-p17"></a>
**Check two limits.** With no hot time and little cool time, $x$ stays near 1 and the pair keeps its area. With a hot time much longer than $\tau$, $x$ would go to zero, but the [replacement rule](#theory-18.2.2-p37) stops the calculation first. The model multiplies $1-x$ by the ratio of final sphere area to current area. This is its *sintering level*, and a pair is replaced when the level exceeds 0.95. For equal grains the level reaches 0.95 at $x=0.040$, where $0.96\times499/(499+0.04\times130)$ is about 0.95. Since $-\ln 0.040$ is about 3.2, that takes $3.2\,\tau$ at fixed temperature.

</details>

The program first compares the clocks. It needs only standard Python.

```python
import math

boltzmann_constant = 1.380649e-23  # J/K
solid_density = 2200.0  # kg/m³, assumed
number_concentration = 1e16  # spheres per m³ of gas, assumed and held fixed


def encounter_time(temperature, diameter):
    """Mean wait of one sphere among equal spheres, in seconds."""
    kernel = 4 * math.sqrt(
        6 * boltzmann_constant * temperature * diameter / solid_density
    )
    return 1 / (kernel * number_concentration)


def relaxation_time(temperature, diameter):
    """Silica fit of Shekar et al. (2010), in seconds. Needs d > 4.4 nm."""
    if diameter <= 4.4e-9:
        raise ValueError("Use grains larger than 4.4 nm for this example.")
    exponent = 1.27e5 / temperature * (1 - 4.4e-9 / diameter)
    return 1.16e-16 * diameter * math.exp(exponent)


diameter = 10e-9  # m
for temperature in (1200, 1500, 1800):  # K
    meet = encounter_time(temperature, diameter)
    relax = relaxation_time(temperature, diameter)
    print(f"{temperature} K: meet {meet * 1e3:.0f} ms, relax {relax * 1e3:.2g} ms")
```

```text
1200 K: meet 37 ms, relax 6.4e+04 ms
1500 K: meet 33 ms, relax 0.45 ms
1800 K: meet 30 ms, relax 0.00017 ms
```

Run the next block after the first. It follows two *equal, isolated* grains from first touch, and it stops when the model would replace them.

```python
fused_ratio = 2 ** (-1 / 3)  # area of one fused sphere / area of two equal grains
# Excess left when the sintering level reaches 0.95, for equal grains only
excess_at_replacement = 0.05 * fused_ratio / (0.95 + 0.05 * fused_ratio)


def follow_pair(history, diameter):
    """Return excess left or seconds to replacement, with None for the other."""
    excess, elapsed = 1.0, 0.0
    for temperature, duration in history:  # kelvin, seconds
        relaxation = relaxation_time(temperature, diameter)
        next_excess = excess * math.exp(-duration / relaxation)
        if next_excess < excess_at_replacement:
            wait = relaxation * math.log(excess / excess_at_replacement)
            return None, elapsed + wait  # stop here, the pair is gone
        excess = next_excess
        elapsed += duration
    return excess, None


def report(name, history, diameter):
    excess, replaced_at = follow_pair(history, diameter)
    if replaced_at is not None:
        print(f"{name}: one grain after {replaced_at * 1e3:.2f} ms, stop")
        return
    open_area = 2 * math.pi * diameter**2
    area = open_area * (fused_ratio + excess * (1 - fused_ratio))
    print(f"{name}: two grains, {excess:.2%} of excess left, {area * 1e18:.0f} nm²")


early = [(1500, 1e-3), (1200, 10e-3)]
late = [(1200, 10e-3)]
report("early", early, 10e-9)
report("late", late, 10e-9)
```

```text
early: two grains, 10.98% of excess left, 513 nm²
late: two grains, 99.98% of excess left, 628 nm²
```

<a id="theory-18.2.2-p34"></a>
**Try it.** Give the early pair 2 ms at 1500 K instead of 1 ms. What should the program say? Then let the gas cool *gradually*, as real gases do. Suppose the fall from 1500 to 1200 K takes 3 ms at a steady rate, and a pair touches just as it begins. Split the fall into 300 steps, take the temperature at the middle of each, and add the same 10 ms at 1200 K.

```python
report("2 ms hot", [(1500, 2e-3), (1200, 10e-3)], 10e-9)
ramp = [(1499.5 - step, 1e-5) for step in range(300)]  # 1 K per 0.01 ms
report("3 ms ramp", ramp + [(1200, 10e-3)], 10e-9)
```

```text
2 ms hot: one grain after 1.46 ms, stop
3 ms ramp: two grains, 51.11% of excess left, 565 nm²
```

<a id="theory-18.2.2-p35"></a>
With 2 ms of heat the pair becomes one grain before the gas cools. Decay alone would have reported 1.2% of the excess left on a pair that no longer exists. The gradual ramp does less than one millisecond held at 1500 K, and nearly all of its smoothing comes in the first millisecond. A pair that touches in the last one keeps more than 99.9% of its excess. For a real reactor we need the temperature at every moment after the touch.

### Size moves the clock both ways

<a id="theory-18.2.2-p18"></a>
**Try it.** Give the *early* history to two 12.6 nm grains, each the size of one fully fused pair. Give the *late* history to two 8 nm grains. Which pair becomes one grain?

```python
report("12.6 nm, early", early, 12.6e-9)
report("8 nm, late", late, 8e-9)
```

```text
12.6 nm, early: two grains, 99.92% of excess left, 997 nm²
8 nm, late: one grain after 1.44 ms, stop
```

<a id="theory-18.2.2-p19"></a>
The hot millisecond that nearly fused two 10 nm grains barely touches two of 12.6 nm, whose $\tau$ at 1500 K is 1.2 s, not 0.45 ms. So a grain can stop growing because the gas cools, or because it has become too large to fuse in the time left. That is why the eight-sphere picture is no forecast.

<a id="theory-18.2.2-p36"></a>
The 8 nm pair becomes one grain in the *cool* gas. At 1200 K its $\tau$ is 0.45 ms, which happens to match 10 nm grains at 1500 K. This is a step in a model, not an observed sphere, but it shows that 1200 K does not stop fusion in general. It leaves *10 nm* contacts nearly unchanged over these 10 ms.

<a id="theory-18.2.2-p20"></a>
In a mixed cloud the *smaller* partner sets $\tau$. If a 12.6 nm grain meets a leftover 10 nm sphere at 1500 K, the clock is back to 0.45 ms. Each new contact starts its own count. Grain size is settled only when no contact, old or new, will smooth much in the time that remains.

<a id="theory-18.2.2-p21"></a>
Hold our 10 nm grains at 1200 K for a full second. A contact loses only 1.6% of its excess, while at our fixed $N$ the first wait for a meeting is 37 ms. Clusters gain grains whose size hardly changes.

### When new solid arrives

<a id="theory-18.2.2-p22"></a>
So far the amount of solid has stayed the same. Leftover vapor changes that only if it *deposits*. Let enough condense or react at 1200 K to lay 1 nm of silica on a separate 10 nm sphere. It is now 12 nm across, with 73% more solid, and it grew in cool gas with no contact and no fusing.

### Back to the furnace

<a id="theory-18.2.2-p23"></a>
The original study behind our opening result sent silica and titania clusters through a heated tube. It sized the clusters by their drift in an electric field, which gives a mobility diameter, and imaged collected grains in an electron microscope [[3]](#seto "Seto et al. (1997) · abstract only · Heated pipe, differential mobility analyzer, condensation nucleus counter, thermophoretic sampling and transmission electron microscopy."). Our rounded readings come from the later modeling paper, whose simulation forms silica at 900 °C and reheats it. Here are three of the six settings, with average diameters from the experiment and the fitted model [[1]](#shekar "Shekar et al. (2010) · Fig. 7, printed p. 19, PDF p. 21 · Experimental markers and fitted curve for the reheating comparison."). The middle row, 1,500 °C, is 1773 K, far hotter than our 1500 K.

| °C | Grain, data | Grain, model | Cluster, data | Cluster, model |
| ---: | ---: | ---: | ---: | ---: |
| 900 | 10 nm | 10 nm | 66 nm | 68 nm |
| 1,500 | 14 nm | 19 nm | 63 nm | 55 nm |
| 1,750 | 40 nm | 31 nm | 50 nm | 43 nm |

<a id="theory-18.2.2-p24"></a>
Fusing explains both trends in the data, and the authors describe the particles at 1,750 °C as nearly spherical [[1]](#shekar "Shekar et al. (2010) · printed p. 21, PDF p. 23, and Fig. 11, printed p. 22, PDF p. 24 · Authors’ description of particle shape at 1750 °C."). But three things keep this table from testing our cooling story. The first is *selection*. Each row averages many particles and does not follow one cluster. If broad, open clusters were lost more often at the hotter settings, both averages could shift with no cluster changing. We have no evidence that this happened. Measuring grain and cluster sizes together at the inlet and outlet, deposits included, would test it.

<a id="theory-18.2.2-p25"></a>
The second is what “cluster diameter” means. The paper labels it a *collision* diameter, and when it compares size distributions it assumes that the measured mobility diameter is the same thing [[1]](#shekar "Shekar et al. (2010) · printed p. 21, PDF p. 23 · Stated assumption for the comparison of size distributions in Fig. 10."). Nor can we divide one average by the other to count the grains in a cluster.

<a id="theory-18.2.2-p26"></a>
The third is the fit. Its three constants were chosen to match these very averages, so agreement is no independent test. Even so, it misses. From the rounded table, the model grain is 5 nm too large at 1,500 °C and 9 nm too small at 1,750 °C. The model cluster is too small at both, by 8 and 7 nm. The paper gives no error bars on these points and no uncertainty for the constants.

<a id="theory-18.2.2-p38"></a>
Would another fit give the same answer? Sander and colleagues used the same experiments, but their two versions disagree on the cutoff for rapid fusion. Table 1 gives 3.5 nm in the preprint and 10.2 nm in the journal [[4]](#sander "Sander et al. (2009) · Preprint 67, PDF pp. 11 and 20, and journal Table 1, p. 984, Eqs. 17–19 · The cutoff differs between editions."). A fresh 10 nm pair falls on opposite sides of those two values. The tables alone cannot tell us which value produced the curves. And their diameter includes more of the neighboring solid as the contact smooths. We hold the diameter fixed and use Shekar’s 4.4 nm cutoff throughout. Our 11% and 99.98% therefore describe one calculation.

### What would test the cooling story?

<a id="theory-18.2.2-p27"></a>
The reheating averages cannot tell us what happens when grains meet *during* cooling. Coal ash does pass through that sequence. Vaporized ash forms new particles that grow by condensation and collisions as the gas cools. Liquid ones can merge into dense spheres. Below the melting point they freeze, and later collisions can build chains of spheres averaging 20 to 30 nm [[5]](#flagan "Flagan & Seinfeld (1988) · §6.1.1, printed p. 361, PDF p. 374, and Fig. 6.3, printed p. 362 · Growth by coagulation and condensation, freezing and chain formation."). But freezing is not the gradual slowing we calculated for silica.

<a id="theory-18.2.2-p28"></a>
So return to our 10 nm silica grains and propose two tests. The first asks whether *collisions alone* leave the area unchanged. Compare samples just after cooling to 1200 K and one second later, each from the same mass of carrier gas. Measure the solid mass, count the airborne particles, and estimate the total geometric area from images of the grains and their contacts. Correct each for wall losses *separately*, because the mass on the walls does not reveal how many particles or how much area went with it. If no new particles form and none break apart, these four cases illustrate what we might see.

| During the cool second | Solid mass | Geometric area | Particle count |
| --- | --- | --- | --- |
| Sticking at points | same | same | falls |
| Smoothing existing contacts alone | same | falls | same |
| Sticking and smoothing | same | falls | falls |
| Sticking with vapor depositing, with or without smoothing | rises | depends on where it lands | falls |

<a id="theory-18.2.2-p29"></a>
For 10 nm grains without new vapor, expect nearly the first row. A fresh pair loses only about 0.3% of its *total* area in that second. If the area, with its loss correction, is good only to 1%, that change cannot be told from none, and smoothing is *unresolved*. A minute would be a different test, since the relaxation time is 64 s. So would a sample rich in 8 nm grains, whose contacts could smooth within milliseconds.

<a id="theory-18.2.2-p33"></a>
The second test asks whether *hot contact time* matters. Start with two samples of the same freshly touching 10 nm pairs, and give one an extra millisecond at 1500 K before cooling. Keep them dilute enough to avoid further collisions and check that the solid mass stays the same. In this model the extra hot time lowers the area per gram by about 18%, even though both samples finish at 1200 K. Separate spheres would make a much weaker test, since at our concentration only about 3% would meet in that millisecond.

<a id="theory-18.2.2-p30"></a>
> Primary size is set by how much relaxation each contact gets along its temperature history, and by any solid that arrives from vapor. In our example two 10 nm spheres that touched a millisecond before the drop from 1500 to 1200 K keep 11% of their excess area after 10 ms in the cooler gas. Two that touched just after keep 99.98%. For 10 nm grains, later meetings there mostly build larger clusters, though smaller grains can still fuse. So a cluster’s width cannot tell us its grain size, and a final temperature cannot tell us when its grains first touched.

<a id="theory-18.2.2-p31"></a>
Here the solid came from vapor, and contact history helped decide whether the *product* is large grains or open clusters of small ones. Some of it ends as *deposits* and some may *escape*, so what we collect need not represent what the furnace made. [Section 18.3](mining-and-mineral-processing.md#theory-18.3) makes fine particles by breaking a large solid instead. [Section 18.4](industrial-collectors-and-emissions-accounting.md#theory-18.4) then asks how much a collector really stops.

[Part IV opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="shekar"></a>
[1] Shraddha Shekar, Markus Sander, Rebecca C. Riehl, Alastair J. Smith, Andreas Braumann and Markus Kraft (2010). *A Novel Pathway for Flame Synthesis of Silica Nanoparticles*. Cambridge Centre for Computational Chemical Engineering, Preprint 86, released 21 December 2010, ISSN 1473-4273. Printed pp. 14–22 (PDF pp. 16–24), Eqs. 17–18 and 24–30, Table 3 and Figs. 7, 10 and 11. Despite the title, the data used here come from a heated-wall reactor, not a flame. The diameters are our readings of Fig. 7, rounded to 1 nm. The figure has no error bars.
Return to [the opening result](#theory-18.2-p1), [the first particle](#theory-18.2.1-p2), [the modeled cluster size](#theory-18.2.2-p7), [the decay of excess area](#theory-18.2.2-p10), [the fitted time](#theory-18.2.2-p11), [the replacement rule](#theory-18.2.2-p37), [the reheating table](#theory-18.2.2-p23), [particle shape](#theory-18.2.2-p24) or [mobility and collision diameters](#theory-18.2.2-p25).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §13.3.1.3, p. 550, Eq. 13.53.
Return to [the collision kernel](#theory-18.2.1-p6).

<a id="seto"></a>
[3] T. Seto, A. Hirota, T. Fujimoto, M. Shimada and K. Okuyama (1997). *Sintering of Polydisperse Nanometer-Sized Agglomerates*. Aerosol Science and Technology 27(3), 422–438. [doi:10.1080/02786829708965482](https://doi.org/10.1080/02786829708965482). We read the abstract only and use it for the methods. We have not checked the holding time, the number of particles or how the averages were formed.
Return to [the furnace study](#theory-18.2.2-p23).

<a id="sander"></a>
[4] M. Sander, R. H. West, M. S. Celnik and M. Kraft (2009). *A Detailed Model for the Sintering of Polydispersed Nanoparticle Agglomerates*. Aerosol Science and Technology 43(10), 978–989. [doi:10.1080/02786820903092416](https://doi.org/10.1080/02786820903092416). Compare the journal’s Table 1 on p. 984 with [Cambridge Preprint 67, Table 1](https://como.ceb.cam.ac.uk/media/preprints/c4e-Preprint-67.pdf#page=20) on printed p. 18 (PDF p. 20). Both versions use an effective diameter in Eqs. 17–19. We have not run either version.
Return to [the earlier fit](#theory-18.2.2-p38).

<a id="flagan"></a>
[5] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice-Hall. ISBN 0133325377. [Caltech record](https://authors.library.caltech.edu/records/ct9b4-4jj24). §6.1.1, printed pp. 361–362 (PDF pp. 374–375), and Fig. 6.3.
Return to [ash chains](#theory-18.2.2-p27).
