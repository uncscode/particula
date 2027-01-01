---
theorySection: true
theorySymbols:
  z: local-height@theory-14.3.1-p3
  t: local-elapsed-time@theory-14.3.1-p3
  c: local-class-charge-density@theory-14.3.1-p3
  i: local-ice-crystals@theory-14.3.1-p3
  g: local-graupel@theory-14.3.1-p3
  u: local-vertical-particle-velocity@theory-14.3.1-p5
  w: local-updraft-speed@theory-14.3.1-p5
  v: local-fall-speed@theory-14.3.1-p5
  j: local-particle-class@theory-14.3.1-p5
  S: local-signed-transfer-rate@theory-14.3.1-p7
  J: local-vertical-charge-flux@theory-14.3.1-p8
  a: local-bottom-height@theory-14.3.1-p8
  b: local-top-height@theory-14.3.1-p8
  C: local-charge-density-magnitude@theory-14.3.1-p9
  f: local-slab-indicator@theory-14.3.1-p9
  E: local-electric-field@theory-14.3.2-p1
  ρ: local-net-charge-density@theory-14.3.2-p1
  ε: local-permittivity@theory-14.3.2-p1
  h: local-horizontal-directions@theory-14.3.2-p4
  ζ: local-integration-height@theory-14.3.2-p4
  W: local-balloon-vertical-speed@theory-14.3.2-p6
  U: local-balloon-horizontal-velocity@theory-14.3.2-p7
description: A balloon enters strong radar echo and the electric field reverses. Can we tell where the ice acquired charge?
---

# 14.3 Storm electricity and mixed-phase structure

<a id="theory-14.3"></a>
<a id="theory-14.3-fig1"></a>
![A balloon rises into a Kansas storm. Arrows show the vertical electric field pointing down lower on the ascent and up higher near strong radar echo. The sketch shows direction only.](../../images/storm-electricity/toc.svg)

<a id="theory-14.3-p1"></a>
A balloon rising through a thunderstorm over western Kansas recorded a downward vertical electric field. As the balloon reached strong radar echo, **the vertical field turned upward**. From the field record and lightning observations, researchers inferred a layer of net positive charge 8–10 km above mean sea level. They also reported hail there. The sign on the hail remains open. **Can the field tell us where the ice acquired charge?** [[1]](#lang "Lang et al. (2004) · p. 1115 and Fig. 8 on p. 1119 · STEPS ascent")

## Knowledge graph

<a id="theory-14.3-p3"></a>
Start with the two invented inflows just above the dark bar. Each brings small ice crystals and *graupel*, pellets grown as droplets freeze onto ice. The signs in the diagram belong to this example.

<a id="theory-14.3-fig2"></a>
<img src="../../images/storm-electricity/graph.svg" width="440" alt="Two inflows each have zero net charge. Neutral crystals and graupel exchange charge locally or already charged particles retain their signs. Both give positive crystals above negative graupel and a downward field in the gap. A precise enough sample of signed charge by type before entry can distinguish these two inflows." />

<a id="theory-14.3-p2"></a>
In [the rain study](precipitation-attribution.md#theory-14.2.2-p11), we needed to know what the wind brought in. Here even an upwind measurement of total charge can miss the difference. In [two invented histories](#theory-14.3.1-p4), the incoming charge sums to zero. Both give [the same later field at every height](#theory-14.3.2-fig1). The histories differ in what each kind of ice carries **on the way in**. In a storm, particles that arrive charged can still exchange charge locally. Can we sample the incoming populations precisely enough to tell the two histories apart?

<a id="theory-14.3.1"></a>
## 14.3.1 Charge separation and updrafts

### What leaves a collision?

<a id="theory-14.3.1-p1"></a>
In a mixed-phase cloud, ice crystals share the air with liquid droplets. The droplets can stay liquid below 0 °C. When these *supercooled* droplets strike ice and freeze onto it, the ice grows by *riming*. Graupel is heavily rimed ice. A small crystal can [strike the growing pellet and bounce away](../clouds/cloud-modification-electrification.md#theory-6.6.2-p14). [[2]](#saunders "Saunders (2008) · §4.1, Figs. 4–5 · droplet capture and crystal rebound")

<a id="theory-14.3.1-p2"></a>
Suppose the departing crystal gains positive charge and the pellet gains an equal amount of negative charge. The [charge on one particle](../properties/electrical-mobility.md#theory-3.6.1-p1) can change while the pair’s total stays fixed. Temperature and liquid water content, the mass of liquid per volume of air, affect which particle gains positive charge. The sign also depends on how fast the two ice surfaces grow relative to each other [[3]](#wh "Wallace & Hobbs (2006) · pp. 253–254 · The relative growth rates of the ice crystal and the riming particle affect the sign of charge transfer."). Reverse the exchange and the same motions can put the opposite sign on top. [[4]](#clouds "Lohmann and Mahrt (2026) · §11.4.4, Fig. 11.19 · polarity and differential motion")

### What enters the updraft?

<a id="theory-14.3.1-p3"></a>
For a calculation independent of Kansas, follow a broad patch of air horizontally. Here $z$ means height, in contrast to the charge number in §3.6. Measure it upward in metres from a fixed level and time $t$ in seconds from entry into the region of possible collisions. At entry, crystals and graupel both fill the same layer from −100 to +100 m. Let $c_i$ and $c_g$ be the signed charges on crystals and graupel per cubic metre of air. Gauss’s law uses charge in a physical volume, so we use actual cubic metres here. Hold air density constant and neglect expansion. Count only these two carriers. The droplets are neutral.

<a id="theory-14.3.1-p4"></a>
Give each history the same ice populations. In one, a brief exchange takes place before the particles move appreciably. In the other, the particles acquired charge earlier and arrive still overlapping. We prescribe that overlap as an incoming condition. Sorting alone cannot give neutral particles a charge. Each pair of numbers below gives **crystals first, graupel second**, in nC/m³ of air. One nanocoulomb is $10^{-9}$ C.

| History | Incoming | Local change | Just after entry |
| --- | ---: | ---: | ---: |
| Neutral inflow | 0, 0 | +1, −1 | +1, −1 |
| Charged inflow | +1, −1 | 0, 0 | +1, −1 |

<a id="theory-14.3.1-p5"></a>
Both histories now start from the same mixture. How far apart will the crystals and graupel move? The air rises at speed $w$. Each kind of ice $j$ falls relative to the air at speed $v_j$, positive downward. Measure its velocity $u_j$ relative to the fixed level, positive upward. Prescribe constant velocities in m/s and assume electric forces have negligible effect on them. After entry, neglect mixing, changes of particle type, further charge exchange and discharges. The two populations start with the same centre height. After time $t$ their centres differ in height by

<a id="theory-14.3.1-eq1" tabindex="-1"></a>
[Equation 14.3.1.1](#theory-14.3.1-eq1)

$$
\begin{aligned}
u_j &= w-v_j,\\
z_i-z_g &= (u_i-u_g)t=(v_g-v_i)t.
\end{aligned}
$$

<a id="theory-14.3.1-p6"></a>
Take an updraft of 3 m/s. Crystals fall through the air at 1 m/s and graupel at 5 m/s. In 100 s the crystals rise 200 m and the graupel sinks 200 m. **Both histories now have the same two layers, 400 m apart centre to centre.** Multiply each charge density by 200 m of depth. Above each square metre the crystals carry +200 nC and the graupel carries −200 nC. Either way the sum is still zero.

<details class="theory-proof">
<summary>Show full derivation · Where does each sign go?</summary>

<a id="theory-14.3.1-p7"></a>
In a thin slice, the charge of each class changes by inflow minus outflow plus transfer. Let $S$ be the signed rate of transfer to crystals in C/(m³ s). Multiply each class’s signed vertical velocity by its signed charge density to get the upward charge flux. For sinking graupel, −2 m/s times −1 nC/m³ gives +2 nC/(m² s). Keep the patch area fixed and omit side exchange, mixing, conduction, discharges and changes of particle class. Assume the charge has negligible effect on motion. Divide the balance by the slice volume and let its thickness tend to zero.

<a id="theory-14.3.1-eq2" tabindex="-1"></a>
[Equation 14.3.1.2](#theory-14.3.1-eq2) · Separate charge budgets

$$
\begin{aligned}
\partial_t c_i+\partial_z(u_i c_i)&=S,\\
\partial_t c_g+\partial_z(u_g c_g)&=-S.
\end{aligned}
$$

<a id="theory-14.3.1-p8"></a>
Add the two budgets. The transfer terms cancel. Integrate from fixed bottom $a$ to fixed top $b$ in metres. The total upward charge flux $J$ in C/(m² s) can change the inventory between those levels.

<a id="theory-14.3.1-eq3" tabindex="-1"></a>
[Equation 14.3.1.3](#theory-14.3.1-eq3) · Charge per unit area

$$
\begin{aligned}
J&=u_i c_i+u_g c_g,\\
\frac{d}{dt}\int_a^b(c_i+c_g)\,dz&=J(a,t)-J(b,t).
\end{aligned}
$$

<a id="theory-14.3.1-p9"></a>
Let $f(z)$ equal one inside the initial layer and zero outside. Set $C=10^{-9}$ C/m³. For neutral inflow, integrate [the class budgets](#theory-14.3.1-eq2) over an instantaneous exchange with $\int S\,dt=Cf(z)$. For charged inflow the incoming densities already equal $Cf(z)$ and $-Cf(z)$. In both histories $S=0$ thereafter. At constant velocity the density stays fixed along a particle path, so trace each height back to its starting point.

<a id="theory-14.3.1-eq4" tabindex="-1"></a>
[Equation 14.3.1.4](#theory-14.3.1-eq4) · The common solution after entry

$$
\begin{aligned}
c_i(z,t)&=C f(z-u_i t),\\
c_g(z,t)&=-C f(z-u_g t).
\end{aligned}
$$

<a id="theory-14.3.1-p10"></a>
From −500 to +500 m neither class crosses a boundary in the first 100 s. Now double the updraft to 6 m/s. The crystals reach 400–600 m and the graupel reaches 0–200 m. Half the positive layer has passed the top, leaving −100 nC/m² inside. Raising the top to 700 m restores the zero total. A fixed storm volume would also need the charge carried through its sides.

</details>

<a id="theory-14.3.1-p11"></a>
Would a stronger updraft pull the layers farther apart? At 6 m/s both populations rise, by 500 m and 100 m in the same 100 s. The common updraft cancels in [Equation 14.3.1.1](#theory-14.3.1-eq1). The spacing stays 400 m. Give both kinds of ice the same fall speed instead and their charges cancel at every height. A field sensor could miss the exchange entirely.

<a id="theory-14.3.2"></a>
## 14.3.2 Electric field and radar comparisons

### Where is the downward field strongest?

<a id="theory-14.3.2-p1"></a>
Take the vertical electric field $E_z$ in V/m as [positive when it pushes a positive test charge upward](../clouds/cloud-modification-electrification.md#theory-6.6.2-p2). Charges above and below the sensor both contribute. For broad, horizontally uniform layers at one instant, Gauss’s law relates the **change in field with height** to the net charge per volume of air $\rho$ in C/m³. Here $\rho$ measures charge rather than mass per unit volume. With just our two carriers, $\rho=c_i+c_g$. For this calculation approximate the permittivity of air by the rounded vacuum value $\varepsilon_0=8.854\times10^{-12}$ C/(V m). [[5]](#stock "Stock et al. (2026) · §5, Eq. 14 · vertical field difference and spatial limits") To find where the field stops falling, follow its change across each layer. For a layer with bottom $a$ and top $b$, the mean net charge density is

<a id="theory-14.3.2-eq1" tabindex="-1"></a>
[Equation 14.3.2.1](#theory-14.3.2-eq1)

$$
\overline{\rho}=\varepsilon_0\frac{E_z(b)-E_z(a)}{b-a}.
$$

<a id="theory-14.3.2-p2"></a>
Return to the 3 m/s updraft at 100 s. Graupel occupies −300 to −100 m and crystals +100 to +300 m. Read upward through both layers. Keep the field below them at zero throughout the calculation, including the balloon flight. Across the lower 200 m of negative charge the field falls to −22.59 kV/m. Where should it start to rise again?

<a id="theory-14.3.2-fig1"></a>
![At 100 seconds graupel carries −1 nC/m³ from −300 to −100 m and crystals carry +1 nC/m³ from +100 to +300 m. Between them the density is zero and the vertical field stays at −22.59 kV/m. Outside the pair the field is zero.](../../images/storm-electricity/charts.svg)

**Figure 14.3.2.1.** Read both profiles from bottom to top at 100 s. The shaded gap separates the graupel below from the crystals above. The negative layer below attracts a positive test charge downward and the positive layer above repels it downward. In the gap the two contributions reinforce each other. Both invented histories give these curves.

<a id="theory-14.3.2-p3"></a>
The field starts to rise at +100 m, where the positive layer begins. **The strongest downward field fills a gap with zero net charge.** Across the positive layer the field rises back to zero. Unlike the Kansas record, it never points upward. A uniform background field would shift the whole field curve and leave every inferred density unchanged.

<details class="theory-proof">
<summary>Show full derivation · From charge to field and back</summary>

<a id="theory-14.3.2-p4"></a>
Gauss’s law includes the horizontal divergence of the horizontal field $\mathbf E_h$. Here $h$ denotes the horizontal directions. Drop that term only when the horizontal contributions are negligible. Integrate the remaining vertical derivative from $a$ to $z$, using $\zeta$ for the running height. [[5]](#stock "Stock et al. (2026) · pp. 124–125, Eq. 14 · full divergence and one-dimensional estimate")

<a id="theory-14.3.2-eq2" tabindex="-1"></a>
[Equation 14.3.2.2](#theory-14.3.2-eq2) · Field in the layer approximation

$$
\begin{aligned}
\rho &= \varepsilon_0(\partial_z E_z+\nabla_h\cdot\mathbf E_h),\\
E_z(z)-E_z(a)&\approx\frac{1}{\varepsilon_0}\int_a^z \rho(\zeta)\,d\zeta.
\end{aligned}
$$

<a id="theory-14.3.2-p5"></a>
Set $z=b$ and divide the integrated charge by depth to recover [Equation 14.3.2.1](#theory-14.3.2-eq1) for uniform horizontal layers. In our example $\rho=c_i+c_g$. The lower layer contributes $-200\times10^{-9}$ C/m². Dividing by permittivity gives −22.59 kV/m. The upper layer adds just as much in the other direction. At 25 s the centres are only 100 m apart. The layers overlap for 100 m, leaving just 100 m of uncompensated negative charge below the overlap. The minimum then is −11.29 kV/m. Once the layers separate completely at 50 s, widening the gap extends the flat part without deepening it.

</details>

### How fast does the balloon cross each layer?

<a id="theory-14.3.2-p6"></a>
The plot shows one instant. A balloon records a sequence. Return to the 3 m/s updraft. Graupel sinks at 2 m/s and crystals rise at 2 m/s relative to the fixed level. Reset the clock to $t=0$ at entry. Launch the balloon from −500 m and let it rise at $W=5$ m/s. Starting this far below gives the layers time to separate at 50 s, about seven seconds before the balloon reaches the graupel.

<details class="theory-proof">
<summary>Show full derivation · What slope does a moving instrument record?</summary>

<a id="theory-14.3.2-p7"></a>
Let $\mathbf U$ denote horizontal balloon velocity, zero in this example. Use one frame for all velocities and derivatives. Along a steady climb divide the time derivative along the balloon path by $W$. Substitute the full divergence from [Equation 14.3.2.2](#theory-14.3.2-eq2).

<a id="theory-14.3.2-eq3" tabindex="-1"></a>
[Equation 14.3.2.3](#theory-14.3.2-eq3) · Apparent charge density along the path

$$
\begin{aligned}
\frac{dE_z^{\mathrm{path}}}{dz}
&=\partial_z E_z+\frac{\partial_t E_z+\mathbf U\cdot\nabla_h E_z}{W},\\
\varepsilon_0\frac{dE_z^{\mathrm{path}}}{dz}
&=\rho-\varepsilon_0\nabla_h\cdot\mathbf E_h
+\frac{\varepsilon_0}{W}(\partial_t E_z+\mathbf U\cdot\nabla_h E_z).
\end{aligned}
$$

<a id="theory-14.3.2-p8"></a>
Horizontal drift through a changing vertical field and horizontal divergence are different effects. Both vanish in the invented layers. Within each separated layer the field translates with that layer, so $\partial_t E_z=-u_j\partial_z E_z$. The apparent density becomes $(1-u_j/W)\rho$. Equivalently, divide 200 m by the closing speed $W-u_j$ to get crossing time. This requires the balloon to overtake the layer. At equal speeds it could never catch the lower edge from below.

<a id="theory-14.3.2-p9"></a>
As a check, set balloon height $-500+5t$ equal to each edge height $\pm100+u_jt$ in metres. The graupel crossing runs from 57.14 to 85.71 s and the crystal crossing from 133.33 to 200 s. In each case the field changes by the full layer contribution. Dividing that change by the balloon’s height gain gives the slope along its path.

</details>

<a id="theory-14.3.2-p10"></a>
How far does the balloon rise while crossing each layer? The balloon closes on the graupel at 7 m/s and on the crystals at 3 m/s. Divide 200 m by each closing speed to get the crossing time. Multiply by the balloon speed to get the height gain. Apply [the stationary estimate](#theory-14.3.2-eq1) to that distance. The descent of the graupel shortens the crossing, so its charge looks more concentrated. Rising crystals stretch the crossing and look more dilute.

<a id="theory-14.3.2-p23"></a>
**The balloon must overtake both layers and cross only one at a time.** This example requires the graupel to form the lower layer. The program compares the time to leave the graupel with the time to reach the crystals. Try changing the balloon speed. At 2 m/s it never catches the crystals. At 12 m/s it reaches them while still inside the graupel.

```python
"""Cross two moving layers in sequence from a height of −500 m."""

# Velocities relative to the fixed level, positive upward (m/s).
balloon_speed = 5.0
graupel_velocity = -2.0
crystal_velocity = 2.0
layer_depth = 200.0  # m
start_height = -500.0  # m, both layers initially centred at zero
to_top = layer_depth / 2 - start_height
to_base = -layer_depth / 2 - start_height
if layer_depth <= 0 or to_base <= 0:
    raise ValueError("Start below both layers of positive depth.")
if graupel_velocity >= crystal_velocity:
    raise ValueError("This example requires graupel below crystals.")
if balloon_speed <= 0:
    raise ValueError("The balloon must rise.")
if balloon_speed <= crystal_velocity:
    raise ValueError("The balloon cannot overtake both layers.")
graupel_exit = to_top / (balloon_speed - graupel_velocity)
crystal_entry = to_base / (balloon_speed - crystal_velocity)
if graupel_exit > crystal_entry:
    raise ValueError("The balloon encounters both layers at once.")

permittivity = 8.854e-12  # C/(V m)
for name, layer_velocity, charge_density in [
    ("graupel", graupel_velocity, -1.0e-9),  # C/m³
    ("crystals", crystal_velocity, 1.0e-9),
]:
    crossing_time = layer_depth / (balloon_speed - layer_velocity)
    height_gain = balloon_speed * crossing_time
    field_change = charge_density * layer_depth / permittivity
    apparent_density = permittivity * field_change / height_gain
    print(
        f"{name} {crossing_time:.2f} s, {height_gain:.2f} m, "
        f"{apparent_density * 1e9:+.2f} nC/m³"
    )
```

<a id="theory-14.3.2-p22"></a>
Each row gives crossing time, height gained and apparent density.

```text
graupel 28.57 s, 142.86 m, -1.40 nC/m³
crystals 66.67 s, 333.33 m, +0.60 nC/m³
```

<a id="theory-14.3.2-p11"></a>
The graupel looks 40% more concentrated and the crystals 40% less concentrated than they are. The fractional bias is minus the layer velocity divided by the balloon speed. A stronger updraft changes that bias even though the spacing stays the same. Multiply each apparent density by the corresponding height gain. The signed amounts remain −200 and +200 nC/m² to rounding. For a complete crossing of one rigidly moving layer with a fixed background field, $\varepsilon_0$ times the field change gives charge per area directly. To recover true density we also need the layer velocity and crossing time, or an independent depth measurement.

### What did the Kansas radar add?

<a id="theory-14.3.2-p12"></a>
Return to the balloon launched at Wheeler, Kansas, at 00:04 UTC on 30 June 2000. In weak echo inside the updraft the field magnitude was typically below 10 kV/m up to about 8 km. Near precipitation with reflectivity above 50 dBZ, the vertical component changed from negative to positive. If the layers were broad and nearly steady during the crossing, that increase would support the positive layer inferred from the field and lightning observations. The zero crossing alone gives no density. [[1]](#lang "Lang et al. (2004) · p. 1115 and Fig. 8 · field strength, height and echo")

<a id="theory-14.3.2-p13"></a>
How closely did the instruments sample the same air? Lang and colleagues projected the 00:05–00:34 UTC balloon track onto a radar section from 00:10 UTC, correcting for storm motion. The track runs from 5 minutes before the scan to 24 minutes after it. We have not read an exact time for the reversal from the figure. That correction cannot undo growth of the storm or recover changes outside the plane of the scan. [[1]](#lang "Lang et al. (2004) · Fig. 8 caption · track projection and radar time")

<a id="theory-14.3.2-p14"></a>
Reflectivity expresses echo strength on a logarithmic scale in dBZ. In the classification used for this storm, dense graupel and small hail both fit 50–55 dBZ. Even with polarization measurements and temperature to help identify the dominant particles, small droplets can escape detection. [[6]](#tessendorf "Tessendorf et al. (2005) · §2, Table 2 · overlapping echo classifications")

<a id="theory-14.3.2-p25"></a>
**Thirty-nine minutes before the 00:10 UTC scan**, at 23:31 UTC on 29 June, radar evidence suggested supercooled drops reaching nearly 7 km. This earlier observation falls below the inferred 8–10 km charge layer. We still need a measurement of liquid water alongside the ice at the time of the ascent. [[6]](#tessendorf "Tessendorf et al. (2005) · §§2a–c, Table 2 and Fig. 2 · earlier drops")

<a id="theory-14.3.2-p15"></a>
How closely could we match the observations? We would need repeated scans aligned with the balloon’s time and position at each height. At a representative 85 km range a 1.1° beam spans about 1.6 km across, nearly the depth of the inferred layer. [[1]](#lang "Lang et al. (2004) · Fig. 8 · representative range") Doppler radar measures scatterer motion along the beam. Estimating the air motion that carried the ice takes additional information, including viewing geometry and particle fall speeds. [[6]](#tessendorf "Tessendorf et al. (2005) · pp. 4129–4132, Table 1 · beam and wind retrieval") Hold particle size, shape, orientation, phase and abundance fixed and neglect any direct effect of charge on scattering. Our two histories can then give the same radar echo too.

### What can distort a field measurement?

<a id="theory-14.3.2-p16"></a>
The field record needs care too. A slope estimate depends on sensor orientation and can be distorted by jumps during lightning. Even on a vertical climb, the horizontal field can spread outward or converge, and the field can change while the balloon rises. [Both effects](#theory-14.3.2-eq3) complicate the estimate of charge density. [[5]](#stock "Stock et al. (2026) · §5, pp. 124–126 · field geometry and lightning jumps")

<a id="theory-14.3.2-p24"></a>
For an invented example of instrument error alone, suppose each endpoint field could be off by 1 kV/m over a stationary, exactly known 200 m interval. Opposite errors give a difference error of 2 kV/m, or about 0.089 nC/m³ by [Equation 14.3.2.1](#theory-14.3.2-eq1). This illustrative bound covers neither storm geometry nor motion. It gives no error bar for Kansas.

### When should we sample each kind of ice?

<a id="theory-14.3.2-p17"></a>
Even a perfect estimate of net charge would leave the Kansas hail question open. A flight in Australia shows how to put a sign on an individual particle. On 3 December 1995, flight A12 sampled the broad upper cloud, or anvil, of a storm over Melville Island, Australia. An induction ring sensed the passing particle’s charge and a camera recorded its shape. Takahashi reported mostly small positive ice crystals carrying **1–3 pC each**. A picocoulomb is $10^{-12}$ C. The image trigger, time between exposures and selection of frames containing single particles limited the sample. A charge per crystal cannot tell us the charge per cubic metre without knowing how many crystals of each sign the instrument missed and how much air it sampled. [[7]](#takahashi "Takahashi (2010) · p. 1232 and pp. 1241–1243, Fig. 12d · instrument and A12 anvil sample")

<a id="theory-14.3.2-p18"></a>
Even a complete count in our later layers would give the same answer in both histories. **Sample the incoming ice before it reaches the proposed collision region.** Pair each charge reading with an image. For each size and type, calibrate the probability that a particle in the swept air volume is collected and yields a usable pair. If that probability varies with sign or charge magnitude, separate those groups too.

<a id="theory-14.3.2-p26"></a>
Within each group, multiply the swept volume by its recording probability. Divide the recorded signed charge by this effective volume. Sum the resulting densities across disjoint groups for each ice type and carry their uncertainties into the total. Where the probability is unknown or zero, the missing contribution remains unresolved.

<a id="theory-14.3.2-p27"></a>
**Could a neutral sample look charged?** Imagine one cubic metre containing 1,000 crystals at +1 pC each and 1,000 at −1 pC each. Suppose the instrument records 750 positive and 250 negative crystals. It sees half the particles and a net +0.5 nC. Dividing by half a cubic metre would suggest +1 nC/m³. With independently calibrated recording probabilities of 0.75 and 0.25, the two estimates are +0.75 nC divided by 0.75 m³ and −0.25 nC divided by 0.25 m³. They cancel.

<a id="theory-14.3.2-p19"></a>
How accurate must the incoming sample be? Suppose the total error for each class is bounded by 0.2 nC/m³. For neutral inflow, the crystal reading lies between −0.2 and +0.2 nC/m³. For charged inflow it lies between +0.8 and +1.2 nC/m³, with the signs reversed for graupel. If the error bound grows to 0.5 nC/m³, the ranges touch. An earlier measurement that lumps both classes together gives zero in either case.

<a id="theory-14.3.2-p29"></a>
What if some charge arrived with the ice and more transferred locally? Return to the 0.2 nC/m³ error bound. An incoming crystal reading of +0.4 nC/m³ fits neither pure history. Suppose that across a brief encounter in the same fixed volume the crystal reading rises to +1.0 nC/m³ and the graupel reading falls from −0.4 to −1.0 nC/m³. The changes are +0.6 and −0.6 nC/m³. Adding the two endpoint error bounds gives at most 0.4 nC/m³ of error in each change. With no transport, changes of class or other charge sources or losses, [the two budgets](#theory-14.3.1-eq2) support local exchange alongside incoming charge.

<a id="theory-14.3.2-p20"></a>
The Kansas reversal near strong radar echo tells us where to sample. Neither instrument gives the sign on the hail. Winds, fall speeds and travel times can tell us whether the incoming ice could reach the observed layers. Measure temperature and supercooled liquid water along those paths. Where liquid is present, repeat the particle measurements across the layer.

<a id="theory-14.3.2-p28"></a>
A real storm complicates that budget. As rising air expands, charge per cubic metre can fall without any loss of charge. As a crystal grows into graupel, its charge moves into a new category. Account for both effects, transport and other sources or losses before interpreting opposite changes beyond the uncertainty as evidence of local exchange. Incoming charge can still contribute. **If the paths cannot be matched, the origin remains open.**

<a id="theory-14.3.2-p21"></a>
In [§14.4 we follow salt over sea ice](arctic-haze.md#theory-14.4-p1). Did it come from a strip of open water or from blowing snow? Once again, what could we measure upwind to tell?

[Part V opening and symbols](../parts/part-iii/index.md) · [Index for Part V](../parts/part-iii/subject-index.md)

## Sources

<a id="lang"></a>
[1] T. J. Lang and others (2004). [The Severe Thunderstorm Electrification and Precipitation Study](https://doi.org/10.1175/BAMS-85-8-1107). *Bulletin of the American Meteorological Society* 85, 1107–1126. [Electric field observations, p. 1115](https://radarmet.atmos.colostate.edu/pdf/augLang.pdf#page=9) and [Fig. 8, p. 1119](https://radarmet.atmos.colostate.edu/pdf/augLang.pdf#page=13) (PDF 9 and 13). Return to [the reversal](#theory-14.3-p1), [the ascent](#theory-14.3.2-p12), [the two clocks](#theory-14.3.2-p13) or [the radar range](#theory-14.3.2-p15).

<a id="saunders"></a>
[2] C. Saunders (2008). [Charge Separation Mechanisms in Clouds](https://doi.org/10.1007/s11214-008-9345-0). *Space Science Reviews* 137, 335–353. [§4.1, pp. 343–344](https://www.faculty.luther.edu/~bernatzr/Courses/Sci123/Chapter12/ChargingSeparationMechanisms.pdf#page=9) (PDF 9–10), Figs. 4–5. Return to [riming and rebound](#theory-14.3.1-p1).

<a id="wh"></a>
[3] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 253–254. Return to [ice growth and charge transfer](#theory-14.3.1-p2).

<a id="clouds"></a>
[4] U. Lohmann and F. Mahrt (2026). [An Introduction to Clouds](https://doi.org/10.1017/9781009485654), 2nd ed. Cambridge University Press. §11.4.4, pp. 379–381 (PDF 417–419), Fig. 11.19. Return to [the choice of polarity](#theory-14.3.1-p2).

<a id="stock"></a>
[5] M. Stock and others (2026). [Balloon-Borne Electric Field Meters: Deployment, Demodulation, Tilt, and Charge Retrieval](https://doi.org/10.1175/JTECH-D-25-0015.1). *Journal of Atmospheric and Oceanic Technology* 43, 115–130. §5, [pp. 124–126](https://repository.library.noaa.gov/view/noaa/72545/noaa_72545_DS1.pdf#page=10) (PDF 10–12), Eq. 14, Figs. 6 and 8 and the lightning exclusion in §5a. Return to [the layer mean](#theory-14.3.2-p1), [Gauss’s law](#theory-14.3.2-p4) or [field geometry](#theory-14.3.2-p16).

<a id="tessendorf"></a>
[6] S. A. Tessendorf, L. J. Miller, K. C. Wiens and S. A. Rutledge (2005). [The 29 June 2000 Supercell Observed during STEPS. Part I: Kinematics and Microphysics](https://doi.org/10.1175/JAS3585.1). *Journal of the Atmospheric Sciences* 62, 4127–4150. [§§2a–c, pp. 4129–4132](https://radarmet.atmos.colostate.edu/pdf/Tessendorf-steps1.pdf#page=3) (PDF 3–6), Tables 1–2 and Fig. 2. Return to [echo classification](#theory-14.3.2-p14), [the earlier liquid evidence](#theory-14.3.2-p25) or [beam width and motion](#theory-14.3.2-p15).

<a id="takahashi"></a>
[7] T. Takahashi (2010). [The Videosonde System and Its Use in the Study of East Asian Monsoon Rain](https://doi.org/10.1175/2010BAMS2777.1). *Bulletin of the American Meteorological Society* 91, 1231–1246. [Videosonde, p. 1232](https://headlines.ametsoc.org/wp-content/uploads/2025/08/Sept2010BAMS.pdf#page=74) and [Hector squall line, pp. 1241–1243](https://headlines.ametsoc.org/wp-content/uploads/2025/08/Sept2010BAMS.pdf#page=83) (whole issue PDF 74 and 83–85), Figs. 11 and 12d. Return to [the particle sample](#theory-14.3.2-p17).
