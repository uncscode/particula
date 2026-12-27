---
theorySection: true
theorySymbols:
  F: local-net-solar-flux@theory-13.4.1-p6
  Q: local-absorbed-power-per-area@theory-13.4.1-p9
  T: local-air-temperature@theory-13.4.1-p9
  t: local-time@theory-13.4.1-p9
  z: local-height@theory-13.4.1-p9
  ρ: local-air-density@theory-13.4.1-p9
  c: local-specific-heat@theory-13.4.1-p9
  p: local-constant-pressure-label@theory-13.4.1-p9
  θ: local-potential-temperature@theory-13.4.1-p15
  m: local-dry-smoke-per-ground-area@theory-13.4.2-p4
  h: local-smoke-layer-depth@theory-13.4.2-p4
  k: local-extinction-per-dry-mass@theory-13.4.2-p4
  β: local-extinction-per-distance@theory-13.4.2-p4
  τ: local-vertical-optical-depth@theory-13.4.2-p4
  I: local-direct-beam-irradiance@theory-13.4.2-p10
  s: local-distance-along-beam@theory-13.4.2-p10
  M: local-dry-smoke-concentration@theory-13.4.2-p11
  x: local-level-distance@theory-13.4.2-p5
  E: local-smoke-supply@theory-13.4.2-p16
  U: local-wind-speed@theory-13.4.2-p16
  L: local-region-length@theory-13.4.2-p16
description: Follow sunlight through smoke to see why a ridge can fade while the overhead Sun does not, and what it takes to show that smoke held down its own mixing.
---

# 13.4 Smoke, visibility and boundary-layer feedback

<a id="theory-13.4"></a>
<a id="theory-13.4-fig1"></a>
<img src="../../images/smoke-visibility/toc.svg" width="230" alt="Two views of the same dry smoke column over a valley. In a layer half as deep, the same particles crowd closer together. The same fraction of direct sunlight reaches the ground in both views. Much less direct light from the ridge reaches the lookout in the shallower layer." />

<a id="theory-13.4-p1"></a>
From a lookout tower, you watch a ridge across the valley fade into smoke. Is there more smoke between you and the Sun, too? Not necessarily. Compare two layers with the same dry smoke per square meter and the same particle properties. One is half as deep. A level view in the shallower layer meets twice as much smoke per kilometer. The view straight up meets the same amount as before. In the example below, 82% of an overhead beam gets through either way, while a level beam reaches 5% of its starting intensity at 7.5 km instead of 15. Rising and sinking air normally mix smoke through a deeper layer on a sunny day. Can smoke itself keep the layer shallow? It can, if it weakens heating at the ground or warms the air just above the layer. For a feedback we need one more step. How does the change in mixing affect where sunlight goes next?

## Knowledge graph

<a id="theory-13.4-fig2"></a>
<img src="../../images/smoke-visibility/graph.svg" width="320" alt="Smoke can slow its own dilution. Scattering and absorption remove light from the direct beam. If less total sunlight reaches the surface and the ground warms the air less, daytime mixing can weaken. At the same surface solar fluxes, heating aloft can restrain mixing while heating low down can help it deepen. Weaker mixing can leave shallow smoke and a faint ridge. Wind can bring warm air above the mixed layer. Check whether a lid preceded low-level smoke. The dashed return on the left shows two possibilities. If weaker export lets incoming smoke accumulate, or particles take up water, more light can leave the direct beam. Feedback requires a change in heating that affects mixing again. Moving absorption can also shift which air warms without further surface dimming. Three snapshots at 550 nm hold dry mass per area and particle properties fixed, including extinction per dry gram. Deep A, shallow B and lifted B each have four dots in each vertical column, so the same direct beam reaches the ground. All three are dry. Humid C is omitted. The band toward the ridge contains four, eight and zero dots. The ridge looks faint, fainter and clear." />

<a id="theory-13.4-p2"></a>
Start at “Weaker mixing” on the left. Follow the dashed arrows back up. If smoke stays longer while more arrives, or if particles take up water, the direct beam can weaken further. But did smoke cause the weak mixing? The moon on the right marks another possibility. Weather can put a lid of warm air over the mixed layer, the region stirred from the ground up, before smoke arrives.

Now look at the three drawings below. Each holds the same 16 dots of dry smoke. Count down any column and you get four. Count across the band between the dashed line and the ground and you get four dots in deep A, eight in shallow B and none in lifted B.

The stop mark under the drawings shows where a proposed feedback can fail. Changing depth alone leaves the direct overhead beam unchanged. Yet the two heating sketches show that even with the same sunlight reaching the ground, different parts of the air can warm.

<a id="theory-13.4-p3"></a>
§13.4.1 asks which air the sunlight warms. §13.4.2 asks what would close the loop, and how to tell smoke from weather.

<a id="theory-13.4.1"></a>
## 13.4.1 Absorption and vertical heating

### Where does the missing light go?

<a id="theory-13.4.1-p1"></a>
[The last section](smoke-aging.md#theory-13.3.2-p24) left someone standing under a dim sun, wondering whether smoke could weaken the mixing that dilutes it. Follow the sunlight. A particle can *scatter* light, which sends it off in another direction, or *absorb* it, which turns it into heat. Together they are called *extinction*, and the light missing from a beam cannot tell you how much of each took place [[1]](#sp "Seinfeld & Pandis (2016) · p. 633 (PDF 661), Eq. 15.3, and p. 643 (PDF 671), Eq. 15.28 · Extinction is scattering plus absorption. Transmitted light alone cannot separate the two.").

<a id="theory-13.4.1-p2"></a>
Some scattered light still reaches the ground from the rest of the sky. Some goes back to space. So three measurements that all sound like “less sun” answer different questions.

| Measure | What it tells you |
| --- | --- |
| The beam straight from the Sun | Light scattered or absorbed on that path |
| All sunlight reaching the ground | Light available before reflection by the ground |
| Net sunlight above and below a layer | Heat gained by that layer |

[One calculated layer](../optics/radiative-transfer.md#theory-8.5.2-p1) takes 46.5 W/m² out of the direct beam and turns only 14.4 into heat. If it only scattered, the same beam loss would heat it by nothing at all.

### A forest in the shade

<a id="theory-13.4.1-p3"></a>
How much can smoke dim the ground? On 5 July 2015 wildfire smoke covered a forest site at Buckley Bay on Vancouver Island. Around midday a sensor 15 m above ground on the forest tower measured 475 W/m² of incoming sunlight, direct and scattered together. On the two clear days before, it had been about 920. The flow of heat from the surface that warmed the air directly, called the *sensible heat flux*, averaged 41 W/m² over the daytime, or 18% of its clear-day value [[2]](#mckendry "McKendry et al. (2019) · pp. 838, 840–841 (PDF 4, 6–7), Tables 1–2 and supplement p. 3 · Midday total shortwave of 475 W/m² against about 920 on 3 and 4 July. Daytime sensible heat flux of 41.4 W/m² against 232.8 and 217.5.").

<a id="theory-13.4.1-p4"></a>
A fall in that heat flow matters because [heat from the ground deepens the mixed layer](boundary-layer.md#theory-7.2.3-p2). But the forest record does not say that the smoke *absorbed* the missing 445 W/m². Some of that light may have gone back to space, and some may have been absorbed far above the trees. Nor did the paper report a mixing depth there. To find where heat went, we need fluxes above and below a layer of air.

### The same heat at two heights

<a id="theory-13.4.1-p5"></a>
Here are two invented columns of air, each 600 m tall. Imagine sunlight at all wavelengths, direct and scattered, measured at three heights. Each entry is the downward flux minus the upward flux, in W/m².

| Height | Column High | Column Low |
| --- | ---: | ---: |
| 600 m | 600 − 100 = 500 | 600 − 100 = 500 |
| 300 m | 555 − 85 = 470 | 585 − 85 = 500 |
| Ground | 530 − 60 = 470 | 530 − 60 = 470 |

**Which half of each column warms?**

<a id="theory-13.4.1-p6"></a>
Compare the *net* flux $F_\text{net}$, [down minus up](../climate/aerosol-radiative-effects.md#theory-9.1.1-p1), at the top and bottom of each half. In High, 500 enters the upper half and 470 leaves it below. The upper half keeps **30 W/m²** and the lower half keeps nothing. In Low the same 30 stays in the lower half. The two columns match at the top and at the ground, so instruments there could not tell them apart. Only the reading in the middle can.

<a id="theory-13.4.1-p7"></a>
Look again at the lower half of High. The downward flux falls by 25 W/m² on the way through, yet the air gains no heat. The upward flux has grown by the same 25. The light was turned around.

<a id="theory-13.4.1-p8"></a>
These invented fluxes assume neither a particular Sun angle nor equal extinction in the two columns. The 30 W/m² includes absorption by gases as well as smoke.

<a id="theory-13.4.1-p9"></a>
How warm does the air get? Let $Q$ be the power a layer absorbs per square meter of ground, $\Delta z$ its thickness, $\rho$ the density of the air and $c_p$ its specific heat at constant pressure. Assume horizontally uniform layers, immediate transfer of absorbed energy to the air and no other temperature changes. Over a time $\Delta t$ the layer’s average temperature $T$ rises by $\Delta T$,

<a id="theory-13.4.1-eq1"></a>
[Equation 13.4.1.1](#theory-13.4.1-eq1)

$$
\begin{aligned}
Q&=F_\text{net,top}-F_\text{net,bottom} ,\\
\Delta T&=\frac{Q\,\Delta t}{\rho\,c_p\,\Delta z} .
\end{aligned}
$$

<a id="theory-13.4.1-p10"></a>
This is the [flux balance of §8.5](../optics/radiative-transfer.md#theory-8.5.2-eq1), where $Q$ is written $A$. With a density of 1.2 kg/m³ and a specific heat of 1000 J/(kg K), an hour of 30 W/m² warms 300 m of air by **0.30 K** ([proof](#theory-13.4.1-eq3)). Only the upper half warms in High and only the lower half in Low. The temperature difference, upper minus lower, changes by +0.30 K in High and −0.30 K in Low.

<a id="theory-13.4.1-p11"></a>
That sign matters to a rising parcel. If the air above has become warmer, the parcel loses its lift sooner, so High resists mixing more than it did. Low resists it less. Give both halves equal power and the temperature contrast stays put because their air masses are equal. With unequal masses the lighter half warms faster. All of this describes a *change*. We have not said how stable either column was to begin with, and 0.30 K is what sunlight alone would do in still air. It is not a forecast.

<details class="theory-proof">
<summary>Show full derivation · From four fluxes to a change in contrast</summary>

<a id="theory-13.4.1-p12"></a>
Draw a box around one layer. Light enters from above and from below, and leaves the same two ways. With uniform conditions in the horizontal, nothing is gained or lost through the sides. The light held inside the box at any moment is negligible, so what enters and does not leave is absorbed,

<a id="theory-13.4.1-eq2" tabindex="-1"></a>
[Equation 13.4.1.2](#theory-13.4.1-eq2) · Power in minus power out

$$
\begin{aligned}
Q&=\left(F^\downarrow_\text{top}+F^\uparrow_\text{bottom}\right)\\
&\quad-\left(F^\downarrow_\text{bottom}+F^\uparrow_\text{top}\right) .
\end{aligned}
$$

Collect the two fluxes at each height and use $F_\text{net}=F^\downarrow-F^\uparrow$ to recover the first line of [Equation 13.4.1.1](#theory-13.4.1-eq1). For the upper half of High, 600 + 85 = 685 enters and 555 + 100 = 655 leaves, so $Q=30$ W/m². For its lower half, 555 + 60 and 530 + 85 are both 615, and $Q=0$.

Removing smoke in a calculation gives the change in total absorption. Even unchanged gases can absorb a different amount when scattering changes the light reaching them. To isolate smoke heating, track what the particles themselves absorb.

<a id="theory-13.4.1-p13"></a>
Above each square meter the layer holds $\rho\,\Delta z=360$ kg of air. The air expands as it warms at nearly constant pressure, which is why we use $c_p$. Warming it by 1 K takes 360,000 J. In an hour, 30 W supplies 108,000 J,

<a id="theory-13.4.1-eq3" tabindex="-1"></a>
[Equation 13.4.1.3](#theory-13.4.1-eq3) · One hour of heating

$$
\Delta T=\frac{108{,}000}{360{,}000}\ \text{K}=0.30\ \text{K} .
$$

<a id="theory-13.4.1-p14"></a>
Subtract the warming of the lower half from that of the upper half. For equal thickness and density,

<a id="theory-13.4.1-eq4" tabindex="-1"></a>
[Equation 13.4.1.4](#theory-13.4.1-eq4) · Change in the contrast

$$
\begin{aligned}
&\Delta T_\text{up}-\Delta T_\text{low}\\
&\quad=\frac{(Q_\text{up}-Q_\text{low})\,\Delta t}{\rho\,c_p\,\Delta z} .
\end{aligned}
$$

High gives +0.30 K and Low −0.30 K. Split the 30 into 20 above and 10 below and the contrast grows by 0.10 K. An even split gives zero. If the layers differ in mass, compare the heating of each kilogram, not the power per square meter.

<a id="theory-13.4.1-p15"></a>
*Is temperature the right measure of stability?* Air cools as it rises, even without losing heat, so real profiles are compared through [potential temperature](../thermodynamics/hydrostatic-balance.md#theory-1.4.4-p1) $\theta$, the temperature air would have if brought to a common pressure. At a fixed pressure $\theta$ is $T$ times a constant, close to one near sea level. With pressure and humidity fixed at each height, the signs for High and Low carry over. Two layer averages cannot tell us how sharp the temperature jump is at their boundary. In moist air use virtual potential temperature, which also counts the lightness of water vapor.

</details>

### Does warm smoke deepen the layer or hold it down?

<a id="theory-13.4.1-p16"></a>
Return to the shaded forest. If less sunlight reaches the ground, less heat may pass from the surface to the air. Some of the lost energy could instead come out of evaporation or heat storage. In daytime convection a mixed layer grows more slowly when the surface supplies less heat to the air or when the *lid* of warm air above is stronger [[3]](#stull "Stull (2017) · p. 698 (PDF 714), Eqs. 18.6–18.9 · In free convection the entrainment rate rises with the surface heat flux and falls as the temperature step at the top grows."). Smoke that absorbs just above the layer can strengthen the lid, reinforcing the effect of weaker surface heating. Smoke that absorbs low down can make up for some of the lost surface heating.

<a id="theory-13.4.1-p17"></a>
Can we separate the effect of height from that of shading? A model of winter haze over Beijing moved the haze up and down. In each pair of runs, one haze contained light-absorbing black carbon and the other did not. The black carbon took about 4% off the sunlight at the ground wherever the haze was. With the haze at and just above the top of the mixed layer, the greatest depth came out 6.7% smaller. With the haze inside the layer, the depth changed by 2 m, too little for a 10 m grid to resolve [[4]](#slater "Slater et al. (2022) · p. 2944 (PDF 8), Table 6 · Pairs with and without black carbon. 474.28 against 508.57 m for haze at 500–950 m and 511.43 against 509.43 m for haze at 0–350 m. Surface sunlight 4.2% and 4.1% lower. Percentages are our arithmetic."). This is an idealized model of city haze, not smoke. It shows that equal dimming need not mean an equal effect on mixing.

<a id="theory-13.4.1-p18"></a>
Over the ocean, smoke sometimes accompanies a deeper layer. At Ascension Island in the South Atlantic, the boundary layer below the trade-wind inversion was about 200 m *deeper* in smokier conditions. An *inversion* is a layer where air gets warmer with height. It can act as a lid. Only the lower part of the air beneath this lid was well mixed. On smokier days the air at 200–400 m was about 0.5 K warmer. The authors found that heating alone would deepen the layer too slowly to explain what they saw. The winds and the air above the clouds also differed [[5]](#zhang "Zhang & Zuidema (2019) · pp. 14499, 14503, 14505–14506, 14508 and 14510 (PDF 7, 11, 13–14, 16 and 18), Figs. 13–17 · August 2016 and 2017. Fig. 13 groups soundings by hourly black carbon. More smoke, 92 + 29 = 121 soundings. Less smoke, 63 + 27 = 90. Warmth from daily groups of 13 days each. Stronger, more northeasterly winds and cooler air just above cloud in smokier periods.").

### A surprise over Visalia

<a id="theory-13.4.1-p19"></a>
What does a land record with many days show? At Visalia in California’s Central Valley, Pan and Faloona compared 132 smoky days with 350 cloud-free days around the smoke episodes in the summers of 2016–2020. On average the smoky days had about 54 W/m² less midday sunlight at the ground, and a daytime mixed layer reported as about 80 m shallower [[6]](#pan "Pan & Faloona (2022) · pp. 9681 and 9686 (PDF 1 and 6), p. 9691 (PDF 11), and p. 9697 (PDF 17), Table C2 · Composite differences for June–September 2016–2020 and the day counts. The 80 m is the authors’ summary, without an exact averaging window. No spread is given for either difference."). Less sun and less depth go together, as shading would predict.

**Would you expect the air to be cooler or warmer?**

<a id="theory-13.4.1-p20"></a>
The afternoon profiles showed *warmer* air. From 13:00 to 15:00 Pacific standard time, virtual potential temperature, a measure that accounts for pressure and moisture, was about 1–2 K higher through the mixed layer. The air above was warmer too. The authors saw little change in stability. Did the smoke warm the air? Suppose all 54 W/m² had been absorbed in the lowest 2 km for eight hours. The authors find that this would give about 0.8 K of warming averaged over those two kilometers [[6]](#pan "Pan & Faloona (2022) · p. 9691 (PDF 11) and p. 9694 (PDF 14), Fig. 9 · Virtual potential temperature 1–2 K higher, without appreciably influencing the stability. The 0.8 K is a supposition of full absorption. Absorption was not measured."). With our earlier specific heat, assumed densities of 1.0 and 1.2 kg/m³ give 0.78 and 0.65 K respectively. These are estimates of ordinary temperature change. The profiles also reflect moisture.

<a id="theory-13.4.1-p21"></a>
The weather offers another answer. High pressure was more common on smoky days. Passing weather systems did less to ventilate the region. The authors read the warmth as a sign that smoke absorbed sunlight but could not be sure it was the only cause [[6]](#pan "Pan & Faloona (2022) · p. 9687 (PDF 7) and p. 9691 (PDF 11) · Higher temperatures and less synoptic ventilation on smoke days, and the stated uncertainty about the cause of the warming."). The averages are consistent with shading slowing the growth of the mixed layer. They cannot tell us how much of the 80 m belongs to smoke and how much to the kind of day on which smoke arrives.

<a id="theory-13.4.2"></a>
## 13.4.2 Ventilation and visibility feedback

### The same smoke in less air

<a id="theory-13.4.2-p1"></a>
Go back to the tower and the fading ridge. What changes in the two views as the smoke layer gets shallower? Take the deep and shallow layers A and B from the map. For C, keep B in place and add moisture instead of lifting it. Each has the same *dry smoke burden*, 40 mg per square meter of ground. Smoke is evenly mixed from the ground to the top of each layer. A is 1000 m deep and dry. B is 500 m deep and dry. C is 500 m deep and humid.

These are snapshots. A retreating mixed layer can leave smoke behind aloft, so we cannot assume that all the smoke follows its top down.

<a id="theory-13.4.2-p2"></a>
To isolate the effect of the path, switch from sunlight across all wavelengths to one direct beam. We follow green light at 550 nm and let smoke be the only thing that dims it. Each gram of dry smoke has an extinction of 5 m². In C the particles hold water, and we *set* the extinction to 1.5 times as much per gram of dry smoke. Put the Sun straight overhead.

**Halve the depth, from A to B. Does the overhead beam get dimmer?**

<a id="theory-13.4.2-p3"></a>
It does not. B has twice as much smoke in each cubic meter and half as many meters to cross. The two cancel. Along a level path entirely inside the smoke, nothing cancels. The ridge is as far away as ever.

| | A | B | C |
| --- | ---: | ---: | ---: |
| Dry mass concentration (µg/m³) | 40 | 80 | 80 |
| Extinction (km⁻¹) | 0.20 | 0.40 | 0.60 |
| Vertical optical depth | 0.20 | 0.20 | 0.30 |
| Overhead beam left | 82% | 82% | 74% |
| Level beam falls to 5% (km) | 15.0 | 7.5 | 5.0 |

<a id="theory-13.4.2-p4"></a>
Write $m$ for the dry smoke above each square meter of ground, $h$ for the thickness of the smoke and $k$ for the extinction per gram of dry smoke. If smoke lifts, its thickness need not equal the mixing depth or the altitude of its top. The *extinction coefficient* $\beta$ is the extinction per unit distance, and the *vertical optical depth* $\tau$ adds it up from the ground to the top,

<a id="theory-13.4.2-eq1"></a>
[Equation 13.4.2.1](#theory-13.4.2-eq1)

$$
\begin{aligned}
\beta&=\frac{k\,m}{h} ,\\
\tau&=\beta h=k\,m .
\end{aligned}
$$

<a id="theory-13.4.2-p5"></a>
In B, 40 mg/m² spread through 500 m gives 80 µg/m³. Multiply 0.040 g/m² by 5 m²/g to get the vertical optical depth $\tau=0.20$. Divide by 0.5 km to get the extinction coefficient $\beta=0.40$ km⁻¹. The depth drops out of $\tau$ and stays in $\beta$. The overhead beam keeps a share $e^{-\tau}$ of its light, and a level beam keeps $e^{-\beta x}$ after a distance $x$ ([beam law](#theory-13.4.2-eq2) and [vertical path](#theory-13.4.2-eq3)). From B to C the depth stays fixed and the water dims both views.

<a id="theory-13.4.2-fig1"></a>
<img src="../../images/smoke-visibility/charts.svg" width="432" alt="Two stacked panels of a synthetic example at 550 nanometers, not measurements. All three smoke layers hold 40 milligrams of dry smoke over each square meter of ground. A is dry and 1000 meters deep, B is dry and 500 meters deep, C is humid and 500 meters deep. The upper panel plots height against the percentage of an overhead direct beam that is left. The beam enters A at 1000 meters and B at 500 meters, but both curves meet at 82 percent at the ground. C reaches 74 percent. The lower panel plots the percentage of a horizontal direct beam left against distance. The percentage axis is logarithmic and the distance axis is linear. The three straight lines separate from the start. They reach 5 percent at 15.0 kilometers in A, 7.5 kilometers in B and 5.0 kilometers in C." />

**Figure 13.4.2.1.** The three invented layers at 550 nm. Top, the overhead beam enters A and B at different heights and reaches the ground with the same 82% left. Bottom, the same smoke seen along the ground. The beam falls to 5% at 15.0 km in A, 7.5 km in B and 5.0 km in C.

<a id="theory-13.4.2-p6"></a>
The 5% mark is our yardstick for a direct beam. It is not the distance at which *you* would lose the ridge. That also depends on the light scattered toward you, on the ridge and on your eyes. [Section 14.1](fog-visibility.md#theory-14.1.2-eq1) uses 5% of a standard lamp’s light to define an official optical range.

<a id="theory-13.4.2-p7"></a>
How much does water change scattering by smoke? Fresh smoke from laboratory burns, at 80–85% relative humidity, scattered between 0.99 and 1.81 times as much light as when dry, depending on the fuel [[7]](#hand "Hand et al. (2010) · p. 6179 (PDF 1) and p. 6189 (PDF 11), Figs. 8–9 · Humid over dry scattering at 530 nm by fuel. Scattering only, fresh laboratory smoke."). So some smoke hardly responds to damp air. That range is for scattering alone at 530 nm. It cannot set the extinction factor for C or tell us whether C absorbs more heat than B.

<a id="theory-13.4.2-p8"></a>
Change the numbers yourself. Use kilometers for depth and m² per dry gram for extinction. The last column gives the share left after 10 km inside the smoke. The output shows the original cases. Predict all three results for B if you replace 0.5 km with 0.25 km.

```python
from math import exp, log

dry = 0.040  # g dry smoke/m2
# depth km, extinction m2/g dry
cases = {
    "A": (1.0, 5.0),
    "B": (0.5, 5.0),
    "C": (0.5, 7.5),
}
print(
    "   down    to 5% T(10 km)"
)
for name in cases:
    depth, ext = cases[name]
    per_km = ext * dry / depth
    tau = per_km * depth
    down = 100 * exp(-tau)
    reach = log(20) / per_km
    far = 100 * exp(-10*per_km)
    print(
        f"{name} {down:5.1f}%"
        f" {reach:5.1f} km"
        f" {far:5.2f}%"
    )
```

```text
   down    to 5% T(10 km)
A  81.9%  15.0 km 13.53%
B  81.9%   7.5 km  1.83%
C  74.1%   5.0 km  0.25%
```

<a id="theory-13.4.2-p9"></a>
For B at 0.25 km the overhead share stays at 81.9%, the 5% distance halves again to 3.7 km and only 0.03% remains at 10 km.

Now leave the code. Lift the original 500 m layer B above both you and the ridge. The overhead share stays at 81.9%. The level beam now passes *below* all the smoke, so it keeps 100% of its light in this example.

<details class="theory-proof">
<summary>Show full derivation · Two paths through smoke</summary>

<a id="theory-13.4.2-p10"></a>
*Along a beam.* Let $I$ be the light still in a direct beam of one wavelength and $s$ the distance it has traveled. Each short step removes a share $\beta\,ds$,

<a id="theory-13.4.2-eq2" tabindex="-1"></a>
[Equation 13.4.2.2](#theory-13.4.2-eq2) · Loss from a direct beam

$$
\begin{aligned}
\frac{dI}{ds}&=-\beta I ,\\
\frac{I(s)}{I(0)}&=\exp\left(-\int_0^s\beta\,ds'\right) .
\end{aligned}
$$

<a id="theory-13.4.2-p11"></a>
*Straight down.* Let $M(z)$ be the dry smoke per volume of air at height $z$. Set $M$ to zero wherever the air is clear. Its integral over all heights is $m$, whatever the profile. If $k$ is the same at every height,

<a id="theory-13.4.2-eq3" tabindex="-1"></a>
[Equation 13.4.2.3](#theory-13.4.2-eq3) · The vertical path

$$
\tau=\int_0^\infty kM(z)\,dz=k\,m .
$$

Lift B to 700–1200 m above ground. Only that interval contributes. Its thickness is still 500 m, so the integral is unchanged even though a level beam at the tower now meets no smoke. This is the second line of [Equation 13.4.2.1](#theory-13.4.2-eq1), and even mixing was not needed. For A and B, $\tau=5\times0.040=0.20$ and $e^{-0.20}=0.819$. For C, $\tau=7.5\times0.040=0.30$ and $e^{-0.30}=0.741$. In horizontally uniform layers a Sun lower in the sky lengthens the path and dims the beam more, equally in A and B.

<a id="theory-13.4.2-p12"></a>
*Along the ground.* Here even mixing matters, because it gives $M=m/h$ and so the first line of [Equation 13.4.2.1](#theory-13.4.2-eq1). Set the share left in [Equation 13.4.2.2](#theory-13.4.2-eq2) to 5%, or 1/20,

<a id="theory-13.4.2-eq4" tabindex="-1"></a>
[Equation 13.4.2.4](#theory-13.4.2-eq4) · Distance to 5% of the beam

$$
x_{5\%}=\frac{\ln 20}{\beta}=\frac{h\ln 20}{k\,m} .
$$

With $\ln 20=2.996$ and $\beta=0.40$ km⁻¹ this is 7.5 km. The whole path must lie inside the layer. For a high ridge the line of sight can climb out of the smoke, and the contrast between A and B shrinks.

</details>

### What would close the loop?

<a id="theory-13.4.2-p13"></a>
Here is the story we are tempted to tell. Smoke shades the ground, mixing weakens, the layer stays shallow, the smoke gets thicker and shades the ground still more. A and B expose a gap in the last step. The smoke is thicker *along the ground*, but no more of it stands between the ground and the Sun. The direct beam at 550 nm stays the same. These snapshots say nothing about how much sunlight from the rest of the sky reaches the ground.

<a id="theory-13.4.2-p14"></a>
The dashed arrows on the map show two ways to lose more direct light. Smoke may stay longer while more arrives, or damper air may swell the particles. If shading cools the air at fixed water vapor content, relative humidity rises. Heating inside the layer can oppose that rise. Extra scattering by damp particles need not heat the air.

The note at the foot of the map points to another route. Heating can change without extra dimming. Move absorption from inside the mixed layer to just above it and the warming can [strengthen the lid](#theory-13.4.1-p11). If absorption fills the smoke layer, its thickness $h$ plays the role of $\Delta z$ in [the heating calculation](#theory-13.4.1-eq1). Deposit the same power per square meter in half the air mass and the air warms twice as fast. Inside the mixed layer that warming can weaken the lid.

<a id="theory-13.4.2-p15"></a>
Try slowing the export of smoke. Start with B in a well-mixed box 50 km long. Keep the layer 500 m deep and its extinction at 5 m² per dry gram. A steady supply adds 4 µg of dry smoke per square meter each second. Clean air enters at 5 m/s. Outflow removes just as much smoke as arrives when the burden is 40 mg/m².

Suppose shading weakens convection. Where wind is faster aloft, weaker mixing may bring down less momentum. Let the wind carrying the *whole column* slow to 2.5 m/s. A slower wind at the lookout alone would not establish that.

With the same supply and only one way out, [after four hours](#theory-13.4.2-eq6) the burden reaches about **61 mg/m²**. The direct overhead beam drops from 82% to **74%**. The eventual limits are 80 mg/m² and 67%. Daylight may run out long before the box approaches those limits.

<details class="theory-proof">
<summary>Show full derivation · How long does smoke take to build up?</summary>

<a id="theory-13.4.2-p16" tabindex="-1"></a>
*What sets the burden?* Let smoke be supplied at a rate $E$ per square meter of ground, spread over a region of length $L$. Here the supply is per area and time. The [emission factor](fire-emissions.md#theory-13.1.1-p2) gives the amount per kilogram of dry fuel consumed. Treat the whole region as one well-mixed box. Air enters clean and leaves carrying the box’s mean concentration. Use the speed $U$ that carries the whole smoke column downwind. Across each meter of the downwind edge, the flow carries out $U h$ cubic meters per second at concentration $m/h$. Divide the outgoing mass per second by the ground area $L$ times one meter. Ignoring settling, chemistry and exchange with the air above gives

<a id="theory-13.4.2-eq5" tabindex="-1"></a>
[Equation 13.4.2.5](#theory-13.4.2-eq5) · Smoke supplied and carried away

$$
\begin{aligned}
\frac{dm}{dt}&=E-\frac{U}{L}\,m ,\\
m&=\frac{EL}{U}\quad\text{when steady} .
\end{aligned}
$$

The depth is absent once more. At steady state it enters the concentration, $m/h=EL/(Uh)$. With $E=4$ µg/m² each second, $L=50$ km and $U=5$ m/s, the wind needs 10,000 s to cross and $m=40$ mg/m². At 2.5 m/s it is 80 mg/m² in the long run. How long is that?

Subtract the new steady balance from [Equation 13.4.2.5](#theory-13.4.2-eq5). The remaining deficit falls at a rate proportional to itself, just like the beam in [Equation 13.4.2.2](#theory-13.4.2-eq2). Start the clock when the wind slows. With time $t$ in seconds and burden in mg/m²,

<a id="theory-13.4.2-eq6" tabindex="-1"></a>
[Equation 13.4.2.6](#theory-13.4.2-eq6) · Approach to the new burden

$$
m(t)=80-40 e^{-t/20000} .
$$

The new crossing time is 20,000 s, or 5.6 hours. After four hours the box has made up about half its deficit. To leave only 5% of the deficit takes about three crossing times, nearly 17 hours.

</details>

<a id="theory-13.4.2-p17"></a>
Does 74% sound familiar? Humid C gives almost the same reading. Catch the dry box just as its burden reaches 60 mg/m² and the match is exact. Multiply 0.060 g/m² by 5 m²/g or 0.040 g/m² by 7.5 m²/g. Both give 0.30. At the same depth the level beams match too. Measure dry mass and humidity to tell the cases apart.

To test the export route, track the supply and the mass carried away. If the dry burden stays fixed, smoke has not built up overhead. If it rises, extra smoke may have blown in or weather may have slowed the wind. Even if weaker mixing caused the buildup, the lost direct light must reduce surface heating enough to weaken mixing again for this loop to close.

<a id="theory-13.4.2-p18"></a>
A closed loop can also push back. If the added smoke warms the low air enough to deepen mixing, it works *against* the first change. An optically thicker plume can alter its own dilution, but its optical depth does not tell you in which direction.

### Which came first?

<a id="theory-13.4.2-p19"></a>
The July 2015 smoke that shaded the forest at Buckley Bay also reached Vancouver, about 150 km to the east. There the *order* of events was recorded.

| Local daylight time | Over Vancouver |
| --- | --- |
| 4 July | No smoke or cloud in the satellite image |
| 4 July, about 21:00 | Strong inversion near the ground |
| 5 July, before 15:00 | Smoke aloft, near 2000 m |
| 5 July, about 15:00 | Smoke arrives at the ground |
| 6 July | Inversion gone, smoke still overhead |

**Did the smoke at the ground create the inversion?**

<a id="theory-13.4.2-p20"></a>
It could not have. The inversion was there about 18 hours earlier, and it then trapped the smoke that came in below it [[2]](#mckendry "McKendry et al. (2019) · pp. 836–839 (PDF 2–5) and p. 844 (PDF 10), with Supplement Fig. S3 (PDF 6) · Inversion from late 4 July, aircraft profiles at 20:51 and 21:20, smoke aloft and then at the ground at about 15:00 on 5 July, and no capping inversion by 6 July."). Someone who arrived on the evening of 5 July would have seen thick smoke under a strong lid and might have read the story backward.

<a id="theory-13.4.2-p21"></a>
Could the smoke have helped the inversion *last*? Perhaps. Smoke was already aloft before the ground-level smoke came. But the weather was changing too, and the authors could not work out how much the smoke heated its own layer [[2]](#mckendry "McKendry et al. (2019) · p. 837 (PDF 3), p. 839 (PDF 5) and p. 844 (PDF 10) · Weather and advection as the likely end of the inversion, the elevated smoke layer, and the statement that radiative effects on the plume layer could not be quantified."). Keep the two places apart as well. The deep shade was measured at the forest and the inversion over the city. Neither place gives us the whole chain.

<a id="theory-13.4.2-p22"></a>
Try a new day. The first smoke at any height arrives at noon. The mixed layer was only 500 m deep at 09:00, and the air at 1500 m has been warming since dawn. At 15:00 the layer is 450 m deep.

**What can you attribute to smoke?**

Nothing that happened before noon. For the afternoon, ask how deep the layer would have grown on a smoke-free day with the same morning and the same weather. Smoke may explain some of that missing growth. Did the wind already bring warm air in aloft? Check when the warming began upwind. If noon marked only the first smoke at the ground, check for smoke higher up that morning too.

### What if smoke could no longer affect sunlight?

<a id="theory-13.4.2-p23"></a>
A model can keep the smoke in the air and switch off its effect on sunlight. Kochanski and others simulated fires in the valleys of northern California in August 2015 twice, with a similar model setup and the same observed spread of the fires. In one run the smoke affected sunlight and in the other it did not. On 19 August the run with active smoke was up to 3 °C cooler near the ground and about 0.5 °C warmer aloft. Where smoke was heavy the mixed layer was about 400 m shallower [[8]](#kochanski "Kochanski et al. (2019) · pp. 9102–9103 (PDF 4–5) and pp. 9107–9108 (PDF 9–10), Figs. 9–11 · Paired simulations with and without smoke radiation. All three numbers are differences between model runs.").

<a id="theory-13.4.2-p24"></a>
In a separate run they switched the effect on before dawn. By 07:00 local daylight time the ground received less sunlight than in the comparison run. About an hour later the mixed layer became shallower. Smoke near the ground peaked around 11:00 and then thinned as an approaching weather system strengthened the wind, even as the shading continued. The authors describe weaker mixing *and* slower winds near the ground [[8]](#kochanski "Kochanski et al. (2019) · pp. 9103, 9106–9108 and 9113–9114 (PDF 5, 8–10 and 15–16), Figs. 7, 9 and 16 · Order of the differences on 19 August 2015 in the run where smoke radiation was switched on at 12:00 UTC. Cloud microphysical effects of smoke were excluded."). That order fits a feedback. But smoke higher up could still have escaped just as fast. To test our box we would need to track export through the whole column, the mass left overhead and its effect on heating. The 400 m in the first pair is a difference between simulations. The authors compared sunlight, near-surface temperature and particle mass with stations, but had no measured temperature or mixing-depth profiles to test the loop itself.

### What we still need

<a id="theory-13.4.2-p25"></a>
Visalia gives many days, but the weather differed. Vancouver gives the order, but no mixing depth. The simulations isolate a radiative effect, but the resulting change in depth lacks a profile measurement to test it. A stronger test would start *before* the smoke arrives. Measure net sunlight above and below the smoke and at the top of the mixed layer. When smoke straddles that boundary, the middle reading separates heating above it from heating below. At the same site follow heat from the ground, wind, profiles of temperature and humidity, mixing depth, dry smoke mass and overhead optical depth. Track how much smoke enters and leaves and compare days with similar weather but different smoke loads. We did not find such a record in the work we read.

Particula can [calculate the heating of each layer](../../guide/optics/solar-flux.md) when you supply the optical properties and the light. It does not predict how deep the air will then mix.

### Back to the ridge

<a id="theory-13.4.2-p26"></a>
The ridge has faded. Compare the same two beam paths at 550 nm with the Sun overhead and no clouds. In our example, an unchanged overhead beam fits the same smoke in less air. It also fits smoke brought down to your level from aloft. If the Sun has dimmed as well, check for more smoke overhead or for a change in how much light each gram removes. Neither view tells you *why* the layer is shallow.

> Ask three questions in order. Which air did the sunlight warm? Was the lid there before the smoke? Did the change in mixing alter heating in turn? A dim ridge under a strong lid answers none of them.

<a id="theory-13.4.2-p27"></a>
We chose how much light each gram of smoke removed. At the edge of a town, houses and cars can burn along with the trees. [What is in the smoke then?](interface-fires.md#theory-13.5-p1)

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="sp"></a>
[1] J. H. Seinfeld and S. N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley, ISBN 9781118947401. P. 633, Eq. 15.3; p. 643, Eq. 15.28. Return to [the missing light](#theory-13.4.1-p1).

<a id="mckendry"></a>
[2] I. G. McKendry, A. Christen, S.-C. Lee and others (2019). Impacts of an intense wildfire smoke episode on surface radiation, energy and carbon fluxes in southwestern British Columbia, Canada. *Atmospheric Chemistry and Physics* 19, 835–846. [doi:10.5194/acp-19-835-2019](https://doi.org/10.5194/acp-19-835-2019), CC BY 4.0. Pp. 836–841, Tables 1–2; p. 844. [Supplement](https://doi.org/10.5194/acp-19-835-2019-supplement), Fig. S3. The 18 hours are our arithmetic from the profile and arrival times. Return to [the shaded forest](#theory-13.4.1-p3), [the order of events](#theory-13.4.2-p20) or [what stays open](#theory-13.4.2-p21).

<a id="stull"></a>
[3] R. Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. P. 698, Eqs. 18.6–18.9. Return to [the two pushes](#theory-13.4.1-p16).

<a id="slater"></a>
[4] J. Slater, H. Coe, G. McFiggans, J. Tonttila and S. Romakkaniemi (2022). The effect of BC on aerosol–boundary layer feedback: potential implications for urban pollution episodes. *Atmospheric Chemistry and Physics* 22, 2937–2953. [doi:10.5194/acp-22-2937-2022](https://doi.org/10.5194/acp-22-2937-2022), CC BY 4.0. P. 2944, Table 6. The haze layers differed in thickness, so compare each one with its own partner. Return to [the moved haze](#theory-13.4.1-p17).

<a id="zhang"></a>
[5] J. Zhang and P. Zuidema (2019). The diurnal cycle of the smoky marine boundary layer observed during August in the remote southeast Atlantic. *Atmospheric Chemistry and Physics* 19, 14493–14516. [doi:10.5194/acp-19-14493-2019](https://doi.org/10.5194/acp-19-14493-2019), CC BY 4.0. Pp. 14499, 14503, 14505–14506, 14508 and 14510, Figs. 13–17. Return to [the deeper layer](#theory-13.4.1-p18).

<a id="pan"></a>
[6] K. Pan and I. C. Faloona (2022). The impacts of wildfires on ozone production and boundary layer dynamics in California’s Central Valley. *Atmospheric Chemistry and Physics* 22, 9681–9702. [doi:10.5194/acp-22-9681-2022](https://doi.org/10.5194/acp-22-9681-2022), CC BY 4.0. Pp. 9681, 9686–9687, 9691, 9694 and 9697, Fig. 9 and Table C2. Return to [the averages](#theory-13.4.1-p19), [the warmer air](#theory-13.4.1-p20) or [the weather](#theory-13.4.1-p21).

<a id="hand"></a>
[7] J. L. Hand, D. E. Day, G. M. McMeeking and others (2010). Measured and modeled humidification factors of fresh smoke particles from biomass burning: role of inorganic constituents. *Atmospheric Chemistry and Physics* 10, 6179–6194. [doi:10.5194/acp-10-6179-2010](https://doi.org/10.5194/acp-10-6179-2010). P. 6179; p. 6189, Figs. 8–9. Return to [damp smoke](#theory-13.4.2-p7).

<a id="kochanski"></a>
[8] A. K. Kochanski, D. V. Mallia, M. G. Fearon and others (2019). Modeling wildfire smoke feedback mechanisms using a coupled fire-atmosphere model with a radiatively active aerosol scheme. *Journal of Geophysical Research: Atmospheres* 124, 9099–9116. [doi:10.1029/2019JD030558](https://doi.org/10.1029/2019JD030558). [Open copy](https://par.nsf.gov/servlets/purl/10163605). Pp. 9102–9103, 9106–9108 and 9113–9114, Figs. 7, 9–11 and 16. Return to [the paired runs](#theory-13.4.2-p23) or [the order in the model](#theory-13.4.2-p24).
