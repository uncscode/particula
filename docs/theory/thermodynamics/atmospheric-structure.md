---
theorySection: true
theorySymbols:
  p: local-pressure@theory-1.5.1-p2
  g: local-gravity@theory-1.5.1-p2
  q: local-specific-humidity@theory-1.5.1-p3
  W: local-water-per-area@theory-1.5.1-p3
  i: local-layer-index@theory-1.5.1-p3
  ρ: local-mass-density@theory-1.5.1-p4
  z: local-height@theory-1.5.1-p4
  E: local-surface-supply@theory-1.5.2-p5
  P: local-precipitation@theory-1.5.2-p5
  I: local-sideways-inflow@theory-1.5.2-p5
  t: local-time@theory-1.5.2-p5
  C: local-net-condensation@theory-1.5.2-p6
description: Weigh the water vapor in two columns of air, find out why the one with the drier lower layer can hold more, and see what a single profile cannot say about exchange or long-term water loss.
---

# 1.5 Atmospheric structure and Earth-system reservoirs

<a id="theory-1.5"></a>
<a id="theory-1.5-fig1"></a>
![Profile A holds more water vapor than B between 1000 and 900 hPa, six units against four. B holds more between 900 and 700 hPa, six against three. Over both layers B has 20.4 kg/m² and A has 18.4.](../../images/atmospheric-structure/toc.svg)

<a id="theory-1.5-p1"></a>
Does moister air near the surface guarantee more water overhead? [Section 1.4](hydrostatic-balance.md) compared a parcel with the air around it. Now we weigh the water vapor in that surrounding air. Picture two columns of clear air at rest, both made up for this comparison. Between 1000 and 900 hPa, profile A averages 12 g of water vapor per kg of air and profile B only 8. Between 900 and 700 hPa the order flips, with 3 g in A and 6 in B. Over both layers B comes out ahead, with 20.4 kg of vapor above each square meter to A’s 18.4. Pressure measures the weight of the air overhead, so a layer that spans twice the pressure contains twice as much air, and its humidity counts twice as much. Each molecule in the picture stands for about 2.04 kg of vapor per square meter. The boxes are drawn by pressure and say nothing about height. Our comparison stops at 700 hPa, with most of the atmosphere still above.

## Knowledge graph

<a id="theory-1.5-fig2"></a>
<img src="../../images/atmospheric-structure/graph.svg" width="420" alt="Map of what moist surface air leaves open, using example profile B from 1000 to 700 hPa. The column is divided into three boxes of equal air mass. The lower box holds 4 marks of water vapor. Each of the two upper boxes holds 3, so the upper layer is drier per equal mass of air but adds 6 marks. The sum is 10 marks, or 20.4 kilograms per square meter, at about 2.04 per mark. Mixing moves vapor between the layers. Sea, land with plants, and ice trade vapor with the lower air, and wind crosses the sides. A slashed arrow runs from the sum to a label reading source unknown, because the sum cannot identify whether surfaces or wind supplied the vapor. Far above 700 hPa, dashed arrows show conditional steps. Some vapor may reach a cold trap, where ice forms and can limit how much water goes higher. In the route shown, sunlight splits water and some hydrogen escapes to space." />

<a id="theory-1.5-p2"></a>
The map takes profile B alone. Its ten marks are the ten in B’s column above. Each box spans 100 hPa and holds the same mass of air. The lower box has four marks. The two drier boxes above it have three each, so together they add six. The picture spreads the upper layer’s vapor evenly to show its mean. Mixing can carry vapor from one layer to the other and leave the sum alone. The ground can lie below the 1000 hPa level, and vapor from it must then cross that level to enter our sample. Now follow the slashed line. The sum cannot tell us whether the vapor rose from the surface or arrived on the wind.

<a id="theory-1.5-p3"></a>
Our sample stops at 700 hPa. Far above it, the dashed arrows reach a stretch of very cold air, the *cold trap*, where ice forms and can limit how much water reaches the heights where sunlight splits it. We will test each boundary in turn, first the top of the sample, then the surface, then space. To begin, we weigh the layers.

<a id="theory-1.5.1"></a>
## 1.5.1 Vertical atmospheric structure

### Weigh a layer by its pressure

<a id="theory-1.5.1-p1"></a>
The Miami balloon of [§1.4](hydrostatic-balance.md#theory-1.4.1-p1) recorded pressure, temperature and humidity on its way up [[1]](#igra "Durre et al. (2016) · IGRA v2.2, station USM00072202, nominal 1 June 2013 00 UTC, released 31 May 23:01 UTC · Pressure, temperature, dew point depression and geopotential height at each level."). Pressure is the useful one for weighing. In a column at rest, the pressure at the bottom of a layer exceeds the pressure at its top by the weight, per square meter, of what lies between. Our two columns are clear, so that is air and vapor with no drops or ice.

<a id="theory-1.5.1-p2"></a>
Let $p$ be the pressure in Pa and $g$ the acceleration of gravity, held constant at the [standard value](hydrostatic-balance.md#theory-1.4.1-p3) of 9.80665 m s⁻². Dividing the pressure difference by $g$ turns weight into mass. This is the hydrostatic balance of [Equation 1.4.1.1](hydrostatic-balance.md#theory-1.4.1-eq1) read as a scale [[2]](#sp "Seinfeld & Pandis (2016) · §1.4.2, p. 8, Eq. 1.1 · Hydrostatic balance."). A layer 100 hPa thick holds 10,000/9.80665, or about 1,020 kg of air per square meter. One 200 hPa thick holds 2,039 kg. Temperature does not enter. Warmer air of the same composition fills a deeper layer between the same two pressures, with the same mass.

<a id="theory-1.5.1-p3"></a>
Start with the lower layer of A. Each kilogram of its air carries 0.012 kg of vapor, so 1,020 kg of air holds 12.24 kg. Do the same for every layer and add. The vapor in a kilogram of air is the specific humidity $q$ of [§1.1](air-composition.md#theory-1.1.2-p5), the mass of vapor per mass of all the air, vapor included [[2]](#sp "Seinfeld & Pandis (2016) · §16.3, p. 670, Eq. 16.37 · Specific humidity per mass of moist air."). It suits this job because the pressure carries the vapor’s weight too. Number the layers with $i$. Let $\Delta p_i$ be the pressure at the bottom of layer $i$ minus the pressure at its top, and let $\bar q_i$ be the layer’s mean humidity in kg kg⁻¹, with every kilogram of air counted equally. The vapor per square meter $W$, in kg m⁻², is then

<a id="theory-1.5.1-eq1"></a>
[Equation 1.5.1.1](#theory-1.5.1-eq1)

$$
W=\sum_i\frac{\bar q_i\,\Delta p_i}{g}.
$$

<details class="theory-proof">
<summary>Show full derivation · From density to pressure thickness</summary>

<a id="theory-1.5.1-p4"></a>
Let $z$ be height in m and $\rho$ the density of the moist air in kg m⁻³. A slice of thickness $dz$ holds $\rho\,dz$ of air per square meter, and $q$ times that of vapor. Hydrostatic balance, $dp=-\rho g\,dz$, replaces $\rho\,dz$ by $-dp/g$. Pressure falls on the way up, so an upward integral runs from the higher pressure to the lower one. Swapping the limits absorbs the minus sign.

<a id="theory-1.5.1-eq2" tabindex="-1"></a>
[Equation 1.5.1.2](#theory-1.5.1-eq2) · Vapor between the pressures $p_\text{bottom}$ and $p_\text{top}$

$$
\begin{aligned}
W&=\int_{z_\text{bottom}}^{z_\text{top}} q\,\rho\,dz \\[4pt]
&=\frac{1}{g}\int_{p_\text{top}}^{p_\text{bottom}} q\,dp .
\end{aligned}
$$

<a id="theory-1.5.1-p5"></a>
Published column totals use the same integral, carried to the top of the data [[3]](#yuan "Yuan et al. (2023) · §2.3, p. 3520, Eq. 4 · Column water vapor as a pressure integral of specific humidity over gravity. We take gravity as constant and order the limits so that the result is positive."). Split it at the layer edges and define each layer’s mean over pressure.

<a id="theory-1.5.1-eq3" tabindex="-1"></a>
[Equation 1.5.1.3](#theory-1.5.1-eq3) · Layer mean

$$
\bar q_i=\frac{1}{\Delta p_i}\int_{\text{layer }i} q\,dp .
$$

<a id="theory-1.5.1-p6"></a>
Substitute the mean and [Equation 1.5.1.1](#theory-1.5.1-eq1) follows. With constant $g$, equal steps in pressure hold equal masses of moist air, so the pressure mean is the mass mean. The units work out as Pa divided by m s⁻², which is kg m⁻². If a record gives the ratio $w$ to dry air instead, convert every reading with $q=w/(1+w)$, both in kg kg⁻¹, before taking the mean.

</details>

<a id="theory-1.5.1-p7"></a>
Now finish A. Its upper layer holds 0.003 × 2,039 = 6.12 kg of vapor per square meter. The table is rounded after adding, so a total can differ in its last digit from the sum of the entries above it.

| Layer (hPa) | Air (kg m⁻²) | Vapor in A (kg m⁻²) | Vapor in B (kg m⁻²) |
| --- | ---: | ---: | ---: |
| 900–700 | 2,039 | 6.12 | 12.24 |
| 1000–900 | 1,020 | 12.24 | 8.16 |
| **1000–700** | **3,059** | **18.35** | **20.39** |

<a id="theory-1.5.1-p8"></a>
A leads by 4 g kg⁻¹ in the lower layer. B leads by 3 in the upper one, where every gram counts double, so B wins by 2.04 kg m⁻². B’s own upper layer is drier than its lower one. It wins there because it is moister than A. Averaging the two humidities without weights gives 7.5 for A and 7 for B, which picks the wrong column. Weighted by air mass, the averages are 6 and 6.67.

### Dry out the upper layer

<a id="theory-1.5.1-p9"></a>
Leave everything else fixed and lower the upper humidity of B from 6 to 5 g kg⁻¹, then to 4. Which column holds more each time? Decide before you read the output. Particula supplies only the value of gravity here. The sum is our own.

```python
import particula as par

standard_gravity = par.util.constants.STANDARD_GRAVITY  # m/s²
lower_thickness, upper_thickness = 10_000.0, 20_000.0  # Pa


def vapor_per_area(lower_humidity, upper_humidity):  # layer means, g/kg
    vapor_weight = (
        lower_humidity * lower_thickness + upper_humidity * upper_thickness
    ) / 1000  # Pa
    return vapor_weight / standard_gravity  # kg/m²


profile_a = vapor_per_area(12, 3)
print(f"A: {profile_a:.2f} kg/m²")
print("B aloft   kg/m²   B - A")
for upper_humidity in (6, 5, 4):
    profile_b = vapor_per_area(8, upper_humidity)
    difference = profile_b - profile_a
    print(f"{upper_humidity} g/kg    {profile_b:.2f}   {difference:+z.2f}")
```

```text
A: 18.35 kg/m²
B aloft   kg/m²   B - A
6 g/kg    20.39   +2.04
5 g/kg    18.35   +0.00
4 g/kg    16.32   -2.04
```

<a id="theory-1.5.1-p10"></a>
At 5 g kg⁻¹ the columns tie. B is then ahead by 2 g kg⁻¹ over 200 hPa and behind by 4 over 100 hPa, and the two products match. The plot fills in the values between and beyond.

<a id="theory-1.5.1-fig1"></a>
<img src="../../images/atmospheric-structure/plot.svg" width="415" alt="Water vapor between 1000 and 700 hectopascals, in kilograms per square meter, against the mean specific humidity of profile B's upper layer from 3 to 7 grams per kilogram. A dashed horizontal line holds profile A at 18.35. A solid line for profile B rises steadily from 14.28 to 22.43 and crosses it at 5. At 4, B holds 16.32, which is 2.04 below A. At 5 the profiles tie. At 6, B holds 20.39, which is 2.04 above A. A holds more to the left of the tie and B holds more to the right." />

[**Figure 1.5.1.1.**](#theory-1.5.1-fig1) With the rest fixed, B leads only above 5 g kg⁻¹ aloft. Both profiles are constructed. The vertical axis counts vapor between 1000 and 700 hPa and starts at 12.5 kg m⁻². Differences come from unrounded sums.

<a id="theory-1.5.1-p11"></a>
The ranking needs layer means, and a single reading may be far from one. If all four means were off by a third of a gram per kilogram, too low in A and too high in B, the lead would vanish. The ranking also needs the same two pressures for both columns. Stop at 800 hPa instead and the old mean for 900–700 hPa no longer applies. With humidity uniform within each layer, A would lead by 1.02 kg m⁻² at that lower ceiling. Now suppose A’s upper vapor all lay above 800 hPa, with 6 g kg⁻¹ there and none below. Its mean would still be 3, yet B would lead by 2.04. Whenever an edge moves, take a new mean.

<a id="theory-1.5.1-p12"></a>
What about all the water overhead? If the two columns held equal amounts of vapor everywhere outside our sample, B would stay 2.04 kg m⁻² ahead. Now let A average 1.0 g kg⁻¹ from 700 up to 300 hPa and B 0.4, with equal amounts in the rest. That adds 4.08 kg m⁻² to A and 1.63 to B, and A moves ahead by 0.41. Either ending is possible, so moister air below guarantees nothing about the total. What does the air above 700 hPa look like?

### Where the cooling stops

<a id="theory-1.5.1-p13"></a>
[Section 1.4](hydrostatic-balance.md#theory-1.4.4-p13) left us asking what shapes the air above and below its Miami levels. The balloon kept going, so we can look. These are its readings, separate from our two constructed profiles. The heights are geopotential heights. The balloon reached 1000 hPa at 146 m, just 142 m above the launch level.

| Pressure (hPa) | Height (m) | Time since release (min) | Temperature (°C) |
| ---: | ---: | ---: | ---: |
| 1016.14 | 4 | 0 | 26.7 |
| 700.00 | 3,188 | 11 | 8.6 |
| 300.00 | 9,694 | 33 | −31.3 |
| 130.44 | 15,022 | 52 | −72.5 |
| 123.95 | 15,322 | 53 | −72.7 |
| 100.00 | 16,596 | 57 | −71.5 |
| 50.00 | 20,745 | 72 | −59.6 |
| 10.00 | 31,238 | 104 | −38.1 |

<a id="theory-1.5.1-p14"></a>
The air cooled all the way to −72.7 °C, a little above 15 km. Higher up the readings turned warmer, with smaller reversals on the way, and reached −38.1 °C at 31 km [[1]](#igra "Durre et al. (2016) · IGRA v2.2, station USM00072202, nominal 1 June 2013 00 UTC · Reported pressure, geopotential height, elapsed time and temperature from the surface to 10 hPa."). The broad turn is clear. Its exact height is uncertain. The reading 300 m lower is only 0.2 °C warmer. Had we kept just the standard levels, such as 100 and 50 hPa, the coldest point would have moved up by 1.3 km. The balloon also took 53 minutes to reach its coldest reading and drifted as it rose, so the profile joins readings from different places and times. To compare the vapor in two such records, use the same pressure span in each. Before you explain a difference, check the heights, places, times and seasons of the readings.

<a id="theory-1.5.1-p15"></a>
Why does the cooling stop? Sunlight warms the ground and sea, and on average the air gets colder with distance from that warm surface. This is the *troposphere*, a layer of vigorous mixing, where rising air also cools as it expands. Above it lies the *stratosphere*. Ozone there absorbs ultraviolet sunlight, and temperature rises with height through most of the layer. The boundary between them, the *tropopause*, averages about 16 km over the equator and 8 km over the poles [[2]](#sp "Seinfeld & Pandis (2016) · §1.3, pp. 5–7 · Layers of the average temperature profile, the sun-warmed surface, mixing, ozone heating and tropopause heights. The WMO convention, a sustained cooling rate of 2 K km⁻¹ or less, is on p. 6."). One flight does not show which processes set its own temperatures. Nor have we applied the usual test for a tropopause, which looks at how fast temperature falls with height. We say only that this flight’s broad minimum lies near 15 km.

<a id="theory-1.5.1-p16"></a>
Weigh the Miami column with the same scale. The share of the air below 700 hPa was (1016.14 − 700)/1016.14, or 31%. About 88% lay below the coldest reading. A sample that stops at 700 hPa leaves more than two thirds of the air unweighed.

<a id="theory-1.5.1-p17"></a>
A boundary drawn from temperature lets air through. Air crosses the tropopause in both directions. Some slips sideways into the lowest stratosphere outside the tropics and returns within months, while air that rises slowly through the tropical tropopause can stay in the stratosphere for years [[4]](#kremser "Kremser et al. (2016) · §2.1, article pp. 4–6 · Routes into the stratosphere and typical times before return."). Its water fares differently. On that slow ascent the air becomes so cold that much of its vapor turns to ice and drops out. This freeze-drying is the main control on the water entering the stratosphere [[5]](#wmo "WMO (2022) · §5.2.3.1, p. 284 · Freeze-drying at the cold tropical tropopause, with methane oxidation as a source higher up."). The air gets through and most of its water stays behind. What crosses the boundary at the bottom?

<a id="theory-1.5.2"></a>
## 1.5.2 Ocean, land, ice and biosphere exchanges

<a id="theory-1.5.2-p1"></a>
B holds 2.04 kg m⁻² more vapor than A. It is tempting to say that B stands over a warmer sea, or that more water evaporated beneath it. The profile supports neither claim. It reports what is in the air at one moment, a *stock*. Evaporation, wind and rain are *flows*, amounts per time.

### Stir the column before adding water

<a id="theory-1.5.2-p2"></a>
Begin with a change that needs no supply at all. Let the two layers of A trade air until the lower one has dried from 12 to 8 g kg⁻¹. Nothing crosses the bottom, top or sides, and nothing condenses or evaporates. The lower layer has given up 4.08 kg m⁻² of vapor. The upper layer has twice the air, so its humidity rises by only half as much, from 3 to 5. These are the humidities of the tie in our figure. The lower layer’s mean humidity has fallen by a third and the sample still holds 18.35 kg m⁻². As in [§1.3](elemental-budgets.md#theory-1.3.3-p3), a transfer inside the boundary cancels from the total.

<a id="theory-1.5.2-p3"></a>
To reach B, another 2.04 kg m⁻² must come from outside. Suppose, for the sake of argument, that A did turn into B and stayed clear throughout, with no condensation on the way. A net 2.04 kg m⁻² of vapor could have come up through the 1000 hPa level. The same amount could instead have blown in through the sides. Either one accounts for the whole gain with every other net flow of vapor at zero. Vapor could also have come down through 700 hPa, or by several routes at once. The total cannot tell these histories apart, and it hides where the vapor went. B has 4.08 kg m⁻² less than A in the lower layer and 6.12 kg m⁻² more in the upper one. If vapor crosses the outer boundary only at the bottom, a net 6.12 kg m⁻² must cross 900 hPa upward.

<a id="theory-1.5.2-p4"></a>
Vapor that crosses the 1000 hPa level may have left the ground long before. In a column at rest, fixed pressures enclose a fixed mass, so a net 2.04 kg m⁻² of dry air must leave as the vapor arrives. Pressure levels also move up and down with the air. Count only what crosses a level relative to the level itself. If we shift an edge to another pressure, the stock can change simply because we sample different air.

### Close the budget at the ground

<a id="theory-1.5.2-p5"></a>
Extend the column from the actual sea or land surface to the top of the atmosphere and count water in every form, as vapor, drops and ice. Call this $W_\text{all}$, in kg m⁻². The opening at 700 hPa is gone. Let $E$ be the net flow of vapor up from the surface, counting evaporation from water, soil and leaves and the direct passage of snow and ice to vapor, less the dew and frost that form. Let $P$ be the rain, snow and other precipitation that reach the surface, counted as positive. Let $I$ be the net inflow through the sides of water in all forms. Each is in kg m⁻² per unit of time $t$. For this budget we neglect escape to space, water made or used by chemistry, and spray or snow blown off the surface. Condensation only moves water from the vapor count to the cloud count, so it drops out, and

<a id="theory-1.5.2-eq1"></a>
[Equation 1.5.2.1](#theory-1.5.2-eq1)

$$
\frac{dW_\text{all}}{dt}=E-P+I .
$$

<details class="theory-proof">
<summary>Show full derivation · Why condensation drops out</summary>

<a id="theory-1.5.2-p6"></a>
Keep one account for vapor and one for drops and ice, so that $W_\text{all}=W_\text{vap}+W_\text{cond}$. Let $C$ be the net rate, per square meter, at which vapor turns into drops and ice inside the column. It counts condensation and direct deposition onto ice, minus evaporation and sublimation of what is already in the air. Freezing and melting leave both accounts alone. Vapor loses what condensate gains.

<a id="theory-1.5.2-eq2" tabindex="-1"></a>
[Equation 1.5.2.2](#theory-1.5.2-eq2) · Vapor and condensate budgets

$$
\begin{aligned}
\frac{dW_\text{vap}}{dt}&=E+I_\text{vap}-C, \\[4pt]
\frac{dW_\text{cond}}{dt}&=C+I_\text{cond}-P .
\end{aligned}
$$

<a id="theory-1.5.2-p7"></a>
Add the two lines. The $-C$ and $+C$ cancel, and the two inflows add to $I=I_\text{vap}+I_\text{cond}$. That gives [Equation 1.5.2.1](#theory-1.5.2-eq1). Condensation removes vapor and precipitation removes water from the column. Subtracting condensation from the total as well would treat an internal transfer as a loss. A published form of this budget follows vapor alone and lets precipitation stand in for net condensation. We read that step as neglecting condensate that is stored or carried away [[6]](#seager "Seager & Henderson (2013) · pp. 7878–7879, Eqs. 5–6 and 13 · Column vapor budget with precipitation, evaporation and the divergence of vapor transport. We add condensate and reverse the sign of the transport term.").

</details>

<a id="theory-1.5.2-p8"></a>
The signs belong to the air. Evaporation is a gain for the column and an equal loss for the ocean beneath it. Put both inside one boundary and it cancels, like the sofa’s exchange in [§1.2](residence-times.md#theory-1.2.1-p7). A vapor profile gives only part of $W_\text{all}$. Two full counts of water in every form would fix the net effect of $E$, $P$ and $I$ over the time between them. They would still leave the separate flows unknown, because 3 kg in and 3 kg out leave the same stock as no exchange. To find out what supplied B, we would have to measure the flows as well.

### Who supplies the vapor?

<a id="theory-1.5.2-p9"></a>
Sea water evaporates. On land, water evaporates from soil and open water, and plants draw it up through their roots and release it from their leaves, which is called *transpiration*. Snow and ice can pass straight to vapor. Winds may carry any of it a long way before it falls [[7]](#ipcc "Douville et al. (2021) · IPCC AR6 WGI, Ch. 8, §8.1.1.2 and Fig. 8.1, pp. 1060–1062 · Evaporation, transpiration, sublimation, transport and precipitation. Footnote 1, p. 1060, includes transpiration in evaporation."). To apply our budget to a whole region, add each term over its area and over a year. One global assessment gives the ocean and land flows below, each with ±10%, without saying what confidence that range represents [[7]](#ipcc "Douville et al. (2021) · IPCC AR6 WGI, Ch. 8, Fig. 8.1, p. 1061 · Annual water fluxes with their stated ranges. We convert volumes at 1,000 kg m⁻³."). The totals and the signs on the transport are ours. The transport counts vapor only, which stands in for $I$.

| Global flow (10¹⁵ kg yr⁻¹) | Ocean | Land | Total |
| --- | ---: | ---: | ---: |
| Into the air, $E$ | 470 | 74 | 544 |
| Out as rain and snow, $P$ | 424 | 120 | 544 |
| Net inflow of vapor, $I$ | −46 | +46 | 0 |

<a id="theory-1.5.2-p10"></a>
Read down each column. $E-P+I$ is zero, so these rounded flows imply no net change in the water stored in the air over the year. Evaporation from land alone could not supply all the rain and snow that fall there. A net 46 units a year arrive from the air over the ocean. That yearly delivery does not tell us how much vapor is overhead. The 74 for land already includes transpiration, so adding a separate line for plants would count that water twice. The authors caution that their best estimates need not close exactly [[7]](#ipcc "Douville et al. (2021) · IPCC AR6 WGI, Ch. 8, Fig. 8.1 and caption, p. 1061 · Global water stores and fluxes, with a caution about closure."). These are the same rounded flows we met in [§1.3](elemental-budgets.md#theory-1.3.2-p2).

<a id="theory-1.5.2-p11"></a>
The stores are even less equal. In units of 10¹⁵ kg, the ocean holds about 1,340,000, ice 26,000, the air 13 and living things about 1 [[7]](#ipcc "Douville et al. (2021) · IPCC AR6 WGI, Ch. 8, Fig. 8.1a, p. 1061 · Water stores of the ocean, ice, atmosphere and biosphere."). A small store can still carry a large flow. The air holds 13 units and passes 544 a year, which is why water stays aloft for [only days on average](elemental-budgets.md#theory-1.3.2-p3). The estimates come from different methods and periods, so read them for scale.

<a id="theory-1.5.2-p12"></a>
How large is our contrast beside this traffic? Spread evenly over the Earth and the year, those 544 units bring about 2.9 kg of water into the air above each square meter every day. The same amount leaves, so the net change is zero. The 2.04 kg m⁻² difference between A and B is of similar size. A global average cannot forecast any one place, but a gap this small is by itself no sign of a lasting difference. If water keeps passing through the air, when is any of it lost for good?

<a id="theory-1.5.3"></a>
## 1.5.3 Long-term atmospheric evolution

### Follow the hydrogen upward

<a id="theory-1.5.3-p1"></a>
Move the boundary out once more, so that it encloses the air, ocean, land and ice together. Evaporation and rain are now internal and cost the planet nothing. Sunlight can split water high in the air, but the pieces can still recombine. The loss becomes permanent when the hydrogen escapes to space. Only a supply from the planet’s interior or from space could then make up for it.

<a id="theory-1.5.3-p2"></a>
Water vapor first has to get that high, and very cold air stands in the way. In very cold air, water vapor can form ice once the air is saturated with respect to ice. If the ice settles out, less water is left to continue upward. The coldest stretch of the climb limits what gets through, which is why it is called a cold trap. Even before the air reaches the trap, the tropical upper troposphere is far drier than the air near the surface [[8]](#gronoff "Gronoff et al. (2020) · §4.2.1.1, p. 42 · Fall in water vapor from the tropical surface to the upper troposphere and freeze-drying at the cold trap."). The Miami balloon met very cold air near 15 km, but one temperature profile does not show where any air or water went.

<a id="theory-1.5.3-p3"></a>
The trap leaks. Strong storms can throw ice above it. Methane, which our map leaves out, passes through without freezing and hands over its hydrogen when it breaks down higher up. Hydrogen must then diffuse through thinner and thinner air, and on Earth today that upward supply limits the escape [[8]](#gronoff "Gronoff et al. (2020) · §4.2.1.1, p. 42 · Overshooting ice and methane. §3.1.3, p. 30 · Diffusion-limited hydrogen escape from Earth.") [[9]](#cooke "Cooke et al. (2026) · p. 484 · Cold trap, methane as a carrier of hydrogen, diffusion-limited escape and estimates for earlier times."). While supply sets the pace, stronger ultraviolet light alone need not speed the loss. Today’s rate is a poor guide to the distant past. Some estimates put escape much faster before oxygen built up in the air [[9]](#cooke "Cooke et al. (2026) · p. 484 · Earlier estimates of faster escape before the rise of oxygen, cited there.").

<a id="theory-1.5.3-p4"></a>
So the opening question returns at the scale of a planet. Does moist air at the surface guarantee rapid water loss? No. The loss depends on how much hydrogen reaches the upper air. Neither A nor B can tell us, because both end far below the trap.

<a id="theory-1.5.3-p5"></a>
Now change the case. Keep the surface air, the pressures and the rate of ascent as they are and warm the coldest stretch. Air that was saturated there could now keep more vapor, and the supply of hydrogen aloft could rise. Air already too dry to form ice would carry no more than before. Would the ocean disappear? We could not say yet. We would need the rate of escape, how long it lasted, how much water there was at the start and how much was added along the way.

### What keeps the ocean liquid?

<a id="theory-1.5.3-p6"></a>
Holding on to water is only half of it. An ocean can also freeze or evaporate. Over geological time, volcanoes and heated rock release carbon dioxide, which warms the surface. Rain and carbon dioxide slowly dissolve silicate rock, and part of what dissolves is buried in carbonate sediments. If a warmer, wetter climate speeds up this *weathering*, it draws down carbon dioxide faster and opposes the warming. A cooler climate does the reverse [[10]](#walker "Walker, Hays & Kasting (1981) · pp. 9776–9777 · Proposed negative feedback between surface temperature, silicate weathering and carbon dioxide. The abstract calls its quantitative details speculative.").

<a id="theory-1.5.3-p7"></a>
The feedback comes with conditions. It needs liquid water, a steady supply of fresh rock and a continuing release of carbon dioxide. In a model of planets without plate tectonics, weathering stops responding to climate once all the fresh rock is being used up, and carbon dioxide can build up. If too little is released, the surface can freeze over [[11]](#foley "Foley & Smye (2018) · preprint pp. 5–6 · Supply-limited weathering, low outgassing and the model’s assumption of ample surface water. A model of planets without plate tectonics."). The strength of the feedback on Earth is uncertain too. One model could match the record of the last 100 million years only if weathering responds less to temperature than usually assumed, if rock was harder to weather in the past, or both [[12]](#krissansen "Krissansen-Totton & Catling (2017) · pp. 3–4 · Inferred temperature dependence and weatherability over 100 million years, for timescales beyond about 1,000 years.").

<a id="theory-1.5.3-p8"></a>
The starting point can matter as much as the balance. One study combines its own climate simulations with earlier work and argues that Earth under today’s sunlight has three stable states, with liquid oceans, frozen over, or with most of its water in the air as steam. Its simulated Venus starts hot and steamy and never forms an ocean, while the same mechanism does not stop oceans from forming on early Earth [[13]](#turbet "Turbet et al. (2021) · title and preprint pp. 1, 3 and 6 · Three stability states for present-day Earth, and nightside clouds that prevent condensation on early Venus."). Other simulations start Venus with water at the surface and can keep it temperate for most of its history [[14]](#way "Way & Del Genio (2020) · Preprint pp. 1–2, key points, abstract and plain language summary · Temperate climates sustained when surface water is present from the start."). The two sets of models differ in more than their starting water, and no observation we have cited decides between their histories. In the first study’s account of Earth, sunlight alone does not settle whether there is an ocean.

<a id="theory-1.5.3-p9"></a>
When someone calls a planet *habitable* over the long term, ask what has been assumed.

| Assumption | What would undermine it |
| --- | --- |
| Little hydrogen reaches the upper air | A warmer trap, or gases such as methane that pass it |
| Hydrogen escapes slowly | A larger supply of hydrogen from below |
| Weathering responds to climate | Too little fresh rock, or no liquid water |
| Enough carbon dioxide is released, but not too much | Volcanic activity that fades or surges |
| Water could condense at the start | A hot, steamy start under sunlight too strong for the steam to condense |

<a id="theory-1.5.3-p10"></a>
Liquid water is one requirement for life as we know it [[9]](#cooke "Cooke et al. (2026) · p. 484 · Liquid water as a requirement for life as we know it."). A planet that meets every line of the table could still be hostile for reasons we have not listed. The table is a set of questions and gives no threshold.

### Back to the two columns

<a id="theory-1.5.3-p11"></a>
We asked whether moister air near the surface guarantees more water overhead. It does not. Profile B was drier than A at the bottom and still held 2.04 kg m⁻² more between 1000 and 700 hPa, because it was moister than A in the upper layer, where there is twice as much air. With equal amounts everywhere else, B leads over the full column too. Lower its upper humidity from 6 to 5 g kg⁻¹ and the lead is gone. The sum was silent about the air above 700 hPa, about where the vapor came from and about whether an ocean would last. Each of those questions has its own boundary and needs evidence that this profile does not contain.

> Weigh each layer by the pressure it spans. Then name the boundary before you call a transfer a loss.

<a id="theory-1.5.3-p12"></a>
Every comparison in this chapter needs the same care. Say what each number is divided by, which boundary encloses it, which forms are counted and which pressures it covers. One step we passed over quickly. When sunlight splits a water molecule, it leaves fragments that react readily with other gases. When does a fragment react so fast that its supply and loss nearly balance at every moment? [Section 2.1](../chemistry/reaction-kinetics.md#theory-2.1) takes up that question.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="igra"></a>
[1] Imke Durre, Xungang Yin, Russell S. Vose, Scott Applequist, Jeff Arnfield, Bryant Korzeniewski and Bruce Hundermark (2016). *Integrated Global Radiosonde Archive (IGRA), Version 2*. NOAA National Centers for Environmental Information. [doi:10.7289/V5X63K0Q](https://doi.org/10.7289/V5X63K0Q), with a [landing page](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc:C00975). Version 2.2, station USM00072202, nominal 1 June 2013 00 UTC, accessed 22 December 2026. [Station file](https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/USM00072202-data.txt.zip). Heights are geopotential. Return to [the balloon](#theory-1.5.1-p1) or [the coldest reading](#theory-1.5.1-p14).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §1.3, pp. 5–7, §1.4.2, p. 8, Eq. 1.1, and §16.3, p. 670, Eq. 16.37. Return to [hydrostatic balance](#theory-1.5.1-p2), [specific humidity](#theory-1.5.1-p3) or [the named layers](#theory-1.5.1-p15).

<a id="yuan"></a>
[3] Peng Yuan and colleagues (2023). “Characterisations of Europe’s integrated water vapour and assessments of atmospheric reanalyses using more than 2 decades of ground-based GPS.” *Atmospheric Chemistry and Physics* 23, 3517–3541. [doi:10.5194/acp-23-3517-2023](https://doi.org/10.5194/acp-23-3517-2023). §2.3, p. 3520, Eq. 4. [Return to the pressure integral](#theory-1.5.1-p5).

<a id="kremser"></a>
[4] Stefanie Kremser and colleagues (2016). “Stratospheric aerosol—Observations, processes, and impact on climate.” *Reviews of Geophysics* 54, 278–335. [doi:10.1002/2015RG000511](https://doi.org/10.1002/2015RG000511). §2.1, article pp. 4–6. [Return to air crossing the tropopause](#theory-1.5.1-p17).

<a id="wmo"></a>
[5] World Meteorological Organization (2022). [*Scientific Assessment of Ozone Depletion: 2022*](https://csl.noaa.gov/assessments/ozone/2022/downloads/2022OzoneAssessment.pdf). GAW Report No. 278. §5.2.3.1, p. 284. [Return to freeze-drying](#theory-1.5.1-p17).

<a id="seager"></a>
[6] Richard Seager and Naomi Henderson (2013). “Diagnostic Computation of Moisture Budgets in the ERA-Interim Reanalysis with Reference to Analysis of CMIP-Archived Atmospheric Model Data.” *Journal of Climate* 26, 7876–7901. [doi:10.1175/JCLI-D-13-00018.1](https://doi.org/10.1175/JCLI-D-13-00018.1), with an [author copy](https://ocp.ldeo.columbia.edu/res/div/ocp/pub/seager/SeagerHenderson2013.pdf). pp. 7878–7879, Eqs. 5–6 and 13. [Return to the column budget](#theory-1.5.2-p7).

<a id="ipcc"></a>
[7] Hervé Douville and colleagues (2021). “Water Cycle Changes.” In *Climate Change 2021: The Physical Science Basis*, Chapter 8. Cambridge University Press. [doi:10.1017/9781009157896.010](https://doi.org/10.1017/9781009157896.010). §8.1.1.2, pp. 1060–1062, and Fig. 8.1, p. 1061, in the corrected version. The totals are our sums. We convert volumes at 1,000 kg m⁻³ and round the ocean store, since sea water is a little denser. Return to [the suppliers of vapor](#theory-1.5.2-p9), [the closure caution](#theory-1.5.2-p10) or [the stores](#theory-1.5.2-p11).

<a id="gronoff"></a>
[8] Guillaume Gronoff and colleagues (2020). “Atmospheric Escape Processes and Planetary Atmospheric Evolution.” *Journal of Geophysical Research: Space Physics* 125, e2019JA027639. [doi:10.1029/2019JA027639](https://doi.org/10.1029/2019JA027639), with an [open copy](https://authors.library.caltech.edu/records/7n42v-wnk71). §3.1.3, p. 30, and §4.2.1.1, p. 42. Return to [the cold trap](#theory-1.5.3-p2) or [its leaks and the limit on escape](#theory-1.5.3-p3).

<a id="cooke"></a>
[9] Gregory Cooke, Dan Marsh, Catherine Walsh, Felix Sainsbury-Martinez and Marrick Braam (2026). “The oxygen valve on hydrogen escape since the great oxidation event.” *Climate of the Past* 22, 483–504. [doi:10.5194/cp-22-483-2026](https://doi.org/10.5194/cp-22-483-2026). p. 484. Return to [hydrogen escape](#theory-1.5.3-p3) or [liquid water and life](#theory-1.5.3-p10).

<a id="walker"></a>
[10] James C. G. Walker, P. B. Hays and J. F. Kasting (1981). “A negative feedback mechanism for the long-term stabilization of Earth’s surface temperature.” *Journal of Geophysical Research* 86(C10), 9776–9782. [doi:10.1029/JC086iC10p09776](https://doi.org/10.1029/JC086iC10p09776). pp. 9776–9777. [Return to the weathering feedback](#theory-1.5.3-p6).

<a id="foley"></a>
[11] Bradford J. Foley and Andrew J. Smye (2018). “Carbon Cycling and Habitability of Earth-Sized Stagnant Lid Planets.” *Astrobiology* 18, 873–896. [doi:10.1089/ast.2017.1695](https://doi.org/10.1089/ast.2017.1695), with a [preprint](https://arxiv.org/abs/1712.03614). Preprint pp. 5–6. [Return to the limits of weathering](#theory-1.5.3-p7).

<a id="krissansen"></a>
[12] Joshua Krissansen-Totton and David C. Catling (2017). “Constraining climate sensitivity and continental versus seafloor weathering using an inverse geological carbon cycle model.” *Nature Communications* 8, 15423. [doi:10.1038/ncomms15423](https://doi.org/10.1038/ncomms15423). pp. 3–4. [Return to the strength of the feedback](#theory-1.5.3-p7).

<a id="turbet"></a>
[13] Martin Turbet, Emeline Bolmont, Guillaume Chaverot, David Ehrenreich, Jérémy Leconte and Emmanuel Marcq (2021). “Day–night cloud asymmetry prevents early oceans on Venus but not on Earth.” *Nature* 598, 276–280. [doi:10.1038/s41586-021-03873-w](https://doi.org/10.1038/s41586-021-03873-w), with a [preprint](https://arxiv.org/abs/2110.08801). Preprint pp. 1, 3 and 6. [Return to the starting states](#theory-1.5.3-p8).

<a id="way"></a>
[14] M. J. Way and Anthony D. Del Genio (2020). “Venusian Habitable Climate Scenarios: Modeling Venus Through Time and Applications to Slowly Rotating Venus-Like Exoplanets.” *Journal of Geophysical Research: Planets* 125, e2019JE006276. [doi:10.1029/2019JE006276](https://doi.org/10.1029/2019JE006276), with a [preprint](https://arxiv.org/abs/2003.05704). Preprint pp. 1–2, key points, abstract and plain language summary. [Return to a wet start](#theory-1.5.3-p8).
