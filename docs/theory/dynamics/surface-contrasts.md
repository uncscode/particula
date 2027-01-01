---
theorySection: true
theorySymbols:
  h: local-stirred-depth@theory-7.5.1-p23
  F: local-kinematic-heat-flux@theory-7.5.1-p23
  x: local-distance-inland@theory-7.5.1-p23
  γ: local-gradient-above@theory-7.5.1-p23
  U: local-breeze-speed@theory-7.5.1-p23
  p: local-pressure@theory-7.5.1-p7
  ρ: local-air-density@theory-7.5.1-p7
  g: local-gravity@theory-7.5.1-p7
  T: local-temperature@theory-7.5.1-p7
  a: local-fitted-rise@theory-7.5.1-p20
  n: local-fitted-power@theory-7.5.1-p20
  C: local-particle-concentration@theory-7.5.2-p2
  v: local-deposition-velocity@theory-7.5.2-p2
  J: local-loss-to-ground@theory-7.5.2-p2
  b: local-edge-ratio@theory-7.5.2-p8
  l: local-edge-length@theory-7.5.2-p8
  W: local-strip-width@theory-7.5.2-p8
  d: local-distance-from-edge@theory-7.5.2-p17
  D: local-fog-drip@theory-7.5.2-p26
description: Follow sea air inland to a hay field beside a forest, and see why neighbours can share the same air but not the same loss, and why a clean beach can hide smoke aloft.
---

# 7.5 Surface heterogeneity and local circulation

<a id="theory-7.5"></a>
<a id="theory-7.5-fig1"></a>
![Side view of sea, field and forest under one sun. Cool sea air blows inland with a thin sheet of smoke aloft. From the shoreline a warm stirred layer grows deeper with distance. At the beach it is still below the smoke, and the monitor shows 5 dots. At 4 km it has reached the smoke and stirred it down, and an identical monitor shows 14 dots, though nothing was emitted in between. At the forest edge the first tree holds 3 caught dots and the next two hold 1 each.](../../images/surface-contrasts/toc.svg)

<a id="theory-7.5-p1"></a>
A monitor stands in a hay field and reads 14 µg m⁻³ of fine particles. The sea lies 4 km to the west, and a breeze blows in from there. A forest closes the field farther inland, and an arm of it reaches past the monitor, 100 m to the south. A map gives the whole district this one reading and one speed at which the ground catches particles. Would a second monitor on the beach also read 14, or one in a town farther inland? And does the forest catch only as much as the hay?

## Knowledge graph

<a id="theory-7.5-fig2"></a>
<img src="../../images/surface-contrasts/graph.svg" width="440" alt="Concept map with five groups around a central question, what can one monitor speak for. Square cards and solid arrows show air that moves. Rounded cards and beaded arrows show a surface that changes the air. The centre compares three places. The air holds 5 micrograms per cubic metre at the beach, 13.7 at the monitor 4 kilometres inland, which the opening rounds to 14, and 13.7 in the forest beside it. Beach and monitor stand on the same hay field, and the forest takes smoke from the air 5 times as fast as hay. So the ground takes 18 micrograms per square metre each hour at the beach, 49 at the monitor and 246 in the forest. Only the monitor is measured. It shares its ground with the beach and its air with the forest, and the loss needs both. Top left, bars split the midday net radiation. Heating of the air takes 10 watts per square metre over the sea, 200 over the field and 300 over the forest. Most of the sea's share goes into the water, and much of the land's share makes vapor. This uneven heating makes the wind. Top right, the breeze blows at the ground toward the warm side, from sea to land by day and more weakly from land to sea at night, with a return flow aloft. The breeze carries sea air inland, and warm land heats that air from below. The next card shows the result. A stirred layer grows inland from the beach. It meets a smoke sheet, 150 to 200 metres up, at 1.7 kilometres and holds all of it by 3 kilometres. The beach reads 5 and the monitor at 4 kilometres reads 13.7, with no new source. So the layer sets the reading by stirring smoke down from aloft. Bottom left, day heat lifts air out of a valley and night cold pools it on the flat floor. The same smoke for 10 hours adds 36 micrograms per cubic metre to the night pool, 100 metres deep, and 2.4 to the deep air by day. The valley hides its pool from a station on the ridge. Bottom right, the breeze carries air across a forest edge. The hay takes 49 micrograms per square metre each hour. The first trees take 739, which falls to 246 deeper in the forest, so with the edge factor chosen here the first trees take 3 times the inner loss. Each ground sets its own speed of loss.">

<a id="theory-7.5-p2"></a>
Start at the centre. The monitor has two neighbours, the hay near the beach and the forest beside it. At each of them the ground takes a different amount than at the monitor, for two different reasons. We chose the numbers on the map to keep the sums simple.

<a id="theory-7.5-p3"></a>
The top half of the map explains the air, as §7.5.1 does. The sun heats land and sea unequally, that sets off a breeze, and the breeze changes as it crosses warm land. The bottom half is for §7.5.2, with a forest edge and a valley. We begin with the sun.

<a id="theory-7.5.1"></a>
## 7.5.1 Contrasting surface energy budgets

### The sea gains the most energy and warms the air least

<a id="theory-7.5.1-p1"></a>
It is noon under a clear sky. As in [§7.2](boundary-layer.md#theory-7.2.1-p1), the *net radiation* is what a surface gains from sunlight and heat radiation, less what it reflects and emits. The surface has to pass all of it on, into the ground, into evaporation or into the air. Here are three neighbours at the same hour. Before you look at the last row, guess which heats the air most.

| W m⁻² at noon | Sea | Hay field | Forest |
| --- | ---: | ---: | ---: |
| Net radiation | 600 | 500 | 580 |
| Into the water, soil or wood | 480 | 50 | 30 |
| Evaporation | 110 | 250 | 250 |
| Heats the air | 10 | 200 | 300 |

<a id="theory-7.5.1-p2"></a>
The sea gains the most and gives the air almost nothing. Sunlight reaches metres down into water, and stirring spreads the warmth deeper still [[1]](#stull "Stull (2017) · §11.7.4, p. 356 · Water is partly transparent and sometimes turbulent, so its heat is spread over metres to tens of metres, while land warms in a thin top layer."). Most of what the sea does pass to the air goes as vapor, typically ten times as much as goes as warmth [[1]](#stull "Stull (2017) · §3.6.2, p. 74, Eq. 3.56 · A typical ratio of heating to evaporation of 0.1 over oceans and lakes."). The land cannot store much, so more is left for the air. Our forest is darker than our hay, so it keeps more of the sunlight and heats the air more. In one Dutch study a low bog reflected more than the forest beside it, and on average gave the air only 62% as much heat [[2]](#klaassen "Klaassen et al. (2002) · pp. 237–239, Figs. 9 and 10a · In June 1995 a bog beside a larch forest had on average 77% of the forest’s net radiation and 62% of its sensible heat flux. The bog reflected more sunlight."). The wetter ground of §7.2 took in the same 500 as our hay and gave the air only 150.

<a id="theory-7.5.1-p3"></a>
First take air that stays over the hay for three hours under those 200 W m⁻². If the heat stays in the lowest 800 m, that air warms by 2.2 K on average. Over the sea the same sum gives 0.1 K. Two kelvin between land and sea is not much. Can it start a wind?

### Warm land pulls in sea air

<a id="theory-7.5.1-p4"></a>
Where does the air move first, near the ground or high up? Many people guess near the ground, because we feel the breeze there. In the simplest picture it starts aloft. Warm air expands, so the column over land [stands a little taller](balanced-flow.md#theory-7.1.2-p5) than the one over the sea. High up, more of the land’s air now lies above you, and the pressure is higher than at the same height over the sea. Air leaves toward the sea up there. Only then does the pressure at the ground fall over land, and cool sea air moves in below [[1]](#stull "Stull (2017) · §17.3.4, pp. 654–655, Figs. 17.12–17.13 · Outflow aloft first, then lower surface pressure over land, then the breeze near the ground."). Air sinking over the sea closes the loop. In nature the steps overlap.

<a id="theory-7.5.1-p5"></a>
The push is small. At the ground it is at most [about 70 Pa](#theory-7.5.1-eq2), less than a thousandth of the air’s pressure. Yet spread over 30 km, that could bring calm air to 7 m s⁻¹ in an hour if nothing resisted. At first the breeze runs from high to low pressure and not along the height contours of [§7.1](balanced-flow.md#theory-7.1.1-p8), because in an hour or two the Earth’s turning bends it only a little. Fully developed sea breezes blow at 1 to 10 m s⁻¹ at the coast [[1]](#stull "Stull (2017) · §17.3.4, p. 656 · Wind 10 m above the ground at the coast, 1 to 10 m/s and typically 6, once the breeze is fully developed."). We take 5. At night the land is the colder side, and a weaker breeze blows from land to sea [[1]](#stull "Stull (2017) · §17.3.4, p. 656 · A weaker, reversed land breeze at night."). So by midnight our monitor samples land air.

<details class="theory-proof">
<summary>Show full derivation · From heat to pressure to wind</summary>

<a id="theory-7.5.1-p6"></a>
Spread heat over a column of air 800 m deep, with a density of 1.2 kg m⁻³ and a heat capacity of 1005 J kg⁻¹ K⁻¹. Three hours at 200 W m⁻² bring 2.16 MJ to each square metre and warm the column by 2.24 K. Over the sea it is 0.11 K. The difference is $\Delta T=2.13$ K. This is an average over the whole depth. The ground itself differs from the sea by more, and one textbook gives 5 K or more between warm land and cooler water for a sea breeze [[1]](#stull "Stull (2017) · §17.3.4, p. 654 · A land–sea temperature difference of 5 °C or more.").

<a id="theory-7.5.1-p7"></a>
Air weighs less when it is warm. Let $\rho$ be the density of the air, $g=9.8$ m s⁻², $T=288$ K its temperature and $h_\text{warm}$ the depth that was heated. Going up through the warm layer, the pressure falls less than it does over the sea, by

<a id="theory-7.5.1-eq2" tabindex="-1"></a>
[Equation 7.5.1.2](#theory-7.5.1-eq2) · Pressure difference between warm and cool columns

$$
\Delta p=\rho\,g\,h_\text{warm}\,\frac{\Delta T}{T}=70\ \text{Pa}.
$$

<a id="theory-7.5.1-p8"></a>
At the start all of it is found aloft, as higher pressure over land. If enough air has left to even out the pressure at 800 m, all of it is found at the ground, as lower pressure over land. In between it is shared. Only 0.7% of the air in the heated 800 m has to leave for that. Over 30 km the full difference speeds air up by $\Delta p/(\rho\times30\ \text{km})=1.9\times10^{-3}$ m s⁻² and gives 7 m s⁻¹ in an hour. This is an upper estimate. The heating builds slowly, the push is shared with the flow aloft, drag takes some, and the cool air that arrives weakens the contrast. After some hours the [turning of the Earth](balanced-flow.md#theory-7.1.1-p8) bends the breeze along the coast. We assumed that all the land is hay. Forest farther inland would make the contrast larger.

</details>

### Sea air needs distance to become land air

<a id="theory-7.5.1-p9"></a>
The distance that air has travelled over the surface now below it is its *fetch*. At the monitor the fetch over hay is 4 km, which takes the air 13 minutes.

<a id="theory-7.5.1-p23"></a>
The cool sea air is warmed from below, and a new stirred layer grows upward from the ground. This layer can deepen inland even when a strong onshore wind prevents a separate sea-breeze circulation [[3]](#wh "Wallace & Hobbs (2006) · pp. 409–410, Fig. 9.35 · Heating over land produces a growing internal layer even without a distinct sea breeze."). This is [the morning of §7.2](boundary-layer.md#theory-7.2.3-eq1) again, with the time replaced by the distance $x$ from the shore over the wind $U$. Here we count only the heat from the ground. The warm air drawn down from above, which §7.2 did count, would make the layer [18% deeper](#theory-7.5.1-p16).

<a id="theory-7.5.1-p28"></a>
Let $h$ again be the depth of the stirred layer. To compare air at different heights we use its [potential temperature](boundary-layer.md#theory-7.2.2-p2), the temperature it would have if brought to one standard pressure with no heat added or lost. Let $\gamma$ be the rise of potential temperature with height in the sea air, here 5 K per kilometre. Let $F$ be the heat flux from the ground divided by the air’s density and heat capacity, here 0.166 K m s⁻¹. Then [[1]](#stull "Stull (2017) · §17.3.4, p. 655, Eq. 17.10 · Depth of the heated layer that grows inland from the shore, for a steady wind and heat flux.")

<a id="theory-7.5.1-eq1"></a>
[Equation 7.5.1.1](#theory-7.5.1-eq1)

$$
h=\sqrt{\frac{2\,F\,x}{\gamma\,U}}.
$$

<a id="theory-7.5.1-p10"></a>
The layer is 115 m deep after 1 km and 230 m after 4 km. To double the depth takes four times the distance.

<a id="theory-7.5.1-p11"></a>
Now let the sea air hold 5 µg m⁻³ of particles. With it drifts a sheet of smoke, between 150 and 200 m above the ground, that holds 40 more. Nobody burns anything on the way. We let this air reach the shore unstirred, because the sea warms it so weakly. What do monitors at the ground read near the beach, 1 km inland and in our hay field?

<a id="theory-7.5.1-fig1"></a>
![Two charts. The left one has two parts that share the distance inland, from 0 to 6 kilometers. The upper part is a side view up to 300 meters. A stirred layer starts at zero depth on the beach and grows inland, fast at first and then more slowly, to 282 meters at 6 kilometers. A smoke sheet lies between 150 and 200 meters. The layer reaches its base at 1.7 kilometers and its top at 3 kilometers, and beyond that no sheet is left. The lower part is the monitor near the ground. It reads 5 micrograms per cubic meter up to 1.7 kilometers, climbs to 15 at 3 kilometers, then falls slowly. A dot marks the hay field at 4 kilometers, where it reads 13.7. At 6 kilometers it reads 12.1. The right chart shows particle loss to the trees, divided by the loss deep in the forest, against distance from the windward edge. It is 3 at the edge, 1.07 at 100 meters and almost 1 at 300 meters. Dashed lines mark the mean over a whole strip of forest: 1.58 for a strip 100 meters wide, 1.20 for 300 meters and 1.06 for 1000 meters. The last line runs past the end of the axis.](../../images/surface-contrasts/charts.svg)

**Figure 7.5.1.1.** The constructed case. Left, a stirred layer grows inland under the breeze. The monitor below it reads 5 µg m⁻³ until the layer reaches the smoke at 1.7 km. The reading peaks at 15 just past 3 km, where the layer has taken in the whole sheet, and then falls as the same smoke is spread through more air. The dot is our hay field. The chart lets the smoke mix down at once. Right, the loss to the trees where wind blows into a forest, compared with the loss deep inside. We come to it [below](#theory-7.5.2-p8). Dashed lines give the mean over strips of three widths.

<a id="theory-7.5.1-p12"></a>
They read 5, 5 and 13.7, which is the 14 we began with. The smoke was over the beach all the time, above the reach of any monitor there. It comes down only where the stirred layer has grown up to it. So clean air at the beach did not mean clean air above it, and a jump in the reading inland did not mean a source nearby. Monitors at the ground cannot tell, because a fire between them would give the same 5 and 14. A look at the air above the beach can.

<a id="theory-7.5.1-p13"></a>
A real rise comes later and is less sharp, because eddies need about three minutes to carry the smoke down, and by then the air has moved on by 1 km, to about our monitor. The effect is well known where smoke from stacks near the shore drifts inland [[4]](#boem "Snyder, Thakur and Paumier (2023) · §3, p. 11, Fig. 1 · A plume in stable sea air meets the growing layer over land and is mixed down to the ground."). It is called *shoreline fumigation*. Its place is hard to predict, because small errors in the depth of the layer can move it a long way [[4]](#boem "Snyder, Thakur and Paumier (2023) · §3.1, p. 13, quoting Stunder and SethuRaman (1985) · Small differences in the predicted height of the layer could cause serious errors in where the smoke lands.").

<details class="theory-proof">
<summary>Show full derivation · Depth and smoke along the fetch</summary>

<a id="theory-7.5.1-p14"></a>
We assume that the sea air arrives unstirred, that wind and heat flux are steady, and that eddies mix the layer at once. If the air arrived already stirred to 100 m, the beach would still read 5 and the monitor 13.0. To reach a depth $h$, the ground must supply the heat that brings all the air below $h$ to the potential temperature found there. That is a triangle of height $h$ and base $\gamma h$, so it takes $\tfrac12\gamma h^2$. By the time the air has come a distance $x$ the ground has supplied $Fx/U$. Setting the two equal gives [Equation 7.5.1.1](#theory-7.5.1-eq1). It also says that the layer has warmed by $\gamma h$, which is 1.2 K at the monitor. The growing layer of friction and heat below an edge is often called an *internal boundary layer*.

<a id="theory-7.5.1-p15"></a>
The layer reaches the bottom of the sheet, at 150 m, after 1.7 km, and its top, at 200 m, after 3.0 km. In between, the smoke taken in so far is spread through the whole layer. The sheet held $40\times50=2000$ µg above each square metre, and that amount is spread through a depth $h$. Smoke lost to the ground on the way is below 1%, so we leave it out. The monitor then reads a concentration

<a id="theory-7.5.1-eq3" tabindex="-1"></a>
[Equation 7.5.1.3](#theory-7.5.1-eq3) · Reading once the whole sheet is stirred in

$$
C=5+\frac{2000}{h},\qquad C\ \text{in µg m}^{-3},\ h\ \text{in m}.
$$

<a id="theory-7.5.1-p16"></a>
At the top of the sheet this is 15.0, at 4 km 13.7 and at 6 km 12.1. We left out the [warm air drawn down from above](boundary-layer.md#theory-7.2.3), which §7.2 did count. With it the layer grows 18% deeper, passes the sheet at 2.2 km, and the monitor reads 12.3. In a wind of 10 m s⁻¹ it matters more, and the monitor would read 13.9 and not the 8.2 we find [below](#theory-7.5.2-p6).

<a id="theory-7.5.1-p29"></a>
We also left out the stirring by the wind. The [Obukhov length](boundary-layer.md#theory-7.2.2-p16) of §7.2 says up to what height it rivals the stirring by heat. For our breeze over hay we estimate a friction velocity of 0.4 m s⁻¹, in air at 290 K. The length is then about 29 m in size, far below the 230 m of the layer, so heat leads. If the hay gives the air only 50 W m⁻², the length is 114 m, and the wind counts for about as much as the heat. The sea gives even less heat, so on a long path over water the wind could bring the smoke down before the shore.

</details>

### On a real coast the air warms inland and then levels off

<a id="theory-7.5.1-p17"></a>
Weather stations cannot show the smoke, but they can test the distance. A layer that has grown to the depth $h$ is as warm, in potential temperature, as the sea air was at that height. So it has warmed by $\gamma h$, and at four times the distance the warming should be twice as large. We took eight stations on the flat Dutch coast, from the shore to 65 km inland [[5]](#knmi "KNMI (2021–2025) · Hourly temperature, wind and sunshine at coastal and inland stations in the Netherlands. Our own selection and averages."), and wrote down how to choose the days before we compared any temperature with distance. In five summers, 34 days passed as sunny days with a sea breeze. They show that distance matters, but they do not follow the square root.

<a id="theory-7.5.1-p18"></a>
On those afternoons the air at the shore was already 3.5 K warmer than at a platform offshore. The law starts from the shore, so we do too. The air was 1.4 K warmer than there at 7 km, about 2.7 K at 19 km and about 3.2 K at 45 to 65 km. A square root that fits at 19 km asks for about 4.5 K at those far stations. The rise [levels off](#theory-7.5.1-p20) after the first 10 or 20 km. On sunny days with wind from the land, inland and shore hardly differed. So the air is cooler near the shore when the wind comes from the sea, though that alone does not show that it warmed on its way inland.

<a id="theory-7.5.1-p22"></a>
These stations are a weak test of the law for sea air. At each of the three farthest stations the breeze had not arrived by mid-afternoon on more than half of the days, so much of the air there was probably land air. Even on days when the breeze did come, that air had often gained [most of its lead over the shore](#theory-7.5.1-p24) beforehand. We had written down before the test that such early warming would count against the idea that sea air warms on its way inland. On 27 other days the wind blew from the sea all day. For those days we held back one station at a time and predicted it from the rest. The square root did this as well as a curve that levels off. But the best fit rises more gently, and its range excludes the square root. So use our drawing only for the first few kilometres. We had no station between the shore and 7 km to test it there.

<details class="theory-proof">
<summary>Show full derivation · The Dutch stations</summary>

<a id="theory-7.5.1-p19"></a>
We used hourly data for April to September of 2021 to 2025, 915 days, of which 18 lacked a value. A breeze day had sunshine for at least 70% of the time from 8 to 15 UT at all eight stations. At the shore, the wind at Hoek van Holland and at IJmuiden, which is close to Wijk aan Zee, decided. There was on average no onshore wind from 3 to 6 UT and at least 2 m s⁻¹ of it from 12 to 15 UT. At Deelen, about 100 km inland, the air at 12 UT also had to be at least 3 K warmer than the sea surface [[6]](#oisst "NOAA OISST v2.1 daily sea surface temperature at 52.125° N, 3.875° E. Used only to choose the days."). This last limit favours days that are warmer inland. The 30 days with wind from the land had the same limits, and they show no such rise. On those days the wind at the shore blew offshore at 1 m s⁻¹ or more at every hour from 9 to 15 UT.

<a id="theory-7.5.1-p25"></a>
Distances run straight inland from the coastline of [Natural Earth](https://www.naturalearthdata.com/), for a wind from 300°. The table gives the air temperature from 12 to 15 UT minus that at the platform Lichteiland Goeree, averaged over the days, with the spread from day to day as a standard deviation.

| Stations | Distance inland, km | Sea breeze, K | Wind from the land, K |
| --- | ---: | ---: | ---: |
| Wijk aan Zee, Hoek van Holland | 0.5 and 0.6 | 3.5 ± 1.5, 3.5 ± 0.7 | 4.2, 5.3 |
| Voorschoten | 6.9 | 4.9 ± 1.3 | 4.1 |
| Schiphol, Rotterdam | 19.2 and 19.4 | 5.9 ± 1.5, 6.5 ± 1.5 | 4.1, 4.6 |
| Cabauw, De Bilt, Herwijnen | 45 to 65 | 6.3 ± 1.6, 6.7 ± 1.8, 7.1 ± 1.9 | 4.3, 4.4, 4.6 |

<a id="theory-7.5.1-p20"></a>
Inland minus shore is 3.2 K on breeze days, with a 95% interval from 2.8 to 3.5, and it is positive on all 34. With wind from the land it is −0.3 K. To compare shapes we let the warming at the shore be free and fitted a size $a$ and a power $n$ of the rise

<a id="theory-7.5.1-eq4" tabindex="-1"></a>
[Equation 7.5.1.4](#theory-7.5.1-eq4) · Warming against distance, with a free power

$$
\Delta T(x)=\Delta T_\text{shore}+a\,x^{n}.
$$

<a id="theory-7.5.1-p21"></a>
The best power $n$ is 0.07, with a range from 0.05, the lowest we allowed, to 0.20. That excludes the 0.5 of the square root and the 1 of a straight line for the eight stations together. By the rule we had written before, the shape stays undecided. On the 27 days with onshore wind from morning to afternoon the best power is 0.29, with a range from 0.09 to 0.41. There a square root with a free start predicts a station left out of the fit as well as a levelling curve does, with a typical error of 0.39 K. We also tried the five stations within 20 km, but only after we had seen the result. There the best power is 0.5, with a wide range.

<a id="theory-7.5.1-p24"></a>
We counted the breeze as arrived when the wind blew from within 60° of straight onshore, at 2 m s⁻¹ or more, for two hours in a row. At each of the three farthest stations it had not arrived by 15 UT on 19 to 21 of the 34 days. After we had seen the result we looked at what came first. At each of the three, on at least 27 of the 34 days, the air had gained more than half of its lead over the shore before any breeze arrived. That includes the 14 to 18 days when none had come by 18 UT. On the days when it did come, this held for more than half of them. We also split the days by the wind from 12 to 15 UT. On 22 of them none of the three had at least 1 m s⁻¹ from the sea at every one of those hours, and the rise from shore to inland was still 3.2 K. On the 6 days when all three had it, the rise was 2.6 K. Much of the shore’s own 3.5 K may come from the platform, the shallow water and the beach. Schiphol and Rotterdam lie equally far inland and differ by 0.6 K, so the surroundings of a station matter as well. And the breeze often blew nearly along the coast, which makes the true fetch longer than the distance we used.

</details>

<a id="theory-7.5.2"></a>
## 7.5.2 Coastal, canopy and terrain flows

### The forest shares the air but not the loss

<a id="theory-7.5.2-p1"></a>
The coastal breeze of [§7.5.1](#theory-7.5.1-p4) has given us the air. Now turn to the ground under it, first at the canopy of a forest and then in the terrain of a valley. The arm of forest beside our monitor begins only 300 m nearer the sea. So the breeze gets there over almost the same hay, and a monitor just above those trees would read about 13.7 as well. Had the air crossed forest all the way, the stronger heating would have stirred it deeper, and that monitor would read 12.1. Do the trees also take the same amount out of the air as the hay does?

<a id="theory-7.5.2-p2"></a>
The *deposition velocity* $v$ says how readily a surface takes particles. Multiply it by the concentration $C$ measured at a stated height, and you have the loss $J$ to each square metre of ground [[7]](#sp "Seinfeld & Pandis (2016) · §19.1, pp. 829–830, Eq. 19.1 · Dry deposition as a deposition velocity times the concentration at a reference height, with the flux taken as constant up to that height. The book gives a downward flux a minus sign."). In §7.1 the letter $v$ stood for a wind. Here it does not.

<a id="theory-7.5.2-eq1"></a>
[Equation 7.5.2.1](#theory-7.5.2-eq1)

$$
J=v\,C.
$$

<a id="theory-7.5.2-p3"></a>
We take 0.1 cm s⁻¹ for hay and 0.5 for forest, for particles about 0.5 µm across. Trees usually offer more leaf surface than hay, and rough treetops stir more air down to it. Measured values scatter widely. Near this size they run from about 0.02 to 0.25 cm s⁻¹ on grass and moorland and from 0.2 to 0.6 on conifers [[8]](#petroff "Petroff & Zhang (2010) · pp. 762–763, Figs. 4–5 · Measurements by others, collected in this paper and read by us from the figures between 0.4 and 0.8 µm. The highest value for low plants is from moorland."). So the forest takes more, but the factor of five is only our choice. Here are the losses.

| Place | In the air, µg m⁻³ | Deposition velocity, cm s⁻¹ | Lost each hour, µg m⁻² |
| --- | ---: | ---: | ---: |
| Hay near the beach, 0.5 km inland | 5 | 0.1 | 18 |
| Hay at the monitor | 13.7 | 0.1 | 49 |
| Forest beside the monitor, inside its edge | 13.7 | 0.5 | 246 |

<a id="theory-7.5.2-p4"></a>
The beach has the monitor’s ground but not its air. The forest has the monitor’s air but not its ground. A reading holds where the air came the same way and was stirred to the same depth. The deposition velocity holds where the ground is the same. The loss needs both. A map that spreads 49 over the whole district is almost three times too high at the beach and five times too low in the forest.

<a id="theory-7.5.2-p5"></a>
Can you still use an average? Over a square that is half hay and half forest, both under the monitor’s air, the mean loss is 148 µg m⁻² each hour. The mean deposition velocity gives the same, because the air is the same over both halves. If the air differs as well, the shortcut fails. Take half beach hay and half forest. The true mean is 132, but the mean reading times the mean velocity gives only [101](#theory-7.5.2-eq3). In that case work out each patch with its own air, and average the losses by area.

```python
import numpy as np

heat = 200.0  # W/m² that the hay gives to the air
wind, gradient = 5.0, 0.005  # m/s, and K/m in the sea air
clean, smoke = 5.0, 40.0  # µg/m³ in the sea air, and extra in the sheet
bottom, top = 150.0, 200.0  # the smoke sheet, m above the ground

def monitor(km):
    """Stirred depth (m) and particles near the ground (µg/m³)."""
    depth = np.sqrt(2 * heat / (1.2 * 1005) * km * 1000 / (gradient * wind))
    caught = np.clip(depth, bottom, top) - bottom  # m of the sheet stirred in
    return depth, clean + smoke * caught / depth

print("from the sea   stirred depth   in the air")
for km in [0.5, 1, 2, 3, 4, 6]:
    depth, air = monitor(km)
    print(f"{km:9.1f} km {depth:13.0f} m {air:7.1f} µg/m³")

places = {  # km from the sea, deposition velocity in cm/s
    "Hay near the beach": (0.5, 0.1),
    "Hay at the monitor": (4.0, 0.1),
    "Forest beside it": (4.0, 0.5),
}
print("\nlost to the ground each hour")
for name, (km, speed) in places.items():
    print(f"{name:20} {monitor(km)[1] * speed / 100 * 3600:5.0f} µg/m²")
```

```text
from the sea   stirred depth   in the air
      0.5 km            81 m     5.0 µg/m³
      1.0 km           115 m     5.0 µg/m³
      2.0 km           163 m     8.2 µg/m³
      3.0 km           200 m    14.9 µg/m³
      4.0 km           230 m    13.7 µg/m³
      6.0 km           282 m    12.1 µg/m³

lost to the ground each hour
Hay near the beach      18 µg/m²
Hay at the monitor      49 µg/m²
Forest beside it       246 µg/m²
```

<a id="theory-7.5.2-p6"></a>
Set `wind` to 10. Does the smoke come down nearer the shore? Not if only heat stirs the air. The air crosses the hay in half the time and collects half the heat, so the smoke comes down twice as far inland. The reading is less certain. The program gives 8.2, because the layer at the monitor is only 163 m deep and has just begun to take in the sheet. With the [warm air drawn down from above](#theory-7.5.1-p16) it would be 13.9. And so strong a wind also [stirs the air by itself](#theory-7.5.1-p29), which could bring the smoke down sooner.

### Ten strips of trees can catch more than one block

<a id="theory-7.5.2-p7"></a>
Take 1 km of forest along the wind, and cut it into ten strips of 100 m with open land between them. The area of trees, the wind and the air that arrives stay the same. Does the loss to the trees change?

<a id="theory-7.5.2-p8"></a>
With the edge we choose below, it rises by about a half. Where wind blows into a forest it gets in among the first trees, and they catch more than the trees behind them [[9]](#reinap "Reinap et al. (2012) · pp. 203–204 · Reports earlier work. Wind falls off roughly exponentially behind the edge, and the faster wind at the edge raises the loss of particles."). The breeze only runs along the edge beside our monitor, so think of the one farther inland, with 13.7 in the air there too, to compare only the ground. Let the loss at that edge be $b$ times the loss deep inside, and let the extra fade over a distance $\ell$. In a strip of width $W$ the mean loss, compared with the loss deep inside, is

<a id="theory-7.5.2-eq2"></a>
[Equation 7.5.2.2](#theory-7.5.2-eq2)

$$
\frac{J_\text{strip}}{J_\text{inside}}=1+(b-1)\,\frac{\ell}{W}\left(1-e^{-W/\ell}\right).
$$

<a id="theory-7.5.2-p9"></a>
We take $b=3$ and $\ell=30$ m. The single block comes out at 1.06 and each strip at 1.58, as the right chart of [Figure 7.5.1.1](#theory-7.5.1-fig1) shows. That is 1.49 times as much from the same area of trees. Two of our choices push it up. We let the air recover fully over each gap, and a threefold edge is at the high end. In a wind tunnel, the first row of a small model forest caught 1.5 to 1.6 times as much salt as the rows behind it [[9]](#reinap "Reinap et al. (2012) · p. 193 and p. 202, Fig. 8 · Salt per area of ground, for oak leaves 0.12 m high in a wind of 2 m/s and particles with a mean diameter of 1.6 µm.").

<a id="theory-7.5.2-p24"></a>
What does a real edge do? We found no open study that measured the loss of dry particles at several distances with stated errors. The best partial case is a redwood forest in California, 8 km from the ocean. It caught *fog drops* and not dry particles. Under the first 30 m of trees 83 mm of fog water dripped to the ground in a season, and deep inside 8 mm [[10]](#ewing "Ewing et al. (2009) · p. 422, Fig. 2B · Fog drip under 44 funnels 3 to 309 m from the western edge, averaged over three fog seasons. Our own reading and grouping of the points."). The extra [faded over about 30 m](#theory-7.5.2-p25).

<a id="theory-7.5.2-p28"></a>
So an edge can reach tens of metres into a forest. But drops hit leaves far more easily than half-micrometre particles do, so the redwoods do not confirm our numbers.

<details class="theory-proof">
<summary>Show full derivation · Fog at a redwood edge</summary>

<a id="theory-7.5.2-p25"></a>
The funnels stood 0.9 m above the ground, from 3 to 309 m behind an edge that faces the prevailing west wind. We read 44 plotted values from each panel of Figure 2 in Ewing and others [[10]](#ewing "Ewing et al. (2009) · p. 422, Fig. 2A (rain) and 2B (fog) · Values read from the plotted points and grouped by distance."). We grouped the rain (2A) and fog drip (2B) separately into the same six distance bands. The error is the standard error from the spread among funnels, not an error of measurement. The rain column is for the rainy season, for which the paper says that fewer funnels were sampled. Its own table gives more rain than these points, 1182 mm under the first 60 m and 1088 mm beyond, and we could not explain the gap. A collector in the open beside the forest got 13 mm in a fog season, more than the average deep inside.

| Distance from the edge, m | Funnels | Fog drip, mm | Rain, mm |
| --- | ---: | ---: | ---: |
| 0–30 | 6 | 83 ± 17 | 1015 ± 85 |
| 30–60 | 6 | 39 ± 13 | 865 ± 50 |
| 60–120 | 8 | 12 ± 4 | 970 ± 96 |
| 120–180 | 8 | 8 ± 3 | 908 ± 60 |
| 180–240 | 8 | 10 ± 5 | 811 ± 64 |
| 240–310 | 8 | 8 ± 3 | 1053 ± 106 |

<a id="theory-7.5.2-p26"></a>
The authors fitted the drip $D$ in millimetres at a distance $d$ in metres [[10]](#ewing "Ewing et al. (2009) · p. 422, text · The fitted curve. The paper prints the exponent without its minus sign, though it describes a decrease.") as

<a id="theory-7.5.2-eq5" tabindex="-1"></a>
[Equation 7.5.2.5](#theory-7.5.2-eq5) · Fog drip behind the redwood edge

$$
D=8.4+117.8\,e^{-0.0309\,d}.
$$

<a id="theory-7.5.2-p27"></a>
That is $\ell=32$ m, with 26 to 42 m for one standard error, and $b=15$, known only to within 10 to 26. A strip 100 m wide would collect 5.3 times the inner value per square metre. Beyond 60 m the group averages agree with a single constant drip within their errors, and within 60 m no constant fits. The test beyond 60 m is weak, because it would miss a difference as large as the inner value itself. The fitted curve still lies 75% above that value at 95 m. Rain shows no trend with distance. The funnels miss the water that stays on the leaves.

<a id="theory-7.5.2-p31"></a>
We had set our conditions before we opened any study, but we chose this one among the partial cases after we had seen its results. A study of nine Belgian and Dutch forest edges found far less. There rain and drip carried between 1.02 and 1.45 times the inner amount of sulfate over the first 64 m [[11]](#wuyts "Wuyts et al. (2009) · p. 43, Table 1 · Throughfall over the first 64 m divided by the amount without an edge effect. The total includes rain, gases and exchange with leaves."). Our $b=3$ and $\ell=30$ m would give 1.83. Those totals include rain, which shows little edge effect, so the extra for dry particles alone can be larger. The other near case, three woods in Michigan taken together, showed no significant effect of distance over the first 100 m on the nitrate that reached the ground, though in one of them it fell by 40% toward the inside [[12]](#rivera "Rivera-Cubero et al. (2023) · pp. 8 and 11 · No significant effect of distance from the edge on nitrate flux over the three woods, p = 0.20. A 40% decline in one of them. Rain and drip under the trees, so gases and leaves count too.").

</details>

### An instrument sees the ground upwind

<a id="theory-7.5.2-p10"></a>
A particle monitor does not measure loss. Some towers do. They catch the [up and down strokes of the eddies](boundary-layer.md#theory-7.2.2-p2) together with the particles they carry. Say one stands in our hay, 10 m tall. It speaks for the ground upwind and not for the ground at its foot. Air needs distance to adjust to a new surface here too. A common rule asks for a fetch of [at least 100 times](#theory-7.5.2-p19) the instrument’s height [[7]](#sp "Seinfeld & Pandis (2016) · §19.7, p. 851 · A fetch-to-height ratio of about 100 or more for heat and momentum fluxes. Larger ratios may be desirable for slowly depositing material."). For 10 m that is 1 km. The rule was made for heat and wind, and particles that deposit slowly may need more. So may a tower behind ground that takes much more. Behind our forest, one with 1 km of hay would still measure [almost twice](#theory-7.5.2-p19) the loss to the hay.

<a id="theory-7.5.2-p29"></a>
Our tower has 4 km of hay upwind, and even that is not enough for our smoke. In our drawing the reading is still falling along the wind, as the growing layer mixes in cleaner air. So the eddies at 10 m carry [more particles up](#theory-7.5.2-p30), into that cleaner air, than the hay takes down. Where the smoke is still coming down, the reading climbs instead, and the tower shows too much loss. A tower gives the loss to the ground only where the reading stays nearly the same along the wind and in time.

<details class="theory-proof">
<summary>Show full derivation · Averages, edges and the fetch of a tower</summary>

<a id="theory-7.5.2-p16"></a>
Let an overbar mean an average over the area of the map and a prime the departure of one patch from it. In §7.2 they meant averages in time. The mean of a product is then

<a id="theory-7.5.2-eq3" tabindex="-1"></a>
[Equation 7.5.2.3](#theory-7.5.2-eq3) · Mean loss over unequal patches

$$
\overline{J}=\overline{v}\;\overline{C}+\overline{v'\,C'}.
$$

<a id="theory-7.5.2-p18"></a>
The last term vanishes when either the air or the ground is the same everywhere. For half beach hay and half forest, $\overline{v}=0.3$ cm s⁻¹ and $\overline{C}=9.3$ µg m⁻³, and their product is 101 µg m⁻² each hour. Both departures are high in the forest and low at the beach, so the last term adds 31. It would subtract if the dirtier air lay over the hay.

<a id="theory-7.5.2-p17"></a>
For the edge, let the loss at a distance $d$ from the windward side be

<a id="theory-7.5.2-eq4" tabindex="-1"></a>
[Equation 7.5.2.4](#theory-7.5.2-eq4) · Loss behind a windward edge

$$
J=J_\text{inside}\left[1+(b-1)\,e^{-d/\ell}\right].
$$

<a id="theory-7.5.2-p20"></a>
Its mean from $d=0$ to $d=W$ is [Equation 7.5.2.2](#theory-7.5.2-eq2). A wide forest gains as much from one edge as from $(b-1)\ell=60$ m of extra depth. A very narrow strip approaches $b$ and cannot pass it. If the air needs 200 m to recover and each gap is 100 m wide, the gain of the ten strips over the block falls from 1.49 to 1.20. We left out the leeward, sheltered side, which may gain or lose.

<a id="theory-7.5.2-p19"></a>
For the tower we solved for eddies that carry particles up and down in a steady wind over hay, with no heating, starting from a new loss at an edge. With 100 m of hay upwind, only about a tenth of the ground that the instrument sees from 10 m is hay. With 1 km it is 78%, and 90% takes 2.4 km. What it measures also depends on the ground before the edge. If that is our forest, it measures 4.6 times the loss to the hay after 100 m, and still 1.9 times after 1 km. Over rougher ground, and on a sunny day, the distances are shorter. On a calm night they are longer. So 100 times the height is a rule of thumb and not a border.

<a id="theory-7.5.2-p30"></a>
The rule also needs a reading that is steady along the wind. At our monitor the reading falls by $1.1\times10^{-3}$ µg m⁻³ with each metre. At 5 m s⁻¹ the air in the lowest 10 m therefore gives up 0.054 µg m⁻² each second, or 195 each hour. The hay takes 49 of them and the other 146 leave upward past the instrument. Near the ground the wind is slower, so the true number is smaller, but the sign stays wrong.

</details>

### Valleys draw air in by day and can trap it at night

<a id="theory-7.5.2-p11"></a>
Terrain makes winds too, and it changes the depth of air that smoke is stirred into. A V-shaped valley holds half as much air as a box of the same width and depth. Give both the same heat, let none escape, and the valley air warms twice as much. So by day the valley is warmer than the plain, and air is drawn up it, much as sea air is drawn inland [[13]](#serafin "Serafin et al. (2018) · §2.3.3, p. 9 · Less air in a valley than over a plain, so the same heat warms it more, if the valley is treated as closed. By day, winds up the slopes and the valley cool the valley air.").

<a id="theory-7.5.2-p12"></a>
At night cold air drains down the slopes and collects on the valley floor [[1]](#stull "Stull (2017) · §17.3.3, p. 653, Fig. 17.10 · Cold air drains down the slopes at night and collects on the valley floor."). Let fires in the valley give off 0.1 µg of smoke per square metre each second, for ten hours. Over a wide flat floor, in a pool of cold air 100 m deep that nothing leaves, they add 36 µg m⁻³. This is [the night layer of §7.2](boundary-layer.md#theory-7.2.2-p8) again, with a fifth of its smoke. By day the same smoke stirred through 1500 m straight above that floor adds 2.4. A monitor on the ridge stands above the night’s pool. It can read clean all night while people below breathe the smoke.

### Back at the hay field

<a id="theory-7.5.2-p13"></a>
How far can you carry the 14 µg m⁻³? Sideways into the forest, yes, because the same air blows there. Back to the beach, no, because the smoke has not come down there. Farther inland, no, because the same smoke is stirred through a deeper layer, and a town there would add heat and smoke of its own. And the loss to the ground does not carry even 100 m to the south, where the trees take five times as much. One uniform calculation will do only if you can answer yes to the first four questions in this table. The last two are for a loss that a tower measured.

| Check | If it fails |
| --- | --- |
| Is the air the same over all the patches? | Give each patch its own concentration |
| Is the ground the same over all the patches? | Give each patch its own deposition velocity |
| Are the patches much wider than their edges? | Add the extra loss at the edges |
| Does the monitor stand in the same layer as the people? | A reading above a night pool says nothing about the air in it |
| Has the air at a tower crossed enough of one surface? | What the tower measures belongs to other ground |
| Is the reading steady along the wind and in time? | What the tower measures is not the loss |

<a id="theory-7.5.2-p14"></a>
Now two changed cases. It rains at dawn, and the wet hay evaporates 400 W m⁻² and heats the air with only 50. Put `wind` back to 5 and set `heat` to 50. In §7.2 weak stirring kept smoke near the ground. Is our field smokier now, in the same breeze? Not if only heat stirs the air. The layer is half as deep, 115 m at the monitor, and never reaches the sheet. The monitor reads 5. Weak stirring traps smoke that starts at the ground, and it keeps out smoke that starts above. But with so little heat the wind stirs [about as much](#theory-7.5.1-p29), and it might bring some of the smoke down after all.

<a id="theory-7.5.2-p15"></a>
In the second case the wind turns and blows from the south, out of the forest. The tower has not moved and still stands in hay. Does it now measure the loss to the hay? No. Its air has crossed only 100 m of hay, and the forest behind that takes five times as much. So most of the loss that the instrument measures is still the forest’s.

> A particle reading belongs to the air. Before you use it elsewhere, ask whether the air there came the same way, was stirred to the same depth and passed no new source. The loss to the ground depends on the surface as well. So ask what surface is there, and whether it reaches far upwind.

<a id="theory-7.5.2-p21"></a>
Particula does not compute a sea breeze, a canopy or a valley wind, and it has no table of deposition velocities. You supply the depth, the wind and the loss. With [prescribed transport](prescribed-transport.md#conservative-forcing-and-independent-cfd-replay) you can enter a loss that you worked out for each cell of the ground.

<a id="theory-7.5.2-p22"></a>
This chapter followed one reading back to its causes. Pressure and the turning Earth [set the wind](balanced-flow.md). The day’s heat sets [how deep the air is stirred](boundary-layer.md). Eddies decide [how far a plume has spread](plume-dispersion.md) when it reaches you. The path decides [which air it is](air-mass-histories.md) and whether rain has washed it. The ground along the way makes winds of its own and takes its share. So the flow decides which air arrives, by what path, and how thinly its smoke is spread. How much is lost on the way depends on the particles, the rain and the ground as well.

<a id="theory-7.5.2-p23"></a>
All of it began with sunlight that reached the ground. We never asked what the particles do to that light on its way down. Even a particle that absorbs nothing takes light out of a beam. How? [Chapter II.3](../optics/cross-sections.md) begins with a single sphere.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="stull"></a>
[1] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. §3.6.2, p. 74, Eq. 3.56. §11.7.4, p. 356. §17.3.3, p. 653, Fig. 17.10. §17.3.4, pp. 654–656, Eq. 17.10, Figs. 17.12–17.13. Return to [the sea](#theory-7.5.1-p2), [the order of events](#theory-7.5.1-p4), [the breeze](#theory-7.5.1-p5), [the contrast](#theory-7.5.1-p6), [the new layer](#theory-7.5.1-p28) or [the night valley](#theory-7.5.2-p12).

<a id="klaassen"></a>
[2] W. Klaassen, P. B. van Breugel, E. J. Moors and J. P. Nieveen (2002). Increased heat fluxes near a forest edge. *Theoretical and Applied Climatology* 72, 231–243. [doi:10.1007/s00704-002-0682-8](https://doi.org/10.1007/s00704-002-0682-8). Pp. 237–239, Figs. 9 and 10a. Return to [forest and field](#theory-7.5.1-p2).

<a id="wh"></a>
[3] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 409–410, Fig. 9.35. Return to [the heated layer inland](#theory-7.5.1-p23).

<a id="boem"></a>
[4] Michelle G. Snyder, Surbhi Thakur and James O. Paumier (2023). [*Scoping Study for Shoreline Fumigation from Offshore Emissions*](https://espis.boem.gov/Final%20Reports/BOEM_2023-044.pdf). OCS Study BOEM 2023-044. U.S. Bureau of Ocean Energy Management. §3, p. 11, Fig. 1. §3.1, p. 13. Return to [smoke from the shore](#theory-7.5.1-p13).

<a id="knmi"></a>
[5] Royal Netherlands Meteorological Institute (KNMI). Hourly data for [land stations](https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens) and [North Sea stations](https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens_Noordzee), April to September of 2021 to 2025, for the stations named in the text. Bron: KNMI. The selection, averages and conclusions are ours. KNMI was not involved in them and does not necessarily endorse them. Accessed 23 December 2026. Return to [the stations](#theory-7.5.1-p17).

<a id="oisst"></a>
[6] NOAA Optimum Interpolation Sea Surface Temperature (OISST) v2.1, daily. Data provided by the NOAA PSL, Boulder, Colorado, USA, from their website at [psl.noaa.gov](https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.highres.html). Accessed 23 December 2026. Return to [the choice of days](#theory-7.5.1-p19).

<a id="sp"></a>
[7] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §19.1, pp. 829–830, Eq. 19.1. §19.7, p. 851. Return to [the loss](#theory-7.5.2-p2) or [the fetch of a tower](#theory-7.5.2-p10).

<a id="petroff"></a>
[8] A. Petroff and L. Zhang (2010). Development and validation of a size-resolved particle dry deposition scheme for application in aerosol transport models. *Geoscientific Model Development* 3, 753–769. [doi:10.5194/gmd-3-753-2010](https://doi.org/10.5194/gmd-3-753-2010). Pp. 762–763, Figs. 4–5. Return to [measured values](#theory-7.5.2-p3).

<a id="reinap"></a>
[9] A. Reinap, B. L. B. Wiman, B. Svenningsson and S. Gunnarsson (2012). [Forest-edge effects on sea-salt aerosol deposition: a wind-tunnel study using living oak leaves](https://www.borenv.net/BER/archive/pdfs/ber17/ber17-193.pdf). *Boreal Environment Research* 17, 193–209. P. 193. P. 202, Fig. 8. Pp. 203–204. Return to [why edges catch more](#theory-7.5.2-p8) or [the edge](#theory-7.5.2-p9).

<a id="ewing"></a>
[10] H. A. Ewing, K. C. Weathers, P. H. Templer, T. E. Dawson, M. K. Firestone, A. M. Elliott and V. K. S. Boukili (2009). Fog water and ecosystem function: heterogeneity in a California redwood forest. *Ecosystems* 12, 417–433. [doi:10.1007/s10021-009-9232-x](https://doi.org/10.1007/s10021-009-9232-x). Publisher’s article, CC BY-NC 2.0. P. 419. P. 422, Fig. 2A (rain), Fig. 2B (fog) and text. P. 423, Table 1. We read the plotted values from the [eScholarship copy](https://escholarship.org/uc/item/8874s71j). Return to [the redwood edge](#theory-7.5.2-p24), [the grouped measurements](#theory-7.5.2-p25) or [the fitted curve](#theory-7.5.2-p26).

<a id="wuyts"></a>
[11] K. Wuyts, A. De Schrijver and K. Verheyen (2009). The importance of forest type when incorporating forest edge deposition in the evaluation of critical load exceedance. *iForest* 2, 43–45. [doi:10.3832/ifor0486-002](https://doi.org/10.3832/ifor0486-002). P. 43, Table 1. Return to [nine edges](#theory-7.5.2-p31).

<a id="rivera"></a>
[12] L. D. Rivera-Cubero, A. L. Dowtin and D. E. Rothstein (2023). Nitrate and ammonium deposition in the Midwestern fragmented forest. *Forests* 14, 512. [doi:10.3390/f14030512](https://doi.org/10.3390/f14030512). §3.2, p. 8. §4.1, p. 11. Return to [other edges](#theory-7.5.2-p31).

<a id="serafin"></a>
[13] S. Serafin et al. (2018). Exchange processes in the atmospheric boundary layer over mountainous terrain. *Atmosphere* 9, 102. [doi:10.3390/atmos9030102](https://doi.org/10.3390/atmos9030102). §2.3.3, p. 9. Return to [the valley by day](#theory-7.5.2-p11).
