---
theorySection: true
theorySymbols:
  v: local-fall-speed@theory-12.4.1-p3
  c: local-dust-near-the-glass@theory-12.4.1-p3
  F: local-fallout@theory-12.4.1-p3
  d: local-grain-diameter@theory-12.4.1-p5
  θ: local-tilt@theory-12.4.1-p11
  U: local-wind-speed@theory-12.4.1-p13
  g: local-gravity@theory-12.4.1-p13
  l: local-following-distance@theory-12.4.1-p13
  z: local-distance-from-surface@theory-12.4.1-p14
  a: local-slowing-of-the-air@theory-12.4.1-p14
  L: local-object-width@theory-12.4.1-p14
  H: local-layer-depth@theory-12.4.2-p9
  C: local-column-of-one-size@theory-12.4.2-p9
  τ: local-optical-depth@theory-12.4.2-p22
  Q: local-light-blocking-efficiency@theory-12.4.2-p22
  ρ: local-grain-density@theory-12.4.2-p22
  m: local-dust-on-the-glass@theory-12.4.3-p2
  r: local-loss-rate@theory-12.4.3-p2
  t: local-time@theory-12.4.3-p2
description: Compare the dust on a solar panel with the haze above it, and learn what you must know to read one from the other.
---

# 12.4 Fallout, optical depth and surface soiling

<a id="theory-12.4"></a>
<a id="theory-12.4-fig1"></a>
![One hazy sky in two halves, with the same pale Sun and the same tone of haze in both. Below each half stands the same tilted solar panel on a post. In the left half a few big and small grains fall, and a thick layer of big grains buries the panel, so that only its lower edge shows. In the right half there are many grains, all of them small. The panel there is almost clean, with a few fine specks on its dark cells.](../../images/dust-deposition/toc.svg)

<a id="theory-12.4-p1"></a>
Two days, and the Sun looks equally dim on both. On the first, 1.05 g of dust lands on each square metre of a solar panel. On the second it is 0.039 g. The haze is the same, and yet the first day leaves 27 times as much on the glass. (Our drawing exaggerates. Even on that first day the dust covers only about 3% of the glass.) The panel seems to say that one sky was full of dust and the other almost clean. Can the dust on a panel tell us what was in the air above it?

## Knowledge graph

<a id="theory-12.4-fig2"></a>
<img src="../../images/dust-deposition/graph.svg" width="440" alt="A map around one question: what hung above the glass? The centre panel, at the top, shows two skies side by side, each above a sheet of glass. Both have the same haze and the same dimmed Sun. In the left sky, fresh dust, hang a few big and small grains. In the right sky, fine dust, hang many small ones. In a day 1.05 grams of dust land on each square metre of the left glass, a thick layer, and 0.039 grams on the right one, a sliver. That is 27 times the dust under the same haze. Three arrows lead down to three things that the weight does not show. First, which grains it catches, because the glass prefers big grains. Four grains and one grain twice as wide make equal haze, but from the wide ones 8 times the weight lands. A glass tilted by 45 degrees in still air catches 71 percent of what a flat one does. Second, how the dust hangs, because the glass meets only low air. A layer of dust hangs over 1.5 kilometres of clean air. The first grains of 20 micrometres land after 13 hours, the first of 2 micrometres after 50 days. Third, what has left, because the glass forgets old dust. One grain of ten leaves each day. After 30 days 32 percent of all that fell is still there, after 90 days 11 percent. An arrow leads from each of the three to the box at the bottom, read it backwards. It has four steps. One, sort by size. Two, add back what left, size by size. Three, divide by the days and by the landing speed, in calm air the fall speed, which gives the air at the glass. Four, multiply by the depth, if the air is mixed, which gives the column. One clue is crossed out: weight alone cannot tell." />

<a id="theory-12.4-p2"></a>
Start at the top, with the two equal skies and the two unequal panels. Between the sky and the glass lie three things that you cannot see in the weight of the dust: which grains the glass catches, how the dust hangs in the air, and how much has left again. The last box undoes them one by one.

<a id="theory-12.4-p3"></a>
§12.4.1 asks what a surface catches. §12.4.2 compares what lands with what hangs above. §12.4.3 looks at what stays, the *soiling* of the glass. The numbers on the map belong to dust we made up. Its two skies are described next. The gap of clean air and the loss of a tenth a day are further examples that come later.

<a id="theory-12.4-p4"></a>
The *column* is all the dust above one square metre of ground. By *haze* we mean its optical depth, which says [how strongly it dims the Sun](../measurements/sun-photometers.md). Ours is 0.5, so a Sun straight overhead loses about 40% of its direct light.

<a id="theory-12.4-p5"></a>
The dust has the grains of [§12.3](dust-transport.md#theory-12.3), up to 100 µm wide, where one µm is a thousandth of a millimetre. In *fresh* dust, close to its desert, half of the mass is in grains wider than 8 µm. In *fine* dust that middle is at 3 µm. This is another dust, not the one that crossed the sea in §12.3. That one comes in [§12.4.2](#theory-12.4.2-p1). In both skies the dust fills a layer 3 km deep. High up the air is stirred, so the dust is evenly spread down to the glass. At the glass itself the air is calm and dry, and grains land only by falling. New dust replaces what falls, so the haze stays the same all day.

<a id="theory-12.4.1"></a>
## 12.4.1 Collector selectivity

### The glass counts fall, the sky counts shadow

<a id="theory-12.4.1-p1"></a>
Take one gram of dust as grains 2 µm wide, and one gram as grains 20 µm wide. Which gram makes more haze? The fine one. A gram of fine grains is many grains, and together they show ten times the area to the Sun. A haze is, roughly, the sum of all these small shadows.

<a id="theory-12.4.1-p2"></a>
Which gram reaches the panel first? The coarse one. A 2 µm grain [falls](dust-transport.md#theory-12.3.1-p6) 30 m in a day, and a 20 µm grain 2.7 km. That is about 90 times as far.

<a id="theory-12.4.1-p3"></a>
In still air a flat plate catches whatever falls onto it. Let $c$ be the mass of dust of one size in each cubic metre of air just above the plate, and $v$ the speed at which it falls, here in metres per day. (In §12.3 $c$ counted grains.) In one day every grain comes down that hung no higher than it falls in a day. So the mass that lands on each square metre in a day is

<a id="theory-12.4.1-eq1"></a>
[Equation 12.4.1.1](#theory-12.4.1-eq1) · What lands

$$
F=v\,c .
$$

<a id="theory-12.4.1-p4"></a>
We call $F$ the *fallout*. (In [§12.2](dust-emission.md#theory-12.2.2-p1) $F$ was the release, which goes up.) For a mix, add up the sizes. Each size counts with its own speed.

<a id="theory-12.4.1-p5"></a>
Now put the two together. Make the grains twice as wide. They fall about four times as fast. To keep the haze the same you also need twice the mass, because each gram shows half the area. So for the same haze about eight times as much dust lands. The fallout grows with the cube of the grain size $d$, though the sky looks no different.

| Grains of one size | Shadow of one gram | Falls in a day | Fallout for the same haze, 2 µm as 1 |
| ---: | ---: | ---: | ---: |
| 2 µm | 0.28 m² | 30 m | 1 |
| 5 µm | 0.11 m² | 180 m | 15 |
| 10 µm | 0.057 m² | 700 m | 120 |
| 20 µm | 0.028 m² | 2.7 km | 910 |

<a id="theory-12.4.1-p6"></a>
This is the heart of the section. The glass and the sky look at the same dust and count different things. The glass counts what falls fast. The sky counts what casts much shadow for little weight. So the glass speaks for the big grains and the sky for the small ones. For [volcanic ash](ash-fallout.md#theory-15.1.2-p1), ask whether the grain in the collector fell alone or in a cluster.

### No two collectors catch alike

<a id="theory-12.4.1-p7"></a>
A real plate stands in the wind, and wind changes what it catches. On Tenerife four simple samplers stood side by side for six weeks. Two of them let grains settle onto a surface, as a panel does. The other two let the wind blow dust into an opening. The middle daily catch of one wind-fed bottle was over four times that of the flat plate, and its largest catch 16 times. Up to about 3 µm all four roughly agreed on a dusty day. They parted over the coarse grains [[1]](#waza "Waza et al. (2019) · p. 6655, Table 2, and p. 6656, Fig. 5a · Medians 4.8, 3.1, 1.1 and 1.1 and maxima 1240, 310, 80 and 117 mg per m² and day for bottle, wind-fed trap, flat plate and settling tube. Sizes read from the figure."). Take that factor of four as rough. The paper prints a smallest catch of the plate that is larger than its middle one, so one of the two must be a misprint.

<a id="theory-12.4.1-p8"></a>
None of the four samplers was the true one. A catch always belongs to its catcher. Before you compare two numbers, ask whether the same kind of collector took them. And a bucket that stands open also collects what the rain brings down.

<a id="theory-12.4.1-p9"></a>
Why does wind matter so much? Because it brings far more dust past the glass than gravity brings onto it. Take 20 µm grains in a wind of 3 m s⁻¹. They drift past a hundred times faster than they fall. On a panel tilted by 25° the catch would double if only two of every hundred grains that blow toward it were thrown against it.

<a id="theory-12.4.1-p10"></a>
Do grains get thrown? That depends on how sharply the air turns. Air flows around an object, and a heavy grain cannot turn as fast. At this wind a 20 µm grain needs [about a centimetre](#theory-12.4.1-p13) to follow. Around a panel a metre wide the air turns gently, and such grains mostly go with it. Around a rim or a tube one centimetre thick it turns in just that distance, and many hit. So thin edges, rods and bottle necks catch coarse grains that a wide plate lets pass.

<a id="theory-12.4.1-p11"></a>
Solar panels are also tilted. In still air a plate tilted by an angle $\theta$ shows the falling grains a smaller area, and catches the share $\cos\theta$ of what a flat one does. Glass on a wall would catch nothing. In Helwan, Egypt, glass plates were left out at many angles and weighed every month [[2]](#elminir "Elminir et al. (2006) · p. 3198, Fig. 5 · Deposit on plates cleaned monthly, eight directions, wind 3.7 m/s on average. The flat plate held 8.48 g/m². Our averages over direction, read from the figure.").

| Tilt | Still air, $\cos\theta$ | Found on the glass in Helwan, share of the flat plate |
| ---: | ---: | ---: |
| 15° | 97% | about 70% |
| 45° | 71% | about 53% |
| 75° | 26% | about 40% |
| 90° | 0% | about 25% |

<a id="theory-12.4.1-p12"></a>
Tilt does lower the catch, but not as still air has it. Glass standing upright still held a quarter. (Our quarter comes from the paper’s figure of these monthly plates. Elsewhere the paper prints two weights for upright glass that do not agree, 4.48 g/m² in the abstract and 2.48 in the text. We use neither.) Wind must have put it there, and in Helwan some of it blew over from cement works. The gentle slopes held less than the rule says, perhaps because grains slid or blew off. These plates were weighed after a month, so they show what stayed and not what arrived. Use the cosine as a first guess, and not as a law for panels outdoors.

<details class="theory-proof">
<summary>Show full derivation · Which grains the wind can throw</summary>

<a id="theory-12.4.1-p13"></a>
A slow, small grain that meets a change of wind catches up with it over a time $v/g$, where $g$ is the pull of gravity. In that time the wind $U$ carries it on by the *following distance* $\ell$,

<a id="theory-12.4.1-eq2" tabindex="-1"></a>
[Equation 12.4.1.2](#theory-12.4.1-eq2) · Distance needed to follow a turn

$$
\ell=\frac{v}{g}\,U .
$$

Here $v$ is in metres per second. With $U=3$ m s⁻¹ the distance is 0.1 mm for 2 µm, 2.5 mm for 10 µm, 1 cm for 20 µm and 3.7 cm for 40 µm. Divided by the size of the object it is the *Stokes number*, 0.01 for a 20 µm grain and a panel of 1 m, and 1 for a rim of 1 cm. This uses the drag of slow, viscous flow, so it is somewhat too long for the largest grains.

<a id="theory-12.4.1-p14"></a>
Close to the point that faces the wind the air slows down evenly, as $a z$ at a distance $z$ from the surface. A grain that lags obeys

<a id="theory-12.4.1-eq3" tabindex="-1"></a>
[Equation 12.4.1.3](#theory-12.4.1-eq3) · A grain in front of an obstacle

$$
\frac{v}{g}\,\frac{d^2z}{dt^2}+\frac{dz}{dt}+a\,z=0 .
$$

If $4a\,v/g<1$ it creeps toward the surface and never arrives. If it is larger, the grain overshoots and hits. For smooth flow around a tube of width $L$ the slowing is $a=4U/L$. A tube of 1 cm at 3 m s⁻¹ is then hit by grains above about 5 µm. For a plate 1 m wide that faces the wind, $a=2U/L$, and the limit is about 70 µm with the drag of slow flow and somewhat higher with the full drag. Real wind is gusty and panels have frames, so finer grains reach them too. We know of no open table that gives the catch of a panel by grain size and wind.

</details>

<a id="theory-12.4.2"></a>
## 12.4.2 Deposition versus column burden

### Two equal skies

<a id="theory-12.4.2-p1"></a>
Back to our two days. On the first the air holds fresh desert dust, with half of its mass in grains wider than 8 µm. On the second it holds fine dust, with half of its mass above 3 µm. Both dim the Sun alike. Between them we put the fresh dust with the sizes it has after [five days of travel](dust-transport.md#theory-12.3.2-p1). On the way it had thinned to 71% of its haze. Here we take more of it, so that all three skies are equal. (§12.3 averaged these two crowds by the area of the grains and found 5.9 and 3.9 µm. Here we sort by weight, which puts the middle higher.)

| Same haze, optical depth 0.5 | Fresh dust | After five days | Fine dust |
| --- | ---: | ---: | ---: |
| Dust above each square metre | 2.3 g | 1.5 g | 0.9 g |
| Half of it is in grains above | 8 µm | 4.8 µm | 3 µm |
| Lands in a day, haze held steady | **1.05 g** | 0.13 g | **0.039 g** |
| Half of what lands is in grains above | 25 µm | 8.1 µm | 5.9 µm |

<a id="theory-12.4.2-p2"></a>
The fresh sky holds two and a half times as much dust as the fine one, not 27 times. The rest is speed. Its dust also falls eleven times as fast on average. The grains on the panel are three times as wide as those in the air, so the panel shows a coarser dust than anyone breathes beneath that sky.

<a id="theory-12.4.2-p27"></a>
How firm is the 27? The rare giant grains make much of it. Without grains above 40 µm the haze is the same and the factor is 20, and without those above 20 µm it is 11. If no new dust comes in, the first day brings [15 times as much](#theory-12.4.2-p24). It is also about 11 if eddies, the whirls in a wind, bring every grain down 0.3 cm s⁻¹ faster than it falls. That speed is only an example. It makes about 260 m a day. If the fine dust hangs in a layer half as deep, twice as much of it lands and the factor halves. The number moves, but every one of these skies would fool the scale.

<a id="theory-12.4.2-p3"></a>
How badly can a panel mislead? Sort the fresh dust on the glass by size, and look only at the smallest grains, those below about 4 µm. They are 1% of the weight. In the air, the same sizes make half of the haze. So 99% of what you weigh on the glass tells you about the other half of the haze, and a few big grains more or less would change the weight without anyone seeing it in the sky.

<a id="theory-12.4.2-fig1"></a>
![Two charts. The left one sorts one dust by grain size, from 0.5 to 100 micrometers, on a scale that grows tenfold from mark to mark. It counts the dust in two ways, and both curves enclose the same area. The curve for the haze is a hump over the small grains, with its middle at 4 micrometers. The curve for the weight that lands is a hump over the big grains, with its middle at 25 micrometers. It is cut off at 100 micrometers, the widest grain. The two humps overlap only in part. Grains below 4 micrometers make half of the haze and 1 percent of the weight that lands. The right chart has one dot for each month of 2015. It sets the dust that landed, from 0 to 1.5 grams per square meter and day, against the haze as optical depth, from 0 to 0.8. The dots scatter widely. July and October are marked and joined by an almost upright line. Their haze is nearly equal, 0.40 and 0.39, but 0.19 grams landed in July and 0.88 in October, 4.7 times as much. August lies alone at the top right, with 1.40 grams at an optical depth of 0.76. It is labeled building work. The other nine months lie between 0.24 and 0.73 grams.](../../images/dust-deposition/charts.svg)

<a id="theory-12.4.2-p26"></a>
**Figure 12.4.2.1.** Left, our fresh dust, sorted by grain size in two ways: by [the haze it makes](#theory-12.4-p4) and by the weight that lands. Both curves enclose the same area. The dashed lines mark the halfway points. Grains below 4 µm make half of the haze, and grains above 25 µm make half of the weight that lands. We smoothed the haze curve a little, because perfect balls give sharp ripples that real grains do not. Right, twelve months at one place by the Red Sea, with deposits from Engelbrecht and others [[3]](#engelbrecht "Engelbrecht et al. (2017) · p. 11476, Table 4 · Monthly deposition at the KAUST campus in 2015, changed by us to daily means."), CC BY 3.0, units changed, and optical depths from AERONET.

### One year by the Red Sea

<a id="theory-12.4.2-p4"></a>
Does this happen outdoors? On a university campus at the Saudi coast, dust was collected every month of 2015, while an instrument on the same campus measured the haze. July and October were equally hazy, 0.40 and 0.39. In July 0.19 g landed on each square metre and day, in October 0.88 g. That is 4.7 times as much [[3]](#engelbrecht "Engelbrecht et al. (2017) · p. 11474, Fig. 6a, and p. 11476, Table 4 · The authors compare the same deposits with the optical depth, find r = 0.40, and name October as a month of low haze and high deposit."). Three more collectors on the campus agree that October got more, by 4 to 8 times.

<a id="theory-12.4.2-p5"></a>
The authors saw this themselves. Over the year haze and deposit went together only weakly, with a correlation of 0.40. The dots in our figure use the deposits of the paper's table and optical depths that we averaged ourselves. They give 0.52, which is weak too. We asked in another way. Divide each month's deposit by its haze. If the deposit told the haze, this ratio would be about the same in every month.

<a id="theory-12.4.2-p28"></a>
Before we compared the two, we [wrote down](#theory-12.4.2-p18) what would count as agreement. The largest ratio may be at most twice the smallest. We also chose the main test. It takes the haze of coarse particles alone, which the photometer tells from fine ones by color, because that is the fairest stand-in for dust. By this measure October was even the clearer month, with 0.20 against 0.26 in July.

<a id="theory-12.4.2-p30"></a>
In the main test the largest ratio is 7.1 times the smallest. Could errors of measurement alone do that? Suppose that the deposit always told the haze, and that the measured deposits were typically off by 25%. Then errors would seldom spread the ratios by more than 3.6 times. So 7.1 is too much, and the deposit fails. With the haze of all particles it fails too, with a spread of 4.8 times where errors would seldom give more than 3.3. The 25% is our guess. If the deposits are typically off by 40%, the main test still fails, but barely, and the other decides nothing.

<a id="theory-12.4.2-p6"></a>
Why did October get so much more? Fine particles that are not dust were not the reason. The authors took them out, and October still stood out [[3]](#engelbrecht "Engelbrecht et al. (2017) · p. 11474 · Neither screening for dust nor the fine-mode optical depth raised the correlation, and the low haze and high deposit of October remained."). Beyond that these data cannot say. Coarser grains, lower dust, building sites nearby, sea salt or rain could each do it. Only 8% of the dust that landed there over the year was in grains below 10 µm [[3]](#engelbrecht "Engelbrecht et al. (2017) · p. 11476, Table 4 · 14.8 of 188.3 g/m² in 2015, added up by us from the monthly deposits and their shares below 10 µm."), much as in our fresh dust, where it is 11%. That shows how coarse fallout is. It does not explain October.

### Reading the glass backwards

<a id="theory-12.4.2-p7"></a>
So the weight alone cannot tell. But the weight sorted by size can do better. Turn Equation 12.4.1.1 around. For each size, divide the fallout by the fall speed, $c=F/v$. In calm air that gives the dust just above the glass.

<a id="theory-12.4.2-p8"></a>
Try it on one size. If 0.10 g of 10 µm grains landed on a square metre in a day, and such grains fall 700 m a day, they came from a slice of air 700 m high. So each cubic metre held 0.14 mg of them. If 0.10 g of 2 µm grains landed too, they came from only 30 m, and the air held 3.3 mg of those in each cubic metre. Equal weights on the glass, and 23 times as much in the air.

<a id="theory-12.4.2-p9"></a>
For the whole column you need one thing more, the depth $H$ of the layer. If the dust is evenly mixed from the glass up to $H$, the column of that size is

<a id="theory-12.4.2-eq1"></a>
[Equation 12.4.2.1](#theory-12.4.2-eq1) · From the glass to the column

$$
C=\frac{F}{v}\,H .
$$

<a id="theory-12.4.2-p10"></a>
Add up all sizes and our two skies come back exactly, 2.3 and 0.9 g, with equal haze. That is no surprise, because we made them this way. More useful is how it goes wrong.

| Mistake with the fresh dust | Dust in the column | Haze |
| --- | ---: | ---: |
| None, every size by its own speed | right | right |
| One speed for all, that of the middle grain on the glass | a third | a tenth |
| All grains measured 10% too wide | 17% too low | 24% too low |
| Sizes lumped into broad classes, such as 2.5 to 10 µm | a third too high | twice as high |
| Layer taken half as deep as it is | half | half |
| Calm air assumed, though eddies bring every grain down 0.3 cm s⁻¹ faster | 2.9 times too high | 7 times too high |

<a id="theory-12.4.2-p11"></a>
The haze suffers more than the mass, because it hangs on the smallest and rarest grains of the sample. One speed for all is the worst mistake. The middle grain on the glass is a fast one, so you think that the dust came from more air than it did.

<a id="theory-12.4.2-p12"></a>
And there is a mistake that no sorting can repair. Desert dust often travels in a layer that rides above clean air. The sky is hazy, but each grain must first cross the gap. From a layer that starts at 1.5 km, in still air, the first 20 µm grains arrive after 13 hours, the first of 10 µm after two days, and those of 2 µm after 50 days. By then the layer is far away. On the first day only grains above 15 µm land. If you read them backwards, you find a little coarse dust and miss nearly all the haze. We have seen that [equal columns can hide different air at the ground](../measurements/column-representativeness.md#theory-10.4.1-p4). A panel touches only the ground end of the column.

<a id="theory-12.4.2-p13"></a>
Even close to the glass the fall speed is only part of the truth. In wind, eddies and edges bring grains down faster than they fall. For small grains this matters most, because they fall so slowly. The last row of the table shows it. So outdoors, $v$ must be the speed at which the grains really land on each square metre of the collector. For a tilted panel in still air that is $v\cos\theta$.

<a id="theory-12.4.2-p29"></a>
Has anyone read a collector backwards outdoors? On Tenerife the four samplers were used this way, with speeds that allow for wind. For grains below 10 µm the authors sum up the match with a particle counter beside them as good, though in one comparison they call the gap significant. Above that size the air came out far too low [[1]](#waza "Waza et al. (2019) · p. 6659, with Fig. 11 on p. 6660 · A significant deviation from an optical particle counter. P. 6663 · Good agreement with it up to 10 µm, and considerable underestimates above that size against impactor and filter samples. Fig. 12 on p. 6660 shows the impactor."). In Morocco two common formulas missed the other way. They gave a landing speed for 17 µm grains that was about three times too low [[4]](#gonzalez "González-Flórez et al. (2023) · p. 7197 · Two common deposition schemes against deposition worked out from measured fluxes over bare ground, for weak friction speeds."), and that would put too much dust in the air. So the method can work, but only as well as you know the speed at which grains really land.

<details class="theory-proof">
<summary>Show full derivation · Haze, fallout and the two skies</summary>

<a id="theory-12.4.2-p21"></a>
Our grains are balls with a density of 2650 kg m⁻³. Fall speeds and air are those of [§12.3](dust-transport.md#theory-12.3.1-p20). The mass is spread over the logarithm of the diameter as a bell curve, from 0.1 to 100 µm. The fresh dust has its middle at 8 µm and a geometric standard deviation of 2.2, the fine dust 3 µm and 1.8.

<a id="theory-12.4.2-p22"></a>
A ball of diameter $d$ and density $\rho$ shows the area $\pi d^2/4$ and weighs $\pi\rho d^3/6$. So one kilogram of such balls shows $1.5/(\rho d)$ square metres. Light is blocked by $Q$ times that area. For grains much wider than the wavelength [$Q$ is close to 2](../optics/population-extinction.md#theory-8.3), and for our mixes it is 2.3 to 2.5. A column $C$ of one size then has the optical depth

<a id="theory-12.4.2-eq2" tabindex="-1"></a>
[Equation 12.4.2.2](#theory-12.4.2-eq2) · Haze and fallout of one size

$$
\tau=\frac{3\,Q}{2\,\rho\,d}\,C,\qquad F=\frac{v}{H}\,C=\frac{2\,\rho\,d\,v}{3\,Q\,H}\,\tau .
$$

With $v$ close to $d^2$, the fallout for a given haze goes as $d^3$.

<a id="theory-12.4.2-p23"></a>
The table uses the full light calculation for balls, at 550 nm and a refractive index of $1.53+0.0015i$. The dust blocks 0.221, 0.343 and 0.550 m² per gram. With $Q=2$ for all, the two skies would differ by 25 instead of 27.

<a id="theory-12.4.2-p24"></a>
The factor of 27 depends on the biggest grains, which hardly show in the haze. Cut the fresh dust off at 40 µm and only 0.78 g lands instead of 1.05, though the haze is the same within 0.2%. The factor is then 20. Cut it off at 20 µm and it is 11. The factor also depends on new dust. If none comes in, and stirring keeps the layer even, 0.55 g and 0.036 g land in the first day, and the factor is 15. The fresh haze then thins to 0.45.

<a id="theory-12.4.2-p25"></a>
Thinner air aloft changes the depth in Equation 12.4.2.1. In an evenly stirred layer from 0 to 3 km the dust thins upward with the air, and the column holds 87% of the concentration at the ground times 3 km.

</details>

<details class="theory-proof">
<summary>Show full derivation · The test on twelve months</summary>

<a id="theory-12.4.2-p18"></a>
We fixed the rule after we had seen which data exist and before we set deposit against haze. By then we had also read quotes from the authors’ own comparison. They saw comparable trends but doubted a firm relation, and they found the highest deposits from August to October. The optical depths are for light of 500 nm. The main test takes the coarse particles, and the haze of all particles is reported beside it. Each month counts if the haze was measured on enough days. For each month divide the fallout by the optical depth, and compare the largest of these ratios with the smallest,

<a id="theory-12.4.2-eq3" tabindex="-1"></a>
[Equation 12.4.2.3](#theory-12.4.2-eq3) · Spread over the year

$$
\frac{\max\,(F/\tau)}{\min\,(F/\tau)} .
$$

The deposit passes if they differ by no more than a factor of two. It fails if they differ by more than two even at the low end of their error, which 97.5% of our random draws exceed, and by more than chance would allow 95 times in 100. The 25% and 40% are standard deviations, not limits. Otherwise the test is undecided.

| | Main test, haze of coarse particles | Haze of all particles |
| --- | ---: | ---: |
| Largest over smallest ratio | 7.1 | 4.8 |
| Low end of its error | 5.2 | 3.8 |
| Chance alone, 25% error in the deposits | 3.6 | 3.3 |
| Verdict | fails | fails |
| Verdict with 40% error | fails, barely | undecided |

These are the twelve months. The rounded values give 7.0 for the main test instead of 7.1.

| 2015 | Landed in a day, g/m² | Haze of all particles | Haze of coarse particles |
| --- | ---: | ---: | ---: |
| January | 0.237 | 0.215 | 0.126 |
| February | 0.458 | 0.293 | 0.194 |
| March | 0.487 | 0.416 | 0.277 |
| April | 0.374 | 0.678 | 0.527 |
| May | 0.339 | 0.505 | 0.362 |
| June | 0.276 | 0.571 | 0.431 |
| July | 0.189 | 0.403 | 0.260 |
| August | 1.400 | 0.757 | 0.501 |
| September | 0.730 | 0.569 | 0.321 |
| October | 0.884 | 0.391 | 0.196 |
| November | 0.486 | 0.287 | 0.145 |
| December | 0.320 | 0.247 | 0.125 |

<a id="theory-12.4.2-p19"></a>
The paper’s table gives no error for the total deposit, so 25% is our guess. Four collectors on the campus differed from each other by 7 to 38%. That table changes collectors during the year, which we noticed only afterwards. One collector for the whole year gives nearly the same result. August, the month with the most dust, was spoiled by building work [[3]](#engelbrecht "Engelbrecht et al. (2017) · pp. 11473–11474, Fig. 5 · Deposits of four collectors by month, and local dust from construction at the collectors in August."). Without it the factors stay the same.

<a id="theory-12.4.2-p20"></a>
We also looked for the cause in four ways, and agreed to believe a link only if chance would show it less than about once in 80 tries. None passed. For grain size, wind and rain we had fixed the direction in advance and counted chance on that side only. The strongest hint is the season. From April to September each unit of haze came with about half the deposit of the other months, which chance would do 3 or 4 times in 100. Afterwards we also tried the mean of four collectors in place of the printed deposits. Then the season just passes for the haze of all particles, at 12 times in 1000. We do not count that, because we had already seen the data. Months with a larger share of grains below 10 µm also tend to have less deposit for their haze, as our two skies would have it, and chance would do that 7 to 10 times in 100. Wind and rain, taken from a weather model, show no clear link in these twelve months.

</details>

<a id="theory-12.4.3"></a>
## 12.4.3 Retention on exposed surfaces

### The glass forgets

<a id="theory-12.4.3-p1"></a>
Suppose you visit the panel only once a month. You weigh what is there. But wind, rain and gravity have been at work since your last visit. How much of what fell do you still see?

<a id="theory-12.4.3-p2"></a>
Take a simple rule. Each day the same fallout $F$ arrives, and each day a share $r$ of the dust on the glass leaves. A clean panel loses little, because it has little to lose. As dust builds up the loss grows, until it equals the gain. Then the dust $m$ stays the same, however long you wait. After a time $t$ it is

<a id="theory-12.4.3-eq1"></a>
[Equation 12.4.3.1](#theory-12.4.3-eq1) · Dust on the glass

$$
m=\frac{F}{r}\left(1-e^{-rt}\right),\qquad\text{never more than }\frac{F}{r}.
$$

<a id="theory-12.4.3-p3"></a>
Let 0.2 g fall on each square metre every day, and let a tenth of the dust leave every day.

| After | Has fallen | Still on the glass | You see |
| ---: | ---: | ---: | ---: |
| 7 days | 1.4 g | 1.0 g | 72% |
| 30 days | 6.0 g | 1.9 g | 32% |
| 90 days | 18 g | 2.0 g | 11% |

<a id="theory-12.4.3-p4"></a>
After a month the panel is nearly as dusty as it will ever be. It has stopped counting. It no longer shows what has fallen since you cleaned it. It shows about the last ten days.

<a id="theory-12.4.3-p5"></a>
Real loss does not come so evenly. A tenth a day is our choice, and we found no measured rate for bare glass. But the direction is seen outdoors. In Helwan a flat plate wiped clean each month gathered 8.5 g on average. A plate left alone for about seven months held 15.8 g, not seven times as much [[2]](#elminir "Elminir et al. (2006) · p. 3198 and p. 3200, Table 2 · Flat plates: 8.48 g/m² for monthly exposure and 15.84 after about seven months. Two rains fell in between."). There the loss came in jumps. Two rains washed solar cells on the same roof almost clean. On plates that nobody had ever cleaned the rain left a crust of salt that later showers could not remove [[2]](#elminir "Elminir et al. (2006) · pp. 3199–3200, Fig. 8 · Rain of 3 and about 11 mm restored the cells, while dissolved and regrown salts formed a crust on plates never cleaned.").

### Two plates know more than one

<a id="theory-12.4.3-p6"></a>
There is a cheap way out. Put two clean plates side by side on the same day. Weigh one after 14 days and the other after 28. If nothing leaves, the second holds twice as much. In our case it holds 1.88 g and the first 1.51 g, only a quarter more. The dust on the first was there for the first two weeks, and what is left of it lies on the second too, under two more weeks of dust. So the ratio shows how much is lost in between. From the two weights we [work out both](#theory-12.4.3-p13) the loss of a tenth a day and the 0.2 g that fell. It is a touchy method. Errors of 5% in the weights can turn the 0.2 g into 0.17 or 0.24.

<a id="theory-12.4.3-p7"></a>
This works when fallout and loss are steady. A single storm spoils it. Suppose that rain on day 24 washes half of the dust off the second plate. The first was already weighed on day 14 and safe indoors. The second then holds less than the first, and no steady loss can explain that. A wash as strong as that gives itself away.

<a id="theory-12.4.3-p26"></a>
A weaker one does not. If the rain takes a fifth of the dust, the two plates give 0.29 g a day instead of 0.20 g. If it takes 30%, they give 0.60 g, three times the truth, and nothing warns you. A change in the fallout itself misleads them as well. So keep a record of rain and storms, and begin again with clean plates after each.

### What stays is not what fell

<a id="theory-12.4.3-p8"></a>
Do all grains leave alike? Hardly. The pull of the wind on a grain grows with its area, and the force that holds it only with its width. So of single grains the big ones tend to go first [[5]](#kulkarni "Kulkarni, Baron & Willeke (2011) · pp. 8–9 · Detaching forces grow faster with size than adhesion, grains below 10 µm are hard to remove one by one, and thick layers come off in pieces."). Say that a 10 µm grain has a chance of a tenth to leave each day, and a 20 µm grain twice that. Then after 30 days half of the fresh dust on the glass is in grains above 15 µm instead of 25. The panel now looks as if a finer dust had fallen. If the loss grows as fast as the fall speed does, the dust on the glass ends up with the same sizes as the dust in the air. That looks like a perfect match, and it is an accident.

<a id="theory-12.4.3-p9"></a>
This is [the lesson of §12.3](dust-transport.md#theory-12.3.2-p29) again. In the air the big grains had fallen out, and here they have blown off. Each time the average has changed, though no grain has grown or shrunk.

<a id="theory-12.4.3-p24"></a>
So what has left must be added back size by size. Sort the dust on both plates, and use the ratio for each size alone. With the loss we just assumed, it looks like this.

| Grains | Second plate over first | Loss in a day | Fell in 14 days, for each gram on the first plate |
| ---: | ---: | ---: | ---: |
| 5 µm | 1.50 | 5% | 1.4 g |
| 10 µm | 1.25 | 10% | 1.9 g |
| 20 µm | 1.06 | 20% | 3.0 g |

<a id="theory-12.4.3-p25"></a>
With perfect weights the fallout comes back in full this way, and with it the air. The total weights alone find only 69% of the fallout. They also give all sizes the same loss, too much for the fine grains and too little for the coarse, and the column then comes out about 30% too high.

<a id="theory-12.4.3-p27"></a>
Real weights are not perfect, and the big grains suffer first. For 20 µm grains the second plate is only 6% heavier than the first. If each weight is typically off by 5%, then one time in five the second plate comes out lighter, and that size gives no answer. For 30 µm grains it happens four times in ten. That hurts the fallout, because grains above 20 µm make 62% of it. It hurts the column much less, because they hold only 12% of that. The cure is to weigh sooner. With plates of 5 and 10 days the 20 µm grains nearly always gave an answer in our trials, and two times in three it was right within about 15%.

### What it costs in light

<a id="theory-12.4.3-p10"></a>
How much light does the dust on the panel take? On glass a grain matters less than in the sky. A photometer that looks at the Sun loses all light that a grain turns aside. A panel still gets most of it, because most is turned only a little and goes on into the glass. For balls we find that a gram on each square metre costs 1.4% of the light for the fresh fallout and 3.5% for the fine one. Fine dust shades more per gram. But at equal haze more coarse dust lands. In one day the fresh sky costs the panel 1.5% and the fine one 0.14%.

<a id="theory-12.4.3-p11"></a>
Measured losses are of the same size or higher. At five places in the United States a thin film of natural dust took about 5.5% for each gram on a square metre, with much scatter [[6]](#boyle "Boyle et al. (2015) · p. 3, Eq. 1 and Fig. 4 · 5.5% of transmission per g/m², glass exposed for two weeks at five sites, up to 0.8 g/m². The paper does not say whether light scattered forward was counted."). A later paper of the same group gives 2.8% [[7]](#boyle2017 "Boyle et al. (2017) · abstract only · 2.8% of transmission per g/m². We could not open the paper."). Several things may make real dust cost more than our balls. Real grains are flat and lie on their broad side, soot is darker than dust, and some instruments miss the light that is only bent. The rule holds for thin films. Once grains lie on top of each other, the next gram costs less.

<details class="theory-proof">
<summary>Show full derivation · Loss, two plates and light</summary>

<a id="theory-12.4.3-p12"></a>
The dust on the glass gains $F$ and loses $r\,m$ in each unit of time. So $dm/dt=F-r\,m$, and from a clean start this gives Equation 12.4.3.1. For small $rt$ it is $F\,t$, all that fell. If a rain comes every 14 days and takes half of what is there, and nothing else leaves, the dust swings between 2.8 g after a rain and 5.6 g before it.

<a id="theory-12.4.3-p13"></a>
Two clean plates, weighed after $t$ and $2t$, hold $m_1$ and $m_2$. Dividing the later weight by the earlier one gives

<a id="theory-12.4.3-eq2" tabindex="-1"></a>
[Equation 12.4.3.2](#theory-12.4.3-eq2) · Loss from two plates

$$
\frac{m_2}{m_1}=1+e^{-rt},\qquad r=-\frac1t\ln\left(\frac{m_2}{m_1}-1\right),\qquad F=\frac{r\,m_1}{1-e^{-rt}} .
$$

With 1.507 and 1.878 g and $t=14$ days this gives $r=0.10$ per day and $F=0.20$ g. If each weight has an independent error of 5%, $r$ lies between 0.08 and 0.13, and the fallout between 0.17 and 0.24 g, in two cases out of three. For a mix whose big grains leave faster, the total weights give a middling $r$ and a fallout that is too low. With the fresh dust and a loss that grows in step with size, a tenth a day at 10 µm, they give $r=0.14$ and 69% of what fell. Apply that one correction to every size and the column comes out as 2.9 g instead of 2.25.

<a id="theory-12.4.3-p14"></a>
For the light we sent green light of 550 nm straight down onto balls with an index of $1.53+0.0015i$ and counted as lost what they absorb or throw backward. The fresh, five-day and fine fallouts cost 1.4, 2.6 and 3.5% for each gram on a square metre. The index matters. With 0.0005 in place of 0.0015 the fresh fallout costs 0.8%, with 0.003 it costs 1.9%. The glass itself, and light that bounces between glass and grain, are left out. The grains cover 3, 8 and 11% of the glass for each gram. In a study with soiled glass from several countries the light lost was a little under half of the area covered [[8]](#smestad "Smestad et al. (2020) · p. 9, Fig. 7 · Loss of light, direct and scattered together, against the area covered by dust on glass left out for eight weeks. The slope is 0.44 without one site and 0.38 with it."). That would make 1.3, 3.6 and 5% here. When the grains together show a tenth of the area of the glass, overlap hides about 5% of their shadow.

</details>

### Try it

<a id="theory-12.4.3-p15"></a>
The program makes a crowd of grains with a given haze, lets it fall on a panel, and takes a share of it away again. The last column reads the glass backwards. It divides each size by its fall speed and by the days, as if nothing had left. Compare it with the first line. The two lines at the end use two plates, after 14 and 28 days, to add back what has left. The columns differ slightly from those of the two skies, [because the program treats light more simply](#theory-12.4.3-p23).

```python
import math

median, width = 8, 2.2  # dust in the air: middle size by mass in um, and spread
haze = 0.5              # optical depth of the sky, held steady by new dust
depth = 3000            # m, evenly mixed down to the glass
tilt = 0                # degrees from flat, in still air
loss = 0.1              # share of the 10 um grains that leaves the glass each day
coarse_first = 0        # 0: all sizes leave alike, 1: loss grows with size

def fall_speed(d):  # m/s, for a grain of diameter d in m
    v = slow = 2650 * 9.81 * d**2 * (1 + 0.166e-6 / d) / (18 * 1.8e-5)
    for _ in range(50):  # drag beyond slow, viscous flow
        v = (v + slow / (1 + 0.15 * (1.2 * v * d / 1.8e-5) ** 0.687)) / 2
    return v

def middle(masses):  # size in um with half of the mass below it
    below = 0
    for d, m in zip(sizes, masses):
        below += m
        if below >= sum(masses) / 2:
            return 1e6 * d

sizes = [0.1e-6 * 1000 ** (i / 600) for i in range(601)]  # 0.1 to 100 um
air = [math.exp(-0.5 * (math.log(d * 1e6 / median) / math.log(width)) ** 2) for d in sizes]
dims = sum(2.3 * 1.5 * m / (2650e3 * d) for d, m in zip(sizes, air))  # a grain blocks 2.3 shadows
air = [m * haze / dims for m in air]  # g above each m2
speed = [fall_speed(d) * 86400 * math.cos(math.radians(tilt)) for d in sizes]  # m per day
fell = [m / depth * v for m, v in zip(air, speed)]  # g per m2 and day

print(f"in the air {sum(air):.2f} g/m2, middle size {middle(air):.1f} um")
print(f"falls {sum(fell):.3f} g/m2 per day, middle size {middle(fell):.1f} um")
rate = [loss * (d / 10e-6) ** coarse_first + 1e-9 for d in sizes]  # lost per day

def on_glass(t):  # dust of each size still there after t days
    return [f * (1 - math.exp(-r * t)) / r for f, r in zip(fell, rate)]

def undo(first, second, t):  # fallout from plates weighed after t and 2t days
    if second <= first * (1 + 1e-12):  # no gain left to weigh, so no answer
        return 0
    r = -math.log(second / first - 1) / t
    return r * first / (1 - math.exp(-r * t))

print("days  fell g/m2  kept g/m2  middle size um  air read back g/m2")
for t in [1, 7, 30, 90]:
    kept = on_glass(t)
    back = sum(k / t / v * depth for k, v in zip(kept, speed))
    print(f"{t:4} {t * sum(fell):10.2f} {sum(kept):10.2f} {middle(kept):15.1f} {back:19.2f}")

first, second = on_glass(14), on_glass(28)
found = [undo(a, b, 14) for a, b in zip(first, second)]
print(f"two plates, total weight: {undo(sum(first), sum(second), 14):.3f} g/m2 per day")
print(f"two plates, size by size: {sum(found):.3f} g/m2 per day,"
      f" air {sum(f / v * depth for f, v in zip(found, speed)):.2f} g/m2")
```

```text
in the air 2.25 g/m2, middle size 8.0 um
falls 1.046 g/m2 per day, middle size 25.1 um
days  fell g/m2  kept g/m2  middle size um  air read back g/m2
   1       1.05       1.00            25.1                2.14
   7       7.32       5.27            25.1                1.62
  30      31.39       9.94            25.1                0.71
  90      94.18      10.46            25.1                0.25
two plates, total weight: 1.046 g/m2 per day
two plates, size by size: 1.046 g/m2 per day, air 2.25 g/m2
```

<a id="theory-12.4.3-p16"></a>
Make one change at a time, starting each time from the program above. Before you run it, guess whether the last column will come closer to what is in the air, and whether the total weight of the two plates still finds the fallout.

1. Change `median, width = 8, 2.2` to `median, width = 3, 1.8`, the fine dust.
2. Change `tilt = 0` to `tilt = 45`.
3. Change `loss = 0.1` to `loss = 0`.
4. Change `coarse_first = 0` to `coarse_first = 1`.

<a id="theory-12.4.3-p17"></a>
You should find this. The first five columns are for 30 days.

| Run | In the air | Fell | Kept | Middle size on the glass | Air read back | Fallout from the total weight of two plates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| As printed | 2.25 g | 31 g | 9.9 g | 25 µm | 0.71 g | all |
| 1. Fine dust | 0.97 g | 1.2 g | 0.39 g | 5.9 µm | 0.31 g | all |
| 2. Tilted panel | 2.25 g | 22 g | 7.0 g | 25 µm | 0.71 g | all |
| 3. Nothing leaves | 2.25 g | 31 g | 31 g | 25 µm | 2.25 g | all |
| 4. Big grains leave first | 2.25 g | 31 g | 5.2 g | 15 µm | 0.89 g | 69% |

<a id="theory-12.4.3-p18"></a>
Tilt changes the catch and not the reading, because the program knows the tilt and divides by it. Loss spoils the reading, and only the third run gets the air right by itself. In the fourth run the glass keeps less dust than in the first, and yet its reading comes closer to the truth. That is because grains below 10 µm now leave more slowly than a tenth a day, and most of the haze and more than half of the column hang on them. The two plates, read size by size, find the fallout and the air in every run, because these weights are perfect.

<a id="theory-12.4.3-p28"></a>
Real plates have a limit. Try `coarse_first = 2`, where the loss grows about as fast as the fall speed. The big grains then hardly gain between the two weighings. The program accepts any gain above one part in a million million, far less than a balance can see. Even so it leaves out grains above about 45 µm. It finds 79% of the fallout, and still 99% of the air. Ask for a gain of one part in a thousand, with `1e-3` in place of `1e-12`, and grains above about 22 µm drop out. Then it finds 43% of the fallout and 90% of the air.

<a id="theory-12.4.3-p23"></a>
The program lets each grain block 2.3 times the light that falls on its area, the average for our dust. Small particles [bend light around them](../optics/population-extinction.md#theory-8.3) and so block more than their shadow. This one number for all is why the columns here differ slightly from [those of the two skies](#theory-12.4.2-p1).

### What the glass can say

<a id="theory-12.4.3-p19"></a>
Can the dust on a panel tell us what was in the air above it? Its weight alone cannot. Sorted by size, and with four questions answered, it can speak for the air that touched it.

| Ask | Why |
| --- | --- |
| What sizes are on the glass? | For the same haze, grains twice as wide bring about eight times the weight |
| How long was it out, and what has left of each size? | A panel losing a tenth a day shows about the last ten days, and big grains may leave first |
| How fast did each size really land on this collector, at this tilt, in this wind? | In calm air it is the fall speed. In wind it can be several times faster |
| Did the haze reach down to the glass? | Without that you know the air at the glass and not the column |

> Sort what landed by size. To each size add back what has left, and divide by the days and by the speed at which it landed. That is the air at the glass. Only if you know how the dust hangs above it is it also the sky.

<a id="theory-12.4.3-p20"></a>
Here is one to judge yourself. Traps on poles in Kuwait caught 220 g on each square metre in one year and 373 g in the next [[9]](#aldousari "Al-Dousari & Al-Dousari (2021) · pp. 48–49 · Traps at 47 sites, 2009 to 2011, emptied monthly. The book prints the rise as 33.2%. Its own totals give 70%."). Was the air 70% dustier in the second year? The same kind of trap was used in both years, so the collector is not the difference. But sizes, losses, wind and the haze above are not set side by side for the two years. So 70% more dust landed in those traps, and a few windy days with coarse sand would be enough for that. How dusty the air was stays open.

<a id="theory-12.4.3-p21"></a>
Particula can do the falling part. Its [settling speeds](../properties/drag-inertia-settling.md#theory-3.3.3) agree with ours within 2% up to 20 µm, and its [optics](../../guide/optics/population-extinction.md) give the haze. Its [wall-loss process](../../guide/processes/wall-loss.md) takes grains out of the air and keeps only those still airborne. It uses the speed of slow, viscous flow, which is 7% too fast at 40 µm, and it needs short time steps when grains are this big. To follow the dust on a surface, add up what each step removes, and keep the loss from the glass yourself, as the program above does.

<a id="theory-12.4.3-p22"></a>
Our dust has now risen from a field, crossed a sea and landed. Where sand hops over it, it can rise again, and [the first section of this chapter](wind-erosion.md#theory-12.1) tells you when the sand moves. On [snow](snow-impurities.md#theory-14.5.1), the same thin film does more than dim a panel. It darkens the ground, and the snow beneath it melts sooner. To trace smoke back to a fire, start at the other end of the journey. [How much particle mass did each phase of the fire release?](fire-emissions.md#theory-13.1-p1)

[Part V opening and symbols](../parts/part-iii/index.md) · [Index for Part V](../parts/part-iii/subject-index.md)

## Sources

<a id="waza"></a>
[1] Andebo Waza, Kilian Schneiders, Jan May and others (2019). Field comparison of dry deposition samplers for collection of atmospheric mineral dust: results from single-particle characterization. *Atmospheric Measurement Techniques* 12, 6647–6665. [doi:10.5194/amt-12-6647-2019](https://doi.org/10.5194/amt-12-6647-2019), CC BY 4.0. P. 6655, Table 2; p. 6656, Fig. 5a; p. 6659; p. 6660, Figs. 11 and 12; p. 6663. Return to [the four samplers](#theory-12.4.1-p7) or [reading them backwards](#theory-12.4.2-p29).

<a id="elminir"></a>
[2] Hamdy K. Elminir, Ahmed E. Ghitas, R. H. Hamid and others (2006). Effect of dust on the transparent cover of solar collectors. *Energy Conversion and Management* 47, 3192–3203. [doi:10.1016/j.enconman.2006.02.014](https://doi.org/10.1016/j.enconman.2006.02.014). Pp. 3198–3200, Figs. 5 and 8, Table 2. The averages over direction are ours. Return to [tilt](#theory-12.4.1-p11) or [long and short exposure](#theory-12.4.3-p5).

<a id="engelbrecht"></a>
[3] Johann P. Engelbrecht, Georgiy Stenchikov, P. Jish Prakash and others (2017). Physical and chemical properties of deposited airborne particulates over the Arabian Red Sea coastal plain. *Atmospheric Chemistry and Physics* 17, 11467–11490. [doi:10.5194/acp-17-11467-2017](https://doi.org/10.5194/acp-17-11467-2017), CC BY 3.0. Pp. 11473–11476, Figs. 5 and 6a, Table 4. The optical depths are our monthly means of AERONET Version 3, Level 2.0 data from the station KAUST Campus. We thank Yoshihide Wada, the investigator named in the data file, and the KAUST Campus AERONET team for maintaining the site and providing the data. The test is ours. Return to [the figure](#theory-12.4.2-p26), [July and October](#theory-12.4.2-p4), [why October](#theory-12.4.2-p6) or [the test](#theory-12.4.2-p19).

<a id="gonzalez"></a>
[4] Cristina González-Flórez, Martina Klose, Andrés Alastuey and others (2023). Insights into the size-resolved dust emission from field measurements in the Moroccan Sahara. *Atmospheric Chemistry and Physics* 23, 7177–7212. [doi:10.5194/acp-23-7177-2023](https://doi.org/10.5194/acp-23-7177-2023), CC BY 4.0. P. 7197. Return to [speeds in wind](#theory-12.4.2-p29).

<a id="kulkarni"></a>
[5] Pramod Kulkarni, Paul A. Baron and Klaus Willeke (2011). Introduction to aerosol characterization. In *Aerosol Measurement*, 3rd edition, Wiley, pp. 1–13. [doi:10.1002/9781118001684.ch1](https://doi.org/10.1002/9781118001684.ch1). Pp. 8–9. Return to [which grains go first](#theory-12.4.3-p8).

<a id="boyle"></a>
[6] Liza Boyle, Patrick D. Burton, Holly Flinchpaugh and others (2015). Initial results of a five site study comparing spatial variability of soiling and ambient particulate concentrations. Sandia report SAND2015-4247C. [Record at OSTI](https://www.osti.gov/biblio/1255794). P. 3, Eq. 1 and Fig. 4. Return to [measured losses](#theory-12.4.3-p11).

<a id="boyle2017"></a>
[7] Liza Boyle, Patrick D. Burton, Victoria Danner and others (2017). Regional and national scale spatial variability of photovoltaic cover plate soiling and subsequent solar transmission losses. *IEEE Journal of Photovoltaics* 7, 1354–1361. [doi:10.1109/JPHOTOV.2017.2731939](https://doi.org/10.1109/JPHOTOV.2017.2731939). We read only the abstract. Return to [measured losses](#theory-12.4.3-p11).

<a id="smestad"></a>
[8] Greg P. Smestad, Thomas A. Germer, Hameed Alrashidi and others (2020). Modelling photovoltaic soiling losses through optical characterization. *Scientific Reports* 10, 58. [doi:10.1038/s41598-019-56868-z](https://doi.org/10.1038/s41598-019-56868-z), CC BY 4.0. P. 9, Fig. 7. Return to [covered area](#theory-12.4.3-p14).

<a id="aldousari"></a>
[9] Ali Al-Dousari and Noor Al-Dousari (2021). Deposited dust. In *Atlas of Fallen Dust in Kuwait*, Springer, pp. 47–56. [doi:10.1007/978-3-030-66977-5_2](https://doi.org/10.1007/978-3-030-66977-5_2). Pp. 48–49. Return to [the traps in Kuwait](#theory-12.4.3-p20).
