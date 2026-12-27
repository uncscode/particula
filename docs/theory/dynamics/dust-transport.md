---
theorySection: true
theorySymbols:
  n: local-share-left@theory-12.3.1-p3
  v: local-fall-speed@theory-12.3.1-p2
  t: local-time@theory-12.3.1-p3
  H: local-layer-depth@theory-12.3.1-p3
  c: local-grain-concentration@theory-12.3.1-p5
  K: local-stirring-strength@theory-12.3.1-p22
  P: local-settling-to-stirring@theory-12.3.1-p22
  T: local-mean-stay@theory-12.3.1-p24
  z: local-height@theory-12.3.1-p22
  χ: local-shape-factor@theory-12.3.1-p17
  S: local-sulfate-per-gram@theory-12.3.2-p13
  h: local-coat-thickness@theory-12.3.2-p13
  ρ: local-density@theory-12.3.2-p13
  D: local-effective-diameter@theory-12.3.2-p2
  d: local-grain-diameter@theory-12.3.2-p13
description: Follow a dust layer for five days with no new dust, and learn to tell grains that fell out from grains that gained a coat.
---

# 12.3 Transport and atmospheric processing of dust

<a id="theory-12.3"></a>
<a id="theory-12.3-fig1"></a>
![A dust layer drifts from left to right over the sea, with an arrow for the wind. At the left it rises from a dune coast and holds big and small grains. Every grain, big or small, wears a thin rim of the same thickness. Along the way three big grains sink out of the layer in arcs, the last one down to the water. At the right only small grains are left, with the same size and the same rim as at the start, and the haze is paler.](../../images/dust-transport/toc.svg)

<a id="theory-12.3-p1"></a>
A layer of dust leaves the desert and drifts over the sea for five days. When it arrives, its average grain is a third smaller. Its haze is a little paler. And each gram of it carries one and a half times the sulfate it had at the start. It looks as if the grains had shrunk, bleached and soaked up acid on the way. In fact not one grain has changed, and nothing was added. What happened?

## Knowledge graph

<a id="theory-12.3-fig2"></a>
<img src="../../images/dust-transport/graph.svg" width="440" alt="A map around one question: what changed on the way? The centre panel, at the top, shows the same layer of dust twice, at the start and on day 5, after a trip in stirred air. Every grain wears a thin rim, its coat of sulfate. At the start there are big and small grains. On day 5 both grains of 20 micrometres are gone, one of three of 10 micrometres is left, and three of four of 5 micrometres. All nine small grains of 2 micrometres are still there. Those that stay have the same size and the same rim as before. The average size, weighed by area, goes from 5.9 to 3.9 micrometres, and the sulfate in each gram of dust from 14 to 21 milligrams. Grains changed: none. Three arrows lead down to three things that can happen. First, big grains can fall out, which changes the mix. A 10 micrometre grain falls 700 metres a day. After 5 days 31 percent of such grains are left in stirred air and none in still air. Of 2 micrometre grains 95 percent are left either way. Second, a coat can grow, which changes the grains. A coat of 20 nanometres adds 4 percent to the mass of a 2 micrometre grain and 0.8 percent to one of 10 micrometres. Third, clean air can mix in, which thins the haze. With twice the air for the dust, each cubic metre holds half as many grains, and every ratio stays the same. An arrow leads from each of the three to its clue at the bottom, under the words how to tell. Fewer 10 micrometre grains for each 2 micrometre grain than at the start: big ones fell out. More sulfate in grains of one size: sulfate was added. Fewer 2 micrometre grains in each cubic metre with the same ratios: clean air, or rain that took every size alike. One clue is crossed out: sulfate per gram of all dust cannot tell." />

<a id="theory-12.3-p2"></a>
Start at the top, with a made-up layer before and after its trip. It is one example. The three boxes below it are the general cases. The drawing shows which grains stay, and not the true mix of sizes. In this layer only the first of the three things below it has happened. On other trips the grains that stay can also gain a coat, or clean air can thin the haze. Each leaves a different mark, and the last box says how to tell them apart.

<a id="theory-12.3-p3"></a>
§12.3.1 asks how long a big grain can stay up, and what stirring does for it. §12.3.2 looks at what the loss of big grains does to the average, and then at real changes to the grains themselves. The numbers on the map belong to a layer we made up, 3 km deep. It gets no new dust and meets no rain. One µm is a thousandth of a millimetre. Its average size weighs each grain by the [area it shows](#theory-12.3.2-p2), so a wide grain counts for more than a narrow one. Its sulfate is a thin coat of the salt ammonium sulfate, equally thick on every grain and there from the start. Our milligrams count the whole salt, of which the sulfate ion is 73%. They are given for each gram of dust without its coat.

<a id="theory-12.3.1"></a>
## 12.3.1 Coarse particle residence

### Still air empties from the top

<a id="theory-12.3.1-p1"></a>
Take one grain, 10 µm wide, a fifth of the width of a fine hair. In air it soon falls at a [steady speed](../properties/drag-inertia-settling.md#theory-3.3.2), about 0.8 cm s⁻¹. That is slow enough to miss by eye, yet it makes 700 m a day.

<a id="theory-12.3.1-p2"></a>
Now fill a layer 3 km deep with such grains, evenly, and let the air be perfectly still. Every grain sinks at the same speed $v$. So the whole cloud sinks like a block. Its top edge comes down 700 m a day, and below that edge the dust is as thick as ever. After 4.3 days the top edge reaches the bottom, and the last grain is gone.

<a id="theory-12.3.1-p3"></a>
In a time $t$ the block sinks by $vt$. Of a layer of depth $H$ the share still there is [[1]](#flagan "Flagan & Seinfeld (1988) · p. 398, Eq. 7.17 · Collected share in a laminar settling chamber grows in proportion to the fall speed and the time."),

<a id="theory-12.3.1-eq1"></a>
[Equation 12.3.1.1](#theory-12.3.1-eq1) · Still air

$$
n=1-\frac{v\,t}{H}\qquad\text{until }t=\frac{H}{v}.
$$

### Stirring does not hold a grain up

<a id="theory-12.3.1-p4"></a>
Real air is seldom still for days. Sun and wind stir it, and eddies carry grains up as well as down. It is tempting to think that this keeps them aloft. But an eddy lifts as much air as it lowers. Relative to the air around it, each grain still falls at 0.8 cm s⁻¹.

<a id="theory-12.3.1-p5"></a>
What stirring changes is where the grains are. It keeps refilling the bottom of the layer from above. Only what is near the bottom can leave, and only falling takes it through. The air itself does not cross. With $c$ grains in each cubic metre, $v\,c$ of them drop out through each square metre every second. Above that square metre float $H\,c$ grains. So the share $v/H$ of them leaves every second, however many there are. A 10 µm grain has the same chance to leave each day, about one in five, however long it has been there. That gives [[1]](#flagan "Flagan & Seinfeld (1988) · §7.2.3, pp. 399–400, Eqs. 7.18 to 7.21 · With a well-mixed core the number falls exponentially with the fall speed and the time over the depth."),

<a id="theory-12.3.1-eq2"></a>
[Equation 12.3.1.2](#theory-12.3.1-eq2) · Stirred air

$$
n=e^{-vt/H}.
$$

<a id="theory-12.3.1-p6"></a>
The same fall speed now gives two different histories.

| Grain | Falls in a day | $H/v$ | Left after 1, 3 and 5 days, still air | Stirred air |
| ---: | ---: | ---: | ---: | ---: |
| 2 µm | 30 m | 100 days | 99, 97, 95% | 99, 97, 95% |
| 5 µm | 180 m | 17 days | 94, 82, 70% | 94, 84, 74% |
| 10 µm | 700 m | 4.3 days | 77, 30, 0% | 79, 50, 31% |
| 20 µm | 2.7 km | 1.1 days | 8, 0, 0% | 40, 6, 1% |
| 40 µm | 10 km | 0.3 days | 0, 0, 0% | 3, 0, 0% |

<a id="theory-12.3.1-p7"></a>
On the first day the two layers lose 10 µm grains at almost the same rate. Later they part. The still layer is empty on day five, and the stirred one keeps a third. So does stirring hold the big grains up? No. It does not slow the fall. It spreads out the times at which grains leave.

<a id="theory-12.3.1-p8"></a>
Follow grains that start at the very top. In still air each needs 4.3 days to fall out. In stirred air [the mean is also 4.3 days](#theory-12.3.1-p24), but some are swept to the bottom on the first day, and a few are still there after two weeks. These few are the thin tail of big grains that still air would not have. Grains that start low do gain, because stirring also takes them up. Over an evenly filled layer the mean stay is $H/v$ in stirred air and half of that in still air. So stirring doubles the mean stay, and yet no grain falls more slowly.

<a id="theory-12.3.1-fig1"></a>
![Two charts. The left one shows the share of grains left in a layer 3 kilometers deep, over 5 days. Grains of 5 micrometers stay for the most part: after 5 days 70 percent are left in still air and 74 in stirred air. For 10 micrometers the two lines start together and then part. After 5 days none are left in still air and 31 percent in stirred air. Grains of 20 micrometers are gone from still air after 1.1 days, and 1 percent are left after 5 days in stirred air. The right chart shows how the dust mass is spread over grain sizes from 0.5 to 100 micrometers, on a scale that grows tenfold from mark to mark. At the start it is a broad hump around 8 micrometers. On day 5, in stirred air, 46 percent of the mass is left. The fine side of the hump has hardly changed, the coarse side is mostly gone, and the peak is lower and near 5 micrometers. One falling line gives the sulfate per gram of dust for each grain size, the same on both days: 41 milligrams at 2 micrometers and 8 at 10. Two points on it mark the average over all dust: 14 milligrams per gram at the start, at 5.8 micrometers, and 21 on day 5, at 3.8 micrometers.](../../images/dust-transport/charts.svg)

**Figure 12.3.1.1.** Left, the share of the grains still in the air, for three sizes. Right, dust mass by grain size at the start and after five days in stirred air, on one scale. The falling line is the sulfate in each gram of grains of one size, which is the same on both days. The two circles mark the averages over all dust, 14 and 21 mg per gram. Each sits at the grain size whose own sulfate equals that average, which is slightly finer than the average size by area in the text, 5.9 and 3.9 µm. [§12.3.2](#theory-12.3.2-p11) returns to them.

<a id="theory-12.3.1-p9"></a>
Which sizes survive a journey? Compare the fall with the depth. The turning point is the grain that falls just one layer depth during the trip. For our 3 km that is 21 µm for a trip of one day and 9 µm for one of five days. Much finer grains hardly notice the fall. Much coarser ones are gone.

<a id="theory-12.3.1-p30"></a>
In §12.2, two kilometres into a field, the ground [took back almost two thirds as much coarse dust as it released](dust-emission.md#theory-12.2.2-p11). The same exponential was at work there, [along the wind](dust-emission.md#theory-12.2.2-eq3) instead of in time. But that ground kept adding dust, and here we follow one batch. The layer there was 10 m deep, and this one is 3 km. We start after eddies have carried the dust up through all of it, with sizes chosen afresh, so the numbers of §12.2 do not run on into this one. In §12.2 the ground was also close enough for eddies to throw grains against it, so the speed $v$ there was larger. Here $v$ is the fall speed alone.

<a id="theory-12.3.1-p10"></a>
Leaving the layer need not mean landing. Desert dust often travels in a layer that rides on top of the moist air near the sea. A grain that drops out of it still has that air to cross. Rain can also wash dust out much sooner. Our layer has none.

### Big grains where still air should have none

<a id="theory-12.3.1-p11"></a>
Can still air alone explain what is found in the real sky? That is the main question we put to real flights. In August 2015 a research aircraft flew through dust between Cape Verde and the Canary Islands, with probes under its wings that could count grains up to 100 µm. Satellite images traced each outbreak back to where and when it rose [[2]](#ryder "Ryder et al. (2018) · p. 17237, Table 4, and p. 17242, Fig. 8 · Ages of the dust by flight, and largest and effective diameters of 14 level runs in the dust layer. Sizes by flight are in Fig. 5a, p. 17240.").

<a id="theory-12.3.1-p12"></a>
One flight met a single outbreak that was at least 3.9 days old. Suppose that its layer was still, and that it reached up to 6 km, as high as any dust in the whole campaign. From there a 20 µm grain sinks past the lower measurement, at 1.2 km, after 1.7 days. From then on no such grain should be left there. Yet grains of about 20 µm, and even of 30 µm, were there. So still air fails.

<a id="theory-12.3.1-p31"></a>
How firm is that? Three things limit it. The probes can make a grain look 20% too large. A flat grain falls more slowly than a ball. And the age of the dust was traced by eye on satellite images. For round grains of 20 µm still air fails clearly. For the slowest fall we were ready to allow, that of a very flat grain of only 16 µm, it fails only just, because such a grain takes 3.8 days. We had [written down this test](#theory-12.3.1-p27) before we read any size from the figures.

<a id="theory-12.3.1-p13"></a>
This is one outbreak. Two other flights point the same way less clearly, and two met dust too young to tell. Near Barbados, grains of 5 µm and more were found at the very top of a dust layer after about five days, where still air would have left none [[3]](#gasteiger "Gasteiger et al. (2017) · p. 306 and Fig. 9, p. 305 · Grains of 2.5 and 3.25 µm nominal radius in the top 100 m of the layer near Barbados after about 5 days. Sizing uncertainty about 50%.").

<a id="theory-12.3.1-p14"></a>
None of this proves that stirring alone kept them there. Fresh dust that the satellite missed, rising air, or a slower fall would leave a few big grains too. Real layers are often stirred by day and calmer at night, which lies between our two cases.

<a id="theory-12.3.1-p32"></a>
There is a deeper puzzle. How the average size falls with age, our five flights [cannot show](#theory-12.3.1-p29). Several campaigns put together show a pattern. In the first day and a half the dust gets finer fast. After that its average size hardly changes, up to ten days from the source [[4]](#ryder2019 "Ryder et al. (2019) · p. 15368, Fig. 10b, and p. 15371 · Effective diameter against dust age for several airborne campaigns. It drops within about 1.5 days and is then stable to about 10 days, contrary to what settling alone would give. The reasons are called unclear."). Our stirred layer goes on losing its big grains. Its average size by area is 4.7 µm after a day and a half, 3.9 after five days and 3.3 after ten. So something else seems to keep them up in real dust, and the authors say that they do not know what. The campaigns also differ in source, season and probe, so the pattern is not a test. One winter campaign met finer dust, 2.4 µm on average. Take our layer as the case where settling acts alone.

### A flat grain falls more slowly

<a id="theory-12.3.1-p15"></a>
So far our grains were balls. Real dust grains are flat. A typical one is 1.7 times as long as it is wide, and its height is only 0.4 of its width [[5]](#huang "Huang et al. (2023) · p. 2560, Eqs. 9 and 10 · Medians of length to width, 1.70, and height to width, 0.40, compiled by Huang et al. (2020)."). Give such a grain the same volume as a ball. It weighs the same but shows the air more surface, so it falls more slowly.

<a id="theory-12.3.1-p17"></a>
The *shape factor* $\chi$ says how much larger its drag is than that of the ball. For this grain we find about 1.15 if it tumbles and 1.3 if it always falls flat. With 1.15, the 10 µm grain stays 4.9 days instead of 4.3. After five days a stirred layer keeps 36% instead of 31%. Shape slows the clock a little. It does not stop it.

<a id="theory-12.3.1-p33"></a>
Thin air works the other way. Our table takes the air to be equally dense at every height. Real air thins upward, and in a stirred layer that [shortens the stay by 14%](#theory-12.3.1-p20). For this grain the two nearly cancel.

<a id="theory-12.3.1-p18"></a>
Beware of the word diameter here. A flat grain on a filter lies on its broad side and shows its largest shadow. Take a coin five times as wide as it is thick, with a shadow 20 µm wide. If you read its fall speed from that shadow, you expect it to leave our layer in about one day. It is really a 13 µm grain, and if it tumbles it stays almost three. Before you say that a grain stayed up too long, ask [which diameter](../properties/equivalent-diameters.md#theory-3.4) was measured.

<details class="theory-proof">
<summary>Show full derivation · How long a grain stays</summary>

<a id="theory-12.3.1-p20"></a>
Our grains have a density of 2650 kg m⁻³. (§12.2 took 2500 for its specks.) The air has 1.2 kg m⁻³ and a viscosity of 1.8 × 10⁻⁵ Pa s at every height. The fall speed includes [slip and the drag law beyond Stokes](../properties/drag-inertia-settling.md#theory-3.3.2). For 10 µm it is 0.812 cm s⁻¹. Real air thins with height. Stirring then evens out the grains in each kilogram of air, not in each cubic metre, so more of them sit low, where they can leave. With a standard atmosphere the mean stay in a stirred layer is 14% shorter if the layer lies between 0 and 3 km, and 18% shorter between 2 and 5 km.

<a id="theory-12.3.1-p21"></a>
In a stirred layer each square metre of ground has $Hc$ grains above it. It loses $v\,c$ every second, so $H\,dc/dt=-v\,c$. That is Equation 12.3.1.2.

<a id="theory-12.3.1-p22"></a>
Between the two cases lies a layer that is stirred with a finite strength $K$, in m² s⁻¹. Grains then move down by falling and from full to empty places by stirring. The downward flux at height $z$ is

<a id="theory-12.3.1-eq3" tabindex="-1"></a>
[Equation 12.3.1.3](#theory-12.3.1-eq3) · Falling and stirring together

$$
v\,c+K\frac{\partial c}{\partial z},\qquad P=\frac{v\,H}{K}.
$$

<a id="theory-12.3.1-p23"></a>
Nothing passes the top. At the bottom the grains leave at their fall speed, $v\,c$, with no extra pull from stirring. The number $P$ compares the two. After a time $H/v$ a layer with $P=1$ keeps 32% of its grains. For 10 µm that takes $K=24$ m² s⁻¹. The share lies between 37% in the fully stirred layer, where $P$ is small, and none in still air. The condition at the bottom matters. If the ground caught every grain that an eddy brought to it, strong stirring would empty the layer much faster than Equation 12.3.1.2 says.

<a id="theory-12.3.1-p24"></a>
The mean stay $T$ of a grain that starts at height $z$ follows from $K\,T''-v\,T'=-1$. The slope $T'$ is zero at the closed top, and at the bottom $K\,T'=v\,T$. For a grain that starts at the top the solution is $T=H/v$ for every $K$. For grains spread evenly over the layer it is

<a id="theory-12.3.1-eq4" tabindex="-1"></a>
[Equation 12.3.1.4](#theory-12.3.1-eq4) · Mean stay from an even start

$$
T=\frac{H}{v}\left[\frac12+\frac1P-\frac{1-e^{-P}}{P^2}\right],
$$

which runs from $H/(2v)$ in still air to $H/v$ in stirred air. A numerical solution on a fine grid gives the same values.

</details>

<details class="theory-proof">
<summary>Show full derivation · The test on five flights</summary>

<a id="theory-12.3.1-p27"></a>
We knew from the paper that grains of at least 20 µm were in every dust layer it sampled [[2]](#ryder "Ryder et al. (2018) · p. 17243 · Grains of at least 20 µm in all dust layers and of at least 40 µm in 36% of them."). We did not know which flight had which sizes. The rule was fixed first. A still layer with its top at 6 km has lost its 20 µm grains at a height $z$ after the time

<a id="theory-12.3.1-eq5" tabindex="-1"></a>
[Equation 12.3.1.5](#theory-12.3.1-eq5) · When a still layer is clear at height $z$

$$
t=\frac{6\ \text{km}-z}{v}.
$$

We used the lowest plausible height of each flight and its youngest age, which both favour still air. A flight counts against still air if it passes this time for a ball of 20 µm, and also for a grain of only 16 µm with $\chi=1.4$. That allows for a sizing error of 20%. If only the ball passes, we say that the still layer hardly fits.

| Flight | Age, days | Height, km | Clear after, 20 µm ball, days | Clear after, slowest grain, days | Largest size class, µm | Such a still layer |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| b920 | 3.9 to 4.6 | 1.2 | 1.7 | 3.8 | 30 | does not fit |
| b924 | 1.9 to 2.2 | 0.92 | 1.85 | 4.0 | 80 | hardly fits |
| b932 | 1.9 to 3.0 | 1.8 | 1.53 | 3.3 | 50 | hardly fits |
| b928 | 1.4 to 3.1 | 1.8 | 1.53 | 3.3 | 50 | undecided |
| b934 | 0.7 to 2.9 | 1.8 | 1.53 | 3.3 | 30 | undecided |

The height of 1.8 km is the lowest usual one in the campaign, because the paper does not print the heights of these flights.

<a id="theory-12.3.1-p28"></a>
For b920 the margin is thin in the slow case, 3.9 against 3.8 days. With 15 µm, the lower edge of the size class, a still layer would hardly fit instead of not at all. Afterwards we noticed that the same flight also held 30 µm grains. That makes the result firmer, but it was not part of the test. The age matters most. It comes from following the dust by eye on satellite images. Wind models gave other travel times, and the authors trusted the images more [[2]](#ryder "Ryder et al. (2018) · p. 17230 · Dust was tracked back by eye in satellite images. Back trajectories gave other paths and travel times."). Three of the flights met dust from two or three outbreaks. We read the sizes by flight from Fig. 5a of the paper. Our effective diameters are 2 to 10% below its printed ones.

<a id="theory-12.3.1-p29"></a>
For the average size we asked whether it falls with age as a stirred layer predicts. The rule took a layer 4 km deep here, about what the campaign saw, and not the 3 km of our example. The five flights have [effective diameters](#theory-12.3.2-p2) of 3.8 to 4.2 µm, whatever their age, and each met different dust. We drew the logarithm of the measured diameter against the logarithm of the predicted one and took the slope. A slope of 1 means that the size falls as predicted, and 0 means no change. The five flights give 0.3. We repeated the fit 20 000 times with ages drawn from their ranges, a 5% error of size and the scatter of the fit. That gives a 95% range from −1.7 to 2.5. With 3 km the slope is 0.25, from −1.5 to 2.2. Both answers fit, so the test decides nothing. Our made-up start is also coarser than what the flights met. The test asks only about the fall with age. The record of several campaigns [[4]](#ryder2019 "Ryder et al. (2019) · p. 15368 · Mean effective diameters of 6 to 10 µm right after uplift, and 3.9 to 5.0 µm in three summer campaigns after more than 1.5 days.") starts on the first day and gives 6 to 10 µm there, and 3.9 to 5.0 µm in three summer campaigns after more than a day and a half. We had seen it before we fixed a rule, so we report it and make no test of it.

</details>

<a id="theory-12.3.2"></a>
## 12.3.2 Mineralogy, coatings and optical response

### The average moves, the grains do not

<a id="theory-12.3.2-p1"></a>
Now put grains of all sizes into the layer. Half of the mass is in grains wider than 8 µm at the start, and 12% is in grains wider than 20 µm. After five days of stirring 54% of the mass has dropped out, most of it coarse.

<a id="theory-12.3.2-p2"></a>
A common average for haze is the *effective diameter* $D$. It weighs each grain by the area it shows to the light. It falls from 5.9 to 3.9 µm. No grain shrank. The big ones left, and the average is taken over those that stayed.

<a id="theory-12.3.2-p3"></a>
The light changes too, in three steps. First, a gram of fine dust shows more area than a gram of coarse, so each gram still in the air blocks 55% more light than before.

<a id="theory-12.3.2-p37"></a>
Second, the haze gets paler. A big grain swallows a larger part of the light it meets, because the light has a longer way through it. All our grains are of the same material, so only the size counts here. When the big grains leave, the dust that remains [swallows a smaller part and scatters a larger one](#theory-12.3.2-p18). For the middling dust we chose, it takes up 8 of every 100 units of the light it blocks at first, and 6 after five days. Darker or lighter dust gives other numbers and the same direction. The haze has become paler, and no mineral has changed.

<a id="theory-12.3.2-p38"></a>
Third, the haze gets thinner. Less than half of the dust is left, and it blocks about 71% of the light that the whole layer blocked at the start.

<a id="theory-12.3.2-p4"></a>
This has been watched in a closed chamber. As coarse dust settled and none was added, the scattered part rose, while the light-absorbing strength of the material stayed about the same [[6]](#dibiagio "Di Biagio et al. (2019) · p. 15515 · Single-scattering albedo rises with time in the chamber, mostly because the coarse share falls. The imaginary index stays about constant.").

### Settling sorts sizes, and hardly minerals

<a id="theory-12.3.2-p5"></a>
Does the loss of big grains also change what the dust is made of? It must, if different minerals sit in grains of different size. In Morocco grains were collected near the ground and sorted by size and mineral [[7]](#kandler "Kandler et al. (2009) · p. 38, Table 1 · Volume shares of minerals in ten size classes from 0.16 to 158 µm, from single-grain analysis at Tinfou, Morocco. Hematite was assumed to hold 20% of the iron.").

| Volume share in grains of about | 1.6 µm | 7 µm | 16 µm | 35 µm | 71 µm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quartz | 11% | 11% | 15% | 21% | 45% |
| Calcite | 8.1% | 9.2% | 5.9% | 3.6% | 1.2% |
| Hematite, an iron oxide | 0.8% | 0.7% | 0.7% | 0.8% | 0.6% |

<a id="theory-12.3.2-p6"></a>
Quartz sits more in the big grains. Hematite, which gives dust its colour, is spread almost evenly. The team measured iron and took a fixed fifth of it as hematite, so this is really the spread of iron. We give our layer these minerals and let it settle for five stirred days. More than half of the dust is lost, yet quartz only goes from 13 to 11%, and hematite stays at 0.7%. Settling changes the sizes a great deal and the minerals very little.

<a id="theory-12.3.2-p7"></a>
A paler haze does not by itself mean that big grains were lost. It can also come from another soil. And lost grains need not make it paler. If the iron sat mostly in fine clay, the loss of coarse quartz would leave the rest richer in iron. In [a case we made up](#theory-12.3.2-p20) that cancels the effect. Flights show how much the soil counts. On the ones above, the sizes hardly varied, so the differences in how much light the dust absorbed came mainly from its minerals. Over the desert itself, earlier flights had found that size mattered more [[2]](#ryder "Ryder et al. (2018) · p. 17249 · Composition was the main cause of the spread of the single-scattering albedo in these flights. The authors call this the opposite of what the earlier Fennec flights over the Sahara had found.").

<a id="theory-12.3.2-p34"></a>
§12.2 ended by asking how someone far downwind can tell where the dust came from. The size of the grains is a poor witness, because settling changes it. The minerals are a better one, if the soils it may have come from differ in them, and if acids have not eaten them on the way. With the minerals from Morocco, settling hardly moves them in our calculation.

### A coat changes the grain itself

<a id="theory-12.3.2-p8"></a>
Grains can also truly change. Sulfur dioxide and nitric acid from the air react on their surface, small sulfate particles stick to them, and cloud drops that dry up leave salt behind. What a grain takes on depends on its mineral. Carbonates tend to take nitrate, and clays and feldspars tend to take sulfate [[8]](#liss "Liss & Johnson (2014) · pp. 197–198 · Paths of internal mixing of dust with sulfate and nitrate, and which minerals favour which.").

<a id="theory-12.3.2-p9"></a>
How thick is such a coat? For silicate grains in Morocco a middle value of 20 nm was worked out from their sulfur [[7]](#kandler "Kandler et al. (2009) · p. 44 · Median ammonium sulfate coat of 20 nm, calculated from element ratios of silicate grains with an assumed core composition."). We lay a coat of 20 nm of ammonium sulfate on every grain. A thin coat goes with the surface, and fine grains have more surface for each gram. So the coat adds 4% to the mass of a 2 µm grain and only 0.8% to one of 10 µm.

<a id="theory-12.3.2-p10"></a>
You would hardly notice it. The 10 µm grain falls 0.4% faster. The whole haze blocks about 3% more light, and the part that it swallows changes far less than by the loss of big grains.

<a id="theory-12.3.2-p33"></a>
A coat may matter more for water, because salts can draw it in and some minerals cannot. That has to be checked and not assumed. In Puerto Rico, after six to eight days over the Atlantic, only about a fifth to a quarter of the grains showed any sulfate, chloride or sea salt. Thinner films may have escaped the method, so this does not show that the rest had no coat. Those with sulfate or chloride did not swell even at 94% humidity. Those with sea salt stuck to them did [[9]](#denjean "Denjean et al. (2015) · p. 7837, Table 1, and pp. 7838–7840 · Mixing state of 450 grains above 1 µm, and their growth in humid air. Thin films may escape the X-ray method.").

### The sulfate that nobody added

<a id="theory-12.3.2-p11"></a>
Back to the riddle. Suppose that every grain already wore its coat when it left the coast, 20 nm on big and small grains alike, and that nothing touched it afterwards. At first a gram of our dust carries 14 mg of sulfate. After five stirred days it carries 21 mg.

<a id="theory-12.3.2-p12"></a>
The reason is again the big grains. They hold much dust for little coat. The grains that fall out take 54% of the dust with them but only 30% of the sulfate. So each gram that stays is richer. The right side of [Figure 12.3.1.1](#theory-12.3.1-fig1) shows it. The line of sulfate stays where it is, and the dust moves along it to finer grains. This hangs on the coat being equally thick on all grains. If each grain held the same *share* of sulfate, big or small, nothing would change.

<a id="theory-12.3.2-p13"></a>
For a thin coat of thickness $h$ this fits in one line. The volume of a coat is the surface of the grain times $h$. A ball of diameter $d$ has a surface of $6/d$ for each unit of its volume. For a mix of sizes the effective diameter $D$ takes the place of $d$, because that is the average that keeps this rule true. The sulfate per gram of dust is therefore

<a id="theory-12.3.2-eq1"></a>
[Equation 12.3.2.1](#theory-12.3.2-eq1)

$$
S\approx\frac{6\,h}{D}\,\frac{\rho_\text{coat}}{\rho_\text{dust}}.
$$

<a id="theory-12.3.2-p14"></a>
Here $\rho$ is density, 1770 kg m⁻³ for the coat and 2650 for the dust. The effective diameter is the sum of $d^3$ over all grains divided by the sum of $d^2$. At the start $6\times0.020/5.9\times1770/2650$ gives 0.0136, or 14 mg per gram. The symbols $c$ and $h$ stood for other things in §12.2. The coat $h$ and the average size $D$ enter together. If $D$ shrinks from 5.9 to 3.9 µm, $S$ rises by a half, just as if the coat had grown from 20 to 30 nm. From $S$ alone you cannot tell which it was.

<a id="theory-12.3.2-p15"></a>
The way out is to look at grains of one size. For grains close to 2 µm the sulfate stays at 41 mg in each gram of dust, whatever the big ones do. Settling hardly moves that number. Flat grains stay a little longer than round ones of the same size, and with more surface they carry more coat. [Near 2 µm](#theory-12.3.2-p35) this adds only about 0.1%. At 10 µm it can add 3%, so a small rise there proves nothing. If the number rises clearly, sulfate was added to these grains, or other particles joined them. The size range must be narrow. Settling alone raises the sulfate in each gram by less than 1% for all grains from 1 to 3 µm together, by 3% from 1 to 5 µm, and by 14% from 1 to 10 µm.

<a id="theory-12.3.2-p32"></a>
If the number stays the same, be careful. It speaks only for that size. Sulfate may have gone onto big grains alone, or have come as separate fine particles between the grains. Look at several sizes, and look for loose sulfate, before you say that nothing was added.

<a id="theory-12.3.2-p36"></a>
Clean air is the simplest of the three. It takes no grain away and changes none. It gives them more room. With twice the air for the dust, each cubic metre holds half as many grains of every size, so the counts halve and every ratio stays. Rain, or anything else that takes half of the grains of every size, would give the same readings. The table holds for a trip without rain.

| What you measure | Big grains lost | Coat grows from 20 to 40 nm | Clean air doubles the volume, same depth |
| --- | --- | --- | --- |
| Number of 2 µm grains per m³ | 5% lower | the same | **halved** |
| Number of 10 µm grains for each of 2 µm | **a third of before** | the same | the same |
| Sulfate per gram, grains near 2 µm | the same | **doubled** | the same |
| Sulfate per gram, all dust | one and a half times | doubled | the same |

Losses are for five days in our stirred layer, without rain. The clean air mixes in from the side, so the depth stays the same.

<a id="theory-12.3.2-p16"></a>
Each bold entry marks the row that points to one cause. The last row points to none by itself. If two causes act together, read row by row. Five days of loss and a doubled coat leave a third of the 10 µm grains for each of 2 µm. The sulfate near 2 µm doubles, and the sulfate in all the dust about triples. The table needs two things that a real plume may not give. You must know the dust at the start, because fresh dust from [a finer soil](#theory-12.3.2-p22) can look exactly like old dust that has lost its big grains. And the air that mixes in must be clean. Sea air brings salt and sulfate of its own. If it also deepens the layer, big grains have farther to fall and stay longer.

<details class="theory-proof">
<summary>Show full derivation · Sizes, light and minerals</summary>

<a id="theory-12.3.2-p17"></a>
The mass is spread over the logarithm of the diameter as a bell curve around 8 µm with a geometric standard deviation of 2.2, from 0.1 to 100 µm. All five days use Equation 12.3.1.2 for each size. For grains of diameter $d$ the effective diameter is

<a id="theory-12.3.2-eq2" tabindex="-1"></a>
[Equation 12.3.2.2](#theory-12.3.2-eq2) · Average weighted by area

$$
D=\frac{\sum d^3}{\sum d^2},
$$

summed over all grains. In still air it would fall to 3.3 µm, with 36% of the mass left.

<a id="theory-12.3.2-p18"></a>
Light of 550 nm meets balls with a refractive index of $1.53+0.0015i$. The second part sets the absorption. Dust from 19 soils had 0.0006 to 0.0048 at 520 nm, with a mean of 0.0018 [[6]](#dibiagio "Di Biagio et al. (2019) · p. 15518, Table 4 · Imaginary refractive index of dust from 19 soils at 520 nm, 0.0006 to 0.0048, mean 0.0018, and mean 0.0012 at 590 nm."). It is smaller at longer wavelengths, and 0.0015 lies between their means at 520 and 590 nm. The scattered part of the light that the dust blocks, the *single-scattering albedo*, then goes from 0.921 to 0.941. With 0.003 it goes from 0.864 to 0.894.

<a id="theory-12.3.2-p19"></a>
Each gram blocks 0.221 m² at first and 0.343 m² after five days. That grows faster than the swallowed part shrinks. So each gram also absorbs 16% *more* light than before, although the haze is paler.

<a id="theory-12.3.2-p20"></a>
In the case with iron in the fine part, half of the mass is clay around 4 µm with an index of $1.53+0.005i$, and half is quartz around 15 µm, with an index of 1.54 and no absorption. Both have a geometric standard deviation of 2.0. After five stirred days clay is 78% of the dust instead of 50%. The albedo stays at 0.89. The loss of coarse grains makes the haze paler, and the larger share of clay makes it darker.

<a id="theory-12.3.2-p21"></a>
For the minerals of Morocco we interpolated the measured shares over the logarithm of the diameter. The full change in five days is 13.0 to 11.0% for quartz, 7.7 to 8.7% for calcite and 0.69 to 0.67% for hematite. The table comes from one place near the source.

<a id="theory-12.3.2-p22"></a>
Fresh dust with the same spread around 5.3 µm instead of 8 has an effective diameter of 3.9 µm, as our dust has after five days. The average size alone cannot tell the two apart.

</details>

<details class="theory-proof">
<summary>Show full derivation · Coats</summary>

<a id="theory-12.3.2-p23"></a>
A coat of thickness $h$ on a ball of diameter $d$ adds the share

<a id="theory-12.3.2-eq3" tabindex="-1"></a>
[Equation 12.3.2.3](#theory-12.3.2-eq3) · Mass added by a coat

$$
\left[\left(1+\frac{2h}{d}\right)^3-1\right]\frac{\rho_\text{coat}}{\rho_\text{dust}}
\approx\frac{6h}{d}\,\frac{\rho_\text{coat}}{\rho_\text{dust}},
$$

with 1770 kg m⁻³ for ammonium sulfate. Weighted by mass, the mean of $1/d$ is $1/D$, which gives Equation 12.3.2.1. With $h=20$ nm it gives 13.7 mg per gram at the start. The full sum, with the first form, gives 13.9.

<a id="theory-12.3.2-p24"></a>
The same thickness on every size is an assumption. It holds if the surface takes up gas slowly. If every molecule that hits were to stick, big grains would wait for gas to drift toward them. Take a gas whose molecules fly at 250 m s⁻¹ and spread at $10^{-5}$ m² s⁻¹. On its way to a grain of diameter $d$ it meets two resistances that add up, $d/(2\times10^{-5})$ for the drift through the air and $4/250$ for the landing, both in s m⁻¹ with $d$ in metres. That adds up to 0.52 s m⁻¹ for a grain of 10 µm and 0.12 s m⁻¹ for one of 2 µm. So the big grain gets only 0.22 of the coat of the small one. Settling alone then raises the sulfate per gram even more. In the other direction, if sulfate goes with the volume of the grain, settling does not raise it at all.

<a id="theory-12.3.2-p35"></a>
Shape can sort grains of one size too. Let half of them be balls and half very flat, with $\chi=1.4$ and one and a half times the surface of the ball. After five stirred days the flat ones make up 50.4% at 2 µm and 58% at 10 µm. With the same coat thickness on all, the sulfate per gram then rises by 0.14% and 3.3%.

<a id="theory-12.3.2-p25"></a>
For light we used coated balls. To see why the [arrangement of material inside a sphere](../optics/sphere-limits.md#theory-8.2.4-p13) matters, compare the example of black carbon in sulfate. The sulfate is almost clear and bends light almost as strongly as the dust, so the coat works mainly as a slightly larger grain. The whole haze blocks 2.6% more light at the start, and its albedo rises by 0.002, for an index of $1.53+0.003i$. At the same index five days of loss raise it by 0.030.

</details>

### Try it

<a id="theory-12.3.2-p26"></a>
The program follows all sizes through still and stirred air. All grains get their coat at the start, and nothing is added later. The column “10 per 2 um” counts the 10 µm grains for each 2 µm grain, as a share of the start. “Mean size” is $D$. In the code `m` is the dust mass in one size class and `s` its sulfate. Clean air is left out, because it would change none of these columns. Watch the last three.

```python
import math

depth = 3000     # m
shape = 1.0      # drag of the grain over that of a sphere of the same volume
coat = 20        # thickness of the sulfate coat at the start, nm
growth = 0       # what the coat gains, nm per day
days = [0, 1, 3, 5]

def fall_speed(d):  # m/s, for a grain of diameter d in m
    slip = 1 + 0.166e-6 / d
    v = slow = 2650 * 9.81 * d**2 * slip / (18 * 1.8e-5 * shape)
    for _ in range(50):  # drag beyond slow, viscous flow
        v = (v + slow / (1 + 0.15 * (1.2 * v * d / 1.8e-5) ** 0.687)) / 2
    return v

sizes = [0.1e-6 * 1000 ** (i / 600) for i in range(601)]  # 0.1 to 100 um
start = [math.exp(-0.5 * (math.log(d / 8e-6) / math.log(2.2)) ** 2) for d in sizes]

print("air      day  mass left %  mean size um  10 per 2 um  sulfate mg/g: all  near 2 um")
for air in ("still", "stirred"):
    for day in days:
        mass, area, sulfate, mass2, sulfate2, n2, n10 = 0, 0, 0, 0, 0, 0, 0
        for d, m in zip(sizes, start):
            falls = fall_speed(d) * day * 86400 / depth
            m *= math.exp(-falls) if air == "stirred" else max(0, 1 - falls)
            s = m * ((1 + 2e-9 * (coat + growth * day) / d) ** 3 - 1) * 1770 / 2650
            mass, area, sulfate = mass + m, area + m / d, sulfate + s
            if 1.8e-6 < d < 2.2e-6:
                mass2, sulfate2, n2 = mass2 + m, sulfate2 + s, n2 + m / d**3
            if 9e-6 < d < 11e-6:
                n10 += m / d**3
        if day == 0:
            ratio = n10 / n2
        print(f"{air:8} {day:3} {100 * mass / sum(start):12.0f} {1e6 * mass / area:13.1f} {n10 / n2 / ratio:12.2f}"
              f" {1000 * sulfate / mass:18.1f} {1000 * sulfate2 / mass2:10.1f}")
```

```text
air      day  mass left %  mean size um  10 per 2 um  sulfate mg/g: all  near 2 um
still      0          100           5.9         1.00               13.9       40.8
still      1           70           4.7         0.78               17.3       40.8
still      3           47           3.8         0.33               21.4       40.8
still      5           36           3.3         0.01               24.3       40.8
stirred    0          100           5.9         1.00               13.9       40.8
stirred    1           76           4.9         0.80               16.4       40.8
stirred    3           56           4.2         0.52               19.2       40.8
stirred    5           46           3.9         0.34               21.1       40.8
```

<a id="theory-12.3.2-p27"></a>
Make one change at a time, starting each time from the program above. Before you run it, guess what happens to the last three columns after five stirred days.

1. Change `depth = 3000` to `depth = 1500`.
2. Change `shape = 1.0` to `shape = 1.4`, a very flat grain.
3. Change `coat = 20` to `coat = 40`.
4. Change `growth = 0` to `growth = 4`, so that the coat grows from 20 to 40 nm while big grains fall out.

<a id="theory-12.3.2-p28"></a>
After five stirred days you should find this.

| Run | Dust left | 10 µm for each 2 µm | Sulfate, all dust | Sulfate near 2 µm |
| --- | ---: | ---: | ---: | ---: |
| As printed | 46% | 0.34 | 21.1 mg per gram | 40.8 mg per gram |
| 1. Half the depth | 32% | 0.12 | 24.6 | 40.8 |
| 2. Very flat grains | 53% | 0.46 | 19.8 | 40.8 |
| 3. Thick coat from the start | 46% | 0.34 | 42.9 | 83.2 |
| 4. Coat grows on the way | 46% | 0.34 | 42.9 | 83.2 |

<a id="theory-12.3.2-p39"></a>
Depth and shape change how many big grains are left, and with them the sulfate of all the dust. Neither can move the last column in this program, which gives flat grains no extra surface. A thicker coat does move it. In the third run both sulfate columns are double those of the first program on every day. The fourth looks the same on day 5. Only the start tells them apart. In the third run the thick coat was there all along. In the fourth the sulfate near 2 µm rose from 40.8 to 83.2 on the way, so sulfate was added.

### Back at the far shore

<a id="theory-12.3.2-p29"></a>
What happened to our dust on its way? Big grains fell out, and nothing else. In our made-up layer that alone made the average grain smaller, the haze paler and the sulfate per gram higher. Before you say that dust has changed on its journey, ask five questions.

| Ask | Why |
| --- | --- |
| Are these the same grains, or only those that stayed? | Losing big grains moves most averages, though no grain changes |
| How far does the grain fall during the trip, compared with the depth of the layer? | That sets which sizes settling alone would take. Stirring leaves a tail, flat grains stay a little longer, and real dust often [keeps more big grains](#theory-12.3.1-p32) |
| Does the sulfate rise in grains of one size? | For fine grains settling cannot do that, so something was added. If it does not rise, check other sizes and loose sulfate too |
| What was the dust like at the start? | A finer soil can look like a long journey |
| Are there fewer grains of every size in each cubic metre? | Clean air or rain can do that and leave every ratio as it was |

> Ask what a gram of fine grains of one size carries, and compare it with the same soil at the start. If that has changed, something happened to the grains or came in beside them. If only the average has changed, it happened to the crowd.

<a id="theory-12.3.2-p30"></a>
Particula has the pieces for this. Its [settling speeds](../properties/drag-inertia-settling.md#theory-3.3.3) agree with ours within 2% up to 20 µm for balls. They take no shape factor. In slow, viscous flow, divide the speed by $\chi$ yourself. Its [optics](../../guide/optics/population-extinction.md) can coat a ball, for light of 550 nm up to a grain width of about 8.7 µm. There the code reaches its limit, a grain about 16 wavelengths wide.

<a id="theory-12.3.2-p31"></a>
Our dust is now fine, pale and far from home, and it is still falling. Sooner or later it lands on a sea, a forest or a solar panel. Can the dust on the panel tell us what was in the air above it? [Section 12.4](dust-deposition.md#theory-12.4-p1) lets it land.

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="flagan"></a>
[1] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice Hall. P. 398, Eq. 7.17; §7.2.3, pp. 399–400, Eqs. 7.18 to 7.21. Return to [still air](#theory-12.3.1-p3) or [stirred air](#theory-12.3.1-p5).

<a id="ryder"></a>
[2] Claire L. Ryder, Franco Marenco, Jennifer K. Brooke and others (2018). Coarse-mode mineral dust size distributions, composition and optical properties from AER-D aircraft measurements over the tropical eastern Atlantic. *Atmospheric Chemistry and Physics* 18, 17225–17257. [doi:10.5194/acp-18-17225-2018](https://doi.org/10.5194/acp-18-17225-2018), CC BY 4.0. P. 17230; p. 17237, Table 4; p. 17240, Fig. 5a; pp. 17242–17243, Fig. 8; pp. 17248–17249. The test is ours. Return to [the flights](#theory-12.3.1-p11), [what we knew](#theory-12.3.1-p27), [the ages](#theory-12.3.1-p28) or [minerals and light](#theory-12.3.2-p7).

<a id="gasteiger"></a>
[3] Josef Gasteiger, Silke Groß, Daniel Sauer and others (2017). Particle settling and vertical mixing in the Saharan Air Layer as seen from an integrated model, lidar, and in situ perspective. *Atmospheric Chemistry and Physics* 17, 297–311. [doi:10.5194/acp-17-297-2017](https://doi.org/10.5194/acp-17-297-2017). Pp. 305–306, Fig. 9. Return to [Barbados](#theory-12.3.1-p13).

<a id="ryder2019"></a>
[4] Claire L. Ryder, Eleanor J. Highwood, Adrian Walser and others (2019). Coarse and giant particles are ubiquitous in Saharan dust export regions and are radiatively significant over the Sahara. *Atmospheric Chemistry and Physics* 19, 15353–15376. [doi:10.5194/acp-19-15353-2019](https://doi.org/10.5194/acp-19-15353-2019), CC BY 4.0. P. 15368, Fig. 10b; p. 15371. The corrigendum of 2020 does not change these. Return to [the puzzle](#theory-12.3.1-p32) or [the test of average size](#theory-12.3.1-p29).

<a id="huang"></a>
[5] Yue Huang, Jasper F. Kok, Masanori Saito and Olga Muñoz (2023). Single-scattering properties of ellipsoidal dust aerosols constrained by measured dust shape distributions. *Atmospheric Chemistry and Physics* 23, 2557–2577. [doi:10.5194/acp-23-2557-2023](https://doi.org/10.5194/acp-23-2557-2023). P. 2560, Eqs. 9 and 10. The shape factors are ours. Return to [flat grains](#theory-12.3.1-p15).

<a id="dibiagio"></a>
[6] Claudia Di Biagio, Paola Formenti, Yves Balkanski and others (2019). Complex refractive indices and single-scattering albedo of global dust aerosols in the shortwave spectrum and relationship to size and iron content. *Atmospheric Chemistry and Physics* 19, 15503–15531. [doi:10.5194/acp-19-15503-2019](https://doi.org/10.5194/acp-19-15503-2019). P. 15515; p. 15518, Table 4. A corrigendum of 2023 changes only Table 6, which we do not use. Return to [the chamber](#theory-12.3.2-p4) or [the index](#theory-12.3.2-p18).

<a id="kandler"></a>
[7] Konrad Kandler, Lothar Schütz, Christa Deutscher and others (2009). Size distribution, mass concentration, chemical and mineralogical composition and derived optical parameters of the boundary layer aerosol at Tinfou, Morocco, during SAMUM 2006. *Tellus B* 61, 32–50. [doi:10.1111/j.1600-0889.2008.00385.x](https://doi.org/10.1111/j.1600-0889.2008.00385.x). P. 38, Table 1; p. 44. Return to [minerals by size](#theory-12.3.2-p5) or [the coat](#theory-12.3.2-p9).

<a id="liss"></a>
[8] Peter S. Liss and Martin T. Johnson, editors (2014). *Ocean-Atmosphere Interactions of Gases and Particles*. Springer. [doi:10.1007/978-3-642-25643-1](https://doi.org/10.1007/978-3-642-25643-1). §4.2.3.2, pp. 197–198. Return to [what a grain takes on](#theory-12.3.2-p8).

<a id="denjean"></a>
[9] Cyrielle Denjean, Sandrine Caquineau, Karine Desboeufs and others (2015). Long-range transport across the Atlantic in summertime does not enhance the hygroscopicity of African mineral dust. *Geophysical Research Letters* 42, 7835–7843. [doi:10.1002/2015GL065693](https://doi.org/10.1002/2015GL065693). P. 7837, Table 1; pp. 7838–7840. Return to [the coat after the crossing](#theory-12.3.2-p33).
