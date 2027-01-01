---
theorySection: true
theorySymbols:
  C: local-smoke-concentration@theory-7.3.1-p4
  M: local-mass-released@theory-7.3.1-p4
  p: local-chance-per-volume@theory-7.3.1-p4
  σ: local-average-width@theory-7.3.2-p1
  v: local-eddy-speed@theory-7.3.2-p1
  t: local-travel-time@theory-7.3.2-p1
  T: local-velocity-memory@theory-7.3.2-p1
  π: local-circle-constant@theory-7.3.2-p6
  K: local-eddy-diffusivity@theory-7.3.2-p5
  U: local-mean-wind@theory-7.3.2-p6
  x: local-distance-downwind@theory-7.3.2-p6
  y: local-distance-crosswind@theory-7.3.2-p6
  z: local-height@theory-7.3.2-p6
  H: local-source-height@theory-7.3.2-p6
  q: local-release-rate@theory-7.3.3-p1
  h: local-lid-height@theory-7.3.3-p5
  n: local-image-index@theory-7.3.3-p21
  F: local-buoyancy-flux@theory-7.3.4-p2
  g: local-gravity@theory-7.3.4-p2
  Q: local-heat-output@theory-7.3.4-p2
  ρ: local-air-density@theory-7.3.4-p2
  c: local-heat-capacity@theory-7.3.4-p2
  θ: local-potential-temperature@theory-7.3.4-p2
  γ: local-potential-temperature-gradient@theory-7.3.4-p2
description: Follow one minute of smoke and a whole day of it down the same wind, and see why the peaks part company while, at any one place, each gram gives the same exposure.
---

# 7.3 Atmospheric diffusion and plume dispersion

<a id="theory-7.3"></a>
<a id="theory-7.3-fig1"></a>
![The same chimney in the same wind, seen twice. Above, it smokes all day and the smoke is one unbroken plume that widens and pales downwind. Below, it gave one burst, shown at three later moments with a stopwatch under each. The puff drifts, grows and pales but holds 12 particle marks every time. At equal distance the puff is as wide as the plume.](../../images/plume-dispersion/toc.svg)

<a id="theory-7.3-p1"></a>
A chimney 50 m tall gives off 10 g of smoke every second. One day it burns for a single minute, another day from morning to night. The wind is a steady 5 m s⁻¹, and you stand downwind. We chose these numbers. Average over many such days. At 1 km the minute of smoke peaks at 86 µg m⁻³ near the ground and the all-day smoke holds at 90. By their level you could hardly tell them apart. At 10 km the minute peaks at 2.5 and the day holds at 6.7. No smoke was lost on the way. Why do the two agree close in and not far away? And which number tells you how much smoke you breathed?

## Knowledge graph

<a id="theory-7.3-fig2"></a>
<img src="../../images/plume-dispersion/graph.svg" width="440" alt="Concept map in five linked groups around a central comparison of a puff with a plume. Top left, one speck of smoke keeps its velocity for a while, so its track starts almost straight, and then forgets it, so the track wanders. That memory gives the puff its width. Top right, many specks released at one instant make a puff. The same twelve specks are drawn at three later times inside wider and wider rings, and the outline opens fast at first and then slowly. Two links run from the puff to the centre. Puffs released in a row overlap, and a wider puff takes longer to pass. The centre compares release time with passing time. When the release is shorter, two overlapping puffs look like one round cloud, and one place sees a tall hump that peaks and fades. When the release is longer, thirteen overlapping puffs make a ribbon, each one paler, because the same grams are shared among them, and the same place sees a low, long stretch that holds steady. The two shaded areas are equal, because the same grams give the same exposure, the concentration added up over time. Bottom right, the ground and the lid turn smoke back. They fold the puff back on itself, and they keep the mass, so all of it still passes. Bottom left, heat lifts smoke above its chimney. In a layer stirred by heat, one narrow fast rising current is balanced by broad slow sinking air. Heat therefore sets where the smoke lands, and most specks go down first." />

<a id="theory-7.3-p2"></a>
Start at the top left. A *speck* is one particle of smoke. *Eddies*, the swirls that stir the air in [§7.2](boundary-layer.md#theory-7.2-p2), push it about, and for a while it keeps the velocity they gave it. Many specks let go at one instant make a *puff*, as in the lower half of the opening picture. It widens fast and then slowly. Puffs released one after another overlap and make a *plume*. Now look at the centre. A puff that is wider along the wind takes longer to pass you. If the chimney burned for longer than that, you see a steady plume. If it burned for less, you see a hump that comes and goes.

<a id="theory-7.3-p3"></a>
The two humps in the centre come from the *same grams*, released fast or slowly. The fast release peaks higher, but the shaded areas, which are the *exposure*, are equal. The opening kept the *rate* the same instead, so the shorter fire gave fewer grams. At the bottom, the ground and a *lid*, a layer of air above that resists stirring, fold the smoke back and keep it in. Heat lifts the smoke, yet in air stirred by heat most specks go down first. We begin with one speck.

<a id="theory-7.3.1"></a>
## 7.3.1 Eulerian and Lagrangian descriptions

<a id="theory-7.3.1-p1"></a>
There are two ways to watch smoke. Stand still and record what blows past, and you have the *Eulerian* view, the one a mast gives you. Or ride along with one speck, and you have the *Lagrangian* view [[1]](#sp "Seinfeld & Pandis (2016) · Ch. 18 opening, p. 763 · Fixed coordinates or coordinates that follow the moving fluid."). The rider learns why smoke spreads. The mast learns how much of it there is. How do we get from one to the other?

<a id="theory-7.3.1-p2"></a>
Release 1000 specks from the chimney at the same instant, and mark where each one is 200 s later. On another occasion release one speck a day for 1000 days and mark those places too. Which set of marks is wider?

<a id="theory-7.3.1-p3"></a>
The daily specks are. Specks released together ride the same large eddies, so they are carried off as a group and only slowly drift apart. Specks released on different days meet different eddies, and their marks take in all the wandering as well. This wider, smoother set is the *average* cloud. One real puff is usually narrower, more ragged, and often somewhere else.

<a id="theory-7.3.1-p4"></a>
The average cloud is the one we can calculate. The marks tell us the chance that a speck is found in each cubic metre at a given time. Call that chance $p$, in m⁻³. A release of mass $M$ then has the average concentration

<a id="theory-7.3.1-eq1"></a>
[Equation 7.3.1.1](#theory-7.3.1-eq1)

$$
C=M\,p.
$$

<a id="theory-7.3.1-p5"></a>
This is the bridge between the two views [[1]](#sp "Seinfeld & Pandis (2016) · pp. 766–767, Eqs. 18.7–18.8 · The mean concentration as a sum of the position probabilities of the particles, for smoke that does not react."). It holds for smoke that goes where the air goes and is neither made nor lost on the way. A single reading is one draw, and it can be far from the average [[1]](#sp "Seinfeld & Pandis (2016) · p. 765 · A measurement is one sample from many possible releases and can differ considerably from the mean."). It is also an average over its own few minutes, so it holds some of the wandering and not all of it.

<a id="theory-7.3.1-p6"></a>
A real minute of smoke may ride a single eddy straight over your head. How wide does the average cloud become, and how fast?

<a id="theory-7.3.2"></a>
## 7.3.2 Instantaneous releases and puff spreading

### A speck remembers, then forgets

<a id="theory-7.3.2-p1"></a>
Let the eddies push specks sideways and up or down at a typical speed $v_\text{rms}$ of 0.5 m s⁻¹, the root of their mean square. A speck keeps the velocity an eddy gave it for about a *memory time* $T$, here 100 s. In that time the wind has carried it 500 m. The *width* $\sigma$ is the standard deviation of the marks in any one direction after a travel time $t$. In that direction about two thirds of the specks lie within one $\sigma$ of the middle. We take the same speed and memory in every direction and at every height. Real air near the ground is not so even-handed, and its vertical eddies are smaller and forget sooner.

<a id="theory-7.3.2-p2"></a>
Predict the width at 100 m and at 500 m, after 20 and 100 s. Is the second five times the first?

<a id="theory-7.3.2-p3"></a>
At first every speck travels in a straight line, and the width is simply speed times time, $v_\text{rms}t$. Long after, each speck has made many turns that have nothing to do with one another. Some cancel, and the width grows only as the square root of time. Taylor’s formula joins the two [[1]](#sp "Seinfeld & Pandis (2016) · p. 783, Eq. 18.81, with limits on p. 771, Eqs. 18.26–18.27 · Spread of one particle about its mean path, averaged over many releases."),[[2]](#stull "Stull (2017) · §19.5.2, p. 731, Eq. 19.13 · The same formula with travel time written as distance over wind speed.").

<a id="theory-7.3.2-eq1"></a>
[Equation 7.3.2.1](#theory-7.3.2-eq1)

$$
\sigma^2=2\,v_\text{rms}^2\,T^2\left(\frac{t}{T}-1+e^{-t/T}\right).
$$

<a id="theory-7.3.2-p4"></a>
The widths are 9.7 m at 100 m and 42.9 m at 500 m, a little less than five times as much. The memory is beginning to fade. From 5 to 10 km the travel time doubles, and the width goes from 212 to 308 m, only 1.45 times as much. Nothing in the formula describes the smoke. For smoke that starts at a point and goes where the air goes, the average width belongs to the air and to the time spent in it.

<a id="theory-7.3.2-p5"></a>
Many models leave the memory out. They spread smoke with a constant *eddy diffusivity* $K=v_\text{rms}^2T$, which is 25 m² s⁻¹ here, and the width is then $\sqrt{2Kt}$ from the start. Far away this agrees. At 100 m it gives 31.6 m where memory gives 9.7. That puff is three times too wide in every direction, so its smoke is about 35 times too dilute. The page on [prescribed wind](prescribed-transport.md#gaussian-puff-in-uniform-air) uses a constant $K$ and shows what a grid adds to the width.

<details class="theory-proof">
<summary>Show full derivation · Width from memory, and one puff against the average</summary>

<a id="theory-7.3.2-p7"></a>
Let $v$ be the velocity of a speck in one direction and $Y$ the distance it has moved. Then $d(Y^2)/dt=2Yv$, and $Y$ is the sum of all the earlier velocities. Average over many releases. If the eddies are the same at all times and places, the average product of the velocities at two moments depends only on the time between them. Let it fade as $v_\text{rms}^2e^{-t/T}$ [[1]](#sp "Seinfeld & Pandis (2016) · p. 783, Eq. 18.80 · An exponential velocity correlation, said to fit rather well.").

<a id="theory-7.3.2-eq3" tabindex="-1"></a>
[Equation 7.3.2.3](#theory-7.3.2-eq3) · Growth of the width

$$
\frac{d\sigma^2}{dt}=2\,v_\text{rms}^2\int_0^{t}e^{-t'/T}\,dt'=2\,v_\text{rms}^2\,T\left(1-e^{-t/T}\right).
$$

<a id="theory-7.3.2-p8"></a>
Integrate once more from $\sigma=0$ to get [Equation 7.3.2.1](#theory-7.3.2-eq1). For $t\ll T$ expand the exponential to second order and $\sigma=v_\text{rms}t$. For $t\gg T$ the growth rate settles at $2v_\text{rms}^2T=2K$. The growth rate starts from zero, which is why no constant $K$ can be right near the source. Early on, the effective value is $v_\text{rms}^2t$ and it rises with the age of the puff.

<a id="theory-7.3.2-p9"></a>
This width is that of single specks about their mean path [[1]](#sp "Seinfeld & Pandis (2016) · pp. 778–781, Figs. 18.1–18.2 and Eqs. 18.65–18.71 · One particle’s wandering about a fixed axis, and why the size of one cloud needs two particles."). Write the place of a speck as the centre of its own puff plus a distance from that centre. Squares add when averaged over many puffs.

<a id="theory-7.3.2-eq4" tabindex="-1"></a>
[Equation 7.3.2.4](#theory-7.3.2-eq4) · Width of the average, of one puff and of its wandering

$$
\sigma^2=\sigma_\text{own}^2+\sigma_\text{wander}^2.
$$

<a id="theory-7.3.2-p10"></a>
Taylor’s formula gives only the left side. To split it you must know how two specks drift apart, and that depends on how large the puff is compared with the eddies. A reading averaged over a few minutes has some of the wandering in it and not all. So a measured width means little without its averaging time [[1]](#sp "Seinfeld & Pandis (2016) · p. 795 and footnote 9, p. 796 · Fitted widths depend on averaging time. The common curves stand for about 10 minutes.").

</details>

### The shape of the average puff

<a id="theory-7.3.2-p6"></a>
Many small, unrelated pushes give a bell-shaped curve in each direction. Let $x$ point downwind from the chimney, $y$ across the wind and $z$ up from the ground. The centre moves with the mean wind $U$ at the height $H$ of the chimney top. $H$ is not the heat flux of §7.2. In open air the three bells multiply, with $\pi=3.1416$ [[1]](#sp "Seinfeld & Pandis (2016) · p. 771, Eq. 18.28 · Mean concentration from an instantaneous source in uniform wind, unbounded air.").

<a id="theory-7.3.2-eq2"></a>
[Equation 7.3.2.2](#theory-7.3.2-eq2)

$$
C=\frac{M}{(2\pi)^{3/2}\,\sigma^3}\,
\exp\!\left[-\frac{(x-Ut)^2+y^2+(z-H)^2}{2\sigma^2}\right].
$$

<a id="theory-7.3.2-p11"></a>
The $\sigma^3$ is a volume. When the width doubles, the same grams fill eight times the space. Yet a chimney rarely stops after one puff. What do the next ones add?

<a id="theory-7.3.3"></a>
## 7.3.3 Continuous plumes and boundary conditions

### Lay the puffs end to end

<a id="theory-7.3.3-p1"></a>
Let the chimney give off $q$ grams every second. The wind stretches each second of smoke over $U$ metres, so every metre of plume starts out holding $q/U$ grams, here 2 g. Puffs spread along the wind too. In a long plume, what one stretch loses to its neighbours it gets back from them, almost exactly, as long as a puff is much shorter than its distance from the chimney. Only the widths across and up are left to thin the smoke, and the volume $\sigma^3$ becomes an area $\sigma^2$.

### The ground turns smoke back

<a id="theory-7.3.3-p2"></a>
The bell also spreads downward, and by 250 m its lower edge has reached the ground. If smoke does not stick there, the part that would lie below ground is folded back up. On the ground the two parts are equal, and straight downwind they give [[1]](#sp "Seinfeld & Pandis (2016) · pp. 785–786, Eqs. 18.85 and 18.88 · Gaussian plume with a totally reflecting ground, set here to one width in both directions."),[[2]](#stull "Stull (2017) · §19.6.2, p. 734, Eqs. 19.20–19.21 · Plume with a ground reflection. Values at the ground are twice those without it.")

<a id="theory-7.3.3-eq1"></a>
[Equation 7.3.3.1](#theory-7.3.3-eq1) · Average at the ground, straight downwind

$$
C=\frac{q}{\pi\,U\,\sigma^2}\,\exp\!\left(-\frac{H^2}{2\sigma^2}\right).
$$

<a id="theory-7.3.3-p3"></a>
Try it at 1 km, where $\sigma$ is 75.3 m. The front factor is 112 µg m⁻³ and the exponential is 0.80, so $C$ is 90. Has the ground doubled the smoke? It has doubled the *concentration at the ground*, compared with a bell that passes straight through. It has not made any smoke. Without the fold, a quarter of the plume would be missing at 1 km and 44% at 10 km. With it, all 10 g cross every plane downwind each second.

<a id="theory-7.3.3-p4"></a>
Close to the chimney the plume is dense but still overhead. At 100 m the ground sees almost nothing. The highest value at the ground is 187 µg m⁻³, 400 m from the chimney, and beyond that the smoke only thins.

<a id="theory-7.3.3-p5"></a>
In §7.2 we stirred smoke through the whole layer at once. Hold that layer’s depth $h$ at 500 m, put a lid there, and stir the smoke evenly from ground to lid without making it any wider across the wind. At 500 m downwind that would give 37 µg m⁻³, and the plume gives 175. At 100 m it would give 165 where there is almost none. The large eddies of [§7.2](boundary-layer.md#theory-7.2.2-eq3) move more slowly in a layer only 500 m deep. They would cross it in about 7 minutes, while this wind carries the smoke 2 km. [§7.3.4](#theory-7.3.4-p4) comes back to such a layer. With the gentler eddies we use here, the lid hardly matters within 10 km. It raises the ground value there by 1%.

### At the same rate a short burst peaks lower, but each gram gives the same exposure

<a id="theory-7.3.3-p6"></a>
Now cut the plume to one minute. The wind draws out a ribbon of smoke 300 m long. At the same rate, how does its peak compare with the steady plume at 1 km and at 10 km? At 1 km the ribbon is about four widths long. Its middle hardly feels the missing ends, and the peak is 95% of the steady value. At 10 km the ribbon is about one width long. Smoke has spread out of its ends, with no neighbours to give any back, and the peak is only 37%. The figure takes one place on each side of that change, 500 m and 5 km.

<a id="theory-7.3.3-fig1"></a>
![Two charts share a vertical axis that runs from zero to the steady plume's level at each distance, set to one. On the left, the concentration from a one minute release rises and falls as it passes. At 500 meters it is a block that lasts about a minute and reaches the steady level. At 5 kilometers it is a low hump that lasts about three minutes that reaches 0.52 of the steady level there. The two shaded areas are equal, each one minute at the steady level. On the right, against distance from 100 meters to 10 kilometers on a logarithmic axis, the peak equals the steady level out to about 500 meters, then falls to 0.52 at 5 kilometers and 0.37 at 10 kilometers. The exposure stays at one at every distance.](../../images/plume-dispersion/charts.svg)

**Figure 7.3.3.1.** One minute of smoke against the steady plume at the same rate, on average at the ground straight downwind. Concentrations are divided by the steady value at the same distance, and exposures by 60 s of it. The steady value is 175 µg m⁻³ at 500 m and 13.8 at 5 km. Left, the minute passes you. The two shaded areas are equal. Right, the peak falls behind with distance while the exposure stays equal to 60 s of the plume. The plume itself thins, so in µg s m⁻³ the exposure at 5 km is about 13 times smaller than at 500 m.

<a id="theory-7.3.3-p7"></a>
Four widths is a rule you can carry with you. While the ribbon $U$ times the release time is longer than $4\sigma$, the peak is [within 5% of the plume](#theory-7.3.3-eq4). Here that holds out to about 1 km. Burn for ten minutes instead and the ribbon is 3 km long, which outlasts four widths even at 10 km. The width that counts is the one along the wind. Real wind is faster higher up and stretches a puff, so a real burst can fall behind sooner.

<a id="theory-7.3.3-p8"></a>
Does the lower peak mean that you breathed less smoke? At 10 km the peak has fallen to 37%, but most of the smoke now takes about four minutes to pass where the fire took one. Add up the concentration at your place, moment by moment, until the last of the smoke has passed. Call the sum the *exposure*. Each gram released adds the same share to that sum, whenever it was released, because the average wind and eddies are the same all day. For a release that lasts a time $t_\text{rel}$, with $C_\text{plume}$ the steady plume’s concentration at that place and $t$ now the time on your watch

<a id="theory-7.3.3-eq2"></a>
[Equation 7.3.3.2](#theory-7.3.3-eq2) · Average exposure at any one place, added up over clock time

$$
\int C\,dt=C_\text{plume}\,t_\text{rel}.
$$

<a id="theory-7.3.3-p9"></a>
At 1 km one minute gives 5400 µg s m⁻³, and at 10 km it gives 402. Both are exactly 60 s of the steady plume. The peak tells you how high the average level climbs. The exposure tells you how much smoke you breathe in at a steady rate of breathing.

<a id="theory-7.3.3-p32"></a>
Now burn the same 600 g in 10 s. At 1 km the peak rises from 86 to 140 µg m⁻³, but the exposure is still 5400. For equal grams only the peak depends on the haste. Both numbers are averages. Real puffs come at slightly different moments, so their own peaks are higher on average, and one real burst can give you more than the average exposure, less, or none.

<details class="theory-proof">
<summary>Show full derivation · Plume, images, short releases and exposure</summary>

<a id="theory-7.3.3-p20"></a>
Add the puffs of [Equation 7.3.2.2](#theory-7.3.2-eq2). A puff released a time $t$ ago has $M=q\,dt$. Suppose the width changes little while one puff passes. For that $\sigma$ must be small beside the distance over which the plume itself changes. Hold $\sigma$ at its value when the centre passes and only the first bell depends on time. Its integral over all ages is $\sqrt{2\pi}\,\sigma/U$, which removes one $\sigma$ and leaves $1/U$. Letting the puffs grow as they pass changes the ground value by 2.4% at 250 m and by less than 1% from 500 m on. At 100 m, where the plume only just begins to reach down, it is about nine times larger, but still almost nothing.

<a id="theory-7.3.3-p21"></a>
A ground that returns everything acts like a second chimney at $-H$, and a lid at $h$ adds more of them at $2nh\pm H$ for every whole number $n$ [[3]](#isc "EPA ISC3 (1995) · pp. 1-32 to 1-33, Eqs. 1-50 and 1-51 · Repeated reflections between ground and lid, and the fully mixed limit."). With widths $\sigma_y$ across and $\sigma_z$ up

<a id="theory-7.3.3-eq3" tabindex="-1"></a>
[Equation 7.3.3.3](#theory-7.3.3-eq3) · Plume between ground and lid

$$
C=\frac{q}{2\pi U\sigma_y\sigma_z}\,e^{-y^2/2\sigma_y^2}
\sum_{n=-\infty}^{\infty}\left[e^{-(z-H+2nh)^2/2\sigma_z^2}+e^{-(z+H+2nh)^2/2\sigma_z^2}\right].
$$

<a id="theory-7.3.3-p22"></a>
Keep $n=0$, set $y=z=0$ and $\sigma_y=\sigma_z$, and [Equation 7.3.3.1](#theory-7.3.3-eq1) returns. Multiply by $U$ and integrate across the wind and from ground to lid. Here $\operatorname{erf}$ is the error function, and $\operatorname{erf}(a/\sqrt2)$ is the share of a bell within $a$ widths of its middle. The images cover the whole vertical line once, so the result is $q$ at every distance. Drop the images and the share $\tfrac12[1-\operatorname{erf}(H/\sqrt2\sigma_z)]$ lies below ground. Once $\sigma_z$ is much larger than $h$, the sum becomes $\sqrt{2\pi}\,\sigma_z/h$, and $C=q/(\sqrt{2\pi}\,\sigma_yUh)$ is the same at every height.

<a id="theory-7.3.3-p23"></a>
Where is the highest value at the ground? [Equation 7.3.3.1](#theory-7.3.3-eq1) is largest where $\sigma=H/\sqrt2=35.4$ m, and there it equals $2q/(\pi e\,UH^2)$ with $e=2.718$. That gives 187 µg m⁻³ at 401 m.

<a id="theory-7.3.3-p24"></a>
Now stop the release after $t_\text{rel}$. Only part of the first bell is covered. The peak comes when the middle of the ribbon is overhead.

<a id="theory-7.3.3-eq4" tabindex="-1"></a>
[Equation 7.3.3.4](#theory-7.3.3-eq4) · Peak of a short release

$$
\frac{C_\text{peak}}{C_\text{plume}}=\operatorname{erf}\!\left(\frac{U\,t_\text{rel}}{2\sqrt2\,\sigma}\right).
$$

<a id="theory-7.3.3-p25"></a>
We derived this and did not find it in the books cited here. For a ribbon four widths long the argument is $\sqrt2$ and the ratio 0.954. For a very short release it becomes $Ut_\text{rel}/(\sqrt{2\pi}\,\sigma)$, and the peak then depends on the grams and not on the release time. The table uses these formulas. The program below lets each puff grow as it passes, so its last digits differ a little.

| Ground, straight downwind | 500 m | 1 km | 2 km | 5 km | 10 km |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width $\sigma$, m | 42.9 | 75.3 | 123 | 212 | 308 |
| Steady plume, µg m⁻³ | 175 | 90.0 | 38.8 | 13.8 | 6.7 |
| One minute, peak, µg m⁻³ | 175 | 85.8 | 30.2 | 7.2 | 2.5 |
| Same 600 g in 10 s, peak, µg m⁻³ | 463 | 140 | 37.6 | 7.7 | 2.6 |
| Exposure from 600 g, µg s m⁻³ | 10,500 | 5400 | 2330 | 826 | 402 |

<a id="theory-7.3.3-p26"></a>
The exposure rule needs no formula for the width. Let one gram released at time zero give the concentration $C_1(t)$ at your place. In steady average conditions a gram released later gives the same curve, only shifted. The integral of a shifted curve is unchanged. So $M$ grams give $M\int C_1\,dt$ however they are spread in time, and a steady plume is $q\int C_1\,dt$. Divide one by the other. The smoke that crosses a square metre is the wind speed times the exposure, so a change of wind changes the two differently. The rule fails if the wind or the eddies change between the grams, if smoke reacts at a rate that depends on its own concentration, or if a faster fire gives off its heat faster and lifts the smoke higher.

<a id="theory-7.3.3-p29"></a>
Particula’s `puff_concentration` can check one puff. Give it the mass in kg and the diffusivity $\sigma^2/2t$, or 14.2 m² s⁻¹ at 200 s, once for each of the three directions. It returns the puff of the program below at that age, in kg m⁻³. It has no lid, and the two begin to differ after about 1500 s.

</details>

<a id="theory-7.3.3-p10"></a>
Now a changed case. The wind drops to 2.5 m s⁻¹ and the eddies stay as they were. Each metre of plume now holds twice as much smoke. Does the ground get double? The smoke has also had twice as long to spread. At 1 km the steady value *falls*, from 90 to 78. At 250 m it about triples, because much more of the plume now reaches the ground there. The highest value anywhere does double, to 375, and it moves in from 400 to 200 m. The one-minute burst falls behind sooner, from little more than 200 m, because its ribbon is half as long and the smoke has longer to spread.

```python
import numpy as np

H, lid = 50.0, 500.0  # heights of the source and the lid, m
rate, burn = 10.0, 60.0  # smoke, g/s, and how long it burns, s
wind, speed, memory = 5.0, 0.5, 100.0  # m/s, m/s, s
step = 0.1  # s between puffs


def puffs(x):  # what puffs of every age add at the ground, µg/m³
    age = np.arange(step / 2, 3 * x / wind + burn, step)
    s = age / memory
    width = speed * memory * np.sqrt(2 * (s - 1 + np.exp(-s)))
    images = H + 2 * lid * np.arange(-9, 10)[:, None]
    up = 2 * np.exp(-((images / width) ** 2) / 2).sum(axis=0)
    along = np.exp(-(((x - wind * age) / width) ** 2) / 2)
    return 1e6 * rate * step * along * up / ((2 * np.pi) ** 1.5 * width**3)


print("distance   burst peak   steady plume")
for x in (500, 1000, 2000, 5000, 10000):
    total = np.r_[0, np.cumsum(puffs(x))]
    n = round(burn / step)  # puffs in the air from a short burn
    peak = (total[n:] - total[:-n]).max()
    print(f"{x:6d} m {peak:8.1f} {total[-1]:14.1f}   µg/m³")
```

```text
distance   burst peak   steady plume
   500 m    174.0          174.2   µg/m³
  1000 m     85.7           89.8   µg/m³
  2000 m     30.3           38.8   µg/m³
  5000 m      7.2           13.8   µg/m³
 10000 m      2.5            6.7   µg/m³
```

<a id="theory-7.3.3-p11"></a>
The program adds puffs, one every tenth of a second. Its steady values sit just below the formula’s, because each puff grows as it passes. Change `burn` to 600 and the two columns agree at every distance. Set it back, halve `wind` and put 200 and 250 in the list of distances, and you have the slower day. For 600 g in 10 s, set `rate` to 60 and `burn` to 10.

<a id="theory-7.3.3-p16"></a>
Particula has a ready-made puff and a ready-made steady plume, `puff_concentration` and `gaussian_plume` in `particula.coupling.dispersion`. The plume takes its widths from a table for open country, so it will not return the numbers here. The puff takes a constant diffusivity and always includes the ground, but no lid. You choose the diffusivity yourself, or the stability class, a letter from A to F for how strongly the air is stirred. Neither function works it out from the weather.

### Does a real plume behave?

<a id="theory-7.3.3-p12"></a>
In the summer of 1956 a crew in Nebraska let sulfur dioxide out 46 cm above mown prairie, ten minutes at a time, and caught it on five half rings of samplers 50 to 800 m downwind [[4]](#prairie "Barad (1958) · Vol. I, pp. 5, 8, 57 and 61 · Project Prairie Grass, near O’Neill, Nebraska. Ten-minute releases of sulfur dioxide, all but six of them from 0.46 m, sampled at 1.5 m on five semicircles."). Ten minutes of wind drew out a ribbon 4 km long, which makes this a test of the plume and not of the short puff.

<a id="theory-7.3.3-p13"></a>
We wrote the predictions, and the rule for choosing a release, before we opened any concentration. The rule asked for daytime, complete wind data and both edges of the plume caught on all five rings. One release passed, number 11. The predicted width kept our memory time of 100 s and took its eddy speed, 0.88 m s⁻¹, from the swing in wind direction during the ten minutes, a standard deviation of 7.2 degrees. The spread in height is a separate width here. We predicted it from the wind and temperature on a mast.

<a id="theory-7.3.3-p14"></a>
The predicted width failed. We had asked for 20%, and it was 22% too wide at 50 m and 81% too wide at 800 m. The gas met a faster wind higher up, but putting that wind in does not rescue the width. The peak straight downwind came out 18 to 44% too low. The totals along each ring did better. With the wind at 2 m, the formula was within 14% on all five. Some of that is luck, because the faster wind leaves the totals as much as 29% short. And nobody measured what passed overhead in this release.

<a id="theory-7.3.3-p17"></a>
Why was the real plume narrower? It may be chance, because the formula is an average over many releases and this was one. A shorter memory would also do it, though the five rings ask for anything from 5 to 14 s. The swing measured at one vane may not be the swing that the gas felt. And the ground was already warming the air that morning, which our eddies leave out. These data do not say which.

<a id="theory-7.3.3-p15"></a>
Was number 11 unusual? Our rule favoured shallow plumes, because the samplers could not read the faint edges of a deep one. So we loosened that one demand, knowing the first result, and eleven more releases came in. The middle value of the eleven was within 5% at 50 and 100 m and 26% too wide at 800 m. Nine of them met our 20% mark on both near rings, and only two met it on every ring. So the straight-line spread close in often holds. Farther out, the memory time has to be measured and not guessed.

<details class="theory-proof">
<summary>Show full derivation · Inputs for release 11</summary>

<a id="theory-7.3.3-p27"></a>
The rule took the lowest-numbered release that met every demand. The release rate was 95.9 g s⁻¹. The wind at 2 m was 7.0 m s⁻¹, and that is the $U$ of the predictions. Water evaporated from the liquid in the samplers and made the readings 4 to 5% too high, so we multiplied them by the factors printed in the report, 0.95 to 0.96. The width across the wind is [Equation 7.3.2.1](#theory-7.3.2-eq1) with $v_\text{rms}$ equal to the wind times the swing in direction, 0.126 radians, which gives 0.88 m s⁻¹. For the vertical width we fitted the friction velocity and the Obukhov length to the mast’s wind and temperature, let the gas diffuse upward with the mixing rate they imply, and took the bell with the same average height. The Obukhov length came out at −86 m. The minus sign means that the ground was heating the air, but within a few tens of metres of the ground the wind still did most of the stirring. We stopped the upward mixing at 193 m, the mixing height worked out from that morning’s balloon, a step our written rule had left out. It changes only the totals and peaks at 800 m. Added across the wind, [Equation 7.3.3.3](#theory-7.3.3-eq3) without a lid becomes

<a id="theory-7.3.3-eq5" tabindex="-1"></a>
[Equation 7.3.3.5](#theory-7.3.3-eq5) · Gas added up along a ring

$$
\int C\,dy=\frac{q}{\sqrt{2\pi}\,U\sigma_z}\left[e^{-(z-H)^2/2\sigma_z^2}+e^{-(z+H)^2/2\sigma_z^2}\right].
$$

| Release 11, at 1.5 m | 50 m | 100 m | 200 m | 400 m | 800 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width measured, m | 5.1 | 8.8 | 15.2 | 27.6 | 46.8 |
| Width predicted, m | 6.2 | 12.3 | 24.0 | 45.9 | 84.6 |
| Height spread $\sigma_z$ predicted from the mast, m | 2.8 | 5.2 | 10.5 | 23.3 | 52.8 |
| Total along the ring measured, g m⁻² | 3.56 | 2.06 | 1.14 | 0.489 | 0.181 |
| Total predicted, g m⁻² | 3.37 | 2.01 | 1.03 | 0.466 | 0.206 |
| Highest value measured, mg m⁻³ | 262 | 85.7 | 28.0 | 7.2 | 1.63 |
| Value straight downwind predicted, mg m⁻³ | 216 | 65.3 | 17.0 | 4.0 | 0.97 |

<a id="theory-7.3.3-p28"></a>
Divide a predicted total by $\sqrt{2\pi}\,\sigma_y$ to get the value straight downwind. We had set pass marks in advance. The width had to be within 20% on every ring, and it failed on all five. Straight-line spread had to be within 20% at 50 and 100 m, and it failed both. The totals and peaks had to be within a factor of two, and they passed. We had also predicted the totals straight from the diffusion sum, with a wind that grows with height. That came out 47% too high at 800 m.

<a id="theory-7.3.3-p30"></a>
The wind at 2 m is slower than the wind the gas met higher up. With the faster wind the totals come out up to 29% too low. What the width does depends on the eddies. If they swing that wind by the same angle, they are faster too, and the width at 800 m is almost 90% too wide. If they keep the speed found at 2 m, it is 48% too wide, but at 50 m the error grows from 22 to 34%. Looking back, a memory of 10 s would have come within 16% on every ring.

<a id="theory-7.3.3-p31"></a>
The demand we loosened was on the edges of the plume. They had to fall below 2% of the ring’s peak, and later below 10%. Four of the later releases had enough samplers on masts to estimate the flow of gas through a plane 100 m downwind. It came to between 85% and 108% of what was released. The report saw no sign of a large loss to the grass. Its concentrations are good to about 10%, too coarse to show a small one [[4]](#prairie "Barad (1958) · Vol. I, p. 77 · No evidence of any significant loss of gas, and an absolute accuracy of about 10%.").

</details>

<a id="theory-7.3.4"></a>
## 7.3.4 Buoyant plume rise and asymmetric convective dispersion

<a id="theory-7.3.4-p1"></a>
Let the chimney also give off 1 MW of heat. The warm smoke rises and mixes with cool air as it goes. In neutral air, which neither pushes a lifted parcel on nor pulls it back, it is 14 m above the chimney top at 100 m downwind. By about 190 m the air’s own eddies have taken over the mixing, and the formula ends the rise near 22 m [[3]](#isc "EPA ISC3 (1995) · pp. 1-7 to 1-10, Eqs. 1-12, 1-14, 1-19, 1-20 and 1-22 · Rise with distance, where it ends in neutral air, and the final rise in stable air."). Treat the rise as extra chimney height and put $H=72$ m in [Equation 7.3.3.1](#theory-7.3.3-eq1). The smoke at the ground 500 m away falls by half, from 175 to 85 µg m⁻³. At 10 km it falls by 1%. Height helps the near neighbours and does little for the far ones.

<details class="theory-proof">
<summary>Show full derivation · How far the heat lifts the smoke</summary>

<a id="theory-7.3.4-p2"></a>
What lifts the smoke is its heat. The *buoyancy flux* $F_\text{b}$ in m⁴ s⁻³ measures it. This is not the heat flux $F$ of §7.2. With gravity $g$, the heat output $Q_\text{heat}$, the air’s density $\rho$, its heat capacity $c_\text{dry}$ and its potential temperature $\theta$ [[5]](#briggs "Briggs (1969) · p. 28, Eq. 4.20 · Buoyancy flux from the heat output of the source.")

<a id="theory-7.3.4-eq1" tabindex="-1"></a>
[Equation 7.3.4.1](#theory-7.3.4-eq1) · Buoyancy flux and rise

$$
F_\text{b}=\frac{g\,Q_\text{heat}}{\pi\,\rho\,c_\text{dry}\,\theta},\qquad
\Delta H=\frac{1.6\,F_\text{b}^{1/3}\,x^{2/3}}{U},\qquad
\Delta H_\text{stable}=2.6\left(\frac{F_\text{b}\,\theta}{U\,g\,\gamma}\right)^{1/3}.
$$

<a id="theory-7.3.4-p3"></a>
One megawatt gives $F_\text{b}=8.6$ m⁴ s⁻³ with $\rho=1.2$ kg m⁻³, $c_\text{dry}=1005$ J kg⁻¹ K⁻¹, $\theta=300$ K and $g=9.81$ m s⁻². The second formula applies until $x=49F_\text{b}^{5/8}$, or 188 m, where $F_\text{b}$ is below 55. The third is for stable air, where $\theta$ rises with height at the rate $\gamma$. With 5 K km⁻¹ the smoke stops 57 m above the chimney, some 800 m downwind. The number 1.6 was fitted to observed plumes [[5]](#briggs "Briggs (1969) · p. 57, Eq. 4.32′ · Constants chosen for the best fit to the surveyed data."). The number in front of the stable rise differs between books, 2.4 in one [[1]](#sp "Seinfeld & Pandis (2016) · Table 18.4, p. 799 · Stable rise with the coefficient 2.4.") and 2.9 in another [[5]](#briggs "Briggs (1969) · p. 58, Eq. 5.7 · Stable rise with the coefficient 2.9."), which moves the answer from 53 to 64 m. The formulas need a wind to bend the plume over.

</details>

<a id="theory-7.3.4-p4"></a>
Now let the eddies be lopsided. In a layer heated from below, warm air rises in narrow, fast currents, and the rest sinks slowly over a wider area [[2]](#stull "Stull (2017) · §19.7, p. 735 · Strong thermals surrounded by broader and weaker sinking air."). As much air goes up as comes down. A steady stream of smoke can loop up and down as it passes through these currents [[6]](#wh "Wallace & Hobbs (2006) · p. 380 · Strong vertical motions in unstable air can make a plume loop."). Let cool smoke out halfway up such a layer, 500 m deep. Does it stay at that height, on average?

<a id="theory-7.3.4-p5"></a>
At first it does, and that is misleading. Picture, say, 60% of the area sinking at 0.4 m s⁻¹ and 40% rising at 0.6. Let these currents last much longer than our 100 s memory, so that each speck stays in its own. The two flows cancel, and the average height of the smoke holds still until the rising part meets the lid. Then it falls. Six grams in every ten started *down*. From 250 m they reach the ground after about ten minutes, some 3 km downwind in our 5 m s⁻¹ wind. A bell curve cannot show this, because a bell is the same above and below its middle.

<a id="theory-7.3.4-p6"></a>
An approximate formula for such layers differs from our picture at the start. It has the average height sink towards the ground at once, then rise to a little above half the depth and settle at half when the smoke is mixed [[2]](#stull "Stull (2017) · §19.7, p. 736, Eq. 19.32 and Fig. 19.7 · Approximate path of the centreline from an elevated source, for smoke with no lift of its own."). Hot smoke sinks much less, or not at all. So on a sunny afternoon do not trust the plume formula of this section [[2]](#stull "Stull (2017) · §19.6.2, p. 734 · The Gaussian plume equations do not work in statically unstable mixed layers."). The exposure rule still holds for smoke let go at one height, because it needs steady averages and not a bell. Burn the same fuel faster and the heat comes faster too. The smoke then rises higher, and each gram gives less at the ground nearby.

### Back downwind

<a id="theory-7.3.4-p7"></a>
Can you tell a puff from a plume by the time it reaches you? Not close in. While the ribbon is longer than about four widths, the average minute looks like a piece cut from the average day. Farther out, at the same rate, the minute peaks lower. With the same grams the shorter burst peaks higher, or as high. Either way, if the smoke rises to the same height, each gram gives the same average exposure at any one place.

<a id="theory-7.3.4-p8"></a>
The gas over the prairie is a warning. The release we chose in advance was narrower than predicted on every ring. In eleven others, let in afterwards by a looser rule, the middle prediction was within 5% out to 100 m and 26% too wide at 800 m. None of them tested a short burst or the exposure rule. The formulas are only as good as what you know of the eddies.

> Before you compare two plumes, ask how high the smoke went, how long it was released and how long it took to pass. Read the peak for how high the level climbs and the exposure for how much you would breathe in. Both are averages. One real puff can climb much higher, or miss you.

<a id="theory-7.3.4-p9"></a>
We held one steady wind from the chimney to your door. Over a day the wind turns and freshens, and air at two heights goes two ways. Where has the air in front of you been, and what weather did it meet on the way? [Section 7.4](air-mass-histories.md) takes up that question.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). P. 763. Pp. 765–767, Eqs. 18.7–18.8. P. 771, Eqs. 18.26–18.28. Pp. 778–783, Figs. 18.1–18.2 and Eqs. 18.65–18.81. Pp. 785–786, Eqs. 18.85 and 18.88. Pp. 795–796. P. 799, Table 18.4. Return to [the two views](#theory-7.3.1-p1), [the average](#theory-7.3.1-p5), [the width](#theory-7.3.2-p3), [velocity memory](#theory-7.3.2-p7), [one speck and one cloud](#theory-7.3.2-p9), [averaging time](#theory-7.3.2-p10), [the puff](#theory-7.3.2-p6), [the ground](#theory-7.3.3-p2) or [the stable rise](#theory-7.3.4-p3).

<a id="stull"></a>
[2] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. P. 731, Eq. 19.13. P. 734, Eqs. 19.20–19.21. Pp. 735–736, Eq. 19.32 and Fig. 19.7. Return to [the width](#theory-7.3.2-p3), [the ground](#theory-7.3.3-p2), [rising and sinking air](#theory-7.3.4-p4) or [the path of the average height](#theory-7.3.4-p6).

<a id="isc"></a>
[3] U.S. Environmental Protection Agency (1995). [*User’s Guide for the Industrial Source Complex (ISC3) Dispersion Models*, Volume II](https://gaftp.epa.gov/Air/aqmg/SCRAM/models/other/isc3/isc3v2.pdf). EPA-454/B-95-003b. We use its formulas, not its current regulatory standing. Pp. 1-7 to 1-10, Eqs. 1-12 to 1-22. Pp. 1-32 to 1-33, Eqs. 1-50 and 1-51. Return to [ground and lid](#theory-7.3.3-p21) or [plume rise](#theory-7.3.4-p1).

<a id="prairie"></a>
[4] Morton L. Barad, ed. (1958). *Project Prairie Grass, A Field Program in Diffusion*. Geophysical Research Papers No. 59, AFCRC-TR-58-235, [volume I](https://archive.org/details/DTIC_AD0152572) and [volume II](https://archive.org/details/DTIC_AD0152573). Air Force Cambridge Research Center, Bedford, Massachusetts. Vol. I, pp. 5, 8, 57–61 and 74–78, Table 5.4 on p. 200 and Table 6.1 on p. 210. Vol. II, Table 8.1. The wind at the source and its swing in direction are from Table 6.1. Concentrations, evaporation factors and the mast’s wind and temperature were downloaded from [www.harmo.org/jsirwin](https://www.harmo.org/jsirwin/PrairieGrassDiscussion.html), where John S. Irwin digitised them, on 23 December 2026. We corrected for evaporation, integrated along the rings and compared with our own predictions. Return to [the releases](#theory-7.3.3-p12) or [the loss to the grass](#theory-7.3.3-p31).

<a id="briggs"></a>
[5] Gary A. Briggs (1969). [*Plume Rise*](https://doi.org/10.2172/4743102). U.S. Atomic Energy Commission, TID-25075. P. 28, Eq. 4.20. Pp. 57–58, Eqs. 4.32′ and 5.7. Return to [the buoyancy flux](#theory-7.3.4-p2) or [the stable rise](#theory-7.3.4-p3).

<a id="wh"></a>
[6] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). P. 380. Return to [the shape of the plume](#theory-7.3.4-p4).
