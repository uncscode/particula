---
theorySection: true
theorySymbols:
  τ: local-push@theory-12.2.1-p5
  M: local-landing-sand@theory-12.2.1-p5
  Q: local-sand-flux@theory-12.2.1-p7
  l: local-hop-length@theory-12.2.1-p7
  u: local-speed-gain@theory-12.2.1-p5
  α: local-dust-share@theory-12.2.1-p9
  m: local-grain-mass@theory-12.2.1-p18
  V: local-impact-speed@theory-12.2.1-p18
  ε: local-dust-per-energy@theory-12.2.1-p18
  F: local-dust-release@theory-12.2.2-p1
  X: local-field-length@theory-12.2.2-p3
  N: local-net-flux@theory-12.2.2-p9
  c: local-dust-concentration@theory-12.2.2-p9
  v: local-deposition-velocity@theory-12.2.2-p9
  x: local-distance@theory-12.2.2-p13
  U: local-layer-wind@theory-12.2.2-p13
  h: local-layer-depth@theory-12.2.2-p13
  L: local-fall-back-length@theory-12.2.2-p13
description: Follow one landing grain of sand to see how much fine dust it frees, and why the same drifting sand raises a thin haze over one field and a thick one over the next.
---

# 12.2 Saltation and fine dust emission

<a id="theory-12.2"></a>
<a id="theory-12.2-fig1"></a>
![Two scenes, one above the other. In both, the same wind arrow points right, and the same six grains of sand hop along the ground in the same four arcs. Above, the ground is a hard, cracked crust, and a few specks of dust drift over it. Below, the ground is crumbly soil with clumps. A clump breaks where a grain lands, and a haze just as deep but with ten times as many specks rises downwind.](../../images/dust-emission/toc.svg)

<a id="theory-12.2-p1"></a>
A grain of sand a fifth of a millimetre wide rides the wind for about a hand’s width and lands. How much dust does that one landing set free? On average, less than a single speck 5 µm wide. Yet about ten million such grains land on each square metre every second, and a haze rises. Over the field next door the same sand drifts past in the same wind, and the haze is ten times thinner. Why?

## Knowledge graph

<a id="theory-12.2-fig2"></a>
<img src="../../images/dust-emission/graph.svg" width="440" alt="A map around one question: how much dust does a landing free? In the centre a grain of sand comes down on the ground and a few specks fly up. The grain weighs as much as 68,000 specks of 5 micrometres. Two columns compare two grounds. As 1 kilogram of sand moves 1 metre it frees 10 milligrams of dust from a hard crust and 100 from looser soil. On average one landing frees 0.07 of a speck from the crust and 0.7 of a speck from the looser soil. Above the centre, a wind of 9 metres a second pushes on the ground with 0.159 pascal. Of that, 0.100 keeps the sand going and the 0.059 left over speeds up grains. The sand hops about 0.1 metre at a time. Each second 10.5 grams pass over each metre of width and 10 million grains land on each square metre. The sand falls and hits. Below the centre on the left, ten million hits a second add up. In the gusty hour the sand moves for 30 minutes, and 0.19 grams of dust rise from each square metre of crust and 1.9 grams from looser soil. On the right is the ground. Its crust and clumps set the share. Dust that hits can free is 15 grams on each square metre of looser soil and 0.15 on clean sand, and an empty store ends the release. At the bottom left the dust has added up along a field 100 metres long. Over its far edge, for each metre of width in the gusty hour, go 18.9 kilograms of sand and 0.019 kilograms of dust from the crust or 0.19 from the looser soil. If none falls back, dust equals sand after 10 kilometres of looser soil. At the bottom right some dust falls back, and the coarse part returns first. In a wind of 10 metres a second coarse dust is 50 percent of the release less the return at the upwind edge, 38 percent after 1 kilometre and 27 percent after 2." />

<a id="theory-12.2-p2"></a>
Start at the centre, where a grain lands. The wind drives the sand, the sand hits the ground, and the ground sets how much dust each hit frees. That last step is where two fields differ.

<a id="theory-12.2-p3"></a>
§12.2.1 follows one grain and asks what it frees. §12.2.2 adds up the landings over a whole field, and then takes away the dust that falls back. All numbers on the map belong to a case we made up. Its wind and its sand are those of the gusty hour in [§12.1](wind-erosion.md#theory-12.1.1-p16): a minute at 9 m s⁻¹, when the sand moves, then a minute at 7, when it rests, and so on for an hour. Both fields get this sand hour after hour, unlike the crusted field of §12.1, which ran out. Only the box “Falls back” has another wind, a steady 10 m s⁻¹.

<a id="theory-12.2.1"></a>
## 12.2.1 Impact and fragmentation

### Fine dust needs a messenger

<a id="theory-12.2.1-p1"></a>
A speck of dust 5 µm wide weighs far less than a grain of sand, so you might expect the wind to take it first. Mostly it does not. Small things stick. The force that holds two touching grains together is expected to grow in proportion to their width [[1]](#kok "Kok et al. (2012) · §2.1.1.2, p. 12 of the preprint · The interparticle force on touching grains scales with particle diameter. Rough natural grains are poorly understood."), while their weight grows with its cube. Go from sand of 100 µm down to dust of 5 µm, and the sticking force becomes 400 times stronger compared with the weight.

<a id="theory-12.2.1-p2"></a>
So fine dust seldom lies loose. It coats sand grains or sits in clumps, and wind that easily moves sand lifts only the small share that is barely held [[1]](#kok "Kok et al. (2012) · §4.1, p. 64 of the preprint · Dust below 20 µm occurs mostly as coatings on sand or in aggregates of about 20 to 300 µm. Direct lifting needs much stronger wind, except for a small weakly bound fraction, and is a much less important source than impacts.").

<a id="theory-12.2.1-p3"></a>
What the wind cannot lift, it can hit. It picks up sand, speeds it up and drops it. The falling grain breaks a clump or knocks dust off other grains. A clump can also hop by itself and break when it lands [[1]](#kok "Kok et al. (2012) · Fig. 4.1, p. 65 of the preprint · Three ways to release dust: direct lifting, impacts of hopping grains on soil aggregates, and the breaking of hopping aggregates."). This is *sandblasting*. The hopping of the sand is called *saltation*.

### One landing frees less than a speck

<a id="theory-12.2.1-p4"></a>
How many grains land? The wind tells us, because each hop costs it something. Take the 9 m s⁻¹ minutes of our gusty hour. The wind pushes with 0.159 Pa on every square metre, and the sand needs 0.100 Pa to keep going. Below that push, the *stop*, it comes to rest. The 0.059 Pa left over goes into speeding up grains.

<a id="theory-12.2.1-p5"></a>
Suppose a grain lands at 1 m s⁻¹ and bounces off at half that speed. It comes in almost flat, with 0.98 m s⁻¹ along the wind, and leaves more steeply, with only 0.41. In the air it must gain the difference, $\Delta u=0.57$ m s⁻¹ [along the wind](#theory-12.2.1-p15). On each square metre, a push of one pascal can speed up one kilogram of sand by one metre per second, every second. So the mass $M$ of sand that lands on each square metre in a second is the push $\tau$ above the stop divided by that gain [[1]](#kok "Kok et al. (2012) · §4.1.2, p. 68, Eqs. 4.8 and 4.9 of the preprint · The number of impacts from the momentum balance of the hopping sand."),

<a id="theory-12.2.1-eq1"></a>
[Equation 12.2.1.1](#theory-12.2.1-eq1)

$$
M=\frac{\tau-\tau_\text{stop}}{\Delta u}=\frac{0.0586}{0.57}\approx0.10\ \text{kg m}^{-2}\,\text{s}^{-1}.
$$

<a id="theory-12.2.1-p6"></a>
That is a tenth of a kilogram on each square metre, every second. One grain 0.2 mm wide weighs 1.1 × 10⁻⁸ kg. So about ten million grains land there each second.

<a id="theory-12.2.1-p7"></a>
How far does a grain fly between them? In these minutes the *sand flux* $Q$ is [10.5 g](wind-erosion.md#theory-12.1.1-p15) each second across a line one metre wide. If grains fly a distance $\ell$, a line catches all those that took off within $\ell$ upwind of it, so $Q=M\ell$. Dividing gives a hop of 0.10 m. Measured mean hops in a wind tunnel and on a beach are somewhat shorter, 6 to 8 cm [[2]](#pahtz "Pähtz & Tholen (2021) · pp. 3 and 6 and Fig. 1a of the preprint · Mean hop lengths of 60 and 75 mm in the wind tunnel of Ho and others, and about 74 mm from the beach data of Namikas, read from the figure. Not checked in the original papers."). With other plausible speeds ours runs [from 8 to 15 cm](#theory-12.2.1-p16). We use a round 0.1 m.

<a id="theory-12.2.1-p8"></a>
Now the dust. We cannot work out from first principles how much of it one hit frees, so it has to be measured. A handy way to state it is per kilogram of sand and per metre travelled, because sand that goes twice as far lands twice as often.

<a id="theory-12.2.1-p9"></a>
Say that each kilogram of sand frees 100 mg of dust for every metre it moves along. As a pure ratio of masses that is $\alpha=10^{-4}$ per metre, the *sandblasting efficiency*. We simply call it the *share* [[1]](#kok "Kok et al. (2012) · §4.1.2, p. 69, Eq. 4.14 of the preprint · The vertical dust flux as the sandblasting efficiency times the horizontal sand flux, with values of the order of 0.00001 to 0.01 per metre."). It is no efficiency in per cent. It has a unit, m⁻¹, and it means nothing until you say how far the sand went.

<a id="theory-12.2.1-p10"></a>
Over one hop of 0.1 m a grain therefore frees $10^{-4}\times0.1=10^{-5}$ of its own mass. The grain is 40 times as wide as a speck of 5 µm and a little denser, 2650 against 2500 kg m⁻³, so it weighs as much as 68,000 of them. A hundred-thousandth of that is 0.7 of a speck.

<a id="theory-12.2.1-p11"></a>
This is an average, and no one sees two thirds of a speck. A [fragment yield](breakup-fragments.md#theory-5.5.1-p6) counts pieces per breakup. Here we average over all landings. Most landings may free nothing, while a few break a clump and free many. The flux alone cannot tell these cases apart. It does tell us that a haze takes a very great number of landings. The count also depends on the size of the speck. The same mass would make about eleven specks of 2 µm, or a hundredth of one of 20 µm.

### The ground sets the share

<a id="theory-12.2.1-p12"></a>
Is the share the same everywhere? A wind tunnel put this question well. Soil and sand from the dry bed of Owens Lake, California, were laid in a long trough. The same sand was blown over itself, and then over a loamy sand that lay downwind of it, a sand with some silt and clay in it [[3]](#roney "Roney & White (2006) · pp. 7682–7683, Tables 13 and 14 · Dust below 10 µm and sand flux for the North Sand blown over itself and over a loamy sand. The ratios are recomputed here from the printed fluxes.").

| The same sand, blown over | [Friction velocity](wind-erosion.md#theory-12.1.1-p4) 0.53 m s⁻¹ | 0.85 to 1.00 m s⁻¹ |
| --- | ---: | ---: |
| a bed of itself | 50 to 90 | 90 to 200 |
| a loamy sand | 440 | 1000 |

Milligrams of dust below 10 µm for each kilogram of sand and each metre travelled. The friction velocity is the push of the wind written as a speed. Our wind of 9 m s⁻¹ has 0.36 m s⁻¹, so the tunnel blew harder. The loamy bed had one run at each speed, the faster at 0.90 m s⁻¹. The dust monitors may have read low, which moves all these values but not the contrast.

<a id="theory-12.2.1-p13"></a>
The wind and the sand blown in were alike, and the loamy bed gave 5 to 11 times more dust. The hammer was nearly the same, though the loamy bed could add grains of its own. The ground was not. What makes the difference is thought to be how much dust the soil holds, how tightly it is bound into clumps, and whether a crust covers it. No formula yet predicts the share from these [[1]](#kok "Kok et al. (2012) · §4.1.2.1, p. 70 of the preprint · The dependence of the dust flux on clay content, aggregate strength, aggregate sizes and crusts is poorly understood.").

<a id="theory-12.2.1-p14"></a>
So we give our two fields different ground. On the first, hard crust, each kilogram of sand frees 10 mg of dust per metre. On the second, looser soil, it frees 100 mg. We send the same sand over both, hour after hour, let both free the same mix of sizes, and keep each share fixed. The fields are equally long. Then only the ground differs, and ten times the dust makes the haze ten times as thick.

<a id="theory-12.2.1-p20"></a>
Real fields are less tidy. Loose loamy soils can free 1000 mg, as in that tunnel. A gram of fine dust blocks more light than a gram of coarse, because its many small specks cover more area. Specks of 2 µm block about ten times as much light per gram as specks of 20 µm. So size alone could make a tenfold difference in haze from the same mass of dust. A crust can also thin the sand itself. In the same wind, [a crust with few loose grains](wind-erosion.md#theory-12.1.2-p14) passed about a fifth as much of it as loose ground. And the share can change with the wind. In that tunnel it rose with stronger wind. At a dry lake that we visit below, no clear change could be shown.

<details class="theory-proof">
<summary>Show full derivation · Landings, hops and dust per hit</summary>

<a id="theory-12.2.1-p15"></a>
Grains come down at a shallow angle, about 12° to the ground, and leave more steeply, at about 35°, with about half the speed [[1]](#kok "Kok et al. (2012) · Fig. 2.12, p. 28 of the preprint · Impact angle of about 12 degrees, launch angle of about 35 degrees and a rebound speed of about half the impact speed."). For an impact at $V$ the gain along the wind is

<a id="theory-12.2.1-eq2" tabindex="-1"></a>
[Equation 12.2.1.2](#theory-12.2.1-eq2) · Speed gained in one hop

$$
\Delta u=V\left(\cos12^\circ-\tfrac12\cos35^\circ\right)=0.569\,V.
$$

<a id="theory-12.2.1-p16"></a>
We chose $V=1$ m s⁻¹, which is typical of hopping sand [[1]](#kok "Kok et al. (2012) · §2.3.1, p. 26 of the preprint · Impact speeds typical of saltation are about 1 m/s for loose sand on Earth."). Speeds from 0.8 to 1.5 m s⁻¹ give 12 to 6 million landings and hops of 0.08 to 0.15 m. The hop is not a second test of the landings. The [flux rule of §12.1](wind-erosion.md#theory-12.1.1-eq3) fixes the ratio of the two, $\ell/\Delta u=6.1\times0.289/9.81=0.18$ s, so one speed settles both. Work it out from the time in the air instead. A grain that leaves at half these speeds, at 35°, and gains $\Delta u$ evenly on the way flies only 0.03 to 0.09 m. The rule comes from coarser sand and counts every layer of it, which may be why it gives more. The dust from a square metre does not depend on this choice of speed. Only the dust per landing does.

<a id="theory-12.2.1-p17"></a>
We also let the ground itself take exactly the stop push of 0.100 Pa. Under heavy drifting it takes somewhat less, and then more sand lands than we count.

<a id="theory-12.2.1-p18"></a>
When does the share stay fixed as the wind changes? Grains land at many speeds. For their usual spread the mean energy of a hit is about $mV^2$, with $V$ the mean speed, and not half of it [[1]](#kok "Kok et al. (2012) · §4.1.2, p. 68, Eq. 4.10 of the preprint · Mean impact energy for an exponential spread of impact speeds."). Let each joule free $\varepsilon$ kilograms of dust. Each grain of mass $m$ then frees $\varepsilon mV^2$ per hop, which is a share $\varepsilon V^2$ of its mass, and per metre

<a id="theory-12.2.1-eq3" tabindex="-1"></a>
[Equation 12.2.1.3](#theory-12.2.1-eq3) · What the share is made of

$$
\alpha=\frac{\varepsilon V^2}{\ell}.
$$

<a id="theory-12.2.1-p19"></a>
In loose sand the mean speed near the bed hardly changes with the wind. Stronger wind moves more grains and not faster ones [[1]](#kok "Kok et al. (2012) · §2.3.2.1 and Fig. 2.12, p. 28 of the preprint · The mean horizontal particle speed at the surface does not change with friction velocity in wind-tunnel data for sand of about 230 to 320 µm."). If the hop and $\varepsilon$ also stay the same, so does $\alpha$. None of this is certain. If the speed grew in step with the friction velocity and [the ratio above](#theory-12.2.1-p16) held, the share would rise by a third between 9 and 12 m s⁻¹. A crust that breaks only under the hardest hits could add more. Studies disagree on whether dust keeps pace with sand or outruns it [[1]](#kok "Kok et al. (2012) · §4.1.2, p. 70 of the preprint · Several studies find dust in proportion to sand, others find dust rising faster with wind. Unresolved.").

</details>

<a id="theory-12.2.2"></a>
## 12.2.2 Horizontal and vertical flux conventions

### Sand crosses a line, dust leaves an area

<a id="theory-12.2.2-p1"></a>
Look at one square metre of ground. In each second of the 9 m s⁻¹ minutes, 10.5 g of sand travel over its one metre of length. Each kilogram that travels a metre frees $\alpha$ kilograms of dust. The *release* $F$ from that square metre is therefore

<a id="theory-12.2.2-eq1"></a>
[Equation 12.2.2.1](#theory-12.2.2-eq1)

$$
F=\alpha\,Q.
$$

<a id="theory-12.2.2-p2"></a>
Sand and dust are counted in different ways here. The sand flux is horizontal, in kilograms per second for each metre of *width*. The dust flux is vertical, per second for each square metre of *ground*. The unit of $\alpha$, one per metre, turns the one into the other. The sand moves for 30 minutes of the gusty hour, so 18.9 kg of it cross each metre of width, on both fields. The crust gives up 0.19 g of dust from each square metre, and the looser soil 1.9 g.

<a id="theory-12.2.2-p3"></a>
How much is that next to the sand? It depends on how long the field is. Sand hops through. Once it is moving at its full rate, a long field passes no more of it over the far edge than a short one. Dust that stays in the air adds up along the way. A field of length $X$ sends a mass $\alpha QX$ of dust over its edge, so dust and sand compare as $\alpha X$.

| Field length | Sand over the far edge, kg | Dust, hard crust, kg | Dust, looser soil, kg |
| ---: | ---: | ---: | ---: |
| 100 m | 18.9 | 0.019 | 0.19 |
| 1 km | 18.9 | 0.19 | 1.9 |
| 10 km | 18.9 | 1.9 | 18.9 |

For each metre of width in the gusty hour, if no dust falls back and none runs out. To get the dust above each square metre, divide by the length of the cloud. That is the wind speed times the duration, plus the length of the field. If the wind carries the dust at 10 m s⁻¹, the 18.9 kg from 10 km of looser soil spread over 46 km. That is 0.41 g above each square metre on average.

<a id="theory-12.2.2-p4"></a>
On the looser soil the dust over the edge catches up with the sand after 10 km, which is $1/\alpha$, if none falls back. A town farther on gets only the dust, because the sand stays near the ground. How much it gets depends on the length of the field, so you cannot compare two dust storms by their sand alone.

### The ground can run out of dust

<a id="theory-12.2.2-p5"></a>
Every gram in the air has left the ground. Does a limit on [one substance left on a field](../agriculture/delayed-release.md#theory-17.3.2-p23) tell us how much dust can rise? Here we count all the dust the impacts can free. Suppose that the hits can reach the top millimetre of the looser soil, and one percent of it is dust that hits can free. That is 15 g on each square metre, enough for about eight gusty hours. Clean dune sand is different. With a hundredth of that dust, 0.15 g, and even with the small share of our crust, it is spent [within the first hour](#theory-12.2.2-p17). The sand still flies as thickly as before, and the air above it clears. Much sand need not mean much dust.

<a id="theory-12.2.2-p6"></a>
The [crusted field](wind-erosion.md#theory-12.1.2-p10) runs out of sand first. It has only 30 kg of loose sand for each metre of width. When that has blown away in the second hour, the hammer is gone. Most of the dust is still there, locked in the crust. If a tyre breaks the crust, both come loose.

### What rises also falls back

<a id="theory-12.2.2-p7"></a>
So far all the dust stayed in the air. Some of it returns within minutes, and coarse dust returns soonest. That changes what a town downwind gets, and also what an instrument reads.

<a id="theory-12.2.2-p9"></a>
Let $c$ be the dust in the air just above the ground, in mass per cubic metre. The ground takes back $v\,c$ from it each second on each square metre, where $v$ is the [deposition velocity](surface-contrasts.md#theory-7.5.2). It is the depth of air, in metres, that the ground clears of dust each second. What is left of the release is the *net flux*,

<a id="theory-12.2.2-eq2"></a>
[Equation 12.2.2.2](#theory-12.2.2-eq2)

$$
N=F-v\,c.
$$

<a id="theory-12.2.2-p10"></a>
Near the upwind edge the air is still clean and nothing falls back. Farther on the air carries more dust, so more returns, while the ground goes on giving the same. We work this out for a simple case. Half of the released mass is fine dust of about 2 µm and half is coarse dust of about 20 µm. A wind of 10 m s⁻¹ stirs both evenly through a layer 10 m deep.

<a id="theory-12.2.2-fig1"></a>
![Two charts. The left one shows 431 quarter-hours at a dry lake in Morocco, on scales that grow tenfold from mark to mark. Sand flux runs from 0.2 to 52 grams per meter of width each second. Net dust flux runs up to 1.9 milligrams per square meter each second. More sand comes with more dust, but at the same sand the dots scatter widely. Three slanting lines mark constant shares of 10, 36 and 100 milligrams of dust for each kilogram of sand and meter. The line for 36, the share of the whole month, runs through the middle of the cloud. Dots for winds from the west and from the east overlap. Ticks along the bottom mark 20 quarter-hours with net dust downward, most of them with little sand. The right chart shows a made-up field: the net flux as a percentage of the release, against distance from 0 to 5 kilometers. Fine dust stays near 100, at 95 after 5 kilometers. Coarse dust falls to 61 after 1 kilometer, 37 after 2 and 8 after 5.](../../images/dust-emission/charts.svg)

**Figure 12.2.2.1.** Left, quarter-hours at a dry lake in Morocco, with lines of constant dust per kilogram of sand and metre, in milligrams. The line at 36 is all the dust divided by all the sand. Right, our made-up field: the net flux of fine and coarse dust in per cent of the release. The ground releases the same everywhere, but more of the coarse dust falls back.

<a id="theory-12.2.2-p11"></a>
On the right, the fine dust hardly notices the ground. The net flux of the coarse dust shrinks to 61% after 1 km and to 37% after 2 km. The mix that rises from the ground is half coarse everywhere. In the net flux only 38% is coarse at 1 km and 27% at 2 km. The dust in the air changes less. By mass it is 44% coarse at 1 km and 39% at 2 km, because it still holds the dust from upwind. Nothing about the soil changed. The dust in the air got finer because [the coarse part went home first](#theory-12.2.2-p13). The distances belong to this simple layer with its lid at 10 m. Without the lid [much of the coarse dust returns sooner](#theory-12.2.2-p15), and the mix still gets finer.

<a id="theory-12.2.2-p12"></a>
This matters whenever a share comes from the field. Instruments stand a few metres up, so they read less than the release. For fine dust the reading is close to the net flux. For coarse dust it lies [between the two](#theory-12.2.2-p16), because coarse grains also sink through the air. At a dry lake in Morocco, a model of the return put it at up to about 80% of the release for dust above 10 µm on ordinary windy days, and at 30 to 45% near 5 µm [[4]](#morocco "González-Flórez et al. (2023) · p. 7197, and p. 7202 for the inlet · Estimated deposition as a share of emission in regular events, by size, from a deposition velocity tuned to observations below the threshold. Coarse dust lost in the inlet may be part of it."). A share measured up there is smaller than the one at the ground. Do not subtract the return from it a second time.

### One share fits a month, not a quarter of an hour

<a id="theory-12.2.2-p20"></a>
Is dust in the open really a fixed share of the sand? The team at that dry lake recorded both every quarter of an hour in September 2019. The lake bed has a hard, smooth crust and small dunes around it [[5]](#moroccodata "González-Flórez et al. (2023), data set · Quarter-hour sand flux, size-resolved net dust flux, wind and friction velocity at L’Bour, 4 to 30 September 2019. Our own selection, sums and intervals."). We took the 431 quarter-hours that have both values and a wind strong enough to move sand. We left out two dust storms driven by cold air flowing out of thunderstorms. The 431 are the marks on the left of the figure. Ticks along the bottom are the 20 in which more dust came down than went up.

<a id="theory-12.2.2-p21"></a>
All the dust up to 19 µm, divided by all the sand, gives 36 mg for each kilogram and metre, with a 95% interval from 29 to 44. To get it we drew whole days again at random and repeated the sums, and 95% of the results fell in that range. This compares the *net* flux with the sand, so the value at the ground was probably larger. It also counts coarser dust than the wind tunnel did, so do not compare the two closely.

<a id="theory-12.2.2-p32"></a>
Does the share change as the wind grows? The month does not settle it. We sorted the record by wind and compared the weakest third with the strongest. The sand grew 5 to 15 times, and the share [changed little](#theory-12.2.2-p23). For ten times the sand it changed by a factor of 0.89, with a 95% interval from 0.66 to 1.17. That is too wide to call the share fixed, by a limit we had set before we compared dust with sand. The team itself found that the share falls as the sand grows. That fall [may be real, or partly an effect of errors in the sand](#theory-12.2.2-p24).

<a id="theory-12.2.2-p22"></a>
One share can sum up this month, but it predicts a single quarter of an hour badly. With nearly the same sand, 1.5 to 2.5 g m⁻¹ s⁻¹, the middle nine-tenths of the quarter-hours still ran from about 9 to 96 mg, more than tenfold. That is as wide as the gap between our two fields, so one quarter-hour cannot tell you which kind of ground you stand on. From day to day the share differed more than fourfold. We looked at these spreads only after the main result. We also asked whether wind from the west brought more dust than wind from the east for the same sand. The record [cannot settle that](#theory-12.2.2-p25).

<details class="theory-proof">
<summary>Show full derivation · Fall-back along a field</summary>

<a id="theory-12.2.2-p13"></a>
Follow a strip of ground 1 m wide and $dx$ long, at a distance $x$ from the upwind edge. Each second it releases $F\,dx$ and takes back $v\,c\,dx$. The wind $U$ carries $Uhc$ through the layer of depth $h$ above it. In a steady state what leaves minus what enters, $Uh\,dc$, equals $N\,dx$. Because $F$ is the same everywhere, $dN=-v\,dc$. Together these say that in each metre $N$ loses the same small share of itself, $v/(Uh)$. The air is clean at the edge, where $N=F$, so

<a id="theory-12.2.2-eq3" tabindex="-1"></a>
[Equation 12.2.2.3](#theory-12.2.2-eq3) · Net flux at distance $x$

$$
N=F\,e^{-x/L},\qquad L=\frac{U\,h}{v}.
$$

<a id="theory-12.2.2-p14"></a>
We choose $U=10$ m s⁻¹ as the average wind over the layer, $h=10$ m, and deposition velocities of 0.001 m s⁻¹ for the fine dust and 0.05 m s⁻¹ for the coarse. That gives $L=100$ km and 2 km. After 1 km $e^{-0.01}=0.99$ and $e^{-0.5}=0.61$ are left, and the coarse share is $0.61/(0.61+0.99)=38\%$.

<a id="theory-12.2.2-p15"></a>
The shape depends on the lid at 10 m. If the dusty layer deepened in proportion to the distance, the concentration would stay the same and $N$ would not fall at all. A real layer deepens at first and more slowly later. We also solved a case with no lid, for the 9 m s⁻¹ wind of our gusty minutes, with a wind and a stirring that grow with height and dust that starts 5 cm above the ground. At the ground the net flux of the coarse dust is then down to 37% of the release after only 100 m, and to 22% after 1 km, because the dust starts out close to the ground. With a start at 1 or 20 cm it would be 14 or 33% after 1 km. At 3 m the coarse flux first rises, because the dust has not climbed that high yet, and falls slowly after about a kilometre. Its share of the net flux falls all the way, from 28% at 100 m to 19% at 1 km. That is the part to trust. Dust that arrives from upwind would add to the return.

<a id="theory-12.2.2-p16"></a>
What does an instrument read? A common method compares the dust at two heights and works out what stirring carries upward [[6]](#sow "Sow et al. (2009) · p. 3884, Eqs. 2a and 2b · Dust flux from the difference in concentration between two heights, the friction velocity and the stability of the air."). It misses the part that settles through the air at the speed $v_\text{s}$. The reading is $F-(v-v_\text{s})\,c$ [[4]](#morocco "González-Flórez et al. (2023) · p. 7184, Eq. 12 and Fig. 2 · Emitted flux as the diffusive flux plus the deposition velocity minus the settling velocity, times the concentration."). For fine dust that is almost $N$. For coarse dust it is clearly more. In our case, with settling at 0.03 m s⁻¹, it would be 84% of the release after 1 km, where $N$ is 61%.

</details>

<details class="theory-proof">
<summary>Show full derivation · How long the dust lasts</summary>

<a id="theory-12.2.2-p17"></a>
A millimetre of soil with a density of 1500 kg m⁻³, pores included, weighs 1.5 kg on each square metre. One percent is 15 g. If the hour frees $\alpha$ times the sand that passes, the store lasts

<a id="theory-12.2.2-eq4" tabindex="-1"></a>
[Equation 12.2.2.4](#theory-12.2.2-eq4) · Gusty hours until the dust is spent, with masses in kg

$$
\frac{0.015}{10^{-4}\times18.9}=7.9 .
$$

<a id="theory-12.2.2-p18"></a>
For the clean sand, 0.15 g at $\alpha=10^{-5}$ lasts for 24 minutes of wind at 9 m s⁻¹. Half of the minutes have it, so the store is empty 47 minutes into the hour. At $\alpha=10^{-4}$ it would last less than 5. The depth and both percentages are our choice. The one percent counts only dust that hits can free. A loam holds far more silt and clay than that, most of it bound. In reality the release would fade as the easy dust goes, and hits would also dig up more.

<a id="theory-12.2.2-p19"></a>
On the crusted field no more than 30 kg of sand ever cross a metre of width. At $\alpha=10^{-5}$ they free at most 0.3 g from a square metre at the far edge, and less upwind, where less sand has passed.

</details>

<details class="theory-proof">
<summary>Show full derivation · The quarter-hours in Morocco</summary>

<a id="theory-12.2.2-p23"></a>
We split the winds into a western and an eastern half, as the authors do, sorted each by the wind at 10 m and cut it into thirds. In the weakest and the strongest third we added up all dust and all sand and only then divided. The slope that sums up the change is

<a id="theory-12.2.2-eq5" tabindex="-1"></a>
[Equation 12.2.2.5](#theory-12.2.2-eq5) · Change of the share with the sand

$$
\frac{\sum\ln(\alpha_\text{strong}/\alpha_\text{weak})}{\sum\ln(Q_\text{strong}/Q_\text{weak})}=-0.05 ,
$$

with sums over the two halves. Zero means a fixed share. Drawing whole days again at random gives a 95% interval from −0.18 to 0.07. We had asked for it to lie within ±0.15, which is a factor of 0.71 to 1.41 for ten times the sand. Western winds alone give 0.11, from −0.18 to 0.39, and eastern winds alone −0.15, from −0.27 to −0.04, which is a fall. Checked afterwards, the two do not clearly differ from each other. We had also planned two fits to single quarter-hours, using only the 285 in which dust of every size went up. With the wind at 10 m as the guide to the sand, the slope was −0.17, from −0.32 to −0.09, which is a fall. With the friction velocity as the guide it was 0.10, from −0.04 to 0.23. So even the sign depends on the method.

<a id="theory-12.2.2-p24"></a>
The authors found a steeper fall, with a slope of −0.33, from single quarter-hours in which dust of every size went up [[4]](#morocco "González-Flórez et al. (2023) · p. 7188, Fig. 5d · Sandblasting efficiency against saltation flux, with a fitted exponent of −0.33 and a coefficient of determination of 0.32."). That slope lies outside our interval. We knew it before we wrote our rule. There are two traps in such a fit. The share has the sand in its denominator, so an error that makes the sand too large also makes the share too small. In records that we made up with a perfectly fixed share, errors in the sand alone gave slopes from −0.11 to −0.46. And leaving out every quarter-hour in which some size came down or was missing, 146 of our 431, lifts the share most in weak wind, by almost 30%. We kept them. How much of the scatter in the sand is error we do not know, so the published fall may be real, or partly this effect.

<a id="theory-12.2.2-p25"></a>
For the same sand, winds from the west brought 1.23 times the dust of winds from the east, with an interval from 0.86 to 1.71. Errors in the sand could hide a larger difference. Allowing for the worst case gives 1.9, from 1.3 to 2.7. Our rule asked the plain result and this worst case to agree, and they do not. Different winds also came mostly on different days, perhaps with other moisture and other sand. The dust is the net flux between 1.8 and 3.5 m, so it also holds dust from far upwind. Its mass depends on how the instrument’s light signal is turned into a diameter. The other common way lowers every share by about a fifth. The largest dust flux, 5.2 mg m⁻² s⁻¹, came with 128 g m⁻¹ s⁻¹ of sand, in a storm we left out.

</details>

### Try it

<a id="theory-12.2.2-p26"></a>
The program sends the gusty wind of §12.1 over three kinds of ground. For each you give the share, in milligrams of dust for each kilogram of sand and metre, and the dust that hits can free from each square metre. The looser soil and the clean sand hold the 15 and 0.15 g from above. For the crust we choose 1.5 g. No dust falls back, and the sand never runs out. Resting sand starts only when the push reaches [0.150 Pa](wind-erosion.md#theory-12.1.1-p7), at about 8.75 m s⁻¹, so with gusts of 8 every column is zero. The last two columns count the first hour only.

```python
import math

gust, lull = 9, 7   # m/s at 2 m, a minute of each in turn
length = 100        # field length along the wind, m
ground = {          # share in mg per kg of sand and metre, free dust in g/m2
    "hard crust": (10, 1.5),
    "looser soil": (100, 15),
    "clean sand": (10, 0.15),
}

def sand_flux(wind, moving):  # g per metre of width each second
    push = 1.2 * (0.4 * wind / math.log(2 / 0.0001)) ** 2
    if push >= 0.150 or (moving and push > 0.100):
        return 1000 * 6.1 * math.sqrt(0.100 / 1.2) / 9.81 * (push - 0.100)
    return 0

print("ground       dust g/m2, hour 1  hour 2   over the edge, g per m   % of sand")
for name, (share, left) in ground.items():
    flux, sand, dust = 0, [0, 0], [0, 0]
    for minute in range(120):
        flux = sand_flux(lull if minute % 2 else gust, flux > 0)
        freed = min(60 * flux * share * 1e-6, left)
        left -= freed
        sand[minute // 60] += 60 * flux
        dust[minute // 60] += freed
    edge = dust[0] * length
    print(f"{name:12} {dust[0]:17.2f} {dust[1]:7.2f} {edge:24.0f} {100 * edge / max(sand[0], 1):11.2f}")
```

```text
ground       dust g/m2, hour 1  hour 2   over the edge, g per m   % of sand
hard crust                0.19    0.19                       19        0.10
looser soil               1.89    1.89                      189        1.00
clean sand                0.15    0.00                       15        0.08
```

<a id="theory-12.2.2-p27"></a>
Make one change at a time, starting each time from the program above. Guess the result before you run it.

1. Change `(100, 15)` to `(1000, 15)`, a share like that of a loose loam.
2. Change `length = 100` to `length = 1000`.
3. Change `gust, lull = 9, 7` to `gust, lull = 10, 6`.

<a id="theory-12.2.2-p31"></a>
In the first, the dust would grow tenfold, to 1.9 kg over each metre of the edge. But the 15 g on each square metre are gone after 47 minutes, and only 1.5 kg arrive. The second hour brings none. In the second, the release per square metre stays the same, and the dust over the edge of the looser soil grows tenfold, to 10% of the sand. In the third, all fields are hit more often. The two soils give 1.6 times more dust, and the clean sand gives not a grain more, because it had already given everything.

### Back at the landing grain

<a id="theory-12.2.2-p28"></a>
How much dust does one landing free? On our looser soil about two thirds of a 5 µm speck on average, and on the crust about a tenth of that. The wind and the sand were the same over both fields. The ground made the difference, and ten million landings a second on each square metre turned it into a thin haze or a thick one. Before you turn drifting sand into dust, ask four questions.

| Ask | Why |
| --- | --- |
| What share does this ground give, and up to what dust size? | It can differ more than tenfold between soils and change with the wind. Measure it over many days, because single quarter-hours scatter as widely |
| Is the sand counted per metre of width and the dust per square metre? | Their ratio has the unit m⁻¹. The dust over the edge grows with the length of the field |
| How much dust can the hits still free? | Clean sand is soon spent. A crust can run out of sand first |
| Is it a release or a net flux? | Instruments above the ground miss part of what has fallen back. They read less than the release, and finer |

> The wind sets how often the ground is hit, and the ground sets what comes loose. Ask what share it gives, over what length, and how much of it has already fallen back.

<a id="theory-12.2.2-p29"></a>
Particula’s [wind-driven emission](surface-emission.md#theory-dust-from-sand) can carry this case. It releases dust from a finite patch as the wind passes a threshold. That page shows how to choose the threshold and the coefficient so that, while sand moves, the release is $\alpha$ times the sand flux of §12.1. Give the patch a start threshold as well so that a wind between the stop and the start lifts dust only if sand was already moving. To see what a second gust can lift, [follow the dry mass from the bed into the air](surface-emission.md) for each size class.

<a id="theory-12.2.2-p30"></a>
Our dust has now left the field. The coarse part has already started to fall, and the fine part can stay up for days. What happens to it on the way, and how can someone far downwind tell where it came from? [Section 12.3](dust-transport.md#theory-12.3-p1) travels with the dust.

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="kok"></a>
[1] Jasper F. Kok, Eric J. R. Parteli, Timothy I. Michaels and Diana Bou Karam (2012). The physics of wind-blown sand and dust. *Reports on Progress in Physics* 75, 106901. [doi:10.1088/0034-4885/75/10/106901](https://doi.org/10.1088/0034-4885/75/10/106901). Pages of the [preprint](https://arxiv.org/abs/1201.4353), §2.1.1.2, p. 12; §2.3.1, p. 26; §2.3.2.1, p. 28; §4.1, pp. 64–65; §4.1.2, pp. 68–70. Return to [sticking](#theory-12.2.1-p1), [loose dust](#theory-12.2.1-p2), [the three ways](#theory-12.2.1-p3), [the landings](#theory-12.2.1-p5), [the share](#theory-12.2.1-p9), [what sets it](#theory-12.2.1-p13), [the angles](#theory-12.2.1-p15), [the impact speed](#theory-12.2.1-p16), [the energy of a hit](#theory-12.2.1-p18) or [constant speed](#theory-12.2.1-p19).

<a id="pahtz"></a>
[2] Thomas Pähtz and Katharina Tholen (2021). Aeolian sand transport: Scaling of mean saltation length and height and implications for mass flux scaling. *Aeolian Research* 52, 100730. [doi:10.1016/j.aeolia.2021.100730](https://doi.org/10.1016/j.aeolia.2021.100730). Pages of the [preprint](https://arxiv.org/abs/2108.06048), pp. 3 and 6, Fig. 1a. Return to [measured hops](#theory-12.2.1-p7).

<a id="roney"></a>
[3] Jason A. Roney and Bruce R. White (2006). Estimating fugitive dust emission rates using an environmental boundary layer wind tunnel. *Atmospheric Environment* 40, 7668–7685. [doi:10.1016/j.atmosenv.2006.08.015](https://doi.org/10.1016/j.atmosenv.2006.08.015). Pp. 7682–7683, Tables 13 and 14. Return to [the wind tunnel](#theory-12.2.1-p12).

<a id="morocco"></a>
[4] Cristina González-Flórez, Martina Klose, Andrés Alastuey and others (2023). Insights into the size-resolved dust emission from field measurements in the Moroccan Sahara. *Atmospheric Chemistry and Physics* 23, 7177–7212. [doi:10.5194/acp-23-7177-2023](https://doi.org/10.5194/acp-23-7177-2023). P. 7184, Eq. 12 and Fig. 2; p. 7188, Fig. 5d; p. 7197; p. 7202. Return to [the return](#theory-12.2.2-p12), [the instrument](#theory-12.2.2-p16) or [the published slope](#theory-12.2.2-p24).

<a id="moroccodata"></a>
[5] Cristina González-Flórez, Martina Klose, Andrés Alastuey and others (2023). Data presented in González-Flórez et al. 2023. [Zenodo](https://zenodo.org/records/7956203), CC BY 4.0. [doi:10.5281/zenodo.7956203](https://doi.org/10.5281/zenodo.7956203). The selection, sums and intervals are ours. Accessed 25 December 2026. Return to [the dry lake](#theory-12.2.2-p20).

<a id="sow"></a>
[6] M. Sow, S. C. Alfaro, J. L. Rajot and B. Marticorena (2009). Size resolved dust emission fluxes measured in Niger during 3 dust storms of the AMMA experiment. *Atmospheric Chemistry and Physics* 9, 3881–3891. [doi:10.5194/acp-9-3881-2009](https://doi.org/10.5194/acp-9-3881-2009). P. 3884, Eqs. 2a and 2b. Return to [reading a flux](#theory-12.2.2-p16).
