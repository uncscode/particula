---
theorySection: true
theorySymbols:
  χ: local-particle-mixing-ratio@theory-7.4.1-p1
  u: local-wind-along-x@theory-7.4.1-p1
  x: local-distance-east@theory-7.4.1-p1
  t: local-time@theory-7.4.1-p1
  S: local-net-gain@theory-7.4.1-p1
  y: local-distance-north@theory-7.4.1-p9
  z: local-height@theory-7.4.1-p9
  v: local-wind-north@theory-7.4.1-p9
  w: local-wind-up@theory-7.4.1-p9
  N: local-buoyancy-frequency@theory-7.4.2-p6
  h: local-ridge-height@theory-7.4.2-p6
  U: local-wind-toward-ridge@theory-7.4.2-p6
  m: local-new-air-share@theory-7.4.3-p5
  s: local-share-left@theory-7.4.3-p6
  f: local-washing-shares@theory-7.4.3-p9
description: Follow two airs to one station and see why the same drop in smoke can mean new air or rain, and how a gas that rain leaves alone can tell them apart.
---

# 7.4 Air-mass histories and weather systems

<a id="theory-7.4"></a>
<a id="theory-7.4-fig1"></a>
![One station seen in two histories, with the same drop in particles. Above, other air has moved in with 5 particle dots and 11 rings for carbon monoxide, and the earlier air, with 16 of each, has moved on downwind. Below, it is the same air after rain. It holds 5 dots, the other 11 are in raindrops and on the ground, and all 16 rings remain. The station's particle gauges match. Its carbon monoxide gauges differ.](../../images/air-mass-histories/toc.svg)

<a id="theory-7.4-p1"></a>
In the evening an air monitor reads 19 µg m⁻³ of *fine particles*, those smaller than 2.5 µm. In the night it rains, and the wind turns from west to north. In the morning the monitor reads 6. Here these particles come from burning, and we call them *smoke*. The rain may have washed the smoke out of the air. Or a different body of air may have moved in, cleaner from the start, while the smoky air drifted on as smoky as ever. Both stories can end at 6, so the monitor cannot choose between them. What else would you measure?

## Knowledge graph

<a id="theory-7.4-fig2"></a>
<img src="../../images/air-mass-histories/graph.svg" width="440" alt="Concept map with four groups around a central question, new air or washed air. Square cards and solid arrows show how the weather moves the air. The rounded card and beaded arrows show how water and particles respond. The centre compares an evening with the next morning in two ways. With new air that is cleaner, particles fall from 16 to 5.2 micrograms per kilogram of air and carbon monoxide, CO, falls from 160 to 110 parts per billion. With washed air, particles make the same fall from 16 to 5.2 but CO stays at 160. The particle drop is the same, so CO tells the two apart. Top left, a ridge 1.5 kilometres high stands in stable air. A slow wind of 5 metres per second goes mostly around it, and more of a fast wind of 20 metres per second goes over it. Around means the path bends. Over means the air must rise. Top right, a map drawn to scale shows one station and two possible paths over the last 12 hours. In both, the wind at the station blew from the west and then, for the last 2 hours, from the north. If the wind turned everywhere at once, a solid line shows air that came 360 kilometres from the west and then 72 kilometres from the north. If a front passed, a dashed line shows air that came straight from the north, 432 kilometres. One wind record fits two paths. A front can bring other air, and here both readings change. Bottom left, bars compare the time to rise 1.5 kilometres. It is 6.3 hours on a front, 12.5 minutes over a ridge and 2.5 minutes in a storm. Any of these paces condenses the same water. Lift thins the air but does not change micrograms per kilogram. Lift also cools the air, so cloud forms. Bottom right, sixteen dots stand for 16 micrograms per kilogram in cloudy air. If the cloud rains out, 5.2 are left and 10.8 fall with the rain. If it evaporates, all 16 come back and none are lost. Rain takes particles and leaves CO. After the rain, the air comes down warmer and drier, a clue to its path." />

<a id="theory-7.4-p2"></a>
Start at the centre. We chose 16 µg of particles in each kilogram of air for the evening and 5.2 for the morning. Near the ground a cubic metre of air weighs about 1.2 kg, so the monitor shows 19.3 and 6.3 in each cubic metre, or about 19 and 6. The particles make this same fall on both sides, so they cannot tell you which side you are on. *Carbon monoxide* (CO) can. It is a gas from burning that rain hardly touches. It falls to 110 parts per billion (ppb) when other air arrives, and it stays at 160 when the same air is rained on.

<a id="theory-7.4-p4"></a>
The opening picture tells the same two stories. There each dot is one of those micrograms and each ring is 10 ppb of CO. The dark gauge on the station reads the particles and the red one reads CO.

<a id="theory-7.4-p3"></a>
The corners show what can happen on the way. Solid arrows show what the weather does to the air. Beaded arrows show how water and particles answer. We begin at the top right, with the path of the air. Then come the lift, the ridge and the rain.

<a id="theory-7.4.1"></a>
## 7.4.1 Frontal ascent and air-mass transport

### The wind can change the air without cleaning it

<a id="theory-7.4.1-p1"></a>
Ride along with the air, as we did in [§7.3](plume-dispersion.md#theory-7.3.1-p1), and the smoke around you changes only if something adds to it, removes it or mixes with it. Stand still, and the wind can also bring you other air. Recall how the [Miami winds changed with height](balanced-flow.md#theory-7.1-p1). In §7.2 and §7.3 we counted the smoke in each cubic metre. Here let the *mixing ratio* $\chi$ be the micrograms of particles in each kilogram of air, for a reason we come to [when the air rises](#theory-7.4.2-p2). Let the wind $u$ blow along $x$, and let $S$ be the net gain of the moving air from sources, losses and mixing. At a fixed place the reading then changes with the time $t$ as [[1]](#lohmann "Lohmann & Mahrt (2026) · p. 114, Eq. 4.2 · The change along the path equals the change at a fixed place plus the part carried in by the wind.")

<a id="theory-7.4.1-eq1"></a>
[Equation 7.4.1.1](#theory-7.4.1-eq1)

$$
\frac{\partial\chi}{\partial t}=-u\,\frac{\partial\chi}{\partial x}+S.
$$

<a id="theory-7.4.1-p2"></a>
The left side is how fast the reading changes where you stand. On the right, $\partial\chi/\partial x$ is how much $\chi$ grows with each metre downwind. If the air upwind is cleaner, it is positive, and the minus sign makes your reading fall. That term is only air changing places. Nothing is lost in it.

<a id="theory-7.4.1-p12"></a>
An *air mass* is a wide body of air that has taken on the warmth, moisture and haze of the region it rested over [[2]](#stull "Stull (2017) · §12.2, p. 391 · Air masses, known by temperature and humidity and also by visibility, dust and pollutants."). A *front* is the narrow zone between two of them. Let the evening’s warm air hold 16 µg of particles per kilogram and the cold air behind a front 5.2. We ignore that a cubic metre of cold air weighs a few percent more. So the monitor falls from 19 to 6 as the front passes, and no particle has been lost. In this history the night’s rain is a light shower that removed too little to count. Behind cold fronts in central North America the air is often clean [[2]](#stull "Stull (2017) · §12.3.1.1, pp. 400–401 · Hazy air ahead of a cold front and often clean air behind it, for central North America."), but nothing says it must be.

<a id="theory-7.4.1-p3"></a>
Can the wind vane settle it? The vane showed a west wind of 10 m s⁻¹ all day, and for the last two hours it has shown a north wind of 10 m s⁻¹. Where was the air that is now at the station twelve hours ago?

<a id="theory-7.4.1-p4"></a>
There are two answers. Suppose the wind turned everywhere at the same moment. Then this air went east for ten hours and south for two. It started 360 km west and 72 km north of the station. The very air you measured in the evening is far to the east by now. But that air and the air now at the station belong to one wide body of warm air, which we take to be equally smoky throughout. This is what we mean by *the same air*.

<a id="theory-7.4.1-p8"></a>
Now suppose a front passed. The air behind the front was in the north wind all along, and it started [432 km due north](#theory-7.4.1-p10). The vane shows the same record both times. To find a path you need the wind all the way along it, and one station cannot give you that.

<a id="theory-7.4.1-p5"></a>
The route of one small body of air, a *parcel*, is its *trajectory*. It is easily confused with two other lines. A *streakline* is the line of smoke from a chimney at one moment, and *streamlines* follow the wind of one moment. In steady flow the three lines coincide. When the wind changes, they can separate [[2]](#stull "Stull (2017) · §17.8, pp. 668–669, Fig. 17.33 · Streamlines, streaklines and trajectories, identical in flow that does not change with time and often different when it does."). For example, as a wave moves past, a parcel can leave the streamline it started on [[14]](#wh "Wallace & Hobbs (2006) · pp. 275–276, Fig. 7.5 · Trajectories through a moving wave can depart from the initial streamline."). In the wind that turned everywhere, each parcel went east first and then south. The smoke line you would see does the opposite. It leaves the chimney to the south and bends east farther on.

<a id="theory-7.4.1-p6"></a>
A *back trajectory* follows the wind backward from the station, through maps of the wind pieced together from many measurements and a weather model [[3]](#engstrom "Engström & Magnusson (2009) · p. 8858 · A weather analysis combines observations with a short forecast, and both contain errors."). Such paths drift. In one study, paths from two sets of maps differed on average by 30 to 40% of the distance travelled [[3]](#engstrom "Engström & Magnusson (2009) · p. 8857 · An uncertainty of 30–40% of the average distance travelled from using different reanalysis data sets, quoted there from Harris et al. (2005)."). So start a family of paths, a little apart in place, height and time [[4]](#belis "Belis et al. (2019) · pp. 125–126 · Why one trajectory is not a direct link between two distant places, after Kahl (1993), and why many are used."). The height matters, because air a few hundred metres up can go another way. Where the paths fan out, do not name a source. Even a tight family can mislead, because all its members trust the same maps [[3]](#engstrom "Engström & Magnusson (2009) · p. 8857 · Shifting only the start point may not sample the errors in the weather analysis."). And a path tells you where the air has been, not what it picked up there.

<a id="theory-7.4.1-p7"></a>
A front can also lift air. The boundary leans like a long ramp, with the heavier cold air underneath. Warm air that blows toward the front faster than the front moves away climbs that ramp. Let the ramp rise 1 m in every 150 m, and let the warm air be 10 m s⁻¹ faster than the front. It then rises just [6.7 cm each second](#theory-7.4.1-p11). Not every front lifts. At our station the warm wind and the front kept pace, and nothing climbed. At cold fronts in central North America the warm air often slides down instead [[2]](#stull "Stull (2017) · p. 404, Figs. 12.15–12.16 · Warm air may flow up or down a front. In central North America it often flows down cold fronts."). But where air does rise, what happens to the smoke?

<details class="theory-proof">
<summary>Show full derivation · A fixed place, two paths and the climb along a front</summary>

<a id="theory-7.4.1-p9"></a>
Let $x$ point east, $y$ north and $z$ up, with winds $u$, $v$ and $w$. Particles that move with the air share its budget. Write one balance for the mass of air in a small fixed box and one for the particles in it, and subtract $\chi$ times the first from the second. The density cancels, and the change you see while riding along is

<a id="theory-7.4.1-eq2" tabindex="-1"></a>
[Equation 7.4.1.2](#theory-7.4.1-eq2) · Riding with the air

$$
\frac{d\chi}{dt}=\frac{\partial\chi}{\partial t}+u\,\frac{\partial\chi}{\partial x}+v\,\frac{\partial\chi}{\partial y}+w\,\frac{\partial\chi}{\partial z}=S.
$$

<a id="theory-7.4.1-p10"></a>
With $S=0$ a parcel keeps its $\chi$, so all that matters is which parcel arrives. At 10 m s⁻¹ air moves 36 km in an hour. If the wind turns everywhere at once, the last two hours cover 72 km and the ten before them 360 km. A front that keeps two airs apart is different. No air crosses it, so it moves at the speed of the wind straight across it, and that speed is the same on both sides. A west wind and a north wind of 10 m s⁻¹ share a part of $10/\sqrt2=7.1$ m s⁻¹ toward the southeast. So this front runs from southwest to northeast and moves southeast at 7.1 m s⁻¹. The air behind it never felt the west wind. A line where only the wind shifts can move faster than that and pass through the air. If such a line moved at 10 m s⁻¹, the air now at the station would have started 246 km north and 186 km west. At a real front, warm air that the front overtakes can be lifted over the cold air instead, while warm air that outruns a cold front can slide down it.

<a id="theory-7.4.1-p11"></a>
Air that follows a sloping front rises at the slope times its speed *relative to the front*, because the slope itself is moving. If the warm wind blows straight at a front at 15 m s⁻¹ and the front moves away at 5, only 10 m s⁻¹ goes into climbing. With a slope of 1 in 150 that gives 6.7 cm s⁻¹. At the front of the two paths the warm wind and the front kept pace, so nothing climbed. Near the ground, slopes of about 1 in 100 are quoted for cold fronts and 1 in 300 for warm fronts, with a wide range [[2]](#stull "Stull (2017) · §12.3.2, p. 403 · Slopes near the leading edge, in roughly the lowest 200 m.").

</details>

<a id="theory-7.4.2"></a>
## 7.4.2 Orographic lifting

### Lift thins the smoke and loses none of it

<a id="theory-7.4.2-p1"></a>
Carry some of the evening’s air up about 4 km, to where the pressure is 600 hectopascals (hPa). At the station it is 1000. No rain falls. Would a monitor up there still read 19 µg m⁻³?

<a id="theory-7.4.2-p2"></a>
It would read 12.9, a third less, if it also caught the particles inside cloud drops. Nothing is gone. The pressure is lower up there, so each kilogram of air fills more space and each cubic metre holds less of it. The mixing ratio $\chi$ is still 16 µg kg⁻¹, as the right chart of [Figure 7.4.3.1](#theory-7.4.3-fig1) shows. When you compare air at two heights, compare mixing ratios. And check what your monitor reports, because some instruments convert their readings to a standard temperature and pressure [[5]](#wdoe "Washington State Department of Ecology (2019) · p. 3 · One monitor model that reports fine particles in actual conditions and PM10 in standard conditions.").

<a id="theory-7.4.2-p3"></a>
Rising air also cools, as [§1.4](../thermodynamics/hydrostatic-balance.md#theory-1.4.3-p1) explains. Once it is cold enough its vapor condenses, and there is cloud. Our air has 15 °C and 70% relative humidity at the ground, and it reaches that point about 700 m up. Lift by a hill or a ridge is called *orographic*. In the story where the same air is washed, let a ridge 1.5 km high stand upwind of the station, so that the night’s rain forms as the smoky air crosses it. At the crest, 1.4 of the 7.5 g of vapor in each kilogram of air has turned to water.

<a id="theory-7.4.2-p4"></a>
Does it matter how fast the air goes up? Keep the same starting air and the same 1.5 km, and let no other air or heat in. The front that lifts, with its slope of 1 in 150, needs 6.3 hours. A wind of 20 m s⁻¹ blowing up a slope 15 km long needs 12.5 minutes. A thunderstorm rising at 10 m s⁻¹ needs 2.5 minutes. All three condense the same amount of water, because that depends on where the air ends up and not on the pace. The ridge wind is twice the wind at our station, for a reason [we shall see](#theory-7.4.2-p12).

<a id="theory-7.4.2-p5"></a>
The pace decides other things. It sets [how many cloud drops form](parcel-wind-histories.md#vertical-work-in-a-closed-parcel), and so how much of the smoke gets inside them. It also leaves more or less time for rain to grow and for drier air to mix in. For a parcel that comes back to its starting height, [check the displacement over a complete oscillation](parcel-wind-histories.md#check-a-complete-oscillation).

### Over the ridge or around it

<a id="theory-7.4.2-p6"></a>
Will the air go over at all? In [stable air](boundary-layer.md#theory-7.2.2-p6), a parcel pushed upward is heavier than the air around it and is pulled back. The *buoyancy frequency* $N$ measures how strongly. Here it is 0.01 s⁻¹, for air whose potential temperature rises by about 3 K in each kilometre. The air that stopped the plume in [§7.3](plume-dispersion.md#theory-7.3.4-p3) had 5 K, so ours is a little less stable. For a wind $U$ toward a ridge of height $h$, the number to look at is [[6]](#vassallo "Vassallo et al. (2021) · p. 190 · The ratio of stability times ridge height to wind speed, and the flow seen in laboratory work.")

<a id="theory-7.4.2-eq1"></a>
[Equation 7.4.2.1](#theory-7.4.2-eq1)

$$
\frac{N\,h}{U}.
$$

<a id="theory-7.4.2-p7"></a>
Here $h$ is the height of the ridge and no longer the depth of a stirred layer. With the wind normal to the ridge and the ridge height as the length scale, $Nh/U$ is the reciprocal of the mountain Froude number [[14]](#wh "Wallace & Hobbs (2006) · pp. 407–408, Eq. 9.33 · The Froude number uses the cross-ridge speed in the numerator. The choice of mountain scale matters."). At 20 m s⁻¹ our ratio $Nh/U$ is 0.75, and much of the low air can go over. At 5 m s⁻¹ it is 3, and air from the lowest [1000 m](#theory-7.4.2-eq2) lacks the energy to reach the crest. It stalls or goes around. For a small sinusoidal ridge, [follow a wave above the crest](linear-mountain-waves.md) and find how long a parcel spends above water saturation.

<a id="theory-7.4.2-p12"></a>
There is no sharp switch. In laboratory flows some low air is held back between about 0.5 and 2, and beyond 2 the low flow counts as blocked [[6]](#vassallo "Vassallo et al. (2021) · p. 190 · Partial blocking for ratios from 0.5 to 2 and blocked flow from 2 upward, quoted there from earlier laboratory studies."). At our station’s 10 m s⁻¹ the ratio is 1.5, in the unclear middle. So we give the air that crosses our ridge a stronger wind, 20 m s⁻¹. That is our choice for the crossing alone. The paths drawn at 10 m s⁻¹ in [§7.4.1](#theory-7.4.1-p4) leave this ridge out. Air that goes around opposite ends of a ridge can meet again downwind and lift moist air enough to trigger rain [[14]](#wh "Wallace & Hobbs (2006) · pp. 343–344, Fig. 8.41 · Converging flows on the lee side can release conditional instability.").

<a id="theory-7.4.2-p8"></a>
Now follow the air that did cross. Rain leaves a mark in it. Let three quarters of the cloud water fall on the ridge. When the vapor condensed it gave off heat. The rain takes the water away, but the heat stays. So the air comes back down to the station’s level at 17.7 °C with 6.4 g of vapor per kilogram, where it left with 15.0 °C and 7.5 g. Without rain it returns as it left.

<a id="theory-7.4.2-p13"></a>
Warmer and drier air is a clue and not a proof, because sun, ground and mixing change both. Some warm, dry winds come off a ridge where it never rained [[2]](#stull "Stull (2017) · §17.10.2, pp. 676–677 · Three causes of warm, dry downslope wind. The first is said there to need no cloud or rain."). Part of the water stayed on the ridge. Did some of the smoke stay with it? Hold that question while we meet two other ways the weather lifts air.

<details class="theory-proof">
<summary>Show full derivation · Lift in numbers, and the energy to cross a ridge</summary>

<a id="theory-7.4.2-p9"></a>
Below the cloud we cool the air as dry air and keep its vapor. In the cloud we use the balance of [Equation 1.4.3.3](../thermodynamics/hydrostatic-balance.md#theory-1.4.3-eq3) and let each drop leave as it forms. Keeping the drops changes the values at 834 hPa by less than the digits shown. The smoke column does keep them, with their water and their particles, because nothing has rained out there. Time does not appear in that balance, only pressure, so the pace drops out. The last two columns bring the air back to 1000 hPa. All rows are our own calculation, with no ice, no mixing and no outside heat. A kilogram of air here includes its water.

| Top, hPa | Height, m | At the top, °C | Condensed, g kg⁻¹ | Smoke, µg m⁻³ | Back, all rained out | Back, 75% rained out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 0 | 15.0 | 0 | 19.3 | | |
| 900 | 880 | 7.3 | 0.4 | 17.8 | 15.9 °C | 15.7 °C |
| 834 | 1500 | 3.9 | 1.4 | 16.7 | 18.6 °C | 17.7 °C |
| 700 | 2910 | −4.5 | 3.6 | 14.5 | 24.4 °C | 21.9 °C |
| 600 | 4100 | −12.4 | 5.1 | 12.9 | 28.5 °C | 24.9 °C |

<a id="theory-7.4.2-p10"></a>
Now the ridge. In stable air the downward pull on a parcel grows in proportion to how far it has been lifted, and $N^2$ is the factor. Lifting a kilogram from height $z$ to the crest at $h$ therefore costs $\tfrac12N^2(h-z)^2$. Its motion can pay $\tfrac12U^2$. The lowest air that gets over starts where the two are equal.

<a id="theory-7.4.2-eq2" tabindex="-1"></a>
[Equation 7.4.2.2](#theory-7.4.2-eq2) · Lowest air with enough energy to cross

$$
z=h-\frac{U}{N}.
$$

<a id="theory-7.4.2-p11"></a>
That is 1000 m at 5 m s⁻¹ and below the ground at 20 m s⁻¹. The argument treats one parcel alone. It leaves out the pressure that builds up in front of the ridge, the ridge’s length and shape, friction, the turning of the Earth and the heat from condensation. So $Nh/U=1$ marks a scale and not a border [[6]](#vassallo "Vassallo et al. (2021) · p. 191, Eqs. 1–2 · The height below which air lacks the energy to cross, for constant stability and wind, after Sheppard (1956).").

</details>

<a id="theory-7.4.3"></a>
## 7.4.3 Convection and cyclone trajectories

### Storms and cyclones mix the paths

<a id="theory-7.4.3-p13"></a>
In *convection* air rises because it is warmer than the air around it. Rising at 10 m s⁻¹, low air is 4 km up in seven minutes, and air from higher up comes down to replace it. In a squall line, air cooled by evaporating rain can descend from the rear while warm air rises over it [[14]](#wh "Wallace & Hobbs (2006) · p. 365, Fig. 8.73 · A squall line can carry air downward from the rear beneath the ascending flow."). After a [line of storms](kid-squall-line.md#convective-and-stratiform-branches) the air at the ground can be neither the evening’s nor the air you find by looking upwind. To keep track of what enters and leaves as the storm moves, follow the [open aerosol budget in the KiD-A case](kid-squall-line.md#open-aerosol-budgets).

<a id="theory-7.4.3-p14"></a>
Consider a midlatitude *cyclone* with fronts. Seen from the moving low, its air travels in a few broad streams [[1]](#lohmann "Lohmann & Mahrt (2026) · §10.5.2, pp. 336–337, Fig. 10.13 · Warm and cold conveyor belts and the dry intrusion, relative to the moving cyclone."). A warm stream starts near the ground and climbs far. One study counts only paths that rise by more than 600 hPa in two days [[7]](#grams "Grams et al. (2014) · §2.4, p. 1693 · Selects warm conveyor belt paths as those that rise more than 600 hPa in 48 hours."). Some cooler air wraps around the low near the ground, while other parcels rise into the cloud shield. Dry air descending behind the cold front can turn upward again before reaching the ground [[14]](#wh "Wallace & Hobbs (2006) · pp. 334–336, Figs. 8.29–8.30 · Storm-relative paths differ in origin, ascent and how far they descend."). A dry patch overhead tells us little on its own about which air reaches a surface monitor. The warm stream brings much of the cyclone’s rain, and so its air has a good chance of being washed. Each stream is an average over many paths. In [one simulated cyclone](../../studies/examples/thermodynamics/prescribed-clouds/frontal_trajectory.py) a parcel in the warm stream climbs from 0.7 to 9.2 km in three hours, far quicker than on our gentle front.

### Rain can make the same fall in particles

<a id="theory-7.4.3-p1"></a>
Now back to the ridge, and to the smoke that may have stayed there. Cloud drops form on particles, so much of the particle *mass* in a cloud can end up inside drops. Models put that share between 0.7 and more than 0.9, and measurements of sulfate run from 0.5 ± 0.2 to nearly all of it [[8]](#sp "Seinfeld & Pandis (2016) · §17.6.1, p. 737 · Mass fraction of aerosol taken into cloud drops, from several studies quoted there. In most polluted clouds the fraction by number is a few percent or less."). Those numbers are mostly for sulfate, and we expect fresh smoke to enter drops less easily. We take 0.9 and again let three quarters of the cloud water fall. Both are generous, chosen to make a strong wash. How much smoke is left in air that crossed the ridge and came down to the station?

<a id="theory-7.4.3-p2"></a>
About a third. If every drop carries its fair share, the rain takes three quarters of nine tenths. So [0.325 stays](#theory-7.4.3-eq3) and 16 becomes 5.2 µg kg⁻¹. At the ground that reads 6. A cloud alone would have been no loss. If its drops evaporate, all 16 come back [[8]](#sp "Seinfeld & Pandis (2016) · §17.6, p. 736 · If particles only form drops and the cloud evaporates, the particles return to their original form. Rain removes particles both in and below the cloud."), though perhaps in fewer and larger particles [[1]](#lohmann "Lohmann & Mahrt (2026) · §6.1.1, p. 167 · An evaporating drop that has collected several particles can leave one mixed particle."). Rain also catches some particles in the air below the cloud. We leave that out.

### A gas that rain leaves alone tells them apart

<a id="theory-7.4.3-p3"></a>
So the cold air and the washed air both read 6, and the particles have nothing more to say. Now read the second gas. Carbon monoxide comes from burning and from the breakdown of other gases, and it lasts one to three months [[8]](#sp "Seinfeld & Pandis (2016) · §2.4.5, p. 39 · Sources, levels of 40–200 ppb and an average lifetime of 30–90 days."). Almost none of it dissolves in cloud water, about three parts in a hundred million in a thick cloud [[9]](#sander "Sander (2015) · p. 4488, Table 6 · Solubility of carbon monoxide in water at 25 °C and its change with temperature. The share at 4 °C, in a cloud with 1 g of water per cubic metre, is our arithmetic."). The cold air holds 110 ppb. The washed air still holds 160. The smoke fell by the same amount in both histories, and CO tells them apart. A thermometer gives a hint as well. But night, sun, ground and rain all change the temperature of air that was never replaced, and they hardly change its CO.

<a id="theory-7.4.3-p4"></a>
Read the pair with care. If the particles fell and CO held, suspect a loss on the way. It need not be rain, because particles also settle on the ground. And other air may hold the same CO, by chance or because it picked some up [over a city](#theory-7.4.3-p12) on the way. If CO fell too, by clearly more than the errors of the readings and not by just a few ppb, at least some of the air is new. That does not rule out rain as well. Nor does it say that a front brought the new air, because a deepening stirred layer can [draw down other air](boundary-layer.md#theory-7.2.3) from above.

<a id="theory-7.4.3-p5"></a>
Most real air is a mixture. Mix some old air and some new air without any loss, and both readings slide along a straight line between the two, as in the left chart below. Rain moves the reading straight down, off that line. Let $m$ be the share of new air, from 0 to 1. CO alone gives it.

<a id="theory-7.4.3-eq1"></a>
[Equation 7.4.3.1](#theory-7.4.3-eq1)

$$
m=\frac{\text{CO}_\text{old}-\text{CO}}{\text{CO}_\text{old}-\text{CO}_\text{new}}.
$$

<a id="theory-7.4.3-p6"></a>
The same share tells you how many particles the mixture should hold. Divide the reading by that number, and you have the part $s$ that is left. The reading must be per kilogram. A monitor near the ground that shows µg m⁻³ needs its value divided by 1.2 first.

<a id="theory-7.4.3-eq2"></a>
[Equation 7.4.3.2](#theory-7.4.3-eq2)

$$
s=\frac{\chi}{(1-m)\,\chi_\text{old}+m\,\chi_\text{new}}.
$$

<a id="theory-7.4.3-fig1"></a>
![Two charts. On the left, particles in micrograms per kilogram of air are plotted against carbon monoxide in parts per billion. Warm air sits at 160 and 16, cold air at 110 and 5.2. A straight mixing line joins them, with an arrow from warm to cold. From the warm air a dashed arrow for rain points straight down to washed air at 160 and 5.2. Cold air and washed air have the same particle reading but different carbon monoxide. A mixture that is 70 percent cold air sits on the line at 125 and 8.4, and a second dashed arrow drops from it to 5.2. On the right, the warm air is lifted from 1000 to 500 hectopascals, with pressure falling upward. Particles per kilogram stay at the starting value all the way. Particles per cubic meter thin steadily, from 19.3 micrograms at the start to 12.9 at 600 hectopascals, 0.67 of the start, and to 0.58 of the start at 500. Cloud base is at 922 hectopascals.](../../images/air-mass-histories/charts.svg)

**Figure 7.4.3.1.** The constructed case. Left, mixing slides air along the line from the warm air to the cold air, and rain moves it straight down. The open circle is the mixture tried in the text, and rain moves it down too. Right, the warm air is lifted with nothing removed, counting the particles in cloud drops. Each kilogram of air keeps its 16 µg, while each cubic metre thins from 19.3 µg to 12.9 at 600 hPa.

<a id="theory-7.4.3-p7"></a>
Try it, with our warm air as the old air and our cold air as the new. One morning CO reads 125 ppb and the particles 5.2 µg kg⁻¹. How much of the air is new, and is anything missing? The new share is 0.7. Mixing alone would leave 8.4, so 62% of that is left and rain is a fair suspect.

<a id="theory-7.4.3-p17"></a>
But when did it rain? If it rained after the airs had mixed, 62% of the particles came through. If it rained on the warm air before, [only 32.5% of that air’s particles](#theory-7.4.3-eq4) came through, and you would read the same two numbers. If both airs are known, the pair tells you how much is missing, 3.2 µg from each kilogram of the mixture, but not when it was lost.

<a id="theory-7.4.3-p8"></a>
The answer is also only as good as the two *end airs*, the old and the new before they met. For the old air, use the last dry hours before both the rain and the change. If it had already rained, the old air may be washed too, and the method will not show that loss. For the new air, use other dry days of the same month when the wind came from the same side. A share $m$ well outside 0 to 1 says that the end airs are wrong. A part $s$ clearly above 1 says that they are wrong or that particles were added.

<a id="theory-7.4.3-p32"></a>
How firm is the 62%? Give the readings small errors and the end airs larger ones, such as 5 ppb of CO, and try again many times. In 95 of 100 tries the answer comes out [between 44 and 93%](#theory-7.4.3-p11). Double the errors of the end airs, and the range passes 100%. Then you can no longer say that anything was lost. Two things defeat the method outright. A third air can [look like rain](#theory-7.4.3-p12), as clean air from high up does. And when the two airs hold almost the same CO, there is no line to read.

```python
import numpy as np

# Each air: particles (µg per kg of air), CO (ppb)
warm = np.array([16.0, 160.0])  # the evening's air
cold = np.array([5.2, 110.0])  # other air, no rain
density = 1.204  # kg of air per cubic metre at the station
in_drops = 0.90  # share of particle mass inside cloud drops
rained_out = 0.75  # share of the cloud water that falls as rain


def blend(new_share):
    """Mix warm and cold air. Nothing is lost."""
    return (1 - new_share) * warm + new_share * cold


airs = {
    "Warm air, before": warm,
    "Replaced by cold air": blend(1.0),
    "Washed by rain": warm * [1 - in_drops * rained_out, 1],
    "A reading to explain": np.array([5.2, 125.0]),
}
print(f"{'':21} µg/kg  µg/m³  CO ppb  new air  if mixed  survived")
for name, (particles, co) in airs.items():
    new_share = (warm[1] - co) / (warm[1] - cold[1])  # from CO only
    expected = blend(new_share)[0]  # particles if nothing was lost
    print(f"{name:21} {particles:5.1f}  {particles * density:5.1f}  {co:6.0f}"
          f"  {new_share:7.0%}  {expected:8.1f}  {particles / expected:8.1%}")
```

```text
                      µg/kg  µg/m³  CO ppb  new air  if mixed  survived
Warm air, before       16.0   19.3     160       0%      16.0    100.0%
Replaced by cold air    5.2    6.3     110     100%       5.2    100.0%
Washed by rain          5.2    6.3     160       0%      16.0     32.5%
A reading to explain    5.2    6.3     125      70%       8.4     61.6%
```

<a id="theory-7.4.3-p15"></a>
Set `in_drops` to 0 and the cloud gives everything back, so the washed air returns to 16. Change the last reading to 135 ppb and half of the air is new, with 49% left.

<a id="theory-7.4.3-p16"></a>
Particula can follow air along a path that you give it. `replay` in `particula.dynamics.parcel_replay` takes a record of height, pressure, temperature, volume and vapor and works out how the particles respond, and it can carry a gas such as CO along. Rain does not remove particles there unless you write that step. Particula does not find fronts, draw back trajectories or forecast the weather.

<details class="theory-proof">
<summary>Show full derivation · Washing, mixing and their order</summary>

<a id="theory-7.4.3-p9"></a>
Let $f_\text{drops}$ be the share of the particle mass inside cloud drops and $f_\text{rain}$ the share of the cloud water that falls out. If every gram of cloud water carries the same mass of particles, the rain takes the product of the two.

<a id="theory-7.4.3-eq3" tabindex="-1"></a>
[Equation 7.4.3.3](#theory-7.4.3-eq3) · Share left after one cloud

$$
s=1-f_\text{drops}\,f_\text{rain}=1-0.9\times0.75=0.325.
$$

<a id="theory-7.4.3-p10"></a>
It assumes one pass through one cloud and no washing below it. It also assumes that all the water condenses before any rain falls. If rain falls while the cloud is still forming, the first drops carry off most of the particles, and the same share of the water can leave less than half as much smoke. Two separate clouds like this one leave $0.325^2$, or 11%. Now mix washed old air, with a share $s_\text{old}$ left, into clean new air that saw no rain.

<a id="theory-7.4.3-eq4" tabindex="-1"></a>
[Equation 7.4.3.4](#theory-7.4.3-eq4) · Rain on the old air first, then mixing

$$
\chi=(1-m)\,s_\text{old}\,\chi_\text{old}+m\,\chi_\text{new}.
$$

<a id="theory-7.4.3-p11"></a>
With $m=0.7$ and $s_\text{old}=0.325$ this gives $0.3\times5.2+0.7\times5.2=5.2$. [Equation 7.4.3.2](#theory-7.4.3-eq2) reads the same 5.2 as 62% of 8.44. Both are right about the amount missing, 3.2 µg from each kilogram of the mixture. For the range we drew the inputs at random around their values, with standard errors of 2 ppb and 0.5 µg kg⁻¹ for the readings, 5 ppb for the CO of each end air, and 1.5 and 1.0 µg kg⁻¹ for the particles in the old and new air. Those errors are our choice. The middle 95% of the results run from 0.44 to 0.93. With the errors of the end airs doubled, they run from 0.36 to 1.8.

<a id="theory-7.4.3-p12"></a>
Some histories fool the test outright. Say no rain fell. If clean air came down from aloft with 110 ppb and only 1 µg kg⁻¹, and made up 0.7 of the mixture, the reading is 5.5 at 125 ppb, and the method reports a loss of a third. If cold air passed over a city and gained 40 ppb of CO and 2 µg kg⁻¹, the method calls it four fifths old air that was half washed out. Both answers are wrong.

</details>

### A real front where the particles rose

<a id="theory-7.4.3-p18"></a>
Does this work on a real front? Only in part. In the case below, CO and the paths of the air both say that other air came in, but nothing shows how much the rain took.

<a id="theory-7.4.3-p34"></a>
Before we read any particle or CO value, we wrote down what a front must look like, with a sharp fall in temperature and moisture, a turn of the wind, rising pressure and rain. At five rural stations, no front in 2024 met all of these conditions, partly because we had allowed almost no rain ahead of it. We dropped that limit, still without looking at particles or CO, and asked for rain in a second gauge as well. Then one front met them all, at Preble, Ohio, on 29 December [[10]](#airdata "U.S. EPA AirData, 2024 · Hourly fine particles, carbon monoxide, wind, temperature, humidity and pressure at Preble, Ohio, station 39-135-1001, and at four other rural stations. Our own averages.").

<a id="theory-7.4.3-p19"></a>
Compare six hours of that Sunday, before the front, with the same six hours a day later. CO fell from 152 to 119 ppb, which speaks for other air. The particles did not fall. They *rose*, from 2.7 to 7.4 µg m⁻³. Families of back trajectories agree with CO. The air before the front came from the south to southeast. The air after it came from the northwest, and the two were [1500 to 1900 km apart](#theory-7.4.3-eq5) a day before they arrived.

<a id="theory-7.4.3-p23"></a>
Just behind the front the particles were down at 0.7 µg m⁻³, with CO already at 124 ppb. They climbed only later, while CO stayed near 120. We cannot say what raised them. New air need not stay as clean as it arrives.

<a id="theory-7.4.3-p33"></a>
The air before the front may have been washed already, because at least 20 mm of rain fell nearby in the six hours before our first reading. Before that rain the particles stood at 7.4 µg m⁻³, which happens to be the same as a day after the front. But CO dropped during the rain too, from 207 to 152 ppb, so other air may have come with it. So we cannot say how much of the drop from 7.4 to 2.7 the rain caused.

<a id="theory-7.4.3-p25"></a>
The same search turned up [four fronts](#theory-7.4.3-p29) where the gauges caught no rain, though some of them stand far from the station. Particles fell at all four.

<a id="theory-7.4.3-p31"></a>
One front at Piney Run in Maryland, on 26 November, with its rain measured 78 km away, looked just like our washed air. Particles fell from 8.0 to 2.7 µg m⁻³ while CO hardly moved, from 132 to 125 ppb. That monitor reads in whole micrograms and has a stated limit of 5, so the 2.7 is rough. Yet paths through one set of wind maps put the two airs 1400 km apart a day earlier. Two airs can hold almost the same CO. The [notes on this case](#theory-7.4.3-p29) say why it was not our main one.

<details class="theory-proof">
<summary>Show full derivation · Inputs for the front at Preble</summary>

<a id="theory-7.4.3-p26"></a>
The first window is 12 to 18 UTC on 29 December, the second the same hours on 30 December, and the front passed at 21 UTC on the 29th. Rain is from the airports at Dayton and Richmond, 43 and 14 km away [[11]](#iem "Iowa Environmental Mesonet · Archived airport weather reports for 2024 from ten airports, two for each station. Dayton, Ohio, and Richmond, Indiana, serve Preble."). At Dayton 5.1 mm fell during the first window and 3.0 mm between the two. The ± values are our estimates of one standard error, with drift of the instruments included. The mixing ratios here are per kilogram of dry air. In our [constructed case](#theory-7.4.2-p9) a kilogram included its water. The two differ by about 1% at most.

| Preble, Ohio | Before | After |
| --- | ---: | ---: |
| Temperature and dew point, °C | 13.6 and 13.0 | 4.6 and 2.0 |
| Wind | from the south-southeast, 4.0 m s⁻¹ | from the west-northwest, 5.1 m s⁻¹ |
| Fine particles, µg m⁻³ | 2.7 | 7.4 |
| Mixing ratio, µg per kg of dry air | 2.4 ± 0.6 | 6.1 ± 0.7 |
| Carbon monoxide, ppb | 152 ± 11 | 119 ± 6 |

<a id="theory-7.4.3-p27"></a>
For each window we followed 81 paths back in each of two sets of wind maps, from nine places, three heights and three times. One set has points 32 km apart and the other 2.5 degrees [[12]](#narr "North American Regional Reanalysis · Winds every 3 hours on a 32 km grid, from NOAA PSL."),[[13]](#r1 "NCEP/NCAR Reanalysis 1 · Winds every 6 hours on a 2.5 degree grid, from NOAA PSL."). The spread of a family is the distance from its centre that holds three quarters of its members.

<a id="theory-7.4.3-eq5" tabindex="-1"></a>
[Equation 7.4.3.5](#theory-7.4.3-eq5) · Are the two families apart?

$$
\frac{\text{distance between centres}}{\text{spread before}+\text{spread after}}.
$$

<a id="theory-7.4.3-p28"></a>
We had asked for more than 1 after 24 and 48 hours in both sets of maps. The values run from 2.2 to 3.6. Neither set resolves the front itself, and both share many of the same measurements. Rain in the six hours before the first window came to 20 to 23 mm at Richmond and 32 to 34 mm at Dayton. For the new air we took the northwest air of that month at its lowest CO, 116 ppb and 3.5 µg kg⁻¹. The mixing line then calls for 91% new air, with a 95% range from about 50 to 130%, and for 3.4 µg kg⁻¹, less than the 6.1 we found. So the test shows no loss. As we had written it, it even says that particles were added. A check we made afterward, which lets the northwest air vary from hour to hour, no longer shows that, so we do not claim it.

<a id="theory-7.4.3-p29"></a>
The choice had weak points. We changed the rain demand after we had seen which fronts the first rule turned away, though not their particles or CO. The new demand also asked for rain in a second gauge. The one near Piney Run caught a tenth of what the next airport did that year, and nothing at all in ten of the twelve months. We noticed that only afterward. Without that demand the rule would have picked Piney Run on 26 November, by a dew point fall of 11.01 against 10.96 °C. The rain there was measured 78 km away. A front at Piney Run on 28 February had a larger fall, but it dropped out over a tie in the lowest pressure. In it too the particles fell, from 5.5 to 3.5 µg m⁻³, while CO held. At the four fronts without rain, particles fell to between a quarter and just over a half of what they were, and CO fell with them at three. The fourth was at Piney Run, where the nearest sound gauge is 78 km away. Those four, and Piney Run, are context and not tests that we had planned.

</details>

### Back at the station

<a id="theory-7.4.3-p20"></a>
Did the rain wash the smoke out, or was it other air? From 19 and 6 alone you cannot tell. With CO at 110 ppb, other air has most likely moved in. With CO still at 160, the readings fit the same body of air with some of its smoke lost, and after a wet night rain is the first suspect. But other air can hold the same CO, as at Piney Run, so check where the air came from before you blame the rain. In between, a mixture is the simplest reading.

<a id="theory-7.4.3-p21"></a>
Now try two cases. On another night the monitor reads 19 in the evening and 19 in the morning, while CO goes from 160 to 220 ppb. Did nothing happen? The new air here holds 220 ppb and 24 µg kg⁻¹. In the program, set `cold` to `[24.0, 220.0]` and the last reading to `[16.0, 220.0]`. All of the air was replaced, and without a loss the monitor would read 29. A third of the particles went missing on the way, and the two changes hid each other.

<a id="theory-7.4.3-p22"></a>
In the second case the wind toward the ridge drops from 20 to 5 m s⁻¹. Is more smoke washed out, because the air spends longer in the cloud? No. Most of the low air no longer goes over, so it makes no cloud there and keeps its 16 µg kg⁻¹. If it finds a way around the ridge to the station, the weaker wind leaves you with more smoke. If it stalls, you are reading some other air.

> When particles fall, the air may be new, or it may have lost them on the way. Check a long-lived gas that rain leaves alone, such as carbon monoxide. If it changed too, at least some of the air is probably new, and rain may still have helped. If it held, suspect a loss, but remember that other air can hold the same amount. Either way, you need to know what the old air and the new air held to begin with.

<a id="theory-7.4.3-p24"></a>
We let the ground be the same everywhere, apart from one ridge. Yet land warms faster than water, a forest catches more particles than a field does, and valleys make winds of their own by day and by night. How do they change the air that reaches you? [Section 7.5](surface-contrasts.md) takes up that question.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="lohmann"></a>
[1] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). P. 114, Eq. 4.2. §6.1.1, p. 167. §10.5.2, pp. 336–337, Fig. 10.13. Return to [the fixed place](#theory-7.4.1-p1), [drops that evaporate](#theory-7.4.3-p2) or [the cyclone](#theory-7.4.3-p14).

<a id="stull"></a>
[2] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. §12.2, p. 391. §12.3, pp. 400–404, Figs. 12.15–12.16. §17.8, pp. 668–669, Fig. 17.33. §17.10.2, pp. 676–677. Return to [air masses and fronts](#theory-7.4.1-p12), [three lines](#theory-7.4.1-p5), [the climb](#theory-7.4.1-p7), [frontal slopes](#theory-7.4.1-p11) or [warm, dry air](#theory-7.4.2-p13).

<a id="engstrom"></a>
[3] A. Engström and L. Magnusson (2009). Estimating trajectory uncertainties due to flow dependent errors in the atmospheric analysis. *Atmospheric Chemistry and Physics* 9, 8857–8867. [doi:10.5194/acp-9-8857-2009](https://doi.org/10.5194/acp-9-8857-2009). Pp. 8857–8858. Return to [back trajectories](#theory-7.4.1-p6).

<a id="belis"></a>
[4] C. A. Belis et al. (2019). *European Guide on Air Pollution Source Apportionment with Receptor Models*, revised version. European Commission Joint Research Centre. [doi:10.2760/439106](https://doi.org/10.2760/439106). Pp. 125–126. Return to [back trajectories](#theory-7.4.1-p6).

<a id="wdoe"></a>
[5] Washington State Department of Ecology (2019). [*PM2.5 and PM10 Beta Attenuation Monitor Operating Procedure*](https://apps.ecology.wa.gov/publications/SummaryPages/1702005.html). Publication 17-02-005, revised October 2019. P. 3. Return to [comparing two heights](#theory-7.4.2-p2).

<a id="vassallo"></a>
[6] Daniel Vassallo, Raghavendra Krishnamurthy, Robert Menke and Harindra J. S. Fernando (2021). Observations of stably stratified flow through a microscale gap. *Journal of the Atmospheric Sciences* 78, 189–208. [doi:10.1175/JAS-D-20-0087.1](https://doi.org/10.1175/JAS-D-20-0087.1). Pp. 190–191, Eqs. 1–2. Return to [the ratio](#theory-7.4.2-p6), [over or around](#theory-7.4.2-p12) or [the energy argument](#theory-7.4.2-p11).

<a id="grams"></a>
[7] C. M. Grams, H. Binder, S. Pfahl, N. Piaget and H. Wernli (2014). Atmospheric processes triggering the central European floods in June 2013. *Natural Hazards and Earth System Sciences* 14, 1691–1702. [doi:10.5194/nhess-14-1691-2014](https://doi.org/10.5194/nhess-14-1691-2014). §2.4, p. 1693. Return to [the cyclone](#theory-7.4.3-p14).

<a id="sp"></a>
[8] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §2.4.5, p. 39. §17.6, pp. 736–737. Return to [particles in drops](#theory-7.4.3-p1), [drops that evaporate](#theory-7.4.3-p2) or [carbon monoxide](#theory-7.4.3-p3).

<a id="sander"></a>
[9] R. Sander (2015). Compilation of Henry’s law constants (version 4.0) for water as solvent. *Atmospheric Chemistry and Physics* 15, 4399–4981. [doi:10.5194/acp-15-4399-2015](https://doi.org/10.5194/acp-15-4399-2015). P. 4488, Table 6. Return to [carbon monoxide](#theory-7.4.3-p3).

<a id="airdata"></a>
[10] U.S. Environmental Protection Agency (2024). [AirData, pre-generated hourly files](https://aqs.epa.gov/aqsweb/airdata/download_files.html) from the Air Quality System for 2024. Fine particles (88101), carbon monoxide (42101), wind, temperature, humidity and pressure. Files dated 13 July 2026, accessed 23 December 2026. Return to [the rule](#theory-7.4.3-p34).

<a id="iem"></a>
[11] Iowa Environmental Mesonet. [ASOS airport weather archive](https://mesonet.agron.iastate.edu/request/download.phtml). Iowa State University. Accessed 23 December 2026. Return to [the inputs](#theory-7.4.3-p26).

<a id="narr"></a>
[12] North American Regional Reanalysis (NARR). Winds on pressure levels, December 2024. Described by Mesinger et al. (2006), [doi:10.1175/BAMS-87-3-343](https://doi.org/10.1175/BAMS-87-3-343). Data provided by the NOAA PSL, Boulder, Colorado, USA, from their website at [psl.noaa.gov](https://psl.noaa.gov/data/gridded/data.narr.html). Accessed 23 December 2026. Return to [the paths](#theory-7.4.3-p27).

<a id="r1"></a>
[13] NCEP/NCAR Reanalysis 1. Winds on pressure levels, November and December 2024. Described by Kalnay et al. (1996), [doi:10.1175/1520-0477(1996)077<0437:TNYRP>2.0.CO;2](https://doi.org/10.1175/1520-0477%281996%29077%3C0437%3ATNYRP%3E2.0.CO%3B2). Data provided by the NOAA PSL, Boulder, Colorado, USA, from their website at [psl.noaa.gov](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html). Accessed 23 December 2026. Return to [the paths](#theory-7.4.3-p27).

<a id="wh"></a>
[14] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 275–276, Fig. 7.5. Pp. 407–408, Eq. 9.33. Pp. 343–344, Fig. 8.41. P. 365, Fig. 8.73. Pp. 334–336, Figs. 8.29–8.30. Return to [streamlines and trajectories](#theory-7.4.1-p5), [the ridge ratio](#theory-7.4.2-p7), [rain beyond the ridge](#theory-7.4.2-p12), [the squall line](#theory-7.4.3-p13) or [air paths in a midlatitude cyclone](#theory-7.4.3-p14).
