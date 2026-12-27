---
theorySection: true
theorySymbols:
  b: local-buoyant-acceleration@theory-13.2.1-p3
  g: local-gravity@theory-13.2.1-p3
  θ: local-potential-temperature@theory-13.2.1-p2
  r: local-mixed-in-air-ratio@theory-13.2.1-p4
  z: local-height@theory-13.2.2-p2
  φ: local-share-of-smoke-per-meter@theory-13.2.2-p2
  c: local-smoke-at-one-height@theory-13.2.2-p7
  h: local-mixing-height@theory-13.2.2-p7
  S: local-smoke-per-ground-area@theory-13.2.2-p7
  C: local-ground-smoke@theory-13.2.2-p7
  f: local-low-share@theory-13.2.2-p11
description: Follow smoke from a hot plume to a layer overhead, and calculate when deeper mixing lowers or raises the smoke at the ground.
---

# 13.2 Plume rise, entrainment and injection

<a id="theory-13.2"></a>
<a id="theory-13.2-fig1"></a>
![Smoke from a forest fire rises through a dashed line marking the mixing depth and spreads into a dark, particle-filled layer overhead. Below the line, a loop of arrows shows air mixing down to the ground with only two smoke particles in it. The gauge on a ground monitor there is almost empty.](../../images/plume-rise/toc.svg)

<a id="theory-13.2-p1"></a>
How can a large fire leave little immediate signal at the ground? At 00:00 UTC on 6 June 2023 a laser instrument called a lidar in Beltsville, Maryland, saw a layer of wildfire smoke near 4 km. For the next twelve hours the concentration of fine particles (PM₂.₅) at the ground stayed at about 3 to 13 µg/m³. The authors report about 40 µg/m³ late that day [[1]](#karle "Karle et al. (2025) · p. 6735 and p. 6737, Fig. 6 · Layer near 4 km at 00:00 UTC, PM2.5 climbing after 12:00 and about 40 µg/m³ late on 6 June. We read the range 3 to 13 from the plotted curve."). A ground monitor samples only the air that reaches it. Smoke can pass overhead while the air mixing with the ground stays below it. How much smoke can that air reach?

## Knowledge graph

<a id="theory-13.2-fig2"></a>
<img src="../../images/plume-rise/graph.svg" width="440" alt="Two linked scenes. At the fire, cooler air mixes into a hot plume, which becomes less warm but keeps its smoke. The buoyancy left over pushes up against stable air there. Together they shape how much smoke leaves the plume at each height, drawn as bars. Winds then reshape that smoke on its way downwind. There, ground heat deepens a surface mixed layer, and local stability can limit its growth. The ground signal depends on what mixes in. The air added, averaged over the whole growth, is compared with the mixed layer at the start. Two pairs of columns all hold the same amount of smoke, with 10% of it initially below 300 m, and both mixed layers grow from 300 to 900 m. In the first pair the elevated slab is at 900–1500 m. The added air is cleaner and ground smoke has a net fall. In the second pair the slab is lower, at 600–1200 m. The added air is smokier on average and ground smoke has a net rise. Little smoke at the ground does not prove a small fire, and one ground reading cannot give plume height." />

<a id="theory-13.2-p2"></a>
Read each pair from left to right. Yellow marks the air mixing with the ground. Its depth grows from 300 to 900 m. Each invented column holds 12 mg of smoke per square meter, with 10% below 300 m. The rest hangs at 900 to 1500 m on the left and 600 to 1200 m on the right. Only the mixing depth changes within each pair.

Follow the smoke above background. On the left, mixing takes in clean air and the ground concentration falls. On the right it falls at first, then rises above its starting value. Over the whole change, the air added on the right is smokier on average than the air we started with. Later we’ll [keep the heights fixed and change the share near the ground](#theory-13.2.2-fig1).

<a id="theory-13.2-p3"></a>
The map separates three things that are easy to confuse. *Injection* is the smoke leaving the plume at each height, near the fire. The *transported layer* is what the wind has made of it by the time it passes over you. The *surface concentration* is the mass per volume of air at the monitor. §13.2.1 follows the plume up to stable air. §13.2.2 follows the smoke from there to the ground.

<a id="theory-13.2.1"></a>
## 13.2.1 Buoyancy and entrainment

### What the plume loses by mixing

<a id="theory-13.2.1-p1"></a>
[The last section](fire-emissions.md#theory-13.1.2-p23) counted the grams of smoke from each kilogram of fuel. Follow the smoke that rises with the flames first. We’ll count what stays low separately. Hot air is lighter than the air around it, so it rises. On the way it draws in cooler air from the sides. This is *entrainment*, and it dilutes both the warmth that lifts the plume and the speed it has gained [[2]](#briggs "Briggs (1969) · p. 8 · Entrainment dilutes the upward momentum and the buoyancy of a plume.").

<a id="theory-13.2.1-p2"></a>
Rising air also cools because it expands. To leave that effect out, compare [potential temperature](../thermodynamics/hydrostatic-balance.md#theory-1.4.4-p1) $\theta$, the temperature in kelvin that dry air would have if brought to one common pressure. In *stable* air, $\theta$ increases with height. A plume that is warmer than its surroundings near the ground can therefore be cooler than its surroundings higher up.

<a id="theory-13.2.1-p3"></a>
Take a parcel, a small body of plume air, and compare it with the air beside it at the same pressure. Let $b$ be its upward acceleration from buoyancy in m/s², and $g=9.81$ m/s² the acceleration of gravity. For dry air [[3]](#stull "Stull (2017) · pp. 135–136, Eqs. 5.3a–d · Buoyant force per mass from a temperature difference. We divide by the potential temperature of the surrounding air, the exact dry form."),

<a id="theory-13.2.1-eq1"></a>
[Equation 13.2.1.1](#theory-13.2.1-eq1) · Lift from a difference in warmth

$$
b=g\,\frac{\theta_\text{parcel}-\theta_\text{air}}{\theta_\text{air}} .
$$

<a id="theory-13.2.1-p4"></a>
The sign is what matters here. A warmer parcel is pushed up and a cooler one is pulled down. Now mix at a common pressure. Add $r$ kilograms of surrounding air for each kilogram of the original parcel. If that air is free of smoke and the mixture exchanges no heat with its surroundings, the excess warmth is [shared among $1+r$ kilograms](#theory-13.2.1-eq3),

<a id="theory-13.2.1-eq2"></a>
[Equation 13.2.1.2](#theory-13.2.1-eq2) · Warmth after mixing

$$
\theta_\text{parcel}-\theta_\text{air}=\frac{\theta_\text{start}-\theta_\text{air}}{1+r} .
$$

### Can it stay warmer than the air above?

<a id="theory-13.2.1-p5"></a>
Try it with invented numbers. A parcel well above the flames has a potential temperature of 306 K and the air around it 300 K. Higher up is a thin stable step, and beyond it the air is at 302 K. Let the parcel mix with the 300 K air first, and then compare it with the air beyond the step, with no further mixing or heating. During that dry ascent the parcel keeps its potential temperature. The table gives the smoke per kilogram as a fraction of its starting value.

| $r$ (kg/kg) | θ (K) | Smoke fraction | $b$ at 300 K (m/s²) | $b$ at 302 K (m/s²) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 306.0 | 1 | +0.196 | +0.130 |
| 1 | 303.0 | 1/2 | +0.098 | +0.032 |
| 2 | 302.0 | 1/3 | +0.065 | 0 |
| 3 | 301.5 | 1/4 | +0.049 | −0.016 |

<a id="theory-13.2.1-p6"></a>
Every parcel still has lift below the step. In the 300 K air, mixing dilutes warmth and smoke alike. Multiply the mass of air by its excess potential temperature. Starting with one kilogram, we get the same 6 kg K in every row, from 1 × 6 to 4 × 1.5. All the smoke is still there too.

The parcel that took in two kilograms has a potential temperature of 302 K. That puts it 2 K above the air below the step. Beyond the step the surrounding air also has a potential temperature of 302 K, so the parcel’s buoyancy is zero. **The more cool air a parcel takes in, the smaller the step that can end its lift.**

<a id="theory-13.2.1-p7"></a>
Does the last parcel stop at the step? The table cannot say. A parcel that arrives with speed can coast past the height where its lift ends [[3]](#stull "Stull (2017) · pp. 136–137, §5.6.3 · Inertia carries a displaced parcel past its neutral level."). In stable air a plume overshoots, finds itself too cool, and settles back towards the height where it matches its surroundings [[2]](#briggs "Briggs (1969) · p. 10 · In stable air the plume becomes negatively buoyant and settles to zero buoyancy."). So the highest wisp marks the top, and much of the smoke may rest below it.

<a id="theory-13.2.1-p8"></a>
Briggs tested a more detailed calculation of whether a chimney plume could break through an inversion, a layer where temperature rises with height. He calculated the remaining warmth each time the plume at a New York power station encountered an inversion. The calculation matched all eight cases in which the plume stayed below the inversion and four of the five in which it went through. One more case was unclear [[2]](#briggs "Briggs (1969) · pp. 31–32 and 51–53, Eq. 5.5 and Table 5.2 · Penetration of a sharp inversion by a buoyant plume, tested at the Ravenswood stack."). A wildfire is wider and unsteady, and it stirs the air around it. We use the comparison to understand the plume. It does not predict a height.

<details class="theory-proof">
<summary>Show full derivation · Shared warmth and the balance at the step</summary>

<a id="theory-13.2.1-p9"></a>
Mix one kilogram of parcel with $r$ kilograms of surrounding air at the same pressure. Both are dry, with the same heat capacity, and the mass and heat of the particles are negligible. At one pressure, every potential temperature is the actual temperature times one common factor. So the balance of heat can be written in $\theta$,

<a id="theory-13.2.1-eq3" tabindex="-1"></a>
[Equation 13.2.1.3](#theory-13.2.1-eq3) · Heat before and after mixing

$$
(1+r)\,\theta_\text{parcel}=\theta_\text{start}+r\,\theta_\text{air} .
$$

Subtract $(1+r)\,\theta_\text{air}$ from both sides and divide by $1+r$ to recover [Equation 13.2.1.2](#theory-13.2.1-eq2). Dry ascent without heating leaves $\theta$ unchanged, so in a layer of uniform $\theta$ only the total air mixed in matters, whether it joins in one step or many.

<a id="theory-13.2.1-p10"></a>
Beyond the step the parcel has lift only if its $\theta$ exceeds $\theta_\text{beyond}$. For a positive step, divide by its size in Equation 13.2.1.2,

<a id="theory-13.2.1-eq4" tabindex="-1"></a>
[Equation 13.2.1.4](#theory-13.2.1-eq4) · Condition for lift beyond the step

$$
1+r<\frac{\theta_\text{start}-\theta_\text{air}}{\theta_\text{beyond}-\theta_\text{air}}
.
$$

Here the ratio is $6/2=3$, giving $r<2$, as in the table. For $r=1$ the acceleration beyond the step is $9.81\times(303-302)/302=0.032$ m/s². Without a step, use the excess directly. It is $6/(1+r)$ K, positive for every finite $r$ here. If the step is as large as the starting excess, no parcel has lift beyond it.

</details>

<a id="theory-13.2.1-p11"></a>
Our parcel was one of many. Some parts of a plume take in more air than others, so they lose their lift at different heights. Smoke also leaves the plume along the way, which is called *detrainment*. How much smoke ends up at each height?

<a id="theory-13.2.2"></a>
## 13.2.2 Injection profiles and deep convection

### A top is not a profile

<a id="theory-13.2.2-p1"></a>
A single plume height leaves out most of what we want to know. Imagine two plumes that both reach 1500 m. One leaves a tenth of its smoke near the ground and the other nearly half. Their tops agree. To tell them apart we need the smoke at every height.

<a id="theory-13.2.2-p2"></a>
Let $z$ be the height above local ground in meters, and let $\varphi(z)$ be the fraction of emitted smoke mass released to the surrounding air per meter of height (m⁻¹). Count any smoke that stays low in the lowest layers. This is the *injection profile*. All the smoke leaves somewhere, so the shares add up to one,

<a id="theory-13.2.2-eq1"></a>
[Equation 13.2.2.1](#theory-13.2.2-eq1) · All smoke leaves at some height

$$
\int_0^\infty \varphi(z)\,dz=1 .
$$

Integrate $\varphi$ between two heights and multiply by the total emitted mass to get the mass in that interval. A layer twice as thick takes twice the mass if $\varphi$ is constant there.

<a id="theory-13.2.2-p3"></a>
How large is the share aloft in a real fire? At Williams Flats in Washington State on 7 August 2019, Ye and others adjusted the emissions in a smoke model to bring it closer to lidar measurements from an aircraft. The model’s default put 49 ± 2% of the emissions above the *boundary layer*, the air stirred from the ground. The adjusted emissions put 94 ± 9% there. With a deeper boundary layer, set from lidar data upwind of the fire, the figure was 85 ± 11% [[4]](#ye "Ye et al. (2022) · Table 1 and §3.2 · Fractions above the boundary layer of 0.49 ± 0.02 (default), 0.94 ± 0.09 (inversion) and 0.85 ± 0.11 (boundary-layer height adjusted). The table note does not define the sample behind the ± values."). Both estimates exceed the default. Using the deeper boundary layer lowers the inferred share by 9 percentage points. The table does not identify the sample behind the ± values. Those values alone cannot tell us how precise the difference is.

<a id="theory-13.2.2-p4"></a>
These shares are inferred. The lidar saw light scattered by the smoke that day, and the researchers used a transport model to infer which emissions could have produced that pattern. The authors chose fires whose smoke did rise above the boundary layer, and they warn that the high share does not suit every fire [[4]](#ye "Ye et al. (2022) · §2.1, §2.4 and §5 · Selection of the cases, why lidar columns were not simply added up, and the warning against applying the fraction to all fires.").

<a id="theory-13.2.2-p31"></a>
Now count plumes instead of grams. A satellite survey of 3367 plumes in North America gives the wider view. How often was a plume more than 500 m above the boundary layer? Using its median, most frequent or mean height gave answers from 4 to 12%, depending on the year and the statistic. For the *highest* point the figure was 15 to 28% [[5]](#martin "Val Martin et al. (2010) · p. 1491, p. 1498, Table 1, and p. 1499, Table 2 · Percentages of digitized plumes from 2002 and 2004–2007. The overpass was at 11:00–14:00 local time and pyrocumulus was excluded."). These are percentages of *plumes*, seen around midday, and not of smoke mass. They cannot be set against the 85%.

<a id="theory-13.2.2-p5"></a>
And some smoke may never join the plume. At prescribed fires in North Carolina, Burling and others sampled gases from an aircraft and also at ground level, where stumps, litter and shrubs smoldered and their smoke was not lofted. The authors say that the split between the two is hard to determine, and that drier wildfire fuels may change how much smolders [[6]](#burling "Burling et al. (2011) · pp. 12209–12211 · Lofted and unlofted smoke from prescribed fires. The ground instrument measured gases, not particles."). So we keep a low share in our example, and we have to invent its size.

### When clouds take over

<a id="theory-13.2.2-p21"></a>
What about the smoke at the other extreme, high above the fire? Our dry parcel had only its own warmth. If a plume rises far enough for its water vapor to condense, [the vapor gives up heat](../thermodynamics/hydrostatic-balance.md#theory-1.4.3) and the plume can gain lift that the dry table leaves out. In British Columbia and Washington State, Peterson and colleagues identified five fire-driven thunderstorms beginning between 21:00 UTC on 12 August 2017 and 00:30 UTC on 13 August. A satellite lidar passed at 10:45 UTC on 13 August, about eight hours after the updrafts had ended. It found smoke and ice at least 1 km above the base of the stratosphere [[7]](#peterson "Peterson et al. (2018) · p. 2 · Five storms from 21:00 UTC on 12 August to 00:30 UTC on 13 August, and the lidar pass at 10:45 UTC on 13 August, described in the text.").

<a id="theory-13.2.2-p22"></a>
The storms were over, yet the smoke kept rising. From 14 to 24 August the center of a vortex carrying smoke went from 12 to 17 km [[8]](#lestrelin "Lestrelin et al. (2021) · p. 7120 · Height of the vortex center tracked through changes in potential vorticity and ozone, and the open question of how much smoke crossed the tropopause directly.").

<a id="theory-13.2.2-p32"></a>
In a model, smoke stalled at 14 to 15 km when the researchers switched off heating by sunlight. They came close to the observed rise when they included that heating and spread the emissions over a wider area [[9]](#das "Das et al. (2021) · p. 12076 · Passive and radiatively active smoke in a climate model with prescribed injection."). So keep the clock in view. The first step took hours and was driven by storms. The second took days. How much smoke each step carried into the stratosphere is still debated [[8]](#lestrelin "Lestrelin et al. (2021) · p. 7120 · Direct injection without large radiative heating is called equally plausible."). And none of these heights tells us how much smoke stayed near the ground. For a second fire record, follow [the top of an Australian smoke patch and the center of the rotating air](stratospheric-layers.md#theory-15.3.2-p1). How far apart were they by the end?

### From the fire to the air above you

<a id="theory-13.2.2-p6"></a>
Can we use the injection profile as the column over a town downwind? The shapes would match if every height contributed in the same proportion, with no vertical redistribution, loss or change of ground elevation on the way. On the way, [turbulence spreads the smoke](plume-dispersion.md#theory-7.3.2-p3) and winds differ with height. They carry the layers apart and bring in smoke of [another age or from another fire](air-mass-histories.md). Turn this around and the warning is the same. A layer seen at 4 km over Maryland does not tell us how high the plume rose at the fire.

<a id="theory-13.2.2-p7"></a>
Start afresh at the town. Hold the density of the air constant. That makes equal volumes of air count equally when we mix them. In a deep layer the denser air near the ground would carry more smoke per cubic meter than the air above for the same mass of smoke per kilogram of air. Let no smoke enter or leave the column, and leave the air above the growing mixed layer undisturbed. Let $c(z)$ be the smoke there at height $z$ before mixing, in µg/m³ above background. During the day the warm ground stirs the air from below, up to a height $h$. Let $S(h)$ be the smoke that began below $h$, in µg per square meter of ground. Spread it evenly through that depth and you have the concentration at the ground, $C$,

<a id="theory-13.2.2-eq2"></a>
[Equation 13.2.2.2](#theory-13.2.2-eq2) · Smoke the mixed layer has reached

$$
\begin{aligned}
S(h)&=\int_0^h c(z)\,dz ,\\
C(h)&=\frac{S(h)}{h} .
\end{aligned}
$$

<a id="theory-13.2.2-p8"></a>
At the fire, the rising plume drew air in from the sides. Here sunlight warms the ground, and the growing mixed layer draws air in from above. [Both processes are entrainment](boundary-layer.md#theory-7.2.3-p3). [Stable air above the mixed layer](boundary-layer.md#theory-7.2.3-p5) can act as a lid [[3]](#stull "Stull (2017) · p. 690, §18.2.1, and p. 694, §18.4.2.1 · The capping inversion as a lid, and thermals that mix pollutants through the mixed layer.").

### Two columns at the same mixing depth, fourfold difference at the ground

<a id="theory-13.2.2-p9"></a>
Now keep both edges of the upper layer fixed and change the share near the ground. These two invented columns each hold 12 mg of smoke over every square meter, and in each the smoke ends at 1500 m. Column A keeps 10% of it in the lowest 300 m, and column B keeps 40%. The rest lies between 900 and 1500 m, with clear air between. Smoke is even within each layer.

<a id="theory-13.2.2-fig1"></a>
![Three panels share one height scale, from the ground to 2500 meters, and one concentration scale, from 0 to 20 micrograms per cubic meter. The first two show calculated smoke columns before mixing. Both hold 12 milligrams per square meter and end at 1500 meters. Each has a low layer from 0 to 300 meters and an upper layer from 900 to 1500 meters, with clear air between. Column A holds 10 percent in the low layer, at 4 micrograms per cubic meter, and 90 percent aloft, at 18. Column B holds 40 percent low, at 16, and 60 percent aloft, at 12. The third panel shows the smoke at the ground after mixing up to each height. As mixing deepens from 300 to 900 meters, A falls from 4 to 1.3 and B from 16 to 5.3. From 900 to 1500 meters both rise, through 5.5 and 7 at 1200 meters, and meet at 8. Above 1500 meters they fall together, to 5 at 2400 meters.](../../images/plume-rise/charts.svg)

**Figure 13.2.2.1.** Two made-up smoke columns hold the same 12 mg/m² and end at the same height, 1500 m. On the left, column A matches the left pair in the knowledge graph. It keeps 10% of its smoke in the lowest 300 m and column B in the middle keeps 40%. The areas show the smoke, so the areas of A and B are equal. Right, the smoke at the ground once air has mixed evenly up to each height. Read this panel from the bottom up. The heights are not times.

<a id="theory-13.2.2-p10"></a>
At a mixing depth of 300 m, B has four times the ground smoke of A, 16 against 4 µg/m³. The total smoke and the top gave no hint of that difference. Add a steady background of 8 µg/m³ at every height in both columns. The monitor now reads 24 against 12 µg/m³, only twice as much.

Set the background aside and let mixing deepen. Up to 900 m it takes in clean air and both values fall. Column A drops to 1.3 µg/m³, with nine tenths of its smoke still overhead. Beyond 900 m, smokier air joins and both values rise. By 1500 m all the smoke is mixed in, and the columns agree at 8. After that, deeper mixing thins them alike. A reading taken now can no longer tell A from B.

<a id="theory-13.2.2-p11"></a>
While $h$ is inside the upper layer, you can do the sum by hand. Let $S_\text{all}$ be the total smoke per square meter (12 mg/m², or 12,000 µg/m²) and $f$ the low share. The upper layer runs from $z_\text{base}$ to $z_\text{top}$. The mixed layer holds all the low smoke and the part of the upper layer that it overlaps,

<a id="theory-13.2.2-eq3"></a>
[Equation 13.2.2.3](#theory-13.2.2-eq3) · Low smoke plus the overlap

$$
\begin{aligned}
\frac{h C(h)}{S_\text{all}} &= f \\
&+ (1-f)\,\frac{h-z_\text{base}}{z_\text{top}-z_\text{base}} .
\end{aligned}
$$

<a id="theory-13.2.2-p12"></a>
The left side is the share of all the smoke that mixing has reached. At 1200 m, mixing has reached halfway through the upper layer. The unlabeled points on the right show this case. Column A then has 1.2 + 5.4 = 6.6 mg/m² spread through 1200 m, or 5.5 µg/m³. Between the low layer and $z_\text{base}$ the overlap is zero. Above $z_\text{top}$ it is one. Below 300 m, only part of the low layer has mixed. Its smoke is already uniform, so the ground value stays at 4 in A and 16 µg/m³ in B.

### When does deeper mixing raise the ground concentration?

<a id="theory-13.2.2-p14"></a>
For one small increase in depth, compare the next slice of air with the air already mixed. If it is smokier, the ground value rises. If it is cleaner, the value falls. The first dip on the right of the map comes from taking in clean air on the way to the smoke. [The same rule](boundary-layer.md#theory-7.2.3-p21) held for the morning mixed layer in §7.2.

<a id="theory-13.2.2-p13"></a>
To predict the change from 300 to 900 m, compare the **average** smoke in the added 600 m with the starting concentration. Try this with the two pairs in the [knowledge graph](#theory-13.2-fig2). Both start at 4 µg/m³, with 10% of the 12 mg/m² spread evenly through the lowest 300 m. The left pair is column A. Mixing to 900 m only touches the base of its upper layer and gives 1.33 µg/m³. In the right pair the same upper layer lies 300 m lower, from 600 to 1200 m. The added air averages 9 µg/m³, half clear air and half smoke at 18 µg/m³. That exceeds the starting 4 µg/m³. Mixing to 900 m takes in half the upper layer, and the ground concentration is 6.6 mg/m² divided by 900 m, or 7.33 µg/m³. It first fell to 2 µg/m³ at 600 m before rising past the starting value of 4.

Now return to columns A and B. Start at the base of the uniform upper layer. As mixing grows through it, the ground concentration rises above its value at the base only if the low share is [smaller than $z_\text{base}/z_\text{top}$](#theory-13.2.2-eq6). For A and B that limit is 900/1500, or 60%, and both lie below it. At exactly 60% the ground would stay at 8 µg/m³ all through the upper layer. Change the starting height and the answer can change. In B the rise from 5.3 to 8 µg/m³ after 900 m still leaves us well below the 16 we had at 300 m.

**Make a prediction.** Put 80% low. As mixing deepens from 900 to 1500 m, more smoke joins. Must the ground concentration rise?

The added 600 m holds just 2.4 mg/m², or 4 µg/m³. That is less than the 10.7 µg/m³ we started with at 900 m. The ground concentration falls to 8 µg/m³.

<details class="theory-proof">
<summary>Show full derivation · The sign of the change</summary>

<a id="theory-13.2.2-p15"></a>
Let the mixed layer grow from $h_0$ to $h_1$. Write $C_0$ and $C_1$ for its initial and final concentrations, and $\bar c$ for the mean concentration of the air added. Per square meter, the smoke in the deeper layer is the original amount plus the smoke in the new air. Subtract $h_1 C_0$ from both sides of the first line and divide by $h_1$ to get the second,

<a id="theory-13.2.2-eq4" tabindex="-1"></a>
[Equation 13.2.2.4](#theory-13.2.2-eq4) · Change over a whole interval

$$
\begin{aligned}
h_1 C_1 &= h_0 C_0 + (h_1\!-\!h_0)\bar c ,\\
C_1-C_0 &= \frac{h_1-h_0}{h_1}(\bar c-C_0) .
\end{aligned}
$$

For the right pair in the map, the added air makes up two thirds of the final depth. The gain is two thirds of $9-4$, or 3.33 µg/m³.

Now raise $h$ by a small step. The smoke below it grows at the rate $S'(h)=c(h)$, where $c(h)$ is the smoke just above the mixed layer. Differentiate Equation 13.2.2.2,

<a id="theory-13.2.2-eq5" tabindex="-1"></a>
[Equation 13.2.2.5](#theory-13.2.2-eq5) · Change at the ground as mixing deepens

$$
\begin{aligned}
\frac{dC}{dh}&=\frac{c(h)}{h}-\frac{S(h)}{h^2}\\
&=\frac{c(h)-C(h)}{h} .
\end{aligned}
$$

At the edge of a layer $c$ jumps, so take the value above the edge for growth. For column A at 900 m, $c=18$ and $C=4/3$ µg/m³, and the slope just above the edge is (18 − 4/3)/900, about 0.0185 µg/m³ per meter. Just below it, $c=0$ and the slope is about −0.00148 µg/m³ per meter. These are local rates. For a finite step compare the average concentration in the entire added layer with the initial mixed value.

<a id="theory-13.2.2-p16"></a>
At $z_\text{base}$ the ground has $C=f S_\text{all}/z_\text{base}$. The upper layer holds $(1-f)S_\text{all}$ in the depth $z_\text{top}-z_\text{base}$. The ground value rises if the second concentration exceeds the first,

<a id="theory-13.2.2-eq6" tabindex="-1"></a>
[Equation 13.2.2.6](#theory-13.2.2-eq6) · Condition for a rise from the base through a uniform layer

$$
\begin{aligned}
\frac{1-f}{z_\text{top}-z_\text{base}}&>\frac{f}{z_\text{base}}\\
\Longleftrightarrow\quad f&<\frac{z_\text{base}}{z_\text{top}} .
\end{aligned}
$$

As the layer mixes in, $C$ moves towards the upper concentration but does not pass it, so the sign holds up to $z_\text{top}$. Only the total mass below the base matters for this test. The clear gap explains the earlier fall in A and B. The test still works if the layers touch.

<a id="theory-13.2.2-p17"></a>
Check the limits. With $f=0$ the ground has no smoke until $h$ passes $z_\text{base}$, however much is overhead. With $f=1$ all the smoke lies in the lowest 300 m. Its concentration stays constant up to 300 m and then falls. Once $h\ge z_\text{top}$, $C=S_\text{all}/h$ for every $f$. At each step the smoke mixed below $h$ and the smoke untouched above it add up to 12 mg/m².

</details>

<a id="theory-13.2.2-p18"></a>
Return to column A, with 10% low. The code uses the upper layer’s thickness in meters and rounds the output to one decimal place, so 1.33 appears as 1.3. Give `ground` a mixing height `h` in meters, greater than zero. It returns the smoke above background in µg/m³.

```python
total = 12000  # µg/m²
low = 0.10
low_top = 300
base = 900
thickness = 600


def ground(h):
    lower = h / low_top
    lower = min(lower, 1)
    upper = h - base
    upper /= thickness
    upper = max(0, upper)
    upper = min(1, upper)
    share = low * lower
    share += (1 - low) * upper
    return total * share / h


for h in (300, 900, 1200,
          1500, 2400):
    print(h, round(ground(h),
                   1))
```

```text
300 4.0
900 1.3
1200 5.5
1500 8.0
2400 5.0
```

<a id="theory-13.2.2-p19"></a>
Before you change `low` to `0.40`, work out 1200 m by hand. The low layer holds 4.8 mg/m² and half of the upper layer 3.6. Together that is 8.4 mg/m² in 1200 m, or 7.0 µg/m³. The five lines become 16, 5.3, 7, 8 and 5. Only the first three change. To try the right pair in the map, restore `low = 0.10` and set `base = 600`. The thickness stays at 600 m. At 900 m you should get 7.3 µg/m³.

<a id="theory-13.2.2-p20"></a>
Use this calculation only while the mixed layer grows. When the ground cools in the evening the mixed layer shrinks, but the smoke does not climb back to where it was. Some of it [stays overhead](boundary-layer.md#theory-7.2.3-p21), ready for the next morning.

### Back to Beltsville

<a id="theory-13.2.2-p23"></a>
In our calculation the mixed layer rose toward stationary smoke. At Beltsville on 6 June the smoke itself appeared to come lower. Did the two meet before the monitor reading rose? Put the record in order [[1]](#karle "Karle et al. (2025) · p. 6735 and p. 6737, Fig. 6 · Layer heights at 00:00, about 10:00 and 15:00 UTC, and about 40 µg/m³ late on 6 June, from the text. The other PM2.5 values are our readings of the curve. The zero of the height axis is not stated."). Times are UTC, four hours ahead of Maryland local time. The paper gives neither the height reference nor the PM₂.₅ averaging interval, so treat plotted values as approximate.

| UTC | Smoke layer seen by the lidar | Surface PM₂.₅ (µg/m³) |
| --- | --- | ---: |
| 00:00 | near 4 km | about 3 |
| 10:00 | crossing 2 km | about 6 to 8 |
| 15:00 | below 1 km | about 35 |
| late | not listed | 30 to 36 on the plot, about 40 in the text |

<a id="theory-13.2.2-p24"></a>
The smoke signal came lower, and the main climb at the ground began after 12:00. The lidar also received more scattered light from below 500 m. Karle and colleagues interpret this as smoke meeting the mixed layer and being drawn down into it. Calculated air paths suggested sinking, and surface winds below 0.2 m/s would have let smoke accumulate [[1]](#karle "Karle et al. (2025) · p. 6735 and Fig. 6 · Lower-level backscatter, estimated boundary-layer height, trajectories and weak surface winds."). Mixing from above fits all of this, but the record does not settle when contact began. The authors estimated mixing heights from the lidar signal. Nor does a sinking signal prove sinking air. To a lidar looking straight up, a sloping layer drifting past can look the same.

<a id="theory-13.2.2-p30"></a>
Did stable air separate the smoke from the ground that morning? At Sterling, Virginia, about 50 km away, a weather balloon launched at 11:07 UTC measured 11.6 °C at 88 m and 17.9 °C at 430 m, both above sea level [[10]](#igra "Durre et al. (2016) · IGRA 2.2, station USM00072403, nominal 12 UTC on 6 June 2023, release 11:07 UTC · Temperature at two geopotential heights above mean sea level."). This inversion resists mixing, so stable air was present in the region shortly before the main climb. The balloon cannot tell us the mixing depth at the monitor or when mixing reached the smoke.

<a id="theory-13.2.2-p26"></a>
How much smoke would the climb require? Suppose smoke alone added 30 µg/m³ throughout a mixed layer with a fixed depth of 1 km. That takes an extra 30 mg over each square meter, two and a half times the entire smoke mass per area in our example. We cannot check whether the layer overhead held that much. The lidar signal shows where the smoke was, but not how many milligrams. The monitor measured all fine particles, whatever their source.

<a id="theory-13.2.2-p25"></a>
The smoke could also have arrived sideways, already within the mixed layer. The authors suspect that this happened later in June. At Beltsville, PM₂.₅ exceeded 130 µg/m³ by 18:00 UTC on 29 June, yet the lidar showed no distinct smoke layer between 3 and 6 km. From air trajectories, they inferred that smoke had mixed down upwind [[1]](#karle "Karle et al. (2025) · p. 6740 · The episode of 28 June to 1 July, with no elevated layer in the depolarization signal."). Our closed column lets nothing in from the side. What measurements could distinguish these paths on 6 June?

| Measure | What it would tell you |
| --- | --- |
| Mixing height and smoke height over the monitor, hour by hour | Whether they met before the reading rose. If the reading rose first, something else began the rise. |
| Winds at several heights, and a chemical marker of smoke at the monitor and upwind | Whether smoke came from the side. An earlier rise upwind, with a delay that matches the wind speed, would favor it. |
| Smoke mass at each height, before and after | Whether the loss overhead matches the gain in the mixed layer, both in mg/m². |

### What a low reading means

<a id="theory-13.2.2-p27"></a>
A large fire can leave little immediate signal at the ground when most of its smoke lies above the mixed air. What matters is how much smoke the mixed air holds, from below and from overhead, and how deep that air is. In the right pair of the [knowledge graph](#theory-13.2-fig2), after mixing to 900 m, the low smoke supplies 1.33 µg/m³ and the smoke from overhead supplies 6.00 µg/m³. Together they make 7.33 µg/m³. The fire’s size and the plume’s top settle none of this. A low reading can also mean that the wind carried the smoke past you. An [optical depth](../measurements/column-representativeness.md#theory-10.4-p1) measures extinction through the column. A lidar locates layers. Identifying smoke takes additional evidence.

> Ask three questions in order. At what heights did the smoke leave the plume? Where is it now, over this place? Has the mixed air reached it? One reading at the ground answers none of them alone.

<a id="theory-13.2.2-p28"></a>
Particula does not predict how high a fire sends its smoke. It can read [lidar layers and profiles](../../guide/data-model/earthdata.md#vertical-profiles-and-layers) from satellites and aircraft. Check their units, height reference and time before you compare them with a monitor.

<a id="theory-13.2.2-p29"></a>
We kept every gram of smoke and let only its height and dilution change. Smoke that spends days overhead also ages. Vapors leave the particles, and new material forms on them. When particle mass per cubic meter falls, [how much of the fall can dilution alone explain?](smoke-aging.md#theory-13.3.1)

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="karle"></a>
[1] N. N. Karle, R. K. Sakai, R. D. Rossi and others (2025). Vertical profiling of Canadian wildfire smoke in the Baltimore-Washington Corridor – interactions with the planetary boundary layer and impact on surface air quality. *Atmospheric Measurement Techniques* 18, 6727–6746. [doi:10.5194/amt-18-6727-2025](https://doi.org/10.5194/amt-18-6727-2025), CC BY 4.0. P. 6735; p. 6737, Fig. 6; p. 6740. Return to [the opening](#theory-13.2-p1), [the table](#theory-13.2.2-p23), [the evidence for mixing](#theory-13.2.2-p24) or [the end of June](#theory-13.2.2-p25).

<a id="briggs"></a>
[2] G. A. Briggs (1969). *Plume Rise*. AEC Critical Review Series, TID-25075. [Copy at OSTI](https://www.osti.gov/servlets/purl/4743102). Pp. 8, 10, 31–32 and 51–53, Eq. 5.5 and Table 5.2. Return to [entrainment](#theory-13.2.1-p1), [settling back](#theory-13.2.1-p7) or [the test on chimneys](#theory-13.2.1-p8).

<a id="stull"></a>
[3] R. Stull (2017). *Practical Meteorology: An Algebra-based Survey of Atmospheric Science*, version 1.02b. University of British Columbia. Pp. 135–137, Eqs. 5.3a–d; p. 690; p. 694. Return to [buoyancy](#theory-13.2.1-p3), [inertia](#theory-13.2.1-p7) or [the lid](#theory-13.2.2-p8).

<a id="ye"></a>
[4] X. Ye, P. E. Saide, J. Hair and others (2022). Assessing vertical allocation of wildfire smoke emissions using observational constraints from airborne lidar in the western U.S. *Journal of Geophysical Research: Atmospheres* 127, e2022JD036808. [doi:10.1029/2022JD036808](https://doi.org/10.1029/2022JD036808). Sections 2.1, 2.4, 3.2 and 5, Table 1. Return to [the shares aloft](#theory-13.2.2-p3) or [their limits](#theory-13.2.2-p4).

<a id="martin"></a>
[5] M. Val Martin, J. A. Logan, R. A. Kahn and others (2010). Smoke injection heights from fires in North America: analysis of 5 years of satellite observations. *Atmospheric Chemistry and Physics* 10, 1491–1510. [doi:10.5194/acp-10-1491-2010](https://doi.org/10.5194/acp-10-1491-2010). P. 1491 and pp. 1498–1499, Tables 1 and 2. Return to [the survey of plumes](#theory-13.2.2-p31).

<a id="burling"></a>
[6] I. R. Burling, R. J. Yokelson, S. K. Akagi and others (2011). Airborne and ground-based measurements of the trace gases and particles emitted by prescribed fires in the United States. *Atmospheric Chemistry and Physics* 11, 12197–12216. [doi:10.5194/acp-11-12197-2011](https://doi.org/10.5194/acp-11-12197-2011). Pp. 12209–12211. Return to [smoke left near the ground](#theory-13.2.2-p5).

<a id="peterson"></a>
[7] D. A. Peterson, J. R. Campbell, E. J. Hyer and others (2018). Wildfire-driven thunderstorms cause a volcano-like stratospheric injection of smoke. *npj Climate and Atmospheric Science* 1, 30. [doi:10.1038/s41612-018-0039-3](https://doi.org/10.1038/s41612-018-0039-3). P. 2. Return to [the storms](#theory-13.2.2-p21).

<a id="lestrelin"></a>
[8] H. Lestrelin, B. Legras, A. Podglajen and M. Salihoglu (2021). Smoke-charged vortices in the stratosphere generated by wildfires and their behaviour in both hemispheres: comparing Australia 2020 to Canada 2017. *Atmospheric Chemistry and Physics* 21, 7113–7134. [doi:10.5194/acp-21-7113-2021](https://doi.org/10.5194/acp-21-7113-2021). P. 7120. Return to [the later rise](#theory-13.2.2-p22) or [the competing explanations](#theory-13.2.2-p32).

<a id="das"></a>
[9] S. Das, P. R. Colarco, L. D. Oman and others (2021). The long-term transport and radiative impacts of the 2017 British Columbia pyrocumulonimbus smoke aerosols in the stratosphere. *Atmospheric Chemistry and Physics* 21, 12069–12090. [doi:10.5194/acp-21-12069-2021](https://doi.org/10.5194/acp-21-12069-2021). P. 12076. Return to [the model comparison](#theory-13.2.2-p32).

<a id="igra"></a>
[10] I. Durre, X. Yin, R. S. Vose and others (2016). *Integrated Global Radiosonde Archive (IGRA), Version 2*. NOAA National Centers for Environmental Information. [doi:10.7289/V5X63K0Q](https://doi.org/10.7289/V5X63K0Q). Version 2.2, station USM00072403, 6 June 2023, nominal 12 UTC, accessed 26 December 2026. Return to [the regional sounding](#theory-13.2.2-p30).
