---
theorySection: true
theorySymbols:
  J: local-downward-transfer@theory-17.1.1-p6
  T: local-record-length@theory-17.1.1-p6
  A: local-canopy-air-store@theory-17.1.1-p8
  Q: local-surface-gain@theory-17.1.1-p8
  M: local-surface-stock@theory-17.1.1-p8
  t: local-time@theory-17.1.1-p6
  q: local-landing-rate@theory-17.1.1-p11
  s: local-leaf-to-soil-rate@theory-17.1.1-p11
  m: local-one-sided-leaf-load@theory-17.1.1-p14
  L: local-leaf-area-index@theory-17.1.1-p14
  f: local-leaf-share@theory-17.1.2-p2
  r: local-shedding-rate@theory-17.1.2-p3
  p: local-washed-fraction@theory-17.1.2-p6
  W: local-washed-mass@theory-17.1.2-p6
  D: local-leaf-stock-difference@theory-17.1.2-p42
  k: local-wash-number@theory-17.1.2-p12
description: Follow particles from a flux above a crop to the leaves and soil, and see why equal flux records can leave unequal amounts on the leaves.
---

# 17.1 The canopy as a receiving surface

<a id="theory-17.1"></a>
<a id="theory-17.1-fig1"></a>
![Two identical crop plants receive the same ten-day particle influx. The amounts shown are the stocks on day 10. Without rain, 9.5 mg per square metre of ground remains on the leaves. With rain on day 8, 5.2 mg remains, and more of the deposit lies in the soil. Five dashed rings show the difference in mass left on the two crops on day 10.](../../images/canopy-exchange/toc.svg)

<a id="theory-17.1-p1"></a>
Two fields of the same crop stand under the same air. The *canopy* is the cover of leaves and stems above the ground. For ten days, instruments above each field record the same net *flux*. That is the mass of particles going down through each square metre of a level plane, minus the mass coming back up, in a given time. If 3 mg goes down and 1 mg comes up through one square metre in two days, the mean net flux is 1 mg per m² per day. One field stays dry. On the other, a short rain falls at the end of day 8. Call the mass on the leaves at a given moment, per square metre of ground, the *leaf stock*. On day 10 it is 9.53 mg in the dry field and 5.20 mg in the washed one.

<a id="theory-17.1-p5"></a>
Both flux records are correct, and they are identical. Can a flux above the crop identify the amount retained on leaves? No. The rain moved particles from the leaves to the soil, below the instruments. In these fields the flux still tells us what the leaves and the soil gained together, once we allow for the change in airborne mass below the plane.

<a id="theory-17.1-p2"></a>
Both fields and their budgets are invented. No particles blow in or out through the sides, and none form or vanish below the plane. Both fields receive the same net input at a steady rate, starting with clean leaves, and in the soil we count only new deposits. The rain falls once, brings no particles of its own and washes some off the leaves. Even in dry weather particles come loose from leaves. We call this *shedding*. All particles shed or washed from leaves stay in the soil, so nothing returns to the air, runs off or leaches away. Measurements from real maize and forage grass come later, with their sources. They test parts of the argument, and none of them supplies an input to the example.

## Knowledge graph

<a id="theory-17.1-fig2"></a>
<img src="../../images/canopy-exchange/graph.svg" width="440" alt="A map links four groups: air, weather, a field with leaf and soil stocks, and a choice of area. All stocks are for day 10, in milligrams per square metre of ground. In the air group, a net 17.28 crosses a plane above the crop in 10 days, and the air below the plane gains 0.01. The remaining 17.27 reaches the surfaces of each field. In both fields 70 percent of it first lands on leaves and 30 percent on soil. The field is drawn twice. Kept dry, it ends with 9.53 on leaves and 7.74 on soil, after 2.55 was shed with a 14-day half-life. With rain on day 8, it ends with 5.20 on leaves and 12.07 on soil, after 6.89 was shed or washed. Both pairs add to 17.27. The weather group links to the leaves, where rain washes off 60 percent of the leaf stock present just before it starts. If the rain waits until day 10, 3.81 stays on the leaves. A link between weather and the plane is broken by a double slash, because in this example the rain leaves the net flux at the plane unchanged. The area group is linked to the dry leaves. It gives their mass as 9.53 per square metre of ground, 3.18 per square metre of leaf counting one side, and 1.59 counting both sides. Leaf and soil amounts add up on a common area." />

<a id="theory-17.1-p3"></a>
Start between the leaves and the soil of the washed field, at the arrow marked 6.89. Over ten days the leaves shed 2.10 mg per m² of ground. The rain washed off another 4.79 mg. Together those 6.89 mg reached the soil without crossing the plane again. Now find the link broken by a double slash at the top. It says that in this example the rain leaves the net flux at the plane unchanged. The instruments above the crop miss this transfer below them.

<a id="theory-17.1-p6"></a>
Then compare the two halves of the field. Each field receives its own 17.27 mg per m² of ground, at a steady rate. Of the particles that land, 70% by mass land first on leaves and 30% on soil. Shedding has a half-life of 14 days. Of the particles on the leaves now, half would still be there after 14 dry days, and new arrivals add to that remainder. Rain removes 60% of what the leaves hold just before it starts. The leaves hold 7.99 mg just before the rain on day 8. The dry leaves reach 9.53 mg two days later. The leaf and soil stocks on day 10 differ, while each pair still adds to 17.27. The weather box also gives a third case. If the same rain waits until day 10, only 3.81 mg stays on the leaves, and we will [work out why](#theory-17.1.2-p15).

<a id="theory-17.1-p7"></a>
The gray box at the bottom asks a separate question about the dry leaves alone. Above each square metre of ground there are 3 m² of leaf, counting one side, or 6 m² counting both. The same mass therefore reads 9.53 per m² of ground, $9.53/3\approx3.18$ per m² of leaf on one side, or $9.53/6\approx1.59$ over both sides. No particle has moved. The last value averages over both faces and cannot say which face caught more.

<a id="theory-17.1-p4"></a>
In this map and in the opening picture, 20 dots stand for the 17.27 mg, so one dot is about 0.86 mg per m² of ground. Dots come only in whole numbers. The dry leaves get 11 and the washed leaves 6. The five missing dots are the gap on day 10. The rain washed off a little more than that on day 8, and we will see [why the gap shrinks](#theory-17.1.2-p7). First we need to know what the instruments above the crop have counted.

<a id="theory-17.1.1"></a>
## 17.1.1 Canopy flow and area conventions

### What does the plane see?

<a id="theory-17.1.1-p1"></a>
Our crop is 0.9 m tall, and the plane is 2 m above the ground. Wind passes over the plants and slows among them. Eddies, the swirls of turbulent air, dip into the crop, bring particles down and carry air from between the leaves back up. A particle that comes down may reach a leaf by drifting onto it, by being carried into it or by falling. It may also miss every leaf and land on the soil. All of this happens below the plane. Measurement height also matters in a forest, where the wind among the trunks can differ in direction from the wind above the treetops [[1]](#wh "Wallace & Hobbs (2006) · pp. 410–411, Fig. 9.37 · Drag in a dense forest canopy can separate the flow above the trees from the air among the trunks."). Compare the [three ways a particle reaches a fiber](../clouds/particle-capture-filtration.md#theory-6.7.1-p1). Even a particle that sticks to a leaf can come loose later.

<a id="theory-17.1.1-p2"></a>
Can the wind above the crop tell us how many particles the leaves catch? Over bare ground, the mean wind [grows with the logarithm of height](../dynamics/wind-erosion.md#theory-12.1.1-eq2). Tall plants lift that profile. Two lengths describe the lift. One is a level inside the crop from which we now measure height, the *zero plane displacement* $d$. The other is a *roughness length* $z_{0m}$, which sets how far above $d$ the extrapolated wind reaches zero. For a wide range of crops of height $h$, a handbook of crop water use estimates $d=2h/3$ and $z_{0m}=0.123h$ [[2]](#fao "Allen et al. (1998) · p. 21, Box 4 · Displacement height and momentum roughness length estimated from crop height."). Our crop then has $d=0.60$ m and $z_{0m}=0.11$ m.

<a id="theory-17.1.1-p3"></a>
Continued downward, the profile reaches zero at $d+z_{0m}=0.71$ m. That is among the leaves of a 0.9 m crop, where real air still moves. So the profile describes the air above the crop. It cannot tell us how fast air passes a leaf or how many particles the leaf catches. To find the leaf stock we must count what enters the crop and what stays there.

<a id="theory-17.1.1-p22"></a>
Above the crop the profile is still useful. Take a friction velocity of 0.3 m s⁻¹, a measure of the drag of the wind on the crop, and *neutral* air, in which heating and cooling neither stir nor calm the flow. With the von Kármán constant 0.4, the wind at the plane is $(0.3/0.4)\ln[(2-0.60)/0.11]\approx1.9$ m s⁻¹.

<a id="theory-17.1.1-p4"></a>
Air between the plants can also lag behind the air above. Over a mixed forest in Ontario, changes in the number of 62 nm particles reached a height of 2 m about two hours after they appeared at 33 m, on average through the night. Around midday the delay vanished [[3]](#gordon "Gordon et al. (2011) · p. 6782, §5.5, and Fig. 12, p. 6783 · Night-time and midday lag between 33 m and 2 m."). A crop is far shorter than a forest, so the hours do not carry over. The question does. Has a particle that crossed the plane reached a surface yet, or is it still in the air below?

### From a crossing to a gain

<a id="theory-17.1.1-p5"></a>
Which patch of ground does a flux measurement represent? The [tower near a forest edge](../dynamics/surface-contrasts.md#theory-7.5.2-p10) samples air shaped by the surfaces upwind. For the crop budget, imagine a box standing on one square metre of ground, with its lid at the plane. Particles enter through the lid. Some particles were already in the air when the record began. To find what the surfaces gained, take the net input through the lid and subtract the *increase* in airborne mass below it. If the air loses particles, that loss can feed the surfaces too.

<a id="theory-17.1.1-p6"></a>
Let $J$ be the net downward transfer through the lid, in mg per m² of ground per day. “Net” means everything that went down minus everything that came up, whether eddies carried it or it fell. Let $t$ be the time since the start and $T$ the length of the record, here 10 days. The air at the lid holds 10 µg of particles per m³, and we let them move down at a net 2 mm s⁻¹. This speed already includes settling. It is the total downward flux divided by the concentration at the lid. The product is 20 ng m⁻² s⁻¹. A day has 86,400 s, so $J=1.728$ mg m⁻² d⁻¹, and ten days bring 17.28 mg per m² of ground.

<a id="theory-17.1.1-p7"></a>
Meanwhile the air in the box has become a little dirtier. The concentration at the lid stays at 10 µg m⁻³. What fills the box is a different number, the mean concentration of the 2 m column below the lid. Let that column mean rise from 3 to 8 µg m⁻³ over the ten days. The rise of 5 µg m⁻³ over 2 m is 10 µg, or 0.010 mg, above each square metre. Subtract it, and 17.27 mg has reached the leaves and the soil.

<a id="theory-17.1.1-p8"></a>
Write $A$ for the mass in the air below the lid, $M_\text{leaf}$ for the mass on leaves and $M_\text{soil}$ for the mass on soil, all in mg per m² of ground. A $\Delta$ marks a change from start to end. If nothing enters or leaves through the sides of the box, and particles neither form nor vanish inside it, the gain $Q$ of all surfaces is

<a id="theory-17.1.1-eq1"></a>
[Equation 17.1.1.1](#theory-17.1.1-eq1)

$$
Q=\int_0^T J\,dt-\Delta A=\Delta M_\text{leaf}+\Delta M_\text{soil}.
$$

<a id="theory-17.1.1-p9"></a>
Here $17.28-0.01=17.27$ mg per m² of ground. Start instead with the [upward turbulent flux](../measurements/turbulent-fluxes.md#theory-10.34.1-p2) $F$. Use mass for the same particle size at the same height, with zero mean vertical air motion. If $v_s$ is the downward settling speed in m s⁻¹ and $c$ the mean mass concentration in mg m⁻³, then $J=-F+v_s c$ with both fluxes in mg m⁻² s⁻¹. Multiply the flux per second by 86,400 s per day. Here $0.000020\times86{,}400=1.728$ mg m⁻² d⁻¹. Even in still air, $F=0$ and settling brings particles in.

<a id="theory-17.1.1-p25"></a>
The [tower budget](../measurements/turbulent-fluxes.md#theory-10.34.2-p2) neglects settling. To use it here, replace the upward turbulent flux $F$ by $F-v_s c$ and keep the storage term. Use the expression unchanged only when settling is negligible or the supplied upward flux already includes it. With closed sides and no formation or loss in the air, the net source $S$ in that budget is the rate at which the surfaces give up mass minus the rate at which they take it in. In matching units the surface gain is $Q=-\int_0^T S\,dt$. If leaves give particles back, their [gross uptake](../clouds/dry-deposition.md#theory-6.5.1-p3) can exceed their net gain. We have also neglected capture by stems and ears. If they retain appreciable mass, give them a stock of their own on the right-hand side.

<a id="theory-17.1.1-p10"></a>
Two things are missing from the right-hand side. There is no term for a particle that falls from a leaf to the soil, because $M_\text{leaf}$ loses what $M_\text{soil}$ gains. The [balance of each stock](#theory-17.1.1-p11), in Equations 17.1.1.2 and 17.1.1.3 of the derivation, shows why that transfer cancels. And nothing says how $Q$ is split. If the leaves started clean and the soil stock cannot fall, the leaves may hold anything from 0 to 17.27 mg. Under those two conditions the ceiling on the leaf stock is $Q$, the net input minus the change in airborne mass. The flux alone is not the ceiling.

<details class="theory-proof">
<summary>Show full derivation · Three stocks and one lid</summary>

<a id="theory-17.1.1-p11"></a>
Between instantaneous washes, give each stock its own budget. Let $q_\text{leaf}$ and $q_\text{soil}$ be the rates at which particles from the air land on leaves and on soil. Let $s$ be the rate at which particles move from leaves to soil, without joining the airborne stock. All are in mg per m² of ground per day. In this example nothing returns from a surface to the air, so every landing is a first landing.

<a id="theory-17.1.1-eq2" tabindex="-1"></a>
[Equation 17.1.1.2](#theory-17.1.1-eq2) · Air, leaves and soil

$$
\begin{aligned}
\frac{dA}{dt}&=J-q_\text{leaf}-q_\text{soil},\\
\frac{dM_\text{leaf}}{dt}&=q_\text{leaf}-s,\\
\frac{dM_\text{soil}}{dt}&=q_\text{soil}+s.\rule[-1em]{0pt}{1em}
\end{aligned}
$$

<a id="theory-17.1.1-p12"></a>
Add the three lines. Both landing rates cancel, and so does $s$.

<a id="theory-17.1.1-eq3" tabindex="-1"></a>
[Equation 17.1.1.3](#theory-17.1.1-eq3) · The sum

$$
\frac{d}{dt}\left(A+M_\text{leaf}+M_\text{soil}\right)=J.
$$

<a id="theory-17.1.1-p13"></a>
An instantaneous wash takes a mass out of the leaf stock and puts the same mass into the soil stock. The sum does not jump, so we can integrate straight through it from 0 to $T$. Move $\Delta A$ to the other side to recover [Equation 17.1.1.1](#theory-17.1.1-eq1). If particles do return to the air, subtract that rate from the leaf or soil line and add it to the air line. The landing rates must then count *every* landing, including repeats. Follow one unit that starts on a leaf, is blown into the air and comes down on the soil without crossing the lid. The leaves lose one unit, the soil gains one and the air ends as it began. The return and the second landing both cancel in the sum. The equation still gives the *net* gain of the surfaces, but it no longer gives what first landed on them. We return to this [below](#theory-17.1.2-p21).

</details>

### One deposit, three areas

<a id="theory-17.1.1-p14"></a>
So far every mass belongs to a square metre of ground. For a field average, count the mass on both faces of leaves that represent the whole canopy. The choice of area comes next. We keep two words apart. A *stock* $M$ is mass per square metre of ground. A *load* $m$ is mass per square metre of leaf. To convert, we need the *leaf area index* $L$, or LAI, the leaf area above each square metre of ground. By the usual crop convention, only the upper side of a leaf counts, and values of 3 to 5 are common for many mature crops [[2]](#fao "Allen et al. (1998) · p. 21 · Leaf area index counts the upper side only, with values of 3–5 for many mature crops."). We choose 3. The deposit above one square metre of ground is spread over 3 m² of leaf, so the load per one-sided leaf area is

<a id="theory-17.1.1-eq4"></a>
[Equation 17.1.1.4](#theory-17.1.1-eq4)

$$
m=\frac{M_\text{leaf}}{L}.\rule[-1em]{0pt}{1em}
$$

| Dry leaves on day 10, divided by | Area above 1 m² of ground (m²) | Mass per area (mg m⁻²) |
| --- | ---: | ---: |
| Ground | 1 | 9.53 |
| Leaf, one side | 3 | 3.18 |
| Leaf, both sides | 6 | 1.59 |

<a id="theory-17.1.1-p15"></a>
All three rows describe the same particles. Dividing by both sides does not mean that both sides are equally dirty. It gives the average. Before you compare two leaf loads, find out which area each author used. A silent switch from one side to both looks just like the loss of half the load. And before you add leaves to soil, turn the leaf load back into a stock. The soil of the dry field ends with 7.74 mg per m² of *ground*. Adding that to 3.18 mg per m² of *leaf* means nothing.

<a id="theory-17.1.1-p24"></a>
To turn a sampled load back into a stock, multiply the load on representative leaves by the one-sided LAI on the day they were picked. A load of 2 mg per m² of one-sided leaf means 6 mg per m² of ground at an LAI of 3, and 8 mg at an LAI of 4. The other way is to collect all the leaves above a known area of ground.

### Does a real crop take particles all the time?

<a id="theory-17.1.1-p16"></a>
Our $J$ points down at every moment. A real record need not. Pierre Damay measured particle fluxes above maize in south-west France, from 13 to 17 June 2007 and from 24 June to 2 July 2008, for nine particle sizes at once. Each count in the thesis is one half-hour at one size. Of 4212 such values, 1207 passed the quality checks. Of those, 491 pointed down and 716 up [[4]](#damay "Damay (2010) · pp. 93 and 126 · Dates of the two maize campaigns, 13–17 June 2007 and 24 June–2 July 2008. P. 137, Table III.10 · Sampled, validated, deposition and emission values in the two maize campaigns, Landes 1 and 4. Sums over the campaigns are ours.").

<a id="theory-17.1.1-p17"></a>
Does that make the maize a source? The counts cannot say. They give one vote to each size in each half-hour, whether the flux was weak or strong and whether the particles were light or heavy. For illustration, take two nominal diameters from the thesis, 0.0334 and 1.20 µm [[4]](#damay "Damay (2010) · p. 147, Table IV.1 · Nominal diameters for two size stages."). For spheres of equal density with those physical diameters, the mass ratio is $(1.20/0.0334)^3\approx46{,}000$. A few downward values at the large size could outweigh many upward ones at the small size, or the reverse. The nine sizes in one half-hour are also not independent, and 71% of the values were rejected. To get the sign of the mass transfer, we would have to add the signed mass flux of every size over all the time. The count shows only that upward transfer was often measured, and that a downward flux must not be taken for granted. Nor does an upward flux prove that particles left the leaves. In our terms, a change in $A$ or particles formed in the air could cause it too.

<a id="theory-17.1.1-p18"></a>
The thesis also gives a formula for deposition velocity above maize. It is a fit to the 491 downward values alone [[4]](#damay "Damay (2010) · p. 138 and pp. 144–147, Eq. IV.2 and Table IV.1 · Deposition and emission treated separately. The value counts in the table sum to the 491 deposition values."). It describes transfer when transfer is downward. Multiply it by ten days of concentration and you leave out all the upward half-hours. The result is not the net $J$ that our box needs. Our 2 mm s⁻¹ is a chosen net value and does not come from this fit.

<a id="theory-17.1.1-p23"></a>
Real records can also miss a part of $J$. Eddy covariance, which averages products of fluctuations in vertical wind and concentration, misses the steady fall of particles under their own weight. If they are large enough for that to matter, add their settling speed times their concentration, once. The $J$ in our example already includes it.

### When can we forget the air?

<a id="theory-17.1.1-p19"></a>
The sign of the flux is one question. How much stayed airborne below the plane? In ten days the air kept 0.010 mg of 17.28, less than 0.1%. Suppose the same rise of 5 µg m⁻³ came within a single hour. The lid passes only 0.072 mg in that hour, and the air keeps 14% of it. Storage matters most in short records. It is also hard to infer from the flux. At the Ontario forest, the authors tried to predict the flux from the change in stored particles. The idea held on average, but it explained little of the scatter from one interval to the next. The squared correlation was 0.05 [[3]](#gordon "Gordon et al. (2011) · p. 6782, §5.3 · Correlation between the measured flux and a flux modelled from storage."). Measure the concentration below the plane, at more than one height if you can.

<a id="theory-17.1.1-p20"></a>
The same hour shows why the ceiling needs the correction. With the air keeping 0.010 mg, the surfaces gained 0.062 mg per m² of ground. Leaves that started clean, above soil that lost nothing, hold at most $0.062/3=0.0207$ mg per m² of one-sided leaf. The uncorrected flux would give 0.024. Now reverse the change in that hour. Let the column mean *fall* from 8 to 3 µg m⁻³. The air gives up 0.010 mg, and the surfaces gain 0.082 mg per m² of ground, more than came through the lid.

<a id="theory-17.1.1-p21"></a>
The budget is now closed, and the leaf stock is still unknown. We know that 17.27 mg reached the surfaces and stayed below the plane. To find the part on the leaves, we have to follow the particles after they have passed the instruments.

<a id="theory-17.1.2"></a>
## 17.1.2 Leaf retention, fog and throughfall

### Ten dry days

<a id="theory-17.1.2-p1"></a>
Start with the dry field. Particles land on its leaves at a steady rate. Wind and rubbing shake some off again, and in our example all of these fall to the soil. Clean leaves have nothing to shed. As the stock grows, so does the loss, and the leaves gain a little less each day. The stock therefore depends on *when* the particles came as well as on how many. A particle that landed on day 1 has had nine days in which to fall. One that landed this morning is probably still there.

<a id="theory-17.1.2-p2"></a>
We need three numbers, the joint gain $Q$ and two more. The first of those is the *leaf share* $f$, the fraction of first landings on leaves. Count a bouncing particle where it first sticks, on a leaf or on the soil. Nothing returns to the air here, so first landings total $Q$. We choose $f=0.70$. So $0.70\times17.27=12.09$ mg lands on leaves and 5.18 mg on soil, per m² of ground. We also need to know when. The budget in §17.1.1 allowed any timing. From here on, the input through the lid minus the rise in airborne mass is the same every day. A sudden hour of storage like the one above would break this. The surfaces then gain at the steady rate $Q/T$, and the leaves receive $fQ/T=1.209$ mg per day.

<a id="theory-17.1.2-p3"></a>
The other is the shedding rate $r$, the fraction of the leaf stock lost per day at any instant. It is the same kind of loss as [dust leaving a solar panel](../dynamics/dust-deposition.md#theory-12.4.3-p2). We choose a half-life of 14 days, so $r=\ln 2/14=0.0495$ per day. Starting from a leaf stock $M_0$, the stock after a time $t$ is what survives of the old deposit plus what survives of the new,

<a id="theory-17.1.2-eq1"></a>
[Equation 17.1.2.1](#theory-17.1.2-eq1)

$$
M_\text{leaf}(t)=M_0e^{-rt}+\frac{fQ}{rT}\left(1-e^{-rt}\right).
$$

<a id="theory-17.1.2-p4"></a>
For clean leaves $M_0=0$. After ten days $e^{-rt}=0.60951$ to five decimal places. The stock is $(1.2089/0.04951)(1-0.60951)\approx9.53$ mg per m² of ground. Of the 12.09 mg that landed on leaves, 2.55 mg has been shed. The soil has its direct 5.18 mg plus the shed 2.55 mg, together 7.74 mg. Leaves and soil together hold 17.27 mg, as they must. We round results only for display, so rounded parts can miss a printed total by 0.01.

<a id="theory-17.1.2-p40"></a>
Timing matters even without rain. Had all 12.09 mg landed at the very start, 7.37 mg would be left. Had it landed at the very end, all 12.09 would be. For a landing rate that changes, split the record into intervals. Use each interval's own landing rate in place of $fQ/T$, let $t$ be the time elapsed within the interval, and carry the unrounded stock at its end into the next one as $M_0$.

### Rain on day 8, a smaller gap on day 10

<a id="theory-17.1.2-p5"></a>
Now the other field. Its leaves have the same history for eight days and hold 7.99 mg per m² of ground when the rain begins. We make the rain simple. It is over in an instant, brings no particles of its own and carries 60% of what is then on the leaves to the soil. What changes at the plane? Nothing. The rain moved particles that had already been counted.

<a id="theory-17.1.2-p6"></a>
Write $p$ for the washed fraction, 0.60, and $W$ for the washed mass. Then $W=0.60\times7.98559\approx4.79$ mg, and 3.19424 mg stays on the leaves. For two more days particles land as before. Use [Equation 17.1.2.1](#theory-17.1.2-eq1) again, with 3.19424 mg as $M_0$ and the elapsed time $\tau=T-t_\text{w}=2$ days since the rain at time $t_\text{w}$ in place of $t$. Leave $T$ at 10 days. It belongs to the daily landing rate $fQ/T=1.2089$ mg per m² of ground per day, which the rain does not change. With $fQ/(rT)=24.417$ mg and $e^{-r\tau}=0.90572$, the stock on day 10 is

<a id="theory-17.1.2-eq2"></a>
[Equation 17.1.2.2](#theory-17.1.2-eq2)

$$
\begin{aligned}
M_\text{washed}(T)&\approx 3.19424\times0.90572\\
&\quad+24.417\,(1-0.90572)\\
&\approx5.20\ \text{mg m}^{-2}.
\end{aligned}
$$

<a id="theory-17.1.2-p41"></a>
Keep the extra digits. A restart from the rounded 3.19 gives 5.191, which prints as 5.19.

<a id="theory-17.1.2-p7"></a>
The washed leaves lost 4.79 mg on day 8, but on day 10 they are only 4.34 mg behind. Did more mass land on the washed leaves? No. In the last two days 2.42 mg arrives on the leaves of each field. The net gains differ. The washed leaves gain 2.00 mg and the dry leaves 1.55 mg. Both shed the same fraction of their stock per day, so the dry leaves lose more, because they have more to lose. Part of the 4.79 mg would have fallen by day 10 without any rain.

<a id="theory-17.1.2-p42"></a>
So to find the gap at the end, take the mass that was washed off and ask how much of it would have survived the remaining days. Let $M_\text{dry}$ and $M_\text{washed}$ be the leaf stocks in the two fields. Write $D=M_\text{dry}-M_\text{washed}$ for their difference. The wash comes at time $t_\text{w}$, and the superscript $-$ marks the instant just before it. For one wash, with equal leaf stocks in the two fields until then, and equal landing rates and equal $r$ afterwards, the gap is

<a id="theory-17.1.2-eq3"></a>
[Equation 17.1.2.3](#theory-17.1.2-eq3)

$$
\begin{aligned}
D(T)&=W\,e^{-r(T-t_\text{w})},\\
W&=p\,M_\text{washed}(t_\text{w}^{-}).
\end{aligned}
$$

<a id="theory-17.1.2-p8"></a>
With two days left, $4.79\times0.906\approx4.34$ mg. This is the gap of five dots in the opening picture. If wet leaves caught or shed particles differently after the rain, the gap would no longer follow this equation.

<a id="theory-17.1.2-p43"></a>
What if it rains twice? Each wash takes its share of what the leaves *actually hold* when it starts. Let a first 60% wash come at the end of day 4 and keep the one on day 8. The first removes 2.63 mg. By day 8 those leaves have climbed back to 5.83 mg, not 7.99, so the second removes 3.50 mg, not 4.79. On day 10 the leaves hold 4.41 mg and the soil 12.86, still 17.27 together. The gap to the dry field is $2.63e^{-6r}+3.50e^{-2r}\approx5.12$ mg, the surviving parts of the two washes added.

<a id="theory-17.1.2-p44"></a>
And if the fields did not start equal? Go back to one wash on day 8, and give only the dry field an extra 2 mg per m² of ground on day 0. Ten days of shedding leave $2e^{-10r}=1.22$ mg of it. The dry field ends at 10.75 mg, and the gap grows from 4.34 to 5.56 mg. Only 4.34 mg of that gap comes from the rain. Someone who assumed equal starts would blame the rain for all of it. The derivation below shows how to combine unequal starts and repeated washes in Equations 17.1.2.4–6.

<details class="theory-proof">
<summary>Show full derivation · The leaf stock and the gap after a wash</summary>

<a id="theory-17.1.2-p9"></a>
Put $q_\text{leaf}=fQ/T$ and $s=rM_\text{leaf}$ into the leaf line of [Equation 17.1.1.2](#theory-17.1.1-eq2). Multiply by $e^{rt}$, so that the left side becomes one derivative, and integrate from 0 to $t$.

<a id="theory-17.1.2-eq4" tabindex="-1"></a>
[Equation 17.1.2.4](#theory-17.1.2-eq4) · Steady landing with proportional loss

$$
\begin{aligned}
\frac{dM_\text{leaf}}{dt}&=\frac{fQ}{T}-rM_\text{leaf},\\
\frac{d}{dt}\left(M_\text{leaf}e^{rt}\right)&=\frac{fQ}{T}e^{rt},\\
M_\text{leaf}e^{rt}-M_0&=\frac{fQ}{rT}\left(e^{rt}-1\right).
\end{aligned}
$$

<a id="theory-17.1.2-p10"></a>
Divide the last line by $e^{rt}$ to get [Equation 17.1.2.1](#theory-17.1.2-eq1). For a fixed time $t$, letting $r\to0$ gives $M_0+fQt/T$, plain accumulation. A short time alone does not do that for leaves that start with a deposit. At fixed $r$ the stock starts out with the slope $fQ/T-rM_0$, less than the landing rate. If $M_0=fQ/(rT)$, here 24.4 mg per m² of ground, shedding balances landing and the stock never changes.

<a id="theory-17.1.2-p11"></a>
For the gap, write the same equation for the dry and the washed leaves and subtract. Between washes the landing rate is the same for both and cancels.

<a id="theory-17.1.2-eq5" tabindex="-1"></a>
[Equation 17.1.2.5](#theory-17.1.2-eq5) · The difference only decays

$$
\frac{dD}{dt}=-rD.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.1.2-p12"></a>
Any difference, whatever its origin, therefore decays by the factor $e^{-r\tau}$ in an elapsed time $\tau$. Wash $k$ at time $t_k$ removes a fraction $p_k$ of the stock then present. The difference jumps by the mass removed, $W_k$. Follow each contribution to the end of the record and add them.

<a id="theory-17.1.2-eq6" tabindex="-1"></a>
[Equation 17.1.2.6](#theory-17.1.2-eq6) · Unequal starts and several washes

$$
\begin{aligned}
D(T)&=D(0)e^{-rT}+\sum_k W_k\,e^{-r(T-t_k)},\\
W_k&=p_k\,M_\text{washed}(t_k^{-}).\rule[-1em]{0pt}{1em}
\end{aligned}
$$

<a id="theory-17.1.2-p45"></a>
With equal starts and one wash, the initial difference $D(0)$ is zero and one term remains. That is [Equation 17.1.2.3](#theory-17.1.2-eq3). With 2 mg extra on the dry leaves at the start, the two parts are 1.219 and 4.340 mg, together 5.559. The result needs the same landing rate and the same $r$ in both fields throughout. If the landing rates differ, their difference stays on the right-hand side and feeds the gap. If the values of $r$ differ, the loss terms no longer combine into one. In either case, apply [Equation 17.1.2.1](#theory-17.1.2-eq1) to each field with its own rates and subtract.

</details>

| Day 10, mg per m² of ground | Dry | Washed on day 8 |
| --- | ---: | ---: |
| Net downward crossing | 17.28 | 17.28 |
| Increase in airborne mass | 0.01 | 0.01 |
| Landed directly on soil | 5.18 | 5.18 |
| Landed on leaves | 12.09 | 12.09 |
| Later shed from leaves to soil | 2.55 | 2.10 |
| Washed from leaves to soil | 0 | 4.79 |
| **On leaves** | **9.53** | **5.20** |
| **On soil** | **7.74** | **12.07** |
| **Leaves and soil together** | **17.27** | **17.27** |

<a id="theory-17.1.2-p13"></a>
Read the two rows for shedding and washing as moves inside the box. Each lowers the leaf stock and raises the soil stock by the same amount. Neither belongs in $Q$, and neither may be subtracted from it. The map shows the two moves in the washed field as one, 6.89 mg. The next figure changes the area. Divide only the leaf stocks by 3, and you follow the same particles per square metre of one-sided leaf area.

<a id="theory-17.1.2-fig1"></a>
![Leaf load per one-sided leaf area over ten days. Both fields share one leaf load until the wash, a gray curve from zero to 2.66 on day 8. The dry field continues as a solid blue line to 3.18 on day 10. In the washed field the load drops at the end of day 8 from 2.66 to 1.06 and then climbs along a dashed orange line to 1.73.](../../images/canopy-exchange/plot.svg)

[Figure 17.1.2.1](#theory-17.1.2-fig1) · Calculated leaf loads $m$ in the invented fields. The two fields share one *leaf load* until the wash. Their *flux records* agree for all ten days. The vertical axis is mg per m² of *one-sided leaf area*, a third of the leaf stocks in the text, the table and the first two pictures. The drop on day 8 is $2.66-1.06=1.60$, and the gap on day 10 is $3.18-1.73=1.45$.

### Run it, then move the rain

<a id="theory-17.1.2-p14"></a>
What if the same rain, removing the same 60%, came on day 2, or at the very end? Decide first which one leaves the cleanest leaves on day 10. Each row describes a separate field. The dry field has no wash. Each other field has one wash at the time shown, in days from the start. The daily supply to leaves, `leaf_supply`, stays at $fQ/T$ throughout. Try replacing the three times in the loop with `6, 6.25, 6.5`. What difference do six hours make?

```python
import math

record_days = 10.0
downward_flux = 1.728  # mg per m2 ground per day
air_storage_gain = 0.010  # mg per m2 ground
leaf_share = 0.70  # share of first landings
half_life_days = 14.0  # shedding from leaves to soil
washed_fraction = 0.60
leaf_area_index = 3.0  # m2 one-sided leaf per m2 ground
initial_leaf_stock = 0.0  # leaf stock on day 0, mg per m2 ground

surface_gain = downward_flux * record_days - air_storage_gain
leaf_supply = leaf_share * surface_gain / record_days
shedding_rate = math.log(2) / half_life_days


def grow(starting_stock, days):
    """Return leaf stock in mg per m2 ground after dry days."""
    surviving = math.exp(-shedding_rate * days)
    return (
        starting_stock * surviving
        + leaf_supply / shedding_rate * (1 - surviving)
    )


print(f"surface gain {surface_gain:.2f} mg per m2 ground")
print("wash day  washed  leaf  soil gain  per one-sided leaf")
for wash_day in (None, 2, 8, 10):
    if wash_day is None:
        washed_mass = 0.0
        leaf_stock = grow(initial_leaf_stock, record_days)
    else:
        stock_before = grow(initial_leaf_stock, wash_day)
        washed_mass = washed_fraction * stock_before
        leaf_stock = grow(stock_before - washed_mass, record_days - wash_day)
    soil_gain = surface_gain - (leaf_stock - initial_leaf_stock)
    name = "none" if wash_day is None else str(wash_day)
    print(
        f"{name:>8}  {washed_mass:6.2f}  {leaf_stock:4.2f}"
        f"  {soil_gain:9.2f}  {leaf_stock / leaf_area_index:18.2f}"
    )
```

```text
surface gain 17.27 mg per m2 ground
wash day  washed  leaf  soil gain  per one-sided leaf
    none    0.00  9.53       7.74                3.18
       2    1.38  8.61       8.66                2.87
       8    4.79  5.20      12.07                1.73
      10    5.72  3.81      13.46                1.27
```

<a id="theory-17.1.2-p15"></a>
The latest rain leaves the least. On day 2 there is little to wash off, only 1.38 mg, and eight more days of landing follow. On day 10 the rain finds the full 9.53 mg, takes 5.72 mg, and nothing lands afterwards. The leaves keep 3.81 mg. All four histories have the same flux record and the same 17.27 mg on leaves and soil together. Even the statement “it rained once and washed off 60%” does not fix the leaf stock. Even part of a day matters. Moving the wash from day 6 to 6.25 to 6.5 leaves 6.45, 6.30 and 6.14 mg per m² of ground, respectively.

<a id="theory-17.1.2-p16"></a>
The program finds the soil gain by subtraction, so its perfect balance tests nothing. As a separate check, we added up the direct landings, the shedding and the wash step by step. For the dry field and the day 8 wash, that budget agreed with the formulas to within $10^{-6}$ mg per m² of ground. This checks the arithmetic. It does not show that a real crop behaves this way. To start with particles already on the leaves, change `initial_leaf_stock`, which is a stock per m² of ground. The flux budget covers only the *change* in the leaf stock. With 6 mg there on day 0, the dry leaves end with 13.19 mg, a gain of 7.19, and the soil gains 10.08 mg. The two gains add to 17.27. Of the original 6 mg, 2.34 mg has moved to the soil. That transfer lowers the leaf gain and raises the soil gain by the same amount. It cancels only in their sum.

### Growth can look like loss

<a id="theory-17.1.2-p17"></a>
Leaves also grow. Let the dry field end with an LAI of 4 instead of 3, and keep the same 9.53 mg on its leaves. The load per one-sided leaf area falls from 3.18 to 2.38 mg m⁻², a quarter less, though not one particle has left. The new area has only diluted the old deposit. To see that, multiply each load by the LAI of its own date. Before rounding, $3.18\times3$ and $2.38\times4$ are the same 9.53 mg per m² of ground. Multiply both by 3, and a quarter of the deposit seems to disappear.

<a id="theory-17.1.2-p18"></a>
This happens in real fields, where the growing quantity may be plant mass. Dry plant mass per square metre of ground then dilutes a deposit as $L$ does in [Equation 17.1.1.4](#theory-17.1.1-eq4). In May and June 1986, Bettoli and colleagues repeatedly cut forage grasses in northern Italy after the Chernobyl fallout. They reported caesium-137 per kilogram of dry plant and dry plant mass per square metre of ground [[5]](#bettoli "Bettoli et al. (1988) · pp. 134–136, Figs. 1 and 2 · Harvests, dry mass per ground area and caesium-137 per dry mass, with fitted curves."). Multiply the two and you get the activity standing on each square metre of ground. Activity is measured in becquerels (Bq). One becquerel means one radioactive decay per second. The table gives the activity per square metre for the cultivar Dora, using the authors' fitted curves. Day 0 here is the first cut, on 8 May. The values are estimates from the fits without propagated uncertainties.

| Dora, from the fitted curves | Day 0 | Day 14 | Day 14 as a share of day 0 |
| --- | ---: | ---: | ---: |
| Caesium-137 per dry mass (Bq kg⁻¹) | 3652 | 1676 | 46% |
| Dry mass per ground area (kg m⁻²) | 0.315 | 0.464 | 147% |
| Caesium-137 per ground area (Bq m⁻²) | 1150 | 777 | 68% |

<a id="theory-17.1.2-p19"></a>
The concentration fell by more than half. The stock on each square metre fell by about a third. The authors separate the two effects in the same way, this time with half-lives. That treats each change as exponential, a simpler description than the fitted curves behind the table. For Dora in the first 14 days they give a half-life of 13 days for concentration, alongside a 24-day doubling time for growth and a 26-day half-life for other losses [[5]](#bettoli "Bettoli et al. (1988) · Eq. 3, p. 139, and table, p. 140 · Concentration, growth and environmental half-lives for caesium-137 on Dora, days 0–14."). The rates add, so the effective concentration half-life is $(1/24+1/26)^{-1}\approx12.5$ days using the rounded times. Only the last loss process belongs in a budget per ground area. Someone who put the 13 days there would count growth as particles lost.

<a id="theory-17.1.2-p20"></a>
Take no more from this study than it measured. The samples were whole cut plants, not leaves alone. Day 0 came after weather had already removed some of the fallout, between 29 April and 8 May [[5]](#bettoli "Bettoli et al. (1988) · p. 137 · Field losses between 29 April and 8 May, before the first cut."). Neither the total deposit nor the amount on the soil was reported. The study therefore cannot give us $f$, and we chose the 14-day shedding half-life independently of these observations.

<a id="theory-17.1.2-p35"></a>
*Fits behind the table.* With $t_\text{cut}$ in days since 8 May, the dry mass in kg m⁻² is $0.315+0.014t_\text{cut}-0.000241t_\text{cut}^2$. The activity in Bq per kg of dry plant is $3652-257.5t_\text{cut}+10.2t_\text{cut}^2-0.135t_\text{cut}^3$ [[5]](#bettoli "Bettoli et al. (1988) · Fig. 1, p. 135, and Fig. 2, p. 136 · Fitted curves for Dora."). The figures print the sizes of the coefficients without signs. We took the signs from the shapes of the plotted Dora curves. On day 14 the product is $0.463764\times1675.76\approx777$ Bq m⁻².

### When the simple budget fails

<a id="theory-17.1.2-p21"></a>
Return to the dry field that started with clean leaves. We assumed that nothing goes back to the air. Everything that first landed is then still in $Q$, and the leaf stock is $fQ$ minus the mass that was shed, here $12.0890-2.5543\approx9.53$ mg. Now let all the particles shed from the dry leaves escape upward through the plane without landing again. Keep the original downward supply, first landings and storage change. The leaves still receive 12.09 mg and still hold 9.53 mg. But the net record at the plane drops by the escaped 2.55 mg, from 17.28 to 14.73, and $Q$ drops to 14.72 mg.

<a id="theory-17.1.2-p22"></a>
That smaller $Q$ can mislead us in two ways. Suppose first that we know the true shed mass, 2.55 mg, and subtract it from $fQ$. The result is $0.70\times14.72-2.55\approx7.75$ mg, 19% too low. The escape has already made $Q$ smaller, so taking 70% of $Q$ removes 70% of the shed mass, and the subtraction then removes all of it again.

<a id="theory-17.1.2-p46"></a>
Now suppose we know only the net surface gain $Q$ and mistake it for total first landings. To test that mistake, set `surface_gain = 14.71569` in the program and read the dry row. The leaf stock comes out at 8.12 mg, 15% too low. Rounding the input to 14.72 would give 8.13. The assumed input delivers only 10.30 mg to the leaves. The smaller stock sheds 2.18 mg instead of 2.55. The program also assumes a steady net gain. Here the net gain per day falls as the growing stock sheds more particles into the air.

<a id="theory-17.1.2-p47"></a>
The leaf share applies to everything that *first landed*. So for leaves that start clean, and returned particles that never land again, add the returned mass to $Q$, multiply by $f$ and then subtract what the leaves lost. That gives $0.70\times(14.72+2.55)=12.09$ mg landed and 9.53 mg left, as before. If some returned particles do land again, $Q$ plus the returned mass exceeds the first landings, and this cure fails. And if you do not know how much returned, a net flux cannot give you the leaf stock in this way. Upward values like those over the French maize are a reason to ask.

<a id="theory-17.1.2-p23"></a>
There is a milder failure. How long may we treat what landed on the leaves as what is still there? With our $r$ and steady landing on clean leaves, the landed mass exceeds the stock by the factor $rt/(1-e^{-rt})$. The factor reaches 1.10, an error of 10%, after 3.9 days. By day 10 it is $12.09/9.53$, or 27% too high, before any rain.

<a id="theory-17.1.2-p48"></a>
Skip the leaf share as well and divide the whole flux by the leaf area. That gives $17.28/3=5.760$ mg per m² of one-sided leaf. It is 1.8 times the load on the dry leaves and 3.3 times the load on the washed ones. Correcting for the air changes it only to $17.27/3\approx5.757$. Over ten days the air matters little here. Leaving out the soil and the losses matters much more.

### Dew, fog and drip

<a id="theory-17.1.2-p24"></a>
So far water has only removed particles. It can also bring them. To keep the budget straight, follow the material of the particles, solid or dissolved, and leave out the mass of the water. *Dew* is vapour that condenses on the leaf itself, so pure dew adds water and no material. [*Fog*](../dynamics/fog-visibility.md#theory-14.1-p2) arrives as drops, which form on particles and carry their material with them. Fog that forms below the plane takes up particles that are already inside the box. While its drops hang in the air, their material still belongs to the airborne stock. When fog crosses the plane, count the material it carries down as input and subtract any carried back up. Include that net flux only once. The net flux of fog *water* is a separate record, and it [can be smaller than the water that the leaves and soil receive](../measurements/turbulent-fluxes.md#theory-10.34.2-p22).

<a id="theory-17.1.2-p25"></a>
Where does the water go? Leaves hold some of it. When the water exceeds what they can store, it drips to the soil [[6]](#katata "Katata (2014) · p. 8140, §2.1 · Water beyond the storage capacity of the leaves drips to the soil."). Until then the particles may dissolve or shift, but they do not reach the soil by dripping. Treat the canopy as a single, initially empty reservoir with no evaporation or flow down stems. Suppose that it can hold 0.3 mm of water, which is 0.3 L per m² of ground. This too is an invented number. A clean dew of 0.1 mm on dry leaves stays there, and the leaf stock does not change. Now start again with dry leaves and let all the water reach them. An input of 0.5 mm exceeds the capacity by 0.2 mm, and that much drips.

<a id="theory-17.1.2-p26"></a>
How many milligrams go with the drip? The water budget cannot say. Drops that run down one groove may leave most of the particles where they were. Water that mixes with the whole deposit may take much more. The source above describes water and gives no particle fraction, and we have not found one for this case. We can still give the sign. A clean dew that drips can only lower the leaf stock or leave it unchanged. Fog can raise it or lower it. It depends on whether the drops bring more than the drip removes.

### What lands under the leaves

<a id="theory-17.1.2-p27"></a>
*Throughfall* is the water that reaches the ground through a canopy, between the leaves or dripping from them. For a separate dilution calculation, take clean rain and suppose that the leaves have already filled their storage. After that, 5 mm of throughfall reaches the ground on day 8. That is 5 L per m² of ground. Let all of the 4.79 mg that is washed off reach the ground with it, mixed evenly through the whole 5 mm. The water then holds 0.96 mg per litre. If the throughfall was 10 mm deep and carried the same mass, it would hold 0.48. The more dilute throughfall carried just as much. To compare with the leaf stock, multiply the concentration by the depth of water that reached the ground, not by the depth of rain that fell on the canopy.

<a id="theory-17.1.2-p28"></a>
Real throughfall is less tidy. A collector under the crop tells us what arrived at that spot, not where it came from. In dry weather it also catches particles that missed every leaf. During the rain it catches anything that the rain brought from above, so the clean rain of our calculation has to be checked. And if we later measure the whole soil stock, the throughfall is already in it. Adding both counts the same particles twice.

### Which measurement would decide?

<a id="theory-17.1.2-p29"></a>
Each record sees one part of the budget. Which one would tell the two fields apart? The table lists what each record can tell us. Areas are ground areas unless stated.

| What you have | What it gives | What stays open |
| --- | --- | --- |
| Net flux for all ten days, and the change in airborne mass below | The joint gain of leaves and soil, 17.27 mg m⁻² | The split between them |
| The same, with LAI | A ceiling on the leaf load, $17.27/3\approx5.757$ mg per m² of one-sided leaf, if the leaves started clean and soil mass cannot decrease | The leaf load itself |
| The mass on representative leaves of known area on day 10, with the one-sided LAI on day 10 | The leaf load, 3.18 or 1.73 mg per m² of one-sided leaf, and the leaf stock, 9.53 or 5.20 mg m⁻² | How it came about |
| Representative leaf loads just before and just after the rain, each with its own one-sided LAI | The change during the rain, a fall of 1.60 mg per m² of one-sided leaf, or 4.79 mg m⁻² | Where the particles went |
| The first row, with leaf and soil stocks per m² of ground on day 0 and day 10 | A closed budget. The leaf gain and the soil gain should add to 17.27 mg m⁻² | Which history produced the stocks |

<a id="theory-17.1.2-p30"></a>
The third row answers the opening question directly, and it does not need the flux at all. The load alone would not be enough. We asked for mass per m² of ground, so the LAI of the same day has to come with it.

<a id="theory-17.1.2-p49"></a>
The flux adds a test, and the test needs both ends of the record. The leaves that began with 6 mg and stayed dry pass it with $(13.19-6)+10.08=17.27$ mg per m² of ground. If we know that the leaves started clean, their first stock is zero. If leaves and soil gained much less than $Q$, something is missing from the budget. Particles may have blown in or out sideways, changed chemically, or been missed by one of the measurements. In the sources we checked for this section, we found no crop where the flux above, the air below, the leaves and the soil were all measured together. Our example shows what such a record would need. It does not stand in for one.

### A dry field that ends the same

<a id="theory-17.1.2-p36"></a>
Suppose the budget closes. Leaves hold 5.20 mg per m² of ground on day 10, and the soil has gained 12.07. Must it have rained? Try a third invented field with the same flux record, the same rise in airborne mass, clean leaves at the start and the same shedding rate. It stays dry for all ten days, but its leaves catch a smaller share of what lands. With $M_0=0$, [Equation 17.1.2.1](#theory-17.1.2-eq1) makes the leaf stock proportional to $f$. A share of 0.70 leaves 9.5347 mg, and we want 5.1950. So

<a id="theory-17.1.2-eq7"></a>
[Equation 17.1.2.7](#theory-17.1.2-eq7)

$$
f_\text{rival}=0.70\times\frac{5.1950}{9.5347}\approx0.3814.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.1.2-p37"></a>
Now 6.59 mg lands on the leaves and 1.39 mg is shed, which leaves 5.20. The soil receives 10.68 mg directly and 1.39 mg from the leaves, together 12.07. The flux, the air, the leaves and the soil on day 10 are all the same as in the washed field. No analysis of those four records can tell a wash from a poorer catch. The final stocks answer *how much*. They do not answer *why*. A rain gauge would show that rain fell, but not how much it took off the leaves.

<a id="theory-17.1.2-p38"></a>
Which extra sample would separate the two? Look for the time when the histories differ most, just before the rain.

| Time | Washed field, $f=0.70$ | Dry rival, $f=0.3814$ |
| --- | ---: | ---: |
| Leaf stock just before the rain on day 8 | 7.99 | 4.35 |
| Leaf stock just after the rain | 3.19 | 4.35 |
| Leaf stock on day 10 | 5.20 | 5.20 |

*Leaf stocks in mg per m² of ground. Divide by 3 for the load per one-sided leaf area. To reproduce the match on day 10 to better than $10^{-6}$ mg per m² of ground, use $f=0.3814001364$.*

<a id="theory-17.1.2-p39"></a>
Before the rain the leaves of the field that will be washed hold 1.8 times as much as those of the rival. In loads that is 2.66 against 1.45 mg per m² of one-sided leaf. One sample then decides between these two histories, if both fields started clean, kept a constant $f$ and shared the same $r$, and if the sampling error is well below the difference of 1.21. In a real field we rarely know all that. A lower stock before the rain could also mean faster shedding.

<a id="theory-17.1.2-p50"></a>
So sample again just after the rain. Pick representative leaves both times, and multiply each load by the one-sided LAI at that time. In the example the LAI stays at 3, and the stock falls by 4.79 mg per m² of ground, or 1.60 mg per m² of one-sided leaf. A measured drop in the stock establishes a net loss. Attributing it to wash-off also requires accounting for other gains and losses during that interval. Fresh deposition can mask a wash.

### Try a different ten days

<a id="theory-17.1.2-p31"></a>
Change one thing at a time, and decide on an answer before reading ours.

1. A report gives 12 mg per m² of ground on leaves with an LAI of 3. What is the load per one-sided leaf area and per total leaf surface?
2. The rain comes at the end of day 5, when the leaves hold 5.35 mg per m² of ground, and removes 60%. How far behind the dry field are the leaves on day 10?
3. A clean dew of 0.2 mm falls on our dry field on day 9. What happens to the flux record, the leaf stock and the soil stock?
4. Just before a rain, representative leaves carry 3.0 mg per m² of one-sided leaf at an LAI of 3. Two weeks later they carry 2.25 at an LAI of 4. Did the leaves lose mass?

<a id="theory-17.1.2-p32"></a>
*Answers.* (1) $12/3=4$ and $12/6=2$ mg m⁻². (2) The rain takes $0.60\times5.35=3.21$ mg. Five days later $e^{-5r}=0.781$ of that would have survived, so the gap is 2.51 mg per m² of ground. (3) None of them changes because of the dew. It brings no particles, and 0.2 mm is below the 0.3 mm the leaves can hold, so nothing drips. We assume here that wet leaves catch and shed particles just as dry ones do. If they do not, the leaf stock and the soil stock can change after all. (4) There was no net loss. Both samples give 9 mg per m² of ground. The rain may still have washed something off, if new landings replaced it.

### What the flux could and could not tell us

<a id="theory-17.1.2-p33"></a>
The two records above our fields agreed because the same net mass crossed each plane. The leaves differed, 9.53 mg against 5.20 mg per m² of ground, because of what happened below. The flux was right about the field and silent about the leaves. The stocks on day 10 settled what the leaves held, but a dry field with a poorer catch could have produced the same numbers. Leaf samples from just before and just after the rain can tell the two stories apart.

> In a field with no lateral exchange, other sinks or internal sources, the net downward flux integrated over time minus the gain in airborne mass gives the combined gain of leaves and soil. To know what the leaves hold, measure the leaves, and say which area you divided by.

<a id="theory-17.1.2-p34"></a>
We treated the particles as one mass and gave them all the same chance of reaching a leaf. Drops and particles of different sizes do not share the same fate. Suppose two agricultural sprays have the same volume median, the drop size that splits the sprayed volume in half. Must they leave the same amounts in the air, on the leaves and on the soil? That is the question of [§17.2 on spray spectra](spray-spectra.md#theory-17.2-p1).

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="wh"></a>
[1] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 410–411, Fig. 9.37. Return to [wind above and below the canopy](#theory-17.1.1-p1).

<a id="fao"></a>
[2] R. G. Allen, L. S. Pereira, D. Raes and M. Smith (1998). *Crop Evapotranspiration: Guidelines for Computing Crop Water Requirements*. FAO Irrigation and Drainage Paper 56. [Online edition](https://www.fao.org/4/x0490e/x0490e06.htm). P. 21, Box 4 and the definition of leaf area index. Return to [the wind over a crop](#theory-17.1.1-p2) or [leaf area](#theory-17.1.1-p14).

<a id="gordon"></a>
[3] M. Gordon, R. M. Staebler, J. Liggio, A. Vlasenko, S.-M. Li and K. Hayden (2011). Aerosol flux measurements above a mixed forest at Borden, Ontario. *Atmospheric Chemistry and Physics* 11, 6773–6786. [doi:10.5194/acp-11-6773-2011](https://doi.org/10.5194/acp-11-6773-2011). Pp. 6782–6783, §§5.3 and 5.5, Fig. 12. Return to [the delay below the canopy](#theory-17.1.1-p4) or [storage and flux](#theory-17.1.1-p19).

<a id="damay"></a>
[4] P. Damay (2010). *Détermination expérimentale de la vitesse de dépôt sec des aérosols submicroniques en milieu naturel : influence de la granulométrie, des paramètres micrométéorologiques et du couvert*. Doctoral thesis, Université de Rouen, report ISRN/IRSN-2010/134. In French. Pp. 93 and 126, campaign dates. P. 137, Table III.10. P. 138. Pp. 144–147, Eq. IV.2 and Table IV.1. Return to [upward and downward counts](#theory-17.1.1-p16) or [the deposition fit](#theory-17.1.1-p18) or [the size comparison](#theory-17.1.1-p17).

<a id="bettoli"></a>
[5] M. G. Bettoli, K. Nyatemu, O. Tubertini and M. Vecchiettini (1988). Interception and retention of Chernobyl fallout by forage grasses. *Environment Protection Engineering* 14 (3–4), 133–142. Pp. 134–136, Figs. 1 and 2. P. 137, losses before the first cut. P. 139, Eq. 3. P. 140, table. Return to [the harvests](#theory-17.1.2-p18), [the fitted curves](#theory-17.1.2-p35), [the half-lives](#theory-17.1.2-p19) or [the losses before day 0](#theory-17.1.2-p20).

<a id="katata"></a>
[6] G. Katata (2014). Fogwater deposition modeling for terrestrial ecosystems: A review of developments and measurements. *Journal of Geophysical Research: Atmospheres* 119, 8137–8159. [doi:10.1002/2014JD021669](https://doi.org/10.1002/2014JD021669). P. 8140, §2.1. Return to [drip](#theory-17.1.2-p25).
