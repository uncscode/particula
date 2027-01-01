---
theorySection: true
theorySymbols:
  R: local-net-radiation@theory-7.2.1-p2
  G: local-ground-heat-flux@theory-7.2.1-p2
  H: local-surface-heat-flux@theory-7.2.1-p2
  B: local-bowen-ratio@theory-7.2.1-p3
  F: local-kinematic-heat-flux@theory-7.2.1-p5
  ρ: local-air-density@theory-7.2.1-p5
  c: local-heat-capacity@theory-7.2.1-p5
  w: local-vertical-wind@theory-7.2.2-p2
  θ: local-potential-temperature@theory-7.2.2-p2
  h: local-mixed-layer-depth@theory-7.2.2-p4
  g: local-gravity@theory-7.2.2-p11
  u: local-friction-velocity@theory-7.2.2-p12
  L: local-obukhov-length@theory-7.2.2-p12
  κ: local-von-karman-constant@theory-7.2.2-p12
  z: local-height@theory-7.2.2-p12
  γ: local-gradient-above@theory-7.2.3-p1
  t: local-time@theory-7.2.3-p1
  A: local-heat-entrainment-ratio@theory-7.2.3-p4
  D: local-divergence@theory-7.2.3-p12
  M: local-missing-heat@theory-7.2.3-p17
  C: local-aerosol-concentration@theory-7.2.3-p19
  E: local-emission-flux@theory-7.2.3-p19
description: Follow the sun’s heat from the ground into the eddies that stir the air, and see why the same smoke can thin or thicken as the stirred layer deepens.
---

# 7.2 Boundary-layer turbulence and entrainment

<a id="theory-7.2"></a>
<a id="theory-7.2-fig1"></a>
![One field with the same small fire, seen twice. At dawn, with the sun on the horizon, 20 particle marks are crowded beneath a low, flat lid. In the afternoon, with the sun high, the lid is twelve times higher and two large eddies have spread the same 20 marks through the whole layer.](../../images/boundary-layer/toc.svg)

<a id="theory-7.2-p1"></a>
A small fire smoulders in a field. Averaged over the field, it adds 0.5 µg of smoke every second to the air above each square metre, or 1800 µg in an hour. Suppose that at dawn the smoke fills a layer 100 m deep. Then one hour raises the concentration by 18 µg m⁻³. In the afternoon the layer is 1200 m deep, and the same hour adds only 1.5. No smoke has been removed. The same mass has more room. A reading near the ground therefore depends on how deep the air is stirred as well as on the fire. We chose these numbers to make the comparison plain. What sets the depth on a real day? And is a deeper layer always good news for someone standing in the field?

## Knowledge graph

<a id="theory-7.2-fig2"></a>
<img src="../../images/boundary-layer/graph.svg" width="440" alt="Concept map in five linked groups, with the ground at the bottom and the air above at the top. Three of the groups compare day on the left with night on the right. The ground splits net radiation, the balance of sunlight and heat radiation in and out. By day, net radiation brings in 500 watts per square metre. Evaporation takes 300, heating the air takes 150 and the soil takes 50. At night the ground loses 60 by net radiation. The soil returns 30 and the air gives up 30, so the heat flux in the air now points down. By day, heat goes up and feeds the eddies, shown as two large loops with warm air rising between them. At night heat goes down and damps them. That link is dashed and ends in a bar. Only wind shear is left to stir, shown as small loops under wind arrows that lengthen with height. The heaviest arrows run from daytime heat to the eddies and from the eddies to the central group, where they set how deep the ground's air is stirred. That central contrast is drawn to scale. By day the layer is 1.2 kilometres deep. At night it is about 100 metres deep, beneath yesterday's air. The air above is a stable lid. A parcel pushed up there sinks back, and this limits how deep the eddies reach. By day they still eat into it. Some of that warmer air is drawn down and heats the layer as well. Warmer here means higher potential temperature. The smoke group is the consequence. The same ten dots are spread through a deep box or packed into a shallow one, so depth changes the concentration and not the mass. The air drawn in also brings its own smoke. With no new emission, cleaner air lowers the concentration near the ground and smokier air raises it." />

<a id="theory-7.2-p2"></a>
The *boundary layer* is the lowest part of the air, the part that feels the heat and drag of the ground. Swirls of air called *eddies* stir it, and their restless, irregular motion is *turbulence*. Start at the bottom of the map. By day the ground passes 150 W m⁻² of heat to the air. The warmed air rises and feeds the eddies, and the eddies set how deep the air is stirred. At night the small rust arrow points down. The ground takes heat from the air, and the dashed line with a bar shows the cold, heavy air holding the eddies back. Only the wind is left to stir it. The day’s stirred layer reaches about 1.2 km here. The night’s is drawn at 100 m, with yesterday’s air left on top.

<a id="theory-7.2-p3"></a>
Now look at the box at the top left. The air above is *stable*. It resists being stirred, so it acts as a lid and limits how deep the eddies can reach. By day they eat into it all the same, and the short arrow down shows that air joining the layer. It is warmer, in a sense we explain [below](#theory-7.2.3-p1). The arrow to the right shows that it also brings its own smoke. We begin at the ground. How much of the sun’s energy goes into warming the air?

<a id="theory-7.2.1"></a>
## 7.2.1 Surface energy balance

<a id="theory-7.2.1-p1"></a>
On a sunny morning the ground takes in 500 W m⁻² of net radiation. That is all the sunlight and heat radiation that reaches it, minus all it reflects and emits. Guess how much of it warms the air. The surface itself keeps nothing, because a thin skin of ground has almost no mass to store heat in. Whatever arrives must leave at the same rate [[1]](#stull "Stull (2017) · §3.6.1, pp. 73–74, Eq. 3.52 and Fig. 3.9 · A surface of no thickness stores no heat, so its fluxes balance."). Some goes down into the soil. The rest goes up, either as warmth or as the heat that turns water to vapor.

<a id="theory-7.2.1-p2"></a>
A *flux* is the amount that crosses each square metre every second. Let $R_\text{net}$ be the net radiation, positive when the ground gains, and $G$ the flux into the soil, positive downward. The *sensible heat flux* $H$ warms the air and the *latent heat flux* $H_\text{lat}$, often written LE, evaporates water. Both are positive upward. All four are in W m⁻². Several letters meant other things in §1.4 and §7.1, among them $H$, $h$, $B$, $C$, $w$ and $F$. Here each has the meaning given where it first appears.

<a id="theory-7.2.1-eq1"></a>
[Equation 7.2.1.1](#theory-7.2.1-eq1)

$$
R_\text{net}-G=H+H_\text{lat}.
$$

<a id="theory-7.2.1-p3"></a>
Our soil takes 50, so 450 is left for the air. Moisture decides how it is split. The *Bowen ratio* $B$ is $H$ divided by $H_\text{lat}$. Typical values run from 0.1 over the sea to 10 in dry country [[1]](#stull "Stull (2017) · §§3.6.1–3.6.2, p. 74, Eqs. 3.54 and 3.56 · Bowen ratio with typical values, and rough soil fluxes of a tenth of the net radiation by day and half at night."). We take 0.5, for ground with some water to give. Then 300 W m⁻² evaporates water and 150 warms the air. Less than a third of the net radiation is left to warm the air and set it moving. Dry the soil until the ratio is 2 and the split reverses, 300 for the air and 150 for the water, if the net radiation and the soil flux stay the same.

<a id="theory-7.2.1-p4"></a>
After sunset the ground loses 60 W m⁻² by radiation. The soil gives back 30. With no evaporation the other 30 must come from the air, so $H=-30$ W m⁻². The minus sign is a direction. Heat flows *down*, and it is the air that warms the ground.

<details class="theory-proof">
<summary>Show full derivation · The split and the signs</summary>

<a id="theory-7.2.1-p6"></a>
Put $H_\text{lat}=H/B$ into [Equation 7.2.1.1](#theory-7.2.1-eq1) and solve for $H$.

<a id="theory-7.2.1-eq3" tabindex="-1"></a>
[Equation 7.2.1.3](#theory-7.2.1-eq3) · Heat left for the air

$$
H=\frac{B}{1+B}\,(R_\text{net}-G).
$$

<a id="theory-7.2.1-p7"></a>
With $B=0.5$ this is a third of 450, or 150. With $B=2$ it is two thirds, or 300. The formula fails at $B=-1$, and $B$ has no value when nothing evaporates, so at night we used the balance itself. Many books count *every* flux as positive upward, Stull among them. His net radiation and soil flux have the opposite sign to ours, and $H$ and $H_\text{lat}$ are the same.

| Flux (W m⁻²) | Day, ours | Day, all upward | Night, ours | Night, all upward |
| --- | ---: | ---: | ---: | ---: |
| Net radiation | 500 | −500 | −60 | 60 |
| Into or out of the soil | 50 | −50 | −30 | 30 |
| Sensible heat | 150 | 150 | −30 | −30 |
| Latent heat | 300 | 300 | 0 | 0 |

<a id="theory-7.2.1-p8"></a>
Check a data file’s convention at noon and again at midnight before you use it.

</details>

<a id="theory-7.2.1-p5"></a>
Divide $H$ by the density of air $\rho$ and its heat capacity $c_\text{dry}$, and it tells you how fast the air warms.

<a id="theory-7.2.1-eq2"></a>
[Equation 7.2.1.2](#theory-7.2.1-eq2)

$$
F=\frac{H}{\rho\,c_\text{dry}}.
$$

<a id="theory-7.2.1-p9"></a>
This is the *kinematic heat flux* $F$ in K m s⁻¹. With $\rho=1.2$ kg m⁻³ and $c_\text{dry}=1005$ J kg⁻¹ K⁻¹, our 150 W m⁻² becomes 0.124 K m s⁻¹. In 1000 s it can warm a column 124 m tall by 1 K. But the ground heats only the air that touches it. What carries the heat up through the rest of the column?

<a id="theory-7.2.2"></a>
## 7.2.2 Turbulent fluxes and stability

### How can heat rise when the air does not?

<a id="theory-7.2.2-p1"></a>
Over flat ground as much air goes up as comes down. Does that make the heat flux zero? Watch one eddy. Warm air goes up through your level and an equal amount of cooler air comes down. No air has been moved on balance, and yet heat has. The rising air carried more than its share up and the sinking air brought less than its share down. For a tracer, follow [a marker rising in a cloud eddy and the exchange across a grid face](stratocumulus-eddy.md).

<a id="theory-7.2.2-p2"></a>
Let $w$ be the vertical wind in m s⁻¹ and $\theta$ the [potential temperature](../thermodynamics/hydrostatic-balance.md#theory-1.4.4-p1) in K, the temperature the air would have if brought to a standard pressure with no heat added or lost on the way. A prime marks a departure from the average and an overbar the average itself. The heat flux $F$ that the ground’s budget gave us is, seen in the air, the average product of the two departures, their *covariance* [[1]](#stull "Stull (2017) · §18.6.6, pp. 711–712, Eqs. 18.36 and 18.38a, Fig. 18.25 · Turbulent heat flux as a covariance, positive upward.").

<a id="theory-7.2.2-eq1"></a>
[Equation 7.2.2.1](#theory-7.2.2-eq1)

$$
F=\overline{w'\theta'}.
$$

<a id="theory-7.2.2-p3"></a>
Warm and rising is plus times plus. Cool and sinking is minus times minus. Over our sun-warmed field both motions carry heat upward. Over the cooled field at night, cool updrafts and warm downdrafts carry heat downward on average [[2]](#wh "Wallace & Hobbs (2006) · pp. 381–382, Fig. 9.8 and p. 386 · Local stability sets the sign in the eddy example. A cool, wet surface can receive sensible heat by day."). Even by day, warm air blowing over a cool, wet field can lose heat to the ground.

### How long is long enough?

<a id="theory-7.2.2-p4"></a>
An average that is too short catches half an eddy. If it is too long the day itself changes. In a heated layer of depth $h$ the large eddies move at about the *convective velocity* $w_*$, which grows with the heat flux and the depth [[1]](#stull "Stull (2017) · p. 69, Eq. 3.39, repeated in §18.5.5, p. 703, Eq. 18.19a · Convective velocity, often 1 to 2 m/s."). Ours will be 1000 m deep after four hours. The eddies then move at 1.6 m s⁻¹, so smoke crosses the layer in about 10 minutes [[3]](#sp "Seinfeld & Pandis (2016) · Ch. 18, p. 794 · Depth divided by convective velocity as the rough time to mix through the layer.").

<a id="theory-7.2.2-p5"></a>
Half an hour is the usual choice [[1]](#stull "Stull (2017) · §18.6.1, p. 706, and §18.6.6, p. 713 · Averaging times of typically half an hour and flux sampling at about 10 Hz for 30 minutes."), and it is a compromise. It is only about three crossings, and we would like many more. The wind helps. At 5 m s⁻¹ it carries 9 km of air past a mast in that time, with a few of the largest eddies and a great many small ones. When you read a flux, look for its averaging time.

### Heat can feed the eddies or drain them

<a id="theory-7.2.2-p6"></a>
We saw in [§1.4](../thermodynamics/hydrostatic-balance.md#theory-1.4.4-p3) that air is stable where $\theta$ rises with height. A *parcel* is a small body of air that we follow as it moves. Push one up there and it is colder than its surroundings and sinks back. Daytime heating makes the lowest air the warmest, so parcels that leave the ground keep going, and the flux feeds the eddies. At night the coldest air lies at the bottom. Every eddy must lift cold air and press warm air down, and that costs it energy.

<a id="theory-7.2.2-p7"></a>
Wind is the other source. It slows to a stop at the ground, and this *shear* rolls the air over by day and by night. Close to the ground shear does most of the work, and its lead fades with height.

<a id="theory-7.2.2-p16"></a>
How high does shear keep its lead? That depends on the heat flux and on the drag of the ground, which is written as a speed and called the *friction velocity*. The *Obukhov length* combines them into the scale of height at which buoyancy catches up [[3]](#sp "Seinfeld & Pandis (2016) · §16.5.3, p. 696, Eq. 16.124 and Table 16.2 · Height where shear and buoyancy make or remove turbulence at equal rates, and the meaning of its sign."). Its sign is negative when heat feeds the eddies and positive when heat drains them. By day, take a friction velocity of 0.3 m s⁻¹ for a breeze over our heated field. The length is about −17 m, and well above 17 m heat does most of the stirring. At night, take 0.15 m s⁻¹ for a light wind. The length is about +10 m, and well above that the cold air keeps the eddies small, though it need not stop them. A very large value of either sign means that heat hardly matters. Neither length is the depth of the layer.

<a id="theory-7.2.2-p8"></a>
How deep is the night layer, then? Our flux cannot say. In ten hours the ground takes 1.08 MJ from the air above each square metre. Take it all from the lowest 100 m and that air cools by 9 K on average. Take it from 300 m and it cools by 3 K. The wind and the stability of the air decide how deep the loss is shared, and the air also cools by its own radiation, which we leave out. Stable night layers are usually 20 to 500 m deep [[1]](#stull "Stull (2017) · §18.1.2, p. 689 · Usual depths of stable boundary layers and of daytime thermals. §18.3, p. 692, Figs. 18.8–18.9 · Residual layer above the night layer."), and they need not be well mixed. Our 100 m is a choice, and the 18 µg m⁻³ added each hour is an average over it. Someone beside the fire may breathe far more.

<details class="theory-proof">
<summary>Show full derivation · Averages, eddy speed and the Obukhov length</summary>

<a id="theory-7.2.2-p9"></a>
Write $w=\overline{w}+w'$ and $\theta=\overline{\theta}+\theta'$. The average of a departure is zero, so the two mixed terms vanish.

<a id="theory-7.2.2-eq2" tabindex="-1"></a>
[Equation 7.2.2.2](#theory-7.2.2-eq2) · Mean transport and eddy transport

$$
\overline{w\theta}=\overline{w}\,\overline{\theta}+\overline{w'\theta'}.
$$

<a id="theory-7.2.2-p10"></a>
With no mean vertical wind only the covariance is left. The mean depends on the averaging interval. Motions slower than the interval end up in the mean, and the flux they carry is lost. In four-hour records from a maize field in Germany that passed quality checks, 83% of the heat fluxes had settled within 30 minutes [[4]](#foken "Foken et al. (2006) · Table 2, p. 4399 · 121 sensible-heat records. 83% had converged within 30 min, 12% passed an extreme and then fell, 6% had not converged. The field is near Falkenberg.").

<a id="theory-7.2.2-p11"></a>
A parcel that is warmer than its surroundings by $\theta'$ feels an upward push $g\theta'/\theta$, with gravity $g=9.81$ m s⁻². Over the depth $h$ this gives a speed with $w_*^2\approx g\theta'h/\theta$. The parcels carry the flux, so $w_*\theta'\approx F$. Eliminate $\theta'$.

<a id="theory-7.2.2-eq3" tabindex="-1"></a>
[Equation 7.2.2.3](#theory-7.2.2-eq3) · Convective velocity

$$
w_*=\left(\frac{g\,F\,h}{\theta}\right)^{1/3}.
$$

<a id="theory-7.2.2-p13"></a>
With $\theta=300$ K, $F=0.124$ K m s⁻¹ and $h=1000$ m, $w_*=1.60$ m s⁻¹ and $h/w_*=626$ s. The factor of one in front is a definition.

<a id="theory-7.2.2-p12"></a>
Near the ground, in air that is neither heated nor cooled, shear makes turbulence at the rate $u_*^3/(\kappa z)$ at height $z$, where $u_*$ is the friction velocity and $\kappa=0.4$ is the von Kármán constant. This $\kappa$ is neither the exponent of §1.4 nor the [curvature of §7.1](balanced-flow.md#theory-7.1.2-p14). Buoyancy adds or removes it at the rate $gF/\theta$. Set the two sizes equal and call the height $L$. The minus sign makes $L$ negative when heat goes up.

<a id="theory-7.2.2-eq4" tabindex="-1"></a>
[Equation 7.2.2.4](#theory-7.2.2-eq4) · Obukhov length

$$
L=-\frac{u_*^3\,\theta}{\kappa\,g\,F}.
$$

<a id="theory-7.2.2-p14"></a>
We used $u_*=0.3$ m s⁻¹ by day and 0.15 at night, which give −16.6 and 10.4 m. Books use the *virtual* temperature here, because vapor also makes air lighter [[1]](#stull "Stull (2017) · §18.5.4, p. 703, Eq. 18.16, and §18.5.5, Eq. 18.19a · Both scales use the absolute virtual temperature."). Our 300 W m⁻² of evaporation would add about 15% to the lift and 5% to $w_*$. We leave it out of the constructed day.

</details>

<a id="theory-7.2.2-p15"></a>
By day, then, the stirring has a supply for as long as the ground is warmer than the air. What stops it from going on up?

<a id="theory-7.2.3"></a>
## 7.2.3 Boundary-layer growth and entrainment

### How deep does a morning of heating reach?

<a id="theory-7.2.3-p1"></a>
At dawn the air is stable. Let $\theta$ rise from 300 K at the ground at the rate $\gamma=5$ K km⁻¹. A thermometer carried upward would still show falling temperatures. It is $\theta$ that rises, and in this sense the air above is warmer. We switch on the full flux at dawn and hold it steady, which no real morning does. The heat stirs the lowest air to one value of $\theta$. Parcels rise until the air around them is just as warm, and there they lose their lift. Look at the left chart. After a time $t$ the added heat has filled the shape between the dashed dawn line and the upright line of the stirred layer.

<a id="theory-7.2.3-fig1"></a>
![Two charts share a height axis from the ground to 1400 meters. On the left, potential temperature at dawn is a dashed line that rises from 300 kelvin at the ground by 5 kelvin per kilometer. After 2 hours of steady heating the air is uniform at 303.0 kelvin up to 708 meters, then jumps 0.5 kelvin back to the dawn line. After 6 hours it is uniform at 305.3 kelvin up to 1227 meters, then jumps 0.9 kelvin. A shaded area between the dawn line and the 6 hour profile marks the added heat. A small hatched triangle just below the jump marks air that has cooled. On the right, two curves show the concentration in the stirred layer as it deepens from 100 meters. With cleaner air above, a solid curve falls from 50 to 13 micrograms per cubic meter. With smokier air above, a dashed curve rises from 10 to 47. The curves cross at 30 when the layer is 200 meters deep. Dotted lines join the layer tops at 2 and 6 hours across both charts.](../../images/boundary-layer/charts.svg)

**Figure 7.2.3.1.** One morning of steady heating, calculated. Left, the stirred layer after 2 and 6 hours. The shaded area less the hatched one is the heat added by the ground. The hatched air has cooled, because it gave heat to the layer. Right, the average smoke in the layer when its top is at each height, with cleaner or smokier air above and no fire. Both mornings pass through the same value when the layer is 200 m deep, half old air and half new. These curves are not profiles through the air.

<a id="theory-7.2.3-p2"></a>
Now a prediction. Dry the soil so that the heat flux doubles. Does the layer grow twice as deep? The filled shape is nearly a triangle, $h$ tall and $\gamma h$ wide. Its area, $\gamma h^2/2$, has to match the heat supplied, $Ft$. So twice the heat gives a depth only $\sqrt2$ times as large. The deeper the layer, the more air each further metre has to warm.

<a id="theory-7.2.3-p3"></a>
In our morning example the air above the layer has no mean vertical motion. The layer grows by mixing in air from above. Drawing outside air into turbulent air this way is called *entrainment* [[2]](#wh "Wallace & Hobbs (2006) · pp. 398–399, §9.4.1 and Eq. 9.27 · Entrainment measures growth relative to the air at the top."). Rising parcels overshoot the top, and as they fall back they pull down air that is warmer than the layer. So the layer is warmed from the top as well as from the ground. This heat is not new. It has only been moved down from the air just above. That air cools as it joins, so the layer ends up cooler than the air it has reached, with a sharp *step* in warmth between them. On the left chart the step is the flat shoulder at the top of each upright line.

<a id="theory-7.2.3-p4"></a>
Let the heat drawn down at the top be a fraction $A$ of the flux from the ground. On sunny days with light wind $A$ is about 0.2 [[1]](#stull "Stull (2017) · §18.4.4.2, p. 698, Eqs. 18.6–18.9 · Entrainment velocity, heat flux at the top, and the ratio 0.2 in free convection, for heat only."), and stronger shear can raise it [[2]](#wh "Wallace & Hobbs (2006) · pp. 399–400, Eqs. 9.29–9.31 · The heat flux ratio is about 0.2 in free convection and can rise with mechanical mixing."). Because of the step the upright line stands a little to the left, and the ground’s heat has less of the triangle to fill. With $A=0.2$ the step saves two sevenths of it. Five sevenths are left, or $1/(1+2A)$, and so the same heat reaches higher. For a steady flux and a straight dawn profile the depth is

<a id="theory-7.2.3-eq1"></a>
[Equation 7.2.3.1](#theory-7.2.3-eq1)

$$
h=\sqrt{\frac{2(1+2A)\,F\,t}{\gamma}}.
$$

<a id="theory-7.2.3-p5"></a>
Six hours of our flux give 1037 m without the heat drawn down and 1227 m with it. The air at the ground has warmed by 5.3 K, and the layer as a whole by 2.2 K on average. A step of 0.9 K separates it from the air above. That step, with the stable air over it, is the lid. On the drier soil the depth is 1735 m. If the flux changes through the morning, replace $Ft$ by the heat added so far, as long as heat still goes up and the air above does not sink.

<a id="theory-7.2.3-p33"></a>
The depth adds up the whole morning. The speed $w_*$ depends on how strong the heating is at this moment. When the flux fades late in the afternoon, a layer can be deep and hardly stirred.

<a id="theory-7.2.3-p26"></a>
We have made this morning easy. A real dawn still has the cold air that the night left at the ground. Our night took 1.08 MJ from the lowest 100 m, and at 150 W m⁻² the ground needs two hours to pay that back. For most of that time the smoke stays packed near the ground. Only four of the six hours are left for growth, and the top ends at 1001 m and not 1227. Above the cold air there may be a layer left from the day before, already mixed and with almost no stability of its own. Once the cold is gone, the top can climb through that air in well under an hour. This is why a smoky morning can hold for hours and then change quickly.

<details class="theory-proof">
<summary>Show full derivation · Growth law, heat check and sinking air</summary>

<a id="theory-7.2.3-p6"></a>
Treat the layer as a slab with one potential temperature $\theta_\text{m}$ and a thin step $\Delta\theta$ at the top [[1]](#stull "Stull (2017) · pp. 697–698, Figs. 18.16–18.17, Eqs. 18.6–18.9 · Area under the morning profile, slab with a step, and the flux at the top."). The layer takes in air at the *entrainment velocity* $w_\text{e}$. Measure the rise of the top relative to the air there [[2]](#wh "Wallace & Hobbs (2006) · p. 399, Eqs. 9.27–9.28 · The top moves with the surrounding air as well as through it."). If both rise together at the same speed, entrainment is zero. If the air above has no mean vertical motion, $w_\text{e}=dh/dt$. The slab gains the heat from both ends, the step grows as the layer climbs the profile and shrinks as the layer warms, and the ratio $A$ closes the set.

<a id="theory-7.2.3-eq2" tabindex="-1"></a>
[Equation 7.2.3.2](#theory-7.2.3-eq2) · Slab budget

$$
\begin{aligned}
h\,\frac{d\theta_\text{m}}{dt}&=(1+A)F, \\[4pt]
\frac{d\Delta\theta}{dt}&=\gamma\,w_\text{e}-\frac{d\theta_\text{m}}{dt}, \\[4pt]
w_\text{e}\,\Delta\theta&=A\,F.
\end{aligned}
$$

<a id="theory-7.2.3-p7"></a>
Multiply the second line by $h$, use the other two and add $\Delta\theta\,dh/dt=AF$. The left side becomes $d(h\Delta\theta)/dt$ and the right side $\gamma h\,dh/dt-F$. Integrate from zero depth.

<a id="theory-7.2.3-eq3" tabindex="-1"></a>
[Equation 7.2.3.3](#theory-7.2.3-eq3) · Heat added by the ground

$$
F\,t=\tfrac12\gamma h^2-h\,\Delta\theta.
$$

<a id="theory-7.2.3-p8"></a>
The first term is the triangle under the dawn profile and the second is what the step leaves out. Try a step that grows in proportion to the depth, $\Delta\theta=a\gamma h$ with a constant $a$. The third line of the budget then gives $a\gamma h^2=2AFt$. Put this in [Equation 7.2.3.3](#theory-7.2.3-eq3) and you find $\gamma h^2=2(1+2A)Ft$, which is [Equation 7.2.3.1](#theory-7.2.3-eq1), and

<a id="theory-7.2.3-eq4" tabindex="-1"></a>
[Equation 7.2.3.4](#theory-7.2.3-eq4) · Step at the top

$$
\Delta\theta=\frac{A}{1+2A}\,\gamma h.
$$

<a id="theory-7.2.3-p9"></a>
Liu, Fedorovich and Huang give the same result in scaled variables [[5]](#liu "Liu, Fedorovich & Huang (2018) · §2.1, p. 2185, Eqs. 1, 5 and 6 · Heat budget, depth and step for a layer without shear."). Setting $A=0$ recovers the simple triangle, which books call *encroachment*. The layer still takes in air then, only without a step in warmth. Double both the flux and $\gamma$ and the depth stays at 1227 m, while the layer warms by 10.5 K instead of 5.3.

<a id="theory-7.2.3-p10"></a>
Check the heat. After 21,600 s the ground has supplied $Ft=2687$ K m. The slab stands at 305.26 K and 1226.6 m, so it gained $5.257\times1226.6-\tfrac12\times0.005\times1226.6^2=2687$ K m. Entrained heat does not appear in this sum. It moves warmth from the hatched triangle down into the layer.

<a id="theory-7.2.3-p27"></a>
Now keep the night’s cold. It is a deficit of $1.08\times10^6/(\rho c_\text{dry})=896$ K m, which we let fade evenly from the ground to 100 m. We stepped the same budget through that dawn. The top passes 100 m after 1.5 hours. Once it is far above the cold air, the law is the same with $Ft$ replaced by $Ft-896$ K m, which gives 1001 m at six hours. If the air from the cold layer up to 1200 m had been mixed the day before, the budget lets the top pass 1200 m after two hours. That is the earliest time. The budget has no speed limit, and real eddies need some ten minutes or more to climb so far.

<a id="theory-7.2.3-p12"></a>
In fair weather the air above often sinks. If it sinks at $Dz$ at height $z$, with a constant spreading rate $D$, the layer takes in air at $w_\text{e}=dh/dt+Dh$, and the profile above is squeezed and steepens as $\gamma e^{Dt}$. Work with $h_\text{d}=h\,e^{Dt}$, the height that the air now at the top had at dawn. Its rate of change is $e^{Dt}w_\text{e}$. Written with $h_\text{d}$ in place of $h$ and $F\,e^{Dt}$ in place of $F$, the budget is line for line [Equation 7.2.3.2](#theory-7.2.3-eq2) with no sinking. So $\gamma h_\text{d}^2=2(1+2A)\int_0^t F\,e^{Dt'}dt'$, and with a steady flux

<a id="theory-7.2.3-eq5" tabindex="-1"></a>
[Equation 7.2.3.5](#theory-7.2.3-eq5) · Growth under sinking air

$$
h=e^{-Dt}\sqrt{\frac{2(1+2A)F}{\gamma}\;\frac{e^{Dt}-1}{D}}.
$$

<a id="theory-7.2.3-p13"></a>
With $D=5\times10^{-6}$ s⁻¹ the air at 1 km sinks 18 m in an hour, and after six hours the layer is 1131 m deep where it would have reached 1227 m. As $D$ goes to zero the earlier law returns. Smoke follows the air taken in, so under sinking air use $w_\text{e}$ in place of $dh/dt$ in [Equation 7.2.3.7](#theory-7.2.3-eq7). The smoke then goes on changing even when the depth stands still.

</details>

### Does the heat add up on a real day?

<a id="theory-7.2.3-p14"></a>
Weather balloons rise from Lindenberg, southeast of Berlin [[6]](#sondes "Kirsch et al. (2022) · Lindenberg soundings released near 04:45, 10:45 and 16:45 UTC, 7 June 2021."), and a mast on grass 5 km away at Falkenberg measures the heat flux [[7]](#falkenberg "Becker et al. (2024) · Falkenberg, eddy covariance at 2.3 m, 30-minute averages, 7 June 2021."). We chose 7 June 2021 by rules fixed before we looked at any temperature or flux. Between the launches at 04:45 and 16:45 UTC the air up to 1900 m gained 4.8 MJ above each square metre. The heat flux measured at the mast, in averages of 30 minutes, adds up to 2.9. That is about 60%.

<a id="theory-7.2.3-p15"></a>
The predicted depth fell short as well. Starting from the real dawn profile and the measured flux, with $A=0.2$, the same budget gives 1264 m. The afternoon balloon found the top of the stirred layer at 1900 m. More entrainment cannot supply the missing heat, because it only moves warmth around inside the column.

<a id="theory-7.2.3-p16"></a>
What did we leave out? Look for something that could explain both misses. The mast stands on grass, and 30% of the land within 10 km is pine forest, so the ground as a whole may have given more heat. An instrument that averages along a path of about 5 km gave 1.8 times the mast’s heat [[8]](#scintillometer "Päschke, Becker & Beyrich (2023) · Falkenberg to Lindenberg path, 7 June 2021, 10-minute values. The heat flux relies on similarity theory. Land cover from the file header."), a little more than the air gained. Put that heat into the same budget and the depth comes out at 2049 m, where the balloon gave 1900 m by one rule and 2070 m by the other. We turned to this instrument after seeing the mast’s flux, so treat it as a clue.

<a id="theory-7.2.3-p28"></a>
Warm air blowing in could fill the gap in heat. At the balloons’ mean wind of about 5 m s⁻¹ the afternoon’s air would have been some 200 km away at dawn, and a change of 0.4 K per 100 km along the way would be enough. It explains the depth only if the warming was strongest low down. Warm every height alike and the whole profile shifts, with the same climb ahead of the eddies. Sinking air is a weaker candidate. It warms the air at a given height, but it also holds the layer down, which makes the second miss worse. Something besides the ground was at work, because the air between 2 and 3 km, above the stirred layer, warmed by 2 K as well.

<details class="theory-proof">
<summary>Show full derivation · Inputs for 7 June 2021</summary>

<a id="theory-7.2.3-p17"></a>
Our first rules named a site in North Dakota, but its flux data needed an account. We wrote new rules for Lindenberg before opening any of its data. They asked for mean cloud cover of at most two eighths with no hour above four, no rain, mean wind of at most 5 m s⁻¹, two complete soundings, and at least 90% usable flux values [[9]](#dwd "Deutscher Wetterdienst · Hourly cloud cover, precipitation and wind, station 03015 Lindenberg, 05 to 17 UTC. The list of soundings came from IGRA v2.2."). We later changed how the levels in a sounding were counted, which did not change the day. All 25 half-hour fluxes that touch the window were flagged good. We use $\rho=1.191$ kg m⁻³ from the two surface readings, so 1000 K m is 1.20 MJ m⁻². Heights count from the launch site. The parcel depth is the first height above 500 m where the virtual potential temperature exceeds its mean between 100 and 500 m by 0.5 K. The gradient depth is the steepest rise of $\theta$ over 100 m. The predictions step the budget of [Equation 7.2.3.2](#theory-7.2.3-eq2) up the measured dawn profile with the measured fluxes. The heat comparison is a balance between two sums.

<a id="theory-7.2.3-eq6" tabindex="-1"></a>
[Equation 7.2.3.6](#theory-7.2.3-eq6) · Heat gained, heat measured and heat missing

$$
\int_0^{h}(\theta_\text{pm}-\theta_\text{am})\,dz=\int F\,dt+M.
$$

<a id="theory-7.2.3-p29"></a>
On the left is the warming between the dawn and afternoon balloons, added up to the observed depth. The first term on the right is the mast’s flux, added over the same twelve hours. $M$ is the heat that the mast did not see, and it is the difference between the two.

| 04:45 to 16:45 UTC | Value |
| --- | ---: |
| Mean sensible heat flux at the mast | 67 W m⁻² |
| Heat supplied at the mast | 2433 K m |
| Heat gained by the air to 1900 m | 3995 K m |
| Heat gained by the air to 2070 m | 3986 K m |
| Heat gained between 2 and 3 km | 2076 K m |
| Heat from the path average | 4342 K m |
| Depth predicted, $A=0$ and 0.2 | 1067 and 1264 m |
| Depth predicted from the path average, $A=0$ and 0.2 | 1733 and 2049 m |
| Depth observed, parcel and gradient | 1900 and 2070 m |

<a id="theory-7.2.3-p18"></a>
At dawn $\theta$ rose by 8.5 K in the lowest 450 m and then by only about 1.8 K km⁻¹ up to 2.5 km. Once the morning’s heat has worked through that steep rise, little stands in the way, and a modest error in the heat becomes a large error in the depth. The missing heat $M$ is 1563 K m, or 43 W m⁻² for twelve hours. The mast’s own energy budget closed to 90%. Counting all of the rest as sensible heat would add 1117 K m, which is still too little. A bias of 0.1 K between the balloons would change the air’s gain by 190 K m. The flux measured at the mast was 61% of the gain by the steps above. Changing the depth rule, the times or the air density one at a time gave 60 to 67%, with one exception. If the depth is set by the steepest rise of virtual potential temperature, it jumps to an old inversion at 3040 m, and the ratio falls to 40%. The heat falls short every time.

</details>

### Cleaner air or dirtier?

<a id="theory-7.2.3-p19"></a>
Return to our easy morning, without the night’s cold air, and put the fire out for a moment. At dawn the lowest 100 m hold 50 µg m⁻³ of smoke and the air above holds 10. The stirred layer grows past 100 m within three minutes, and then the smoke begins to change. Let $C$ be the concentration in the stirred layer, $C_\text{above}$ that of the air just above it, and $E$ the smoke added at the ground per square metre and second. Each slice of new air arrives with its own smoke and has to be brought to the concentration of the layer, so only the difference $C_\text{above}-C$ counts [[3]](#sp "Seinfeld & Pandis (2016) · Ch. 25, p. 1017, Eq. 25.14 · Box of changing height with emission and entrainment from above. We drop reaction, deposition and sideways transport.").

<a id="theory-7.2.3-eq7"></a>
[Equation 7.2.3.7](#theory-7.2.3-eq7) · While the layer grows, with no sinking air and no losses

$$
h\,\frac{dC}{dt}=E+(C_\text{above}-C)\,\frac{dh}{dt}.
$$

<a id="theory-7.2.3-p20"></a>
Move $C\,dh/dt$ to the left. The two terms on that side join into the rate of change of $hC$, the smoke above each square metre. Let the air above hold the same concentration at every height and let the fire burn steadily. Starting from a smoky layer $h_0$ deep at concentration $C_0$, the changes add up to a sum you can do by hand.

<a id="theory-7.2.3-eq8"></a>
[Equation 7.2.3.8](#theory-7.2.3-eq8) · Smoke above each square metre

$$
h\,C=h_0\,C_0+(h-h_0)\,C_\text{above}+E\,t.
$$

<a id="theory-7.2.3-p30"></a>
At dawn the lowest 100 m held 5000 µg above each square metre. The air from there to 1227 m held about 11,270. Six hours later the whole 16,270 is spread evenly, and the concentration is 13.3 µg m⁻³. That is about a quarter of what it was at dawn, and no smoke is gone. The layer in fact holds three times as much as before, in twelve times the room. Follow it down the solid curve on the right of the figure. Now swap the two numbers, 10 below and 50 above. The dashed curve climbs to 46.7. The same growth, on the same morning, has made the air at the ground nearly five times as smoky.

<a id="theory-7.2.3-p21"></a>
So depth alone cannot tell you the direction of the change. If there is no fire, the air near the ground gets cleaner when the air above is cleaner, and dirtier when that air is dirtier. The heat ratio $A$ says nothing about smoke. And smoke above is no rarity. When the sun goes down the heating stops, and much of the day’s smoke stays aloft over the shallow night layer [[1]](#stull "Stull (2017) · §18.3, p. 692, Figs. 18.8–18.9 · The residual layer keeps the pollutants of the day before."). The next morning’s growth can bring it back down.

<a id="theory-7.2.3-p22"></a>
Light the fire again and let it burn for the whole six hours. It adds 10,800 µg above each square metre, which is 8.8 µg m⁻³ in the final layer. The morning with cleaner air above now ends at 22.1 and the one with smokier air at 55.5. Go back to the first of them, with 50 at dawn. How smoky must the air above be for the layer to end at 50 again? Without the fire the answer is 50. With it, a little over 40 is enough.

```python
import numpy as np

at_ground, above = 50.0, 10.0  # smoke at dawn, below and above 100 m, µg/m³
fire = 0.0  # smoke added at the ground, µg/(m² s)
heat = 150 / (1.2 * 1005)  # W/m² turned into K m/s
gradient, ratio = 0.005, 0.2  # K/m, and heat drawn down over heat from below
hours = np.array([0.5, 2, 4, 6])
seconds = 3600 * hours
depth = np.sqrt(2 * (1 + 2 * ratio) * heat * seconds / gradient)
burden = at_ground * 100 + above * (depth - 100) + fire * seconds
for t, h, m in zip(hours, depth, burden):
    print(f"{t:3} h  {h:5.0f} m  {m / h:5.1f} µg/m³")
```

```text
0.5 h    354 m   21.3 µg/m³
2.0 h    708 m   15.6 µg/m³
4.0 h   1001 m   14.0 µg/m³
6.0 h   1227 m   13.3 µg/m³
```

<a id="theory-7.2.3-p23"></a>
Now change the settings and compare the last line of each run.

| Run | `at_ground` | `above` | `fire` | Last line, µg m⁻³ |
| --- | ---: | ---: | ---: | ---: |
| Smokier sky | 10 | 50 | 0 | 46.7 |
| Just short of balance | 50 | 40 | 0.5 | 49.6 |
| Just past balance | 50 | 41 | 0.5 | 50.5 |
| Fire lit, cleaner sky | 50 | 10 | 0.5 | 22.1 |

<a id="theory-7.2.3-p34"></a>
In the last run look at every line. The layer grows more and more slowly, and the fire does not slow down. For about two hours the smoke thins, and then it thickens again.

<a id="theory-7.2.3-p31"></a>
Particula does not calculate a mixing depth. You supply it. Growth from $h_0$ to $h$ thins what is there by $h_0/h$, so give its [dilution](../../guide/processes/dilution.md#boundaries-and-example) step a coefficient of $\ln(h/h_0)$ divided by the time step. That step brings in clean air. The guide shows how to add a gas that arrives with the air. For smoke particles you must also supply their sizes and composition.

### Back to the field

<a id="theory-7.2.3-p24"></a>
We asked what sets the depth. By day it is the heat added since dawn, set against the stability of the air it has to climb through. At night the heat flows down, and the wind’s stirring is confined to a shallow layer whose depth the heat flux alone cannot tell us. And is deeper better? Growth pulls the smoke toward whatever the air above holds, while the fire keeps adding its own.

<a id="theory-7.2.3-p32"></a>
A clear sky and a light wind are not enough for the heat sum to work. The day at Lindenberg had both, and the sum gave two thirds of the depth. The mast may not have stood for all the land around, or warm air may have blown in. One day cannot say which. That day tested the heat and the depth. We have no smoke measurements from it, so the smoke rule rests on the budget alone.

> Before you blame or credit the fire, ask how deep the air was stirred, what lay above it and whether it is still the same air. Then compare the smoke in the whole column as well as the reading at the ground.

<a id="theory-7.2.3-p25"></a>
We spread the smoke through the layer all at once. A real puff leaves one fire and needs time to fill the depth, and on the way it is much denser than any average. How does it spread? [Section 7.3](plume-dispersion.md) follows it.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="stull"></a>
[1] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. P. 69, Eq. 3.39. Pp. 73–74, Eqs. 3.52–3.56 and Fig. 3.9. P. 689. P. 692, Figs. 18.8–18.9. Pp. 697–698, Eqs. 18.6–18.9 and Figs. 18.16–18.17. P. 703, Eqs. 18.16 and 18.19a. P. 706. Pp. 711–713, Eqs. 18.36 and 18.38a and Fig. 18.25. Return to [the balance](#theory-7.2.1-p1), [the Bowen ratio](#theory-7.2.1-p3), [the covariance](#theory-7.2.2-p2), [eddy speed](#theory-7.2.2-p4), [averaging time](#theory-7.2.2-p5), [night depths](#theory-7.2.2-p8), [the heat ratio](#theory-7.2.3-p4), [the slab](#theory-7.2.3-p6), [virtual temperature](#theory-7.2.2-p14) or [smoke left aloft](#theory-7.2.3-p21).

<a id="wh"></a>
[2] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 381–382, Fig. 9.8 and p. 386. Pp. 398–399, §9.4.1 and Eq. 9.27. Pp. 399–400, Eqs. 9.29–9.31. P. 399, Eqs. 9.27–9.28. Return to [the direction of heat flow](#theory-7.2.2-p3), [entrainment](#theory-7.2.3-p3), [the heat flux ratio](#theory-7.2.3-p4) or [the moving top](#theory-7.2.3-p6).

<a id="sp"></a>
[3] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). P. 696, Eq. 16.124 and Table 16.2. P. 794. P. 1017, Eq. 25.14. Return to [mixing time](#theory-7.2.2-p4), [the Obukhov length](#theory-7.2.2-p16) or [the smoke budget](#theory-7.2.3-p19).

<a id="foken"></a>
[4] Thomas Foken, Florian Wimmer, Matthias Mauder, Christoph Thomas and Claudia Liebethal (2006). “Some aspects of the energy balance closure problem.” *Atmospheric Chemistry and Physics* 6, 4395–4402. [doi:10.5194/acp-6-4395-2006](https://doi.org/10.5194/acp-6-4395-2006). Table 2, p. 4399. Return to [averaging time](#theory-7.2.2-p10).

<a id="liu"></a>
[5] Cheng Liu, Evgeni Fedorovich and Jianping Huang (2018). “Revisiting entrainment relationships for shear-free and sheared convective boundary layers through large-eddy simulations.” *Quarterly Journal of the Royal Meteorological Society* 144, 2182–2195. [doi:10.1002/qj.3330](https://doi.org/10.1002/qj.3330). P. 2185, Eqs. 1, 5 and 6. Return to [the growth law](#theory-7.2.3-p9).

<a id="sondes"></a>
[6] B. Kirsch, B. Stiehle, U. Löhnert and F. Ament (2022). *Radiosonde profile measurements during FESSTVaL 2021*, version 00. Universität Hamburg. [doi:10.25592/uhhfdm.10279](https://doi.org/10.25592/uhhfdm.10279). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), accessed 22 December 2026. We converted units, averaged and integrated the data. Return to [the observed day](#theory-7.2.3-p14).

<a id="falkenberg"></a>
[7] C. Becker, N. Samtleben, F. Beyrich and U. Rummel (2024). *Standard Meteorology at surface and different heights, Turbulent fluxes, Radiation fluxes, Soil temperature (2021) from FESSTVaL in Falkenberg, Germany*, version 2024_v02. Universität Hamburg. [doi:10.25592/uhhfdm.14516](https://doi.org/10.25592/uhhfdm.14516). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), accessed 22 December 2026. We converted units, averaged and integrated the data. Return to [the observed day](#theory-7.2.3-p14).

<a id="scintillometer"></a>
[8] E. Päschke, C. Becker and F. Beyrich (2023). *Regional-scale vertical fluxes from an optical-microwave scintillometer during FESSTVAL 2021*, version 2023_v01. Universität Hamburg. [doi:10.25592/uhhfdm.11980](https://doi.org/10.25592/uhhfdm.11980). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), accessed 22 December 2026. We converted units and integrated the data. Return to [the path average](#theory-7.2.3-p16).

<a id="dwd"></a>
[9] Deutscher Wetterdienst, Climate Data Center. [Hourly station observations for Germany](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/) of cloud cover, precipitation and wind, station 03015 Lindenberg, historical files to 31 December 2025. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), accessed 22 December 2026. Return to [the choice of day](#theory-7.2.3-p17).
