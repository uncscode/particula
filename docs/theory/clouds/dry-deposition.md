---
theorySection: true
theorySymbols:
  F: local-net-flux@theory-6.5.1-p2
  c: local-concentration@theory-6.5.1-p2
  v: local-deposition-or-settling-velocity@theory-6.5.1-p3
  h: local-sensor-height@theory-6.5.1-p7
  k: local-fractional-loss-rate@theory-6.5.1-p7
  r: local-transfer-resistance@theory-6.5.1-p13
  K: local-eddy-diffusivity@theory-6.5.2-p20
  z: local-height-above-zero-plane@theory-6.5.2-p20
  u: local-friction-velocity@theory-6.5.2-p1
  κ: local-von-karman-constant@theory-6.5.2-p21
  d: local-particle-diameter@theory-6.5.2-p22
  A: local-grass-element-size@theory-6.5.2-p22
  a: local-collection-coefficient@theory-6.5.2-p22
  p: local-collection-exponent@theory-6.5.2-p22
  g: local-gravitational-acceleration@theory-6.5.2-p22
  s: local-resistance-coordinate@theory-6.5.3-p20
  J: local-whole-downward-flux@theory-6.5.3-p20
  H: local-layer-depth@theory-6.5.3-p9
  τ: local-layer-lifetime@theory-6.5.3-p10
description: Read what an upward flux says about removal, add up the waits that slow the uptake of a gas or particle, and turn a deposition velocity into a layer lifetime.
---

# 6.5 Dry deposition and surface resistance

<a id="theory-6.5"></a>
<a id="theory-6.5-fig1"></a>
![The same grass in two winds. Under the label this wind, 9 round specks of nitric acid and 9 square specks of ozone have landed. Under twice the wind, 18 round specks and 10 square specks have landed. Each gas starts at 9 on its own scale, so compare round with round and square with square. The seven pale dots in the lower right corner are the Particula mark.](../../images/dry-deposition/toc.svg)

<a id="theory-6.5-p1"></a>
Grass takes gases and particles out of the air even when no rain falls. This is *dry deposition*. Its speed is the amount that lands on each square meter per second, divided by the concentration in the air. We measure the wind by its drag on the grass, as a *friction velocity*. In our calculation, doubling the friction velocity makes nitric acid, a gas, land twice as fast, and ozone only a tenth faster. A *wait* is a resistance, in seconds per meter. Nitric acid waits mostly for the air to bring it down, but ozone waits mostly at the leaf, where wind helps little. The waits add, and the longest counts most.

<a id="theory-6.5-p3"></a>
An instrument on a tower sees neither wait. It measures a *net flux*, all that eddies, swirls of air, carry up past it minus all that they carry down. Falling is not in it. Over one French meadow the net for particles about 0.5 µm across pointed up in most half-hours of a June campaign. Yet artificial grass in the same field kept collecting a dye of similar size. By itself, the flux above a surface shows neither the longest wait nor how much the surface removed.

<a id="theory-6.5-p4"></a>
For a comparison with removal by rain, follow the [falling particles in a dry column](cloud-processing-wet-deposition.md#theory-6.4.4-p10) in Part II.

## Knowledge graph

<a id="theory-6.5-fig2"></a>
<img src="../../images/dry-deposition/graph.svg" width="360" alt="Map of a triangle on a white card headed The waits add. The longest counts most. The corners are the open air at the top, the still skin of air at the lower left and the leaf at the lower right. The triangle is divided into three lands, each named for the wait that is longest there. A key under the headline reads: nearer a corner, more of the wait is there. Each substance stands where its share of the total wait puts it. Nitric acid, a round mark, stands on the left edge in the air land and moves down at 20 millimeters per second, or 40 in twice the wind. A particle 10 micrometers in diameter stands just below it on the same edge, at 19.6 and then 37.3, because it waits in the air and the skin too. A particle 0.1 micrometers in diameter stands almost at the skin corner, at 1.3 and then 2.6. A note says that the particles are placed by the revised fit, which also gives their speeds. Ozone, a square mark, stands near the leaf corner, at 4.0 and then only 4.5. Wind pushes on the whole left edge, drawn as one bar with two equal arrows, and shortens both waits there. Below, two levers point up to the corners. Particle diameter sets the skin wait: a particle of 0.01 micrometers wiggles through the skin and one of 0.1 stays in it. Open leaf pores shorten the wait at the leaf. The 10 micrometer particle is drawn again beside the triangle with a dashed path to the ground, because it also falls. Its speeds include that fall. Above, an eye on a tower looks at a box holding four things: taken up, stored, growth and given back. Stored is a tank whose level has risen above a dashed mark. Growth is an arrow from a small particle to a large one. The tower measures eddy transport. Its box omits settling through the top. The speed sets what is taken up. A short arrow rises from the leaf corner, because a leaf can give back ammonia. That can turn the net upward. The speeds are calculated for grass in neutral air. Drawn sizes are schematic.">

<a id="theory-6.5-p2"></a>
The corners are the open air, the *skin* (the thin layer of still air on a leaf) and the leaf. Each mark's place is its share of the total wait, and the particle places depend on a fit to field data. Nitric acid sits on the left edge, between air and skin, because our leaf does not hold it back. A 0.1 µm particle sits at the skin and ozone near the leaf. Wind shortens both waits on that edge, so nitric acid and the small particle both double their speed. A 10 µm particle also falls, and its speeds include that. The tower sees only what eddies carry. The box above the triangle omits one arrow in the budget below, the particles falling in through the top.

<a id="theory-6.5.1"></a>
## 6.5.1 Surface flux and deposition velocity

<a id="theory-6.5.1-p1"></a>
In June 2016 an instrument stood 5 m above a meadow at Lusignan, France. For particles about 0.5 µm across, the net flux pointed up in 126 of the 132 half-hours that passed the author's tests. Had the grass stopped collecting? Artificial grass set out in the same field had not. Nine times, particles of a fluorescent dye were released upwind, half of their mass in sizes below 0.6 µm. Each time dye was washed from the trays, measured as mass, not as a number [[1]](#pellerin "Pellerin (2017) · pp. 102, 104–106 and 136–137 for the methods, sizes and heights, p. 144, Table 3.14, p. 145, Table 3.15, and p. 146 · Fluorescein on synthetic grass, and flux of the ambient stage at 0.484 micrometers."). These sizes are *aerodynamic diameters*, those of water drops that fall equally fast.

<a id="theory-6.5.1-p2"></a>
Turn both into speeds. Let $F$ be the net flux carried by eddies, the number of particles (for a gas, the mass) that crosses a square meter each second, [counted positive upward](../measurements/turbulent-fluxes.md#theory-10.34.1-p2), and $c$ their concentration at the instrument. In June $F/c$ averaged 2.65 mm s⁻¹ up, our mean over all 132 half-hours. $F$ leaves out falling.

<a id="theory-6.5.1-p3"></a>
The *deposition velocity* $v_\text{d}$ is the gross amount the surface takes, per area and time, divided by $c$, positive downward. It always belongs to a height, a size range and a basis such as number or mass. The 2.3 mm s⁻¹ for the artificial grass comes from the dye retained until washing, with $c$ measured at 0.2 m. It measures gross capture only if tracer loss before recovery is negligible. Section 10.34 gave the same name to [$-F/c$](../measurements/turbulent-fluxes.md#theory-10.34.1-eq2). The two agree if the air below the instrument is steady, only uptake acts in it and falling is negligible. Agreement does not prove the reverse, because other terms can cancel.

<a id="theory-6.5.1-fig1"></a>
![Two stacked bar panels, June 2016 above and September–October 2016 below, show particle transfer speeds over grass in millimeters per second. Bars above the zero line mean up, to the air. Bars below it mean down, to the grass. In June the solid bar for dye washed from grass, labeled source's mean, reaches 2.3 down, with circles for 8 single tests from 1.3 to 3.3. The solid bar for the flux in all half-hours points the other way, 2.65 up. A hatched bar for only the downward half-hours reaches 0.7 down. In autumn the washed bar, again the source's mean, reaches 2.46 down, with 17 single tests from 0.6 to 4.9. The flux in all half-hours is 0.27 up, close to zero, and the hatched bar reaches 1.99 down.](../../images/dry-deposition/test.svg)

<a id="theory-6.5.1-p4"></a>
[**Figure 6.5.1.1.**](#theory-6.5.1-fig1) Artificial grass held dye after every test shown, yet the flux of ambient particles above the meadow pointed up in June and was near zero in autumn. Solid teal: 0.6 µm dye particles washed from the grass, the means the thesis reports. Circles: single tests we read off its graphs (one June test is hidden). The autumn circles average about 2.27 mm s⁻¹, below the reported mean, and we could not resolve the difference. Solid rust: number flux of ambient 0.48 µm particles at 5 m divided by concentration, our mean of all accepted half-hours. Hatched: only those with downward flux, 6 in June and 15 in autumn. Sizes are aerodynamic diameters. The flux has no correction for storage, growth or water uptake that we could find. Data from [[1]](#pellerin "Pellerin (2017) · pp. 144–146 and 155–158 · Mean speeds and counts of downward and upward half-hours, and mean speeds of the washed tracer.").

<a id="theory-6.5.1-p5"></a>
In autumn 17 of 19 releases gave a value, and dye landed in all of these, while the average flux over 27 half-hours was close to zero. The author takes only the downward half-hours in neutral and stable air, divides both speeds by the friction velocity, and finds that the two methods agree [[1]](#pellerin "Pellerin (2017) · pp. 157–158 for the autumn tests, p. 166 for the choice, pp. 185–186 and Fig. 4.15 for the agreement · Upward and downward half-hours are treated apart. The agreement is for neutral and stable air, after dividing by friction velocity, and the author takes it to confirm that the methods are robust."). We average them all, because a choice by sign fixes the sign of the answer.

<a id="theory-6.5.1-p6"></a>
Below about 0.1 µm, most June fluxes at 5 m pointed down [[1]](#pellerin "Pellerin (2017) · p. 143 and pp. 144–145, Tables 3.14–3.15 · More than 60% of the transfer speeds from 0.006 to 0.122 micrometers pointed down. The thesis calls them deposition."). At 0.5 µm they pointed up, but the comparison is loose. The dye was measured on artificial grass and in air 0.2 m above the ground, and the instrument counted whatever passed at 5 m. Nobody showed that the meadow took up those ambient particles at the same time. But an upward net flux alone does not show that a surface has stopped collecting.

### What else moves the net?

<a id="theory-6.5.1-p12"></a>
Draw a box from the ground to the instrument. With no mean vertical air motion and no net inflow through its sides, the flux that eddies carry through the top is

<a id="theory-6.5.1-eq1"></a>
[Equation 6.5.1.1](#theory-6.5.1-eq1) · What the eddy flux at the tower adds up, per area and time

$$
\begin{aligned}
F={}&\text{given back}-\text{taken up}-\text{gain of the air below}\\
&+\text{net formed or grown into the size range}\\
&+\text{falling in through the top}.
\end{aligned}
$$

<a id="theory-6.5.1-p7"></a>
Taken up includes particles that fall onto the surface. Up to 0.5 µm, falling is at most about 0.01 mm s⁻¹, so we drop the last term. The gain of the air below is *storage*, which [the flux budget in §IV.3.2](../measurements/turbulent-fluxes.md#theory-10.34.2-eq2) shows how to measure. When the air below loses particles, the gain is negative and pushes the flux up. Suppose clean air mixes in from above. Let the concentration be the same from the ground to a sensor at height $h$, and fall at the relative rate $k$. With uptake as the only other term,

<a id="theory-6.5.1-eq2"></a>
[Equation 6.5.1.2](#theory-6.5.1-eq2) · Uptake hidden by a falling concentration

$$
\frac{F}{c}=k\,h-v_\text{d} .
$$

<a id="theory-6.5.1-p8"></a>
How fast must the air lose particles to hide an uptake of 2.3 mm s⁻¹, or to turn it into the June flux? The 2.3 was found with air at 0.2 m, inside the grass, and we cannot convert it.

| Loss rate $k$ needed | Sensor at 5 m | Sensor at 30 m |
| --- | ---: | ---: |
| To hide 2.3 mm s⁻¹, assumed at both heights | 1.7 per hour | 0.28 per hour |
| To show 2.65 mm s⁻¹ up instead | 3.6 per hour | 0.59 per hour |

<a id="theory-6.5.1-p9"></a>
At 1.7 per hour (unrounded 1.66) only 19% of the particles would be left after an hour. Under a tall tower, storage can hide uptake for a while. At 5 m it is a poor explanation for 126 half-hours.

<a id="theory-6.5.1-p10"></a>
Growth is another candidate. Particles too small to be counted can take up vapor and enter the counted range. The author suspects this, since the meadow had been fertilized a week before the June campaign [[1]](#pellerin "Pellerin (2017) · pp. 136 and 147 for the fertilizer, p. 165 · Suspected conversion of gas to particles. A hypothesis of the author, not a measurement."). Water uptake and particles from the field are possible too.

### Can a surface give back?

<a id="theory-6.5.1-p11"></a>
Yes. A leaf holds dissolved ammonia. Let $c_\text{s}$ be the gas concentration in equilibrium with it, and $F_0$ the net exchange at the surface itself, positive upward like $F$. While the same flux passes all heights, it follows the difference,

<a id="theory-6.5.1-eq3"></a>
[Equation 6.5.1.3](#theory-6.5.1-eq3) · Exchange with a surface that can give back

$$
F_0=-\frac{c-c_\text{s}}{r_\text{t}},
$$

<a id="theory-6.5.1-p13"></a>
where $r_\text{t}$, in s m⁻¹, is the *total resistance*, all that slows the way to the leaf. At $c=c_\text{s}$ the surface exchanges nothing, and in cleaner air the leaf gives off ammonia. For a surface that gives nothing back, $c_\text{s}=0$ and $v_\text{d}=1/r_\text{t}$.

<a id="theory-6.5.1-p18"></a>
The tower sees this $F_0$ only when the other terms of [Equation 6.5.1.1](#theory-6.5.1-eq1) add up to zero. Even over a surface that exchanges nothing, the tower flux points up when clean air from above thins the ammonia below.

<a id="theory-6.5.1-p14"></a>
Over Dutch grass that had not been fertilized for at least ten years, the flux of ammonia changed sign at 7.0 µg m⁻³ on average. Single events ranged from 0.5 to 29.7 [[2]](#wichink "Wichink Kruit (2010) · pp. 81–82 and 92, Fig. 3.6 · Air concentration at which the flux changed direction in dry, non-stable daytime air. The abstract gives 7.0 ± 5.1 without saying what the ± is. We read it as the spread of events.").

| Dutch grass, 2004, about a month each | Ammonia in the air | Mean net flux |
| --- | ---: | ---: |
| Summer | 13.3 µg m⁻³ | 4 ng m⁻² s⁻¹ up |
| Autumn | 6.4 µg m⁻³ | 24 ng m⁻² s⁻¹ down |

<a id="theory-6.5.1-p15"></a>
The season with more ammonia in the air had the net emission. The investigators explain it by warm, dry leaves, which raise $c_\text{s}$ [[2]](#wichink "Wichink Kruit (2010) · pp. 81–82, 84 and 88–92, Figs. 3.4–3.6 · Mean concentrations and fluxes over 28 days in summer and 31 days in autumn, explained there by leaf temperature and wetness. The text on p. 91 gives 13.5 and 6.3 for the concentrations. Their height is not stated. Air was sampled at 1, 2.5 and 4 m."). The data therefore do not isolate the effect of concentration.

<a id="theory-6.5.1-p17"></a>
So a flux divided by a concentration does not reveal its cause. How fast is the uptake itself, and why do substances differ?

<a id="theory-6.5.2"></a>
## 6.5.2 Aerodynamic and surface resistances

<a id="theory-6.5.2-p1"></a>
We now calculate, for one meadow. The air is *neutral*, neither heated nor cooled from below, at 293.15 K and 101,325 Pa. The wind enters as the [*friction velocity*](../dynamics/wind-erosion.md#theory-12.1.1-eq2) $u_*$, a speed that measures its drag on the grass. Ours is 0.4 m s⁻¹, and "twice the wind" means twice that. The grass has a roughness length $z_0=0.03$ m. Concentrations are taken at $z_\text{r}=5$ m above the [*zero plane*](../agriculture/canopy-exchange.md#theory-17.1.1-p2), the level inside a canopy from which the wind profile counts its height. Over short grass $z_\text{r}$ is nearly the sensor height $h$ of Section 6.5.1.

### Three waits

<a id="theory-6.5.2-p2"></a>
Follow one molecule down. First, eddies must carry it through the open air. Close to a leaf the eddies die out, and it must cross the skin of still air by its own motion. Last, the leaf must take it, through its pores or on its surface. Each step holds the flux back, like a queue. We measure this wait as a *resistance*, the difference in concentration that drives one unit of flux through the step. The *aerodynamic resistance* $r_\text{a}$ belongs to the open air, $r_\text{b}$ to the skin and the *surface resistance* $r_\text{c}$ to the leaf.

<a id="theory-6.5.2-p3"></a>
In steady air, with nothing made, lost or falling on the way, the same flux passes all three steps. The differences in concentration then add, and so do the resistances, $r_\text{t}=r_\text{a}+r_\text{b}+r_\text{c}$. With $c_\text{s}=0$,

<a id="theory-6.5.2-eq1"></a>
[Equation 6.5.2.1](#theory-6.5.2-eq1) · Three waits in a row, for a substance that does not fall

$$
v_\text{d}=\frac{1}{r_\text{a}+r_\text{b}+r_\text{c}}.
$$

<a id="theory-6.5.2-p4"></a>
This is the standard form [[3]](#sp "Seinfeld & Pandis (2016) · pp. 830–831, Eqs. 19.2–19.4 · Three resistances in series, with zero concentration in the surface itself."). Now send four substances down. We assume no leaf wait for nitric acid and choose 200 s m⁻¹ for ozone. The skin wait of a particle comes from a fit to field data, the *revised fit* (2020), which already includes bounce.

| Substance | Air $r_\text{a}$ (s m⁻¹) | Skin $r_\text{b}$ (s m⁻¹) | Leaf $r_\text{c}$ (s m⁻¹) | Longest wait, share of the three | $v_\text{d}$ (mm s⁻¹) | In twice the wind |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Nitric acid | 32 | 18 | 0 | air, 64% | 20.0 | × 2.00 |
| Ozone | 32 | 16 | 200 | leaf, 81% | 4.0 | × 1.11 |
| Particle, 0.1 µm | 32 | 723 | 0 | skin, 96% | 1.3 | × 2.00 |
| Particle, 10 µm, also falls | 32 | 28 | 0 | air, 53% | 19.6 (16.7 from the waits) | × 1.90 |

<a id="theory-6.5.2-p5"></a>
Sizes are now physical diameters, and particles have a density of 1500 kg m⁻³. [Equation 6.5.3.1](#theory-6.5.3-eq1) adds the fall.

### What does the wind tell us?

<a id="theory-6.5.2-p6"></a>
The waits add, so the longest counts most, but not alone. Without the skin, nitric acid would land at 31 mm s⁻¹, not 20. Nitric acid waits mostly in the open air, the 0.1 µm particle in the skin. Yet twice the wind doubles both. The open-air wait $r_\text{a}$ and the skin wait of a gas both shrink as $1/u_*$, and the skin wait of the small particle nearly does. With the leaf wait fixed and nothing given back, a response to wind separates the leaf from the two steps in the air, but not the open air from the skin. The test holds for gases, and for particles so small that falling, striking the leaf and bouncing off do not matter.

<a id="theory-6.5.2-p7"></a>
To tell air from skin, change what crosses the skin. A 0.01 µm particle wiggles faster than one of 0.1 µm and lands at 4.8 instead of 1.3 mm s⁻¹. In the *older fit* (2001) the two speeds are 20 and 4.6, so only the direction is common to both.

<a id="theory-6.5.2-p8"></a>
Doubling the friction velocity reveals even a small leaf wait. With a hypothetical 10 s m⁻¹ held fixed there, nitric acid would gain a factor of 1.71, not 2. The × 1.90 of the 10 µm particle comes from falling instead. Without that it would be × 2.06.

<a id="theory-6.5.2-p13"></a>
In the older fit the 10 µm particle lands at 8.2 mm s⁻¹ and waits longest at the skin (87%). There twice the wind gives × 2.80, because *impaction*, heavy particles striking the leaf where the air turns aside, grows faster than the wind.

### Do real meadows agree?

<a id="theory-6.5.2-p9"></a>
In part. On a Scottish grassland, nitric acid landed at 12.9 mm s⁻¹, close to the 13.8 it would reach if the leaf took everything. Sulfur dioxide reached 10.0 of a possible 14.0 on the same ground, which suggests more resistance at the leaf. These are hourly medians, and a single flux had a typical error of 42% for nitric acid and 67% for sulfur dioxide [[4]](#ramsay "Ramsay et al. (2018) · p. 16959, Table 2 · Medians of deposition velocity, its theoretical maximum and the relative standard error of the flux. The table does not say that the hours after fertilizing were left out, and its largest nitric acid value comes from them, p. 16965.").

<a id="theory-6.5.2-p10"></a>
Over a German meadow ozone landed at 2.6 to 4.4 mm s⁻¹ by day, a total of 227 to 385 s m⁻¹ [[5]](#meszaros "Mészáros et al. (2009) · abstract, p. 1987, and p. 1994, Table 1 · Mean daytime deposition velocities before cutting, after cutting and after fertilizing. The total resistances are our arithmetic."). Our waits for ozone add up to 248, inside that range. But we chose the 200 at the leaf, so this does not test the model.

<a id="theory-6.5.2-p11"></a>
Nor do leaves always take nitric acid freely. On a Dutch heath its apparent $r_\text{c}$, worked out with $c_\text{s}=0$, had a dry daytime median of 15 s m⁻¹ but reached 100 to 200 in warm daytime periods. The authors suspect that, at least in part, ammonium nitrate on the leaves gave off acid vapor, so that $c_\text{s}$ was above zero [[6]](#nemitz "Nemitz et al. (2004) · abstract, p. 989, p. 993, Eq. 6, and p. 997, Table 3 · Canopy resistance of nitric and hydrochloric acid, defined there with zero concentration at the surface. The authors add that evaporating particles probably disturbed the gradients as well.").

<details class="theory-proof">
<summary>Show the calculation · Three resistances, with the program</summary>

<a id="theory-6.5.2-p20"></a>
Let $z$ be the height above the zero plane and $K$ the *eddy diffusivity*, in m² s⁻¹, which says how strongly eddies mix. From here on $c(z)$ is the concentration at height $z$, and $c$ alone is its value at the reference height $z_\text{r}$. For a substance that does not fall, the downward flux $-F$ is $K\,dc/dz$ in the open air. It is the same at every height, so between the roughness length $z_0$ and $z_\text{r}=5$ m it equals the difference in concentration divided by $\int dz/K$. Let $c_1$ and $c_2$ be the concentrations at the top and the bottom of the skin, which passes the same flux. A step without resistance has no difference across it. For the others,

<a id="theory-6.5.2-eq2" tabindex="-1"></a>
[Equation 6.5.2.2](#theory-6.5.2-eq2) · One flux through three steps

$$
\begin{aligned}
-F&=\frac{c-c_1}{r_\text{a}}=\frac{c_1-c_2}{r_\text{b}}=\frac{c_2-c_\text{s}}{r_\text{c}}
=\frac{c-c_\text{s}}{r_\text{a}+r_\text{b}+r_\text{c}},\\
r_\text{a}&=\int_{z_0}^{z_\text{r}}\frac{dz}{K}.
\end{aligned}
$$

<a id="theory-6.5.2-p21"></a>
The last step on the first line adds the three differences. It gives Equation 6.5.1.3, because in this steady air $F=F_0$. In neutral air near the ground $K=\kappa u_*z$, where $\kappa=0.4$ is the von Kármán constant. The skin wait of a gas depends on its *Schmidt number* Sc, the kinematic viscosity of air over the diffusivity of the gas. It is 1.25 for nitric acid and 1.07 for ozone. A formula for vegetation gives [[7]](#hicks "Hicks et al. (1987) · p. 314, Eq. 3 and Table I, and pp. 315–316, Eqs. 5–6 · Aerodynamic and skin resistance, with the factor 2 observed for heat and water vapor over vegetation, a Prandtl number of 0.72 and an exponent often taken as 2/3.")

<a id="theory-6.5.2-eq3" tabindex="-1"></a>
[Equation 6.5.2.3](#theory-6.5.2-eq3) · Air and skin for a gas in neutral air

$$
r_\text{a}=\frac{\ln(z_\text{r}/z_0)}{\kappa u_*},
\qquad
r_\text{b}=\frac{2}{\kappa u_*}\left(\frac{\mathrm{Sc}}{0.72}\right)^{2/3}.
$$

<a id="theory-6.5.2-p22"></a>
A particle of diameter $d$ crosses the skin in three ways. It *diffuses*, jostled by the molecules of the air. It is *intercepted* when it passes within its own radius of a blade. It *impacts* when it is too heavy to turn with the air. Its Schmidt number uses its [Brownian diffusivity](../properties/brownian-motion.md#theory-3.5.1-eq1). The *Stokes number* St compares its inertia with the size $A=2$ mm that the scheme gives to grass, with $v_\text{s}$ its [settling speed](../properties/drag-inertia-settling.md#theory-3.3.3-eq1) and $g$ the acceleration of gravity. The exponential takes off the particles that bounce, so one that stays needs no further wait.

<a id="theory-6.5.2-eq4" tabindex="-1"></a>
[Equation 6.5.2.4](#theory-6.5.2-eq4) · Skin wait of a particle on dry grass

$$
\begin{aligned}
\frac{1}{r_\text{b}}&=3u_*\,e^{-\sqrt{\mathrm{St}}}\left[a_1\,\mathrm{Sc}^{-p_1}+a_2\left(\frac{d}{A}\right)^{p_2}+a_3\left(\frac{\mathrm{St}}{1.2+\mathrm{St}}\right)^{p_3}\right],\\
\mathrm{St}&=\frac{v_\text{s}u_*}{gA}.
\end{aligned}
$$

| Coefficient $a$, exponent $p$ | Diffusion | Interception | Impaction |
| --- | ---: | ---: | ---: |
| Revised fit, used on this page | 0.2, 2/3 | 2.5, 0.8 | 0.4, 1.7 |
| Older fit, for comparison | 1, 0.54 | 0.5, 2 | 1, 2 |

<a id="theory-6.5.2-p23"></a>
The older numbers are those of Zhang and others (2001), as quoted by a textbook [[3]](#sp "Seinfeld & Pandis (2016) · pp. 836–838, Eqs. 19.19–19.27 and Table 19.2 · Particle scheme as quoted there from Zhang et al. (2001), which we did not read, with the values for grass. The book gives 1.2 for grass in the impaction term."). The revised ones were tuned to measured fluxes [[8]](#emerson "Emerson et al. (2020) · Eqs. 1–5, Methods, and SI Appendix, p. 2 and p. 5, Table S1 · Same structure with six coefficients changed step by step to fit fluxes over a pine forest, then compared with other surfaces. The size range is that of the twelve bins listed in Methods. The running text there prints 60 to 100 nanometers, which those bins contradict."). Their authors warn that a good fit does not make the scheme right about mechanisms, so do not read the three terms as measured shares. Their own fluxes cover optical diameters from 0.06 to 1 µm. Outside that range, as at 0.01, 5 and 10 µm, those fluxes do not test the fit.

<a id="theory-6.5.2-p25"></a>
The book gives 1.2 for grass in the impaction term of the older fit [[3]](#sp "Seinfeld & Pandis (2016) · p. 838, Table 19.2 · Value for grass."), while Emerson's table prints 0.8 for it [[8]](#emerson "Emerson et al. (2020) · SI Appendix, p. 5, Table S1 · 0.8 stands in the column for the older fit. The revised column prints a symbol without a number."). With the smaller value our falling particle would land at 11.2 instead of 8.2 mm s⁻¹. For the revised fit that table leaves the number open, and we use the book's value there too. In our own test, the smaller one would give 20.3 instead of 19.6.

<a id="theory-6.5.2-p24"></a>
The program prints the table of four substances. It needs `numpy`, `scipy` and `particula`, which supplies the settling speed, the diffusivity of particles and the viscosity of air. The function `deposition_velocity` adds falling, as [6.5.3](#theory-6.5.3-eq1) explains. For the older fit, write `particle_skin(size, wind, OLDER)` inside `steps`. Do that in a separate copy, because it also changes the results of the program in Section 6.5.3.

```python
import numpy as np
import particula as par
from scipy.special import exprel  # (e^x - 1) / x, equal to 1 at x = 0
TEMPERATURE, PRESSURE, VON_KARMAN = 293.15, 101325.0, 0.4  # K, Pa, no unit
HEIGHT, ROUGHNESS, LEAF_SIZE = 5.0, 0.03, 2e-3  # sensor, z0, grass blade; m
AIR_DENSITY, PARTICLE_DENSITY = 1.204, 1500.0  # kg/m3
# Scale and power of diffusion, interception and impaction on grass
REVISED = (0.2, 2 / 3), (2.5, 0.8), (0.4, 1.7)  # Emerson et al. 2020
OLDER = (1.0, 0.54), (0.5, 2.0), (1.0, 2.0)  # Zhang et al. 2001

def air_wait(friction_velocity):  # r_a in neutral air, s/m
    if friction_velocity <= 0:
        raise ValueError("needs a positive friction velocity in m/s")
    return np.log(HEIGHT / ROUGHNESS) / (VON_KARMAN * friction_velocity)
def gas_skin(schmidt, friction_velocity):  # r_b, s/m
    return 2 / (VON_KARMAN * friction_velocity) * (schmidt / 0.72) ** (2 / 3)
def settling_speed(diameter):  # m to m/s; Particula takes the radius
    return par.particles.get_particle_settling_velocity_via_system_state(
        diameter / 2, PARTICLE_DENSITY, TEMPERATURE, PRESSURE)

def particle_skin(diameter, friction_velocity, scheme=REVISED):  # r_b
    spread = par.particles.get_diffusion_coefficient_via_system_state(
        diameter / 2, TEMPERATURE, PRESSURE)  # Brownian diffusion, m2/s
    schmidt = par.gas.get_dynamic_viscosity(TEMPERATURE) / AIR_DENSITY / spread
    stokes = settling_speed(diameter) * friction_velocity / (9.81 * LEAF_SIZE)
    (diffusion, diffusion_power), (interception, interception_power), (
        impaction, impaction_power) = scheme
    caught = (diffusion * schmidt**-diffusion_power
              + interception * (diameter / LEAF_SIZE) ** interception_power
              + impaction * (stokes / (1.2 + stokes)) ** impaction_power)
    return 1 / (3 * friction_velocity * caught * np.exp(-np.sqrt(stokes)))

def deposition_velocity(air, skin, leaf=0.0, settling=0.0):  # s/m to m/s
    through_air = air * exprel(-settling * air)  # just r_a if nothing falls
    at_leaf = np.exp(-settling * air) / (settling + 1 / (skin + leaf))
    return 1 / (through_air + at_leaf)

GASES = {"nitric acid": (1.25, 0.0), "ozone": (1.07, 200.0)}  # Sc, r_c s/m
PARTICLES = {"0.1 um": 0.1e-6, "10 um": 10e-6}  # diameter, m
def steps(name, wind):  # r_a, r_b, r_c in s/m, v_s in m/s; wind is u*, m/s
    if name in GASES:
        schmidt, leaf = GASES[name]
        return air_wait(wind), gas_skin(schmidt, wind), leaf, 0.0
    size = PARTICLES[name]
    return air_wait(wind), particle_skin(size, wind), 0.0, settling_speed(size)
print("wait, s/m     air  skin  leaf   shares of wait    v_d, mm/s  twice u*")
for name in (*GASES, *PARTICLES):
    waits = np.array(steps(name, 0.4)[:3])
    speed = [1e3 * deposition_velocity(*steps(name, u)) for u in (0.4, 0.8)]
    print(f"{name:11}{waits[0]:6.1f}{waits[1]:6.1f}{waits[2]:6.0f} "
          + "".join(f"{part:6.0%}" for part in waits / waits.sum())
          + f"{speed[0]:11.2f}{speed[1]:7.2f} x{speed[1] / speed[0]:.2f}")
```

```text
wait, s/m     air  skin  leaf   shares of wait    v_d, mm/s  twice u*
nitric acid  32.0  18.1     0    64%   36%    0%      19.99  39.98 x2.00
ozone        32.0  16.3   200    13%    7%   81%       4.03   4.46 x1.11
0.1 um       32.0 722.8     0     4%   96%    0%       1.33   2.65 x2.00
10 um        32.0  27.8     0    53%   47%    0%      19.59  37.27 x1.90
```

</details>

<a id="theory-6.5.2-p12"></a>
Those checks were for gases. A 10 µm particle also falls.

<a id="theory-6.5.3"></a>
## 6.5.3 Settling and layer depletion

<a id="theory-6.5.3-p1"></a>
In still air our 10 µm particle falls at 4.6 mm s⁻¹, its *settling speed* $v_\text{s}$. The waits alone would let it land at 16.7. Can we add the two and get 21.3? Almost. We get 19.6.

<a id="theory-6.5.3-p2"></a>
The plain sum lets particles fall at the concentration found at 5 m, but the grass thins the air below, so fewer are left to fall. Follow the thinning through the open air, and let a leaf catch by falling and by collection side by side. For $r_\text{c}=0$,

<a id="theory-6.5.3-eq1"></a>
[Equation 6.5.3.1](#theory-6.5.3-eq1) · Deposition velocity of a particle that also falls

$$
v_\text{d}=\frac{v_\text{s}}{1-\dfrac{e^{-v_\text{s}r_\text{a}}}{1+v_\text{s}r_\text{b}}}.
$$

<a id="theory-6.5.3-p3"></a>
When the pure numbers $v_\text{s}r_\text{a}$ and $v_\text{s}r_\text{b}$ are small, falling hardly matters and Equation 6.5.2.1 returns. When either is large, $v_\text{d}$ becomes $v_\text{s}$. For the large particle at 5 m, eddies carry 15.0 of the 19.6 mm s⁻¹ and falling the other 4.6. The part for the open air is exact for a steady layer [[9]](#petroff "Petroff & Zhang (2010) · p. 756, Eq. 11 · Called there the exact solution for moving a deposition velocity from one height to another."). [Section 11.3](../marine/spray-flux.md#theory-11.3.2-eq5) derives this same equation for sea spray.

<a id="theory-6.5.3-p4"></a>
The plain sum always exceeds Equation 6.5.3.1, here by 8.8% and never by more than 30%. The authors of the revised fit use it [[8]](#emerson "Emerson et al. (2020) · Eq. 1 · Settling speed plus one over the sum of aerodynamic and surface resistance."), but we take only their coefficients. The error is small beside the doubt about $r_\text{b}$.

<details class="theory-proof">
<summary>Show full derivation · Falling and mixing together</summary>

<a id="theory-6.5.3-p20"></a>
Let $J$ be the whole downward flux, eddies and falling together. At height $z$ the eddies alone carry $-F=J-v_\text{s}c(z)$. In steady air $J$ is the same at every height, but $F$ is not. Falling carries $v_\text{s}c(z)$ and mixing carries $K\,dc/dz$, with $K$ the eddy diffusivity. Measure height by the resistance passed so far, $s=\int dz/K$. It runs from 0 at the top of the skin, $z_0$, to the *aerodynamic resistance* $r_\text{a}$ at the reference height $z_\text{r}$. Write the concentration as $c(s)$. At the skin, falling and collection act side by side on the concentration $c_1=c(s=0)$ there.

<a id="theory-6.5.3-eq2" tabindex="-1"></a>
[Equation 6.5.3.2](#theory-6.5.3-eq2) · One flux, two ways down

$$
\begin{aligned}
J&=v_\text{s}c(s)+\frac{dc}{ds},\qquad J=\left(v_\text{s}+\frac{1}{r_\text{b}}\right)c_1,\\
c(r_\text{a})&=\frac{J}{v_\text{s}}\left(1-e^{-v_\text{s}r_\text{a}}\right)+c_1\,e^{-v_\text{s}r_\text{a}}.
\end{aligned}
$$

<a id="theory-6.5.3-p21"></a>
Insert $c_1$ from the first line into the second and divide by $J$. The left side $c(r_\text{a})/J$ is $1/v_\text{d}$, and Equation 6.5.3.1 follows. The program uses this sum of two terms, since it also works for $v_\text{s}=0$. It puts $r_\text{b}+r_\text{c}$ in place of $r_\text{b}$, so that one function serves gases too. Our particles keep $r_\text{c}=0$. To compare the three rules, write each as the ratio of $v_\text{s}$ to $v_\text{d}$.

<a id="theory-6.5.3-eq3" tabindex="-1"></a>
[Equation 6.5.3.3](#theory-6.5.3-eq3) · The same ratio in three rules

$$
\frac{v_\text{s}}{v_\text{d}}=1-
\begin{cases}
e^{-v_\text{s}r_\text{a}}/(1+v_\text{s}r_\text{b}) & \text{this page},\\
1/\left[(1+v_\text{s}r_\text{a})(1+v_\text{s}r_\text{b})\right] & \text{with the cross term},\\
1/\left(1+v_\text{s}r_\text{a}+v_\text{s}r_\text{b}\right) & \text{plain sum}.
\end{cases}
$$

<a id="theory-6.5.3-p22"></a>
Since $e^{x}\ge1+x$, each line subtracts at least as much as the one above it. So $v_\text{d}$ grows from line to line, and the two shortcuts are never too low. The cross term is that of a textbook [[3]](#sp "Seinfeld & Pandis (2016) · pp. 831–832, Eqs. 19.5–19.7 · Falling is charged at the concentration on top of each layer, with zero concentration below the skin."), which is 3.3% too high for our falling particle. Here $v_\text{s}r_\text{a}=0.146$ and $v_\text{s}r_\text{b}=0.127$.

<a id="theory-6.5.3-p33"></a>
To find the largest excess, hold $t=v_\text{s}(r_\text{a}+r_\text{b})$ fixed. The plain sum is then fixed, and since $1+v_\text{s}r_\text{b}\le e^{v_\text{s}r_\text{b}}$, Equation 6.5.3.1 is smallest at $r_\text{b}=0$. There the excess is $(1+1/t)(1-e^{-t})-1$. It peaks where $e^t=1+t+t^2$, at $t=1.79$, and is 29.8%. The cross-term form equals the plain sum at $r_\text{b}=0$, so its limit is the same.

<a id="theory-6.5.3-p23"></a>
The step at the leaf is a choice. We let falling and collection work side by side. If particles had to settle through the skin as they do through the open air, all resistances would stand in the exponent, a form that a report quotes [[10]](#pnnl "Droppo (2006) · p. 3.8, Eqs. 7 and 9–11 · Mass-consistent form as quoted there from Sehmel and Hodgson (1978) and Venkatram and Pleim (1999), which we did not read. It uses one resistance for all steps."), and the 10 µm particle would land 2.4% slower.

</details>

### Which size lands slowest?

<a id="theory-6.5.3-p5"></a>
Very small particles diffuse quickly, and large ones hit the leaves and fall. In between, as with [particles that rain misses](cloud-processing-wet-deposition.md#theory-6.4.3-p3), there is a slowest size. The revised fit puts it at 0.065 µm, the older one at 1.9 µm.

<a id="theory-6.5.3-fig1"></a>
![Deposition velocity from 0.02 to 100 millimeters per second against particle diameter from 0.01 to 20 micrometers, both logarithmic. The curves and the circles use physical diameter. A solid curve, the revised fit, falls from 4.8 at 0.01 micrometers to a minimum of 1.2 at 0.065 micrometers, then rises to 32 at 20 micrometers. A dashed curve, the older fit, falls from 20 at 0.01 micrometers to a minimum of 0.8 at 1.9 micrometers, then rises steeply to 29. The curves cross near 0.26 micrometers. A dotted line, falling alone, stays below both and climbs to 18 at 20 micrometers. Two overlapping circles for dye washed from artificial grass in a field lie at 0.48 micrometers, at 2.3 and 2.5, between the curves. Squares for plain and triangles for sticky grass in a wind tunnel, labeled size basis unknown, lie far below both curves at 0.08 and 1 micrometers, at 0.1 to 0.23, and near the older curve at 5 micrometers, at 1.6 and 1.4. At 19 micrometers they lie at 22 and 34, close to both curves.](../../images/dry-deposition/size.svg)

<a id="theory-6.5.3-p6"></a>
[**Figure 6.5.3.1.**](#theory-6.5.3-fig1) Two fits put the slowest deposition at very different diameters, and deposits measured on grass follow neither over the whole range. The curves are for 5 m, the dye was measured in air at 0.2 m, and the tunnel points were moved to another height. Curves and circles use physical diameter, and the tunnel's size basis is unknown. Curves: the page program for our meadow, with the revised [[8]](#emerson "Emerson et al. (2020) · SI Appendix, p. 5, Table S1 · Revised coefficients.") and older [[3]](#sp "Seinfeld & Pandis (2016) · pp. 836–838, Eqs. 19.19–19.27 and Table 19.2 · Coefficients as quoted there from Zhang et al. (2001), which we did not read.") coefficients. The authors' own fluxes behind the revised fit span only 0.06 to 1 µm. Dotted: settling speed alone. Circles: reported means for one dye on artificial grass, June (left) and autumn (right), both at 0.48 µm (0.6 µm aerodynamic, median by mass, if the dye has the density we assume) and drawn slightly apart [[1]](#pellerin "Pellerin (2017) · pp. 104–105, 146 and 158 · Size of the dye, and its mean deposition velocity in the two campaigns."). Squares and triangles: plain and sticky grass in a wind tunnel, from Chamberlain (1967) as replotted by Petroff and Zhang [[9]](#petroff "Petroff & Zhang (2010) · p. 762, Fig. 4 · Points as quoted there from Chamberlain (1967), which we did not read. Read by eye to about 15 percent. Moved there to 3.8 m, at friction velocities from 0.25 to 0.55 meters per second. We left out its moorland points and one other grass point."), read by eye.

<a id="theory-6.5.3-p7"></a>
The measured deposits pick no winner. The washed field grass lies between the curves, the wind-tunnel grass far below both at the two smaller sizes. At 5 µm the tunnel grass lies near the older fit, about nine times below the revised one. In a figure by Emerson and colleagues, for half our friction velocity, the revised curve lies two to three times above their own grassland points near 0.1 µm [[8]](#emerson "Emerson et al. (2020) · Fig. 1, grassland panel · Read by eye to about 15 percent: curve 0.63 and points about 0.2 to 0.3 millimeters per second at 0.1 micrometers. The curve is for a friction velocity of 0.2 meters per second, which the points need not share.").

| Diameter | Revised fit | Older fit | Wind-tunnel grass |
| ---: | ---: | ---: | ---: |
| 0.1 µm (tunnel: 0.08 µm) | 1.3 mm s⁻¹ | 4.6 mm s⁻¹ | 0.19 to 0.23 mm s⁻¹ |
| 1 µm | 5.5 mm s⁻¹ | 0.95 mm s⁻¹ | 0.10 to 0.19 mm s⁻¹ |
| 5 µm | 13.6 mm s⁻¹ | 1.8 mm s⁻¹ | 1.4 to 1.6 mm s⁻¹ |

<a id="theory-6.5.3-p8"></a>
That spread is the doubt in our particle speeds. The revised fit was also tuned to net fluxes. Its authors left out a storage term, with other corrections, as negligible or unsuitable [[8]](#emerson "Emerson et al. (2020) · Methods, item 6, Eq. 8 · A one-point storage term is defined and calculated, then storage is listed among seven corrections that were not included because they were inappropriate or changed the fluxes negligibly.").

### How long does the air last?

<a id="theory-6.5.3-p9"></a>
Picture a closed layer of air of depth $H=1000$ m over our meadow, with nothing made in it. If it is well stirred, the ground takes the share $v_\text{d}/H$ each second, and the concentration falls to 37% after a time $H/v_\text{d}$. For nitric acid that is 13.9 h. We also followed the mixing height by height. After a while the whole layer thins at one steady rate, and this late decay takes 21.5 h. Why so much longer?

<a id="theory-6.5.3-p10"></a>
Because $v_\text{d}$ works on the concentration at 5 m, not the mean. A fast depositor empties the air near the ground and then waits for eddies to bring more from above. Let the layer thin at the same relative rate at every height $z$, and let the mixing strength follow $z(1-z/H)$, which fades to zero at the top. Then the lifetime $\tau$ is approximately

<a id="theory-6.5.3-eq4"></a>
[Equation 6.5.3.4](#theory-6.5.3-eq4) · Lifetime with the wait in the layer, neutral air, no falling

$$
\tau\approx H\left(\frac{1}{v_\text{d}}+r_\text{layer}\right),
\qquad
r_\text{layer}=\frac{\ln(H/z_\text{r})-1}{\kappa u_*},
$$

<a id="theory-6.5.3-p11"></a>
where $\kappa=0.4$ is the von Kármán constant. For our layer $r_\text{layer}$ is 27 s m⁻¹, close to $r_\text{a}$.

| Substance | $H/v_\text{d}$ | Equation 6.5.3.4 | Height by height | $H/v_\text{d}$ is too short by (share of height by height) |
| --- | ---: | ---: | ---: | ---: |
| Nitric acid | 13.9 h | 21.4 h | 21.5 h | 35% |
| Ozone | 69.0 h | 76.4 h | 76.5 h | 10% |
| Particle, 0.1 µm | 209 h | 217 h | 217 h | 3% |
| Particle, 10 µm | 14.2 h | n/a | 19.1 h | 26% |

<a id="theory-6.5.3-p12"></a>
For a gas, the larger $r_\text{layer}$ is beside $1/v_\text{d}$, the less you can trust $H/v_\text{d}$ ([Figure 6.5.3.2](#theory-6.5.3-fig2)). For ozone weaker wind makes the error worse, 22% instead of 10% at $u_*=0.1$ m s⁻¹. For the large particle the error turns around between 0.07 and 0.06 m s⁻¹. Falling then piles particles up near the ground, so the air at 5 m holds more than the mean of the layer. This is an idealized test, because real air in so little wind is often stable and shallower.

<a id="theory-6.5.3-fig2"></a>
![Two panels plot height, from 0.03 to 1000 meters on a logarithmic axis, against concentration divided by the layer's mean. A dotted vertical line marks the mean, at 1, and a thin horizontal line marks 5 meters. In the left panel, nitric acid at a friction velocity of 0.4 meters per second, a solid curve rises from 0.23 near the ground to 1.08 at the top. A circle at 5 meters lies at 0.65, left of the mean. Text below reads H over v d 13.9 hours, too short, full column 21.5 hours. In the right panel, a 10 micrometer particle at a friction velocity of 0.05, a dashed curve rises from 0.64 near the ground, passes the mean near 1 meter, peaks at 1.18 near 100 meters and falls back below the mean above about 600 meters. A circle at 5 meters lies at 1.10, right of the mean. Text below reads H over v d 51.0 hours, too long, full column 46.4 hours.](../../images/dry-deposition/layer.svg)

<a id="theory-6.5.3-p32"></a>
[**Figure 6.5.3.2.**](#theory-6.5.3-fig2) The air at 5 m does not stand for the whole layer. For nitric acid it holds 0.65 of the mean, so $H/v_\text{d}$ is too short. For a 10 µm particle in weak wind, $u_*=0.05$ m s⁻¹, it holds 1.10 times the mean, so $H/v_\text{d}$ is too long. In each case that ratio nearly equals $H/v_\text{d}$ divided by the lifetime of the full column. The mean is over height, so the upper 900 m carry nine tenths of it. Shapes are for late decay, when the whole profile fades at one rate, from this page's program, for neutral air.

<a id="theory-6.5.3-p13"></a>
Equation 6.5.3.4 leaves out falling, and the 21.6 h it would give for the large particle is too long. We use it only for layers at least 20 times as deep as $z_\text{r}$, where the flux changes by about 5% or less below the sensor, with $v_\text{d}$ at that same $z_\text{r}$. For nitric acid in our layer, Equation 6.5.3.4 is only 0.7% too short, but 9% if the mixing fades faster near the top, with the square of $1-z/H$.

<details class="theory-proof">
<summary>Show full derivation · The wait in the layer, with the program</summary>

<a id="theory-6.5.3-p24"></a>
Let the eddy diffusivity rise from the ground and vanish at the top, $K=\kappa u_*z(1-z/H)$. If the layer thins at the same relative rate at every height, and is nearly even, the downward flux shrinks in nearly a straight line from $-F_0$ at the ground to zero at $H$. Nothing falls in this rule. The two factors $1-z/H$ cancel.

<a id="theory-6.5.3-eq5" tabindex="-1"></a>
[Equation 6.5.3.5](#theory-6.5.3-eq5) · A logarithmic profile through the whole layer

$$
K\frac{dc}{dz}\approx-F_0\left(1-\frac zH\right)
\quad\Rightarrow\quad
c(z)\approx c(z_\text{r})+\frac{-F_0}{\kappa u_*}\ln\frac{z}{z_\text{r}}.
$$

<a id="theory-6.5.3-p25"></a>
Average over the layer, letting the logarithm run formally to the ground. The mean of $\ln(z/z_\text{r})$ is then $\ln(H/z_\text{r})-1$. Call the mean concentration $\bar c$. The lifetime is the amount above a square meter, $H$ times the mean, over the flux to the ground. Below 5 m the straight line falls by only 0.5%, so $c(z_\text{r})\approx-F_0/v_\text{d}$.

<a id="theory-6.5.3-eq6" tabindex="-1"></a>
[Equation 6.5.3.6](#theory-6.5.3-eq6) · From the mean to the lifetime

$$
\bar c\approx c(z_\text{r})-F_0\,r_\text{layer},
\qquad
\tau=\frac{H\,\bar c}{-F_0}\approx H\left(\frac{1}{v_\text{d}}+r_\text{layer}\right).
$$

<a id="theory-6.5.3-p26"></a>
To test this without assuming an even layer, we solved for the slowest decay of a full column. No flux passes the top, and the surface takes $v_\text{s}+1/(r_\text{b}+r_\text{c})$ times the concentration at the roughness length $z_0=0.03$ m, the top of the skin.

<a id="theory-6.5.3-eq7" tabindex="-1"></a>
[Equation 6.5.3.7](#theory-6.5.3-eq7) · The column, height by height, with the whole flux $J$ in the bracket

$$
\frac{d}{dz}\left(K\frac{dc}{dz}+v_\text{s}c(z)\right)=-\frac{c(z)}{\tau}.
$$

<a id="theory-6.5.3-p27"></a>
The program cuts the layer into 400 slices and finds the slowest decay (finite volumes). A second method, shooting, integrates the equation upward and adjusts $\tau$ until no flux passes the top. The two agree within 0.1%. With `fade=2`, $K$ carries $(1-z/H)^2$. Add these lines to the program of Section 6.5.2 to print $H/v_\text{d}$, Equation 6.5.3.4 (as `rule`) and the late decay height by height. The function `column` also returns the heights and the late profile, divided by its mean over height, as drawn in Figure 6.5.3.2. The column c(5 m)/mean is that profile at 5 m. The last five rows are the faster fading for nitric acid, ozone in weaker wind, and the 10 µm particle where its error turns around. Equation 6.5.3.4 leaves out falling, so the program prints n/a when $v_\text{s}$ exceeds 5% of $v_\text{d}$.

```python
# Continues the program above.
def layer_wait(depth, friction_velocity):  # r_layer in neutral air, s/m
    if depth < 20 * HEIGHT:
        raise ValueError("needs a layer at least 20 times the sensor height")
    return (np.log(depth / HEIGHT) - 1) / (VON_KARMAN * friction_velocity)
def lifetimes(name, depth=1000.0, friction_velocity=0.4):  # hours
    speed = deposition_velocity(*steps(name, friction_velocity))
    stirred = depth / speed
    queued = depth * (1 / speed + layer_wait(depth, friction_velocity))
    return stirred / 3600, queued / 3600

# Late decay by height, K = VON_KARMAN * u* * z * (1 - z / depth)**fade
# Returns hours, heights (m) and concentration over its mean over height.
def column(name, depth=1000.0, friction_velocity=0.4, cells=400, fade=1):
    if fade not in (1, 2):
        raise ValueError("fade must be 1 or 2")
    _, skin, leaf, fall = steps(name, friction_velocity)
    edge = np.geomspace(ROUGHNESS, depth, cells + 1)  # finite volumes, m
    middle = (edge[1:] + edge[:-1]) / 2
    passed = np.log(middle / (depth - middle))
    if fade == 2:
        passed += depth / (depth - middle)
    passed /= VON_KARMAN * friction_velocity  # integral of dz/K, s/m
    gap = np.diff(passed)
    down = 1 / (gap * exprel(-fall * gap))  # flux per concentration above
    up = down * np.exp(-fall * gap)  # and per concentration below, m/s
    ground = np.log(middle[0] / ROUGHNESS) / (VON_KARMAN * friction_velocity)
    loss = np.diag(np.append(up, 0) + np.append(0, down))
    loss[0, 0] += deposition_velocity(ground, skin, leaf, fall)
    loss -= np.diag(down, 1) + np.diag(up, -1)
    rates, shapes = np.linalg.eig(loss / np.diff(edge)[:, None])
    slowest = rates.real.argmin()
    shape = shapes[:, slowest].real  # the profile that fades last
    shape = shape / np.average(shape, weights=np.diff(edge))
    return 1 / rates[slowest].real / 3600, middle, shape

print(f"layer wait {layer_wait(1000.0, 0.4):.1f} s/m for 1000 m")
print("hours         H/v_d    rule  by height  H/v_d off "
      "c(5 m)/mean   u* fade")
cases = [(name, 0.4, 1) for name in (*GASES, *PARTICLES)] + [
    ("nitric acid", 0.4, 2), ("ozone", 0.1, 1),
    ("10 um", 0.07, 1), ("10 um", 0.06, 1), ("10 um", 0.05, 1)]
for name, wind, fade in cases:
    stirred, queued = lifetimes(name, friction_velocity=wind)
    whole, height, shape = column(name, friction_velocity=wind, fade=fade)
    near = np.interp(HEIGHT, height, shape)
    *waits, fall = steps(name, wind)
    share = fall / deposition_velocity(*waits, fall)
    rule = f"{queued:.1f}" if share < 0.05 else "n/a"  # falling matters
    print(f"{name:11}{stirred:8.1f}{rule:>8}{whole:11.1f}"
          f"{stirred / whole - 1:+11.0%}{near:13.2f}{wind:5.2f}{fade:5}")
```

```text
layer wait 26.9 s/m for 1000 m
hours         H/v_d    rule  by height  H/v_d off c(5 m)/mean   u* fade
nitric acid    13.9    21.4       21.5       -35%         0.65 0.40    1
ozone          69.0    76.4       76.5       -10%         0.90 0.40    1
0.1 um        209.5   216.9      216.9        -3%         0.97 0.40    1
10 um          14.2     n/a       19.1       -26%         0.74 0.40    1
nitric acid    13.9    21.4       23.6       -41%         0.59 0.40    2
ozone         109.2   139.0      139.4       -22%         0.78 0.10    1
10 um          45.0     n/a       45.5        -1%         0.99 0.07    1
10 um          47.9     n/a       46.2        +4%         1.03 0.06    1
10 um          51.0     n/a       46.4       +10%         1.10 0.05    1
```

</details>

### When does a loss in the air measure deposition?

<a id="theory-6.5.3-p14"></a>
Only when nothing else changes the air. On 12 nights over California's San Joaquin Valley, aircraft followed ozone plus nitrogen dioxide in a night layer about 208 m deep [[11]](#caputi "Caputi et al. (2019) · p. 4726, Table 1, and p. 4731, Table 3 · Mean layer height and mean budget terms. The printed errors run from 0.16 for the wind to 2.34 for mixing.").

| Mean over 12 nights | ppb per hour |
| --- | ---: |
| Observed change | −1.30 |
| Chemistry | −2.73 |
| Mixing through the top (the remainder of the budget) | +2.81 |
| Deposition, with an assumed $v_\text{d}$ of 2 mm s⁻¹ | −1.15 |
| Horizontal wind | −0.24 |

<a id="theory-6.5.3-p15"></a>
If the ground took it all, the speed would be $2\times1.30/1.15$, or 2.3 mm s⁻¹. That is close to the assumed speed only because chemistry and mixing nearly cancel on average, so the loss cannot check it. Single nights give 0.29 to 7.7 [[11]](#caputi "Caputi et al. (2019) · p. 4725, Eq. 1, p. 4726, Table 1, p. 4729, and p. 4731, Table 3 · The assumed deposition velocity of 0.2 plus or minus 0.1 centimeters per second, applied to ozone near the ground, and mixing found as what remained. The velocities from the loss alone are our arithmetic: the assumed velocity times observed change over deposition term. They rest on ozone near the ground. With the mean ozone of the layer the same loss gives 1.6 on average and 0.23 to 3.5 night by night.").

<a id="theory-6.5.3-p34"></a>
These speeds rest on the ozone near the ground. The mean ozone of the layer would give 1.6, not 2.3 [[11]](#caputi "Caputi et al. (2019) · p. 4726, Table 1, and p. 4731, Table 3 · Our arithmetic: layer height times observed change over mean ozone.").

<a id="theory-6.5.3-p16"></a>
A layer that [grows into cleaner air](../dynamics/boundary-layer.md#theory-7.2.3-eq7) thins with no removal at all.

### Back to the washed grass

<a id="theory-6.5.3-p17"></a>
How does a dry surface remove gases and particles? They wait in the open air, at the skin and at the leaf, and heavy ones also fall. Doubling the friction velocity doubles the speed of nitric acid and of the 0.1 µm particle. That alone does not tell the open air from the skin. In June artificial grass collected dye while the flux of particles about 0.5 µm across pointed mostly upward. Both can be true, because growth, storage and particles given off also enter the net.

> The waits on the way down add and the longest counts most, while a flux measured above the surface is a net that shows neither that wait nor, by itself, the removal.

<a id="theory-6.5.3-p18"></a>
Our speeds are for one meadow with dry leaves in steady, neutral air. Nothing here covers fog drops caught by leaves, particles blown off again, hills, or the edge of a field.

### What was measured?

<a id="theory-6.5.3-p19"></a>
Each study leaves something open.

| Study | Measured | Inferred or missing |
| --- | --- | --- |
| Washed artificial grass, Lusignan | Dye held in all 26 tests with a reported value (no value is reported for two of 19 autumn releases) | That the meadow took up ambient particles, at that speed or at the same time |
| Flux at 5 m, Lusignan | Net number flux by size. At about 0.5 µm mostly up in June, below about 0.1 µm mostly down | Why it was up. No storage or growth term found |
| Ammonia over Dutch grass | Flux in both directions, and the concentration where it turned | The effect of concentration alone |
| Gases over Scottish grass | Nitric acid near its limit, sulfur dioxide below | The limit itself, which is calculated from the wind |
| Ozone over a German meadow | Daytime speed | How much of the wait is at the leaf |
| Grass in a wind tunnel | Deposits by size, read here from a later figure | Whether the result holds for a field |
| Night layer in California | Change of ozone plus nitrogen dioxide | Deposition was assumed, mixing found as the remainder |

### Try it

<a id="theory-6.5.3-p28"></a>
**1. Night.** In the same wind and neutral air the leaf pores close, and $r_\text{c}$ of ozone rises from 200 to 500 s m⁻¹. What happens to each gas? *Ozone drops from 4.0 to 1.8 mm s⁻¹. Nitric acid does not change, since it never waited at the pores.*

<a id="theory-6.5.3-p29"></a>
**2. A silent tower.** At 30 m the net flux of 0.1 µm particles is zero, and their concentration, the same at every height, falls at 0.16 per hour. Is the forest idle? *Not if storage is the only other term. Equation 6.5.1.2 gives a $v_\text{d}$ of 1.3 mm s⁻¹.*

<a id="theory-6.5.3-p30"></a>
**3. A deeper layer.** How long does nitric acid last in 2000 m of neutral air over our meadow? *$H/v_\text{d}$ doubles to 27.8 h. The wait in the layer grows to 31 s m⁻¹, so Equation 6.5.3.4 gives 45 h.*

<a id="theory-6.5.3-p31"></a>
Rain and dry ground both clean the air. To see what the particles still aloft do to light, compare the [two size bins in §II.3.3](../optics/population-extinction.md#theory-8.3.2-p1). Which sizes slip past a leaf most easily? Would the same particles escape a [filter fiber](particle-capture-filtration.md#theory-6.7)?

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="pellerin"></a>
[1] Geoffrey Pellerin (2017). *Quantification des vitesses de dépôt par temps sec et documentation des processus d'émission des aérosols sur couvert naturel : du nanomètre au micron*. PhD thesis, Université Paris-Est. [HAL tel-01794047](https://theses.hal.science/tel-01794047). pp. 102, 104–106, 136–137, 143–147, 155–158, 165–166 and 185–186, Tables 3.14, 3.15, 3.19 and 3.20, Fig. 4.15. In French. Return to [the washed grass](#theory-6.5.1-p1), [the test figure](#theory-6.5.1-p4), [the half-hours](#theory-6.5.1-p5), [the smaller sizes](#theory-6.5.1-p6), [growth](#theory-6.5.1-p10) or [the size figure](#theory-6.5.3-p6).

<a id="wichink"></a>
[2] Roy J. Wichink Kruit (2010). *Surface-atmosphere exchange of ammonia: Measurements and modeling over non-fertilized grassland in the Netherlands*. PhD thesis, Wageningen University. ISBN 978-90-8585-642-9. [Full text](https://edepot.wur.nl/137586). Chapter 3, pp. 81–82, 84 and 88–92, Figs. 3.4–3.6. Return to [the change of sign](#theory-6.5.1-p14) or [the two seasons](#theory-6.5.1-p15).

<a id="sp"></a>
[3] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). pp. 830–832, Eqs. 19.2–19.7, and pp. 836–838, Eqs. 19.19–19.27 and Table 19.2. Particle scheme: L. Zhang and others (2001), [doi:10.1016/S1352-2310(00)00326-5](https://doi.org/10.1016/S1352-2310%2800%2900326-5), as quoted by this book. We did not read the original. Return to [the three waits](#theory-6.5.2-p4), [the older fit](#theory-6.5.2-p23), [the impaction constant](#theory-6.5.2-p25), [the cross term](#theory-6.5.3-p22) or [the size figure](#theory-6.5.3-p6).

<a id="ramsay"></a>
[4] Robbie Ramsay, Chiara F. Di Marco, Mathew R. Heal, Marsailidh M. Twigg and others (2018). “Surface–atmosphere exchange of inorganic water-soluble gases and associated ions in bulk aerosol above agricultural grassland pre- and postfertilisation.” *Atmospheric Chemistry and Physics* 18, 16953–16978. [doi:10.5194/acp-18-16953-2018](https://doi.org/10.5194/acp-18-16953-2018). p. 16959, Table 2, and p. 16965. [Return to the Scottish grassland](#theory-6.5.2-p9).

<a id="meszaros"></a>
[5] R. Mészáros, L. Horváth, T. Weidinger, A. Neftel and others (2009). “Measurement and modelling ozone fluxes over a cut and fertilized grassland.” *Biogeosciences* 6, 1987–1999. [doi:10.5194/bg-6-1987-2009](https://doi.org/10.5194/bg-6-1987-2009). p. 1987 and p. 1994, Table 1. [Return to the ozone](#theory-6.5.2-p10).

<a id="nemitz"></a>
[6] E. Nemitz, M. A. Sutton, G. P. Wyers and P. A. C. Jongejan (2004). “Gas-particle interactions above a Dutch heathland: I. Surface exchange fluxes of NH₃, SO₂, HNO₃ and HCl.” *Atmospheric Chemistry and Physics* 4, 989–1005. [doi:10.5194/acp-4-989-2004](https://doi.org/10.5194/acp-4-989-2004). p. 989, p. 993, Eq. 6, and p. 997, Table 3. [Return to the heath](#theory-6.5.2-p11).

<a id="hicks"></a>
[7] B. B. Hicks, D. D. Baldocchi, T. P. Meyers, R. P. Hosker Jr. and others (1987). “A preliminary multiple resistance routine for deriving dry deposition velocities from measured quantities.” *Water, Air, and Soil Pollution* 36, 311–330. [doi:10.1007/BF00229675](https://doi.org/10.1007/BF00229675). pp. 314–316, Eqs. 3 and 5–6, Table I. [Return to the skin wait of a gas](#theory-6.5.2-p21).

<a id="emerson"></a>
[8] Ethan W. Emerson, Anna L. Hodshire, Holly M. DeBolt, Kelsey R. Bilsback and others (2020). “Revisiting particle dry deposition and its role in radiative effect estimates.” *Proceedings of the National Academy of Sciences* 117, 26076–26082. [doi:10.1073/pnas.2014761117](https://doi.org/10.1073/pnas.2014761117). Eqs. 1–5, Fig. 1, Methods, item 6, Eq. 8, and SI Appendix, p. 2 and p. 5, Table S1. Return to [the revised fit](#theory-6.5.2-p23), [the impaction constant](#theory-6.5.2-p25), [the plain sum](#theory-6.5.3-p4), [the size figure](#theory-6.5.3-p6), [the grassland points](#theory-6.5.3-p7) or [the storage correction](#theory-6.5.3-p8).

<a id="petroff"></a>
[9] A. Petroff and L. Zhang (2010). “Development and validation of a size-resolved particle dry deposition scheme for application in aerosol transport models.” *Geoscientific Model Development* 3, 753–769. [doi:10.5194/gmd-3-753-2010](https://doi.org/10.5194/gmd-3-753-2010). p. 756, Eq. 11, and p. 762, Fig. 4. Wind-tunnel points: A. C. Chamberlain (1967), “Transport of *Lycopodium* spores and other small particles to rough surfaces,” *Proceedings of the Royal Society of London* 296, 45–70, [doi:10.1098/rspa.1967.0005](https://doi.org/10.1098/rspa.1967.0005), as quoted by this paper. We did not read the original. Return to [the exact form](#theory-6.5.3-p3) or [the size figure](#theory-6.5.3-p6).

<a id="pnnl"></a>
[10] James G. Droppo (2006). *Improved Formulations for Air-Surface Exchanges Related to National Security Needs: Dry Deposition Models*. Report PNNL-15876, Pacific Northwest National Laboratory. [doi:10.2172/890729](https://doi.org/10.2172/890729). p. 3.8, Eqs. 7–11. It quotes Sehmel and Hodgson (1978) and A. Venkatram and J. Pleim (1999), “The electrical analogy does not apply to modeling dry deposition of particles,” *Atmospheric Environment* 33, 3075–3076, [doi:10.1016/S1352-2310(99)00094-1](https://doi.org/10.1016/S1352-2310%2899%2900094-1). We read neither. [Return to the other choice at the leaf](#theory-6.5.3-p23).

<a id="caputi"></a>
[11] Dani J. Caputi, Ian Faloona, Justin Trousdell, Jeanelle Smoot and others (2019). “Residual layer ozone, mixing, and the nocturnal jet in California's San Joaquin Valley.” *Atmospheric Chemistry and Physics* 19, 4721–4740. [doi:10.5194/acp-19-4721-2019](https://doi.org/10.5194/acp-19-4721-2019). p. 4725, Eq. 1, p. 4726, Table 1, p. 4729, and p. 4731, Table 3. Return to [the twelve nights](#theory-6.5.3-p14), [the loss read alone](#theory-6.5.3-p15) or [the other basis](#theory-6.5.3-p34).
