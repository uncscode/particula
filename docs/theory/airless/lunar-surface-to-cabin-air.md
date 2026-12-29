---
theorySection: true
theorySymbols:
  p: local-particle-label@theory-24.4.2-p4
  c: local-slip-label@theory-24.4.2-p4
  f: local-filter-label@theory-24.4.2-p32
  s: local-settling-label@theory-24.4.2-p32
  K: local-knudsen-number@theory-24.4.2-p37
  M: local-lunar-dust-mass@theory-24.4.1-p7
  R: local-released-mass@theory-24.4.1-p9
  D: local-deposited-mass@theory-24.4.1-p9
  T: local-touch-transfer-mass@theory-24.4.1-p11
  F: local-filter-caught-mass@theory-24.4.1-p11
  Δ: local-change-since-start@theory-24.4.1-p11
  v: local-falling-speed@theory-24.4.2-p3
  H: local-height@theory-24.4.2-p3
  t: local-elapsed-time@theory-24.4.2-p40
  d: local-grain-diameter@theory-24.4.2-p4
  ρ: local-density@theory-24.4.2-p4
  μ: local-gas-viscosity@theory-24.4.2-p4
  g: local-acceleration-relative-to-cabin@theory-24.4.2-p4
  C: local-slip-correction@theory-24.4.2-p4
  π: local-circle-constant@theory-24.4.2-p6
  k: local-removal-rate@theory-24.4.2-p32
description: Follow a grain from a lunar suit into cabin air and use a mass balance to test what a filter can tell you.
---

# 24.4 From the lunar surface to cabin air

<a id="theory-24.4"></a>
<a id="theory-24.4-fig1"></a>
![An astronaut steps through a hatch with dust on both legs. A rust-colored grain rides on one knee. Once the hatch closes, a glove brushes the suit. A solid line connects the empty ring on the knee to the rust-colored grain now in the air. Paler grains stay on the suit.](../../images/lunar-cabin/toc.svg)

<a id="theory-24.4-p1"></a>
Follow the rust-colored grain on the astronaut’s knee. We’ve drawn the dust much larger than life so you can see it ride through the hatch. The hatch closes. Air fills the compartment. Is the grain part of the cabin aerosol yet?

<a id="theory-24.4-p2"></a>
It’s still stuck to the suit. Now a glove brushes the knee. One grain comes loose and drifts into the air. It joins the cabin aerosol, the particles suspended in the gas. Other grains stay on the suit. A grain rubbed straight onto a seat would have changed surfaces without ever becoming airborne.

<a id="theory-24.4-p3"></a>
Now picture a lunar airlock, the small room between the surface and the cabin, already full of air. In a simulation, two mixes of grain sizes each start with 200 g of dust floating in it and the same fan setting. After five minutes one mix leaves less dust in the air. Would you bet that its filter caught more? [[1]](#fox "Fox et al. (2025) · pp. 11–12, Fig. 6 and Table 7 · starting mass, size distributions and comparison time")

[Skip the map](#theory-24.4.1)

## Knowledge graph

<a id="theory-24.4-fig2"></a>
<img src="../../images/lunar-cabin/map.svg" width="340" alt="Attached dust sits on a suit, on cabin surfaces or on a filter. A surface can hold it even in orbit. A start tag marks the suit. Thick arrows show handling releasing dust from the suit and stirring lifting it from cabin surfaces. Once airborne, dust is steered by drag and weight. In still air on the lunar surface, the larger of two spheres of the same material falls faster. Thin arrows show airborne dust landing on the suit or on cabin surfaces, by settling or airflow, and airflow taking it to the filter. A dashed arrow with two heads shows touch moving dust either way between suit and cabin surfaces without passing through the air. In ideal free fall, settling stops but airflow can still carry dust to a surface. If no dust enters or leaves, total dust mass stays fixed.">

<a id="theory-24.4-p4"></a>
Begin at the start tag on the suit. Follow the thick arrow up as a glove knocks a grain loose. The thin arrows lead back out of the air to the filter, to the floor and other cabin surfaces, or onto the suit again. A passing boot can lift floor dust up the other thick arrow. These arrows show changes of place, not flight paths. The dashed path from the suit skips the air. A sleeve can leave dust on a wall or pick some up. If all you see is a dusty wall, can you tell how the dust arrived?

<a id="theory-24.4-p5"></a>
In the air, a grain's weight pulls it down. *Drag* is the push of the air on a grain that moves relative to that air, and it points against the relative motion. A grain falling through still air is pushed up, and one drifting left while the draft blows right is pushed right. The two short arrows, not drawn to scale, show that in still cabin air on the lunar surface the larger of two spheres of the same material falls faster. In ideal free fall that settling stops, but moving air can still carry a grain to a surface. As the foot of the map says, the total mass stays fixed wherever the grains go, as long as no dust enters or leaves.

<a id="theory-24.4.1"></a>
## 24.4.1 Transfer between reservoirs

### Two ways off a sleeve

<a id="theory-24.4.1-p1"></a>
A *reservoir* is any place where we count dust. We use four. They are the suit, the cabin air, the other surfaces and the filter.

<a id="theory-24.4.1-p2"></a>
Dust can leave a sleeve through the air or by touch. The Apollo 17 crew described both. Harrison Schmitt recalled that moving the suits and gear stirred up dust in the lunar module, the lander on the surface. Ronald Evans, in the command module orbiting the Moon, remembered dirt there only after touching something dirty and didn't think any had floated around [[2]](#gaier "Gaier (2005) · printed p. 66, PDF 70, debrief pp. 27-47 and 27-27 · Schmitt on dust stirred up by movement, Evans on dirt moved by touch."). These are memories, not measurements. As with [material on an Apollo solar cell](apollo-surface-dust-observations.md#theory-24.2.1-p31), a mark on a surface leaves the route open. A boot could bring in dust from [a layer too low for the orbital searches](ladee-impact-optical-limits.md#theory-24.3-p1).

### What makes a grain airborne?

<a id="theory-24.4.1-p3"></a>
Two things have to happen. Something must break the grain's hold on the cloth, such as a bending elbow or a brush. There must also be enough gas around the loose grain to change how it moves. Shake the sleeve outside on the Moon and a grain follows an arc back to the surface, because almost no gas is there to slow or carry it. It flies without being an aerosol. Filling the cabin supplies the gas. It doesn't guarantee the release.

<a id="theory-24.4.1-p4"></a>
How quickly does the gas take over? One calculation starts round grains at rest in a 0.4 m/s draft of thin cabin air and leaves gravity out. A grain 10 µm across nearly matches the draft after moving about 1 mm. A grain 100 µm across needs about 11 cm [[1]](#fox "Fox et al. (2025) · PDF pp. 8–9, Table 4 · Distance to reach 99% of the air speed, 0.00121 m at 10 µm and 0.11486 m at 100 µm, at 56.5 kPa and 2,700 kg/m³."). The large one may hit a wall first.

### Same ending, different story

<a id="theory-24.4.1-p5"></a>
Here are two invented visits. In each, a suit brings 10 g of lunar dust into a clean cabin, and no dust enters or leaves after that. Every amount is in grams.

| What happens | Suit | Air | Surfaces | Filter |
| --- | ---: | ---: | ---: | ---: |
| **Visit A** starts | 10 | 0 | 0 | 0 |
| Sleeve rubs a wall | 6 | 0 | 4 | 0 |
| Elbow shakes dust loose | 3 | 3 | 4 | 0 |
| Fan runs | 3 | 1 | 4 | 2 |
| **Visit B** starts | 10 | 0 | 0 | 0 |
| Elbow shakes dust loose | 3 | 7 | 0 | 0 |
| Fan runs, some dust lands | 3 | 1 | 4 | 2 |

<a id="theory-24.4.1-p6"></a>
The last rows match. From that row alone, could you tell how much dust was released into the air over the whole visit?

<a id="theory-24.4.1-p7"></a>
You couldn't. Visit A released 3 g and Visit B released 7 g. Every row does pass one test, though. Write $M$ for the mass of lunar dust in each reservoir and $M_0$ for the mass that came in. As long as no dust enters or leaves,

<a id="theory-24.4.1-eq1"></a>
[Equation 24.4.1.1](#theory-24.4.1-eq1)

$$
\begin{aligned}
M_0&=M_{\mathrm{suit}}+M_{\mathrm{air}}\\
&\quad+M_{\mathrm{surface}}+M_{\mathrm{filter}}.
\end{aligned}
$$

<a id="theory-24.4.1-p8"></a>
*Surfaces* here means every solid place dust can land except the suit and the filter. Walls, floor, seats and gear all count. If dust leaves the cabin in vented air or in a bag, add the exported mass, $M_{\mathrm{out}}$, to the right side.

<a id="theory-24.4.1-p9"></a>
This balance is a snapshot of where the dust is. To learn how much took to the air, keep a running total instead. Let $R$ be all the mass released into the air so far. Let $D$ be all the mass that has landed from the air, whether on surfaces or back on the suit. Suppose the air and filter start clean, nothing dusty touches the filter, it keeps what it catches and no dust leaves the cabin. Then

<a id="theory-24.4.1-eq2"></a>
[Equation 24.4.1.2](#theory-24.4.1-eq2)

$$
R=M_{\mathrm{air}}+M_{\mathrm{filter}}+D.
$$

<a id="theory-24.4.1-p10"></a>
Visit A gives $1+2+0=3$ g and Visit B gives $1+2+4=7$ g. The transfer by touch contributes nothing to this sum. If the air or filter starts dusty, use its gain in place of its final mass. A running total can also exceed the peak, the most dust in the air at any one moment. Shake 1 g off a sleeve, let it all land back on the sleeve, then shake it off again. You have released 2 g, but the air never held more than 1 g.

<details class="theory-proof">
<summary>Show full derivation · Equations 24.4.1.3 and 24.4.1.4, from single transfers to both balances</summary>

<a id="theory-24.4.1-p11"></a>
Give each kind of transfer its own total since the hatch closed. Dust can be released from the suit or from surfaces, so $R=R_{\mathrm{suit}}+R_{\mathrm{surface}}$. It can land on either one, so $D=D_{\mathrm{suit}}+D_{\mathrm{surface}}$. Let $T$ be the net mass moved from suit to surfaces by touch and $F$ the mass caught by the filter. With $\Delta$ for the change since the start,

<a id="theory-24.4.1-eq3" tabindex="-1"></a>
[Equation 24.4.1.3](#theory-24.4.1-eq3) · One row for each reservoir

$$
\begin{aligned}
\Delta M_{\mathrm{suit}}&=D_{\mathrm{suit}}-R_{\mathrm{suit}}-T,\\
\Delta M_{\mathrm{air}}&=R-D-F,\\
\Delta M_{\mathrm{surface}}&=D_{\mathrm{surface}}-R_{\mathrm{surface}}+T,\\
\Delta M_{\mathrm{filter}}&=F.
\end{aligned}
$$

<a id="theory-24.4.1-p12"></a>
Add the four rows. The two parts of $R$ cancel the $R$ in the air row, and the two parts of $D$ cancel the $D$ there. $T$ and $F$ each appear once with a plus sign and once with a minus sign. The changes therefore sum to zero. All the dust began on the suit, which gives [Equation 24.4.1.1](#theory-24.4.1-eq1). Now use the air and filter rows alone. Both reservoirs started at zero, so their changes equal their final masses.

<a id="theory-24.4.1-eq4" tabindex="-1"></a>
[Equation 24.4.1.4](#theory-24.4.1-eq4) · What passed through the air

$$
\begin{aligned}
R&=\Delta M_{\mathrm{air}}+F+D\\
&=M_{\mathrm{air}}+M_{\mathrm{filter}}+D.
\end{aligned}
$$

<a id="theory-24.4.1-p13"></a>
The touch term $T$ isn't in the air row, so it can't appear in the answer. If air carrying dust is vented, subtract that mass from the air row and add it to the right side of Equation 24.4.1.4.

</details>

### What can a filter tell you?

<a id="theory-24.4.1-p14"></a>
Go back to the visits and look only at the 2 g on the filter. The air and filter both started clean and nothing dusty touched the filter, so at least 2 g must have been released into the air. The filter can't say whether it was all airborne at once, or where the other 8 g is.

<a id="theory-24.4.1-p15"></a>
Real filters collect more than Moon dust. Decades after Apollo 11, researchers rinsed three air filters from its command module. Under an electron microscope, most of the particles were human dander or fiberglass, with a few lunar grains [[3]](#filters "Christoffersen et al. (2009) · printed p. 36, PDF 46, Fig. 33 · Residue rinsed from three Apollo 11 canister filters."). Lunar dust did reach the filters, but no lunar mass was reported, so $M_{\mathrm{filter}}$ stays unknown.

<a id="theory-24.4.1-p16"></a>
A suit tells us what stayed behind. About 35 years after Apollo 17, sticky tape lifted lunar grains from Schmitt's suit, up to an estimated 250,000 per square centimeter [[3]](#filters "Christoffersen et al. (2009) · printed p. 36, PDF 46, with the suit's owner on printed p. 8, PDF 18 · Estimated density of tape-removable lunar grains."). That count, taken after decades of storage and handling, doesn't tell us how much came off in the cabin.

### Does the air reveal what's on the floor?

<a id="theory-24.4.1-p17"></a>
At fixed density, a sphere’s mass scales with its diameter cubed. A sphere 10 µm across has the same mass as 1,000 spheres 1 µm across made of the same material. Catch the large one and the count drops by 1. Catch the small ones and it drops by 1,000.

<a id="theory-24.4.1-p18"></a>
A habitat in Utah, built to rehearse Mars missions, lets us compare a count with a weight. Returning crews shook off dust in the airlock. As soon as they had left it for the habitat, an optical counter sampled the airlock's air. Then the walls and floor were vacuumed. A baseline count had been taken earlier, before the new dust came in [[4]](#utah "Kobrick and Agui (2018) · PDF p. 7, procedure II, p. 9, Table 3, and p. 10, §3.2.2 · Order of sampling and vacuuming. Table 3 heads the baseline as before the excursion. Page 10 describes it as taken before the returning crew entered the airlock."). The paper leaves unclear what volume of air each count represents, so compare the counts only with one another. In Tests 3 and 4, the vacuum picked up nearly the same mass. Would you expect similar counts too?

| Test | Vacuumed | Baseline count | Return count |
| ---: | ---: | ---: | ---: |
| 3 | 4.59 g | 5,175.2 | 4,869.6 |
| 4 | 4.35 g | 3,118.4 | 1,874.8 |

<a id="theory-24.4.1-p19"></a>
The masses differ by about 5%, yet the return count in Test 3 is 2.6 times the one in Test 4. Both return counts also fell below their baselines, although the vacuum then picked up more than 4 g each time [[4]](#utah "Kobrick and Agui (2018) · PDF pp. 8–9, Tables 2 and 3 · Vacuumed mass and reported particle counts. The scaling of the counts to a volume of air is unclear, so we compare them only with one another.").

<a id="theory-24.4.1-p20"></a>
The two methods saw different dust. The counter's size bins were labeled 0.3 to 10 µm, while the vacuum collected coarser material too [[4]](#utah "Kobrick and Agui (2018) · PDF pp. 8–10, Tables 2–3 and Fig. 13 · Vacuum stages and optical counter bins."). Some of that material may have arrived by touch instead of settling from the air.

<a id="theory-24.4.1-p21"></a>
Did Test 3's crew bring in 4.59 g? We can't tell. Tests 3 and 4 appear to have followed a general cleaning, because only Test 2 is marked as preceding one, but the paper doesn't say how much dust was left behind. Dust still on the suits wasn't weighed [[4]](#utah "Kobrick and Agui (2018) · PDF p. 8, Table 2 notes, p. 9, §3.1, and p. 13, §4.1 · Only Test 2 is marked as prior to general cleaning. No leftover floor mass is given. Dust embedded in suits and equipment is not included."). Test 3 also began with the higher count, and crew size and travel differed, so two tests can't separate the causes. Nor can Utah soil under Earth's gravity show how fast a lunar cabin clears.

<a id="theory-24.4.1-p22"></a>
> A clean filter, a low count and a clean cabin are three different findings. Before you connect them, ask which dust each one missed.

<a id="theory-24.4.1-p23"></a>
Once a grain is loose in the cabin, what decides where it ends up?

<a id="theory-24.4.2"></a>
## 24.4.2 Reduced gravity, ventilation and deposition

### Start with still air

<a id="theory-24.4.2-p1"></a>
Two round grains, 1 µm and 100 µm across, come loose 1 m above the floor of a cabin on the Moon. The air is perfectly still. How long does each take to land?

<a id="theory-24.4.2-p2"></a>
The large grain lands in about 8 seconds. The small one needs more than 16 hours [[1]](#fox "Fox et al. (2025) · pp. 8–9, Table 5 and conditions · Calculated times to fall 1 m in still air under lunar gravity, 8 s at 100 µm and 58,292 s at 1 µm."). Both times are calculations for spheres of density 2,700 kg/m³ in cabin air at 22 °C and 56.5 kPa, a little over half of Earth's sea-level pressure.

<a id="theory-24.4.2-p3"></a>
Why such a gap? A falling grain speeds up until the air holds it up. Part of that support is *buoyancy*, an upward push equal to the weight of the air the grain displaces. Drag supplies the rest. Weight grows with the cube of the diameter. For slow, small grains, drag at a fixed speed grows roughly in proportion to the diameter. The steady speed $v$ therefore grows roughly with the diameter squared, and the time $t_{\mathrm{fall}}$ to fall a height $H$ at that speed is

<a id="theory-24.4.2-eq1"></a>
[Equation 24.4.2.1](#theory-24.4.2-eq1)

$$
t_{\mathrm{fall}}=\frac{H}{v},\qquad
v=\frac{(\rho_{\mathrm p}-\rho_{\mathrm g})\,g\,d^2C_{\mathrm c}}{18\mu}.
$$

<a id="theory-24.4.2-p4"></a>
Here $d$ is the grain's diameter, $\rho_{\mathrm p}$ its density and $\rho_{\mathrm g}$ the density of the air. The air's viscosity is $\mu$, and $g$ is the acceleration of a dropped grain relative to the cabin before drag acts, 1.62 m/s² on the Moon. The *slip correction* $C_{\mathrm c}$ allows for drag weakening when a grain is not much larger than the distance a gas molecule travels between collisions. It speeds up a 1 µm grain by about 30% and a 100 µm grain by 0.3%.

<a id="theory-24.4.2-p5"></a>
With dry air standing in for the cabin gas, the formula comes within 1% of the paper's times at 1, 10 and 50 µm. At 50 µm it gives 29.84 s against a published 30 s. It starts to fail for larger grains, where the inertia of the air matters. At 200 µm it gives 1.9 s, while the paper's fuller drag law gives 2.6 s [[1]](#fox "Fox et al. (2025) · pp. 8–9, Eqs. 1–3 and Table 5 · Drag law and published fall times for comparison."). Real lunar grains are not spheres either, so treat these times as guides to scale.

<details class="theory-proof">
<summary>Show full derivation · Equations 24.4.2.2 and 24.4.2.3, from a balance of forces to a falling speed</summary>

<a id="theory-24.4.2-p6"></a>
Take a smooth sphere in still air, far from any wall. Its weight less the buoyancy of the air it displaces pulls it down. If the flow around it is slow and smooth, Stokes drag, reduced by slip, holds it back. At steady speed the two are equal. The circle constant is $\pi\approx3.142$.

<a id="theory-24.4.2-eq2" tabindex="-1"></a>
[Equation 24.4.2.2](#theory-24.4.2-eq2) · Weight less buoyancy equals drag

$$
\frac{\pi}{6}d^3(\rho_{\mathrm p}-\rho_{\mathrm g})g
=\frac{3\pi\mu d\,v}{C_{\mathrm c}}.
$$

<a id="theory-24.4.2-p7"></a>
Divide both sides by $3\pi\mu d/C_{\mathrm c}$. The factor $\pi$ cancels and one power of $d$ goes with it, which leaves the speed in [Equation 24.4.2.1](#theory-24.4.2-eq1).

<a id="theory-24.4.2-p8"></a>
The smooth-flow assumption can be checked with the Reynolds number, which compares the air's inertia with its viscosity.

<a id="theory-24.4.2-eq3" tabindex="-1"></a>
[Equation 24.4.2.3](#theory-24.4.2-eq3) · Test of the smooth-flow assumption

$$
\mathrm{Re}=\frac{\rho_{\mathrm g}vd}{\mu}.
$$

<a id="theory-24.4.2-p36"></a>
To try another diameter, start with dry air at 295.15 K and 56,500 Pa. Use a molar mass of 0.028965 kg/mol. For the density in kg/m³, multiply the pressure by the molar mass and divide by the absolute temperature and the gas constant, 8.314462618 J/(mol K). For viscosity we used Sutherland’s law with a reference value of $1.716\times10^{-5}$ Pa s at 273.15 K and a constant of 111 K. Multiply that value by $(295.15/273.15)^{3/2}$ and then by $384.15/406.15$. We use 273.15 K where the published table rounds to 273 K [[5]](#sutherland "40 CFR §1066.625 (2023) · Table 3 and viscosity model · Air coefficients and reference convention.").

<a id="theory-24.4.2-p37"></a>
For this gas, the mean free path is $0.1177083$ µm. To check it in meters, divide $2\mu$ by the pressure in pascals and multiply by $\sqrt{\pi\times56500/(8\rho_{\mathrm g})}$, using the air density just calculated [[6]](#mean-path "Particula · get_molecule_mean_free_path · Kinetic estimate with viscosity supplied."). Divide the mean free path by the grain radius in the same units to obtain the Knudsen number $K$. Use $C_{\mathrm c}=1+K(1.257+0.40e^{-1.10/K})$ [[7]](#slip-fit "Flagan and Seinfeld (1988) · p. 296, Eq. 5.13 and coefficients · Empirical slip fit."). This is our choice of fit. Fox and colleagues used different coefficients and a mean free path of 0.13 µm [[1]](#fox "Fox et al. (2025) · p. 8, Eq. 3 · Alternative slip correction.").

<a id="theory-24.4.2-p9"></a>
Stokes drag needs Re well below 1. At 22 °C and 56.5 kPa, the steps above give the following values. The extra digits are there to prevent rounding errors along the way. They don't mean the air is known that well. Use $\rho_{\mathrm g}=0.666876$ kg/m³ and $\mu=1.823031\times10^{-5}$ Pa s. For diameters of 1, 10, 50, 100 and 200 µm, use slip factors of 1.296799, 1.029592, 1.005918, 1.002959 and 1.001480, respectively. A 1 m fall then takes 57,866 s at 1 µm, 729 s at 10 µm, 29.84 s at 50 µm and 7.5 s at 100 µm. The paper lists 58,292, 735, 30 and 8 s [[1]](#fox "Fox et al. (2025) · p. 9, Table 5 · Published fall times at 1, 10, 50 and 100 µm."). Re is about $6\times10^{-7}$ at 1 µm, 0.06 at 50 µm, 0.5 at 100 µm and 3.9 at 200 µm, where the formula no longer holds. Dividing a height by $v$ also ignores the time spent speeding up. A rough scale for that delay is the predicted speed divided by lunar gravity, about 0.08 s at 100 µm.

</details>

### Turn on the fan

<a id="theory-24.4.2-p10"></a>
Fill a layer of still air 1 m deep evenly with 1 µm grains. They all sink at the same speed, so the dust drops like a curtain and leaves clean air above it. After five minutes only the bottom half percent has landed. The last grains land after 16 hours.

<a id="theory-24.4.2-p11"></a>
Moving air is quicker. A 10 µm grain at rest nearly matches a 0.4 m/s draft in about 0.004 s [[1]](#fox "Fox et al. (2025) · p. 9, Table 4 · Time to reach 99% of the air speed, without gravity."), yet it needs 12 minutes to fall 1 m. The draft can bring it to a filter, or into a wall, long before it would have settled.

<a id="theory-24.4.2-p12"></a>
A fan mixes the air too. Picture an invented cabin on the Moon, 2 m high with straight sides and a flat floor, filled with the dry air we used above. The fan keeps the dust evenly spread, so there is no curtain. Suppose settling is the only way out. Mixing keeps bringing dust back to the air near the floor, but there is less of it each time, so the loss slows as the air clears. By the time a grain could fall the full 2 m, still air would be empty of dust. Mixed air would still hold about 37% of it.

<a id="theory-24.4.2-p32"></a>
Now add a perfect filter. This cabin holds no suit, and the floor is the only surface that collects dust, so $M_{\mathrm{floor}}$ takes the place of $M_{\mathrm{surface}}$. The grains are all one size and all airborne at the start, the filter and floor are clean, and no more dust is released. The filter removes airborne dust at a fractional rate $k_{\mathrm f}$. The floor removes it at a rate $k_{\mathrm s}=v/H$, with $H$ now the cabin height.

<a id="theory-24.4.2-p38"></a>
Send one cabin's worth of air through the filter every two minutes, which makes $k_{\mathrm f}$ 1/120 per second. Two minutes won't clear the cabin, though. Cleaned air mixes back in, so some of it goes through twice while other air has yet to go once. Each second the filter takes about 1/120 of the dust *still floating*. With no other exit, 37% would remain after two minutes. In the [recirculating loop in a room](../indoor/recirculation-connected-rooms.md#theory-19.3.1-p3), *R* measures airflow. In the [cabin inventory](#theory-24.4.1-p9), *R* counts the mass released so far. Compare the capture rates in the same units, since the room uses hours and the cabin uses seconds. The room allows some air to [bypass the filter](../clouds/particle-capture-filtration.md#theory-6.7.3-p6). Here every grain in the air sent through the loop is caught.

<a id="theory-24.4.2-p39"></a>
With both exits open, they divide the dust in the ratio of their rates. The filter's share of the dust that has left the air is

<a id="theory-24.4.2-eq4"></a>
[Equation 24.4.2.4](#theory-24.4.2-eq4)

$$
\frac{M_{\mathrm{filter}}}{M_{\mathrm{filter}}+M_{\mathrm{floor}}}
=\frac{k_{\mathrm f}}{k_{\mathrm f}+k_{\mathrm s}}.
$$

<details class="theory-proof">
<summary>Show full derivation · Equation 24.4.2.5, with precise inputs, the filter's share and the time law</summary>

<a id="theory-24.4.2-p41"></a>
These inputs fill the table that follows. Let $M_0$ be the starting mass, all in the air, and $t$ the time since the start. Use $H=2$ m, $t=300$ s and $k_{\mathrm f}=1/120$ per second. The falling speeds are $v=1.728135\times10^{-5}$ m/s at 1 µm and $v=0.03351255$ m/s at 50 µm, from [Equation 24.4.2.1](#theory-24.4.2-eq1) and the dry-air values in its derivation. For each row, find the airborne mass with [Equation 24.4.2.6](#theory-24.4.2-eq6) and subtract it from $M_0$. Multiply the mass that left the air by the filter's share from [Equation 24.4.2.4](#theory-24.4.2-eq4). The floor has the rest. Round only at the end.

<a id="theory-24.4.2-p15"></a>
Now see where the two equations come from. Keep the single grain size and the conditions above. In a short time, air next to the floor loses the grains within a distance $v$ times that time. With straight sides, a flat floor, height $H$ and evenly mixed dust, that is a fraction $v/H$ of the airborne mass each second.

<a id="theory-24.4.2-eq5" tabindex="-1"></a>
[Equation 24.4.2.5](#theory-24.4.2-eq5) · One budget for each reservoir

$$
\begin{aligned}
\frac{\mathrm{d}M_{\mathrm{air}}}{\mathrm{d}t}&=-(k_{\mathrm f}+k_{\mathrm s})M_{\mathrm{air}},\\
\frac{\mathrm{d}M_{\mathrm{filter}}}{\mathrm{d}t}&=k_{\mathrm f}M_{\mathrm{air}},\\
\frac{\mathrm{d}M_{\mathrm{floor}}}{\mathrm{d}t}&=k_{\mathrm s}M_{\mathrm{air}}.
\end{aligned}
$$

<a id="theory-24.4.2-p16"></a>
The three rates add to zero, so the total stays at its starting value $M_0$. The filter and the floor always gain in the ratio $k_{\mathrm f}$ to $k_{\mathrm s}$. Both begin empty, so their masses keep that ratio, which gives [Equation 24.4.2.4](#theory-24.4.2-eq4). For the air, take a short step $\Delta t$. The fraction that survives it is about $1-(k_{\mathrm f}+k_{\mathrm s})\Delta t$. Mixing resets the air to an even spread, and the next step keeps the same fraction of what is left. Multiply many ever shorter steps together and the product approaches the exponential in [Equation 24.4.2.6](#theory-24.4.2-eq6).

<a id="theory-24.4.2-p17"></a>
Check the 50 µm row. Divide the falling speed by the 2 m height to get $k_{\mathrm s}=0.01675628$ per second, about twice $k_{\mathrm f}$. After 300 s the exponent is −7.527 and 0.0538% remains, so 99.9462% has left. Divide the filter rate, 0.00833333 per second, by the combined rate, 0.02508961 per second. The filter catches 33.214% of what left the air, or 33.196% of the starting mass. At 1 µm, $k_{\mathrm s}$ is only $8.6\times10^{-6}$ per second, and the filter gets nearly all the dust that leaves the air. With the filter off, setting $t=H/v$ leaves $e^{-1}$, or about 37%, in the mixed air. With the fan and starting mass fixed, raising $k_{\mathrm s}$ lowers the airborne mass, the filter's mass and the filter's share at every later time.

</details>

<a id="theory-24.4.2-p40"></a>
How much has left by a given time? Each exit takes a fixed fraction of whatever remains, so the airborne mass falls exponentially with the time $t$ since the start. This time the starting mass $M_0$ is all in the air, not on a suit.

<a id="theory-24.4.2-eq6"></a>
[Equation 24.4.2.6](#theory-24.4.2-eq6)

$$
M_{\mathrm{air}}=M_0\,e^{-(k_{\mathrm f}+k_{\mathrm s})t}.
$$

<a id="theory-24.4.2-p13"></a>
Leave the fan alone and swap 1 µm grains for 50 µm grains, which fall about 1,900 times faster. What happens in the air and at the filter? The table gives percentages of the starting mass. Its inputs and a worked row are in the derivation above.

| Share of starting mass after 5 min | In the air | In the filter | On the floor |
| --- | ---: | ---: | ---: |
| 1 µm grains | 8.2% | 91.7% | 0.1% |
| 50 µm grains | 0.05% | 33.2% | 66.7% |

<a id="theory-24.4.2-p14"></a>
With larger grains, less dust remains in the air and less reaches the filter. A second exit clears the air faster and starves the first exit at the same time.

<a id="theory-24.4.2-p33"></a>
Now change the fan instead. Keep the 50 µm grains and double the airflow through the filter, which doubles $k_{\mathrm f}$. Less than 0.01% stays in the air, and the filter's catch rises from 33.2% to about half of the starting mass. A faster fan and faster settling both clear the air, but they push the filter's load in opposite directions.

### Mix two sizes

<a id="theory-24.4.2-p34"></a>
Real dust comes in many sizes. Go back to the first fan setting and start with 50 g of 1 µm grains and 50 g of 50 µm grains. What share of the removed dust reaches the filter in five minutes? Each size has its own starting mass of 50 g, half of the total. For each one, find what is still airborne with [Equation 24.4.2.6](#theory-24.4.2-eq6), then split the rest with [Equation 24.4.2.4](#theory-24.4.2-eq4). Add the grams that left the air, add the grams in the filter, and only then divide.

| Grams after 5 min | Left the air | In the filter |
| --- | ---: | ---: |
| 1 µm grains | 45.91 | 45.86 |
| 50 µm grains | 49.97 | 16.60 |
| Both | 95.88 | 62.46 |

<a id="theory-24.4.2-p35"></a>
The filter has 62.46 of the 95.88 g, or 65.1%. A tempting shortcut is to average the two settling rates and use Equation 24.4.2.4 once. That gives 49.9%, which is wrong. Most of the large grains leave early, so the average soon stops describing the dust still in the air. The filter's share changes too, from 55.6% after one minute to 65.1% after five.

### Did the clearer air leave a heavier filter?

<a id="theory-24.4.2-p18"></a>
Return to the opening bet. Researchers simulated one grain size at a time in an airlock with eight air inlets, then combined the sizes into two mixes of 200 g, all airborne at the start. One used the sizes shaken from a fabric bag that had been tumbled in simulated lunar soil and brushed. The other used the average sizes in lunar soil samples, which include more large grains [[1]](#fox "Fox et al. (2025) · p. 5, Fig. 3, and pp. 11–12, Figs. 6 and 7 · Starting mass, eight-inlet airlock and the two size mixes. The beanbag procedure is on p. 3."). The lunar sample mix left the clearer air, with 8.9 g floating against 11.5 g. *Clearer* means less dust mass here, not how the air would look. Did its filter catch more?

<a id="theory-24.4-fig3"></a>
<img src="../../images/lunar-cabin/inventory.svg" width="340" alt="Paired horizontal bars show simulated dust mass after five minutes, from 200 g at the start. With beanbag sizes, 11.5 g remains in the air, 134.8 g is in the filter and 53.7 g is on the walls. With lunar sample sizes, the masses are 8.9 g, 103.8 g and 87.3 g. The lunar sample case has less in both the air and the filter, and more on the walls.">

[**Figure 24.4.3.**](#theory-24.4-fig3) Where 200 g of dust is after five minutes in the simulated airlock. Solid bars use the sizes from the fabric bag, which the study calls a beanbag. Striped bars use the lunar soil samples. *Walls* means every airlock surface, including the floor. Each set of bars adds to 200 g. These are model results, not flight data.

<a id="theory-24.4.2-p19"></a>
It caught 31.0 g less. The walls and floor hold 33.6 g more, made up of that 31.0 g and the 2.6 g no longer in the air [[1]](#fox "Fox et al. (2025) · p. 12, Table 7, Total Dust · Airborne, filter and wall masses. The differences are ours."). With equal starting masses, the filter in the clearer run catches more only when the extra mass on the walls is smaller than the drop in airborne mass. Judge by the filter and you would pick the wrong run as the one with clearer air.

<a id="theory-24.4.2-p21"></a>
The code checks the sums. Before you read the output, predict which mix sent the larger *share* of its removed dust to the filter.

```python
"""Check two simulated dust inventories against their 200 g starting mass."""

starting_mass = 200.0  # g, already airborne when the simulation begins
# Fox et al. (2025), Table 7, Total Dust: g in air, filter and on walls
simulated_mass = {
    "beanbag": (11.5, 134.8, 53.7),
    "lunar sample": (8.9, 103.8, 87.3),
}

for size_mix, (air_mass, filter_mass, wall_mass) in simulated_mass.items():
    total_mass = air_mass + filter_mass + wall_mass
    removed_mass = starting_mass - air_mass
    filter_share = filter_mass / removed_mass
    print(f"{size_mix}: total {total_mass:.1f} g")
    print(f"  Removed from air: {removed_mass:.1f} g")
    print(f"  Filter share of removal: {filter_share:.1%}")

changes = [
    lunar - beanbag
    for beanbag, lunar in zip(*simulated_mass.values(), strict=True)
]
for place, change in zip(("air", "filter", "walls"), changes, strict=True):
    print(f"lunar sample minus beanbag, {place}: {change:+.1f} g")
print(f"sum of changes: {abs(sum(changes)):.1f} g")
```

```text
beanbag: total 200.0 g
  Removed from air: 188.5 g
  Filter share of removal: 71.5%
lunar sample: total 200.0 g
  Removed from air: 191.1 g
  Filter share of removal: 54.3%
lunar sample minus beanbag, air: -2.6 g
lunar sample minus beanbag, filter: -31.0 g
lunar sample minus beanbag, walls: +33.6 g
sum of changes: 0.0 g
```

<a id="theory-24.4.2-p22"></a>
The beanbag mix sent the larger share to its filter, 71.5% against 54.3%. The model's filter catches everything that reaches it [[1]](#fox "Fox et al. (2025) · p. 10 · Outlet filter assumed 100% efficient."), but less of the lunar sample mix got that far. More of it met a surface first.

<a id="theory-24.4.2-p23"></a>
Settling is not the only way to reach a wall. In our invented cabin, 0.1% of the 1 µm grains land in five minutes. In the simulated airlock, 13.4% of them end up on surfaces [[1]](#fox "Fox et al. (2025) · p. 11, Table 6 · Eight-inlet airlock, 1 µm grains after five minutes, with 5.8% airborne, 80.3% in the filter and 13.4% on walls. The row adds to 99.5%, more than rounding explains, and we leave it as printed. The gas and temperature are on p. 10."). Moving air can carry a fine grain into a wall long before it could fall to the floor, though the two cabins also differ in shape and gas.

<a id="theory-24.4.2-p20"></a>
How far can we trust these numbers? The totals of 200 g only check the arithmetic. The table of masses prints no time, so we take five minutes from the figure the paper says it used [[1]](#fox "Fox et al. (2025) · p. 11, Fig. 6 caption, and p. 12 · Five-minute results, and the statement that Table 7 uses them."). The sizes stop at 150 µm, and the paper does not explain how it handled larger grains in the lunar sample mix. The model starts with loose dust and its surfaces never give dust back [[1]](#fox "Fox et al. (2025) · p. 11 · Permanent wall trapping and dust spread through the air at the start. The simulated sizes in Fig. 6 stop at 150 µm."). It cannot tell us how dust left a suit, and testing the rest would take measurements in a real cabin.

### Take away the weight

<a id="theory-24.4.2-p24"></a>
Leave the simulated airlock and go back to our ideal cabin, where only the floor and the filter collect dust. Now put it in orbit. The cabin and the grain fall together, so $g$ becomes zero in our equations, and $v$ and $k_{\mathrm s}$ go with it. For the same 50 µm grains, only the filter is left. After five minutes 8.2% would be in the air, up from 0.05% on the Moon, and 91.8% in the filter, up from 33.2%. Closing one exit leaves dustier air and a fuller filter.

<a id="theory-24.4.2-p42"></a>
That holds when only the floor collects dust. In a real cabin, moving air also carries grains into walls, with no help from gravity. Larger grains take longer to turn with the air, so more of them can be expected to hit a surface [[1]](#fox "Fox et al. (2025) · p. 9, discussion of Table 4 · Larger particles follow changes in the airflow less closely, so more are expected to reach interior surfaces."). If two mixes of sizes flew in such a cabin, the one with clearer air could still have the lighter filter.

<a id="theory-24.4.2-p25"></a>
How much more dust comes loose during those five minutes? In our ideal cabin none does, because we set that release to zero. That isn't a prediction. In a real cabin, a grain resting loosely on the floor has lost the weight that held it there, so a slight nudge or draft may move it. A grain stuck in the suit's cloth has not lost its grip.

<a id="theory-24.4.2-p26"></a>
Apollo 12 shows why the difference matters, because one crew saw the same cabin with weight and without it. The lunar module pilot, Alan Bean, said the cabin air stayed excellent on the Moon, though they had carried in quite a lot of dust. In orbit, a lot of dust and dirt was floating [[2]](#gaier "Gaier (2005) · PDF p. 35, printed p. 31, debrief p. 19-11 · Bean's account of cabin air on the surface and in orbit."). The crew's part of the mission report says there was enough to affect vision. On the way home, much of the dust stuck to the equipment floated off [[8]](#apollo12 "Apollo 12 Mission Report (1970) · section 9, Pilots' Report, p. 9-21, PDF p. 182 · Floating dust after orbit insertion, and equipment that became cleaner.").

<a id="theory-24.4.2-p43"></a>
Apollo 11's crew had worried about floating dust after ascent, then reported that it was not a problem [[2]](#gaier "Gaier (2005) · PDF p. 21, printed p. 17, mission report p. 12-7 · Apollo 11 report on dust after ascent."). The amount of dust may be part of the difference. The Apollo 12 report judged that its crew had met appreciably more than Apollo 11's, though neither account gives an airborne mass [[8]](#apollo12 "Apollo 12 Mission Report (1970) · section 6.2, p. 6-5, PDF p. 109 · Amount of dust compared with Apollo 11, given as an impression without a measured mass.").

<a id="theory-24.4.2-p27"></a>
Lost settling can explain why loose dust stayed up. What loosened it is less clear. The Apollo 12 report suggests the dust clung less strongly in gas than in a vacuum, but gives no measurement of that force [[8]](#apollo12 "Apollo 12 Mission Report (1970) · p. 6-5, PDF p. 109 · Proposed change in adhesion."). Nor was weight the only thing that changed. The crew had fired an engine to leave the Moon, and people and gear kept moving.

**Gravity helps decide how long loose dust stays in the air. Something has to loosen it first.**

### Try it in a workshop

<a id="theory-24.4.2-p28"></a>
Here is an invented case on Earth. A closed workshop starts clean each day, with a recirculating filter fan running. Sanding releases 60 g of wood dust in all, and none is stirred up again. Some is caught or lands before the sanding ends. One hour after it stops, Monday has 2 g in the air and 46 g on the filter. Tuesday has 1 g in the air and 22 g on the filter. Which day has cleared more dust from the air by then, and where is the rest? Next, sweeping on Tuesday sends 4 g from the floor into the air. What are the three masses at that moment, before any lands or is caught?

<a id="theory-24.4.2-p29"></a>
**Solution.** Tuesday cleared slightly more, 59 g against 58 g, with less than half as much on its filter. The rest is on the floor, walls and benches, 12 g on Monday and 37 g on Tuesday. After the sweeping, the air holds 5 g, the surfaces 33 g and the filter 22 g. That still adds to 60 g, although the total released has risen to 64 g.

<a id="theory-24.4.2-p30"></a>
What made Tuesday different? More coarse grains could do it. Suppose 48 g of Monday's dust and 23 g of Tuesday's were too fine to settle, while the rest landed at once. The same fan would then give almost exactly the masses we saw. Now keep the grain sizes, the timing of the sanding and the rate of loss to surfaces unchanged, in evenly mixed air. A slower fan alone would leave more dust floating, yet Tuesday had less.

<a id="theory-24.4.2-p44"></a>
The grains could even have been one size on both days if two rates changed. Our lunar dust was all in the air at the start. Here the sanding adds dust for an hour, so by the time we look, the newest dust has had one hour to clear and the oldest has had two. Suppose the sanding is steady. Lowering the filter's rate from 1.92 to 1.10 per hour and raising the rate of loss to all the workshop's surfaces from 0.50 to 1.85 per hour then turns Monday's masses into Tuesday's. Raising the surfaces' rate alone doesn't fit this case. By the time the filter's catch is down to 22 g, the air holds only about 0.06 g.

<details class="theory-proof">
<summary>Show calculation · Equation 24.4.2.7, an hour of steady sanding and an hour of clearing</summary>

<a id="theory-24.4.2-p46"></a>
Split the 60 g into 60 one-gram batches, one for each minute of sanding. Every batch follows [Equation 24.4.2.6](#theory-24.4.2-eq6) on its own clock. Rates here are per hour, not per second. The rate of loss to surfaces $k_{\mathrm w}$ covers the floor, walls and benches by deposition from the air, so it isn't just $v/H$. Write $k=k_{\mathrm f}+k_{\mathrm w}$ and let $R$ be the 60 g released. The newest dust was released $t_1=1$ hour ago and the oldest $t_2=2$ hours ago. Each batch carries the same mass, so the fraction still airborne is the average of the batches’ surviving fractions. As we divide the hour into ever shorter intervals, this average approaches the time average of the exponential from $t_1$ to $t_2$. Integrating the exponential and dividing by the length of that interval gives

<a id="theory-24.4.2-eq7" tabindex="-1"></a>
[Equation 24.4.2.7](#theory-24.4.2-eq7) · Average survival after steady release

$$
\frac{M_{\mathrm{air}}}{R}=\frac{e^{-kt_1}-e^{-kt_2}}{k(t_2-t_1)}.
$$

<a id="theory-24.4.2-p47"></a>
On Monday $k=1.92+0.50=2.42$ per hour, and 60 g times $(0.088922-0.007907)/2.42$ leaves 2.01 g in the air. The filter has $1.92/2.42$ of the other 57.99 g, or 46.01 g. Adding up the 60 batches, with ages from 60.5 to 119.5 minutes, gives the same masses to the nearest 0.01 g. A single burst doesn't. Release all 60 g as the sanding stops and 5.34 g remains an hour later. Release it all as the sanding starts and 0.47 g remains. In the table, rates are per hour and masses are in grams.

| Quantity | Mon | Tue | Test |
| --- | ---: | ---: | ---: |
| Filter rate | 1.92 | 1.10 | 1.92 |
| Surface rate | 0.50 | 1.85 | 3.311 |
| Air | 2.01 | 1.01 | 0.06 |
| Filter | 46.01 | 22.00 | 22.00 |
| Surfaces | 11.98 | 36.99 | 37.94 |

<a id="theory-24.4.2-p48"></a>
The test column changes only the surfaces' rate from Monday's. It keeps the filter rate, the 60 g, the steady hour of sanding, the hour of clearing and the even mixing. All three columns describe the moment before the sweeping.

</details>

<a id="theory-24.4.2-p45"></a>
So the three masses can't name the cause. Measuring the grain sizes, the flow through the filter or how fast the air clears after sanding would narrow it down. And if a door had been open, Tuesday's 37 g would include whatever blew outside.

### Back to the sleeve

<a id="theory-24.4.2-p31"></a>
Leave the workshop and return to the astronaut. The cabin is now in free fall, its air is clean, and one grain is still stuck to a sleeve. Must the air gain a grain? No. Nothing has shaken the grain off the sleeve. Now turn the question around. If a camera catches a [rock already in flight above Bennu](lunar-ejecta-and-asteroid-particles.md#theory-24.5.1-p1), can its motion tell us what shook it loose?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="fox"></a>
[1] R. T. Fox, M. Prado, J. H. Litofsky, S. R. Nagpal and M. Navarro (2025). Lunar dust fates in the HLS crew compartment: Novel experimental and analytical characterization and techniques. 54th International Conference on Environmental Systems, ICES-2025-57. [NASA record](https://ntrs.nasa.gov/citations/20250003971). [PDF](https://ntrs.nasa.gov/api/citations/20250003971/downloads/ICES-2025-57.pdf), with [conditions, p. 8](https://ntrs.nasa.gov/api/citations/20250003971/downloads/ICES-2025-57.pdf#page=8), [Tables 4 and 5, p. 9](https://ntrs.nasa.gov/api/citations/20250003971/downloads/ICES-2025-57.pdf#page=9), [filter assumption, p. 10](https://ntrs.nasa.gov/api/citations/20250003971/downloads/ICES-2025-57.pdf#page=10), [Table 6 and Fig. 6, p. 11](https://ntrs.nasa.gov/api/citations/20250003971/downloads/ICES-2025-57.pdf#page=11) and [Table 7, p. 12](https://ntrs.nasa.gov/api/citations/20250003971/downloads/ICES-2025-57.pdf#page=12). Table 7 prints no time. Five minutes is inferred from its stated use of Fig. 6. The 1 µm row for eight inlets in Table 6 adds to 99.5%, and we use it as printed. [Bag preparation, PDF p. 3](https://ntrs.nasa.gov/api/citations/20250003971/downloads/ICES-2025-57.pdf#page=3). [Size distributions, PDF p. 5](https://ntrs.nasa.gov/api/citations/20250003971/downloads/ICES-2025-57.pdf#page=5).
Return to [24.4 ¶3](#theory-24.4-p3), [24.4.1 ¶4](#theory-24.4.1-p4), [24.4.2 ¶2](#theory-24.4.2-p2), [24.4.2 ¶5](#theory-24.4.2-p5), [24.4.2 ¶37](#theory-24.4.2-p37), [24.4.2 ¶9](#theory-24.4.2-p9), [24.4.2 ¶11](#theory-24.4.2-p11), [24.4.2 ¶18](#theory-24.4.2-p18), [24.4.2 ¶19](#theory-24.4.2-p19), [24.4.2 ¶22](#theory-24.4.2-p22), [24.4.2 ¶23](#theory-24.4.2-p23), [24.4.2 ¶20](#theory-24.4.2-p20), [24.4.2 ¶42](#theory-24.4.2-p42).

<a id="gaier"></a>
[2] J. R. Gaier (2005). The effects of lunar dust on EVA systems during the Apollo missions. NASA/TM-2005-213610. [NASA record](https://ntrs.nasa.gov/citations/20050160460) and [PDF](https://ntrs.nasa.gov/api/citations/20050160460/downloads/20050160460.pdf), with [the Apollo 17 debrief, PDF p. 70](https://ntrs.nasa.gov/api/citations/20050160460/downloads/20050160460.pdf#page=70). [Apollo 12 debrief, PDF p. 35](https://ntrs.nasa.gov/api/citations/20050160460/downloads/20050160460.pdf#page=35). [Apollo 11, PDF p. 21](https://ntrs.nasa.gov/api/citations/20050160460/downloads/20050160460.pdf#page=21).
Return to [24.4.1 ¶2](#theory-24.4.1-p2), [24.4.2 ¶26](#theory-24.4.2-p26), [24.4.2 ¶43](#theory-24.4.2-p43).

<a id="filters"></a>
[3] R. Christoffersen, J. F. Lindsay, S. K. Noble and others (2009). Lunar dust effects on spacesuit systems: Insights from the Apollo spacesuits. NASA/TP-2009-214786. [LPI copy](https://www.lpi.usra.edu/lunar/strategies/ChristoffersenEtAl_NASA-TP-2009-214786_LunarDustEffectsSpacesuitSystems.pdf), with [the Apollo 11 filters, PDF p. 46](https://www.lpi.usra.edu/lunar/strategies/ChristoffersenEtAl_NASA-TP-2009-214786_LunarDustEffectsSpacesuitSystems.pdf#page=46). [Suit history, PDF p. 18](https://www.lpi.usra.edu/lunar/strategies/ChristoffersenEtAl_NASA-TP-2009-214786_LunarDustEffectsSpacesuitSystems.pdf#page=18).
Return to [24.4.1 ¶15](#theory-24.4.1-p15), [24.4.1 ¶16](#theory-24.4.1-p16).

<a id="utah"></a>
[4] R. L. Kobrick and J. H. Agui (2018). Preparing for planetary surface exploration by measuring habitat dust intrusion with filter tests during an analogue Mars mission. International Astronautical Congress. [NASA record](https://ntrs.nasa.gov/citations/20190000931) and [PDF](https://ntrs.nasa.gov/api/citations/20190000931/downloads/20190000931.pdf), with [vacuumed mass, p. 8](https://ntrs.nasa.gov/api/citations/20190000931/downloads/20190000931.pdf#page=8), [counts, p. 9](https://ntrs.nasa.gov/api/citations/20190000931/downloads/20190000931.pdf#page=9) and [crew and travel, p. 13](https://ntrs.nasa.gov/api/citations/20190000931/downloads/20190000931.pdf#page=13). [Sampling, PDF p. 7](https://ntrs.nasa.gov/api/citations/20190000931/downloads/20190000931.pdf#page=7). The paper places the baseline count both before the excursion (Table 3) and just before the crew returned (p. 10). [Counter bins, PDF p. 10](https://ntrs.nasa.gov/api/citations/20190000931/downloads/20190000931.pdf#page=10).
Return to [24.4.1 ¶18](#theory-24.4.1-p18), [24.4.1 ¶19](#theory-24.4.1-p19), [24.4.1 ¶20](#theory-24.4.1-p20), [24.4.1 ¶21](#theory-24.4.1-p21).

<a id="sutherland"></a>
[5] U.S. Environmental Protection Agency (2023). [40 CFR §1066.625, Table 3, air row](https://www.govinfo.gov/content/pkg/CFR-2023-title40-vol37/pdf/CFR-2023-title40-vol37-part1066.pdf#page=68). Sutherland viscosity model and parameters.
Return to [24.4.2 ¶36](#theory-24.4.2-p36).

<a id="mean-path"></a>
[6] Particula 0.5.0. [Mean free path calculation, lines 106–172](https://github.com/uncscode/particula/blob/bc24c1d38cbe23228b52d57e214cbdfcf2dccd50/particula/gas/properties/mean_free_path.py#L106-L172). The calculation here supplies its own viscosity.
Return to [24.4.2 ¶37](#theory-24.4.2-p37).

<a id="slip-fit"></a>
[7] R. C. Flagan and J. H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice-Hall. [Slip correction, printed p. 296, Eq. 5.13](https://authors.library.caltech.edu/records/ct9b4-4jj24/files/AirPollution88.pdf?download=1#page=309).
Return to [24.4.2 ¶37](#theory-24.4.2-p37).

<a id="apollo12"></a>
[8] NASA Manned Spacecraft Center (1970). *Apollo 12 Mission Report*. [NASA record](https://ntrs.nasa.gov/citations/19760072997). [Page 9-21, PDF p. 182](https://ntrs.nasa.gov/api/citations/19760072997/downloads/19760072997.pdf#page=182). Section 6.2 on pp. 6-5 and 6-6 gives the report's own explanation. [Adhesion and the comparison with Apollo 11, PDF p. 109](https://ntrs.nasa.gov/api/citations/19760072997/downloads/19760072997.pdf#page=109).
Return to [24.4.2 ¶26](#theory-24.4.2-p26), [24.4.2 ¶43](#theory-24.4.2-p43), [24.4.2 ¶27](#theory-24.4.2-p27).
