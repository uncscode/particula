---
theorySection: true
theorySymbols:
  r: radius@theory-6.2.1-p1
  R: local-collector-radius@theory-6.2.3-p1
  t: local-time@theory-6.2.1-p1
  G: local-growth-coefficient@theory-6.2.1-p1
  s: local-supersaturation@theory-6.2.1-p1
  L: local-liquid-water-content@theory-6.2.1-p3
  N: number-concentration@theory-6.2.1-p3
  ρ: local-liquid-water-density@theory-6.2.1-p3
  π: local-circle-constant@theory-6.2.1-p3
  χ: local-cloudy-air-fraction@theory-6.2.2-p2
  q: local-water-mixing-ratio@theory-6.2.2-p6
  γ: local-cooling-feedback@theory-6.2.2-p6
  y: local-critical-offset@theory-6.2.3-p2
  E: local-collection-efficiency@theory-6.2.3-p2
  v: local-fall-speed@theory-6.2.3-p3
  K: local-pair-kernel@theory-6.2.3-p3
  m: local-drop-mass@theory-6.2.3-p8
  n: number-spectrum@theory-6.2.4-p2
  f: local-counted-property@theory-6.2.4-p4
  a: local-scale-factor@theory-6.2.4-p6
  μ: local-air-viscosity@theory-6.2.3-p11
  k: local-spectrum-shape@theory-6.2.4-p15
description: Compare two clouds that hold the same water in different numbers of drops, and find out which one makes drizzle first and what could reverse the answer.
---

# 6.2 Droplet spectra, entrainment and warm rain

<a id="theory-6.2"></a>
<a id="theory-6.2-fig1"></a>
![Two clouds of equal size hold the same total volume of water, drawn to one scale. The left cloud, 100 drops per cubic centimeter, holds a few larger drops. One drop that has absorbed three others, shown as dashed outlines along its path, is falling inside the cloud. Below the cloud is written 13 minutes. The right cloud, 500 per cubic centimeter, holds five times as many smaller drops as the left cloud began with, and none is shown falling. Below it is written 67 minutes. The times are calculated for 10 percent of the water to reach drops beyond 40 micrometers radius, starting from the same relative width of the size spectrum in both clouds. Apart from the falling drop, the drops drawn in each cloud are equal in size for simplicity.](../../images/droplet-spectra-warm-rain/toc.svg)

<a id="theory-6.2-p1"></a>
Two clouds each hold 1.0 g of liquid water in every cubic meter of air. One shares it among 100 drops per cm³, the other among 500. Which makes drizzle first? Growth by vapor slows as a drop gets larger. Falling drops can also hit and absorb slower ones, which is called *collection*, and that speeds up with size. We let collection act alone and stop the clock when 10% of the water is in drops beyond 40 µm radius. The cloud with fewer drops gets there after about 13 min, the other after about 67. Fewer drops means larger ones, and larger drops of uneven size start collecting sooner. The number of drops at each size is a cloud's *droplet spectrum*. Both spectra start with the same smooth shape and the same *relative width*, a standard deviation of 25% of the mean radius. Make the first cloud's sizes nearly uniform and the second's very uneven, and the order can reverse.

## Knowledge graph

<a id="theory-6.2-fig2"></a>
<img src="../../images/droplet-spectra-warm-rain/graph.svg" width="360" alt="Concept map of what lets a cloud's water become drizzle. An upper group, how the water is shared, holds three ideas. Dry air mixed in removes liquid water, and it also shrinks the drops or removes some. Liquid water, 1 gram in each cubic meter of air, is shared among the drops. One large drop beside five small ones stands for few drops, 100 per cubic centimeter, against many, 500 per cubic centimeter. An arrow says fewer are bigger and leads to a lower group, what size allows. Its central claim is that bigger, uneven drops get a head start. A note says that the minutes last until 10 percent of the water is past 40 micrometers. Two computed curves show the water per micrometer of drop radius. Before any zoom they enclose equal areas, because both clouds hold equal water. The rust curve for many drops is tall and narrow and peaks near 8 micrometers. The teal curve for few drops is lower and wider and peaks near 14 micrometers. A dotted vertical line marks 24 micrometers. Past it, heights are multiplied by 10 so that a small teal tail can be seen. That tail holds about 1 percent of the water, while the cloud with many drops has almost none there. The calculated time, by collection alone, is 13 minutes with few drops and 67 minutes with many. The relative width, 25 percent of the mean radius in both clouds, puts some of the first cloud's drops past the line. Below, on the same radius axis, two computed growth speeds for the cloud with few drops cross at the line, at a ring labeled yardstick, equal speed. Condensation slows with size, and it narrows the relative width when all drops meet the same supersaturation. Collection speeds up with size, and it moves water past the line. The two growth curves are drawn for the cloud with few drops at 0.20 percent supersaturation, and the corners in the collection curve come from the efficiency table. The exact crossing depends on the cloud and the supersaturation, and 24 micrometers serves here as one common yardstick. In the changed case at the bottom only the widths differ, 10 percent with few drops and 40 percent with many. The order reverses, 32 minutes with few drops and 28 with many. The curves show that case, with the tail of the cloud with many drops drawn at 100 times its height. At 35 percent that cloud still has the bigger tail, yet it loses, at 36 minutes.">

<a id="theory-6.2-p2"></a>
At the top, few or many drops share one gram of water, and dry air can take some away. Below, two humps show how much of the water, not how many of the drops, sits at each radius. With fewer drops the hump lies at larger sizes, and about 1% of its water is already past 24 µm. That line is a yardstick and not a switch. There a drop in the first cloud grows equally fast by condensation and by collection, as the two crossing curves show. The minutes come from collection among drops of all sizes. In the bottom panel the cloud with few drops has a relative width of only 10%. Against a width of 40% it loses. Against 35% it wins, although the other cloud still has the bigger tail, because the rest of that cloud's drops are smaller and harder to collect. How far can condensation alone take a drop?

<a id="theory-6.2.1"></a>
## 6.2.1 Condensational growth of a droplet spectrum

<a id="theory-6.2.1-p1"></a>
[Section 6.1](kohler-activation.md#theory-6.1.3-eq4) left us with activated drops in slightly supersaturated air, whose relative humidity is a little over 100%. Once a drop is well past the peak of its Köhler curve, curvature and salt hardly matter. Its radius $r$ then changes with time $t$ at a rate set by the supersaturation $s$, the excess over 100%, and the growth coefficient $G$ in m² s⁻¹, which includes [the heat released](kohler-activation.md#theory-6.1.3-eq6). Multiply that rate by $2r$ and integrate from a starting radius $r_0$ at steady $s$ [[1]](#lm "Lohmann & Mahrt (2026) · §8.1.3–8.1.4, p. 249, Eqs. 8.29 and 8.31 · Growth rate without curvature or solute, and its integral at constant supersaturation.").

<a id="theory-6.2.1-eq1"></a>
[Equation 6.2.1.1](#theory-6.2.1-eq1) · Growth by vapor alone

$$
r\frac{dr}{dt}=Gs,
\qquad
r^2=r_0^2+2Gst .
$$

<a id="theory-6.2.1-p2"></a>
Equal times add equal amounts to $r^2$, so each further micrometer takes longer. (Large falling drops exchange vapor somewhat faster, which we neglect.) At 10 °C and 900 hPa, $G=9.47\times10^{-11}$ m² s⁻¹. Hold the air at $s=0.20\%$, entered as the fraction 0.0020, and calculate the waiting times.

| Growth in radius | Time by condensation |
| --- | ---: |
| 10 to 20 µm | 13 min |
| 20 to 100 µm | 7.0 h |
| 100 µm to 1 mm | 30 days |

<a id="theory-6.2.1-p3"></a>
Let $N$ be the number of drops and $L$ the mass of liquid water, both per volume of air. (In Section 6.1, $L$ was latent heat and $N$ a count per kg of dry air.) The water density is $\rho_\text{w}=997$ kg m⁻³. A drop that holds the average volume has the *mean-volume radius* $r_\text{v}$. The sphere formula, with its $\pi$, gives

<a id="theory-6.2.1-eq2"></a>
[Equation 6.2.1.2](#theory-6.2.1-eq2) · Water shared among drops

$$
L=\frac{4}{3}\pi\rho_\text{w}N r_\text{v}^3 .
$$

<a id="theory-6.2.1-p4"></a>
With $L=1.0$ g m⁻³, 100 cm⁻³ gives $r_\text{v}=13.4$ µm and 500 cm⁻³ gives 7.8 µm. Five times as many drops shrink the mean-volume radius only by $5^{1/3}=1.7$. Even at a steady 0.20%, vapor needs more than an hour to bring either to 40 µm.

### Do the small drops catch up?

<a id="theory-6.2.1-p5"></a>
Put drops of 8 and 12 µm in the same air at 0.20%. After 10 min they measure 17.1 and 19.3 µm. The difference between their squares stays fixed, so the gap in radius shrinks from 4 to 2.2 µm. Uniform condensation narrows a spectrum [[1]](#lm "Lohmann & Mahrt (2026) · §8.1.4, p. 250, Fig. 8.4 · Small droplets catch up and the distribution narrows.").

<a id="theory-6.2.1-p6"></a>
Squires counted drops in marine cumulus clouds at four heights. From a redrawn figure of the histograms we divided the standard deviation by the mean radius [[1]](#lm "Lohmann & Mahrt (2026) · §1.4, p. 33, Fig. 1.22 · Marine cumulus histograms, adapted from Squires (1958). The ratios are our calculation from the digitized bars."). That relative width rises from 24% at 0.3 km above cloud base to 39% at 1.2 km. The higher samples are broader than uniform growth of the lower one would predict, and the averages cannot say why. We give both of our clouds a relative width of 25%, close to the lowest sample, and the same smooth, slightly skewed shape, a gamma distribution in radius. Their mean radii are then 12.6 and 7.4 µm. They lie below $r_\text{v}$ because cubing favors the large drops. What else changes a cloud on its way up?

<a id="theory-6.2.2"></a>
## 6.2.2 Entrainment and dilution

<a id="theory-6.2.2-p1"></a>
A parcel that rises without mixing and [keeps its liquid](../thermodynamics/hydrostatic-balance.md#theory-1.4.3-p8) holds the most water its height allows. This is the *adiabatic* water $L_\text{a}$. In our air 1.0 g m⁻³ is reached about 470 m above cloud base. Real clouds usually hold less because they draw in outside air, which is called [entrainment](../dynamics/boundary-layer.md#theory-7.2.3-p3).

<a id="theory-6.2.2-p2"></a>
Drier air takes liquid from a cloud twice. The water is shared with more air, and some of it evaporates to saturate the newcomer [[2]](#sp "Seinfeld & Pandis (2016) · §17.2.3, p. 722, Eq. 17.40 · Water balance of an entraining parcel, with dilution and evaporation."). Let $\chi$ be the fraction of the mixture, by mass of dry air, that came from the cloud. Mix four parts of cloud with one part of outside air, so $\chi=0.80$. Give the outside air the same temperature and 70% relative humidity. Dilution alone would leave 0.80 g m⁻³. Evaporation takes another 0.24, and 0.56 g m⁻³ remains. Saturated outside air at that temperature would only dilute, leaving 0.80 g m⁻³ in 80 unchanged drops per cm³.

### Fewer drops or smaller ones?

<a id="theory-6.2.2-p3"></a>
Which drops paid for the lost water? Write Equation 6.2.1.2 for the mixed cloud and for the unmixed one, marked a, and divide.

<a id="theory-6.2.2-eq1"></a>
[Equation 6.2.2.1](#theory-6.2.2-eq1) · Two ways to lose the same water

$$
\frac{L}{L_\text{a}}=\frac{N}{N_\text{a}}\,\frac{r_\text{v}^3}{r_\text{v,a}^3} .
$$

<a id="theory-6.2.2-p4"></a>
In *homogeneous* mixing the air mixes faster than drops evaporate, and every drop shrinks. Each loses about the same amount of $r^2$, which is Equation 6.2.1.1 run backward, so the small ones shrink most and the relative width grows. In *inhomogeneous* mixing drops evaporate faster, so those near the dry air vanish and the rest keep their size [[2]](#sp "Seinfeld & Pandis (2016) · §24.8.4, p. 997 · Homogeneous and inhomogeneous mixing limits. The dilution of number in the homogeneous limit is our addition."). For the cloud with 100 cm⁻³ we calculate

| After mixing | $N$ (cm⁻³) | $r_\text{v}$ (µm) | $L$ (g m⁻³) |
| --- | ---: | ---: | ---: |
| Unmixed cloud | 100 | 13.4 | 1.00 |
| All drops shrink, if equal in size | 80 | 11.9 | 0.56 |
| Some drops vanish | 56 | 13.4 | 0.56 |

<a id="theory-6.2.2-p5"></a>
The last two rows hold the same water, so $L$ alone cannot tell them apart. In the shrinking row, 80 is the effect of dilution alone, which is exact for equal drops. In a spectrum the smallest drops lose all their $r^2$ and vanish even here. For our cloud that is 1 drop in 100, all below 6.4 µm, and at $\chi=0.65$ it is about 1 in 4.

<details class="theory-proof">
<summary>Show full derivation · Dilution, evaporation and the cooling that limits it</summary>

<a id="theory-6.2.2-p6"></a>
Count water $q$ in kg per kg of dry air. The cloud holds liquid $q_\text{l,a}$ and vapor $q_\text{sat}$ at its temperature, and the outside air holds vapor $q_\text{e}$. Let $q_\text{ev}$ be the liquid that evaporates. It cools the mixture by $\lambda q_\text{ev}/c$, with the latent heat $\lambda=2.48\times10^6$ J kg⁻¹ and the heat capacity $c=1005$ J kg⁻¹ K⁻¹. Cooler air needs less vapor. The pure number $\gamma=(\lambda/c)\,dq_\text{sat}/dT$ measures that relief, where $T$ is temperature.

<a id="theory-6.2.2-eq2" tabindex="-1"></a>
[Equation 6.2.2.2](#theory-6.2.2-eq2) · Vapor needed to saturate the mixture, equal starting temperatures

$$
\begin{aligned}
\chi q_\text{sat}+(1-\chi)q_\text{e}+q_\text{ev}&=q_\text{sat}-\gamma q_\text{ev}, \\[4pt]
q_\text{ev}&=\frac{(1-\chi)(q_\text{sat}-q_\text{e})}{1+\gamma} .
\end{aligned}
$$

<a id="theory-6.2.2-p7"></a>
The liquid left is the diluted share less what evaporated.

<a id="theory-6.2.2-eq3" tabindex="-1"></a>
[Equation 6.2.2.3](#theory-6.2.2-eq3) · Liquid that remains

$$
\frac{q_\text{l}}{q_\text{l,a}}=\chi-\frac{(1-\chi)(q_\text{sat}-q_\text{e})}{(1+\gamma)\,q_\text{l,a}} .
$$

<a id="theory-6.2.2-p8"></a>
Here $q_\text{sat}=8.60$, $q_\text{e}=6.00$ and $q_\text{l,a}=0.916$ g kg⁻¹, and $\gamma=1.44$. Then $q_\text{ev}=0.20\times2.60/2.44=0.21$ g kg⁻¹, the air cools by 0.53 °C and the ratio is $0.80-0.23=0.57$. A nonlinear moist-enthalpy calculation that includes the heat capacity of water gives 0.56. The equations apply while liquid remains. Below about $\chi=0.54$ (0.55 in the nonlinear calculation) the demand exceeds the supply $\chi q_\text{l,a}$, so all the liquid evaporates and the mixture stays unsaturated. Cooling makes the air only 0.2% denser, so ratios per volume and per kg nearly agree.

</details>

### What did one flight show?

<a id="theory-6.2.2-p9"></a>
On 11 January 2005, flight RF12 of the RICO campaign crossed trade-wind cumulus clouds. Averages over seven clouds, 918 m above cloud base, gave the following [[3]](#gerber "Gerber et al. (2008) · p. 88 and p. 91, Tables 2 and 3, level 4 · Flight date, height, measured L, N and mean-volume radius, and their adiabatic values.").

| At 918 m | Measured | Adiabatic | Ratio |
| --- | ---: | ---: | ---: |
| $L$ (g m⁻³) | 0.536 | 2.11 | 0.25 |
| $N$ (cm⁻³) | 116 | 98 (inferred) | 1.18 |
| $r_\text{v}$ (µm) | 10.6 | 17.3 | 0.23 (cubed) |

<a id="theory-6.2.2-p10"></a>
The point fits neither limit. Mixing alone can only lower $N$, yet the mean $N$ lies above our reference. The authors propose that new drops formed on particles in the entrained air [[3]](#gerber "Gerber et al. (2008) · p. 102 · New droplets activated on entrained condensation nuclei."). That excess is uncertain, because the paper does not print $N_\text{a}$. We inferred 98 cm⁻³ from its other two adiabatic values with Equation 6.2.1.2. The measured values are separate averages, so the ratios need not satisfy Equation 6.2.2.1 exactly.

<a id="theory-6.2.2-p11"></a>
So the missing water is clear and the kind of mixing is not. A pair of $N$ and $r_\text{v}$ separates the limits only when $N_\text{a}$ is known independently, the entrained air is well below saturation and no drops were added or collected on the way up. Set mixing aside for now. What can the largest drops of our two unmixed clouds do next?

<a id="theory-6.2.3"></a>
## 6.2.3 Collision and collection efficiencies

<a id="theory-6.2.3-p1"></a>
Equal drops fall at the same speed, so in still air they never collect one another. A drop of radius $R$ falls faster than a smaller drop of radius $r$ and gains on it. If the air played no part, they would touch whenever their centers passed within $R+r$. But air flows around the large drop and carries small ones aside. [Section 5.2](../dynamics/coagulation-statistics.md#theory-5.2.5-p6) left this correction for later. (We now use radii, and $R$ is no longer the gas constant.)

<a id="theory-6.2.3-p2"></a>
Let $y_\text{c}$ be the largest sideways offset, measured far ahead of the large drop, that still ends in a hit. The *collision efficiency* $E_\text{c}$ compares the area that is really hit with the full area. The *coalescence efficiency* $E_\text{coal}$ is the fraction of hits that merge. Their product is the *collection efficiency* $E$ [[1]](#lm "Lohmann & Mahrt (2026) · §6.4.1, p. 190, Eq. 6.19, and §8.2.1, p. 257, Eq. 8.35 · Collision efficiency as a ratio of areas, and collection as collision times coalescence."). Wallace and Hobbs use $E_\text{c}$ for the product [[4]](#wh "Wallace & Hobbs (2006) · pp. 225–226, Eq. 6.25 and Fig. 6.20 · Collision efficiency is an area ratio. Multiplying by the fraction of hits that merge gives collection efficiency."). Here $E_\text{c}$ refers to collision alone.

<a id="theory-6.2.3-eq1"></a>
[Equation 6.2.3.1](#theory-6.2.3-eq1) · Three efficiencies

$$
E_\text{c}=\frac{y_\text{c}^2}{(R+r)^2},
\qquad
E=E_\text{c}\,E_\text{coal} .
$$

<a id="theory-6.2.3-p3"></a>
$E_\text{c}$ can exceed 1, because the wake of one drop can draw in another of nearly equal size [[1]](#lm "Lohmann & Mahrt (2026) · §8.2.1, pp. 256–257, Fig. 8.8 · Efficiencies above one for large collectors and similar sizes, attributed to wake capture."). With [fall speeds](../properties/drag-inertia-settling.md#theory-3.3.3-p2) $v$, the *collection kernel* $K$ is the volume of air, in m³ s⁻¹, that one pair clears [[1]](#lm "Lohmann & Mahrt (2026) · §8.2.3, p. 262, Eq. 8.49 · Gravitational collection kernel in still air.").

<a id="theory-6.2.3-eq2"></a>
[Equation 6.2.3.2](#theory-6.2.3-eq2) · Volume swept by a pair in still air

$$
K(R,r)=\pi E(R,r)\,(R+r)^2\,|\,v(R)-v(r)\,| .
$$

<a id="theory-6.2.3-p4"></a>
The next table gives $E_\text{c}$ for a larger radius $R$ and a smaller $r$, calculated from the flow around the drops. The values are attributed to Hall (1980) and come from a published collision code [[5]](#bott "Bott, coad1d.f · data block labeled “collision efficiencies of hall kernel” · Secondhand source of the 6 by 7 values, a subset of 15 radii by 21 ratios."). We count every hit as a merger, $E_\text{coal}=1$, so $E=E_\text{c}$ in all our calculations.

| $R$ (µm) | $r/R=0.1$ | 0.2 | 0.3 | 0.4 | 0.6 | 0.8 | 0.9 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.007 | 0.014 | 0.024 | 0.027 | 0.037 | 0.037 | 0.035 |
| 20 | 0.009 | 0.016 | 0.032 | 0.052 | 0.082 | 0.057 | 0.040 |
| 30 | 0.010 | 0.060 | 0.200 | 0.400 | 0.590 | 0.490 | 0.450 |
| 40 | 0.070 | 0.500 | 0.680 | 0.780 | 0.780 | 0.770 | 0.790 |
| 50 | 0.400 | 0.700 | 0.830 | 0.880 | 0.900 | 0.890 | 1.010 |
| 100 | 0.790 | 0.950 | 0.950 | 1.000 | 1.000 | 1.000 | 1.040 |

<a id="theory-6.2.3-p5"></a>
A 20 µm drop collects about 8% at most of what lies in its path. At 40 µm the share exceeds two thirds once $r/R$ reaches 0.3. Laboratory collectors of 63 to 98 µm gathered 0.60 to 0.70 of the drops in their path, and the authors infer that 63 to 83% of hits merged [[6]](#ochs "Ochs & Beard (1982) · pp. 249–250, Fig. 3 · Measured collection efficiencies for 15 pairs, R = 63–98 µm and r = 11–26 µm, and the inferred coalescence efficiencies."). Counting every hit as a merger should therefore make our drizzle come early. We found no measurement for collectors below 63 µm, where drizzle gets started.

### When does collection overtake condensation?

<a id="theory-6.2.3-p6"></a>
Let the falling drop meet many small drops of one radius $r$ that together hold water $L$, here the unmixed 1.0 g m⁻³. Compare its growth rates.

<a id="theory-6.2.3-eq3"></a>
[Equation 6.2.3.3](#theory-6.2.3-eq3) · Growth by vapor and by collection

$$
\begin{aligned}
\left.\frac{dR}{dt}\right|_\text{vapor}&=\frac{Gs}{R}, \\[4pt]
\left.\frac{dR}{dt}\right|_\text{collection}&=\frac{EL}{4\rho_\text{w}}\left(1+\frac rR\right)^2[\,v(R)-v(r)\,] .
\end{aligned}
$$

<a id="theory-6.2.3-p7"></a>
Try a 30 µm drop at $s=0.20\%$. Vapor adds 0.38 µm min⁻¹. Among drops of 13.4 µm, $r/R=0.45$ and the table gives $E=0.44$. The fall speeds are 0.102 and 0.022 m s⁻¹, and collection adds 1.1 µm min⁻¹. Among drops of 7.8 µm, $r/R=0.26$ and $E$ is only about 0.145. Collection adds 0.33 µm min⁻¹, just less than vapor. The size where the two rates are equal is the *crossover*. It lies at 24 µm in the first cloud and just above 30 µm in the second.

<details class="theory-proof">
<summary>Show full derivation · From swept volume to the crossover</summary>

<a id="theory-6.2.3-p8"></a>
The large drop has mass $m=\frac43\pi\rho_\text{w}R^3$. It clears a volume $K$ each second, and each cubic meter holds water $L$.

<a id="theory-6.2.3-eq4" tabindex="-1"></a>
[Equation 6.2.3.4](#theory-6.2.3-eq4) · Mass gained by sweeping

$$
\frac{dm}{dt}=4\pi\rho_\text{w}R^2\frac{dR}{dt}=KL .
$$

<a id="theory-6.2.3-p9"></a>
Insert Equation 6.2.3.2, divide by $4\pi\rho_\text{w}R^2$ and write $(R+r)^2/R^2=(1+r/R)^2$. This gives the second line of Equation 6.2.3.3. Set it equal to $Gs/R$.

<a id="theory-6.2.3-eq5" tabindex="-1"></a>
[Equation 6.2.3.5](#theory-6.2.3-eq5) · Condition at the crossover

$$
E\left(1+\frac rR\right)^2[\,v(R)-v(r)\,]\,R=\frac{4\rho_\text{w}Gs}{L} .
$$

<a id="theory-6.2.3-p10"></a>
For a rough check, let every drop in the path be hit, ignore $r$ and use the Stokes speed, $1.23\times10^8R^2$ in SI units. Then $R^3=4\times997\times9.47\times10^{-11}\times0.0020/(0.0010\times1.23\times10^8)$ and $R=18$ µm. Restoring the finite target size and the drag correction gives 17 and 16 µm. More supersaturation raises the crossover, and more water at fixed drop size lowers it.

</details>

<a id="theory-6.2.3-fig1"></a>
![Growth rate of a drop in micrometers per minute, from 0.01 to 20 on a logarithmic axis, against its radius from 10 to 60 micrometers. The dash-dot condensation curve falls from 1.1 at 10 micrometers to 0.19 at 60. Two solid curves for growth by collection rise steeply. The thick one, for a cloud of 100 drops per cubic centimeter, crosses condensation at 24 micrometers, marked by an open circle, and reaches 5.6 at 60. The thin one, for 500 per cubic centimeter, crosses at 30 micrometers, marked by an open square, and reaches 3.6 at 60. Two faint dashed curves show collection if every drop in the path were hit. They lie above the solid curve of the same cloud and cross condensation earlier, near 17 and 16 micrometers.](../../images/droplet-spectra-warm-rain/growth.svg)

[**Figure 6.2.3.1.**](#theory-6.2.3-fig1) Condensation slows as a drop grows, while collection speeds up. The curves cross at 24.3 µm radius in the cloud of 100 drops per cm³ and at 30.5 µm in the cloud of 500, marked 24 and 30. Both clouds hold 1 g of water per m³ of air at 0.20% supersaturation, and every collected drop has its cloud's mean-volume radius, 13.4 or 7.8 µm. If every drop in the path were hit (dashed), the crossings would fall to 17 and 16 µm. The bends in the solid curves come from straight-line interpolation in the efficiency table.

<details class="theory-proof">
<summary>Show the calculation · First block, fall speed, efficiency and the crossover</summary>

<a id="theory-6.2.3-p11"></a>
Particula supplies the swept volume but has no efficiency table for falling drops, so the block turns that option off and multiplies by ours. Fall speeds balance weight against drag, with a formula given for Reynolds numbers $\mathrm{Re}$ from 2 to 500 [[7]](#fs "Flagan & Seinfeld (1988) · p. 293, Eq. 5.9 · Sphere drag coefficient. We also use it below 2, where it approaches Stokes drag."). Here $v_\text{S}$ is the Stokes speed of a drop of radius $r$, and $\rho_\text{air}$ and $\mu$ are the density and viscosity of the air.

<a id="theory-6.2.3-eq6" tabindex="-1"></a>
[Equation 6.2.3.6](#theory-6.2.3-eq6) · Fall speed beyond Stokes drag

$$
v\left(1+0.15\,\mathrm{Re}^{0.687}\right)=v_\text{S},
\qquad
\mathrm{Re}=\frac{2\rho_\text{air}vr}{\mu} .
$$

```python
import numpy as np
from particula.dynamics.coagulation.sedimentation_kernel import (
    get_sedimentation_kernel_sp2016,
)

water_density = 997.0  # kg/m³
air_density = 1.10  # kg/m³, at 10 °C and 900 hPa
air_viscosity = 1.77e-5  # Pa s
gravity = 9.81  # m/s²
liquid_water = 1.0e-3  # kg per m³ of air
growth_coefficient = 9.47e-11  # m²/s
supersaturation = 0.002  # 0.20%

# Collection efficiency: rows are collector radii, columns are radius ratios
collector_radii = np.array([10, 20, 30, 40, 50, 100]) * 1e-6  # m
radius_ratios = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9])
efficiency_table = np.array(
    [
        [0.007, 0.014, 0.024, 0.027, 0.037, 0.037, 0.035],
        [0.009, 0.016, 0.032, 0.052, 0.082, 0.057, 0.040],
        [0.010, 0.060, 0.200, 0.400, 0.590, 0.490, 0.450],
        [0.070, 0.500, 0.680, 0.780, 0.780, 0.770, 0.790],
        [0.400, 0.700, 0.830, 0.880, 0.900, 0.890, 1.010],
        [0.790, 0.950, 0.950, 1.000, 1.000, 1.000, 1.040],
    ]
)


def get_fall_speed(radius):
    """Balance weight against drag that exceeds Stokes drag (m/s)."""
    stokes = 2 * (water_density - air_density) * gravity * radius**2
    stokes = stokes / (9 * air_viscosity)
    speed = stokes
    for _ in range(100):
        reynolds = 2 * air_density * speed * radius / air_viscosity
        speed = 0.5 * (speed + stokes / (1 + 0.15 * reynolds**0.687))
    return speed


def get_efficiency(radius):
    """Interpolate the table for every pair, holding its edge values."""
    larger = np.maximum.outer(radius, radius)
    ratio = np.minimum.outer(radius, radius) / larger
    by_ratio = [np.interp(ratio, radius_ratios, row) for row in efficiency_table]
    size = np.clip(larger, collector_radii[0], collector_radii[-1])
    row = np.clip(np.searchsorted(collector_radii, size) - 1, 0, 4)
    below, above = collector_radii[row], collector_radii[row + 1]
    weight = (size - below) / (above - below)
    return (1 - weight) * np.choose(row, by_ratio) + weight * np.choose(
        row + 1, by_ratio
    )


def get_kernel(radius, all_hit=False):
    """Volume of air swept per second for each pair (m³/s)."""
    swept = get_sedimentation_kernel_sp2016(
        radius, get_fall_speed(radius), calculate_collision_efficiency=False
    )
    return swept if all_hit else swept * get_efficiency(radius)


def get_mean_volume_radius(number, water=liquid_water):
    """Radius of the drop that holds the average volume (m)."""
    return (3 * water / (4 * np.pi * water_density * number)) ** (1 / 3)

print("drops/cm³  r_v µm  crossover µm  if all in path hit µm")
for number in (100e6, 500e6):  # per m³ of air
    drop = get_mean_volume_radius(number)
    collector = np.linspace(1.01 * drop, 60e-6, 2000)  # m
    condensation = growth_coefficient * supersaturation / collector  # m/s
    crossing = []
    for all_hit in (False, True):
        kernel = get_kernel(np.append(drop, collector), all_hit)
        collection = kernel[0, 1:] * liquid_water
        collection = collection / (4 * np.pi * water_density * collector**2)
        faster = collection > condensation
        first = collector[np.argmax(faster)] if faster.any() else np.nan
        crossing.append(first)  # nan if collection never leads here
    print(
        f"{number / 1e6:9.0f}  {drop * 1e6:6.1f}  {crossing[0] * 1e6:12.1f}"
        f"  {crossing[1] * 1e6:21.1f}"
    )
```

```text
drops/cm³  r_v µm  crossover µm  if all in path hit µm
      100    13.4          24.3                   17.2
      500     7.8          30.5                   15.5
```

<a id="theory-6.2.3-p16"></a>
For other processes Particula has an argument `alpha_collision_efficiency`. That one is [a sticking probability](../dynamics/coagulation-statistics.md#theory-5.2.6-p10), not our $E$.

</details>

<a id="theory-6.2.3-p13"></a>
Does the first cloud drizzle first because its crossover is lower? Not once each cloud sets its own supersaturation. We gave both clouds the same value, but [more drops use up vapor faster](kohler-activation.md#theory-6.1.3-p12). In a steady updraft of 1 m s⁻¹, [supply balances uptake](kohler-activation.md#theory-6.1.3-eq7) at 0.14% for 100 cm⁻³ and 0.047% for 500. The crossovers are then 23 and 22 µm, almost the same. To replace the steady updraft with a specified history of lift, compare the [marine roll and warm-rain column](../dynamics/kid-cloud-forcing.md#marine-roll-and-warm-rain-column).

<a id="theory-6.2.3-p14"></a>
What differs is how the drops lie around that zone. We keep 24 µm, just above both of these crossovers, as a common yardstick. In the first cloud 150,000 drops per cubic meter exceed it, about one in 650, and hold about 1% of the water. In the second fewer than one does. The table favors the first cloud too, because $E$ climbs steeply between 20 and 40 µm.

<a id="theory-6.2.3-p15"></a>
Do those few large drops make the drizzle, or does the rest of the spectrum matter too?

<a id="theory-6.2.4"></a>
## 6.2.4 Rain formation

<a id="theory-6.2.4-p1"></a>
Equation 6.2.3.3 cannot say, because it gives one average rate for one collector. In a real spectrum any two unequal drops can merge. Drops that meet partners early fall faster and meet the next one sooner, so we track the whole spectrum. Rain made this way, without ice, is called *warm rain*.

<a id="theory-6.2.4-p2"></a>
Let $n(m)$ be the number of drops per volume of air and per unit of drop mass $m$. As in [Section 5.2](../dynamics/coagulation-statistics.md#theory-5.2.1-p10), count pairs. Drops of mass $m$ appear when two smaller ones, $m'$ and $m-m'$, merge. They disappear when they merge with anything [[1]](#lm "Lohmann & Mahrt (2026) · §8.2.4, p. 265, Eq. 8.58 · Gain and loss in the stochastic collection equation."). The kernel is that of Equation 6.2.3.2, with each radius replaced by the mass it belongs to.

<a id="theory-6.2.4-eq1"></a>
[Equation 6.2.4.1](#theory-6.2.4-eq1) · Collection equation

$$
\begin{aligned}
\frac{\partial n(m)}{\partial t}={}&\frac12\int_0^m K(m-m',m')\,n(m-m')\,n(m')\,dm' \\[4pt]
&-n(m)\int_0^\infty K(m,m')\,n(m')\,dm' .
\end{aligned}
$$

<a id="theory-6.2.4-p3"></a>
The factor one half counts each pair once. Every merger removes one drop and keeps all the water. The equation gives expected numbers in a large volume of air.

<details class="theory-proof">
<summary>Show full derivation · What a merger conserves, and a rule for time</summary>

<a id="theory-6.2.4-p4"></a>
Give each drop a property $f(m)$ and add it up over the spectrum. A merger replaces $f(m)+f(m')$ by $f(m+m')$, which is [the rule for totals](../dynamics/coagulation-statistics.md#theory-5.2.4-eq1) of Section 5.2 written with integrals.

<a id="theory-6.2.4-eq2" tabindex="-1"></a>
[Equation 6.2.4.2](#theory-6.2.4-eq2) · Change of a total

$$
\begin{aligned}
\frac{d}{dt}\int_0^\infty\! f\,n\,dm
={}&\frac12\int_0^\infty\!\!\int_0^\infty\! K\,n(m)\,n(m') \\[4pt]
&\times[\,f(m+m')-f(m)-f(m')\,]\,dm\,dm' .
\end{aligned}
$$

<a id="theory-6.2.4-p5"></a>
For $f=m$ the bracket is zero and $L$ stays constant. For $f=1$ it is −1 and $N$ falls.

<a id="theory-6.2.4-p6"></a>
Now multiply the number of drops of every size by the same factor $a$. The left side of Equation 6.2.4.1 contains $n$ once and the right side twice. If $n(m,t)$ is a solution, so is the spectrum $\tilde n$ of the denser cloud.

<a id="theory-6.2.4-eq3" tabindex="-1"></a>
[Equation 6.2.4.3](#theory-6.2.4-eq3) · More drops of the same sizes

$$
\tilde n(m,t)=a\,n(m,at) .
$$

<a id="theory-6.2.4-p7"></a>
Every stage arrives $a$ times sooner. The kernel must stay the same, and nothing but collection may act.

</details>

<a id="theory-6.2.4-p8"></a>
Start both clouds with their gamma spectra of 25% relative width and let only collection act, in still air. No vapor grows the drops now, so the crossover plays no part in this clock. Stop when 10% of the water is in drops beyond 40 µm radius. That is our marker for drizzle, not a standard border. In a separate program the second cloud takes 5.8, 5.4, 5.2 or 4.5 times as long as the first with the marker at 30, 40, 50 or 100 µm.

| Calculated time to the marker | 100 cm⁻³ | 500 cm⁻³ |
| --- | ---: | ---: |
| Efficiency from the table | 13.1 min | 66.5 min |
| Every drop in the path hit | 6.1 min | 13.0 min |

<a id="theory-6.2.4-p9"></a>
The cloud with fewer drops arrives in a fifth of the time. If every drop in the path were hit, it would need about half the other's time, so the air that carries small drops aside widens the lead. Between the two clouds, 200, 300 and 400 drops per cm³ take 26, 39 and 52 min. With the same water and relative width, the time grows roughly in proportion to the number of drops.

<a id="theory-6.2.4-fig1"></a>
![Share of the cloud water in drops beyond 40 micrometers radius, from 0 to 100 percent, against time from 0 to 75 minutes. A horizontal line marks 10 percent. Solid curves use the efficiency table. The thick one, for 100 drops per cubic centimeter, reaches 10 percent at 13.1 minutes, marked by a filled circle, and 95 percent by 30 minutes. The thin one, for 500 per cubic centimeter, stays near zero for 45 minutes, reaches 10 percent at 66.5 minutes, marked by a filled square, and 27 percent at 75 minutes. Dashed curves assume that every drop in the path is hit. They reach 10 percent at 6.1 minutes for 100 per cubic centimeter, marked by an open circle, and at 13.0 minutes for 500, marked by an open square that lies on the filled circle.](../../images/droplet-spectra-warm-rain/rain.svg)

[**Figure 6.2.4.1.**](#theory-6.2.4-fig1) Share of the water beyond 40 µm radius, by collection alone, in two clouds with the same water and 25% relative width. The solid curves reach 10% after about 13 and 67 minutes. The dashed curves assume that every drop in the path is hit. The open square lies on the filled circle by coincidence.

<a id="theory-6.2.4-p10"></a>
The order is firmer than the minutes. Finer size steps, a fuller efficiency table and separate solvers give 12.9 to 13.1 min for the first cloud and 67 to 72 for the second. With two other sets of calculated efficiencies the pairs are 15 and 51 min, and 15 and 105. None of these is a forecast, because condensation, breakup, falling rain and turbulence are left out. Turbulence alone would bring drops together more often [[1]](#lm "Lohmann & Mahrt (2026) · §8.2.5, p. 268 · Turbulence raises the collision kernel by up to a factor of five."). The [cloud droplet comparison table](../dynamics/cloud-droplet-coagulation/index.md) separates the contributions of relative speed and clustering to encounters.

### Are the largest drops the cause?

<a id="theory-6.2.4-p27"></a>
We tagged every drop in the first cloud that starts beyond 24 µm, and every drop made from one. At the marker the tagged drops hold about 70% of the water beyond 40 µm. Yet the cloud does not need them. Take them out at the start, and with them 1% of the water, and it still arrives after about 16 min, because the drops just below the line take over.

<a id="theory-6.2.4-p29"></a>
Now give those same large drops to the second cloud, and remove 1% of its own drops at every size to keep its water at 1.0 g m⁻³. Its time falls from 67 to 24 min, still not 13. The other drops of the first cloud are larger too, and easier to collect.

### Can the cloud with more drops win?

<a id="theory-6.2.4-p11"></a>
Spread counts as well as size. At relative widths of 10, 15, 25, 35 and 40% the first cloud takes 32, 24, 13, 8 and 6 min. So keep the water and numbers, but make the first spectrum narrow, 10%, and the second broad, 40%. Is the larger tail enough to win?

| Starting spectrum | Drops beyond 24 µm (per m³) | Time to the marker |
| --- | ---: | ---: |
| 100 cm⁻³, width 10% | fewer than 1 | 32 min |
| 500 cm⁻³, width 40% | 10,000 | 28 min |
| 500 cm⁻³, width 35% | 1,500 | 36 min |

<a id="theory-6.2.4-p28"></a>
At 40% the order reverses, narrowly. Two other sets of calculated efficiencies give the same order, but if every drop in the path were hit the two would tie. At 35% the second cloud still has far more drops past the line, and it loses. When the widths differ, calculate with the whole spectrum before naming a winner.

### How do number and water set the time?

<a id="theory-6.2.4-p12"></a>
Multiply the number of drops at every size by the same factor $a$, and every stage arrives $a$ times sooner, because each drop meets $a$ times as many partners per second. With $a=2$, $N$ and $L$ both double and the time halves. Doubling $N$ alone took the time from 13 to 26 min. So doubling $L$ alone must cut it to about a quarter, and a run gives 3.2 min. The time therefore grows in proportion to $N$ and falls with the square of $L$.

<a id="theory-6.2.4-eq4"></a>
[Equation 6.2.4.4](#theory-6.2.4-eq4) · Time to the marker at 25% relative width

$$
t\approx 13\ \text{min}\;\frac{N/(100\ \text{cm}^{-3})}{\left[L/(1\ \text{g m}^{-3})\right]^2} .
$$

<a id="theory-6.2.4-p30"></a>
We compared it with 25 runs from 50 to 800 cm⁻³ and 0.5 to 2.0 g m⁻³. It came within 9% in all but the fastest, which took 1.4 min and was predicted 15% too long. It holds only for this shape, width and efficiency table.

### How does mixing change the time?

<a id="theory-6.2.4-p13"></a>
Return to the mixed cloud of Section 6.2.2, which kept 56% of its water. Suppose first that some drops vanish, equally often at every size, and the rest keep their size. Then $a=0.56$ and the time is $13.1/0.56=23$ min. Suppose instead that every drop loses the same $r^2$, here (6.4 µm)². The drops get smaller, but their relative width grows from 25% to 34%, and the time is 25 min. Equation 6.2.4.4, which holds the width at 25%, would give 33. The two kinds of mixing delay drizzle almost equally here, so the delay would not reveal which occurred. More dry air separates them. At $\chi=0.65$, with 23% of the water left, the times are about 56 min if some drops vanish and 68 min if all lose the same $r^2$.

### Do measured clouds agree?

<a id="theory-6.2.4-p18"></a>
Return to flight RF12, where drops were counted by size at several heights [[3]](#gerber "Gerber et al. (2008) · pp. 98–99, Fig. 14 · Average droplet spectra near the center of seven clouds at each level, from 1 s samples. Values digitized by us, with errors of about 5–15%."). We digitized the spectra, with errors of about 5 to 15% before sampling error. Our calculation starts from the one at 920 m, sampled near the cloud centers, which holds 0.80 g m⁻³, more than the average in Section 6.2.2. At the mean updraft of 1.90 m s⁻¹ [[3]](#gerber "Gerber et al. (2008) · p. 91, Table 2, level 4 · Mean vertical velocity in the seven clouds."), air would climb to 1080 m in 84 s. The third block of code below holds the counts and the run.

| Drops per liter of air | 20.2–21.7 µm | Beyond 46 µm |
| --- | ---: | ---: |
| Measured at 920 m, the start | 123 | 1.65 |
| Calculated after 84 s, efficiency table | 128 | 2.1 |
| Calculated after 84 s, every drop in the path hit | 337 | 3.7 |
| Measured at 1080 m | 30 | 3.3 |

<a id="theory-6.2.4-p19"></a>
This flight cannot rank the efficiencies, because the two bands disagree. Near 20 µm the efficiency table comes closer to the upper measurement, and beyond 46 µm the calculation with every drop hit does. The two heights also sampled different clouds, and the authors describe the upper ones as dissipating [[3]](#gerber "Gerber et al. (2008) · p. 91, Table 2, and p. 93 · Mean downward motion at level 5, and dissipating clouds."). We also left out mixing, growth and evaporation on the way up.

<a id="theory-6.2.4-p20"></a>
A decisive test would follow one cloud in time, measure its dilution and count the drops near 20 µm, where the two calculations differ by a factor of 2.6.

<a id="theory-6.2.4-p21"></a>
Over and near the Amazon, aircraft first met warm rain 1660 m above cloud base where the base held about 276 drops per cm³, at 3000 m with 566 and at 3800 m with 666. Five flights with 920 or more found none [[8]](#braga "Braga et al. (2017) · p. 14439, Table 3 · Estimated droplet number at cloud base and depth of the first warm rain, for eight flights."). More drops went with a deeper start, the direction we calculated, but three depths do not test our minutes. The drop numbers are estimates, and the lowest came from a flight over the ocean, where giant sea-salt particles may have helped [[8]](#braga "Braga et al. (2017) · pp. 14439–14440 and 14448 · Flight AC19 over the Atlantic, and the possible role of giant sea-spray particles.").

### Try another cloud

<a id="theory-6.2.4-p26"></a>
Three short blocks of code run in a few seconds. The first is under “Show the calculation” just above [this paragraph of Section 6.2.3](#theory-6.2.3-p13), and the other two are below. Paste them in order into one file, or one notebook cell each. For 150 drops per cm³ sharing 0.70 g m⁻³, Equation 6.2.4.4 predicts 40 min. Add `print(get_minutes(get_spectrum(150e6, width=0.25, water=0.7e-3)))`, with the number per m³ and the water in kg per m³. The answer is 39.9 min.

<details class="theory-proof">
<summary>Show the calculation · Second block, sort the drops, merge the pairs, change the start</summary>

<a id="theory-6.2.4-p14"></a>
Sort drops into classes whose masses rise by a factor $2^{1/8}$. A merged drop usually falls between two classes. Split it between them so that number and mass are both exact.

<a id="theory-6.2.4-p15"></a>
The starting spectrum per unit radius, $n_r$, is a gamma distribution around the mean radius $\bar r$. A pure number $k$ sets its shape. The relative width is $1/\sqrt k$, so 25% means $k=16$.

<a id="theory-6.2.4-eq5" tabindex="-1"></a>
[Equation 6.2.4.5](#theory-6.2.4-eq5) · Starting spectrum

$$
\begin{aligned}
n_r&\propto r^{k-1}e^{-kr/\bar r}, \\[4pt]
r_\text{v}^3&=\bar r^3\left(1+\frac1k\right)\left(1+\frac2k\right) .
\end{aligned}
$$

<a id="theory-6.2.4-p16"></a>
Classes of equal mass ratio are wider at larger radius in proportion to $r$, so the count per class varies as $r^k e^{-kr/\bar r}$. In the mixed cases the shares 0.563 and 0.232 come from the nonlinear calculation. The function `get_shrunken` takes equal $r^2$ from every drop, and a drop that has none left is gone. It raises that loss until the water that is left matches the amount you ask for.

```python
def get_classes(per_doubling):
    """Size classes from 1 µm radius up, evenly spaced in log mass."""
    steps = np.arange(27 * per_doubling + 1) / per_doubling
    mass = 4 / 3 * np.pi * water_density * (1e-6) ** 3 * 2**steps  # kg
    return mass, (3 * mass / (4 * np.pi * water_density)) ** (1 / 3)  # and m


mass, radius = get_classes(per_doubling=8)


def get_spectrum(number, width=0.25, water=liquid_water):
    """Drops per m³ in each class, gamma in radius (width = std / mean)."""
    shape = 1 / width**2
    mean = get_mean_volume_radius(number, water)
    mean = mean / ((1 + width**2) * (1 + 2 * width**2)) ** (1 / 3)
    log_count = shape * (np.log(radius / mean) - radius / mean)
    count = np.exp(log_count - log_count.max())
    return count * water / (count @ mass)


def put_in_classes(count, drop_mass):
    """Split drops between neighboring classes, keeping number and water."""
    upper = np.clip(np.searchsorted(mass, drop_mass), 1, None)
    share = (drop_mass - mass[upper - 1]) / (mass[upper] - mass[upper - 1])
    lower_part = np.bincount(upper - 1, count * (1 - share), mass.size)
    return lower_part + np.bincount(upper, count * share, mass.size)


def get_shrunken(count, water):
    """Take equal r² from every drop until `water` (kg/m³) is left."""
    low, high = 0.0, radius[-1] ** 2
    for _ in range(80):  # halve the interval that holds the loss of r²
        loss = (low + high) / 2
        left = mass * np.clip(1 - loss / radius**2, 0, None) ** 1.5
        low, high = (loss, high) if count @ left > water else (low, loss)
    alive = left > mass[0]
    return put_in_classes(count[alive], left[alive]), loss


def get_collection(all_hit=False):
    """Return a function for the change of a spectrum per second."""
    kernel = get_kernel(radius, all_hit)
    one, two = np.triu_indices(mass.size)  # every pair of classes once
    merged = mass[one] + mass[two]
    inside = merged <= mass[-1]
    one, two, merged = one[inside], two[inside], merged[inside]
    upper = np.searchsorted(mass, merged)
    share = (merged - mass[upper - 1]) / (mass[upper] - mass[upper - 1])
    pair_rate = kernel[one, two] * np.where(one == two, 0.5, 1.0)

    def get_change(count):
        """Remove two drops and add one, keeping number and water exact."""
        events = pair_rate * count[one] * count[two]
        change = np.bincount(upper - 1, events * (1 - share), mass.size)
        change += np.bincount(upper, events * share, mass.size)
        change -= np.bincount(one, events, mass.size)
        return change - np.bincount(two, events, mass.size)

    return get_change


def get_minutes(count, all_hit=False):
    """Time until 10% of the water is in drops beyond 40 µm radius."""
    water, get_change = count @ mass, get_collection(all_hit)
    large, time = radius > 40e-6, 0.0
    fraction = count[large] @ mass[large] / water
    if fraction >= 0.10:
        return 0.0  # the starting spectrum is already past the marker
    while fraction < 0.10:
        change = get_change(count)
        losing = (change < 0) & (count * mass > 1e-9 * water)
        step = min(20.0, 0.2 * np.min(-count[losing] / change[losing]))  # s
        later = get_change(count + step * change)
        count = count + 0.5 * step * (change + later)
        earlier, fraction = fraction, count[large] @ mass[large] / water
        time += step
    time -= step * (fraction - 0.10) / (fraction - earlier)
    assert abs(count @ mass / water - 1) < 1e-9  # no water lost
    return time / 60


print("case                               100 per cm³  500 per cm³")
for name, narrow, broad, all_hit in [
    ("efficiency table, widths 25%", 0.25, 0.25, False),
    ("every drop in the path hit", 0.25, 0.25, True),
    ("widths 10% and 40%", 0.10, 0.40, False),
]:
    few = get_minutes(get_spectrum(100e6, narrow), all_hit)
    many = get_minutes(get_spectrum(500e6, broad), all_hit)
    print(f"{name:32s}  {few:7.1f} min  {many:7.1f} min")

few, many = get_spectrum(100e6), get_spectrum(500e6)
tail = np.where(radius > 24e-6, few, 0.0)  # the first cloud's largest drops
shared = many * (1 - tail @ mass / liquid_water) + tail  # still 1 g per m³
print(f"first cloud without its tail: {get_minutes(few - tail):.1f} min")
print(f"second cloud given that tail: {get_minutes(shared):.1f} min")
for cloud_share, kept in [(0.80, 0.563), (0.65, 0.232)]:
    shrunk, loss = get_shrunken(cloud_share * few, kept * liquid_water)
    print(f"{1 - cloud_share:.0%} outside air, {kept:.1%} of the water kept")
    print(f"  some drops vanish: {get_minutes(kept * few):.1f} min")
    print(f"  equal loss of r²:  {get_minutes(shrunk):.1f} min,", end=" ")
    print(f"{shrunk.sum() / 1e6:.0f} per cm³ left,", end=" ")
    print(f"none that began below {loss**0.5 * 1e6:.1f} µm")
```

```text
case                               100 per cm³  500 per cm³
efficiency table, widths 25%         13.1 min     66.5 min
every drop in the path hit            6.1 min     13.0 min
widths 10% and 40%                   32.4 min     28.0 min
first cloud without its tail: 15.5 min
second cloud given that tail: 24.0 min
20% outside air, 56.3% of the water kept
  some drops vanish: 23.2 min
  equal loss of r²:  25.3 min, 79 per cm³ left, none that began below 6.4 µm
35% outside air, 23.2% of the water kept
  some drops vanish: 56.2 min
  equal loss of r²:  67.5 min, 50 per cm³ left, none that began below 10.2 µm
```

<a id="theory-6.2.4-p17"></a>
Pairs whose combined mass exceeds the largest class are omitted. Counts past 24 µm in the text come from the smooth spectra. The first size class past that line lies at 24.7 µm, so summing classes gives about a fifth to a quarter fewer. In the next table, *page* marks rows that the first two blocks reproduce with other arguments, and *other* marks programs not printed here. For the equal-loss row at 500 cm⁻³, use `get_minutes(get_shrunken(0.80 * many, water=0.563e-3)[0])`. For the fixed width, pass `get_spectrum(400e6, water=0.563e-3)` to `get_minutes`.

| Change to the calculation | 100 cm⁻³ (min) | 500 cm⁻³ (min) | Run by |
| --- | ---: | ---: | --- |
| None, as printed | 13.1 | 66.5 | page |
| Relative width 15% in both clouds | 24 | 122 | page |
| Relative width 40% in both clouds | 6 | 28 | page |
| Mixed, some drops vanish | 23 | 118 | page |
| Mixed, equal loss of $r^2$, drops below 6.4 or 3.7 µm gone | 25 | 129 | page |
| Mixed, number 80 or 400 cm⁻³, width kept at 25% | 33 | 176 | page |
| Twice as many size classes, 16 per mass doubling | 13.1 | 67.1 | other |
| The same 16 classes, full table of 15 radii by 21 ratios | 13.1 | 71.5 | other |
| Separate solver, other fall speeds, full table | 12.9 | 69.4 | other |
| Random simulation that merges sampled drops in pairs | 12.9 | 70.2 | other |
| Separate solver, Long's efficiency formula | 14.9 | 51 | other |
| Separate solver, Davis's values for small collectors | 15.3 | 105 | other |

<a id="theory-6.2.4-p31"></a>
Long's formula sets $E=4.5\times10^{-4}R^2(1-3/r)$, with radii in µm, and $E=1$ above 50 µm. We took it from the program that supplied our table and kept $E$ from falling below 0.001. The Davis values come from a second program [[5]](#bott "Bott, coad1d.f · block labeled “long kernel” · Long's formula. libcloudph++, hall_davis_no_waals_efficiencies.hpp · Hall's table with values of Davis for small collectors."). The tagging in the text follows two rules. A merged drop is tagged if either parent was, and the share is tagged water beyond 40 µm divided by all water beyond 40 µm. It is 68% with these classes and 71% with 16 per doubling.

</details>

<details class="theory-proof">
<summary>Show the calculation · Third block, 84 seconds on from the counted drops</summary>

<a id="theory-6.2.4-p32"></a>
The block puts the counts from flight RF12 into size classes and steps them forward by $\Delta t=1$ s at a time. Let $\dot n_1$ be the rate of change that Equation 6.2.4.1 gives for the present spectrum, and $\dot n_2$ the rate for the estimated next one, $n+\Delta t\,\dot n_1$. Each step uses their average.

<a id="theory-6.2.4-eq6" tabindex="-1"></a>
[Equation 6.2.4.6](#theory-6.2.4-eq6) · One step in time

$$
n(t+\Delta t)=n(t)+\frac{\Delta t}{2}\left(\dot n_1+\dot n_2\right) .
$$

<a id="theory-6.2.4-p33"></a>
Beyond 25 µm the counts fill only a few wide bins, and 8 classes per doubling smear them. We therefore use 16. With 32 the table run gives 129 and 2.0 drops per liter, and the other 348 and 3.7.

```python
# Drops counted near 920 m on flight RF12, read from the published figure
flight_radius = 1e-6 * np.array([  # m
    1.94, 2.71, 3.5, 4.27, 5.05, 5.82, 6.6, 7.38, 8.14, 8.92, 9.71, 10.48,
    11.26, 12.03, 12.79, 13.59, 14.38, 15.14, 15.94, 16.72, 17.45, 18.27,
    19.05, 19.85, 20.59, 21.35, 22.12, 22.94, 27.31, 39.92, 52.46, 64.91,
    77.52, 90.08, 102.7, 115.02, 140.21, 178.06, 215.57,
])
flight_count = 1e6 * np.array([  # per m³ in each bin
    1.68, 1.27, 0.858, 3.33, 6.66, 7.19, 8.52, 10.2, 11.7, 12.9, 13.2,
    12.7, 11.5, 9.71, 9.34, 6.66, 5.28, 4.49, 3.33, 1.97, 1.19, 0.645,
    0.292, 0.114, 0.0708, 0.052, 0.00636, 0.0191, 0.0343, 0.0101, 0.00102,
    0.00022, 0.000183, 5.41e-05, 5.83e-05, 2.94e-05, 2.94e-05, 2.73e-05,
    2.61e-05,
])
mass, radius = get_classes(per_doubling=16)  # these sparse bins need more
flight_mass = 4 / 3 * np.pi * water_density * flight_radius**3
start = put_in_classes(flight_count, flight_mass)


def show(name, count):
    """Print the drops per liter in the two bands."""
    small = (radius > 20.2e-6) & (radius < 21.73e-6)
    bands = count[small].sum() / 1e3, count[radius > 46e-6].sum() / 1e3
    print(f"{name:31s} {bands[0]:12.0f}  {bands[1]:12.2f}")


print("drops per liter                 20.2-21.7 µm  beyond 46 µm")
show("start, 920 m", start)
for name, all_hit in [("efficiency table", False), ("every drop hit", True)]:
    get_change, count = get_collection(all_hit), start
    for _ in range(84):  # steps of 1 s
        change = get_change(count)
        count = count + 0.5 * (change + get_change(count + change))
    show(f"after 84 s, {name}", count)
mass, radius = get_classes(per_doubling=8)  # back to the classes used above
```

```text
drops per liter                 20.2-21.7 µm  beyond 46 µm
start, 920 m                             123          1.65
after 84 s, efficiency table             128          2.08
after 84 s, every drop hit               337          3.71
```

</details>

### Back to the two clouds

<a id="theory-6.2.4-p22"></a>
Which cloud makes drizzle first? For our gamma spectra of equal relative width it is the one with 100 drops per cm³. By collection alone it reaches the marker in about 13 min, against 67. Make its drops nearly uniform and the other cloud's very uneven, and the order can reverse.

> In our calculations, larger drops and a wider spread of sizes each bring drizzle sooner from the same water. Water content, drop number or the largest drops alone cannot settle the order.

<a id="theory-6.2.4-p24"></a>
All our drops were liquid. What happens to the vapor they share when ice crystals form beside them? [Section 6.3](mixed-phase-clouds.md#theory-6.3), on mixed-phase clouds, takes up that question.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="lm"></a>
[1] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds: From the Microscale to Climate*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §1.4, p. 33, Fig. 1.22, §6.4.1, p. 190, Eq. 6.19, §8.1.3–8.1.4, pp. 249–250, Eqs. 8.29 and 8.31 and Fig. 8.4, §8.2.1, pp. 256–257, Eq. 8.35 and Fig. 8.8, §8.2.3, p. 262, Eq. 8.49, §8.2.4, p. 265, Eq. 8.58, and §8.2.5, p. 268. The histograms are adapted there from Squires (1958), which we did not read. Return to [growth by vapor](#theory-6.2.1-p1), [narrowing](#theory-6.2.1-p5), [the measured widths](#theory-6.2.1-p6), [the efficiencies](#theory-6.2.3-p2), [the kernel](#theory-6.2.3-p3), [the collection equation](#theory-6.2.4-p2) or [turbulence](#theory-6.2.4-p10).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §17.2.3, p. 722, Eq. 17.40, and §24.8.4, p. 997. Return to [the two losses of liquid](#theory-6.2.2-p2) or [the two limits](#theory-6.2.2-p4).

<a id="gerber"></a>
[3] Hermann E. Gerber, Glendon M. Frick, Jorgen B. Jensen and James G. Hudson (2008). “Entrainment, Mixing, and Microphysics in Trade-Wind Cumulus.” *Journal of the Meteorological Society of Japan* 86A, 87–106. [doi:10.2151/jmsj.86A.87](https://doi.org/10.2151/jmsj.86A.87). p. 88, Tables 2 and 3, p. 91, pp. 93 and 102, and Fig. 14, pp. 98–99. The paper uses radii. Return to [the flight averages](#theory-6.2.2-p9), [the added drops](#theory-6.2.2-p10), [the spectra](#theory-6.2.4-p18) or [the upper level](#theory-6.2.4-p19).

<a id="wh"></a>
[4] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 225–226, Eq. 6.25 and Fig. 6.20. Return to [the efficiency notation](#theory-6.2.3-p2).

<a id="bott"></a>
[5] Andreas Bott. `coad1d.f`, a program for the collection equation, in the repository [phaustin/bott_coalescence](https://github.com/phaustin/bott_coalescence), commit be5e58ce. Data block “collision efficiencies of hall kernel”. It attributes the values to Hall's kernel. The original, W. D. Hall (1980), *Journal of the Atmospheric Sciences* 37, 2486, was not available to us. The copy in `hall_efficiencies.hpp` of [igfuw/libcloudphxx](https://github.com/igfuw/libcloudphxx), commit 10e6418d, mostly agrees within 10%. For the smallest partners of collectors up to 30 µm it is lower, by a third at R = 30 µm and r/R = 0.2, and nearly zero at r/R = 0.1 for 10 and 20 µm. The Davis values are in `hall_davis_no_waals_efficiencies.hpp` there. Return to [the efficiency table](#theory-6.2.3-p4) or [the other efficiencies](#theory-6.2.4-p31).

<a id="ochs"></a>
[6] Harry T. Ochs III and Kenneth V. Beard (1982). “Drop rebound in clouds and precipitation.” In *Proceedings of the Second International Colloquium on Drops and Bubbles*, Jet Propulsion Laboratory. [NASA NTRS 19820015577](https://ntrs.nasa.gov/citations/19820015577). pp. 249–250, Fig. 3. [Return to the measured efficiencies](#theory-6.2.3-p5).

<a id="fs"></a>
[7] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice-Hall. ISBN 0133325377. [Caltech record](https://authors.library.caltech.edu/records/ct9b4-4jj24). p. 293, Eq. 5.9. [Return to the drag formula](#theory-6.2.3-p11).

<a id="braga"></a>
[8] Ramon Campos Braga, Daniel Rosenfeld, Ralf Weigel and others (2017). “Further evidence for CCN aerosol concentrations determining the height of warm rain and ice initiation in convective clouds over the Amazon basin.” *Atmospheric Chemistry and Physics* 17, 14433–14456. [doi:10.5194/acp-17-14433-2017](https://doi.org/10.5194/acp-17-14433-2017). Table 3, pp. 14439–14440, and pp. 14448–14449. [Return to the depth of the first warm rain](#theory-6.2.4-p21).
