---
theorySection: true
theorySymbols:
  M: local-column-tracer@theory-6.4.1-p1
  t: local-time@theory-6.4.1-p1
  z: local-fall-distance@theory-6.4.2-p23
  D: local-raindrop-diameter@theory-6.4.2-p4
  P: local-rain-depth@theory-6.4.2-p9
  π: local-circle-constant@theory-6.4.2-p9
  v: local-fall-speed@theory-6.4.2-p20
  ρ: local-density@theory-6.4.2-p20
  f: local-ventilation-factor@theory-6.4.2-p20
  T: local-temperature@theory-6.4.2-p20
  N: local-raindrop-count@theory-6.4.3-p25
  K: local-thermal-conductivity@theory-6.4.2-p20
  λ: local-latent-heat@theory-6.4.2-p20
  X: local-ventilation-number@theory-6.4.2-p21
  μ: local-viscosity@theory-6.4.2-p21
  s: local-landed-share@theory-6.4.2-p23
  d: local-particle-diameter@theory-6.4.3-p1
  E: local-collection-efficiency@theory-6.4.3-p1
  S: local-impaction-threshold@theory-6.4.3-p21
  τ: local-relaxation-time@theory-6.4.3-p21
  C: local-slip-correction@theory-6.4.3-p21
  ℓ: local-mean-free-path@theory-6.4.3-p21
  g: local-gravitational-acceleration@theory-6.4.3-p21
  k: local-boltzmann-constant@theory-6.4.3-p21
  x: local-dissolved-to-gas-ratio@theory-6.4.4-p20
  H: local-henry-constant@theory-6.4.4-p20
  R: local-gas-constant@theory-6.4.4-p20
  L: local-liquid-water-content@theory-6.4.4-p20
description: Close a column budget to find when rain cleans the air, predict whether a falling drop lands with its particles, and keep particle number apart from particle mass.
---

# 6.4 Cloud processing, scavenging and wet deposition

<a id="theory-6.4"></a>
<a id="theory-6.4-fig1"></a>
![One cloud stretches across the top. The same raindrop, holding five dark specks, leaves each half of it. On the left the air below the cloud is humid. The drop shrinks a little as it falls and reaches the ground with all five specks inside. On the right the air is dry. The drop shrinks faster and vanishes above the ground. One larger particle, the five specks joined, stays in the air. The example is a drop of 0.5 millimeters diameter falling 1 kilometer at 90 or 70 percent relative humidity. Speck sizes and heights are schematic.](../../images/cloud-processing-wet-deposition/toc.svg)

<a id="theory-6.4-p1"></a>
Two clouds take up the same particles and let the same rain fall. Under one, all the salt that the rain carried lands. Under the other, none does. What differs is the relative humidity (RH) below the cloud, the vapor in the air as a share of what saturated air would hold. A falling drop loses water all the way down, but a salt such as sulfate cannot evaporate, so it stays in the drop until the drop is gone. We follow raindrops 0.5 mm in diameter through a fall of 1 km. At 90% we calculate that they land with about 40% of their water and all of their salt. At 70% they vanish on the way. All of the salt stays in the air, lower down and in far fewer, larger particles.

<a id="theory-6.4-p3"></a>
These numbers are calculated. One drying hill cloud has shown the step behind them. It lost more than half of its water, while the salt its drops held in each cubic meter of air stayed nearly constant. We found no such measurement in rain, so for rain the result is a prediction.

<a id="theory-6.4-p4"></a>
[Section 6.3](mixed-phase-clouds.md#theory-6.3.4-p17) asked when falling water cleans the air and when it only moves material lower. Taking particles into drops is called *scavenging*. Bringing them to the ground in rain or snow is *wet deposition*. When we say that rain cleans the air, we mean that it takes mass out of the air in this way, counted from the ground to above the cloud. Moving salt lower does not count. Particles can also settle or stick to surfaces without rain, as we saw in [Section 6.5](dry-deposition.md#theory-6.5).

## Knowledge graph

<a id="theory-6.4-fig2"></a>
<img src="../../images/cloud-processing-wet-deposition/graph.svg" width="360" alt="Concept map with one central claim: only landing drops clean the air. The example is a raindrop 0.5 millimeters wide that falls 1 kilometer. At 90 percent relative humidity it lands with about 40 percent of its water and all of its salt, drawn as specks. At 70 percent it vanishes on the way. No water and no salt reach the ground, and one larger particle stays in the air. Four groups surround the center. Will it land? A bigger start helps. Drier air and a longer fall hurt. What gets in? In cloud, drops form on specks. Below the cloud, rain catches few fine particles. Cloud drops also host chemistry that turns gas into particle mass, and a line marked adds mass runs from there to the count. What stays when the water goes? Salts such as sulfate stay. Acids such as acetic leave. That sets what a dried drop leaves and limits what chemistry adds. What do we count? A level balance holds 15,625 tiny specks, shown as a field of dots with a marked, enlarged view, against one particle 25 times as wide. A raindrop holding those specks dries to about one particle of the same mass. A drop that lands removes the mass, while a drop that vanishes returns the mass in few particles. The closing lines read: water leaves all the way down, salt waits until the drop is gone. The dots on the balance are drawn to scale with the one particle. Other drop and speck sizes are schematic.">

<a id="theory-6.4-p2"></a>
Start at the top. The size of a drop, the humidity and the length of the fall decide whether it lands. Uptake in cloud, capture below it and chemistry decide what it carries. Each speck is the salt of one particle. In the center, a drop that lands takes its salt out of the air, and one that vanishes gives it back. At lower right is the salt of 15,625 cloud drops 20 µm wide, enough to make one raindrop of 0.5 mm by merging. It weighs the same after that raindrop has dried. The count collapses while the mass stays. At lower left, what evaporates with the water decides how much a dried drop leaves. The long line on the right skips the center, because chemistry in cloud drops can make new sulfate before any rain falls. To say whether the air got cleaner, we need a balance that tells these changes apart.

<a id="theory-6.4.1"></a>
## 6.4.1 In-cloud uptake and aqueous transformations

<a id="theory-6.4.1-p1"></a>
Picture a column of air above one square meter of ground, reaching past the cloud top. Let $M$ be the mass in it, in mg m⁻², of a *tracer*, a substance we can follow. Ours is *involatile*, meaning that it cannot evaporate. Sodium and sulfate come close. Count all of it, in particles, in cloud drops and in falling rain. Then $M$ changes with time $t$ only when something enters, leaves or is made.

<a id="theory-6.4.1-eq1"></a>
[Equation 6.4.1.1](#theory-6.4.1-eq1) · Everything that can change the column

$$
\begin{aligned}
\frac{dM}{dt}={}&\text{emission}+\text{net chemical production}+\text{net inflow}\\
&-\text{wet deposition}-\text{dry deposition}.
\end{aligned}
$$

<a id="theory-6.4.1-p2"></a>
Drops forming on particles do not appear here. That *uptake* moves tracer from particles to cloud drops. *Capture* by falling rain and *return* by evaporation also move it from one store to another. One store loses what the next gains, so each transfer [cancels in the sum](../thermodynamics/elemental-budgets.md#theory-1.3.3-p3). Uptake and capture together are scavenging, and scavenging alone removes nothing. Wet deposition is what crosses the ground in rain or snow. Uptake counts as removal only when the water it entered reaches the ground [[1]](#lm "Lohmann & Mahrt (2026) · p. 194 · Uptake by activation counts as removal only when the drop or crystal finally reaches the ground as precipitation."). Rain that evaporates first makes new particles [[2]](#sp "Seinfeld & Pandis (2016) · p. 856, and p. 857, Fig. 20.1 · Raindrops that evaporate produce new aerosols. Only the arrows from rain and from intercepted cloud water to the surface are wet deposition."). If a cloud drop evaporates after reactions in the water, it can leave a larger, more soluble particle than the one it formed on [[3]](#wh "Wallace & Hobbs (2006) · pp. 260–262 · Cloud processing can change the particles left after evaporation."). Snow obeys the same budget, but we calculate only rain.

### Why keep the inflow?

<a id="theory-6.4.1-p3"></a>
Because a storm is not a closed box. One storm in Beijing dropped 5.2 mm of rain that held 48.7 mg of sulfate per liter, which makes 253 mg m⁻². The air at the ground held 8.3 µg m⁻³ of sulfate at first and later 2.2 [[4]](#xu "Xu et al. (2019) · pp. 15571 and 15573 · Mean sulfate in rain, rain depth and sulfate in air on 20–21 November 2016. The deposit and the depth are our arithmetic."). How deep a layer of the dirtier air would hold that much?

<a id="theory-6.4.1-eq2"></a>
[Equation 6.4.1.2](#theory-6.4.1-eq2) · Air needed to supply the deposit

$$
\frac{253\ \text{mg m}^{-2}}{0.0083\ \text{mg m}^{-3}}\approx30\ \text{km}.
$$

<a id="theory-6.4.1-p4"></a>
That is deeper than the whole troposphere. So air flowed through, or dirtier air aloft or new sulfate fed the drops.

### How much gets into the drops?

<a id="theory-6.4.1-p7"></a>
Most of the mass, but often few of the particles. The larger particles [form drops first](kohler-activation.md#theory-6.1.4-p13), and they hold most of the mass. Predicted shares of sulfate mass in cloud drops run from 0.5 to 1. Measurements run from 0.5 ± 0.2 to nearly all. By number the share is a few percent or less in most polluted clouds [[2]](#sp "Seinfeld & Pandis (2016) · pp. 736–737, Eqs. 17.75–17.76 · Mass and number shares taken into cloud drops, predicted and measured. The number share is stated as an expectation."). In Section 6.4.2 we take 0.8 by mass, an assumption.

### Can a cloud add particle mass?

<a id="theory-6.4.1-p8"></a>
Yes. The gas SO₂ dissolves and becomes sulfate, which stays when the drops dry. The cloud in [Section 2.5](../chemistry/aqueous-chemistry.md#theory-2.5.3-p12) turned 0.76 ppb of its 2.0 ppb of SO₂ into sulfate in 30 min. At its 298 K and 1 atm, air holds 40.9 mol m⁻³, and a mole of sulfate weighs 96 g.

<a id="theory-6.4.1-eq3"></a>
[Equation 6.4.1.3](#theory-6.4.1-eq3) · Sulfate made in one cloud

$$
0.76\times10^{-9}\times40.9\ \text{mol m}^{-3}\times96\ \text{g mol}^{-1}=3.0\ \text{µg m}^{-3}.
$$

<a id="theory-6.4.1-p9"></a>
The sulfur atoms were in the gas all along. Chemical production therefore belongs in the budget of sulfate and not in that of sulfur.

<a id="theory-6.4.1-p10"></a>
Now let it rain. Section 2.5 sent a plume through that cloud and assumed that [nothing rained out](../chemistry/aqueous-chemistry.md#theory-2.5.4-p32). Suppose instead that after 30 min half of the cloud water becomes raindrops that all land, while the other half dries aloft. Let every liter carry the same sulfate. In both cases clear air later turns a third of the remaining SO₂ into sulfate.

| Share of the plume's sulfur | No rain | Half rains out |
| --- | ---: | ---: |
| Made into sulfate in the cloud, 0.76 ppb out of 2.0 ppb | 0.38 | 0.38 |
| Lands in the rain | 0 | 0.19 |
| Made into sulfate later, a third of 0.62 | 0.21 | 0.21 |
| **Sulfate in the air at the end** | **0.59** | **0.40** |

The rain took the missing 0.19. The cloud still added sulfate to the air.

<a id="theory-6.4.1-p11"></a>
Hill clouds show both signs. Air that crossed one in England with 4 ppb of SO₂ came out with 2.2 µg m⁻³ more sulfate [[5]](#bower "Bower et al. (1997) · p. 2537 · Case 8, with an observed gain of 2.2 and a predicted gain of 2.5 micrograms per cubic meter. No uncertainty is given there."). In three crossings of a hill in Germany, total particle mass fell by 30 to 40%. The authors blame losses along the way or in their samplers [[6]](#feb "Brüggemann et al. (2005) · pp. 4293 and 4301 · Mass lost between the upwind and downwind sites in three events, attributed to physical sinks during transport or to sampling.").

<a id="theory-6.4.1-p12"></a>
Most cloud drops never become rain. What do they leave when they dry?

<a id="theory-6.4.2"></a>
## 6.4.2 Evaporation and residual particles

<a id="theory-6.4.2-p1"></a>
A cloud drop that dries usually leaves one particle, called its *residue*. If no chemistry took place, it is the particle the drop formed on. If sulfate was made, it is larger. Many cloud passes can therefore open a gap in the size distribution, between particles that formed drops and grew and particles that never did. This is the *Hoppel minimum* [[1]](#lm "Lohmann & Mahrt (2026) · p. 198 · An evaporating drop leaves a larger particle than the one it formed on, and the resulting gap is named the Hoppel minimum.").

<a id="theory-6.4.2-p2"></a>
One residue per drop is a good rule, not a law. When natural cloud droplets were caught on a film and dried, about 30% left two or more pieces wider than 0.3 µm [[7]](#mm84 "Murakami & Magono (1984) · p. 700 and Fig. 7 · About 30% of cloud droplets left two or more residual particles, counting those larger than 0.3 micrometers in diameter."). A film can hold apart pieces that a free drop would pull together. For raindrops, a modeling study reports that observations generally find one each [[8]](#bruine "de Bruine et al. (2018) · p. 1448, §3.2.2 · Statement citing Mitra et al. (1992) and others, which we did not read.").

### What does a raindrop leave?

<a id="theory-6.4.2-p4"></a>
A single large particle. All sizes here are diameters, and $D$ is the diameter of a raindrop. A raindrop of $D=0.5$ mm is 25 times as wide as a cloud drop of 20 µm, the 10 µm radius of Sections 6.1 to 6.3. It holds the water of $25^3=15{,}625$ such drops. Suppose it formed only by merging them, and that each had grown on one particle with the same mass of salt. Then it holds the salt of 15,625 particles. Dried together into one compact residue of the same density, that salt is 25 times as wide as each particle was alone.

### Does a shrinking drop let go of its salt?

<a id="theory-6.4.2-p5"></a>
Suppose a raindrop reaches the ground with 40% of its water. How much of its tracer did it lose on the way? None. Water left as vapor, and the tracer could not follow. It is all in the remaining water, now 2.5 times as concentrated. Only a drop that loses all its water gives its tracer back, and then it gives back everything at once. For a drop that stays whole this is almost a definition. The real question is which drops survive.

<a id="theory-6.4.2-p6"></a>
The program folded below Figure 6.4.2.1 answers that. Each drop falls through still air at 283.15 K (10 °C, rounded to 283 K below) and 900 hPa, the state used in [Section 6.2](droplet-spectra-warm-rain.md#theory-6.2.1-p2) and colder than the 298 K cloud above. RH is the same at every height. It neither breaks nor merges. "Gone after" is the fall that shrinks it to 0.02 mm. We count it as vanished there and its residue as back in the air.

| RH below cloud | Drop diameter | Fall | Water that lands | Tracer that lands | Gone after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 90% | 0.5 mm | 1,000 m | 40% | all | 1,878 m |
| 70% | 0.5 mm | 1,000 m | none | none | 606 m |
| 70% | 1 mm | 1,000 m | 59% | all | 3,048 m |
| 70% | 0.5 mm | 500 m | 13% | all | 606 m |

<a id="theory-6.4.2-p3"></a>
The third row changes only the size of the drop. The air is as dry as in the second row, yet all the tracer lands. The last row lowers the cloud base instead, and that drop only just survives.

<a id="theory-6.4.2-p7"></a>
A hand rule covers all four rows. Dry air and a long fall spend one allowance, so multiply them, with RH as a fraction. If $z_\text{gone}$ is the fall that dries a drop out,

<a id="theory-6.4.2-eq1"></a>
[Equation 6.4.2.1](#theory-6.4.2-eq1) · What a drop can afford, at 283 K and 900 hPa

$$
z_\text{gone}\,(1-\mathrm{RH})\approx
\begin{cases}
185\ \text{m} & D=0.5\ \text{mm},\\
930\ \text{m} & D=1\ \text{mm}.
\end{cases}
$$

<a id="theory-6.4.2-p8"></a>
A fall of 1 km at RH 90% spends $1000\times0.10=100$ m, and the 0.5 mm drop can afford 185. At 70% it spends 300 and fails, while the 1 mm drop can afford 930. The 0.5 mm drop lasts for 1 km only above RH 81.5%. Between 0.4 and 1 mm the allowance grows about as $D^{2.3}$, so a 0.8 mm drop can afford about 550 m.

<a id="theory-6.4.2-p31"></a>
For the two sizes in Equation 6.4.2.1 the rule is good to about 3% at RH 70 to 95% and 5% at RH 50%, so it cannot settle a close call. After 610 m at RH 70% it says 183 of 185 m are spent, yet the program has the drop gone at 606. When the two numbers are within a tenth of each other, run the program. It has limits too. A second program has the drop gone at 601 m, so for a fall of 604 m the two disagree about all the salt. And use the rule only to ask whether a drop lands. The unspent part of the allowance can overstate the water that does.

### Where does everything end up?

<a id="theory-6.4.2-p9"></a>
Now build the two columns. The cloud is 1 km thick with 100 drops per cm³, each 20 µm in diameter. We put 2 µg m⁻³ of tracer in the cloud and in the kilometer of air below it. Cloud drops take up 0.8 of the tracer in the cloud layer, 1.6 of its 2 mg m⁻², and every liter of cloud water holds the same amount. Half of the water leaves as 0.5 mm drops, so half of the 1.6 leaves with it. Let $P$ be the depth that rain would have as a layer on the ground, so 1 mm is one liter per square meter. The volume of a sphere is $\pi D^3/6$.

<a id="theory-6.4.2-eq2"></a>
[Equation 6.4.2.2](#theory-6.4.2-eq2) · Water, tracer and number for one square meter

$$
\begin{aligned}
\text{cloud water}&=10^8\ \text{m}^{-3}\times\tfrac{\pi}{6}(20\times10^{-6}\ \text{m})^3\times1000\ \text{m}=0.4189\ \text{mm},\\
P_\text{cloud base}&=0.5\times0.4189=0.2094\ \text{mm},\\
P_\text{ground}&=0.404\times0.2094=0.0846\ \text{mm}\quad(\text{RH }90\%),\\
\text{tracer in rain}&=0.5\times0.8\times2\ \text{mg m}^{-2}=0.8\ \text{mg m}^{-2},\\
\text{raindrops}&=0.5\times10^{11}\ \text{m}^{-2}/15{,}625=3.2\times10^{6}\ \text{m}^{-2}.
\end{aligned}
$$

<a id="theory-6.4.2-p10"></a>
The table leaves out inflow, chemistry, dry deposition and the particles that rain catches below the cloud, and it counts one residue per drop. The mass covers every particle in the column. The number follows only the particles that formed cloud drops. Sums can differ by 0.001 mm from rounding.

| Per square meter | Humid, RH 90% | Dry, RH 70% |
| --- | ---: | ---: |
| **Water (mm)** | | |
| In the cloud at the start | 0.419 | 0.419 |
| Stays in the cloud and dries there | 0.209 | 0.209 |
| Leaves as rain | 0.209 | 0.209 |
| Evaporates below the cloud | 0.125 | 0.209 |
| **Reaches the ground** | **0.085** | **0** |
| **Tracer (mg)** | | |
| In the air at the start, cloud layer + below | 2.0 + 2.0 | 2.0 + 2.0 |
| Taken into cloud drops, 0.8 of the first | 1.6 | 1.6 |
| Leaves the cloud in rain | 0.8 | 0.8 |
| Returned to the air below the cloud | 0 | 0.8 |
| **Reaches the ground** | **0.8** | **0** |
| **In the air at the end** | **3.2** | **4.0** |
| **Number, of particles that formed drops** | | |
| At the start | 1.0 × 10¹¹ | 1.0 × 10¹¹ |
| Freed by cloud drops that dry | 5.0 × 10¹⁰ | 5.0 × 10¹⁰ |
| Raindrops made from the other half | 3.2 × 10⁶ | 3.2 × 10⁶ |
| Freed by raindrops that dry | 0 | 3.2 × 10⁶ |
| **Back in the air at the end** | **5.0 × 10¹⁰** | **5.0 × 10¹⁰ + 3.2 × 10⁶** |

<a id="theory-6.4.2-p11"></a>
The humid column lost a fifth of its tracer to the ground. The dry column kept all its mass and still lost half of the particles that had formed drops. They were merged, not removed, before any raindrop left the cloud. Humidity decided the mass and hardly touched the number. The count of all particles falls by much less than half, because [most never form drops](#theory-6.4.1-p7) in polluted air.

<a id="theory-6.4.2-p13"></a>
The dry column's residues soon fall. Each cloud drop held 16 fg of tracer, which is a particle of 0.26 µm at 1770 kg m⁻³, the density of dry ammonium sulfate. A raindrop's residue is 6.5 µm wide. If dry and compact, it would settle through the 394 m of still air left below it in about two days.

### How firm are the two outcomes?

<a id="theory-6.4.2-p18"></a>
No single change below moves the salt, though each one moves the water. Two changes together nearly do.

| Change | Humid column: water that lands | Dry column: drops gone after |
| --- | ---: | ---: |
| None | 40.4% | 606 m |
| Evaporation 25% slower | 54.2% | 808 m |
| Evaporation 25% faster | 27.5% | 485 m |
| Air warms by 6.5 K over the kilometer, as pressure rises to 1,014 hPa | 33.9% | 566 m |
| All the air at 293.15 K (20 °C) | 23.6% | 449 m |
| All the air at 298.15 K (25 °C), evaporation 25% faster | 0.8% | 318 m |

<a id="theory-6.4.2-p32"></a>
In every row all the rain's tracer lands in the humid column and none in the dry one. In the last row, though, the humid drop would be gone after 1,009 m, so slightly drier air would flip the result. The outcome is firm at 10 °C, and near its edge when a warm day and fast evaporation combine. Our 25% is a choice, not an error bar, and the reason for it is in the calculation below.

<a id="theory-6.4.2-p30"></a>
Real air usually warms on the way down. At 293.15 K (20 °C) the allowances in the hand rule shrink by about a quarter, to 140 and 680 m, and the 0.5 mm drop needs RH 86% to last for 1 km. The drop that falls only 500 m at RH 70% is the fragile one. Faster evaporation or air at 20 °C makes it vanish 15 to 50 m above the ground.

### What if the drops differ in size?

<a id="theory-6.4.2-p14"></a>
Then small drops vanish while large ones land, and the switch becomes a smooth curve. Read the lower panel at RH 70%, where 56% of the water and 88% of the tracer land. For a fall of 1 km, the smallest drop that lands is about 0.62 mm wide at RH 70% and about 0.39 mm at RH 90%. Warmer air raises it, and at 20 °C and RH 70% only 47% of the water and 83% of the tracer land.

<a id="theory-6.4.2-fig1"></a>
![Two stacked panels share relative humidity below cloud, from 50 to 100 percent, and plot the share of water and of tracer that lands after a 1 kilometer fall. In the upper panel every raindrop starts 0.5 millimeters wide. Nothing lands below about 81.5 percent humidity. Above it, tracer, a dashed line, jumps at once to 100 percent, while water, a solid curve, climbs from zero through 40 percent at 90 percent humidity to 100 percent in saturated air. Two vertical lines mark the dry column at 70 percent, where neither lands, and the humid column at 90 percent, where 40 percent of the water and all of the tracer land. In the lower panel the rain has many drop sizes and both curves are smooth. Tracer stays above water at every humidity below saturation, and the gap between them is shaded. At 50 percent humidity 40 percent of the water and 77 percent of the tracer land, at 70 percent 56 and 88, and at 90 percent 81 and 98.](../../images/cloud-processing-wet-deposition/landing.svg)

<a id="theory-6.4.2-p27"></a>
[**Figure 6.4.2.1.**](#theory-6.4.2-fig1) Below cloud, water leaves rain gradually but involatile tracer returns to the air only from drops that vanish. With equal 0.5 mm drops (top), the tracer switches from none to all at about RH 81.5%, between the dry (70%) and humid (90%) columns. With a Marshall–Palmer mixture of sizes, nominally 1 mm h⁻¹ and 0.1–6 mm in diameter (bottom), both shares change smoothly and more tracer than water lands. Calculated with the program below for a 1 km fall through still air at 283 K and 900 hPa, with fixed humidity. Shares are of what the rain carried out of the cloud, with equal tracer concentration in all drops at cloud base, and no breakup or merging.

<a id="theory-6.4.2-p15"></a>
When half of this rain's water has evaporated, only 15% of its tracer is back in the air. A formula used in a climate model gives 20% when 57% of the rain has evaporated, and our program gives 21% there [[8]](#bruine "de Bruine et al. (2018) · p. 1448, §3.2.1, Eq. 4 and Fig. 2 · Aerosol mass released against rain evaporated, following Gong et al. (2006), who also free particles only when a drop vanishes. A calculation, not a measurement."). Both are calculations for similar mixtures of drops. The mixture we use can count up to 50% too many drops of 0.2 to 1.2 mm [[2]](#sp "Seinfeld & Pandis (2016) · p. 750, Eq. 17.99 · Marshall–Palmer distribution. It may overestimate drops of 0.2–1.2 mm by up to 50% and strictly applies above 1.2 mm."), and those are the ones at risk. We also gave every drop the same concentration. If tracer went with the surface of a drop instead of its volume, small drops would start more concentrated and 31% would come back at half. At RH 70%, 75% of the tracer would then land instead of 88%.

<details class="theory-proof">
<summary>Show the calculation · How far a drop falls before it is gone, with the program</summary>

<a id="theory-6.4.2-p20"></a>
Here $s$ is a share of water, not the supersaturation of Sections 6.1 to 6.3, and $D$ without a label is always a diameter. A drop of diameter $D$ falls at speed $v$ through air of temperature $T$, relative humidity RH and density $\rho_\text{air}$. Vapor leaves its surface, which is at the lower temperature $T_\text{drop}$. Let $D_\text{vap}$ be the diffusivity of vapor in air, $K$ the thermal conductivity of air, $\lambda$ the latent heat of evaporation, $\rho_\text{w}$ the density of water and $\rho_\text{sat}(T)$ the vapor density at saturation. The *ventilation factors* $f_\text{vap}$ and $f_\text{heat}$ say how much faster vapor and heat move because the drop is falling. The first line below is the loss of vapor from a sphere, written for $D^2$. The second says that the heat conducted in pays for the evaporation and fixes $T_\text{drop}$, as in [Section 4.4](../thermodynamics/condensation-kinetics.md#theory-4.4.2-p2).

<a id="theory-6.4.2-eq3" tabindex="-1"></a>
[Equation 6.4.2.3](#theory-6.4.2-eq3) · A drop that dries and cools

$$
\begin{aligned}
-\frac{d(D^2)}{dt}&=\frac{8D_\text{vap}f_\text{vap}}{\rho_\text{w}}\left[\rho_\text{sat}(T_\text{drop})-\mathrm{RH}\,\rho_\text{sat}(T)\right],\\
K f_\text{heat}\,(T-T_\text{drop})&=\lambda D_\text{vap}f_\text{vap}\left[\rho_\text{sat}(T_\text{drop})-\mathrm{RH}\,\rho_\text{sat}(T)\right].
\end{aligned}
$$

<a id="theory-6.4.2-p21"></a>
Ventilation follows a fit in the number $X$, built from the drop's Reynolds number $vD\rho_\text{air}/\mu$ and the Schmidt number $\mu/(\rho_\text{air}D_\text{vap})$, with $\mu$ the viscosity of air [[1]](#lm "Lohmann & Mahrt (2026) · p. 269, Eqs. 8.61–8.62 · Ventilation of falling drops, with the Reynolds number on diameter and the second range valid up to 51.4. The first constant is printed as 1.08."). For heat, replace $D_\text{vap}$ by the thermal diffusivity of air.

<a id="theory-6.4.2-eq4" tabindex="-1"></a>
[Equation 6.4.2.4](#theory-6.4.2-eq4) · Ventilation

$$
X=\left(\frac{vD\rho_\text{air}}{\mu}\right)^{1/2}\left(\frac{\mu}{\rho_\text{air}D_\text{vap}}\right)^{1/3},
\qquad
f_\text{vap}=
\begin{cases}
1+0.108\,X^2 & X<1.4,\\
0.78+0.308\,X & X\ge1.4.
\end{cases}
$$

<a id="theory-6.4.2-p22"></a>
The book prints 1.08 for the first constant. We use 0.108, because then the two ranges meet at $X=1.4$. For drops of 0.5 and 1 mm, $f_\text{vap}$ is 2.9 and 5.0. Without it the 0.5 mm drop would land even at RH 70%. Fall speeds are 2.13 and 4.16 m s⁻¹. They interpolate the table of Gunn and Kinzer [[9]](#smith "List (1949) · p. 396, Table 114 · Terminal speeds of water drops in stagnant air, after Gunn and Kinzer (1949), which we did not read. The value at 0.02 mm in the program is Stokes speed.") and rise in thinner air by the factor $(1.20\ \text{kg m}^{-3}/\rho_\text{air})^{0.375+25D}$, with $D$ in meters [[10]](#disdro "Ghiggi et al. (2026) · Appendix B, Eq. B1 · Density correction attributed there to Beard (1985), which we did not read. That paper uses 1.225 for the reference density. We use the density of the air in which the table was measured."). Between 5 and 6 mm we hold the table's last value.

<a id="theory-6.4.2-p23"></a>
Divide the speed $v=dz/dt$ by the shrinking rate to get the fall needed per step in $D$, then add the steps. A drop that starts at $D_0$ can fall $z_\text{gone}(D_0)$. After a fall $z$ it has the diameter $D_z$ of a drop that can fall just the distance that remains, $z_\text{gone}(D_0)-z$. Water goes as the cube of diameter, which gives the share $s$ that lands.

<a id="theory-6.4.2-eq5" tabindex="-1"></a>
[Equation 6.4.2.5](#theory-6.4.2-eq5) · Fall to dryness, and the water that lands

$$
z_\text{gone}(D_0)=\int_0^{D_0}\frac{2D\,v}{-d(D^2)/dt}\,dD,
\qquad
z_\text{gone}(D_z)=z_\text{gone}(D_0)-z,
\qquad
s=\left(\frac{D_z}{D_0}\right)^3 .
$$

<a id="theory-6.4.2-p24"></a>
If $z_\text{gone}(D_0)<z$, the drop is gone and $s=0$. The program starts the integral at 0.02 mm, where it counts a drop as vanished. Its residue may still hold a little water. In saturated air nothing evaporates, $z_\text{gone}$ is infinite and both shares are 1, so the program asks for RH below 1. The gap in vapor density is nearly proportional to $1-\mathrm{RH}$, and that is the hand rule. For rain of mixed sizes, weight each size by the water it carries down. A law for drop sizes counts the drops in a volume of air. Multiplying by the speed $v$ turns drops per cubic meter into drops that cross a square meter of cloud base each second. The Marshall–Palmer law makes the number of drops proportional to $e^{-D/D_\text{MP}}$, with $D_\text{MP}=1/4100$ m for 1 mm h⁻¹.

<a id="theory-6.4.2-eq6" tabindex="-1"></a>
[Equation 6.4.2.6](#theory-6.4.2-eq6) · Share of a mixed rain that lands

$$
s_\text{rain}=\frac{\int s(D)\,e^{-D/D_\text{MP}}\,v\,D^3\,dD}{\int e^{-D/D_\text{MP}}\,v\,D^3\,dD}.
$$

<a id="theory-6.4.2-p25"></a>
For the tracer, replace $s(D)$ by 1 for drops that land and 0 for drops that vanish. If tracer goes with the surface of a drop, weight it by $D^2$ in place of $D^3$. That gives the 31% above. The integrals run from 0.1 to 6 mm. You need `numpy` and `particula`, which supplies the viscosity of air. The saturation pressure is the Buck formula for liquid water, also below freezing, where `particula` switches to ice. The laws for falling, ventilated rain are ours to add. The diffusivity of vapor and the conductivity of air follow [[2]](#sp "Seinfeld & Pandis (2016) · Eqs. 17.44 and 17.54 · Diffusivity of water vapor and thermal conductivity of air."), and the latent heat is a line through a table [[1]](#lm "Lohmann & Mahrt (2026) · p. 94, Table 3.1 · Latent heat of vaporization by temperature. The straight line is ours.").

```python
import numpy as np
import particula as par

# Still air; no breakup, merging or solute. Particula has no rain law.
def set_air(kelvin, pascal):  # everything that depends on the air
    global AIR_T, PRESSURE, VISCOSITY, AIR_DENSITY, VAPOR_D, HEAT_K, LATENT
    AIR_T, PRESSURE = kelvin, pascal
    VISCOSITY = par.gas.get_dynamic_viscosity(kelvin)  # Pa s
    AIR_DENSITY = pascal / (287.05 * kelvin)  # kg/m3
    VAPOR_D = 2.55e-5 * (kelvin / 283.15) ** 1.94 * (9.0e4 / pascal)  # m2/s
    HEAT_K = 0.0245 + 7.1e-5 * (kelvin - 283.15)  # W/m/K
    LATENT = 2.477e6 - 2360 * (kelvin - 283.15)  # J/kg

set_air(283.15, 9.0e4)  # K, Pa
DROPS = np.geomspace(20e-6, 6e-3, 4000)  # diameters, m; gone at 20 um
SIZE_MM = [.02, .1, .2, .3, .5, .8, 1, 1.4, 2, 3, 4, 5]
SPEED = [.012, .27, .72, 1.17, 2.06, 3.27, 4.03, 5.17, 6.49, 8.06, 8.83, 9.09]

def fall_speed(drop):  # m/s: Gunn-Kinzer (Stokes at 20 um), Beard (1985)
    table = np.interp(np.log(drop * 1e3), np.log(SIZE_MM), np.log(SPEED))
    return np.exp(table) * (1.20 / AIR_DENSITY) ** (0.375 + 25 * drop)

def ventilation(drop, spread):  # Lohmann Eq. 8.62; spread in m2/s
    flow = np.sqrt(fall_speed(drop) * drop * AIR_DENSITY / VISCOSITY)
    flow = flow * (VISCOSITY / AIR_DENSITY / spread) ** (1 / 3)
    return np.where(flow < 1.4, 1 + 0.108 * flow**2, 0.78 + 0.308 * flow)

def saturated(kelvin):  # vapor density over liquid water, kg/m3 (Buck)
    c = kelvin - 273.15
    pressure = 611.21 * np.exp((18.678 - c / 234.5) * c / (257.14 + c))
    return pressure / (461.5 * kelvin)

def vanishing_fall(humidity=0.9, evaporation=1.0):  # m, for each of DROPS
    if not 0 <= humidity < 1:
        raise ValueError("needs 0 <= humidity < 1; at 1 no drop shrinks")
    moist = VAPOR_D * ventilation(DROPS, VAPOR_D)
    warm = HEAT_K * ventilation(DROPS, HEAT_K / (1006 * AIR_DENSITY))
    low, high = np.full_like(DROPS, AIR_T - 45), np.full_like(DROPS, AIR_T)
    for _ in range(50):  # bisect for the drop's own temperature
        drop_t = (low + high) / 2
        deficit = saturated(drop_t) - humidity * saturated(AIR_T)
        warming = warm * (AIR_T - drop_t) > LATENT * moist * deficit
        low, high = np.where(warming, drop_t, low), np.where(
            warming, high, drop_t)
    area_loss = evaporation * 8 * moist * deficit / 1000  # -d(D^2)/dt, m2/s
    slope = 2 * DROPS * fall_speed(DROPS) / area_loss  # m fallen per m of D
    pieces = np.diff(DROPS) * (slope[1:] + slope[:-1]) / 2
    return np.append(0, np.cumsum(pieces))

def landing(humidity=0.9, drop=0.5e-3, fall=1000.0, evaporation=1.0):
    if np.min(drop) <= DROPS[0] or np.max(drop) > 6.001e-3:
        raise ValueError("needs drops wider than 0.02 mm, up to 6 mm")
    reach = vanishing_fall(humidity, evaporation)
    gone_after = np.interp(drop, DROPS, reach)  # m
    left = np.interp(gone_after - fall, reach, DROPS)
    return np.where(gone_after > fall, (left / drop) ** 3, 0), gone_after

def rain_landing(humidity=0.9, fall=1000.0, evaporation=1.0, skin=False):
    drops = np.geomspace(1e-4, 6e-3, 4000)  # Marshall-Palmer, 1 mm/h
    # D^3 is volume. The fourth D is the log grid's: dD = D d(ln D).
    volume = np.exp(-4100 * drops) * fall_speed(drops) * drops**4
    tracer = volume / drops if skin else volume  # skin: goes with area
    water, gone_after = landing(humidity, drops, fall, evaporation)
    return [np.average(water, weights=volume),
            np.average(gone_after > fall, weights=tracer)]

def warming_landing(humidity=0.9, drop=0.5e-3, fall=1000.0, evaporation=1.0,
                    lapse=6.5e-3):  # K/m, from the current air downward
    top, size, step = (AIR_T, PRESSURE), drop, fall / 50  # uniform layers
    try:
        for layer in range(50):
            warmth = 1 + lapse * (layer + 0.5) * step / top[0]
            set_air(top[0] * warmth,
                    top[1] * warmth ** (9.81 / 287.05 / lapse))
            left, reach = landing(humidity, size, step, evaporation)
            if left * size**3 <= DROPS[0] ** 3:
                return 0.0, layer * step + reach  # gone inside this layer
            size *= left ** (1 / 3)
    finally:
        set_air(*top)  # leave the air as it was
    return (size / drop) ** 3, np.nan  # it lands

if __name__ == "__main__":
    print("RH   drop mm  fall m  evap.  water  tracer  conc.  gone after")
    # Each case: RH, drop in mm, fall in m, evaporation rate as a multiple
    for rh, mm, fall, rate in [(.9, .5, 1000, 1), (.7, .5, 1000, 1),
                               (.7, 1, 1000, 1), (.7, .5, 500, 1),
                               (.9, .5, 1000, .75), (.9, .5, 1000, 1.25)]:
        water, gone = landing(rh, mm / 1e3, fall, rate)
        lands = f"{water:5.1%}   100%  x{1 / water:.2f}" if water else (
            " none   none")
        print(f"{rh:.0%}  {mm:7}{fall:8}{rate:7}  {lands:19}{gone:8.0f} m")
    print("RH  smallest to land  fall x (1-RH): 0.5, 1 mm  rain: water tracer")
    for rh in (.5, .7, .8, .9, .95):
        limit = np.interp(1000, vanishing_fall(rh), DROPS) * 1e3
        rule = (1 - rh) * landing(rh, np.array([5e-4, 1e-3]))[1]
        print("{:.0%}{:12.2f} mm{:16.0f} m{:7.0f} m{:14.1%}{:8.1%}".format(
            rh, limit, *rule, *rain_landing(rh)))
    for name, skin in (("volume", False), ("area", True)):
        half = np.transpose([rain_landing(x / 100, skin=skin)
                             for x in range(5, 100)])
        back = 1 - np.interp([.5, .43], *half, left=np.nan, right=np.nan)
        print("Tracer by drop {}: {:.0%} back with 50% of the water gone, "
              "{:.0%} with 57%".format(name, *back))
    print("Other air                RH 90%: water, gone after  RH 70%: gone")
    print(f"10 C at top, 6.5 K/km {warming_landing(.9)[0]:15.1%}       lands"
          f"{warming_landing(.7)[1]:12.0f} m")
    for celsius, rate in ((10, .75), (10, 1.25), (20, 1), (25, 1.25)):
        set_air(celsius + 273.15, 9.0e4)
        water, gone = landing(.9, evaporation=rate)
        print(f"{celsius} C, evaporation x{rate:<5}{water:13.1%}{gone:10.0f} m"
              f"{landing(.7, evaporation=rate)[1]:12.0f} m")
    set_air(283.15, 9.0e4)
```

```text
RH   drop mm  fall m  evap.  water  tracer  conc.  gone after
90%      0.5    1000      1  40.4%   100%  x2.48    1878 m
70%      0.5    1000      1   none   none            606 m
70%        1    1000      1  58.8%   100%  x1.70    3048 m
70%      0.5     500      1  13.4%   100%  x7.44     606 m
90%      0.5    1000   0.75  54.2%   100%  x1.84    2504 m
90%      0.5    1000   1.25  27.5%   100%  x3.64    1503 m
RH  smallest to land  fall x (1-RH): 0.5, 1 mm  rain: water tracer
50%        0.78 mm             176 m    884 m         39.6%   76.7%
70%        0.62 mm             182 m    914 m         55.8%   88.0%
80%        0.52 mm             185 m    929 m         66.9%   93.3%
90%        0.39 mm             188 m    944 m         80.9%   97.6%
95%        0.30 mm             189 m    952 m         89.6%   99.2%
Tracer by drop volume: 15% back with 50% of the water gone, 21% with 57%
Tracer by drop area: 31% back with 50% of the water gone, 37% with 57%
Other air                RH 90%: water, gone after  RH 70%: gone
10 C at top, 6.5 K/km           33.9%       lands         566 m
10 C, evaporation x0.75         54.2%      2504 m         808 m
10 C, evaporation x1.25         27.5%      1503 m         485 m
20 C, evaporation x1            23.6%      1412 m         449 m
25 C, evaporation x1.25          0.8%      1009 m         318 m
```

<a id="theory-6.4.2-p26"></a>
In the first table, "conc." is the factor by which the tracer is concentrated. Its last two lines repeat the first case with evaporation 25% slower and faster. The last table gives the other five cases of the sensitivity table above. To test your own rain, use sizes and falls in m. For one size, write `water, gone = landing(0.7, 0.5e-3, 550)`. That gives 0.069 and 606, and all the tracer lands because 606 exceeds 550. For the mixture, `water, tracer = rain_landing(0.7, 1000)` gives 0.558 and 0.880. In the lines on half the water gone, nan would mean that no humidity from 5 to 99% evaporates that much. For other air, call `set_air` first. We tried 273 to 318 K, and all drops are treated as liquid.

`warming_landing` starts from the current air and steps down through 50 layers, each a little warmer and at higher pressure. It returns the share of water that lands and, for a drop that vanishes, how far it fell. For a drop that lands, it returns nan for the distance. The unspent part of the allowance in the hand rule can overstate the landing water by 6 points in the first case and by up to 13 at RH 50%. A second program with its own fall-speed law, run in the same uniform air, gave shares of landing water within half a percentage point and distances within 1%.

<a id="theory-6.4.2-p35"></a>
Why change evaporation by 25%? A table from 1949 has a 0.5 mm drop at 20 °C lose water 15 to 30% faster than our laws do, and a 1 mm drop about as fast. At RH 70% and 1,013 hPa it has 0.45 µg s⁻¹ for the 0.5 mm drop, and we have 0.38 [[9]](#smith "List (1949) · p. 399, Table 117 · Evaporation rates of falling drops after Kinzer and Gunn. The comparison with the laws used here is ours. For 0.2 mm drops the table is 60 to 80% faster."). Later studies blamed a dip in the measurements of the same authors on their setup [[1]](#lm "Lohmann & Mahrt (2026) · p. 269 · The dip in ventilation in the data of Kinzer and Gunn (1951) was attributed to experimental inaccuracies by later studies, which we did not read."), so the table need not be the better guide. A change of 25% covers most of the gap at 0.5 mm, but it is too narrow for drops near 0.2 mm.

<a id="theory-6.4.2-p34"></a>
How much does the rain change its own air? Saturated air at 283 K holds 9.4 g m⁻³ of vapor. Spread through 1 km, 0.125 mm of water adds 0.125 g m⁻³, or 1.3 points of RH. Evaporating it cools the air by 0.28 K. That lowers what the air can hold by 1.8% and adds 1.6 points more, 3 in all. In the dry column 0.209 mm spread through 606 m adds 3.7 points, and cooling by 0.77 K brings that to about 7. These are averages after all the rain has fallen. The first drops meet drier air than the last.

</details>

### Has anyone seen drops shrink without letting go?

<a id="theory-6.4.2-p16"></a>
Yes, in cloud drops. At Great Dun Fell in England, air flowed downhill through a drying cloud, past two stations 180 m apart in height. On one night the cloud lost 58% of its water between the stations. The drops shrank from 15.8 to 12.5 µm in median diameter, and their number hardly changed. The sulfate from sources other than sea salt, the sodium and the ammonium they held per cubic meter stayed nearly constant.

<a id="theory-6.4.2-p28"></a>
The next evening brought the contrast. Averaged over four hours, the lower station had 65% less water, and this time also about 44% less of that sulfate in its drops. Drops wider than 5 µm were fewer, 150 per cm³ instead of 360. Yet sodium showed no significant change. The authors suggest that the sodium was mainly in larger drops, which survived, and this sulfate mainly in smaller ones [[11]](#pahl "Pahl et al. (1997) · pp. 2579–2585, Figs. 3–6 · Two stations in an evaporating hill cloud, 9–10 May and 10 May 1993. The first loss of water is our arithmetic from printed values. Shrinking every drop from 15.8 to 12.5 micrometers would account for a loss of 50%, so a few drops may have vanished on the first night too. The 65 and 44% are ratios of four-hour means that we read from Fig. 5, good to a few percentage points. The paper gives no averaging period for the drop counts.").

<a id="theory-6.4.2-p17"></a>
That is how drops of mixed sizes should behave. Small ones vanish and give up what they hold, while large ones keep theirs. Dry air was mixing in as well, but dilution alone would have thinned the sodium too. Still, some drops may only have shrunk below 5 µm and out of the count, and nobody measured freed particles. Their release is inferred. We found no study that measured an involatile tracer at cloud base and at the ground in the same evaporating rain.

### What would break the rule?

<a id="theory-6.4.2-p19"></a>
A drop that breaks apart may land in part, because its small fragments can vanish. A solute that evaporates can leave with the water. As a cloud drop dries, sulfate can push nitrate back to the gas, while ammonia often, but not always, stays as sulfate’s partner [[2]](#sp "Seinfeld & Pandis (2016) · pp. 739–740 · In evaporating cloud drops sulfate stays, ammonia often accompanies it, and nitrate and chloride may be displaced to the gas."). That is why neither nitrate nor ammonium is our tracer.

<a id="theory-6.4.2-p29"></a>
The air can change too. Evaporating rain moistens and cools it, and we held it fixed. A rough estimate, with no other air mixed in, raises RH by about 3 points through the humid kilometer and by about 7 through the 606 m where the dry column's drops evaporate. Suppose each column had those points from the start. At RH 93% the humid column would land 57% of its water instead of 40%, and still all of its salt. At RH 77% the dry column's drops would last 800 m and still vanish.

<a id="theory-6.4.2-p33"></a>
What else does rain pick up on the way?

<a id="theory-6.4.3"></a>
## 6.4.3 Below-cloud scavenging and precipitation loss

<a id="theory-6.4.3-p1"></a>
A falling drop sweeps out a tube of air, but most of the particles in the tube flow around it. The *collection efficiency* $E$ is the share that it catches and keeps. [Section 6.2](droplet-spectra-warm-rain.md#theory-6.2.3-p2) used it for two drops. Here it applies to a raindrop of diameter $D$ and a particle of diameter $d$. For equal drops that keep their size, a rain of depth $P$ catches

<a id="theory-6.4.3-eq1"></a>
[Equation 6.4.3.1](#theory-6.4.3-eq1) · Share of particles caught by a depth of rain

$$
\text{share caught}=1-\exp\left(-\frac{3EP}{2D}\right).
$$

<a id="theory-6.4.3-p2"></a>
Give $P$ and $D$ in one unit. See how [the tubes swept out by falling drops in §V.4.2](../dynamics/precipitation-attribution.md#theory-14.2.1-eq9) give this result. For a given depth, how hard it rains matters only through the size of the drops. For drops that shrink, the calculation below adds up the fall layer by layer. The [Créteil rain study](../../studies/literature/creteil-rain/index.md) uses the sodium in the first sample to limit how much chlorine those drops could have collected from particles with the pre-rain composition.

### Which particles does rain miss?

<a id="theory-6.4.3-p3"></a>
Most fine particles, and the middle sizes most of all. Tiny particles *diffuse*, jostled by the air, and a few touch the drop by chance. Large ones have too much inertia to turn with the air and hit it. Between them lies a minimum, sometimes called the *Greenfield gap* [[2]](#sp "Seinfeld & Pandis (2016) · p. 870 · The gap is placed there between 0.1 and 1 micrometer in diameter.").

<a id="theory-6.4.3-fig1"></a>
![Collection efficiency, on a logarithmic axis from 0.0001 to 1, against aerosol particle diameter from 0.01 to 10 micrometers, also logarithmic, for raindrops 0.5 millimeters wide, a solid curve, and 1 millimeter wide, a dashed curve. Both curves are U-shaped. The 0.5 millimeter curve falls from 0.013 at 0.01 micrometers to a minimum of 0.0004 at 0.55 micrometers, marked by a circle. The 1 millimeter curve lies at half that height, falling from 0.007 to a circled minimum of 0.0002 at 0.56 micrometers. The falling side is labeled small particles diffuse to the drop. Both curves then rise, slowly to about 3 micrometers and steeply beyond it, where they cross and reach 0.7 at 10 micrometers. That side is labeled large particles hit the drop.](../../images/cloud-processing-wet-deposition/capture.svg)

<a id="theory-6.4.3-p11"></a>
[**Figure 6.4.3.1.**](#theory-6.4.3-fig1) A falling raindrop catches the smallest share of the particles in its path near 0.55 µm in diameter, too large to diffuse quickly and too small to leave the air that flows around the drop. That share is the collection efficiency. Calculated with Slinn's formula [[2]](#sp "Seinfeld & Pandis (2016) · p. 871, Eqs. 20.53–20.54 · Slinn's semi-empirical collection efficiency.") for particles of 1000 kg m⁻³ at 283 K and 900 hPa. The steep rise near 3 µm comes from the formula's impaction threshold. Charge and the temperature and vapor gradients around an evaporating drop are left out, and field values can be much higher. The formula is given below.

<a id="theory-6.4.3-p5"></a>
The next table puts $E$ into Equation 6.4.3.1 for the 0.209 mm of rain from our cloud and for a heavier 5 mm. That 0.209 mm is the depth at cloud base. The drops keep their size here, and the particles have the density of water, 1000 kg m⁻³.

| Particle diameter | 0.5 mm drops: $E$ | Caught by 0.209 mm of them | 1 mm drops: $E$ | Caught by 5 mm of them |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 µm | 0.013 | 0.84% | 0.0067 | 4.9% |
| 0.1 µm | 0.0011 | 0.07% | 0.00056 | 0.42% |
| 0.5 µm | 0.00040 | 0.025% | 0.00020 | 0.15% |
| 10 µm | 0.71 | 36% | 0.70 | 99.5% |

<a id="theory-6.4.3-p6"></a>
When the drops land, the cloud is the main route to the ground for fine particles in this example. For 0.5 µm particles the smaller drops also catch more from the same depth of rain. With 1 mm drops, 0.209 mm would catch 0.006% instead of 0.025%. That order is not a law. Near 3.5 µm it reverses, because in Figure 6.4.3.1 the steep rise starts sooner for the larger drop.

The kilometer below our cloud held 2 mg m⁻² of tracer. This is what the rain does with it. The same rain left the cloud with 0.8 mg m⁻² already inside.

| Width of the particles below cloud | The 0.5 mm drops | Caught (mg m⁻²) | Lands (mg m⁻²) |
| ---: | --- | ---: | ---: |
| 0.5 µm | keep their size | 0.0005 | 0.0005 |
| 10 µm | keep their size | 0.72 | 0.72 |
| 10 µm | shrink at RH 90% | 0.58 | 0.58 |
| 10 µm | vanish at RH 70% | 0.26 | 0 |

Particles here have the density of water. Dry ammonium sulfate is denser, which changes little at 0.5 µm but makes the steep rise in Figure 6.4.3.1 start at 2.6 µm instead of 3.4. At 10 µm the formula then gives a slightly lower efficiency, 0.63 instead of 0.71.

<a id="theory-6.4.3-p7"></a>
Even capture 100 times faster would bring down only 0.05 mg of the 0.5 µm particles. Coarse particles are another matter. At RH 90% they add 0.58 to the 0.8 from the cloud, so 1.38 of the 4 mg in the column land. But capture is not deposition either. In the last row the rain catches 13% of them, vanishes and returns all of their mass.

<details class="theory-proof">
<summary>Show the calculation · Slinn's collection efficiency, and capture by drops that shrink</summary>

<a id="theory-6.4.3-p20"></a>
Figure 6.4.3.1 and its table come from this formula. The three lines are diffusion, *interception*, where a particle that follows the air still brushes the drop, and *impaction*, where it leaves the air and hits [[2]](#sp "Seinfeld & Pandis (2016) · p. 871, Eqs. 20.53–20.54 · Slinn's semi-empirical collection efficiency, for particles of density 1000 kg per cubic meter. Slinn (1983) itself was not read.").

<a id="theory-6.4.3-p21"></a>
Lengths are in m and speeds in m s⁻¹. Re is the Reynolds number on the drop's *radius*, half of the one in Equation 6.4.2.4. Sc, which was about 0.6 for vapor in Section 6.4.2, now compares the viscosity of air with the particle's diffusivity $D_\text{part}$ in m² s⁻¹. St is the Stokes number, which compares the particle's inertia with the flow around the drop. In it $\tau$ is the particle's relaxation time in s and $g\tau$ its own fall speed, with $g=9.81$ m s⁻². $S^*$ is the value St must exceed before a particle can hit. The particle density $\rho_\text{part}$ is 1000 kg m⁻³, for which the book prints the formula. Dry ammonium sulfate is denser, 1770 in Section 6.4.2. For such particles the book also multiplies the impaction term by $(1000/\rho_\text{part})^{1/2}$, and impaction starts at a smaller size. Next, $k$ is Boltzmann's constant, 1.38 × 10⁻²³ J K⁻¹, and $C$ is the slip correction, $1+(2\ell/d)(1.257+0.4e^{-0.55d/\ell})$ with a mean free path $\ell=0.070$ µm. It is 1.35 at 0.5 µm and 1.02 at 10 µm. The viscosities are $\mu=1.77\times10^{-5}$ Pa s for air and $\mu_\text{w}=1.3\times10^{-3}$ Pa s for water.

<a id="theory-6.4.3-eq2" tabindex="-1"></a>
[Equation 6.4.3.2](#theory-6.4.3-eq2) · Collection efficiency of a falling drop

$$
\begin{aligned}
E={}&\frac{4}{\mathrm{Re}\,\mathrm{Sc}}\left[1+0.4\,\mathrm{Re}^{1/2}\mathrm{Sc}^{1/3}+0.16\,\mathrm{Re}^{1/2}\mathrm{Sc}^{1/2}\right]\\
&+\frac{4d}{D}\left[\frac{\mu}{\mu_\text{w}}+\left(1+2\,\mathrm{Re}^{1/2}\right)\frac{d}{D}\right]\\
&+\left(\frac{\mathrm{St}-S^*}{\mathrm{St}-S^*+2/3}\right)^{3/2}\quad\text{only if }\mathrm{St}>S^* .
\end{aligned}
$$

<a id="theory-6.4.3-p24"></a>
Below the threshold $S^*$ the impaction term is zero. If the sum exceeds 1, take $E=1$. The groups are

<a id="theory-6.4.3-eq3" tabindex="-1"></a>
[Equation 6.4.3.3](#theory-6.4.3-eq3) · What enters the efficiency

$$
\begin{aligned}
\mathrm{Re}&=\frac{D\,v\,\rho_\text{air}}{2\mu},
&\mathrm{Sc}&=\frac{\mu}{\rho_\text{air}D_\text{part}},
&D_\text{part}&=\frac{k\,T\,C}{3\pi\mu d},\\
\mathrm{St}&=\frac{2\tau\,(v-g\tau)}{D},
&\tau&=\frac{\rho_\text{part}\,d^2\,C}{18\mu},
&S^*&=\frac{1.2+\tfrac{1}{12}\ln(1+\mathrm{Re})}{1+\ln(1+\mathrm{Re})}.
\end{aligned}
$$

<a id="theory-6.4.3-p22"></a>
Check two points for the 0.5 mm drop, where Re = 33.3 and $S^*=0.330$. At $d=0.5$ µm, Sc is 2.50 × 10⁵. Diffusion gives 0.00029 and interception 0.00010. St is 0.009, far below the threshold, so $E=0.00040$. At 10 µm, St is 2.72. Impaction gives 0.69 and interception 0.02, so $E=0.71$.

<a id="theory-6.4.3-p4"></a>
Books seem to disagree on where the minimum lies, partly because some use radius. A curve with its minimum at 0.3 µm *radius*, for a drop 80 µm in diameter, belongs at 0.6 µm on our axis [[1]](#lm "Lohmann & Mahrt (2026) · p. 193, Fig. 6.10 · Calculated efficiency for an evaporating drop of 40 micrometers initial radius, with a minimum near 0.3 micrometers particle radius, read by eye from the graph.").

<a id="theory-6.4.3-p23"></a>
Impaction starts at 3.4 µm for the 0.5 mm drop and 3.1 µm for the 1 mm drop, and $E$ then rises steeply. That sudden onset belongs to the formula, not to nature, so we quote no value between 3 and 10 µm. The book words its cutoff differently, in a way that would also delete the impaction of large particles. We use the sign of $\mathrm{St}-S^*$.

<a id="theory-6.4.3-p25"></a>
Now let the drops shrink. Their number $N$, here per square meter of ground, stays the same until they vanish, while each one sweeps a narrower tube. After a fall $z$ the drop has the diameter $D_z$ of Equation 6.4.2.5. Rain of depth $P_\text{cloud base}$ starts with $N=6P_\text{cloud base}/(\pi D_0^3)$ drops. The thin layer at $z$ loses the share below, and nothing once $z>z_\text{gone}$. If the particles start out evenly spread, the average over the whole kilometer gives the share caught. $E$ still leaves out the temperature and vapor gradients around a drop that evaporates.

<a id="theory-6.4.3-eq4" tabindex="-1"></a>
[Equation 6.4.3.4](#theory-6.4.3-eq4) · Share caught from the thin layer at fall $z$

$$
\text{share caught from the layer at }z=1-\exp\left[-N\,\frac{\pi D_z^2}{4}\,E(D_z)\right].
$$

<a id="theory-6.4.3-p26"></a>
If $D_z$ stays at $D_0$, this is Equation 6.4.3.1. Add these lines to the program of Section 6.4.2 to print the table of efficiencies above and the shares for shrinking drops. Multiply a share by the tracer below the cloud to get the masses above. That is its concentration times the depth of the layer, here 2 µg m⁻³ times 1 km. For denser particles, pass `density=1770` to `caught` or `collection`.

```python
# Continue the drop collection program above.
def collection(size, drop, density=1000):  # Slinn; diameters in m, kg/m3
    speed = fall_speed(drop)  # m/s
    path = 7.0e-8 * (AIR_T / 283.15) * (9.0e4 / PRESSURE)  # mean free path, m
    slip = 1 + 2 * path / size * (1.257 + 0.4 * np.exp(-0.55 * size / path))
    spread = 1.38e-23 * AIR_T * slip / (3 * np.pi * VISCOSITY * size)
    flow = drop * speed * AIR_DENSITY / (2 * VISCOSITY)  # Re on radius
    schmidt = VISCOSITY / (AIR_DENSITY * spread)
    diffusion = 4 / (flow * schmidt) * (1 + 0.4 * flow**0.5 * schmidt ** (
        1 / 3) + 0.16 * (flow * schmidt) ** 0.5)
    ratio = size / drop
    # Water viscosity held at its 283 K value, 1.3e-3 Pa s.
    brush = 4 * ratio * (VISCOSITY / 1.3e-3 + (1 + 2 * flow**0.5) * ratio)
    relax = density * size**2 * slip / (18 * VISCOSITY)  # s
    stokes = 2 * relax * (speed - 9.81 * relax) / drop
    limit = (1.2 + np.log(1 + flow) / 12) / (1 + np.log(1 + flow))
    over = np.maximum(stokes - limit, 0)
    hit = (over / (over + 2 / 3)) ** 1.5 * (1000 / density) ** 0.5
    return np.minimum(diffusion + brush + hit, 1)

def caught(size, humidity, drop=0.5e-3, rain=0.2094e-3, layer=1000.0,
           density=1000):  # share of the particles in the layer
    if not 0 <= humidity <= 1:
        raise ValueError("needs humidity from 0 to 1, such as 0.7")
    count = rain / (np.pi / 6 * drop**3)  # raindrops per m2, constant
    fallen = (np.arange(2000) + 0.5) / 2000 * layer  # m fallen
    if humidity < 1:
        reach = vanishing_fall(humidity)
        left = np.interp(np.interp(drop, DROPS, reach) - fallen, reach,
                         DROPS, left=0)  # diameter, 0 once gone
    else:
        left = np.full_like(fallen, drop)
    alive = left > DROPS[0]
    swept = np.zeros_like(fallen)
    swept[alive] = np.pi / 4 * left[alive] ** 2 * collection(
        size, left[alive], density)
    return np.mean(1 - np.exp(-count * swept))  # average over the layer

print("particle  0.5 mm: E  0.209 mm rain | 1 mm: E  5 mm rain"
      " | shrinking 0.5 mm: RH 90%  70%")
for um in (.01, .1, .5, 10):
    size = um * 1e-6
    print(f"{um:5} um{collection(size, 0.5e-3):10.2g}{caught(size, 1):15.3%}"
          f"{collection(size, 1e-3):11.2g}{caught(size, 1, 1e-3, 5e-3):12.2%}"
          f"{caught(size, .9):27.3%}{caught(size, .7):7.2%}")
```

```text
particle  0.5 mm: E  0.209 mm rain | 1 mm: E  5 mm rain | shrinking 0.5 mm: RH 90%  70%
 0.01 um     0.013         0.837%     0.0067       4.87%                     0.744%  0.38%
  0.1 um    0.0011         0.069%    0.00056       0.42%                     0.061%  0.03%
  0.5 um    0.0004         0.025%     0.0002       0.15%                     0.022%  0.01%
   10 um      0.71        36.084%        0.7      99.48%                    29.196% 13.03%
```

</details>

### Does open air agree?

<a id="theory-6.4.3-p8"></a>
Not for small particles. For diameters of 0.1 to 3 µm, most formulas give loss rates 10 to 100 times lower than field studies report. One experiment let natural rain fall through a wind-sheltered chamber of artificial particles, 0.23 to 2.16 µm wide, and there the loss did agree with theory [[12]](#wang "Wang et al. (2010) · pp. 5694–5695 and Fig. 8 · Loss rates by particle diameter from field studies, theory and the sheltered experiment of Sparmacher et al. (1993), which we read only as plotted there."). So the formulas hold for that shelter and those sizes. Outdoors, at least two explanations remain. Drops may catch more than the formulas say, for example because of electric charge. Or fresh air may replace what the rain fell through, as [the example of air replacement in §V.4.2](../dynamics/precipitation-attribution.md#theory-14.2.1-p3) shows for one city. A decline in open air cannot tell them apart by itself.

<a id="theory-6.4.3-p10"></a>
Our tracer could not evaporate. What happens to a cloud product that can?

<a id="theory-6.4.4"></a>
## 6.4.4 Aqueous organic products after cloud evaporation

<a id="theory-6.4.4-p1"></a>
Chemistry in cloud water can turn dissolved organic molecules into acids, among them formic, acetic and oxalic acid [[13]](#petters "Petters et al. (2020) · accepted manuscript, p. 10, Fig. 1 · Products of pyruvic acid and OH in water."). Will they become particle mass when the drop dries? That depends on how much is in the drop to begin with and how much of that stays.

<a id="theory-6.4.4-p2"></a>
Some of it never settles in the water. In a cloud with 0.42 g m⁻³ of water, as ours has, but at 298 K and pH 4.5, we calculate that 38% of formic acid is in the drops at equilibrium. For acetic acid it is 6%, and for oxalic acid more than 99.99% [[14]](#sander "Sander (2023) · pp. 11457, 11458 and 11473, Table A3.7 · Henry's law constants of formic, acetic and oxalic acid, from the evaluation of Burkholder et al. (2019). The shares are our calculation."). At the 283 K of our two columns the first two would be 63% and 16%. As the water shrinks, more of them returns to the gas.

<details class="theory-proof">
<summary>Show the calculation · How much of an acid is in the drops</summary>

<a id="theory-6.4.4-p20"></a>
This is the share of [Equation 2.5.1.2](../chemistry/aqueous-chemistry.md#theory-2.5.1-eq2), with the ionized acid counted as in [Equation 2.5.2.2](../chemistry/aqueous-chemistry.md#theory-2.5.2-eq2). Let $x$ be the ratio of dissolved to gaseous acid in a volume of air. It grows with the effective Henry's law constant $H_\text{eff}$, in mol per liter of water per atm, which counts the ionized acid as well as the neutral one. Here $H$ is the constant for the neutral acid, $K_\text{a}$ its dissociation constant, unrelated to the conductivity $K$ of Section 6.4.2, and $[\mathrm{H^+}]$ the acidity, both in mol per liter. $R=0.08206$ L atm mol⁻¹ K⁻¹ is the gas constant, $T$ the temperature, $L$ the liquid water content, 0.42 g m⁻³, and $\rho_\text{w}$ the density of water, 10⁶ g m⁻³, so $L/\rho_\text{w}=4.2\times10^{-7}$, the $\varphi$ of Section 2.5.

<a id="theory-6.4.4-eq1" tabindex="-1"></a>
[Equation 6.4.4.1](#theory-6.4.4-eq1) · Share of an acid in cloud drops

$$
H_\text{eff}=H\left(1+\frac{K_\text{a}}{[\mathrm{H^+}]}\right),
\qquad
x=H_\text{eff}\,R\,T\,\frac{L}{\rho_\text{w}},
\qquad
\text{share in drops}=\frac{x}{1+x}.
$$

<a id="theory-6.4.4-p21"></a>
For formic acid, $H=8.9\times10^3$ and $K_\text{a}=1.8\times10^{-4}$ [[2]](#sp "Seinfeld & Pandis (2016) · p. 283 and Table 7A.1 · Dissociation constant of formic acid. We do not use the Henry's law constants printed there, which are about ten times smaller than the evaluated ones."). At pH 4.5 that gives $H_\text{eff}=6.0\times10^4$, $x=0.61$ and a share of 0.38. For acetic acid, $H=4.1\times10^3$ and $K_\text{a}=1.7\times10^{-5}$ give $x=0.065$ and a share of 0.06. Oxalic acid can ionize twice, which adds the term $K_\text{a1}K_\text{a2}/[\mathrm{H^+}]^2$ inside the bracket. With $H=6.2\times10^8$, $K_\text{a1}=0.059$ and $K_\text{a2}=6.5\times10^{-5}$, its $H_\text{eff}$ is $3.5\times10^{12}$. At another temperature, multiply $H$ by $e^{B(1/T-1/298.15)}$, where the same table gives $B=6100$ K for formic acid and 6200 K for acetic acid. At 283.15 K both factors are about 3.0. We leave $K_\text{a}$ unchanged. The answer also depends on acidity. At pH 5.5 and 298 K the share of formic acid is 0.84.

</details>

### What is left on the dried particle?

<a id="theory-6.4.4-p3"></a>
Being dissolved is not the same as staying. While there is water, oxalic acid hardly leaves it. Once the water is gone, the dry acid can evaporate by itself, unless a partner holds it as a salt. In one laboratory study, solution drops 18 µm in diameter fell through nearly dry air for 6 s, and the particles they left were sized [[15]](#ortiz "Ortiz-Montalvo (2013) · pp. 55–56 and 96–99 for the method, p. 77, Table 2-2, p. 87, Fig. 2-7, and p. 205 · Drops of 18.3 micrometers, 6 s, relative humidity 10–13%. The ratio of 22 is the ratio of the two slopes in Fig. 2-7. The thesis leaves unclear whether that plot shows volume or the cube of diameter. That could halve the share for oxalic acid and does not change the ratio.").

| Dissolved in the drop | Left on the particle after 6 s |
| --- | --- |
| Acetic acid | about 1% |
| Oxalic acid | roughly a tenth |
| Ammonium oxalate | essentially all |

<a id="theory-6.4.4-p4"></a>
The last two held the same carbon as oxalate and dried in the same way. With ammonium beside it, the residue had about 22 times the volume. The shares are rough, since they rest on optical sizes. For the ammonium salt the study even reports more left than was dissolved. The factor of 22 is firmer, but it compares volumes, not carbon.

<a id="theory-6.4.4-p5"></a>
These are not constants of the molecule. Another study, with a similar dryer and drops of 35 µm, saw no loss of oxalic acid [[13]](#petters "Petters et al. (2020) · accepted manuscript, pp. 6–8 and 10–11, Fig. 2B · Drops of 35 micrometers, 4.9 s, relative humidity 10–13%. Formic and acetic acid left almost nothing. Oxalic acid’s result is stated on p. 10 and not plotted."). A larger residue may lose a smaller share in a few seconds. We found no measurement at the humidity of a cloud edge over many minutes.

### Does the added particle mass last?

<a id="theory-6.4.4-p6"></a>
In a chamber it did not. A cloud of about 12 min formed in air with reacting isoprene, a gas that plants emit, and particle mass rose by 8.0 µg m⁻³. After the cloud evaporated, only about 0.6 was left within 25 to 35 min, similar to runs without a cloud [[16]](#breg "Brégonzio-Rozier et al. (2016) · pp. 1751–1753, Fig. 1 and Table 3, and p. 1756 · Dried particle mass during and after a cloud in a 4.2 cubic meter steel chamber. The authors infer that vapor went to the walls."). These samples were dried first, so the loss is not water. The authors conclude that the material evaporated and stuck to the walls. That is an inference. Outdoors there are no walls, but mixing with cleaner air can also draw vapor off particles.

### Put it in the budget

<a id="theory-6.4.4-p7"></a>
An amount formed in water is not yet particle mass. When a drop dries, the mass that its residue gains from a product is

<a id="theory-6.4.4-eq2"></a>
[Equation 6.4.4.2](#theory-6.4.4-eq2) · Particle mass gained from a product

$$
\text{particle mass gained}=\text{mass formed in that drop}\times\text{share that stays}.
$$

<a id="theory-6.4.4-p12"></a>
Count the share from all that formed, and name the time. If 40 of 100 units are still in the water when the last of it goes, and a tenth of those survive the next minute, the share after that minute is 4%.

<a id="theory-6.4.4-p8"></a>
For sulfate the share is close to 1. For one organic product in cloud, we found no measured value. The chamber cannot supply it. It tracked the total mass of dried particles during and after the cloud, and never how much of each product the drops had made. A product that evaporates also escapes our rule for rain. Part of it can return to the air as gas even when the drop lands.

### Back to the two columns

<a id="theory-6.4.4-p9"></a>
When do clouds remove particles, and when do they return them? Our two clouds took up the same 1.6 mg m⁻² of salt and sent half of it down in 0.5 mm drops, through 1 km of still air. At RH 90% all of that half, 0.8 mg, reached the ground. At RH 70% none did, and the column kept all its mass. Merging had already joined half of the drop-forming particles in both. What the rain caught below the cloud shared the fate of its drops. Drops of 1 mm would have landed in both. In the mixed rain of Figure 6.4.2.1 at 10 °C and RH 70%, if every drop starts equally salty, 88% of the salt lands and 56% of the water. All this holds for salt that cannot evaporate, in drops that stay whole. An acid such as acetic can escape even from a drop that lands.

> Rain removes only what reaches the ground in a drop. Water leaves a drop all the way down, while salt waits until the drop is gone. So ask whether the drop survives its fall, and count particle mass and particle number separately.

<a id="theory-6.4.4-p10"></a>
The dry column ended with some of its tracer in particles about 6.5 µm wide, already falling by themselves. With no rain at all, how does a surface take particles and gases from the air, and what resists? Return to [dry deposition in Part I](dry-deposition.md#theory-6.5) for that comparison. Now suppose we deliberately make ice in a cloud. [Does more snow reach the ground](cloud-modification-electrification.md#theory-6.6)?

### What was measured?

<a id="theory-6.4.4-p11"></a>
The table keeps what the studies in this section measured apart from what we or their authors infer.

| Study | Measured | Inferred or missing |
| --- | --- | --- |
| Drying cloud, two stations | Water, drop count, and sodium and non-sea-salt sulfate in drops per volume of air | That vanished drops freed the missing sulfate as particles. Nothing about rain |
| Cloud droplets dried on a film | Two or more pieces from about 30% | That free drops do the same |
| Hill cloud in England | 2.2 µg m⁻³ more sulfate downwind | That the cloud made it. No uncertainty given |
| Hill cloud in Germany | 30 to 40% less particle mass downwind | Why it was lost |
| Rain in Beijing | Rain depth, rain chemistry and particles at the ground | Where the deposit entered the rain, and how much air flowed through |
| Rain through a sheltered chamber | Loss by particle size, close to theory | Why loss outdoors is faster, whether through extra capture or new air |
| Acid drops dried for 5 to 6 s | Size of the particles left | The share of acid left. Nothing at the humidity of a cloud edge |
| Isoprene cloud in a chamber | Total mass concentration of dried particles, during and after the cloud | Which products left, and that they went to the walls |

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="lm"></a>
[1] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds: From the Microscale to Climate*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). p. 94, Table 3.1, p. 193, Fig. 6.10, p. 194, p. 198, and p. 269, Eqs. 8.61–8.62. Return to [what counts as removal](#theory-6.4.1-p2), [the Hoppel minimum](#theory-6.4.2-p1), [the old measurements](#theory-6.4.2-p35), [ventilation](#theory-6.4.2-p21), [the latent heat](#theory-6.4.2-p25) or [radius and diameter](#theory-6.4.3-p4).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). p. 283 and Table 7A.1, pp. 736–737, Eqs. 17.75–17.76, pp. 739–740, Eqs. 17.44 and 17.54, p. 750, Eq. 17.99, pp. 856–857, Fig. 20.1, p. 870, and p. 871, Eqs. 20.53–20.54. The collection efficiency is attributed there to W. G. N. Slinn (1983), which we did not read. Return to [wet deposition](#theory-6.4.1-p2), [shares in drops](#theory-6.4.1-p7), [the mixture of drops](#theory-6.4.2-p15), [the air properties](#theory-6.4.2-p25), [solutes that leave](#theory-6.4.2-p19), [the gap](#theory-6.4.3-p3), [the capture figure](#theory-6.4.3-p11), [the capture formula](#theory-6.4.3-p20) or [formic acid](#theory-6.4.4-p21).

<a id="wh"></a>
[3] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 260–262. Return to [processed particles](#theory-6.4.1-p2).

<a id="xu"></a>
[4] Danhui Xu, Baozhu Ge, Xueshun Chen, Yele Sun and others (2019). “Multi-method determination of the below-cloud wet scavenging coefficients of aerosols in Beijing, China.” *Atmospheric Chemistry and Physics* 19, 15569–15581. [doi:10.5194/acp-19-15569-2019](https://doi.org/10.5194/acp-19-15569-2019). pp. 15571 and 15573. [Return to the storm in Beijing](#theory-6.4.1-p3).

<a id="bower"></a>
[5] K. N. Bower, T. W. Choularton, M. W. Gallagher, R. N. Colvile and others (1997). “Observations and modelling of the processing of aerosol by a hill cap cloud.” *Atmospheric Environment* 31(16), 2527–2543. [doi:10.1016/S1352-2310(96)00317-2](https://doi.org/10.1016/S1352-2310%2896%2900317-2). p. 2537. [Return to the hill clouds](#theory-6.4.1-p11).

<a id="feb"></a>
[6] E. Brüggemann, T. Gnauk, S. Mertes, K. Acker and others (2005). “Schmücke hill cap cloud and valley stations aerosol characterisation during FEBUKO (I): Particle size distribution, mass, and main components.” *Atmospheric Environment* 39, 4291–4303. [doi:10.1016/j.atmosenv.2005.02.013](https://doi.org/10.1016/j.atmosenv.2005.02.013). pp. 4293 and 4301. [Return to the hill clouds](#theory-6.4.1-p11).

<a id="mm84"></a>
[7] Masataka Murakami and Choji Magono (1984). “Relationship between the size of cloud droplets and their residual particles.” *Journal of the Meteorological Society of Japan* 62(4), 696–701. [doi:10.2151/jmsj1965.62.4_696](https://doi.org/10.2151/jmsj1965.62.4_696). p. 700 and Fig. 7. [Return to the residues](#theory-6.4.2-p2).

<a id="bruine"></a>
[8] Marco de Bruine, Maarten Krol, Twan van Noije, Philippe Le Sager and Thomas Röckmann (2018). “The impact of precipitation evaporation on the atmospheric aerosol distribution in EC-Earth v3.2.0.” *Geoscientific Model Development* 11, 1443–1465. [doi:10.5194/gmd-11-1443-2018](https://doi.org/10.5194/gmd-11-1443-2018). p. 1448, §§3.2.1–3.2.2, Eq. 4 and Fig. 2. Return to [the residues](#theory-6.4.2-p2) or [the mixed rain](#theory-6.4.2-p15).

<a id="smith"></a>
[9] Robert J. List, ed. (1949). *Smithsonian Meteorological Tables*, 6th rev. ed. Smithsonian Miscellaneous Collections 114. p. 396, Table 114, and p. 399, Table 117. Return to [the evaporation rate](#theory-6.4.2-p35) or [the fall speeds](#theory-6.4.2-p22).

<a id="disdro"></a>
[10] Gionata Ghiggi, Kim Candolfi, Anne-Claire Billault-Roux, Régis Longchamp and others (2026). “disdrodb: an open-source Python package for standardized processing, sharing, and analysis of disdrometer data.” *Atmospheric Measurement Techniques* 19, 4943–4987. [doi:10.5194/amt-19-4943-2026](https://doi.org/10.5194/amt-19-4943-2026). Appendix B, Eq. B1. [Return to the density correction](#theory-6.4.2-p22).

<a id="pahl"></a>
[11] S. Pahl, P. Winkler, B. G. Arends, G. P. A. Kos and others (1997). “Vertical gradients of dissolved chemical constituents in evaporating clouds.” *Atmospheric Environment* 31(16), 2577–2588. [doi:10.1016/S1352-2310(96)00285-3](https://doi.org/10.1016/S1352-2310%2896%2900285-3). pp. 2579–2585, Figs. 3–6. [Return to the two nights](#theory-6.4.2-p28).

<a id="wang"></a>
[12] X. Wang, L. Zhang and M. D. Moran (2010). “Uncertainty assessment of current size-resolved parameterizations for below-cloud particle scavenging by rain.” *Atmospheric Chemistry and Physics* 10, 5685–5705. [doi:10.5194/acp-10-5685-2010](https://doi.org/10.5194/acp-10-5685-2010). pp. 5694–5695, Fig. 8. [Return to the open air](#theory-6.4.3-p8).

<a id="petters"></a>
[13] Sarah S. Petters, Thomas G. Hilditch, Sophie Tomaz, Rachael E. H. Miles, Jonathan P. Reid and Barbara J. Turpin (2020). “Volatility change during droplet evaporation of pyruvic acid.” *ACS Earth and Space Chemistry* 4, 741–749. [doi:10.1021/acsearthspacechem.0c00044](https://doi.org/10.1021/acsearthspacechem.0c00044). Accepted manuscript, pp. 6–8 and 10–11, Figs. 1 and 2B. Return to [the acids](#theory-6.4.4-p1) or [the larger drops](#theory-6.4.4-p5).

<a id="sander"></a>
[14] Rolf Sander (2023). “Compilation of Henry's law constants (version 5.0.0) for water as solvent.” *Atmospheric Chemistry and Physics* 23, 10901–12440. [doi:10.5194/acp-23-10901-2023](https://doi.org/10.5194/acp-23-10901-2023). pp. 11457, 11458 and 11473, Table A3.7. The dissociation constant of acetic acid is that of Serjeant and Dempsey (1979) as listed by PubChem, and those of oxalic acid are on p. 64 of [14]. [Return to the shares in drops](#theory-6.4.4-p2).

<a id="ortiz"></a>
[15] Diana L. Ortiz-Montalvo (2013). *Quantifying Secondary Organic Aerosol (SOA) Formed through Cloud Chemistry and Cloud Droplet Evaporation*. PhD thesis, Rutgers University. [doi:10.7282/T39885MT](https://doi.org/10.7282/T39885MT). pp. 55–56, p. 77, Table 2-2, p. 87, Fig. 2-7, pp. 96–99, and p. 205. [Return to the dried particles](#theory-6.4.4-p3).

<a id="breg"></a>
[16] L. Brégonzio-Rozier, C. Giorio, F. Siekmann, E. Pangui and others (2016). “Secondary organic aerosol formation from isoprene photooxidation during cloud condensation–evaporation cycles.” *Atmospheric Chemistry and Physics* 16, 1747–1760. [doi:10.5194/acp-16-1747-2016](https://doi.org/10.5194/acp-16-1747-2016). pp. 1751–1753, Fig. 1 and Table 3, and p. 1756. [Return to the chamber](#theory-6.4.4-p6).
