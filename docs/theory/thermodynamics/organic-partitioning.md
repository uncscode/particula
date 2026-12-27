---
theorySection: true
theorySymbols:
  C: local-organic-mass-concentration@theory-4.3.1-p2
  k: local-adsorption-coefficient@theory-4.3.1-p2
  A: local-particle-area-concentration@theory-4.3.1-p2
  M: local-absorbing-organic-mass@theory-4.3.1-p4
  θ: local-surface-coverage@theory-4.3.1-p9
  b: local-adsorption-constant@theory-4.3.1-p9
  Γ: local-full-layer-mass@theory-4.3.1-p9
  F: local-condensed-fraction@theory-4.3.2-p3
  B: local-absorbing-seed-mass@theory-4.3.2-p9
  p: local-partial-pressure@theory-4.3.2-p5
  x: local-mole-fraction@theory-4.3.2-p5
  γ: local-activity-coefficient@theory-4.3.2-p5
  R: local-molar-gas-constant@theory-4.3.2-p5
  T: local-temperature@theory-4.3.2-p5
  W: local-molar-mass@theory-4.3.2-p6
  s: local-seed-and-total-excess@theory-4.3.2-p15
  i: local-volatility-class@theory-4.3.3-p1
description: Find out why organic particle mass falls by more than half when hazy air mixes with an equal volume of clean air, then calculate how several compounds share one absorbing liquid.
---

# 4.3 Organic aerosol partitioning

<a id="theory-4.3"></a>
<a id="theory-4.3-fig1"></a>
![Three equal volumes of air hold 5.0, 2.5 and 1.8 µg/m³ of particles. Mixing in clean air halves the number of drops per cubic meter. Evaporation then shrinks each drop. Seed that cannot evaporate makes up 2, 1 and 1 µg/m³.](../../images/organic-partitioning/toc.svg)

<a id="theory-4.3-p1"></a>
Hazy air holds 5.00 µg of organic liquid in each cubic meter, as small drops. Mix it with an equal volume of clean air at the same temperature and pressure. Thinning alone would leave 2.50. Why does the mass fall to 1.79? Clean air also thins the vapor around the drops, so part of each drop evaporates. Every mass here is calculated, per cubic meter of the air at that moment, or *current air*. The bars in the picture show amounts, not layers. We leave out water and losses to walls.

<a id="theory-4.3-p2"></a>
Each drop is a mixture. Of the 5.00, 2.00 is a liquid that never evaporates, which we call the *seed*. The other 3.00 is a compound, dissolved in the seed, that can evaporate. The air holds 3.00 more of it as vapor, just enough for molecules to return to the drops as fast as they leave. Imagine mixing the air before any compound can move. The vapor is halved to 1.50, but each drop is as it was. Molecules leave as fast as before and only half as many return, so the compound evaporates. The loss stops when the vapor held matches the vapor needed. We call that state *balance*, or equilibrium.

## Knowledge graph

<a id="theory-4.3-fig2"></a>
<img src="../../images/organic-partitioning/graph.svg" width="360" alt="Concept map of when a compound evaporates from a particle. The center compares two levels on one vapor scale, in micrograms per cubic meter of current air. Just after mixing with an equal volume of clean air, the air holds 1.5, down from 3.0. The particle still needs 3.0 for balance, because its liquid is still 60 percent compound and so needs 60 percent of the effective saturation concentration C*, which is 5. The air holds less than needed, so the compound evaporates until both levels meet at 2.21. Clean air halves the vapor held and does not change C* at the same temperature. A higher C* raises the vapor needed, and warming raises C*. Thick arrows form a loop. A vapor shortfall removes some of the condensed compound and a surplus adds to it. The condensed compound is part of the absorbing liquid. Evaporation lowers the compound’s share of the liquid from 60 to 44 percent, so the vapor needed falls. The liquid shrinks too, and a smaller liquid keeps the need higher than a fixed amount of liquid would, so more evaporates. The condensed compound falls from 1.5 to 0.79 and absorbing liquid from 2.5 to 1.79. Seed mixes in and adds to the liquid. Dust stays solid and does not. In a side branch, seed or dust offers surface to a film that trades vapor with the air. Clean air shrinks the film too. Values are calculated, and symbols are illustrative.">

<a id="theory-4.3-p3"></a>
Start with the two columns, in µg/m³ of current air. The left one is the vapor the air holds. Mixing halves it, from 3.0 to 1.5. The right one is the vapor the liquid needs for balance. It depends on the compound’s *effective saturation concentration* $C^*$, here 5. In this example every molecule has the same mass and attracts all its neighbors alike (an *ideal liquid* of equal molar masses), so $C^*$ is the vapor needed over the pure compound, and a share of the mass is also a share of the molecules. The liquid is still 60% compound (orange diamonds, with seed as teal squares), so it needs 60% of 5, or 3.0. As the compound evaporates, its share of the liquid falls, and so does the vapor needed. The loss stops when both columns meet at 2.21, with the share at 44% and 0.79 of the compound still condensed.

<a id="theory-4.3-p4"></a>
The thick arrows show why so much is lost. What evaporates was part of the liquid, so the liquid shrinks, and each loss lowers the share by less than it would in a fixed amount of liquid. If the liquid could be held at 2.50, the loss would stop at 1.00 condensed and not 0.79.

<a id="theory-4.3-p5"></a>
The seed adds to the liquid because the compound mixes with it. Dust offers just a surface, where a film can form. Clean air makes a film evaporate too. Can the size of the loss tell a film from a mixture? [Section 4.3.1](#theory-4.3.1-p5) tests that.

<a id="theory-4.3.1"></a>
## 4.3.1 Adsorption and absorption

<a id="theory-4.3.1-p1"></a>
[Section 4.2](nonideal-mixtures.md#theory-4.2.5-p7) asked how much of each compound a particle will hold when its molecules can also move to the air. In *adsorption* molecules stick to a surface as a film. In *absorption* they mix into a liquid. Which matters, the particles’ area or their mass? In our haze a film hardly counts, as we estimate below.

<a id="theory-4.3.1-p2"></a>
Take the film first. Let $C_\text{g}$ be the compound’s mass as vapor (g for gas) and $C_\text{p}$ its mass on or in the particles, both per cubic meter of current air. Let $A$ be the particles’ surface area, also per volume of air. While molecules cover little of the surface they rarely compete for places, and the film grows in proportion to both the vapor and the area [[1]](#majewski "Majewski & Capel (1995) · p. 126, Eq. 1 · Particle-bound fraction from aerosol surface area. We restate it as a ratio of particle to gas. The sparse-film condition follows from our derivation below.").

<a id="theory-4.3.1-eq1"></a>
[Equation 4.3.1.1](#theory-4.3.1-eq1)

$$
\frac{C_\text{p}}{C_\text{g}}=kA\qquad\text{(sparse film)} .
$$

<a id="theory-4.3.1-p3"></a>
The coefficient $k$ depends on the compound, the surface and the temperature. It has units of length, because $A$ is an area per volume.

<a id="theory-4.3.1-p4"></a>
In a liquid, dissolved molecules spread through the whole volume, so its amount counts. Let $M$ be the mass of organic liquid that the compound can dissolve in, per volume of current air. **In §4.1 $M$ was a molar mass. Here it is this *absorbing mass*, and molar mass becomes $W$.** It includes the seed, if the seed mixes in, and whatever has already condensed. It leaves out anything the compound cannot enter, such as mineral dust or solid salt [[2]](#kroll "Kroll & Seinfeld (2005) · p. 4160, Eq. 4 and following text · Initial absorbing mass excludes inert mass such as solid ammonium sulfate. Mineral dust is our example."). For a liquid of given composition, $C_\text{p}/C_\text{g}$ is proportional to $M$. The table compares balances at one temperature, for the same surface and $C^*$.

| Change to the particles | Sparse film, $C_\text{p}/C_\text{g}$ | Mixture, $C_\text{p}/C_\text{g}$ |
| --- | --- | --- |
| Same mass and density, spheres of half the diameter | doubles | unchanged |
| Same area, twice the liquid | unchanged | doubles |
| Equal volume of clean air added, after a new balance is reached | halves | halves, and falls further if the liquid loses mass |

<a id="theory-4.3.1-p5"></a>
This table is a model, not data, and it neglects the [curvature of very small drops](vapor-pressure.md#theory-4.1.3-eq1). Its last row suggests a test. Add an equal volume of clean air, wait for the new balance, and see how far $C_\text{p}/C_\text{g}$ has fallen. A single layer whose molecules do not attract one another keeps [more than half](#theory-4.3.1-p12) of its old ratio. A liquid with constant $C^*$ keeps half at most. In our calculated haze the ratio falls from 3.00/3.00 = 1.00 to 0.79/2.21 = 0.36, because the liquid itself loses mass.

<a id="theory-4.3.1-p6"></a>
So a ratio clearly below half rules out that simple film, and one clearly above half rules out that simple liquid. Near half, both remain, because a sparse film and a trace compound in a liquid that does not itself evaporate each give about half. Neither rule covers every film or every liquid. If the molecules attract one another or build several layers, a film can fall below half. If $C^*$ falls on dilution, a liquid can stay above it.

<a id="theory-4.3.1-p7"></a>
The test needs one compound at constant temperature. A second test is to change the particle size at fixed mass. None of the studies we checked varies area and organic mass independently. One that compared a solid salt with an oily liquid changed material and temperature too [[3]](#liang "Liang (1997) · Dissertation, pp. 71 and 76, Tables 4.3 and 4.5 · Uptake on solid ammonium sulfate at 32 °C and in liquid dioctyl phthalate at 36 °C. The derivation below compares them.").

<a id="theory-4.3.1-p8"></a>
To estimate a film, put 2 µg/m³ of solid spheres in place of the seed, 200 nm in diameter, with a density of 1,000 kg/m³. Their area would be $6\times10^{-5}$ m² per cubic meter of air. If each molecule covers 0.5 nm² and the molar mass is 200 g/mol, a complete single layer would hold about 0.04 µg/m³. The haze has 3.00 condensed, far more than a single layer on these spheres could take. So we follow the liquid. How much vapor does it need?

<details class="theory-proof">
<summary>Show full derivation · When a film is proportional to area</summary>

<a id="theory-4.3.1-p9"></a>
Let $\theta$ be the *coverage*, the filled share of the places in a single layer. The Langmuir model describes a single layer [[4]](#tb "Topping & Bane, eds. (2022) · p. 34, Eq. 2.1 · Langmuir isotherm for a single layer. We replace pressure with mass per volume of air."). We take every place to attract a molecule equally, whether or not its neighbors are filled. At fixed temperature, let $b$ be the adsorption constant, in m³ of air per µg of vapor. A full layer holds the mass $\Gamma$ per area of surface.

<a id="theory-4.3.1-eq2" tabindex="-1"></a>
[Equation 4.3.1.2](#theory-4.3.1-eq2) · Coverage and film mass

$$
\begin{aligned}
\theta&=\frac{bC_\text{g}}{1+bC_\text{g}}, \\[4pt]
C_\text{p}&=\theta\,\Gamma A .
\end{aligned}
$$

<a id="theory-4.3.1-p10"></a>
Divide the film mass by $C_\text{g}$. When $bC_\text{g}$ is much less than 1, the denominator is close to 1.

<a id="theory-4.3.1-eq3" tabindex="-1"></a>
[Equation 4.3.1.3](#theory-4.3.1-eq3) · Sparse limit

$$
\begin{aligned}
\frac{C_\text{p}}{C_\text{g}}&=\frac{b\,\Gamma A}{1+bC_\text{g}} \\[4pt]
&\approx b\,\Gamma A .
\end{aligned}
$$

<a id="theory-4.3.1-p11"></a>
So $k=b\,\Gamma$. The straight-line law is too high by the fraction $bC_\text{g}=\theta/(1-\theta)$, which is 11% at a coverage of 0.10 and 100% at 0.50. At large $C_\text{g}$ the film mass levels off at $\Gamma A$. For the spheres above, one molecule of 200 g/mol on each 0.5 nm² gives $\Gamma=664$ µg per square meter. Multiply by $A=6\times10^{-5}$ m² per cubic meter of air to get 0.040 µg/m³. Smaller spheres of the same total mass would have more area and room for more. Real films can also build further layers, which this model omits.

<a id="theory-4.3.1-p12"></a>
**How far can clean air lower the ratio?** Add an equal volume of clean air at constant temperature. The area $A$ and the total $C_\text{g}+C_\text{p}$ are both halved. Suppose $C_\text{g}$ did not fall. Then the coverage would not fall either, and the film would keep at least half its old mass per volume of air. With all of the old vapor besides, the sum would exceed the halved total. So $C_\text{g}$ must fall. In [Equation 4.3.1.3](#theory-4.3.1-eq3) the numerator $b\,\Gamma A$ is then exactly halved, while the denominator $1+bC_\text{g}$ gets smaller. The ratio therefore stays above half its old value, and comes close to half only when the film is sparse. This rests on a constant $b$. If molecules in the film attract one another, $b$ is larger at high coverage. It then drops on dilution too, and the ratio can fall below half.

<a id="theory-4.3.1-p13"></a>
**Why does the liquid keep half at most?** For a liquid with constant $C^*$ the ratio is $M/C^*$, by [Equation 4.3.2.1](#theory-4.3.2-eq1) in the next part, so it falls exactly as $M$ does. Mixing alone halves $M$ and leaves every compound with half the vapor the liquid needs. Evaporation can then only lower $M$ further. The ratio stays close to half when hardly any of the liquid can evaporate.

<a id="theory-4.3.1-p14"></a>
**What did one comparison find?** One study compared uptake on solid ammonium sulfate at 32 °C, assumed to be adsorption, with uptake in an oily liquid at 36 °C. On both, compounds with lower vapor pressure favored the particles in almost the same proportion, so that trend does not identify the mechanism [[3]](#liang "Liang (1997) · Dissertation, p. 27, slopes expected near −1 for either mechanism, p. 72, Table 4.4, measured slopes from −0.96 to −1.09, and Tables 4.3 and 4.5, pp. 71 and 76, uptake on ammonium sulfate and in dioctyl phthalate. The comparison at equal vapor pressure is ours, and for three compounds it extends the salt line beyond its data."). From its tables we calculate a second comparison. At the same vapor pressure of the pure liquid and the same amount in the gas, the oily liquid held about two to nine times as much per gram as the fitted line gives for the salt. But material, phase, area and temperature all differed, so this does not isolate the mechanism either.

</details>

<a id="theory-4.3.2"></a>
## 4.3.2 Volatility and phase fractions

### How much vapor the liquid needs

<a id="theory-4.3.2-p1"></a>
Take an [ideal mixture](nonideal-mixtures.md#theory-4.2.1-p4) of equal molar masses with a flat surface. A compound that makes up 60% of it needs 60% of $C^*$, here 5 µg per cubic meter of air. So our haze needs 0.60 × 5 = 3.00 µg/m³ of vapor, which is what the air holds. For any share [[5]](#sp "Seinfeld & Pandis (2016) · p. 590, Eqs. 14.39–14.43 · Gas concentration over an absorbing organic mixture, the effective saturation concentration and the condensed fraction.") [[6]](#seinfeldpankow "Seinfeld & Pankow (2003) · pp. 126–127, Eqs. 1–4 · The absorptive partitioning relation, credited to Pankow (1994), with the number-mean molar mass of the absorbing phase."),

<a id="theory-4.3.2-eq1"></a>
[Equation 4.3.2.1](#theory-4.3.2-eq1)

$$
C_\text{g}=\frac{C_\text{p}}{M}\,C^* .
$$

<a id="theory-4.3.2-p2"></a>
A low $C^*$ means low volatility. It is not the vapor in the air, here 3.00. (In §4.2 a star marked the pure liquid. Here it marks this effective value.) It changes if the molecules differ in mass or attract unequally, as the [derivation below](#theory-4.3.2-eq5) shows.

<a id="theory-4.3.2-p3"></a>
Call the compound’s total $C$, vapor plus condensed, so $C=C_\text{g}+C_\text{p}$. Put $C_\text{g}=C-C_\text{p}$ into [Equation 4.3.2.1](#theory-4.3.2-eq1) and solve for $C_\text{p}/C$. This is the *condensed fraction*

<a id="theory-4.3.2-eq2"></a>
[Equation 4.3.2.2](#theory-4.3.2-eq2)

$$
F=\frac{C_\text{p}}{C}=\frac{M}{M+C^*} .
$$

<a id="theory-4.3.2-p4"></a>
Half is condensed when $M=C^*$, as in our haze, where both are 5. If a compound is present only as a trace, $M$ is fixed by the rest of the liquid, and $F$ is the same however much of the trace there is. When a smoke plume mixes with background air, [which material counts toward the absorbing mass](../dynamics/smoke-aging.md#theory-13.3.2-p5)?

<details class="theory-proof">
<summary>Show full derivation · C* from equal chemical potential</summary>

<a id="theory-4.3.2-p5"></a>
Follow one compound in a liquid of any composition. At temperature $T$ and with the molar gas constant $R$, measure its chemical potential from its own flat, pure liquid, marked with a degree sign. In §4.2 a star marked that pure liquid. Here the star belongs to the effective value. Let $p$ be the compound’s partial pressure in the air, $p^\circ$ its vapor pressure over the pure liquid, $x$ its mole fraction in the mixture and $\gamma$ its [activity coefficient](nonideal-mixtures.md#theory-4.2.1-p2). Treat the vapor as an ideal gas. At balance the gas and the liquid give the compound the same chemical potential.

<a id="theory-4.3.2-eq3" tabindex="-1"></a>
[Equation 4.3.2.3](#theory-4.3.2-eq3) · Equal chemical potential

$$
\begin{aligned}
RT\ln\frac{p}{p^\circ}&=RT\ln(\gamma x), \\[4pt]
p&=\gamma x\,p^\circ .
\end{aligned}
$$

<a id="theory-4.3.2-p6"></a>
Now turn pressure and mole fraction into masses. Let $W$ be the compound’s molar mass and $\overline W$ the mean molar mass of the liquid, its mass divided by its moles, with the seed included. The ideal gas law gives the vapor mass. The liquid holds $C_\text{p}/W$ moles of the compound and $M/\overline W$ moles in all, per volume of air.

<a id="theory-4.3.2-eq4" tabindex="-1"></a>
[Equation 4.3.2.4](#theory-4.3.2-eq4) · Pressure and mole fraction as masses

$$
\begin{aligned}
C_\text{g}&=\frac{W p}{RT}, \\[4pt]
x&=\frac{C_\text{p}/W}{M/\overline W}
=\frac{C_\text{p}}{M}\,\frac{\overline W}{W} .
\end{aligned}
$$

<a id="theory-4.3.2-p7"></a>
Insert $p$ and then $x$ into the first line. The compound’s own $W$ cancels, and the mean of the liquid takes its place [[5]](#sp "Seinfeld & Pandis (2016) · p. 590, Eq. 14.41 · The mean molar mass of the absorbing phase remains after the solute’s own cancels."). The pure liquid has $\overline W=W$ and $\gamma=1$, which defines its saturation concentration $C^\circ$.

<a id="theory-4.3.2-eq5" tabindex="-1"></a>
[Equation 4.3.2.5](#theory-4.3.2-eq5) · Effective and pure saturation concentrations

$$
\begin{aligned}
C_\text{g}&=\frac{C_\text{p}}{M}\,
\underbrace{\frac{\gamma\,\overline W p^\circ}{RT}}_{C^*}, \\[4pt]
C^\circ&=\frac{W p^\circ}{RT}, \\[4pt]
C^*&=\gamma\,\frac{\overline W}{W}\,C^\circ .
\end{aligned}
$$

<a id="theory-4.3.2-p8"></a>
In our example $\gamma=1$ and all molar masses match, so $C^*=C^\circ$. For scale, at 298.15 K and 200 g/mol, $C^\circ=5$ µg/m³ corresponds to a vapor pressure of only $6.2\times10^{-5}$ Pa. Substitute $C_\text{g}=C-C_\text{p}$ into the first line and solve for $C_\text{p}/C$ to get [Equation 4.3.2.2](#theory-4.3.2-eq2).

</details>

### What condenses joins the liquid

<a id="theory-4.3.2-p9"></a>
To find the fraction we need $M$, and to find $M$ we need the fraction, so solve for both together. Call the absorbing seed $B$, per volume of current air. The liquid is the seed plus what has condensed [[2]](#kroll "Kroll & Seinfeld (2005) · p. 4160, Eqs. 4 and 8 · Mass balance with initial absorbing mass, and its closed solution for one product."):

<a id="theory-4.3.2-eq6"></a>
[Equation 4.3.2.6](#theory-4.3.2-eq6)

$$
M=B+C\,\frac{M}{M+C^*} .
$$

<a id="theory-4.3.2-p10"></a>
For the haze, $B=2$, $C=6$ and $C^*=5$, all in µg/m³. Multiplying by $M+5$ gives $M^2-3M-10=0$, or $(M-5)(M+2)=0$. A mass cannot be negative, so $M=5.00$. That puts 3.00 of the compound in the liquid and 3.00 in the air.

<a id="theory-4.3.2-p11"></a>
Now add the clean air. Seed and compound are both halved, so $B=1$ and $C=3$. But $C^*$ stays at 5, because the temperature is the same and, in an ideal liquid of equal molar masses, $C^*$ does not depend on the composition. If nothing evaporated, $M$ would be 2.50. Put that trial value into the right side of the equation and it returns $1+3\times2.50/7.50=2.00$, less than we put in. Trying 2.00 returns 1.86, less again. These are steps in a calculation, not stages in time. The value that returns itself solves $M^2+M-5=0$, and it is $M=1.79$.

<a id="theory-4.3.2-fig1"></a>
<img src="../../images/organic-partitioning/plot.svg" width="415" alt="Three plots of the absorbing mass that a trial mass implies, against that trial mass, both in micrograms per cubic meter of current air. A thin line marks where the two are equal. In the large upper plot, with absorbing seed, the solid curve for the original air crosses the line at 5.00 and the dashed curve for the diluted air crosses it at 1.79. Both crossings are equilibria. At a trial mass of 2.50 the dashed curve reads only 2.00, and a thick bar marks the 0.50 shortfall. The two small lower plots have no seed. The original-air curve crosses the line at 1.00, marked with a filled dot as the equilibrium, and at zero, marked with an open dot as unstable. The diluted-air curve lies below the line everywhere except at zero, where a filled dot marks the equilibrium.">

[**Figure 4.3.2.1.**](#theory-4.3.2-fig1) Each curve shows the absorbing mass that a trial mass $M$ implies, $B+CM/(M+C^*)$, before mixing (original air) and after (diluted air). At balance, or equilibrium, the two masses are equal (thin line). Top, mixing alone leaves $M=2.50$, but that trial (open diamond) implies only 2.00. The compound evaporates until $M=1.79$. Bottom, the same air without seed. Filled dots mark the equilibria. The open circle is unstable, because a trace of liquid would grow. Masses are per cubic meter of current air. The curves are calculated.

| µg/m³ | Liquid, $M$ | Condensed, $C_\text{p}$ | Vapor, $C_\text{g}$ | Vapor needed |
| --- | ---: | ---: | ---: | ---: |
| *Per m³ of current air* | | | | |
| Before mixing | 5.00 | 3.00 | 3.00 | 3.00 |
| Mixed, before any evaporation | 2.50 | 1.50 | 1.50 | 3.00 |
| At the new balance | 1.79 | 0.79 | 2.21 | 2.21 |
| *Per m³ of original air* | | | | |
| At the new balance | 3.58 | 1.58 | 4.42 | not used |

<a id="theory-4.3.2-p12"></a>
The fall from 5.00 to 1.79 has two parts. Added air accounts for 2.50 and evaporation for 0.71. The condensed fraction falls from 50% to 26%, and $C_\text{p}/C_\text{g}$, which equals $M/C^*$, from 1.00 to 0.36. The vapor seems to fall, from 3.00 to 2.21. But each cubic meter of original air now fills two, which together hold 4.42 µg. The extra 1.42 µg left the particles.

<a id="theory-4.3.2-p13"></a>
Mixing alone changes no particle. Evaporation then takes 28% of each one’s liquid, since 1.79/2.50 is 0.72. With the same seed and total, each particle would lose only 0.5% at a $C^*$ of 0.05 µg/m³, where almost nothing leaves, and 0.6% at 500 µg/m³, where almost nothing had condensed.

<a id="theory-4.3.2-p14"></a>
The lower panels remove the seed. The compound alone needs the full $C^*$ of vapor, 5 µg/m³. Before mixing the total is 6, so 1.00 condenses. After mixing it is 3, and no liquid is left. With a seed there is no such threshold, because some of the compound always dissolves. The threshold says when a flat liquid can last, not when a new drop forms.

<details class="theory-proof">
<summary>Show full derivation · The one positive root for one compound</summary>

<a id="theory-4.3.2-p15"></a>
Multiply [Equation 4.3.2.6](#theory-4.3.2-eq6) by $M+C^*$ and collect powers of $M$. Write $s$ for the seed plus the compound’s total minus $C^*$.

<a id="theory-4.3.2-eq7" tabindex="-1"></a>
[Equation 4.3.2.7](#theory-4.3.2-eq7) · Quadratic and its physical root

$$
\begin{aligned}
s&=B+C-C^*, \\[4pt]
0&=M^2-sM-BC^*, \\[4pt]
M&=\tfrac12\left(s+\sqrt{s^2+4BC^*}\right) .
\end{aligned}
$$

<a id="theory-4.3.2-p16"></a>
The two roots multiply to $-BC^*$. With $B$ and $C^*$ both positive that is negative, so one root is positive and one is negative, and only the positive one can be a mass. Before mixing $s=3$ and $M=(3+\sqrt{49})/2=5$. After mixing $s=-1$ and $M=(-1+\sqrt{21})/2=1.7913$. Without a seed the equation becomes $M(M-s)=0$. The liquid is then $C-C^*$ if that is positive, and otherwise zero.

</details>

<a id="theory-4.3.3"></a>
## 4.3.3 Multicomponent mass balance

<a id="theory-4.3.3-p1"></a>
Real haze holds many organic compounds. Group those with similar $C^*$ into *volatility classes* and number them with $i$. Class $i$ has the total $C_i$ and the effective saturation concentration $C_i^*$, which we take as positive and constant. Anything that mixes in and never evaporates belongs in the seed. If all classes mix into one liquid, they share one $M$, and each adds to it [[4]](#tb "Topping & Bane, eds. (2022) · §2.2, pp. 37–38 and 40, Eqs. 2.5–2.12 · Total absorbing mass as a core plus the condensed part of every class.").

<a id="theory-4.3.3-eq1"></a>
[Equation 4.3.3.1](#theory-4.3.3-eq1)

$$
M=B+\sum_i C_i\,\frac{M}{M+C_i^*} .
$$

<a id="theory-4.3.3-p2"></a>
There is still one unknown. The script finds it for our haze, before and after mixing, in three steps.

1. Count as seed only what the compounds can mix into, and take each class total as vapor plus condensed.
2. When air is added, average the seed and every total by volume. Clean air divides them all by the same factor. Do not divide $C_i^*$.
3. Search for $M$ between $B$, with nothing condensed, and $B+\sum_i C_i$, with no vapor left. Without a seed, first check that a liquid can last, which takes $\sum_i C_i/C_i^*$ [above 1](#theory-4.3.3-p12).

```python
import numpy as np
from scipy.optimize import brentq

seed_mass = 2.0  # absorbs, never evaporates, µg/m³ before mixing
class_totals = np.array([6.0])  # vapor + condensed, µg/m³ before mixing
effective_saturation = np.array([5.0])  # C* of each class, µg/m³


def condensed_masses(absorbing_mass, totals):
    """Return the condensed part of each class."""
    return totals * absorbing_mass / (absorbing_mass + effective_saturation)


def mismatch(trial_mass, seed, totals):
    """Return the implied absorbing mass minus the trial mass."""
    return seed + condensed_masses(trial_mass, totals).sum() - trial_mass


print("Masses in µg/m³ of current air")
for air_volume in (1, 2):  # current air volume / original air volume
    seed = seed_mass / air_volume
    totals = class_totals / air_volume
    if seed == 0 and (totals / effective_saturation).sum() <= 1:
        absorbing_mass = 0.0  # no liquid can last
    else:
        # Without a seed, start just above zero, which also balances.
        lowest = seed if seed > 0 else 1e-9
        absorbing_mass = brentq(
            mismatch, lowest, seed + totals.sum(), args=(seed, totals)
        )
    condensed = condensed_masses(absorbing_mass, totals)
    print(f"air volume x{air_volume}: absorbing liquid {absorbing_mass:.4f}")
    vapor = totals - condensed
    print("  condensed", condensed.round(4), " vapor", vapor.round(4))
```

```text
Masses in µg/m³ of current air
air volume x1: absorbing liquid 5.0000
  condensed [3.]  vapor [3.]
air volume x2: absorbing liquid 1.7913
  condensed [0.7913]  vapor [2.2087]
```

<a id="theory-4.3.3-p3"></a>
Now add a second class that is more volatile. In the script, set `class_totals` to `np.array([6.0, 6.0])` and `effective_saturation` to `np.array([5.0, 20.0])`. Before mixing, will the particles now hold more of the first class, or less?

<a id="theory-4.3.3-p4"></a>
They hold more, 3.52 instead of 3.00 µg/m³. The second class adds 1.57, and $M$ rises from 5.00 to 7.09. The newcomers dilute the first class in the liquid, from a share of 60% to 50%. It then needs less vapor, 2.48 instead of 3.00, and condenses until the air holds just that. Clean air makes particles lose the compound by diluting the vapor. New liquid makes them gain it by diluting the compound in the particle.

<details class="theory-proof">
<summary>Show full derivation · One solution with a seed, and a threshold without one</summary>

<a id="theory-4.3.3-p5"></a>
Keep each $C_i^*$ positive and constant. Look for a solution with $M>0$ and divide [Equation 4.3.3.1](#theory-4.3.3-eq1) by $M$.

<a id="theory-4.3.3-eq2" tabindex="-1"></a>
[Equation 4.3.3.2](#theory-4.3.3-eq2) · The balance per unit of liquid

$$
1=\frac{B}{M}+\sum_i\frac{C_i}{M+C_i^*} .
$$

<a id="theory-4.3.3-p6"></a>
Every term on the right falls as $M$ grows, and their sum tends to zero. With a seed, $B/M$ makes the sum as large as we like when $M$ is small, so it passes through 1 exactly once. There is always one solution. If $C_i^*$ changed with composition there could be several, and for a liquid that can split, as in [§4.2](nonideal-mixtures.md#theory-4.2.3), we would also have to ask which is stable. With $C_i^*$ constant, a new class adds a positive term, which lifts the sum above 1 at the old $M$. The crossing therefore moves to a larger $M$, and by [Equation 4.3.2.2](#theory-4.3.2-eq2) every class condenses further.

<a id="theory-4.3.3-p7"></a>
Without a seed the first term is gone, and the sum starts from a finite value as $M$ approaches zero.

<a id="theory-4.3.3-eq3" tabindex="-1"></a>
[Equation 4.3.3.3](#theory-4.3.3-eq3) · Largest value without a seed

$$
\lim_{M\to0}\sum_i\frac{C_i}{M+C_i^*}=\sum_i\frac{C_i}{C_i^*} .
$$

<a id="theory-4.3.3-p8"></a>
The sum can pass through 1 only if it starts above 1. Then it does so once, and there is one liquid mass. Otherwise only $M=0$ is left. So without a seed, a liquid needs [[5]](#sp "Seinfeld & Pandis (2016) · pp. 588–589, Eqs. 14.27–14.34 · Threshold for two products of similar molar mass that form an ideal solution. The extension to any number of classes is ours.")

<a id="theory-4.3.3-eq4" tabindex="-1"></a>
[Equation 4.3.3.4](#theory-4.3.3-eq4) · Threshold without a seed

$$
\sum_i\frac{C_i}{C_i^*}>1 .
$$

<a id="theory-4.3.3-p9"></a>
Try our two classes without the seed. The second alone gives 6/20 = 0.3 and stays in the air. Both together give 1.2 + 0.3 = 1.5, and 3.10 µg/m³ condenses, 0.81 of it from the second class. Mixing with clean air halves the sum to 0.75, and the liquid disappears. Above the threshold $M=0$ still solves the undivided balance, but a trace of liquid that holds each class in proportion to $C_i/C_i^*$ would grow, so zero is not the equilibrium.

</details>

### Swap half the seed for dust

<a id="theory-4.3.3-p10"></a>
Go back to one class, with a total of 6 and $C^*=5$. Replace half of the seed with mineral dust, so each cubic meter of the haze has 1 µg of seed and 1 µg of dust before mixing. How much of the compound is condensed before mixing with an equal volume of clean air, and how much after?

| Condensed, µg/m³ of current air | Before mixing | After mixing |
| --- | ---: | ---: |
| All seed | 3.00 | 0.79 |
| Half seed, half dust | 2.45 | 0.50 |
| Half dust, wrongly counted in $M$ | 3.00 | 0.79 |

<a id="theory-4.3.3-p11"></a>
Only the seed counts, so $B=1$ before mixing and 0.5 after. The absorbing liquid is 3.45 and then 1.00 µg/m³ (set `seed_mass = 1.0`). A film adds little. On the 0.50 µg/m³ of dust left after mixing, if it is like the [spheres of §4.3.1](#theory-4.3.1-p8), a full layer holds about 0.01 µg/m³.

<a id="theory-4.3.3-p12"></a>
Without a seed, a liquid can last only if the ratios $C_i/C_i^*$ [add up to more than 1](#theory-4.3.3-eq4) [[5]](#sp "Seinfeld & Pandis (2016) · pp. 588–589, Eqs. 14.27–14.34 · Threshold for two products of similar molar mass that form an ideal solution. We extend it to any number of classes in the derivation above."). Set `seed_mass = 0.0` to see it. One class gives 1.00 µg/m³ of liquid and then none. With both classes the ratios add up to 1.5 and the liquid is 3.10. Clean air halves the sum to 0.75, and no liquid is left.

### When volatility depends on the liquid

<a id="theory-4.3.3-p13"></a>
So far $C^*$ stayed at 5. But vapor pressure follows a compound’s share of the *molecules*, not of the mass, and unlike neighbors can raise or lower it further. Let $C_i^\circ$ be the saturation concentration over the pure liquid. (The degree sign marks the pure liquid.) Let $\gamma_i$ be the activity coefficient, $W_i$ the molar mass and $\overline W$ the liquid’s mean molar mass, its total mass divided by its total moles. The [derivation](#theory-4.3.2-eq5) in §4.3.2 gives

<a id="theory-4.3.3-eq5"></a>
[Equation 4.3.3.5](#theory-4.3.3-eq5)

$$
C_i^*=\gamma_i\,\frac{\overline W}{W_i}\,C_i^\circ .
$$

<a id="theory-4.3.3-p14"></a>
Return to one compound with 2 µg/m³ of seed and no dust, before mixing, and make the seed’s molecules twice as heavy. The haze then holds less of the compound, 2.45 µg/m³ and not 3.00. The seed now has only as many molecules as 1 µg/m³ did before, and in an ideal liquid only their number counts, so the result matches the half-seed haze.

<a id="theory-4.3.3-p15"></a>
But here the 2.45 is spread through more grams of liquid, so $C^*$ has to be larger, although $C^\circ$ is still 5. The liquid has as many molecules as $C_\text{p}+B/2$ of the compound would, so $\overline W/W=M/(C_\text{p}+B/2)$. Start with $C^*=5$, solve for $M$, multiply 5 by this ratio to get the next $C^*$, and repeat.

| µg/m³ | $C^*$ used | Liquid, $M$ | Condensed, $C_\text{p}$ | Next $C^*$ |
| --- | ---: | ---: | ---: | ---: |
| First pass | 5.00 | 5.00 | 3.00 | 6.25 |
| Second pass | 6.25 | 4.52 | 2.52 | 6.42 |
| Third pass | 6.42 | 4.46 | 2.46 | 6.45 |
| Settled | 6.45 | 4.45 | 2.45 | 6.45 |

<a id="theory-4.3.3-p16"></a>
After mixing, with 1 of seed and a total of 3, the same loop settles at $C^*=7.50$ with 0.50 condensed. The script uses one $C^*$ for both air volumes, so enter each volume’s own seed, total and $C^*$ and read the first result. This loop has a single answer. If activity coefficients change strongly with composition, as in a liquid that can split, there [can be several](#theory-4.3.3-p6). Then repeat it from another starting value. Even if every start gives the same answer, the liquid may still split, so also [check that it would not gain by splitting](nonideal-mixtures.md#theory-4.2.3-p15).

<a id="theory-4.3.3-p17"></a>
If you use a published $C^*$, check its definition. Some authors use $\gamma_iC_i^\circ$, which belongs in [Equation 4.3.3.1](#theory-4.3.3-eq1) only when $\overline W$ and $W_i$ are close [[7]](#barley "Barley et al. (2009) · pp. 2920–2921, Eqs. 3–4 and following text · The two molar-mass conventions, and why C* is not in general the reciprocal of the partitioning coefficient."). A value fitted as $MC_\text{g}/C_\text{p}$ in the same liquid already contains $\gamma_i$ and $\overline W$, so do not correct it twice.

### Two liquids at once

<a id="theory-4.3.3-p18"></a>
Section 4.2 closed by asking what a particle with two liquids will hold. At balance both face the same air, so [Equation 4.3.2.1](#theory-4.3.2-eq1) holds for each, with its own mass and its own $C^*$. Solve each for the condensed amount and add them. For an organic-rich liquid (org) and a water-rich one (w),

<a id="theory-4.3.3-eq6"></a>
[Equation 4.3.3.6](#theory-4.3.3-eq6)

$$
\frac{C_\text{p}}{C_\text{g}}=\frac{M_\text{org}}{C^*_\text{org}}+\frac{M_\text{w}}{C^*_\text{w}} .
$$

<a id="theory-4.3.3-p19"></a>
Unlike the organic $M$ used so far, each mass here is the whole of that liquid, water included. Let a trace compound find 2 µg/m³ of organic-rich liquid with $C^*=5$ and 5 µg/m³ of water-rich liquid with $C^*=50$. The sum is 0.4 + 0.1 = 0.5, so a third of the compound condenses, four fifths of it in the smaller, organic-rich liquid. The sum is this simple because a trace changes neither liquid. A larger amount adds to both masses and can change both $C^*$, so solve for all of them together. For a mixture containing salt, follow [how AIOMFAC activities enter the search for two liquids](equilibria-theory.md#from-aiomfac-activities-to-coexisting-liquids). For a water–organic pair at imposed water activity, see the [standalone BAT calculation](equilibria-theory.md#standalone-bat-calculations).

<a id="theory-4.3.3-p20"></a>
A split also changes what each liquid is made of, and so each $C^*$. In [§4.2’s model](nonideal-mixtures.md#theory-4.2.3-p12), at 20% organic by mole and before any organic moves to or from the air, we calculate an organic activity of 0.99 while the liquid is still whole and 0.90 once it has split. The organic then needs about 9% less vapor.

### Does diluted haze lose organic mass?

<a id="theory-4.3.3-p21"></a>
In one study of wood smoke, the particles carried about 1.9 g of organic per kilogram of wood burned at about 20-fold dilution, and about 0.9 g at about 124-fold, as we read them from a graph [[8]](#robinson "Robinson et al. (2007) · Figs. 1a and 1b, p. 11, Fig. 3, p. 13, and p. 2 · Wood-smoke organic emission factor at three dilution ratios, read from the graph to about ±0.03 g/kg. The plotted error bars are about ±0.2 and ±0.1. Also the pooled concentrations, the fitted classes and the authors’ attribution to evaporation."). Dilution alone would leave the mass per kilogram of wood unchanged, so the authors attribute the loss to evaporation. This supports the direction of our result, not its size. We found no measurement that tests our condensed fraction of 26%. Nor does the loss by itself show whether the compounds were in a film or a mixture. Quartz filters also pick up vapor, and the original study’s abstract says that this effect changes with dilution. The smoke was also much thicker than our haze, with about 100 µg/m³ of organic particles or more, and the paper says that the temperature was constant but gives neither its value nor the time allowed.

### Back to the hazy air

<a id="theory-4.3.3-p22"></a>
Why 1.79 and not 2.50? Clean air halves the particles and the vapor alike. But the liquid is still 60% compound and needs as much vapor as before, and the air holds half of it. So the compound evaporates, and because it was part of the liquid, the liquid shrinks with it. Balance comes when 0.79 µg/m³ is still condensed and the liquid needs just the 2.21 in the air. With the seed’s 1.00, that makes 1.79.

> Count as absorbing liquid only what the compounds can mix into, including what has condensed. For clean air, divide the seed and every total by the same factor, but not $C^*$. For other air, average them by volume. Then solve again. Recalculate $C^*$ if the temperature, the mean molar mass or an activity coefficient changes.

<a id="theory-4.3.3-p23"></a>
Restore the script’s original inputs. Then try a threefold dilution by changing `(1, 2)` to `(1, 3)` in the script. You should find 1.00 µg/m³ of liquid, 0.33 of it the compound. Then mix the first haze with an equal volume of air that has no particles but 3.00 µg/m³ of vapor. Averaging by hand gives 1.00 of seed and a total of 4.50. Enter these as `seed_mass` and `class_totals` and read the first result. $M$ is 2.50, so nothing evaporates.

<a id="theory-4.3.3-p24"></a>
In our twofold dilution, each particle must lose 28% of its liquid. When charcoal kept removing the vapor around particles made from α-pinene, which trees emit, three quarters of their volume took about a day to evaporate. The authors’ model of liquid drops predicted 20 minutes or less [[9]](#vaden "Vaden et al. (2011) · Section “Evaporation Kinetics of Pure Laboratory SOA” and Fig. 3 · Evaporation of α-pinene particles in vapor stripped by charcoal, about 50% of volume in under 100 min and about 25% more over the next 1,400 min, against 1–20 min modeled for a 75% loss."). The abstract of a later study, all we have read, infers that such particles reach a new balance after warming in minutes to tens of minutes under typical atmospheric conditions [[10]](#saleh "Saleh et al. (2013) · Abstract only · Equilibration of α-pinene particles after a temperature step, scaled by the authors to typical atmospheric conditions."). The balance does not say how fast the vapor can leave. What sets that rate? [Section 4.4](condensation-kinetics.md#theory-4.4) takes up that question.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="majewski"></a>
[1] Michael S. Majewski and Paul D. Capel (1995). *Pesticides in the Atmosphere: Distribution, Trends, and Governing Factors*. U.S. Geological Survey Open-File Report 94-506. [doi:10.3133/ofr94506](https://doi.org/10.3133/ofr94506). P. 126, Eq. 1. The report credits the relation to Junge (1977) and Pankow (1987), which we have not read. [Return to the sparse film](#theory-4.3.1-p2).

<a id="kroll"></a>
[2] Jesse H. Kroll and John H. Seinfeld (2005). “Representation of secondary organic aerosol laboratory chamber data for the interpretation of mechanisms of particle growth.” *Environmental Science & Technology* 39, 4159–4165. [doi:10.1021/es048292h](https://doi.org/10.1021/es048292h). P. 4160, Eqs. 4 and 8. Return to [the absorbing mass](#theory-4.3.1-p4) or [the mass balance](#theory-4.3.2-p9).

<a id="liang"></a>
[3] Cikui Liang (1997). [*Understanding the Mechanisms of Gas/Particle Partitioning of Semi-Volatile Organic Compounds to Model Inorganic Aerosols, Model Organic Aerosols, and Urban Particulate Material*](https://digitalcollections.ohsu.edu/record/1959/files/2667_etd.pdf). PhD dissertation, Oregon Graduate Institute of Science and Technology. P. 27, and Chapter 4, pp. 70–76, Tables 4.3–4.5. The author assumes that uptake on the solid salt is adsorption. The comparison at equal vapor pressure is ours. Return to [the two tests](#theory-4.3.1-p7) or [the salt and the oily liquid](#theory-4.3.1-p14).

<a id="tb"></a>
[4] David Topping and Michael Bane, eds. (2022). *Introduction to Aerosol Modelling: From Theory to Code*. Wiley. [ISBN 9781119625650](https://books.google.com/books?vid=ISBN9781119625650). P. 34, Eq. 2.1, and §2.2, pp. 37–38 and 40, Eqs. 2.5–2.12. Return to [the single layer](#theory-4.3.1-p9) or [the shared liquid](#theory-4.3.3-p1).

<a id="sp"></a>
[5] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Chapter 14, pp. 588–590, Eqs. 14.27–14.34 and 14.39–14.43. Return to [the vapor over a mixture](#theory-4.3.2-p1), [the molar masses](#theory-4.3.2-p7), [the derived threshold](#theory-4.3.3-p8) or [the threshold without a seed](#theory-4.3.3-p12).

<a id="seinfeldpankow"></a>
[6] John H. Seinfeld and James F. Pankow (2003). “Organic atmospheric particulate material.” *Annual Review of Physical Chemistry* 54, 121–140. [doi:10.1146/annurev.physchem.54.011002.103756](https://doi.org/10.1146/annurev.physchem.54.011002.103756). Pp. 126–127, Eqs. 1–4. It credits the relation to Pankow, *Atmospheric Environment* 28, 185–188 (1994), which we have not read. [Return to the vapor over a mixture](#theory-4.3.2-p1).

<a id="barley"></a>
[7] M. Barley, D. O. Topping, M. E. Jenkin and G. McFiggans (2009). “Sensitivities of the absorptive partitioning model of secondary organic aerosol formation to the inclusion of water.” *Atmospheric Chemistry and Physics* 9, 2919–2932. [doi:10.5194/acp-9-2919-2009](https://doi.org/10.5194/acp-9-2919-2009). Pp. 2920–2921, Eqs. 3–4. [Return to the two definitions](#theory-4.3.3-p17).

<a id="robinson"></a>
[8] Allen L. Robinson, Andrew P. Grieshop, Manish K. Shrivastava, Neil M. Donahue, Timothy E. Lane and Spyros N. Pandis (2007). “A Revised Framework for Treating Primary Organic Aerosol Emissions in Inventories and Models.” [Paper](https://gaftp.epa.gov/Air/nei/ei_conference/EI16/session1/robinson.pdf) at the 16th Annual International Emission Inventory Conference, U.S. Environmental Protection Agency, Raleigh, North Carolina, session 1. Pp. 2, 11 and 13, Figs. 1a, 1b and 3. It replots measurements by Lipsky and Robinson, *Environmental Science & Technology* 40, 155–162 (2006), [doi:10.1021/es050319p](https://doi.org/10.1021/es050319p), of which we have read only the abstract. [Return to the wood smoke](#theory-4.3.3-p21).

<a id="vaden"></a>
[9] Timothy D. Vaden, Dan Imre, Josef Beránek, Manish Shrivastava and Alla Zelenyuk (2011). “Evaporation kinetics and phase of laboratory and ambient secondary organic aerosol.” *Proceedings of the National Academy of Sciences* 108, 2190–2195. [doi:10.1073/pnas.1013391108](https://doi.org/10.1073/pnas.1013391108). “Evaporation Kinetics of Pure Laboratory SOA” and Fig. 3, read in the [open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC3038757/). [Return to the slow evaporation](#theory-4.3.3-p24).

<a id="saleh"></a>
[10] Rawad Saleh, Neil M. Donahue and Allen L. Robinson (2013). “Time scales for gas-particle partitioning equilibration of secondary organic aerosol formed from alpha-pinene ozonolysis.” *Environmental Science & Technology* 47, 5588–5594. [doi:10.1021/es400078d](https://doi.org/10.1021/es400078d). Abstract only. [Return to the warmed particles](#theory-4.3.3-p24).
