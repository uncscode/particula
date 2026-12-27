---
theorySection: true
theorySymbols:
  E: local-emission-factor@theory-13.1.1-p2
  B: local-dry-fuel-consumed@theory-13.1.1-p3
  w: local-fuel-share@theory-13.1.1-p3
  s: local-carbon-share@theory-13.1.1-p7
  m: local-emitted-amount@theory-13.1.1-p17
  C: local-emitted-carbon@theory-13.1.1-p17
  x: local-carbon-in-fuel@theory-13.1.1-p17
  n: local-moles-of-gas@theory-13.1.1-p11
  r: local-two-gas-share@theory-13.1.1-p19
  q: local-two-gas-yield@theory-13.1.1-p19
  f: local-share-of-the-smoke@theory-13.1.2-p2
description: Split the smoke of one fire between its flaming and smoldering intervals, and see why particle mass and light absorption give opposite answers.
---

# 13.1 Fuel, combustion phase and particle yields

<a id="theory-13.1"></a>
<a id="theory-13.1-fig1"></a>
![Flaming and smoldering white pine needles. From six burns we estimate that smoldering supplied 62% of particle mass and flaming supplied 98% of absorption at 1047 nm.](../../images/fire-emissions/toc.svg)

<a id="theory-13.1-p1"></a>
Which phase of a fire produces most of the particle mass? In six laboratory burns of white pine needles, about a quarter of the emitted carbon, counting gases and particles together, came out during the interval classified as smoldering. From the published averages we estimate that this interval supplied 62% of the particle mass. Yet the interval classified as flaming accounted for about 98% of the light absorption at 1047 nm, in the near infrared. How can the same smoke give such different answers?

## Knowledge graph

<a id="theory-13.1-fig2"></a>
<img src="../../images/fire-emissions/graph.svg" width="440" alt="For white pine needles, block widths show the 74% flaming and 26% smoldering shares of emitted carbon. Heights show particle mass or absorption per kilogram of dry fuel, on separate scales, with the fuel kilograms inferred from carbon. Areas give each phase’s contribution. Smoldering supplies 62% of particle mass and flaming 98% of absorption at 1047 nm. Carbon shares are the matching weights for these yields. They equal the dry fuel shares only if both phases release equal carbon per kilogram of dry fuel. If the carbon contents differ, pair the revised fuel shares with rescaled yields. For fixed emissions, the contributions remain 62% and 98%." />

<a id="theory-13.1-p2"></a>
A [dust collector](dust-deposition.md#theory-12.4.1-p6) gives more weight to grains that fall fast. Which phase of a fire gets the most weight when we add up its emissions? Read each pair of blocks as one whole burn. Width shows each phase’s share of the emitted carbon, and height shows its yield per kilogram of fuel, with the kilograms inferred from that carbon. Particle mass and absorption have separate height scales, so compare heights only within a pair. Multiply width by height and you get an area, the contribution of that phase. The tall, narrow smoldering block holds most of the particle mass, yet for absorption it nearly disappears.

The absorption yield is an area per kilogram of inferred fuel. Picture a perfectly absorbing surface that takes up as much light as the smoke does at the same wavelength. Both phases use one conversion from emitted carbon to kilograms of fuel, so the conversion cancels when we compare their contributions.

<a id="theory-13.1-p3"></a>
§13.1.1 asks how to add the phases of a fire, and what weights to use. §13.1.2 asks why the yields of the two phases differ so much, and what changes with another fuel.

<a id="theory-13.1.1"></a>
## 13.1.1 Fuel inventories and combustion efficiency

### Add amounts, then divide

<a id="theory-13.1.1-p1"></a>
Suppose that a kilogram of fuel gives 5 g of particles when it flames and 23 g when it smolders. What does the fire give per kilogram? The middle of the two is 14 g. That is right only if both phases consume the same amount of fuel, and they seldom do.

<a id="theory-13.1.1-p2"></a>
An [emission factor](surface-reservoirs.md#theory-5.4.1-p4) $E$ is the amount released for each kilogram of dry fuel consumed. Fire papers write it EF. For particles or gases we can report grams per kilogram. For light absorption we report the equivalent absorbing area in square meters per kilogram at a specified wavelength. To find the factor of the whole fire, go back to the amounts. Add up everything released, add up all the fuel, and divide once.

<a id="theory-13.1.1-p3"></a>
Let flaming consume the dry fuel $B_\text{F}$ and smoldering $B_\text{S}$, both in kilograms. Their shares of the total are $w_\text{F}$ and $w_\text{S}$, which add up to one. Then

<a id="theory-13.1.1-eq1"></a>
[Equation 13.1.1.1](#theory-13.1.1-eq1) · One factor for the whole fire

$$
\begin{aligned}
E&=\frac{B_\text{F}E_\text{F}+B_\text{S}E_\text{S}}{B_\text{F}+B_\text{S}}\\
&=w_\text{F}E_\text{F}+w_\text{S}E_\text{S} .
\end{aligned}
$$

<a id="theory-13.1.1-p4"></a>
Count each kilogram of dry fuel once. Multiply each phase’s yield by the kilograms consumed in that phase, add the amounts and divide by the total kilograms. This works even if the phases overlap in time. Equal times can consume unequal amounts of fuel, as [a forest fire](#theory-13.1.1-p20) will show.

<a id="theory-13.1.1-p5"></a>
Where does the fuel come from? From an inventory. Say that 2 kg of dry litter lies on each square meter, and half of it is consumed. That is 1 kg. Multiply by the yield per kilogram of that dry litter to get the smoke from that square meter. If the inventory was weighed but the yield came from a carbon balance, first check that both use the same amount of carbon per kilogram. (These two numbers are invented.) Needles, logs and peat lie in the same forest but are consumed in different shares and in different ways. So give each its own row, with its own load, its own consumed part and its own factors, and add the grams at the end.

### How the laboratory inferred fuel use

<a id="theory-13.1.1-p6"></a>
Chen and others burned about 250 g of white pine needles at a time, six times, and tracked the smoke throughout each burn. They set the border between flaming and smoldering at the moment that maximized the difference between the two carbon monoxide emission factors [[1]](#chen "Chen et al. (2007) · pp. 4317–4319 · Fuel, instruments, emission factors from the carbon balance, and the choice of the split."). Both processes can occur together during the transition. So the labels tell us when the smoke was sampled, and cannot identify the origin of every particle.

| White pine needles, 6 burns | Flaming | Smoldering | Whole burn, as printed |
| --- | ---: | ---: | ---: |
| Share of the carbon released | 74 ± 1% | 26 ± 1% | |
| Particles, g/kg inferred fuel | 5.0 ± 0.4 | 23.4 ± 6.8 | 9.8 ± 1.8 |
| Absorption at 1047 nm, m²/kg inferred fuel | 5.0 ± 0.8 | 0.3 ± 0.1 | 3.8 ± 0.6 |

<a id="theory-13.1.1-p15"></a>
These are means and standard deviations [[1]](#chen "Chen et al. (2007) · pp. 4320–4321, Table 1, columns WPNEED · Mean and 1σ over six burns."). The particles are all sizes that reached the instrument. The authors believe that most of the mass was in particles below 2.5 µm, but nothing sorted them.

<a id="theory-13.1.1-p7"></a>
Look at the first row. It does not say how much fuel each phase consumed. It gives $s_\text{F}$ and $s_\text{S}$, the shares of the *carbon* emitted in gases and particles. The yields come from carbon too. The authors counted the carbon in the smoke and worked back to the fuel, neglecting the little carbon that stays in the ash. Adding up the carbon in their printed factors, we estimate that they used about 0.49 kg of carbon per kilogram of white pine needles in both phases. We call a kilogram calculated this way a kilogram of *inferred* fuel, and the yields in the table *carbon-inferred* yields.

<a id="theory-13.1.1-p8"></a>
With one conversion for both phases, each carbon share equals the corresponding share of the inferred fuel. So pair the yields in this table with the carbon shares. Using the reported averages gives

<a id="theory-13.1.1-eq2"></a>
[Equation 13.1.1.2](#theory-13.1.1-eq2) · The same sum with carbon

$$
E\approx s_\text{F}E_\text{F}+s_\text{S}E_\text{S} .
$$

<a id="theory-13.1.1-p9"></a>
Take the smoke from one kilogram of inferred fuel. Flaming brings 0.74 × 5.0 = 3.7 g and smoldering 0.26 × 23.4 = 6.1 g. Together that is 9.8 g, just what the table prints for the whole burn. The absorption gives 3.7 + 0.08 = 3.8 m², which fits as well. This does not test the measurement, because all three columns come from the same burns. It shows that we put the phases together as the authors did.

<a id="theory-13.1.1-p10"></a>
Why only *approximately*? In a single burn, with one carbon conversion for both phases, the sum is [exact](#theory-13.1.1-p17). But we multiply the mean share by the mean factor, and the mean of six products is not quite the product of two means. We also start from rounded numbers.

<a id="theory-13.1.1-p16"></a>
One question stays open. How much dry fuel did the smoldering really consume? A quarter of the carbon need not be a quarter of the fuel. Embers feed on char, which holds more carbon in each kilogram than fresh needles do. If smoldering releases more carbon per kilogram than flaming, its share of the dry mass consumed is below 26%. The table cannot tell us how far below.

Still, the measured smoke stays where it was measured. A new assumption about carbon content cannot move particles from one interval to the other. It changes the inferred kilograms and the yield per kilogram together, and their [product is the same emitted amount](#theory-13.1.1-p18). Suppose that the flaming material is 45% carbon and the smoldering material 70%. Divide each phase’s emitted carbon mass by its carbon fraction to get kilograms of fuel. Divide the smoldering kilograms by the total. With these invented values, smoldering accounts for only 18.4% of the dry fuel and still supplies 62% of the particle mass.

That holds only if you change both. *Rescale* each table yield by the new carbon fraction of its phase divided by the fraction behind the table, here our estimated 0.49 for white pine. The rescaled yields and the new fuel shares give 9.9 g/kg. The small rise from 9.8 reflects the change in the whole bed’s carbon fraction from 0.490 to 0.496. Put the new fuel shares with the old carbon-inferred yields and you get 8.4 g/kg, 15% too low, with smoldering credited with 51% of the mass instead of 62%. For another fuel, use the carbon fraction behind its own table.

For a weighed inventory the calculation runs the other way. Hold the kilograms fixed and change the carbon per kilogram. The white pine sum before rounding is 0.74 × 5.0 + 0.26 × 23.4 = 9.784 g/kg. Suppose a square meter loses one kilogram of dry litter containing 0.55 kg of carbon. If all that carbon escapes and the particle yield per unit of emitted carbon stays the same, we predict 9.784 × 0.55/0.49 = 11.0 g of particles from that square meter. Here the carbon fraction matters because we know the fuel mass and are trying to predict the smoke.

### Adding clock windows in a forest fire

<a id="theory-13.1.1-p20"></a>
Does the same accounting work outdoors, with clock intervals in place of phases? At Hill Township in Ontario in 1989, a common heat trigger started the samplers together. Susott and colleagues inferred the dry fuel consumed from the carbon carried upward past four towers, taking about 2 g of dry fuel for each gram of carbon. The table covers the first 40 minutes of fast sampling [[2]](#susott "Susott et al. (1991) · pp. 247–249, common trigger, p. 248, twice the carbon concentration as the fuel denominator, p. 253, carbon content of wood, p. 254, Table 32.5, and p. 256, Table 32.6 and text · Fuel consumed (four towers), PM5.0 factors for the first and last window, and emitted PM5.0. The factor of the middle window and the shares are ours.").

| Minutes after the common trigger | Inferred dry fuel (kg/m²) | Particle mass (g/m²) | Factor (g/kg) |
| --- | ---: | ---: | ---: |
| 0–10 min | 5.14 ± 0.68 | 36.9 | 7.17 |
| 10–20 min | 2.94 ± 0.48 | 41.6 | 14.1 |
| 20–40 min | 3.38 ± 1.16 | 86.4 | 25.6 |
| First 40 min | 11.46 ± 1.65 | 164.9 | 14.4 |

<a id="theory-13.1.1-p21"></a>
The fuel column gives the mean and standard deviation across the four towers. For one burned block, the authors multiplied each interval’s fuel consumption by its particle factor to get particle mass per square meter. Both count fuel from carbon in the same way, so the kilograms match and cancel. Another conversion, applied to both, would change the fuel and the factors but leave the grams per square meter alone.

The first two intervals each lasted ten minutes, yet the first consumed 5.14 kg/m² and the second only 2.94 kg/m². We recover the middle factor by dividing 41.6 by 2.94. For the full 40 minutes, divide the total particle mass by the total fuel consumed. That gives 164.9/11.46 = 14.4 g/kg. A simple mean of the three factors gives 15.6 g/kg. The simple mean is too high because it ignores how much fuel burned in each interval. The last interval accounts for 29% of the inferred fuel but 52% of the particle mass.

<a id="theory-13.1.1-p22"></a>
These rows are intervals on a clock. Each can hold flames and smoldering together, so the rising factor does not tell us how much either phase emitted. The sampling differs too. The field study measured particles below 5 µm and the needle study used no size cut, so compare their numbers with care. And fuel was still burning when the 40 minutes ended, so 14.4 g/kg describes that window and not the finished fire.

If the clock cannot separate the phases, can the gases?

### What the gases can tell

<a id="theory-13.1.1-p11"></a>
The gases carry a trace of how a fire burned. Flames turn nearly all carbon into carbon dioxide. Embers leave more of it as carbon monoxide. Let $n$ be the moles of each gas that the fire adds to the air. The *modified combustion efficiency*, MCE, is

<a id="theory-13.1.1-eq3"></a>
[Equation 13.1.1.3](#theory-13.1.1-eq3) · Modified combustion efficiency

$$
\text{MCE}=\frac{n_{\text{CO}_2}}{n_{\text{CO}_2}+n_\text{CO}} .
$$

<a id="theory-13.1.1-p12"></a>
Suppose two phases account for all the sampled smoke. Their efficiencies must be distinct and bracket the whole-burn value for us to infer a unique split. Return to the white pine needles. Their efficiency was 0.99 in the flaming interval, 0.85 in the smoldering interval and 0.96 for the whole burn [[1]](#chen "Chen et al. (2007) · p. 4318, text following Eq. 3, and pp. 4320–4321, Table 1 · Definition and values of MCE."). The whole lies between its parts, closer to the flames. How far it lies from each gives an estimate of the smoldering share, as the authors propose [[1]](#chen "Chen et al. (2007) · p. 4321 · MCE as an estimate of the partition between flaming and smoldering."). With these two-decimal values the smoldering share of the carbon in CO₂ and CO is (0.99 − 0.96)/(0.99 − 0.85), or 21%.

Why 21% and not the 26% in the table? Rounding alone leaves room for a two-gas share from 14% to 29%. Recalculate the efficiencies from the published mean CO₂ and CO factors and the same formula gives [about 25%](#theory-13.1.1-p19). This changes both precision and averaging. An efficiency calculated from mean factors can differ from the mean of the efficiencies.

There is also a difference in what is counted. The efficiencies split the carbon in *CO₂ and CO*. The table’s weights split *all* emitted carbon, including that in hydrocarbons and particles. To convert, divide each phase’s combined moles of CO₂ and CO by its yield of those gases in moles per inferred kilogram. Divide the smoldering kilograms by the total. With one carbon conversion for both phases, that fraction is also the smoldering share of all emitted carbon ([Equation 13.1.1.7](#theory-13.1.1-eq7)). For white pine the two gas yields are nearly equal, so 25% becomes 26%.

That small step can decide which phase leads. Invent a burn in which smoldering holds 15% of the two-gas carbon, with gas yields of 40 mol/kg in flaming and 30 mol/kg in smoldering. For every 100 moles, smoldering accounts for 15/30 = 0.50 kg of inferred fuel and flaming for 85/40 = 2.125 kg. Smoldering’s share of all emitted carbon is then 0.50/2.625, or 19%. With the white pine particle yields, smoldering supplies 52% of the particle mass. Enter the 15% directly and you get 45%. Without the gas yields, stop at the two-gas share.

Try a whole-burn efficiency of 0.82 with the white pine endpoints. The calculation gives 121% smoldering. No mixture of those two phases fits the observation.

<a id="theory-13.1.1-p13"></a>
Even a perfect carbon share is only half of the way. You still need the particle yields, and the efficiency does not fix those. In another study two beds of ponderosa pine needles both burned with an MCE of 0.916. One gave 20.8 g of fine particles per kilogram, the other 60.1 g [[3]](#urbanski "Urbanski et al. (2022) · article pp. 11–12, Tables A.1 and A.3 · Burns 2 and 30, whole-burn PM2.5 factors, needle moisture 42% and 30%."). The needles were moist in both, though not equally. At the same reported efficiency, the second burn gave nearly three times the fine particle mass per kilogram.

<details class="theory-proof">
<summary>Show full derivation · Fuel, carbon and the efficiency</summary>

<a id="theory-13.1.1-p17"></a>
Take one burn. A phase releases the amount $m$, a particle mass or an absorbing area, and, in all gases and particles together, the carbon $C$. Let $x$ be the kilograms of carbon in one kilogram of fuel. If no carbon stays behind, the phase consumed $C/x$ of fuel. With one $x$ for both phases,

<a id="theory-13.1.1-eq4" tabindex="-1"></a>
[Equation 13.1.1.4](#theory-13.1.1-eq4) · From carbon to an emission factor

$$
\begin{aligned}E_\text{S}&=\frac{x\,m_\text{S}}{C_\text{S}},\\[4pt]
s_\text{S}&=\frac{C_\text{S}}{C_\text{F}+C_\text{S}},\\[4pt]
 E&=s_\text{F}E_\text{F}+s_\text{S}E_\text{S}\\
 &=\frac{x\,(m_\text{F}+m_\text{S})}{C_\text{F}+C_\text{S}} .\end{aligned}
$$

This identity holds for a single burn under the common carbon assumption. From the printed factors we estimate about 490 g of carbon per kilogram of white pine fuel in each phase. That agreement follows from the way the authors calculated the factors. It cannot tell us whether the phases actually released equal amounts of carbon per kilogram.

<a id="theory-13.1.1-p18"></a>
Now let the two phases consume material with different carbon, $x_\text{F}$ and $x_\text{S}$. Write $x_0$ for the common value behind the table and $E'$ for a rescaled yield. A phase then consumed $B=C/x$, and its yield is $E'=x\,m/C=(x/x_0)\,E$. In the product $B\,E'=m$ the carbon content cancels. So the amount from each phase, and its share, stay as they are. The fuel shares do not. Suppose that flaming took material with 45% carbon and smoldering took char with 70%. (Both are invented.) Then

<a id="theory-13.1.1-eq5" tabindex="-1"></a>
[Equation 13.1.1.5](#theory-13.1.1-eq5) · From a carbon share to a fuel share

$$
\begin{aligned}w_\text{S}&=\frac{s_\text{S}/x_\text{S}}{s_\text{F}/x_\text{F}+s_\text{S}/x_\text{S}}\\[4pt]
&=\frac{0.26/0.70}{0.74/0.45+0.26/0.70}\\
&\approx 0.184 .\end{aligned}
$$

For the table we estimate $x_0=0.49$. The rescaled yields are $E'_\text{S}=23.4\times0.70/0.49=33.4$ g/kg and $E'_\text{F}=5.0\times0.45/0.49=4.6$ g/kg. With the revised fuel shares the whole burn gives 9.9 g/kg. It differs slightly from the table’s 9.8 because the example also raises the carbon content of the whole fuel bed, from 0.490 to 0.496. Smoldering still supplies 62%. Combine the new weights with the carbon-inferred yields and you get 8.4 g/kg, 15% too low. For absorption the matched sum is 3.82 m²/kg and the mismatched one 4.13 m²/kg, 8% too high.

<a id="theory-13.1.1-p19"></a>
Let $r$ be the smoldering share of the combined moles of CO₂ and CO. Each molecule carries one carbon atom. To find the fraction of those atoms in CO₂, weight each phase efficiency by its share of the two gases.

<a id="theory-13.1.1-eq6"></a>
[Equation 13.1.1.6](#theory-13.1.1-eq6) · Mixing two gas samples

$$
\begin{aligned}
\text{MCE}&=(1-r)\,\text{MCE}_\text{F}\\
&\quad + r\,\text{MCE}_\text{S},\\[4pt]
r&=\frac{\text{MCE}_\text{F}-\text{MCE}}
{\text{MCE}_\text{F}-\text{MCE}_\text{S}} .
\end{aligned}
$$

For flaming, smoldering and the whole burn, respectively, Chen’s Table 1 gives CO₂ factors of 1758.5, 1445.0 and 1677.4 g/kg and CO factors of 11.2, 157.4 and 49.0 g/kg. Divide by 44.01 g/mol for CO₂ and 28.01 g/mol for CO. Equation 13.1.1.3 gives efficiencies of 0.9901, 0.8539 and 0.9561. Keeping the full precision in Equation 13.1.1.6 gives a two-gas share of 24.94%.

Let $q$ be the combined gas yield in moles per inferred kilogram. Adding the two molar yields gives 40.36 mol/kg for flaming and 38.45 mol/kg for smoldering. Divide each phase’s moles by its own yield to recover inferred kilograms. With the same carbon conversion for both phases, their shares of those kilograms equal their shares of all emitted carbon.

<a id="theory-13.1.1-eq7"></a>
[Equation 13.1.1.7](#theory-13.1.1-eq7) · From two gases to all emitted carbon

$$
\begin{aligned}
s_\text{S}&=\frac{r/q_\text{S}}{(1-r)/q_\text{F}+r/q_\text{S}}\\
&\approx 0.2586 .
\end{aligned}
$$

This gives 25.86% before rounding to the table’s 26%. The gas ratio alone cannot make this conversion without the relative yields. In the invented case, efficiencies of exactly 0.99, 0.85 and 0.969 give $r=0.15$. With $q_\text{F}=40$ and $q_\text{S}=30$ mol/kg, Equation 13.1.1.7 gives $0.005/(0.02125+0.005)=0.190$. Smoldering then supplies 4.46 of 8.50 g/kg, or 52%.

These estimates use rounded mean gas factors. The efficiency of the mean factors need not equal the mean efficiency of the six burns, and the table cannot show how much that matters. Rounding the efficiencies themselves to two decimal places gives ranges of 0.985 to 0.995, 0.845 to 0.855 and 0.955 to 0.965. Their extremes give 0.14 and 0.29 for the share in CO₂ and CO. These bounds describe rounding alone.

</details>

<a id="theory-13.1.1-p14"></a>
So bracketing efficiencies give the split of two gases, and the gas yields turn it into a carbon share. Neither says how much particle mass each phase puts into the air. For that we must look at the particles.

<a id="theory-13.1.2"></a>
## 13.1.2 Soot formation and emission factors

### Two ways to make a particle

<a id="theory-13.1.2-p1"></a>
For each kilogram of inferred fuel, the smoldering interval gave nearly five times the particle mass of the flaming interval and hardly any absorption. Why? Other studies suggest that the two phases make different particles. In a flame, heat breaks the fuel into small molecules. Some of them join into larger and larger ones, until tiny solid grains appear, grow and [stick together in chains](coagulation-statistics.md#theory-5.2.7-p1). This is soot. Part of it burns up again before it can leave the flame [[4]](#flagan "Flagan & Seinfeld (1988) · pp. 375–376 · Formation of soot in flames, and soot consumed before it leaves. The book treats engineered flames, not vegetation."). Soot is black, and it absorbs light from the violet to the infrared.

<a id="theory-13.1.2-p3"></a>
Embers have no such flame. Oxygen reaches the hot surface and reacts there with carbon. Heat drives vapors out of the fuel, which cool and condense on whatever particles they meet. The large ring-shaped molecules from which soot grows tend to need higher temperatures, so there is very little soot [[5]](#reid "Reid et al. (2005) · p. 800 · Smoldering as a surface process, little soot, and particles formed by condensation of volatilized organics."). Such particles can weigh a lot and absorb little in the near infrared. Chen and others did not watch the particles form. The mechanism comes from other work, and it fits what they measured.

### How much smoke came from each interval?

<a id="theory-13.1.2-p2"></a>
Return to the carbon-inferred yields in Chen’s table. For any quantity, divide the amount assigned to smoldering by the total amount. The resulting share, $f_\text{S},$ is its part of the sum in Equation 13.1.1.2,

<a id="theory-13.1.2-eq1"></a>
[Equation 13.1.2.1](#theory-13.1.2-eq1) · Smoldering share on the table’s carbon basis

$$
f_\text{S}=\frac{s_\text{S}E_\text{S}}{s_\text{F}E_\text{F}+s_\text{S}E_\text{S}} .
$$

<a id="theory-13.1.2-p4"></a>
For the particle mass this is 6.1 out of 9.8 g, or 62%. The smoldering share of the carbon is small, but the yield is 4.7 times as large. With these yields, smoldering [leads](#theory-13.1.2-p15) as soon as it passes 5.0/(5.0 + 23.4), about 17.6% of the emitted carbon. Here it has 26%.

<a id="theory-13.1.2-p5"></a>
For the absorption the smoldering share is 0.08 out of 3.8 m², or 2%. The remaining 98% falls in the flaming interval. A square meter here is [an absorbing area](../optics/cross-sections.md#theory-8.1.2-p1). Imagine spreading the particles from one kilogram of inferred fuel so thinly that none shades another. Under uniform illumination they absorb as much light at this wavelength as a perfectly absorbing surface of 3.8 m² facing the beam. Scattering can also remove light from the beam.

How much light does one gram of these particles absorb? Divide the two totals, 3.78 m² by 9.78 g, and get 0.39 m² per gram. It is tempting to work out that ratio for each phase and average the two with the carbon shares. That gives 0.74 m² per gram, almost twice too much. A ratio per gram must be [weighted by grams](#theory-13.1.2-p16), so add the amounts first and divide once.

<a id="theory-13.1.2-p6"></a>
The 62% mass share and 2% absorption share come from the published means. The authors do not give the individual shares for the six burns. As a first check, vary just the smoldering particle yield by one standard deviation, keeping the carbon split and the flaming yield fixed. For white pine, varying that one yield gives 54–68% of the particle mass. Varying all three inputs gives 51–71%. Would smoldering still dominate for a different fuel?

<a id="theory-13.1.2-fig1"></a>
![Two groups of three bars on one scale from 0 to 100 percent. Each bar shows the smoldering share of a whole-burn total. In white pine needles, smoldering gives 26 percent of the emitted carbon, 62 percent of the particle mass and 2 percent of the light absorption at 1047 nanometers. In ponderosa pine needles it gives 12 percent of the carbon, 14 percent of the particle mass and 1 percent of the absorption. A dashed line carries the carbon share down through the two bars below it. The particle mass of white pine reaches far past its line, that of ponderosa pine ends close to it, and both absorption bars stop well short. Two kinds of range mark are explained in a key. Capped bars on carbon show the measured spread, one standard deviation across burns. Open boxes on particle mass and absorption show the calculated lowest and highest share when three inputs, the carbon share and the two phase yields, each move by one standard deviation. For particle mass the boxes run from 51 to 71 percent in white pine and from 4 to 28 percent in ponderosa pine.](../../images/fire-emissions/charts.svg)

<a id="theory-13.1.2-p7"></a>
**Figure 13.1.2.1.** Each bar shows the smoldering share of a whole-burn total for white pine needles (six burns, top) or ponderosa pine needles (seven burns, bottom). The dashed line marks the share of emitted carbon. Capped bars show one standard deviation across burns. Open boxes show the extremes for particle mass and absorption at 1047 nm when the carbon share and both phase yields each shift independently by one standard deviation in either direction. These ranges show sensitivity to the inputs. They do not measure statistical confidence. The inputs come from Table 1 of Chen and colleagues [[1]](#chen "Chen et al. (2007) · pp. 4320–4321, Table 1, columns WPNEED and PPNEED · Carbon shares, PM and absorption at 1047 nm by phase.").

### Another needle, another answer

<a id="theory-13.1.2-p8"></a>
Is smoldering always the main source of particle mass? No. The same authors burned ponderosa pine needles in the same way [[1]](#chen "Chen et al. (2007) · pp. 4320–4321, Table 1, columns PPNEED · Mean and 1σ over seven burns.").

| Ponderosa pine needles, 7 burns | Flaming | Smoldering | Whole burn, as printed |
| --- | ---: | ---: | ---: |
| Share of the carbon released | 88 ± 5% | 12 ± 5% | |
| Particles, g/kg inferred fuel | 4.0 ± 0.5 | 4.6 ± 2.0 | 4.0 ± 0.6 |
| Absorption at 1047 nm, m²/kg inferred fuel | 9.3 ± 1.1 | 0.5 ± 0.5 | 8.2 ± 0.7 |

<a id="theory-13.1.2-p9"></a>
For ponderosa pine we estimate that the smoldering interval supplied about 14% of the particle mass. Varying only the smoldering yield by one standard deviation gives 8–18%. Varying all three inputs gives 4–28%. The weighted mass factor is 0.88 × 4.0 + 0.12 × 4.6 = 4.072 g/kg. This rounds to 4.1 g/kg, close to the reported 4.0. Multiplying rounded means need not recover the mean of the individual products.

Smoldering accounted for 12% of the emitted carbon instead of 26%. Its mean particle yield was 4.6 g/kg against 4.0 g/kg for flaming. Given the spread across burns, the means alone do not establish which phase had the higher yield. In this comparison, changing the smoldering yield alone has the larger effect. Give these needles the smoldering yield of white pine and the 14% becomes 44%. Give them the carbon shares of white pine instead and it becomes 29%. About 99% of the absorption still came in the flaming interval.

<a id="theory-13.1.2-p10"></a>
Now compare the whole-burn means per kilogram of inferred fuel. White pine needles gave more than twice the particle mass, 9.8 against 4.0 g. Ponderosa needles gave more than twice the absorption, 8.2 against 3.8 m². The ranking reverses when we switch from particle mass to absorption.

<a id="theory-13.1.2-p11"></a>
Smoldering can also contribute appreciably to near-infrared absorption. For sagebrush in the same study, the smoldering interval still gave 4.5 m² per kilogram of inferred fuel, against 10.5 in the flaming interval, and about 18% of the absorption [[1]](#chen "Chen et al. (2007) · pp. 4320–4321, Table 1, columns SAGE · Carbon shares 66 and 34%, absorption 10.5 ± 1.9 and 4.5 ± 1.1 m²/kg. The 18% is ours.").

### What absorption and mass leave unknown

<a id="theory-13.1.2-p12"></a>
It is tempting to read the 98% as the flaming share of the soot. What we know is that nearly all the *absorption* occurred in the flaming interval. To turn absorption into a mass you must divide by the area that one gram absorbs. That area varies with the [size of the particles, their coating](../measurements/incandescence.md#theory-10.18.2-p36) and the method used to weigh the soot.

<a id="theory-13.1.2-p13"></a>
Could the authors weigh it directly? They did collect filters, but each filter gathered a whole burn, so the phases are mixed. Even for the whole burn the answer depended on the method. Two common heating programs found that elemental carbon made up 17.5 or 7.2% of the particle mass from white pine needles [[1]](#chen "Chen et al. (2007) · p. 4318, filters not separated by phase, and p. 4322, Table 2 · EC 17.48 ± 3.94% by IMPROVE and 7.23 ± 1.27% by STN."). The same smoke, and a factor of 2.4 between two masses. So we keep to what was measured by phase.

<a id="theory-13.1.2-p24"></a>
Others do turn absorption into mass. A field study in a mixed conifer forest used absorption at 880 nm to infer black carbon mass. Samples above the MCE cutoff of 0.9 averaged 1.0 ± 0.48 g of black carbon per kilogram of fuel. Those below the cutoff averaged 0.52 ± 0.42 g/kg [[6]](#butler "Butler et al. (2026) · p. 844, Table 1 · 12 flaming and 77 smoldering samples, sorted by an MCE of 0.9."). These samples were sorted by their efficiency, so each may hold smoke of both phases. Comparing that mass ratio with the absorption ratio for needles would mix wavelengths, fuels and ways of grouping the smoke.

<a id="theory-13.1.2-p14"></a>
The needle table does not count particles either. Grams alone cannot tell which phase released more of them, because [small particles weigh so little](surface-reservoirs.md#theory-5.4.1-p3). Count particles in each phase, or estimate the mean mass per particle from size, shape and density.

<details class="theory-proof">
<summary>Show full derivation · When smoldering leads, and why ratios mislead</summary>

<a id="theory-13.1.2-p15"></a>
Divide the two parts of the sum by each other,

<a id="theory-13.1.2-eq2" tabindex="-1"></a>
[Equation 13.1.2.2](#theory-13.1.2-eq2) · Small phase, large yield

$$
\frac{f_\text{S}}{f_\text{F}}=\frac{s_\text{S}}{s_\text{F}}\,\frac{E_\text{S}}{E_\text{F}} .
$$

For the particle mass of white pine needles this is $0.35\times4.68=1.64$, so $f_\text{S}=1.64/2.64=0.62$. For ponderosa it is $0.136\times1.15=0.157,$ and $f_\text{S}=0.14$. The two phases contribute equally if the ratio is one. With $s_\text{F}=1-s_\text{S}$ that happens at

<a id="theory-13.1.2-eq3" tabindex="-1"></a>
[Equation 13.1.2.3](#theory-13.1.2-eq3) · Share at which both phases give the same

$$
s_\text{S}=\frac{E_\text{F}}{E_\text{F}+E_\text{S}} .
$$

The thresholds are 17.6% of emitted carbon for white pine and 46.5% for ponderosa. At 18% of emitted carbon, white pine smoldering already supplies 4.212/8.312 = 50.7% of particle mass. The 18.4% in the hypothetical example in Equation 13.1.1.5 is a share of dry fuel, a different denominator.

<a id="theory-13.1.2-p16"></a>
Never average a ratio in place of the amounts. One gram of particles from the flaming interval of white pine absorbs like 5.0/5.0 = 1.0 m², and one from the smoldering interval absorbs like 0.3/23.4 = 0.013 m². Weighted with the carbon shares the mean is 0.74 m²/g. The whole burn gave 3.78 m² and 9.78 g per kilogram of inferred fuel, so the right ratio is 0.39 m² per gram. The first way is almost twice too high, though every number in it is right. Ratios per gram of particles must be weighted by the particles, 38 and 62%.

</details>

### Try it

<a id="theory-13.1.2-p17"></a>
Return to the white pine needles. The program pairs the reported carbon shares with the carbon-inferred yields to estimate the total yield and the smoldering contribution for each quantity. The absorption is measured at 1047 nm. The last column gives the smoldering share.

```python
# Share of emitted carbon
smoldering_carbon = 0.26

# Per kg of inferred fuel
# Flaming, then smoldering
mass = (5.0, 23.4)  # g
area = (5.0, 0.3)  # m2


def show(name, unit, pair):
    ef, es = pair
    s = smoldering_carbon
    flame = (1 - s) * ef
    smolder = s * es
    total = flame + smolder
    share = smolder / total
    print(
        name, f"{total:.2f}",
        unit, f"{share:.0%}"
    )


show("particles", "g/kg",
     mass)
show("absorption", "m2/kg",
     area)
```

```text
particles 9.78 g/kg 62%
absorption 3.78 m2/kg 2%
```

<a id="theory-13.1.2-p18"></a>
Suppose that the same fire smoldered more, so that half of the carbon left in that phase, and that the four carbon-inferred yields stayed the same. Guess first. Which total goes up, and which goes down? Then change `smoldering_carbon` to `0.50`.

<a id="theory-13.1.2-p19"></a>
Per kilogram of inferred fuel, particle mass rises to 14.2 g, 45% more, and the absorption falls to 2.65 m², 30% less. Smoldering now makes 82% of the particle mass. Someone who still used 9.8 g and 3.8 m² would be wrong on both, and in opposite directions. In a real fire the yields themselves would probably change too.

### What one factor can say

<a id="theory-13.1.2-p20"></a>
Can one emission factor describe the whole fire? For one substance and one finished fire, yes. It is the total divided by the fuel. But it carries the mix of phases of that fire inside it. Take it to another fire and you take the mix along.

| Ask | Why |
| --- | --- |
| A factor for what? | In six white pine burns the smoldering interval supplied an estimated 62% of the particle mass and 2% of the absorption at 1047 nm |
| Per kilogram of what? | Carbon-inferred yields with one conversion take carbon shares. Rescaled yields take the revised fuel shares. Mixing the two made the particle total 15% too low |
| Which phases, and how much of each? | The same yields give 9.8 g/kg at 26% smoldering carbon and 14.2 g/kg at 50%. Efficiencies that bracket the fire split only CO₂ and CO. A share of [all emitted carbon](#theory-13.1.1-eq7) also needs the gas yields |
| Whose yields? | The smoldering interval supplied an estimated 62% of particle mass from white pine needles and 14% from ponderosa |

> Match each yield to the kilograms used to calculate it. Carbon-inferred yields go with carbon shares when both phases share one conversion. If you revise the kilograms, rescale the yields too.

<a id="theory-13.1.2-p21"></a>
The white pine estimates come from small beds of dry needles burned under a hood. In a forest, logs, litter and soil burn together, and their shares can differ. The authors warn of that themselves [[1]](#chen "Chen et al. (2007) · p. 4321 · The partition between phases may differ between real and simulated fires."). Use the method outdoors, and not the 62%.

<a id="theory-13.1.2-p22"></a>
Particula does not split a fire into phases. Its [reader for GFED data](../../guide/data-model/earthdata.md#read-emissions-and-annual-surface-mass) does the same kind of sum over six types of fire, such as savanna and peat, each with its own factor. If you know the phases, do the sum above first. Then give the emitted mass a size distribution, which must come from a measurement of its own.

<a id="theory-13.1.2-p23"></a>
The grams per kilogram are not yet a plume. Smoke that leaves with the flames may be carried high, while smoke from embers may stay near the ground. [How high does the smoke rise](plume-rise.md#theory-13.2-p1), and how much air does it take in on the way?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="chen"></a>
[1] L.-W. Antony Chen, Hans Moosmüller, W. Patrick Arnott and others (2007). Emissions from laboratory combustion of wildland fuels: emission factors and source profiles. *Environmental Science & Technology* 41, 4317–4325. [doi:10.1021/es062364i](https://doi.org/10.1021/es062364i). [Copy at the US Forest Service](https://research.fs.usda.gov/treesearch/31548). Pp. 4317–4319, Eqs. 1–3; pp. 4320–4321, Table 1; p. 4322, Table 2. The shares of particle mass and absorption are ours. Return to [the burns](#theory-13.1.1-p6), [the table](#theory-13.1.1-p15), [the efficiency](#theory-13.1.1-p12), [the figure](#theory-13.1.2-p7), [ponderosa needles](#theory-13.1.2-p8), [sagebrush](#theory-13.1.2-p11), [the filters](#theory-13.1.2-p13) or [real fires](#theory-13.1.2-p21).

<a id="susott"></a>
[2] Ronald A. Susott, Darold E. Ward, Ronald E. Babbitt and Don J. Latham (1991). The measurement of trace emissions and combustion characteristics for a mass fire. In J. S. Levine (ed.), *Global Biomass Burning*, MIT Press, ch. 32, pp. 245–257. [Copy at the US Forest Service](https://research.fs.usda.gov/treesearch/45211). Pp. 247–249 and 253–256, Tables 32.5 and 32.6. Return to [the forest fire](#theory-13.1.1-p20).

<a id="urbanski"></a>
[3] Shawn P. Urbanski, Russell W. Long, Hannah Halliday and others (2022). Fuel layer specific pollutant emission factors for fire prone forest ecosystems of the western U.S. and Canada. *Atmospheric Environment: X* 16, 100188. [doi:10.1016/j.aeaoa.2022.100188](https://doi.org/10.1016/j.aeaoa.2022.100188). [Copy at the US Forest Service](https://research.fs.usda.gov/treesearch/65983). Pp. 11–12, Tables A.1 and A.3, burns 2 and 30. The pair is our choice. Return to [equal efficiency](#theory-13.1.1-p13).

<a id="flagan"></a>
[4] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice Hall. §6.3.1, pp. 375–376. Return to [soot in a flame](#theory-13.1.2-p1).

<a id="reid"></a>
[5] Jeffrey S. Reid, Ralf Koppmann, Thomas F. Eck and D. P. Eleuterio (2005). A review of biomass burning emissions part II: intensive physical properties of biomass burning particles. *Atmospheric Chemistry and Physics* 5, 799–825. [doi:10.5194/acp-5-799-2005](https://doi.org/10.5194/acp-5-799-2005). P. 800. Return to [particles from embers](#theory-13.1.2-p3).

<a id="butler"></a>
[6] James D. A. Butler, Afsara Tasnia, Deep Sengupta and others (2026). Emission factors and optical properties of black and brown carbon emitted at a mixed-conifer forest prescribed burn. *Atmospheric Chemistry and Physics* 26, 839–850. [doi:10.5194/acp-26-839-2026](https://doi.org/10.5194/acp-26-839-2026), CC BY 4.0. P. 844, Table 1. Return to [the forest burn](#theory-13.1.2-p24).
