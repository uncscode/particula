---
theorySection: true
theorySymbols:
  A: local-ammonia-family-total@theory-17.4.1-p6
  B: local-nitrate-family-total@theory-17.4.1-p6
  x: local-salt-amount@theory-17.4.1-p6
  f: local-mixing-factor@theory-17.4.1-p9
  V: local-air-volume@theory-17.4.1-p12
  K: local-gas-product-limit@theory-17.4.2-p1
description: See why two parcels of air with the same ammonium nitrate salt can respond very differently to the same cut in ammonia, and how the gases left over explain the difference.
---

# 17.4 Agricultural ammonia and secondary particles

<a id="theory-17.4"></a>
<a id="theory-17.4-fig1"></a>
![Two illustrative parcels of air above cropland, both after mixing, have the same dry mass of ammonium nitrate salt. Air 1 has ammonia in excess, with seven ammonia gas symbols and one nitric acid gas symbol. Air 2 has nitrate in excess, with one ammonia and seven nitric acid symbols. In the alternative history for each parcel, total ammonia, including the ammonia bound in salt, is 200 nmol m⁻³ lower while the nitrate total stays fixed. Dashed outlines mark the starting salt. Air 1 ends with a little less salt. Air 2 loses more than half. An invented equilibrium example, not a measurement.](../../images/agricultural-ammonia/toc.svg)

<a id="theory-17.4-p1"></a>
Can nitrogen leave a field as a gas and turn up in airborne particles, even if no dust left the field? Yes. Ammonia gas can react with nitric acid gas to form ammonium nitrate, a salt [[1]](#sp "Seinfeld & Pandis (2016) · §10.4.3, p. 430, Eq. 10.87 · Ammonia and nitric acid gases react reversibly to form ammonium nitrate."). Particle mass that forms in the air from gases is called *secondary*. The reaction runs both ways, so the salt can also turn back into the two gases. Now picture two parcels of air that hold the same concentration of this salt. Give each parcel two possible histories. They differ in one respect. In the second, less ammonia enters upwind, by the same amount for both parcels. That change leaves one parcel with 11% less salt and the other with 60% less. Why?

<a id="theory-17.4-p2"></a>
The picture compares where those histories end. In both rows the air has already mixed with the same amount of clean air and reached equilibrium, and block height shows the dry salt per volume of air. The top row is the history without the cut in ammonia. There each parcel holds 24.0 µg m⁻³ of salt, or 300 nmol m⁻³. Here nmol counts nanomoles of salt formula units. In the bottom row, each parcel has 200 nmol m⁻³ less *total ammonia*, which is the ammonia gas plus the ammonia bound in the salt. The *total nitrate*, the nitric acid gas plus the nitrate in the salt, is the same in both rows. Here “loss” measures the difference between two final salt concentrations. We will calculate evaporation during mixing separately.

<a id="theory-17.4-p5"></a>
Air 1, on the left, has plenty of ammonia gas and little nitric acid. Air 2, on the right, has the reverse. Someone who measured only the salt in the top row would call them identical. We will follow both totals through gas and salt, find the reason for the unequal losses by hand, and then ask what a real field record would have to contain before we could use the same argument.

## Knowledge graph

<a id="theory-17.4-p3"></a>
The salt draws on two separate supplies, and each total has a short name. The *ammonia family* is the ammonia gas plus the ammonium in the salt, which is ammonia that has reacted. The *nitrate family* is the nitric acid gas plus the nitrate in the salt. Each unit of salt takes one from each family, so whichever family is larger has more gas left over. Air 1 has ammonia in excess, and Air 2 has nitrate in excess. Start at the salt in the middle of the map and compare the two.

<a id="theory-17.4-fig2"></a>
<img src="../../images/agricultural-ammonia/graph.svg" width="350" alt="Two invented parcels of air each mix with an equal volume of clean air, which halves each family total. Amounts are in nmol m⁻³. Air 1, with ammonia in excess, goes from 2000 to 1000 of the ammonia family and from 800 to 400 of the nitrate family. Air 2, with nitrate in excess, has the two families swapped. Without an ammonia cut, both mixed parcels hold 300 of dry salt, and their gases give the same product K, 700 times 100 or 100 times 700. The map compares these with mixed air that has 200 less total ammonia and the same nitrate total. Air 2 then ends with 120 of salt, against 268 in Air 1. Salt mass alone hides the gases that explain the difference. A separate lower panel follows either parcel through mixing with no cut, in two imagined steps. Dilution halves the salt from 744 to 372 and drops the gas product from K to one quarter of K. Salt then evaporates to 300, and the product returns to K. An inert tracer falls to half its concentration and stays there, because its fixed amount fills twice the volume. Mixing therefore lowers the salt although no nitrogen is lost. One dry salt is at equilibrium at the start and end, at one temperature." />

<a id="theory-17.4-p4"></a>
Look at the two products under “Gas limit”. At a fixed temperature with dry salt present at equilibrium, the two gas concentrations multiply to a fixed number. That limit decides how much salt each parcel can keep. The map also shows mixing by itself, without a cut. The *tracer* there is a substance that only dilutes. The same amount of it in twice the volume of air has half the concentration. The salt falls by more than half, because [mixing with clean air](#theory-17.4.2-p23) also sends some of its nitrogen back into the gases, even though none leaves the combined air.

<a id="theory-17.4-p6"></a>
The comparison needs both family totals. A yearly inventory of ammonia emissions describes only one supply. How far can it take us toward explaining the particles we see?

<a id="theory-17.4.1"></a>
## 17.4.1 Soil and livestock precursor budgets

### Is the source the soil or the livestock?

<a id="theory-17.4.1-p1"></a>
The [field inventory in §17.3](delayed-release.md#theory-17.3.2-p1) followed a residue that stayed out of the gas phase. Ammonia can leave the field as a gas. A *precursor* is a gas from which particle mass can form. How much of agriculture’s ammonia comes from soil, and how much from livestock? One model, AMCLIM, simulated global ammonia emissions from fertilized crops and livestock for 2010. It gives 15.0 Tg of nitrogen per year from synthetic fertilizer [[2]](#amclim1 "Jiang et al. (2024) · abstract, p. 8181, and p. 8192 · Simulated global ammonia emission from synthetic fertilizer in 2010."). From livestock it gives 9.2 from housing, 5.7 from manure management, and 15.0 from land that received manure or was grazed [[3]](#amclim2 "Jiang et al. (2025) · p. 5074 · Simulated global livestock ammonia emissions in 2010 for housing, manure management, and land."). One teragram (Tg) is a million tonnes. We combined the two studies below. Every entry is in Tg of nitrogen per year. The table sorts the same emission in two ways, by where the nitrogen came from and by where the ammonia escaped.

| Origin of the nitrogen | Housing | Manure management | Land | All sites |
| --- | ---: | ---: | ---: | ---: |
| Synthetic fertilizer | 0 | 0 | 15.0 | 15.0 |
| Livestock | 9.2 | 5.7 | 15.0 | 29.9 |
| **Both origins** | 9.2 | 5.7 | 30.0 | **44.9** |

<a id="theory-17.4.1-p2"></a>
Read along the bottom row, and land released 30.0 of 44.9, or 67%. Read down the last column, and livestock supplied 29.9 of 44.9, also 67%. Add “land” to “livestock” and you get 59.9, more than the whole. The 15.0 from manure and grazing on land belongs to both groups and has been counted twice. *Soil* names a site and *livestock* names an origin. The two are not rival shares of one total.

<a id="theory-17.4.1-p3"></a>
The land entries are simulated gross emissions. The model counts ammonia leaving the surface even if plants take some of it back up before it escapes the canopy [[2]](#amclim1 "Jiang et al. (2024) · p. 8200, item 3 · The land model omits recapture by the plant canopy.") [[3]](#amclim2 "Jiang et al. (2025) · pp. 5071–5072 · The model estimates gross emission and omits possible recapture by the canopy."). Changing when and in how many portions the model assigned fertilizer moved the fertilizer estimate between 10.8 and 15.8 Tg of nitrogen per year [[2]](#amclim1 "Jiang et al. (2024) · p. 8204 · Range of the fertilizer estimate when the seasonal split changed."). That is a test of one assumption and not a confidence interval.

### From a year on Earth to one parcel of air

<a id="theory-17.4.1-p4"></a>
Can we turn 44.9 Tg per year into particles? Not with this table. An inventory gives a mass released over a year. A parcel holds a concentration at one place and moment. The step between them needs the timing of the release, the winds, the depth of air it mixed into, and what was lost on the way. Even a perfect version of that step would supply only the ammonia family. The salt also needs the nitrate family, which the inventory does not count. So we leave the inventory here, and none of its numbers enters the invented parcels.

### Two ledgers for one salt

<a id="theory-17.4.1-p5"></a>
Molecules react in whole numbers, so we count them. A *nanomole* (nmol) counts a fixed number of molecules, ions or formula units, about 6 × 10¹⁴, whatever they weigh. One ammonia and one nitric acid make one unit of NH₄NO₃. One nanomole of this salt weighs about 80 ng, so 300 nmol m⁻³ of dry salt is 24.0 µg m⁻³.

<a id="theory-17.4.1-p6"></a>
Let $x$ be the concentration of salt in a parcel. Let $A$ be the total of the ammonia family, the ammonia gas plus the ammonium in the salt. Let $B$ be the total of the nitrate family, the nitric acid gas plus the nitrate in the salt. All three concentrations are in nmol per m³ of air. The symbols are local to this section, and $B$ no longer means the return of residue in §17.3. Each unit of salt takes one from each family, so

<a id="theory-17.4.1-eq1"></a>
[Equation 17.4.1.1](#theory-17.4.1-eq1)

$$
\begin{aligned}
A&=\text{ammonia gas}+x,\\
B&=\text{nitric acid gas}+x.\rule[-1em]{0pt}{1em}
\end{aligned}
$$

<a id="theory-17.4.1-p7"></a>
When salt evaporates at fixed air volume, $x$ falls and both gases rise by the same amount. $A$ and $B$ stay put. In §17.3 we tracked a residue on crops and topsoil that we assumed stayed chemically unchanged and out of the vapour phase. Here neither the gas nor the salt is conserved by itself. Only each family is, and only while nothing is added, lost, or converted into something else. The nitrate family is narrow. It leaves out NO, NO₂ and every other form of oxidized nitrogen.

<a id="theory-17.4.1-p8"></a>
Why not add the ledgers and follow all the nitrogen at once? Our two parcels show why. Once mixed, Air 1 has $A=1000$ and $B=400$. Air 2 has $A=400$ and $B=1000$. Both sums are 1400, and both parcels hold 300 of salt. The sum hides the very thing that differs.

### The same mixing, the same cut

<a id="theory-17.4.1-p9"></a>
Start with the mixing. Upwind, each family is twice as concentrated as in the totals above. Each parcel then mixes with an equal volume of clean air that contains none of these substances. Let $f$ be the share of the final volume that came from the original parcel, here $f=1/2$. Salt may evaporate along the way, but that only moves nitrogen within each family. So without a cut or with one, [each mixed total](#theory-17.4.1-eq2) is $f$ times the upwind total.

<a id="theory-17.4.1-p10"></a>
Now compare the two histories. In the second, less ammonia gas entered the same upwind volume over the same interval. The missing gas lowers the upwind ammonia family by 400 nmol m⁻³. After mixing, the decrease is $f\times400=200$, the amount in the opening picture. From here on, a cut means this decrease in the mixed air unless we say “upwind”. “Before” and “after” the cut name the two histories, not two moments in one journey. We assume that the nitrate family and every other input and loss stay the same. Real air might respond to less ammonia with different losses of nitric acid.

| nmol m⁻³ | Air 1 (ammonia in excess) | Air 2 (nitrate in excess) |
| --- | ---: | ---: |
| Ammonia family upwind, before → after the cut | 2000 → 1600 | 800 → 400 |
| Nitrate family upwind | 800 | 2000 |
| Ammonia family once mixed, before → after the cut | 1000 → 800 | 400 → 200 |
| Nitrate family once mixed | 400 | 1000 |
| Salt once mixed, before the cut | 300 | 300 |
| Ammonia gas once mixed, before the cut | 700 | 100 |
| Nitric acid gas once mixed, before the cut | 100 | 700 |

The equal salt is no coincidence. We built it in by swapping the two totals. “In excess” names the larger family before the cut. Both families give up the same $x$ to the salt, so the larger family also leaves the larger amount of gas. In Air 1 nitric acid limits the salt, and in Air 2 ammonia does. Air 2 has only 100 of ammonia gas before the cut, yet its ammonia family ends 200 lower. The family also counts the ammonia bound in salt.

<details class="theory-proof">
<summary>Show full derivation · Mixing halves each family, and halves the cut</summary>

<a id="theory-17.4.1-p11"></a>
**Start from what cannot disappear.** Mixing at a fixed temperature and pressure neither makes nor destroys either family. Salt that evaporates on the way moves from one entry of [Equation 17.4.1.1](#theory-17.4.1-eq1) to the other, so the number of nanomoles of each family is conserved even as its concentration falls. This is [conservation of mass](../thermodynamics/residence-times.md#theory-1.2.2-p1), written for each family.

<a id="theory-17.4.1-p12"></a>
**Add the amounts.** An amount is a concentration times a volume of air $V$. Mark the original parcel with “up”, the air mixed into it with “in”, and the result with “mix”.

<a id="theory-17.4.1-eq2" tabindex="-1"></a>
[Equation 17.4.1.2](#theory-17.4.1-eq2) · The ammonia family through mixing

$$
\begin{aligned}
A_\text{mix}\,(V_\text{up}+V_\text{in})&=A_\text{up}V_\text{up}+A_\text{in}V_\text{in},\\
A_\text{mix}&=f A_\text{up}+(1-f)A_\text{in},\qquad f=\frac{V_\text{up}}{V_\text{up}+V_\text{in}}.\rule[-1em]{0pt}{1em}
\end{aligned}
$$

<a id="theory-17.4.1-p13"></a>
**Use the clean air.** With $A_\text{in}=0$ and equal volumes, $f=1/2$ and $A_\text{mix}=A_\text{up}/2$. The same steps give $B_\text{mix}=B_\text{up}/2$. If the upwind total falls by 400, the mixed total falls by $f\times400=200$. An inert tracer that starts in the parcel and is absent from the clean air is multiplied by the same $f$.

<a id="theory-17.4.1-p14"></a>
**What would change it.** Air that already holds ammonia or nitric acid adds the second term, and the two families then need not shrink by the same factor. Losses to the ground would need a term of their own. The derivation fixes the totals only. It does not say how each total divides between gas and salt.

</details>

<a id="theory-17.4.1-p15"></a>
We now know both totals after the cut, 800 and 400 in Air 1 and 200 and 1000 in Air 2. How much of each is salt?

<a id="theory-17.4.2"></a>
## 17.4.2 Inorganic partitioning and regional transport

### How much salt can stay?

<a id="theory-17.4.2-p1"></a>
*Partitioning* is the division of a substance between gas and particles. For a pure, solid salt at equilibrium with ideal gases, the pressures of the two gases multiply to a number that depends on temperature alone [[1]](#sp "Seinfeld & Pandis (2016) · pp. 430–433, Eqs. 10.89–10.90 and worked examples · The gas pressure product is fixed at a given temperature. The examples test the totals and select the physical root."). At a fixed temperature, their concentrations do too. Call that product $K$. While salt is present,

<a id="theory-17.4.2-eq1"></a>
[Equation 17.4.2.1](#theory-17.4.2-eq1)

$$
(A-x)(B-x)=K.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.4.2-p2"></a>
The first factor is the ammonia gas and the second is the nitric acid gas. We use $K=70{,}000$ (nmol m⁻³)². This is an invented round number, close to what a textbook constant gives at 298 K once we convert its pressures to concentrations [[1]](#sp "Seinfeld & Pandis (2016) · p. 427, Table 10.7 · Equilibrium constant 4.20 × 10⁻¹⁷ atm² at 298 K. The conversion to 70,240 (nmol m⁻³)² is ours."). The gases in both parcels satisfy the rule before the cut, since $700\times100=100\times700=70{,}000$.

<a id="theory-17.4.2-p3"></a>
We assume the dry solid can form and the system has time to equilibrate. The rule also tells us when there is no salt. If the two family totals multiply to $K$ or less, the gases can hold everything and $x=0$. Totals of 200 and 200 give 40,000, so no salt remains, even though the families are perfectly matched. Everything below keeps to one dry salt, one temperature, and equilibrium. Sulfate, other ions, and water in the particles are left out.

### Why does one parcel lose more?

<a id="theory-17.4.2-p4"></a>
Can we explain the ranking in the picture without solving for $x$? Both parcels hold 300 of salt before the cut, and the cut takes 200 from each ammonia family. The nitrate family stays at 400 in Air 1 and 1000 in Air 2.

<a id="theory-17.4.2-p5"></a>
*Air 2, nitrate in excess.* The ammonia family now holds only 200 in all. Each unit of salt needs one, so at most 200 of salt can remain. **It loses at least 100.**

<a id="theory-17.4.2-p6"></a>
*Air 1, ammonia in excess.* The totals are now 800 and 400. Suppose this parcel also lost 100 and kept 200 of salt. The gases would be 600 and 200, and $600\times200=120{,}000$. That is above 70,000, so some gas would turn back into salt. **It loses less than 100.**

<a id="theory-17.4.2-p7"></a>
The ranking is settled, and it rests on the gases. For the exact amounts we solve [Equation 17.4.2.1](#theory-17.4.2-eq1) for $x$. The [larger root](#theory-17.4.2-eq3) requires more salt than either family can supply. If $AB>K$,

<a id="theory-17.4.2-eq2"></a>
[Equation 17.4.2.2](#theory-17.4.2-eq2)

$$
x=\frac{A+B-\sqrt{(A-B)^2+4K}}{2}.\rule[-1em]{0pt}{1em}
$$

| Once mixed, after the cut | Air 1 (ammonia in excess) | Air 2 (nitrate in excess) |
| --- | ---: | ---: |
| Salt, nmol m⁻³ | 268.3 | 120.4 |
| Ammonia gas, nmol m⁻³ | 531.7 | 79.6 |
| Nitric acid gas, nmol m⁻³ | 131.7 | 879.6 |
| Dry salt, µg m⁻³ | 21.47 | 9.63 |
| **Salt lost, of 24.00 µg m⁻³** | **10.6%** | **59.9%** |

<a id="theory-17.4.2-p8"></a>
How does the shortfall of 200 divide between gas and salt? Compare the endpoints. After the cut, Air 1 has 168.3 less ammonia gas and 31.7 less salt. Air 2 has 20.4 less gas and 179.6 less salt. The nitrate family is the same in both histories, so every unit less of salt means one more unit of nitric acid gas. For a [very small cut](#theory-17.4.2-eq5) while salt remains, the fraction of the shortfall in salt equals nitric acid’s share of the two gases, measured in moles. Before the cut those shares are $100/800=1/8$ in Air 1 and $700/800=7/8$ in Air 2. It changes as the cut grows.

<a id="theory-17.4.2-p9"></a>
The nitrate missing from the salt is still in the air. After the cut it is counted as nitric acid gas, and $B$ is unchanged. The right edge of the plot shows the cut of 200 in the table. Follow each curve back to the left to see what smaller cuts would do.

<a id="theory-17.4.2-fig1"></a>
![Line plot of dry ammonium nitrate after mixing, in micrograms per cubic metre, against the decrease in the ammonia total after mixing, from 0 to 200 nanomoles per cubic metre. Two invented equilibrium cases both start at 24.00. Gas amounts are after mixing with no decrease. Air 1 starts with excess ammonia gas (700 against 100 nanomoles per cubic metre of nitric acid gas) and its salt falls slightly, to 21.47. Air 2 starts with excess nitric acid gas (700 against 100 of ammonia gas) and its salt falls almost linearly to 9.63.](../../images/agricultural-ammonia/plot.svg)

[Figure 17.4.2.1](#theory-17.4.2-fig1) · Dry salt left after equal decreases in total ammonia. Both axes refer to the air after mixing with an equal volume of clean air, and the nitrate total is fixed on each curve. Both curves are calculated from [Equation 17.4.2.2](#theory-17.4.2-eq2) for the invented parcels. They compare equilibrium endpoints. The decrease of 200 nmol m⁻³ at the right edge comes from withholding 400 upwind. It is 20% of the ammonia total in Air 1 and 50% in Air 2.

### Which parcel loses more at the same percentage cut?

<a id="theory-17.4.2-p10"></a>
The cut was equal in amount, and it was 20% of one ammonia family and 50% of the other. Could that explain everything? Take 20% from both instead. Air 2 then goes from 400 to 320 and keeps 229.2 of salt.

| Cut in the ammonia family, once mixed | Salt lost, Air 1 (ammonia in excess) | Salt lost, Air 2 (nitrate in excess) |
| --- | ---: | ---: |
| Same amount, 200 nmol m⁻³ | 10.6% (a 20% cut) | 59.9% (a 50% cut) |
| Same percentage, 20% | 10.6% | 23.6% |

<a id="theory-17.4.2-p11"></a>
The gap narrows and the order survives. Notice too that neither parcel lost salt in proportion to its ammonia. A 20% cut took 10.6% in Air 1 and 23.6% in Air 2.

<a id="theory-17.4.2-p12"></a>
A large enough cut leaves no salt in either parcel. That happens once $A$ falls to $K/B$. In Air 1 that is $70{,}000/400=175$, a cut of 825 out of 1000. In Air 2 it is $70{,}000/1000=70$, a cut of 330 out of 400. Each cut is 82.5% of the starting ammonia total. The two percentages match because we swapped the totals. When $AB>K$ before the cut, the fraction needed is $1-K/(AB)$, and swapping $A$ and $B$ leaves their product at 400,000. Both decreases, 825 and 330 nmol m⁻³ after mixing, lie beyond the right edge of [Figure 17.4.2.1](#theory-17.4.2-fig1). “Excess” is therefore no guarantee of a small response. The size of the cut matters too.

<details class="theory-proof">
<summary>Show full derivation · The physical root and its sensitivity to ammonia</summary>

<a id="theory-17.4.2-p13"></a>
**There is exactly one answer.** Salt cannot exceed either family, so $x$ lies between 0 and the smaller of $A$ and $B$. Over that range the product $(A-x)(B-x)$ falls steadily from $AB$ to 0. If $AB>K>0$, it passes through $K$ once. If $AB\le K$, no positive $x$ will do and $x=0$. The gas product is then $AB$ and need not equal $K$.

<a id="theory-17.4.2-p14"></a>
**Find it.** Expand [Equation 17.4.2.1](#theory-17.4.2-eq1) and solve the quadratic, using $(A+B)^2-4AB=(A-B)^2$.

<a id="theory-17.4.2-eq3" tabindex="-1"></a>
[Equation 17.4.2.3](#theory-17.4.2-eq3) · Two roots, one of them physical

$$
\begin{aligned}
x^2-(A+B)\,x+AB-K&=0,\\
x&=\frac{A+B\pm\sqrt{(A-B)^2+4K}}{2}.\rule[-1em]{0pt}{1em}
\end{aligned}
$$

<a id="theory-17.4.2-p15"></a>
The square root is larger than the difference between $A$ and $B$. With the plus sign, $x$ would exceed the larger family and both gases would be negative. Only the minus sign is left, which is [Equation 17.4.2.2](#theory-17.4.2-eq2). For $A=800$ and $B=400$ it gives $x=(1200-\sqrt{440{,}000})/2=268.3$. The rejected root is 931.7, more than either family holds.

<a id="theory-17.4.2-p16"></a>
**Rewrite it for the computer.** Near the threshold the minus sign subtracts two nearly equal numbers. Multiply top and bottom by the sum of those numbers to avoid this.

<a id="theory-17.4.2-eq4" tabindex="-1"></a>
[Equation 17.4.2.4](#theory-17.4.2-eq4) · The same root without the subtraction

$$
x=\frac{2(AB-K)}{A+B+\sqrt{(A-B)^2+4K}}.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.4.2-p17"></a>
**How much does salt change for a small cut?** Hold $B$ and $K$ fixed and differentiate [Equation 17.4.2.1](#theory-17.4.2-eq1) while salt is present.

<a id="theory-17.4.2-eq5" tabindex="-1"></a>
[Equation 17.4.2.5](#theory-17.4.2-eq5) · Salt lost per unit of ammonia removed, for a very small cut

$$
\frac{dx}{dA}=\frac{B-x}{(A-x)+(B-x)}.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.4.2-p18"></a>
The response is nitric acid’s share of the two gases. It starts at $100/800=1/8$ in Air 1 and $700/800=7/8$ in Air 2. These slopes refer to the mixed air. Per unit of ammonia withheld upwind, multiply each slope by $f$. The slopes change with the size of the cut. Multiplying these starting values by 200 gives losses of 25 and 175, below the exact 31.7 and 179.6. Use the full solution for a finite cut.

<a id="theory-17.4.2-p19"></a>
**When does mixing remove the salt?** Let $A_\text{up}$ and $B_\text{up}$ be the ammonia and nitrate family totals in the parcel before it mixes, without a cut. With clean air, the two mixed totals multiply to $f^2A_\text{up}B_\text{up}$. Set this equal to $K$.

<a id="theory-17.4.2-eq6" tabindex="-1"></a>
[Equation 17.4.2.6](#theory-17.4.2-eq6) · Mixing factor at which the last salt disappears

$$
f=\sqrt{\frac{K}{A_\text{up}B_\text{up}}}=\sqrt{\frac{70{,}000}{2000\times800}}\approx0.209.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.4.2-p20"></a>
At or below this factor neither parcel holds salt before the cut, and there is nothing left to compare.

</details>

### Run it

<a id="theory-17.4.2-p21"></a>
The program separates the two steps. The loop does the mixing by multiplying each upwind total by `MIXING_FACTOR`, which is $f$. The function `dry_salt_mass` then takes the two family totals of whatever air we give it and returns the salt at equilibrium. It uses [Equation 17.4.2.4](#theory-17.4.2-eq4), a rewritten form of [Equation 17.4.2.2](#theory-17.4.2-eq2) from the derivation above. It gives the same answer with less rounding error when $AB$ is close to $K$. Totals are in nmol m⁻³. One nanomole of salt weighs 80 ng, so the last line multiplies by 0.080 to give µg m⁻³. Each cut is printed twice, upwind and then mixed.

```python
from math import sqrt

SALT_MOLAR_MASS = 80.0  # g mol^-1, rounded
MIXING_FACTOR = 0.5  # one volume of parcel air plus one of clean air


def dry_salt_mass(ammonia_family, nitrate_family, gas_product=70_000):
    """Return dry ammonium nitrate at equilibrium, in ug m^-3.

    Give both totals in nmol m^-3 and gas_product in (nmol m^-3)^2.
    """
    excess_product = ammonia_family * nitrate_family - gas_product
    if excess_product <= 0:
        return 0.0  # the gases alone can hold everything
    total_gas = sqrt((ammonia_family - nitrate_family) ** 2 + 4 * gas_product)
    salt = 2 * excess_product / (ammonia_family + nitrate_family + total_gas)
    return salt * SALT_MOLAR_MASS / 1000  # ng to ug


parcels = {  # upwind ammonia and nitrate families, nmol m^-3
    "Air 1 (ammonia in excess)": (2000, 800),
    "Air 2 (nitrate in excess)": (800, 2000),
}
print("Cuts in nmol m^-3, upwind -> mixed")
for name, (upwind_ammonia, upwind_nitrate) in parcels.items():
    ammonia = MIXING_FACTOR * upwind_ammonia
    nitrate = MIXING_FACTOR * upwind_nitrate
    mass_before = dry_salt_mass(ammonia, nitrate)
    print(f"{name}: {mass_before:.2f} ug m^-3 of dry salt")
    cuts = {"same amount": 400, "same 20%": 0.20 * upwind_ammonia}
    for label, upwind_cut in cuts.items():
        if upwind_cut > upwind_ammonia:
            raise ValueError("The cut exceeds the ammonia total")
        mixed_cut = MIXING_FACTOR * upwind_cut
        print(f"  {label}, {upwind_cut:.0f} -> {mixed_cut:.0f}: ", end="")
        if mass_before == 0:
            print("no salt to lose")
            continue
        mass_after = dry_salt_mass(ammonia - mixed_cut, nitrate)
        loss = 1 - mass_after / mass_before
        print(f"{mass_after:.2f} ug m^-3, {loss:.1%} lost")
```

```text
Cuts in nmol m^-3, upwind -> mixed
Air 1 (ammonia in excess): 24.00 ug m^-3 of dry salt
  same amount, 400 -> 200: 21.47 ug m^-3, 10.6% lost
  same 20%, 400 -> 200: 21.47 ug m^-3, 10.6% lost
Air 2 (nitrate in excess): 24.00 ug m^-3 of dry salt
  same amount, 400 -> 200: 9.63 ug m^-3, 59.9% lost
  same 20%, 160 -> 80: 18.33 ug m^-3, 23.6% lost
```

<a id="theory-17.4.2-p22"></a>
In Air 1 the two cuts are the same cut, because 20% of 2000 is 400. Now look at the air before it mixed, without a cut. Its totals can go straight into the function, as `dry_salt_mass(2000, 800)` or `dry_salt_mass(800, 2000)`. If the upwind air was also at dry equilibrium, at the same temperature and so the same $K$, both parcels held 59.54 µg m⁻³ of salt. That is the 744 nmol m⁻³ on the map. Dilution alone would halve it to 29.77. We found 24.00. Where did the rest go?

### Does the journey only thin the salt?

<a id="theory-17.4.2-p23"></a>
It evaporated. Imagine separating dilution from the return to equilibrium, in the history without a cut. Dilution halves each gas as well as the salt, so the gas product drops to a quarter of $K$. In Air 1 the salt falls from 744 to 372 nmol m⁻³, and the nitric acid gas from 56 to 28. Then 72 of salt evaporates. That leaves 300 of salt and raises the nitric acid to 100, which restores the product to $K$. The concentration of an inert tracer released into the same parcel would fall by exactly half, since the same amount now fills twice the volume. The ratio of salt to tracer falls by 19%, although no nitrogen was lost to the ground. A falling ratio during *regional transport*, the journey downwind, is therefore no proof of deposition. With enough clean air the salt vanishes altogether. In our parcels, without a cut, that happens when $f$ is [about 0.21](#theory-17.4.2-eq6), or 21%, or less. After a cut, less clean air is enough.

<a id="theory-17.4.2-p24"></a>
Our journey has no clock. In typical polluted air, fine particles can approach equilibrium with the gases within minutes. Where particles are scarce, equilibration can take hours. Large particles in cold air with little aerosol mass can also take hours [[1]](#sp "Seinfeld & Pandis (2016) · §12.5, pp. 529 and 531 · Equilibration times depend on particle number, size, mass concentration and temperature."). A real journey would also bring new emissions, fresh nitric acid, losses to the ground, and changes of temperature. The calculation gives an endpoint. It cannot say when a change at a farm would show up in particles downwind.

### Can we tell which gas limits the salt over Chesapeake Bay?

<a id="theory-17.4.2-p25"></a>
We know both ledgers of our parcels because we invented them. Outdoors they must be measured. In the summer of 2018 the OWLETS-2 campaign measured ammonia gas and the ions in fine particles, those counted as PM₂.₅, at Hart-Miller Island in Chesapeake Bay. Each entry below is the mass of one gas or ion by itself, where our parcels gave the mass of a whole salt. The authors’ main comparison used two reference stations, one for the gas and another for the ions [[4]](#balasus "Balasus et al. (2021) · §2.1, p. 13052 · Campaign dates, data gaps, and the separate reference stations for ammonia gas and particle ions.").

| Mean mass of each species, µg m⁻³ | Hart-Miller Island, 4 June–5 July | Beltsville, June–August | HU-Beltsville, June–August |
| --- | ---: | ---: | ---: |
| Ammonia gas | 3.83 | 1.20 | |
| Particulate ammonium | 0.38 | | 0.23 |
| Particulate nitrate | 0.36 | | 0.14 |
| Particulate sulfate | 1.11 | | 0.94 |

<a id="theory-17.4.2-p26"></a>
Ammonia, ammonium, and nitrate were all higher on the island, while the difference in sulfate was not significant [[4]](#balasus "Balasus et al. (2021) · §§3.1–3.2, p. 13054 · Means at the three stations and the reported significance of each difference."). Did extra ammonia cause the higher particle concentrations? The table cannot settle that question. It compares about a month on the island with a whole summer at Beltsville and HU-Beltsville, about 46 and 50 km away. Neither of those stations has both the gas and the ions in this comparison. With reference periods that overlapped the campaign, the authors judged the overall comparison similar, although the ammonium gap looks smaller in their revised plot [[5]](#reply "Balasus et al. (2021) · Reply to Referee 2, p. 4 and Fig. 2R, p. 6 · Overlapping two-week periods. The visual comparison of ammonium is ours."). Neither comparison follows a dated change in emissions, so neither establishes a response or a delay.

<a id="theory-17.4.2-p27"></a>
What can we take from the island? The [chemical mass balance used to trace primary sources](../climate/receptor-models.md#theory-9.4.1-p1) assumes that each fitted species survives the trip unchanged. Here nitrogen can move between gas and particles. The island’s particles held several ions, so count the ammonia family more broadly, as the ammonia gas plus all the particulate ammonium, whatever ion it accompanies. Dividing the two means by 17.0 and 18.0 g mol⁻¹ gives about 225 nmol m⁻³ of ammonia gas and 21 of ammonium, though the records have gaps and the means need not cover the same hours. By these means, roughly nine tenths of the family was gas. A large gas fraction alone cannot tell us which family is in excess. That comparison needs the nitrate total too. The particle instrument removed nitric acid gas before the ions were counted [[4]](#balasus "Balasus et al. (2021) · §2.3, p. 13053 · Denuders upstream of the particle sampler removed acidic gases, including nitric acid."), and the study reports no concentration for it. We cannot call the island an Air 1 or an Air 2.

### What the dry salt leaves out

<a id="theory-17.4.2-p28"></a>
*Other partners.* In our dry salt, ammonium and nitrate come in equal numbers. The island’s mean nitrate, divided by 62.0 g mol⁻¹, is only about 6 nmol m⁻³, against 21 of ammonium. These are averages over many particles and hours, so they do not give the composition of any one particle. They do suggest that ammonium had partners besides nitrate, and the island’s particles also held sulfate. In a dry calculation that fully neutralizes sulfuric acid first, each sulfate ties up two ammonium ions. In a liquid particle, ammonium sulfate can also favor particulate nitrate by lowering the equilibrium gas product [[1]](#sp "Seinfeld & Pandis (2016) · §10.4.4, pp. 435–437, Eq. 10.100 · Free ammonia in the solid example and the opposing effect of sulfate in solution."). Subtracting bound ammonia alone would miss that second effect.

<a id="theory-17.4.2-p29"></a>
*Water.* In humid air the salt can dissolve, and a fixed $K$ no longer describes it [[1]](#sp "Seinfeld & Pandis (2016) · pp. 432–433, Eqs. 10.92–10.99 · Aqueous ammonium nitrate requires water content and activity coefficients."). For the role of water, start with [activity in a solution](../thermodynamics/vapor-pressure.md#theory-4.1.2-p1). The [wetting and drying example](../thermodynamics/nonideal-mixtures.md#theory-4.2.5-p2) uses ammonium sulfate, so its humidity thresholds belong to a different salt. Even when the salt dissolves, we can still ask which gas limits its formation. One calculation for a polluted area, with sulfate and moist air, also finds a region where ammonia controls the salt and another where nitric acid does. Rural areas with large ammonia emissions are often in the second [[1]](#sp "Seinfeld & Pandis (2016) · p. 438 and Fig. 10.24 · Ammonia-limited and nitric acid-limited regions, whose boundary depends on temperature, humidity, sulfate, and other ions."). The boundary moves with the conditions, so the limiting gas must be assessed for each case.

<a id="theory-17.4.2-p30"></a>
*The rest of the particle mass.* Our percentages are shares of one salt. If the particles also hold material that does not respond, the total particle mass falls by a smaller percentage.

<a id="theory-17.4.2-p35"></a>
What would we have to measure to predict the response to a cut? Return to the single dry salt at equilibrium. Each row of the table takes one kind of evidence and asks what it settles and what it leaves open.

| Evidence in the one-salt model | What it can settle | What stays open |
| --- | --- | --- |
| A yearly ammonia inventory | How much was released, sorted by origin or by site | The concentration in any parcel, and the partner |
| The salt alone | How much of each family is in the particles | How the salt responds to a cut |
| Positive salt and one gas | One family total | The other, unless $K$ is known and applies |
| The salt and both gases | Both family totals | The response, until the change in each family and the conditions are given |

### Try a changed case

<a id="theory-17.4.2-p31"></a>
Decide on an answer before reading ours. All amounts are in nmol m⁻³ in the mixed air. Unless a question gives other totals, start from the mixed ammonia and nitrate totals before the cut, 1000 and 400 in Air 1 and 400 and 1000 in Air 2.

1. Remove 200 from the *nitrate* family and leave the ammonia alone. Which parcel loses more salt?
2. Remove 200 from *both* families. How much salt does each parcel lose?
3. A third parcel has family totals of 200 and 300. How much salt would an ammonia cut remove?
4. The air warms and $K$ rises to 160,000, while both totals stay the same. How much salt is left?
5. Two stations report the same particulate ammonium nitrate. Will the same cut in ammonia have the same effect at both?
6. Remove 200 from the ammonia family and, at the same time, 250 from the nitrate family. Does Air 2 still lose more salt?

<a id="theory-17.4.2-p36"></a>
*To check with the program*, give `dry_salt_mass` the new totals directly. They are already mixed, so do not multiply them by `MIXING_FACTOR`. The function returns µg m⁻³. Divide by 0.080 µg per nmol to get back to nmol m⁻³. Question 4 alone needs a different gas product, as in `dry_salt_mass(1000, 400, gas_product=160_000)`. The other questions keep the default.

<a id="theory-17.4.2-p32"></a>
*Answers.*

1. Air 1. The roles swap, so it loses 179.6 and Air 2 loses 31.7.
2. Exactly 200 each. With 100 of salt left, the gases are still 700 and 100 in Air 1 and 100 and 700 in Air 2, and their product is still 70,000.
3. None. $200\times300=60{,}000$ is below $K$, so there was no dry salt to remove.
4. 200 in each. The gases are then 800 and 200, and $800\times200=160{,}000$. A third of the salt has gone without any change in emissions.
5. We cannot tell. The salt does not say how much of either gas surrounds it. With positive salt and a known $K$, one gas would fix the other if the dry equilibrium applies. Measuring both lets us check their product.
6. No, the order reverses. The totals become 800 and 150 in Air 1 and 200 and 750 in Air 2. `dry_salt_mass(800, 150)` and `dry_salt_mass(200, 750)` give 4.47 and 7.47 µg m⁻³. Air 1 keeps 55.9 nmol m⁻³ of salt and Air 2 keeps 93.4, so they lose 81% and 69%. Our ranking was for a cut in ammonia with the nitrate family held fixed.

### What the salt could and could not tell us

<a id="theory-17.4.2-p33"></a>
We began with two parcels that no measurement of the salt could tell apart. With the nitrate family held fixed, the same cut in ammonia left Air 1 with 11% less salt and Air 2 with 60% less. In Air 1, ammonia dominated the leftover gases and most of the decrease appeared in gas. In Air 2, nitric acid dominated and most of the decrease appeared in salt. Part of the gap came from comparing equal amounts, since equal percentages gave 11% and 24%. The order did not change. It can change if the nitrate family falls too.

> For one dry salt at equilibrium, equal salt does not mean an equal response to a cut in ammonia. Measure both gases along with the salt, state the size of the cut, and say whether the nitrate family stays fixed. The result is an endpoint. It gives no arrival time and no forecast of total particle mass.

### Closing the chapter

<a id="theory-17.4.2-p34"></a>
This chapter followed material between a farm and the air. Two canopies received [the same flux](canopy-exchange.md#theory-17.1) and kept different amounts on their leaves. Two sprays shared [a median](spray-spectra.md#theory-17.2) and differed in their finest drops. A [second particle peak](delayed-release.md#theory-17.3) fitted several sources. Two parcels held the same salt and answered the same cut differently. What else could have produced the same observation? The answer tells us what to measure next.

Take that question into a [spray dryer](../industry/industrial-sprays-and-drying.md#theory-18.1-p1). If two grains contain the same mass of solid, must they have the same diameter?

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics: From Air Pollution to Climate Change*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). P. 427, Table 10.7. §10.4.3, pp. 430–433, Eqs. 10.87, 10.89–10.90 and 10.92–10.99. §10.4.4, pp. 435–438, Eq. 10.100 and Fig. 10.24. §12.5, pp. 529 and 531. The balance, threshold test and root choice follow the worked examples on pp. 431–433 and 436. The two parcels, the hand bounds, and the combination of mixing with equilibrium are our own. Return to [the reaction](#theory-17.4-p1), [the gas product](#theory-17.4.2-p1), [its size](#theory-17.4.2-p2), [the time to equilibrium](#theory-17.4.2-p24), [sulfate](#theory-17.4.2-p28) or [water and the two regimes](#theory-17.4.2-p29).

<a id="amclim1"></a>
[2] J. Jiang, D. S. Stevenson and M. A. Sutton (2024). A dynamical process-based model for quantifying global agricultural ammonia emissions – AMmonia–CLIMate v1.0 (AMCLIM v1.0) – Part 1: Land module for simulating emissions from synthetic fertilizer use. *Geoscientific Model Development* 17, 8181–8222. [doi:10.5194/gmd-17-8181-2024](https://doi.org/10.5194/gmd-17-8181-2024). Abstract, p. 8181. Pp. 8192, 8200 and 8204. Return to [the 2010 budget](#theory-17.4.1-p1) or [canopy recapture and the timing test](#theory-17.4.1-p3).

<a id="amclim2"></a>
[3] J. Jiang, D. S. Stevenson, A. Uwizeye, G. Tempio, A. Falcucci, F. Casu and M. A. Sutton (2025). A dynamical process-based model for quantifying global agricultural ammonia emissions – AMmonia–CLIMate v1.0 (AMCLIM v1.0) – Part 2: Livestock farming. *Geoscientific Model Development* 18, 5051–5099. [doi:10.5194/gmd-18-5051-2025](https://doi.org/10.5194/gmd-18-5051-2025). Pp. 5071–5072 and 5074. The sums and shares in our table are our own. Return to [the 2010 budget](#theory-17.4.1-p1) or [gross emission](#theory-17.4.1-p3).

<a id="balasus"></a>
[4] N. Balasus, M. A. Battaglia Jr., K. Ball, V. Caicedo, R. Delgado, A. G. Carlton and C. J. Hennigan (2021). Urban aerosol chemistry at a land–water transition site during summer – Part 1: Impact of agricultural and industrial ammonia emissions. *Atmospheric Chemistry and Physics* 21, 13051–13065. [doi:10.5194/acp-21-13051-2021](https://doi.org/10.5194/acp-21-13051-2021). §§2.1 and 2.3, pp. 13052–13053. §§3.1–3.2, p. 13054. The conversion to nmol m⁻³ is ours. Return to [the three stations](#theory-17.4.2-p25), [their means](#theory-17.4.2-p26) or [the missing gas](#theory-17.4.2-p27).

<a id="reply"></a>
[5] N. Balasus et al. (2021). [Authors’ reply to referees on the OWLETS-2 study](https://acp.copernicus.org/preprints/acp-2021-365/acp-2021-365-AC1-supplement.pdf). Public discussion of [4], reply to Referee 2, p. 4 and Fig. 2R, p. 6. Return to [the comparison periods](#theory-17.4.2-p26).
