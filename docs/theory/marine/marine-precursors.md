---
theorySection: true
theorySymbols:
  N: local-number-concentration@theory-11.4.1-p2
  f: local-activated-fraction@theory-11.4.1-p2
  i: local-size-bin@theory-11.4.1-p2
  E: local-enrichment-factor@theory-11.4.1-p9
  F: local-upward-gas-flux@theory-11.4.1-p14
  k: local-gas-transfer-velocity@theory-11.4.1-p14
  C: local-dissolved-dms-concentration@theory-11.4.1-p14
  q: local-gas-supply-per-volume@theory-11.4.2-p2
  h: local-layer-depth@theory-11.4.2-p2
  G: local-remaining-dimethyl-sulfide@theory-11.4.2-p2
  P: local-oxidized-sulfur@theory-11.4.2-p2
  τ: local-oxidation-lifetime@theory-11.4.2-p2
  t: local-elapsed-time@theory-11.4.2-p2
  κ: local-hygroscopicity-parameter@theory-11.4.2-p11
  s: local-supersaturation@theory-11.4.2-p11
  D: local-dry-diameter@theory-11.4.2-p11
description: See how the same rise in cloud condensation nuclei can come from more particles or from easier activation, and what a marine field test must measure to tell sea spray from sulfur gas.
---

# 11.4 Marine precursors and cloud-active particles

<a id="theory-11.4"></a>
<a id="theory-11.4-fig1"></a>
![A bursting bubble releases spray. Dimethyl sulfide leaves the sea separately. Some oxidation products collect on the spray and on another particle already aloft. Dashed arrows show that either particle could become the nucleus of a cloud droplet.](../../images/marine-precursors/toc.svg)

<a id="theory-11.4-p1"></a>
Over the same sea, at the same wind, the number of particles that can form cloud drops rises from 60 to 70 per cm³. Did the sea make more spray? These particles are *cloud condensation nuclei* (CCN), counted here at 0.30% supersaturation. That means the water vapor pressure is 0.30% above equilibrium over flat liquid water at the same temperature. In our example, the air holds 100 small particles per cm³, of which 20% activate (grow into cloud drops at this supersaturation), and 50 large ones, of which 80% activate. That gives 20 + 40 = 60. Add 50 small particles per cm³ of which 10 activate, and the count becomes 70. Keep them at 100, let 30% of them activate, and the count is 70 again. The first change adds particles. The second can happen when a gas from the sea is oxidized and its products condense on particles already in the air. A rise in CCN at constant wind therefore cannot be assigned to sea spray alone.

## Knowledge graph

<a id="theory-11.4-fig2"></a>
<img src="../../images/marine-precursors/graph.svg" width="360" alt="In one dry-size bin, 150 particles per cubic centimeter with 20% active and 100 with 30% active both give 30 active particles per cubic centimeter. Growth can make particles activate within a bin even at fixed composition. It can also move particles between bins. Spray can change number and composition. The outer ring shows water. New particles must survive and grow to contribute.">

<a id="theory-11.4-p2"></a>
The map follows the small particles. They supply 20 and then 30 nuclei per cm³. The large particles supply another 40 throughout. Start with the two ways to reach 30 at the top. Then follow the arrows up from the sea to see what can change the *number* of particles and the *fraction* that activate. Spray acts directly on number. Its organic matter can also change the fraction. The gas route needs time, because the gas must first react. Its products can then enlarge existing particles or help to form new ones. Both routes begin at the same water and end in the same count, so the count alone does not show which one was taken. What would we need to measure to separate the two changes?

<a id="theory-11.4.1"></a>
## 11.4.1 Counts, spray enrichment and gas transfer

<a id="theory-11.4.1-p1"></a>
[Section 11.3](spray-flux.md#theory-11.3.3-p18) counted particles crossing a plane 10 m above the sea per unit area and time. Here we sample a volume of air and ask how many particles in it can form drops. Converting a flux to a concentration requires a mixing depth, an elapsed time and a budget of gains and losses. Our two size bins describe a new sample. To *activate*, a particle must pass the [peak of its Köhler curve](../clouds/kohler-activation.md#theory-6.1.2-p1), the highest supersaturation at which it is still in balance with the air. This is its *critical supersaturation*. At the 0.30% supersaturation used here, the water vapor pressure is 1.003 times the equilibrium pressure over flat liquid water at the same temperature.

<a id="theory-11.4.1-p2"></a>
Sort the particles by dry diameter into a small bin, 50 nm up to but excluding 70 nm, and a large bin, 70 through 200 nm. Let $N_i$ be the number of particles per cm³ in bin $i$, and $f_i$ the *activated fraction*, the share of them that activate at the chosen supersaturation. For bins that do not overlap and hold all the particles that can activate,

<a id="theory-11.4.1-eq1"></a>
[Equation 11.4.1.1](#theory-11.4.1-eq1)

$$
N_\text{CCN}=\sum_i N_i\,f_i .
$$

<a id="theory-11.4.1-p3"></a>
Suppose an instrument that selects particles by size reports both factors for each bin. All values are chosen to make the arithmetic clear.

| Case at 0.30% | Small, $N$ (cm⁻³) | Small, $f$ | Large, $N$ (cm⁻³) | Large, $f$ | All particles (cm⁻³) | CCN (cm⁻³) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 100 | 20% | 50 | 80% | 150 | 60 |
| More small particles | 150 | 20% | 50 | 80% | 200 | 70 |
| Small ones activate more easily | 100 | 30% | 50 | 80% | 150 | 70 |

<a id="theory-11.4.1-p4"></a>
The large bin supplies 40 nuclei per cm³ in every row. The second row assumes that the added particles activate in the same proportion as the original ones. If all 50 additions activated, the total would reach 110 instead of 70. We cannot assume a 20% share for fresh spray without measuring it. Total number separates the last two rows, since it rises by 50 in one and stays at 150 in the other. Size bins show where the change took place.

### How much belongs to number?

<a id="theory-11.4.1-p5"></a>
Often both factors change. Let the small bin go to 120 particles per cm³ with 25% activated. Predict the total before you read on. It is $120\times0.25+40=70$ once more. Sum the changes in all bins to get the change in total CCN. An empty bin contributes zero nuclei, but its activated fraction is undefined. If the bin is empty at either observation, subtract the two active counts directly. For a bin populated at both times, drop the index $i$ and write $Nf$ for its contribution. For a bin that starts at $N_0$ and $f_0$, let $\Delta N$ and $\Delta f$ be the final values minus the initial ones. The change in this bin’s contribution to the count is

<a id="theory-11.4.1-eq2"></a>
[Equation 11.4.1.2](#theory-11.4.1-eq2)

$$
\Delta(Nf)=f_0\,\Delta N+N_0\,\Delta f+\Delta N\,\Delta f .
$$

<details class="theory-proof">
<summary>Show full derivation · Splitting a change in the count</summary>

<a id="theory-11.4.1-p6"></a>
Write the final number as $N_0+\Delta N$ and the final fraction as $f_0+\Delta f$. Subtract the initial product $N_0f_0$ from the final product.

<a id="theory-11.4.1-eq3" tabindex="-1"></a>
[Equation 11.4.1.3](#theory-11.4.1-eq3) · Change in one bin

$$
\begin{aligned}
\Delta(Nf)&=(N_0+\Delta N)(f_0+\Delta f)-N_0f_0 \\[4pt]
&=f_0\,\Delta N+N_0\,\Delta f+\Delta N\,\Delta f .
\end{aligned}
$$

<a id="theory-11.4.1-p7"></a>
Nothing was approximated, so the three terms add exactly. If only the number changes, $\Delta f=0$ and one term is left. If only the fraction changes, $\Delta N=0$ and again one term is left. For several bins, add the result over the bins.

</details>

<a id="theory-11.4.1-p8"></a>
In the mixed case the terms are $0.20\times20=4$, $100\times0.05=5$ and $20\times0.05=1$. The last term belongs to both changes, and assigning it to one of them is a convention. The terms describe what happened to the count. They do not name a cause. Extra small particles can come from spray, from new particles that have grown, or from other air. The fraction can rise because particles grew within the bin or because their composition changed.

### What spray brings

<a id="theory-11.4.1-p9"></a>
Constant wind does not hold the spray constant. Surface-active organic matter can collect on a rising bubble. When the bubble bursts, some of that material leaves with the spray [[1]](#fuentes-one "Fuentes et al. (2010) · p. 9296 · Bubble scavenging and transfer to the air."). The *enrichment factor* $E$, a pure number, compares the ratio of organic matter to sodium in the particles with the same ratio in the water below [[2]](#lj "Liss & Johnson (2014) · Ch. 4, section 4.2.1.1, pp. 174–175 · Enrichment factor as a particle ratio to a major seawater constituent, typically sodium, divided by the bulk seawater ratio."),

<a id="theory-11.4.1-eq4"></a>
[Equation 11.4.1.4](#theory-11.4.1-eq4)

$$
E=\frac{(\text{organic mass}/\text{sodium mass})_\text{particle}}
{(\text{organic mass}/\text{sodium mass})_\text{seawater}} .
$$

<a id="theory-11.4.1-p10"></a>
If seawater holds 1 g of organic matter per 10 kg of sodium and the particles hold 1 g per 10 g, then $E=1000$. That is a statement about composition. It does not tell us how many particles were made. To find out whether enrichment affects activation, compare particles of the same dry size.

<a id="theory-11.4.1-p11"></a>
Two sets of experiments by Fuentes and colleagues show why number and fraction need separate measurements. In the first, a plunging jet made spray on board a ship from sampled seawater. Water from a biologically productive area gave more particles below 100 nm in dry diameter, and the most common size was about 40 nm instead of 52 nm outside that area [[1]](#fuentes-one "Fuentes et al. (2010) · section 4.3, pp. 9308–9309, Fig. 12 · Modal size and number of particles generated on board from sampled seawater."). Different water, passed through the same kind of generator, changed both number and size.

<a id="theory-11.4.1-p12"></a>
In the second, the group selected dry particles of 40 to 110 nm made in the laboratory. Organic matter released by algae generally raised the critical supersaturation, by 5 to 24% in the authors’ summary, compared with particles of the same dry size made from artificial seawater [[3]](#fuentes-two "Fuentes et al. (2011) · section 3.3, p. 2593, Figs. 6 and 7 · Critical supersaturation at fixed dry size with and without algal exudate."). A particle that needed 0.26% would then need 0.27 to 0.32%. In air at 0.30% it might pass or fail. Here the dry size was fixed. In the [residue calculation](spray-drops.md#theory-11.2.3-p9), we followed one drop and let the dry size change. The percentage applies to the supersaturation a particle needs. It is not a loss of 5 to 24% of the CCN.

<a id="theory-11.4.1-p13"></a>
So productive water made more small particles, and algal matter generally made particles of a given size harder to activate. The two results came from different waters and cannot be multiplied into one change in CCN. Neither experiment counted the nuclei present over the ocean.

### What leaves as gas

<a id="theory-11.4.1-p14"></a>
Seawater can also release *dimethyl sulfide* (DMS), a gas that comes from plankton and carries one sulfur atom per molecule. The [spray budget](spray-flux.md#theory-11.3.1-p2) counted particles. Here the upward flux $F$ of DMS, in nmol m⁻² per day, is an overall *transfer velocity* on a water concentration basis $k$, in m per day, times a concentration difference [[2]](#lj "Liss & Johnson (2014) · Ch. 2, Eq. 2.1, p. 56, and Eqs. 2.22–2.24, p. 77 · Transfer velocity as flux over concentration difference, and its form for two layers with solubility."). Let $C$ be the concentration of dissolved DMS. The excess $\Delta C$ is $C$ minus the concentration that would be in balance with the air above, in nmol m⁻³ of water. Then

<a id="theory-11.4.1-eq5"></a>
[Equation 11.4.1.5](#theory-11.4.1-eq5)

$$
F=k\,\Delta C .
$$

<a id="theory-11.4.1-p15"></a>
At equilibrium the flux is zero. If the water holds less than the equilibrium concentration, the flux points into the sea. For an illustrative upward flux, take $k=2$ m per day and an excess of 3 nmol per liter, which is 3000 nmol m⁻³. The flux is 6000 nmol m⁻² per day. Wind can change $k$, and biological activity can change the dissolved concentration. At constant wind the gas flux can still change with the water. Wind also drives spray, so a windier day can raise both.

<a id="theory-11.4.1-p16"></a>
We cannot add this flux to a particle flux, because one counts molecules and the other counts particles. The spray can be tested for activation as soon as it is in the air. The gas has no activated fraction. What has to happen before it can change the count?

<a id="theory-11.4.2"></a>
## 11.4.2 Sulfur processing and activation

<a id="theory-11.4.2-p1"></a>
First the DMS has to react. Hydroxyl radicals can oxidize it by day and nitrate radicals by night [[2]](#lj "Liss & Johnson (2014) · Ch. 1, p. 10 · Oxidants of dimethyl sulfide."). The faster these reactions consume DMS, the shorter its lifetime. The air moves on meanwhile. At 10 m s⁻¹ it travels 432 km in 12 h, so the effect of the gas can appear far from the water that released it.

### Same supply, different clock

<a id="theory-11.4.2-p2"></a>
During those 12 hours, how much of the sulfur supplied by the sea reacts? Choose two illustrative lifetimes, 6 h and 24 h, to isolate the effect of reaction speed. Track only sulfur supplied during the crossing. Hold the flux fixed and mix the input uniformly through a layer of depth $h=500$ m. The *supply* $q=F/h$ is 12 nmol S m⁻³ per day, or 0.5 nmol S m⁻³ per hour. Let $G$ be the sulfur still present as DMS and $P$ the sulfur that has been oxidized, whatever the product, both in nmol of sulfur per m³ of air. Both start at zero. Let $\tau$ be the *lifetime*, the time in which oxidation alone would reduce a fixed amount of DMS to about 37% ($1/e$), and $t$ the time over the sea, both in hours. Use the hourly supply with these times. With constant $q$ and $\tau$ and no other gain or loss,

<a id="theory-11.4.2-eq1"></a>
[Equation 11.4.2.1](#theory-11.4.2-eq1)

$$
\begin{aligned}
G&=q\,\tau\left(1-e^{-t/\tau}\right), \\[4pt]
P&=q\,t-G .
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Constant supply and a constant lifetime</summary>

<a id="theory-11.4.2-p3"></a>
Supply adds DMS at rate $q$. Oxidation transfers sulfur from DMS to products at the instantaneous rate $G/\tau$, in nmol S m⁻³ h⁻¹.

<a id="theory-11.4.2-eq2" tabindex="-1"></a>
[Equation 11.4.2.2](#theory-11.4.2-eq2) · Budgets of both pools

$$
\begin{aligned}
\frac{dG}{dt}&=q-\frac{G}{\tau}, \\[4pt]
\frac{dP}{dt}&=\frac{G}{\tau} .
\end{aligned}
$$

<a id="theory-11.4.2-p4"></a>
Multiply the first line by $e^{t/\tau}$. The two terms with $G$ combine into one derivative, which we integrate from $G=0$ at $t=0$.

<a id="theory-11.4.2-eq3" tabindex="-1"></a>
[Equation 11.4.2.3](#theory-11.4.2-eq3) · Integration

$$
\begin{aligned}
\frac{d}{dt}\left(G\,e^{t/\tau}\right)&=q\,e^{t/\tau}, \\[4pt]
G\,e^{t/\tau}&=q\,\tau\left(e^{t/\tau}-1\right) .
\end{aligned}
$$

<a id="theory-11.4.2-p5"></a>
Divide by $e^{t/\tau}$ for the first line of [Equation 11.4.2.1](#theory-11.4.2-eq1). Adding the two budgets gives $d(G+P)/dt=q$. Both pools start empty, so $G+P=qt$, which is the second line. Two limits check the result. For $t$ much shorter than $\tau$, $P$ is close to $qt^2/(2\tau)$, because little DMS has had time to react. For $t$ much longer than $\tau$, $G$ levels off at $q\tau$ and the products grow as fast as the supply.

</details>

<a id="theory-11.4.2-p6"></a>
Of the 6 nmol S m⁻³ supplied in 12 hours, oxidation consumes 3.41 nmol S m⁻³ at the shorter lifetime and 1.28 at the longer one. Reducing the lifetime from 24 h to 6 h increases oxidized sulfur by a factor of 2.7. The factor is smaller than four because faster loss leaves less DMS to react. The wind, the water and the gas flux are the same in both cases.

<a id="theory-11.4.2-fig1"></a>
<img src="../../images/marine-precursors/plot.svg" width="640" alt="Two panels for a chosen marine layer with constant supply of dimethyl sulfide. Panel a shows sulfur in nanomoles per cubic meter against time from 0 to 12 hours. The total supplied rises in a straight line to 6.00. Oxidized sulfur curves upward below it, to 3.41 for a lifetime of 6 hours and 1.28 for 24 hours. Panel b divides the 6.00 at 12 hours. With a 6-hour lifetime, 3.41 is oxidized and 2.59 is still dimethyl sulfide. With a 24-hour lifetime, 1.28 is oxidized and 4.72 remains.">

[**Figure 11.4.2.1.**](#theory-11.4.2-fig1) The same sulfur supply processed at two speeds. (a) Oxidized sulfur trails the supply, more so for the longer lifetime. (b) At 12 h both cases hold 6.00 nmol S m⁻³, divided between products and remaining DMS. These are amounts of sulfur, not numbers of particles. The inputs are chosen, and no sulfur leaves the layer.

<a id="theory-11.4.2-p7"></a>
Keep the lifetime at 24 h and double the transfer velocity from 2 to 4 m per day. At the lower speed, 1.28 nmol S m⁻³ had reacted after 12 h, or 21.3% of the supply. Predict both the amount and the percentage at the higher speed before running the code.

```python
import math

dissolved_excess = 3000.0  # nmol per m3 of water
layer_depth = 500.0  # m
hours_over_sea = 12.0
# Transfer velocity (m per day) and oxidation lifetime (h).
cases = ((2.0, 6.0), (2.0, 24.0), (4.0, 24.0))

print("velocity  lifetime  supplied  oxidized  remaining  share")
for transfer_velocity, lifetime in cases:
    flux = transfer_velocity * dissolved_excess  # nmol m-2 per day
    supply = flux / layer_depth / 24  # nmol m-3 per hour
    supplied = supply * hours_over_sea
    remaining = supply * lifetime * (1 - math.exp(-hours_over_sea / lifetime))
    oxidized = supplied - remaining
    print(
        f"{transfer_velocity:8.0f}  {lifetime:8.0f}  {supplied:8.2f}"
        f"  {oxidized:8.2f}  {remaining:9.2f}  {oxidized / supplied:5.1%}"
    )
```

```text
velocity  lifetime  supplied  oxidized  remaining  share
       2         6      6.00      3.41       2.59  56.8%
       2        24      6.00      1.28       4.72  21.3%
       4        24     12.00      2.56       9.44  21.3%
```

<a id="theory-11.4.2-p8"></a>
Every amount doubles in the third row, but the oxidized share stays at 21.3%. In this model the share depends only on $t/\tau$. The oxidized amount depends on the supply as well. At a given travel time, the oxidized amount alone cannot separate supply from reaction speed. Real air is less tidy. Oxidants follow the sun, the layer exchanges air with its surroundings, and rising DMS in the air reduces $\Delta C$.

### Where does the sulfur go?

<a id="theory-11.4.2-p9"></a>
How much of that oxidized sulfur ends up as sulfate on particles? The budget tracks only the disappearance of DMS. DMS turns into several products, among them sulfur dioxide and methanesulfonic acid. Further oxidation of sulfur dioxide in air can produce sulfuric acid, the acid vapor in the opening figure. It can condense on existing particles or [help form new ones](../dynamics/nucleation-survival.md#theory-5.1.1-p14) with other vapors. Model estimates of the share that becomes sulfur dioxide run from 31 to 98% in one compilation [[2]](#lj "Liss & Johnson (2014) · Ch. 1, p. 10 · Compiled conversion efficiency of dimethyl sulfide to sulfur dioxide, average 71 percent and range 31 to 98 percent."). Some of the sulfur is deposited on the sea. What reaches the particles can take three paths with different effects on the count.

| Path | Particle number | CCN at 0.30% |
| --- | --- | --- |
| Condenses on a particle that does not yet activate | Unchanged | Rises if the particle passes its threshold |
| Joins a particle or drop that already activates | Unchanged | Unchanged |
| Forms a new particle | Rises | Rises only if it [survives](../dynamics/nucleation-survival.md#theory-5.1.3) and grows past the threshold |

<a id="theory-11.4.2-p10"></a>
[Sulfate made inside cloud drops](../chemistry/aqueous-chemistry.md#theory-2.5.3-p1) takes the second path at that cloud’s supersaturation. It makes the particle larger, so it may activate in a weaker cloud later. The chapter in Liss and Johnson’s book expects most sulfate from DMS to end up on existing nuclei [[2]](#lj "Liss & Johnson (2014) · Ch. 1, p. 12 · Most sulfate from dimethyl sulfide is likely taken up on existing cloud condensation nuclei.").

### Across the threshold

<a id="theory-11.4.2-p11"></a>
The sulfur budget tells us how much material could be available. To see whether it changes the count, return to the small bin whose active fraction rose from 20 to 30%. Could ten particles per cm³ cross the threshold without leaving the bin? Let $s$ be the supersaturation, $D$ the dry diameter and $\kappa$ the *hygroscopicity parameter*, a dimensionless measure of water uptake at activation. In a [dilute drop](../clouds/kohler-activation.md#theory-6.1.2-eq1) the critical value $s_\text{c}$ follows from

<a id="theory-11.4.2-eq4"></a>
[Equation 11.4.2.4](#theory-11.4.2-eq4)

$$
\ln(1+s_\text{c})=\sqrt{\frac{4\,D_\text{K}^3}{27\,\kappa\,D^3}} .
$$

<a id="theory-11.4.2-p12"></a>
Here $D_\text{K}$ is the Kelvin diameter, twice the Kelvin radius and equal to 2.10 nm for water at 25 °C with a surface tension of 0.072 N m⁻¹. Use fractional supersaturation in the equation, so 0.30% enters as 0.003. In air held at 0.30% long enough for activation, particles with a lower $s_\text{c}$ can form drops. With $\kappa=0.61$ for ammonium sulfate, as in Section 6.1, the threshold diameter is 63 nm. It lies inside our small bin.

| Dry diameter (nm) | $\kappa$ | Bin | $s_\text{c}$ (%) | Activates at 0.30%? |
| ---: | ---: | --- | ---: | --- |
| 60 | 0.61 | Small | 0.32 | No |
| 65 | 0.61 | Small | 0.29 | Yes |
| 100 | 0.61 | Large | 0.15 | Yes |
| 100 | 0.10 | Large | 0.37 | No |

<a id="theory-11.4.2-p13"></a>
To isolate the effect of size, set the sulfur budget aside. Suppose 10 of the 100 small particles per cm³ are 60 nm ammonium sulfate particles. Let them grow to 65 nm in dry diameter at the same composition, with all other particles unchanged. Each gains 27% in volume. This selective growth is an assumption. In real air other particles would compete for the vapor. The ten growing particles stay in the same bin and pass the threshold, so the fraction goes from 20 to 30% and the count from 60 to 70. Total number is still 150. The last row shows why the large bin need not reach 100%. At $\kappa=0.10$ the threshold rounds to 115 nm, so a particle of 100 nm falls short. Near the cutoff, check the [full curve](../clouds/kohler-activation.md#theory-6.1.2-p13) before rounding. At exactly 115 nm the dilute formula gives 0.301% and the full curve gives 0.299%. Only the full curve predicts activation at 0.30%.

<a id="theory-11.4.2-p14"></a>
How much sulfur would that selective growth require? For each sphere the extra dry volume is $\pi(65^3-60^3)/6$ nm³. Multiply by 10⁷ particles per m³ of air and convert nm³ to m³ with a factor of 10⁻²⁷. Assume the added material is fully neutralized ammonium sulfate. With the [ammonium sulfate properties](../clouds/kohler-activation.md#theory-6.1.2-p11) of 1770 kg m⁻³ and 0.13214 kg mol⁻¹, multiply by density and divide by molar mass. Each formula unit contains one sulfur atom. Multiply the moles of sulfur by 10⁹ to get nanomoles. The result is 0.0041 nmol S m⁻³, about 0.32% of the 1.28 nmol S m⁻³ oxidized in the slower case. The budget leaves open how much became sulfate and which particles received it.

<a id="theory-11.4.2-p15"></a>
A single representative diameter for the small bin would miss this change. When modeling a size distribution, refine the bins near the threshold until the calculated count settles. The code uses Particula to find threshold diameters. It then counts nuclei using the example fractions supplied separately. Try one more case before you run the code. The small bin doubles to 200 particles per cm³, but only 10% activate. The large bin still supplies 40 nuclei per cm³. How many nuclei do you expect in all?

```python
import particula as par

kelvin_radius = par.particles.get_kelvin_radius(
    effective_surface_tension=0.072,  # N/m
    effective_density=997.0,  # kg/m3, water
    molar_mass=0.01801528,  # kg/mol, water
    temperature=298.15,  # K
)
for hygroscopicity in (0.61, 0.10):
    threshold_diameter = par.particles.get_kappa_kohler_critical_dry_diameter(
        kappa=hygroscopicity,
        saturation_ratio=1.0030,  # supersaturation 0.30%
        kelvin_diameter=2 * kelvin_radius,  # m
    )
    print(
        f"kappa {hygroscopicity:.2f}  "
        f"threshold {threshold_diameter * 1e9:.0f} nm"
    )

# At another supersaturation, supply new fractions for both bins.
# The threshold calculation above does not update them.
large_nuclei = 50 * 0.80  # per cm3, the same in every case
# Name, small particles per cm3, activated fraction of the small bin.
cases = (
    ("before", 100, 0.20),
    ("more particles", 150, 0.20),
    ("easier activation", 100, 0.30),
    ("some of both", 120, 0.25),
    ("many, few active", 200, 0.10),
)
print("case               particles  nuclei")
for name, small_number, activated_fraction in cases:
    nuclei = small_number * activated_fraction + large_nuclei
    print(f"{name:17}  {small_number + 50:9d}  {nuclei:6.0f}")
```

```text
kappa 0.61  threshold 63 nm
kappa 0.10  threshold 115 nm
case               particles  nuclei
before                   150      60
more particles           200      70
easier activation        150      70
some of both             170      70
many, few active         250      60
```

<a id="theory-11.4.2-p16"></a>
In the last case the air gained 100 particles and no nuclei. Neither total number nor CCN alone tells the whole story.

### When growth looks like new particles

<a id="theory-11.4.2-p17"></a>
Can growth alone look like a supply of new particles? Start with the original 150 particles per cm³ plus 10 more at 45 nm, below both bins. Test separate samples before and after growth at 0.30% supersaturation. All diameters here are dry. Water uptake in the counter does not move a particle between dry bins. Let those 10 grow to 65 nm and let 10 of the original active particles grow from 69 to 71 nm. All other particles keep their sizes. We chose this selective growth to isolate the crossings. Both groups have $\kappa=0.61$ throughout. Only the first group crosses the 63 nm activation threshold.

| Dry diameter | Before, particles per cm³ | After, particles per cm³ | Before, CCN per cm³ | After, CCN per cm³ |
| --- | ---: | ---: | ---: | ---: |
| Below 50 nm | 10 | 0 | 0 | 0 |
| 50 to below 70 nm | 100 | 100 | 20 | 20 |
| 70 through 200 nm | 50 | 60 | 40 | 50 |
| All sizes | 160 | 160 | 60 | 70 |

<a id="theory-11.4.2-p18"></a>
An instrument that starts at 50 nm sees particle number rise from 150 to 160 per cm³. Yet every particle was present at the start. The small bin gains ten and loses ten. Even its active count stays steady because ten newly active particles replace ten active ones that leave.

### How to test the competing explanations

<a id="theory-11.4.2-p19"></a>
Two North Atlantic cruises illustrate how much the balance can vary. November winds averaged 2.5 m s⁻¹ faster than those in May and June, so these observations cannot isolate the effect of chemistry at fixed wind. Sanchez and colleagues combined particle size and composition from clean marine air over the North Atlantic to calculate CCN at 0.1% supersaturation. The estimated contribution from spray fell from about 13 nuclei per cm³ in November to 4 in May and June. Its share of the calculated count fell from just over half to about 4%. In the spring sample, the authors assigned 32 ± 20% of the calculated nuclei to existing particles that had gained sulfate and 33 ± 24% to newly formed sulfate particles [[4]](#sanchez "Sanchez et al. (2018) · Abstract, Results, CCN Source Contributions, and Discussion · Estimated spray counts, calculated shares at 0.1 percent supersaturation and the effect of removing added sulfate."). How many needed that extra sulfate to activate? When the authors removed it in their calculation, 60% of the first group fell below the threshold. The total fell by about 19% ($0.60\times 32\%$). The rest of that group would have activated anyway.

<a id="theory-11.4.2-p20"></a>
To test the growth explanation at 0.30% with the original 50 to 70 nm bin, start upwind of a patch of sea. Follow two air parcels with different oxidation rates but similar winds, travel times and source fluxes. Match their initial particle numbers, composition and activated fractions by dry size. Check how much DMS and other sulfur each already carries. Along each track, record

- dissolved organic matter and DMS in the water, with spray and DMS fluxes along the track,
- airborne DMS, oxidants and sulfur products, with layer depth, dilution, particle losses and any passage through cloud or fog,
- particle number by dry size down to a few nanometers, activated fraction at a stated supersaturation and single-particle composition, reporting the lower size limit of each measurement,
- soot and carbon monoxide as clues to ship exhaust, and the air above the layer to check for mixing from aloft.

<a id="theory-11.4.2-p21"></a>
Look for more sulfate per particle and more nuclei in the parcel with faster oxidation. If the number across all sizes holds steady after accounting for dilution and losses, growth of existing particles could explain the gain. If existing particles gain neither sulfate nor activity, the comparison gives little support to this explanation. A burst of tiny particles that subsequently grow would point to a contribution from new particles. To estimate the contribution of one patch of sea, we must also distinguish its sulfur from sulfur already in the air or added elsewhere along the track.

| If the extra nuclei come from | Number in the small bin | Activated fraction of the small bin | Composition and timing |
| --- | --- | --- | --- |
| More spray | Rises if more spray enters this bin than is lost | May rise or fall | More particles carrying sodium or marine organic matter near the source |
| Condensation on existing particles | Follows entries across 50 nm minus exits across 70 nm | Can rise with growth within the bin or change as particles enter and leave | More sulfate per particle after oxidation. Cloud processing can give a similar signal. |
| New particles | Can rise after survivors grow into the bin | May rise or fall | Growth from a few nanometers, mostly without sodium |
| Ships or air from aloft | May rise | May rise or fall | Changes with soot, carbon monoxide or mixing |

<a id="theory-11.4.2-p22"></a>
Suppose ten more sodium-bearing particles per cm³ activate. Did they just arrive? Fresh spray could replace an equal number of inactive sodium-bearing particles lost from the air, leaving the sodium-bearing count steady. Look for a rise in spray flux followed by new sodium-bearing particles near the source. If instead the original spray gains sulfate and begins to activate, growth can explain the rise.

<a id="theory-11.4.2-p23"></a>
What if no sodium is detected? A high [enrichment factor](#theory-11.4.1-eq4) means the organic-to-sodium ratio exceeds that in the source water. The sodium in a small particle may fall below the detection limit. If an instrument measures composition only above 150 nm, it tells us nothing about the composition of a 60 nm particle.

<a id="theory-11.4.2-p24"></a>
Can a change in cloud nuclei be assigned to sea spray alone? The 10 extra nuclei per cm³ cannot decide it, and neither can the constant wind. A rise in CCN need not produce an equal rise in cloud drops. Cooling in rising air raises supersaturation, while particles [competing for water](../clouds/kohler-activation.md#theory-6.1.3) draw it down.

> State the supersaturation with every CCN count. Separate the change in number from the change in activated fraction, bin by bin. Then use composition and time to look for the cause. A sulfur budget tells how much gas has reacted. It gives a number of nuclei only when the products, the particles that receive them and their activation thresholds are known as well.

<a id="theory-11.4.2-p25"></a>
Here one wind over one sea led to different particles because the water and the chemistry could change. On dry land the wind meets another variable surface. [When will it start the sand moving](../dynamics/wind-erosion.md#theory-12.1-p1), and [how much dust will each impact free](../dynamics/dust-emission.md#theory-12.2.1)?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="fuentes-one"></a>
[1] E. Fuentes, H. Coe, D. Green, G. de Leeuw and G. McFiggans (2010). “On the impacts of phytoplankton-derived organic matter on the properties of the primary marine aerosol – Part 1: Source fluxes.” *Atmospheric Chemistry and Physics* 10, 9295–9317. [doi:10.5194/acp-10-9295-2010](https://doi.org/10.5194/acp-10-9295-2010). See [bubble scavenging](#theory-11.4.1-p9) on p. 9296 and the shipboard experiment in Section 4.3, pp. 9308–9309, and Fig. 12. [Return to the spray made from sampled seawater](#theory-11.4.1-p11).

<a id="lj"></a>
[2] Peter S. Liss and Martin T. Johnson, eds. (2014). *Ocean–Atmosphere Interactions of Gases and Particles*. Springer. [doi:10.1007/978-3-642-25643-1](https://doi.org/10.1007/978-3-642-25643-1). Ch. 1, pp. 10 and 12, Ch. 2, Eq. 2.1, p. 56, and Eqs. 2.22–2.24, p. 77, and Ch. 4, section 4.2.1.1, pp. 174–175. Return to [the enrichment factor](#theory-11.4.1-p9), [the gas flux](#theory-11.4.1-p14), [DMS oxidation](#theory-11.4.2-p1), [the yield of sulfur dioxide](#theory-11.4.2-p9) or [the uptake on existing nuclei](#theory-11.4.2-p10).

<a id="fuentes-two"></a>
[3] E. Fuentes, H. Coe, D. Green and G. McFiggans (2011). “On the impacts of phytoplankton-derived organic matter on the properties of the primary marine aerosol – Part 2: Composition, hygroscopicity and cloud condensation activity.” *Atmospheric Chemistry and Physics* 11, 2585–2602. [doi:10.5194/acp-11-2585-2011](https://doi.org/10.5194/acp-11-2585-2011). Section 3.3, p. 2593, and Figs. 6 and 7. [Return to activation at fixed dry size](#theory-11.4.1-p12).

<a id="sanchez"></a>
[4] Kevin J. Sanchez, Chia-Li Chen, Lynn M. Russell and coauthors (2018). “Substantial Seasonal Contribution of Observed Biogenic Sulfate Particles to Cloud Condensation Nuclei.” *Scientific Reports* 8, 3235. [doi:10.1038/s41598-018-21590-9](https://doi.org/10.1038/s41598-018-21590-9). Abstract for spray counts, Results for the wind comparison and CCN source contributions and Discussion for the calculation removing sulfate from the Added Sulfate class. [Return to the seasonal shares](#theory-11.4.2-p19).
