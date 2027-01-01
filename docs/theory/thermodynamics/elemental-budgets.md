---
theorySection: true
theorySymbols:
  m: local-element-mass@theory-1.3.1-p6
  b: local-converted-fraction@theory-1.3.1-p6
  λ: local-transfer-rate@theory-1.3.1-p6
  t: local-elapsed-time@theory-1.3.1-p6
  F: local-internal-transfer@theory-1.3.3-p4
  S: local-net-supply@theory-1.3.3-p4
  i: local-reservoir-index@theory-1.3.3-p4
  j: local-reservoir-index@theory-1.3.3-p4
description: Follow sulfur from gas to particles to a collector, then use water and carbon budgets to find errors that a balanced total can hide.
---

# 1.3 Elemental budgets and biogeochemical cycles

<a id="theory-1.3"></a>
<a id="theory-1.3-fig1"></a>
![In a calculated example, two air parcels each began with 16 micrograms of sulfur as sulfur dioxide gas. After about 1.39 days both still hold 4 micrograms in that form. The left parcel has another 6 micrograms in airborne sulfate, so 10 remain in the air and 6 have deposited. The right has 2 in sulfate, so 6 remain in the air and 10 have deposited.](../../images/elemental-budgets/toc.svg)

<a id="theory-1.3-p1"></a>
Sulfur dioxide gas (SO₂) is disappearing at the same rate from two well-mixed parcels of air of equal volume. Has the same amount of sulfur left the air? Each parcel began with 16 µg of sulfur, written 16 µg S, all of it in SO₂. Each now holds 4 µg S in that gas, and a gas monitor reads the same in both. In the left parcel, 9 of the 12 µg S lost from the gas became *sulfate*, which stays airborne on particles until it deposits. Three of those 9 have since deposited. In the right parcel, 3 became sulfate and 1 has deposited. The remaining gas loss went straight to a collector below the air. The air on the left holds 4 + 6 = 10 µg S. On the right it holds 4 + 2 = 6 µg S. These parcels are synthetic, so we know every transfer. Published water and carbon budgets then test what a balanced total can hide.

## Knowledge graph

<a id="theory-1.3-fig2"></a>
<img src="../../images/elemental-budgets/graph.svg" width="510" alt="Map of sulfur in a calculated example. Conversion moves sulfur from SO₂ to airborne sulfate. Deposition moves sulfur from either form to the collector. No sulfur leaves the air and collector together. In each parcel 12 of 16 micrograms of sulfur leave the gas. In the first row, 3 convert and 1 of those deposits, leaving 2 as airborne sulfate and 6 in the air altogether, with 10 on the collector. In the second, 9 convert and 3 of those deposit, leaving 6 as airborne sulfate and 10 in the air, with 6 on the collector. Four open circles in the last row mark sulfur recorded as gas that belongs with sulfate. This wrong record still gives 10 in the air and 16 overall." />

<a id="theory-1.3-p2"></a>
Find the S at the center of each symbol. When SO₂ becomes sulfate, the oxygen around the sulfur changes and the sulfur atom remains. The conversion arrow stays inside the solid outline around the air. Each deposition arrow crosses it. No sulfur crosses the outer dashed outline, so the air and collector together keep all 16 µg S.

<a id="theory-1.3-p3"></a>
The rows of dots show the parcels about 1.39 days after the release. Both follow the same rate laws and differ only in how much of the lost gas converts. The first row is the right parcel of the opening picture, and the second is the left. White cells marked 2 are airborne sulfate. The last row is a mistaken record of the second. Each open circle is 1 µg S listed as gas that belongs with sulfate, yet the air and the full total both look right. We will return to it in [§1.3.3](#theory-1.3.3-p8). First, what should we count when a molecule changes?

<a id="theory-1.3.1"></a>
## 1.3.1 Sulfur and carbon inventories

<a id="theory-1.3.1-p1"></a>
In [§1.2](residence-times.md#theory-1.2.3-p23) the tracer stayed the same molecule, so its own mass was a safe thing to count. Here sulfur changes chemical form. With rounded molar masses of 32 g mol⁻¹ for sulfur and 16 g mol⁻¹ for oxygen, the same 16 µg S weighs 32 µg as SO₂ or 48 µg as the sulfate ion (SO₄²⁻), before adding whatever the ion is paired with. The difference is oxygen. Convert every amount to the mass of the element before adding. The same rule lets us follow sulfur from gas to particles in a global budget. We can report stores in teragrams of sulfur and flows in teragrams of sulfur per year [[1]](#wh "Wallace & Hobbs (2006) · pp. 183–184, Figs. 5.14–5.15 · Stocks and annual transfers of nitrogen and sulfur use the mass of each element.").

<a id="theory-1.3.1-p2"></a>
Carbon needs the same care. When a leaf turns carbon dioxide into sugar, the carbon changes both its molecule and its place. With carbon at 12 g mol⁻¹, 44 g of CO₂ holds 12 g of carbon. The same budget therefore prints numbers 3.67 times as large in tonnes of CO₂ as in tonnes of carbon.

<a id="theory-1.3.1-p3"></a>
Back to sulfur. In the air, SO₂ can be oxidized to sulfuric acid, which carries one sulfur atom per molecule and supplies sulfate to particles. The route takes several steps, but its overall count of atoms must balance.

<a id="theory-1.3.1-p4"></a>
Particula makes this check when it [binds a gas mechanism](../../guide/processes/gas-chemistry.md#write-and-bind-a-mechanism) to its species. In the example below, replacing two acid molecules with one makes binding fail and the error names the missing atoms. The atom check needs the elements of every species that changes. For a closed reaction, Particula checks molar mass even without those counts. Neither can tell us whether a sulfur atom went to the right *place*, since a balanced reaction can still feed the wrong reservoir. For that we have to follow the reservoirs.

<details class="theory-proof">
<summary>Show the atom check · One lost sulfur atom</summary>

<a id="theory-1.3.1-p5"></a>
Oxygen and water supply the added atoms in this overall balance. It leaves the intermediate reactions unspecified. The block then offers Particula the equation as written and a version that forms a single acid molecule. The rate is a placeholder. No chemistry runs.

<a id="theory-1.3.1-eq1" tabindex="-1"></a>
[Equation 1.3.1.1](#theory-1.3.1-eq1) · Overall atom count for oxidation to sulfuric acid

$$
\begin{aligned}
2\,\text{SO}_2+\text{O}_2&+2\,\text{H}_2\text{O}\\
&\rightarrow2\,\text{H}_2\text{SO}_4.
\end{aligned}
$$

```python
import numpy as np
from particula.dynamics.chemistry import ReactionMechanism
from particula.gas import GasData

atoms = {
    "SO2": {"S": 1, "O": 2},
    "O2": {"O": 2},
    "H2O": {"H": 2, "O": 1},
    "H2SO4": {"H": 2, "S": 1, "O": 4},
}
molar_mass = np.array([0.064, 0.032, 0.018, 0.098])  # kg/mol, rounded
gas = GasData(list(atoms), molar_mass, np.zeros((1, 4)), np.zeros(4, bool))
species = {
    f"gas:{name}": {"elements": counts} for name, counts in atoms.items()
}

for acid_molecules in (2, 1):
    reaction = {
        "id": "sulfur",
        "reactants": {"gas:SO2": 2, "gas:O2": 1, "gas:H2O": 2},
        "products": {"gas:H2SO4": acid_molecules},
        "orders": {"gas:SO2": 1, "gas:O2": 0, "gas:H2O": 0},
        "rate": {"type": "constant", "k": 1.0, "units": "1/s"},
    }
    definition = {
        "version": 1,
        "basis": "mol/m^3-air",
        "species": species,
        "reactions": [reaction],
    }
    mechanism = ReactionMechanism.from_dict(definition)
    try:
        mechanism.bind(gas)
        print(f"{acid_molecules} H2SO4: balanced")
    except ValueError as error:
        print(f"{acid_molecules} H2SO4: {error}")
```

```text
2 H2SO4: balanced
1 H2SO4: reaction sulfur: elemental imbalance {'H': -2, 'O': -4, 'S': -1}
reaction sulfur: molar masses do not balance
```

</details>

### Follow the sulfur after one release

<a id="theory-1.3.1-p6"></a>
Multiply the SO₂ mass concentration by the parcel’s fixed volume to find its SO₂ mass, then take half for sulfur. Let $m_\text{gas}$, $m_\text{sul}$ and $m_\text{col}$ be the sulfur mass in SO₂, in airborne sulfate and on the collector, all in µg S per parcel. At the release, $m_\text{gas}$ is 16 and the other two are zero. Time $t$ is in days since then. The gas loses sulfur at $\lambda_\text{gas}=1$ day⁻¹, counting conversion and deposition together. A fraction $b$ of that loss becomes sulfate, and the rest deposits directly. Sulfate deposits at $\lambda_\text{sul}=0.5$ day⁻¹. Both losses are first order, so doubling the mass doubles the loss per day. The coefficients stay constant. Nothing else adds or removes sulfur, and none returns from the collector.

<a id="theory-1.3.1-eq2"></a>
[Equation 1.3.1.2](#theory-1.3.1-eq2) · One sulfur balance for each reservoir

$$
\begin{aligned}
\frac{dm_\text{gas}}{dt}&=-\lambda_\text{gas}m_\text{gas}, \\[4pt]
\frac{dm_\text{sul}}{dt}&=b\lambda_\text{gas}m_\text{gas}\\
&\quad-\lambda_\text{sul}m_\text{sul}, \\[4pt]
\frac{dm_\text{col}}{dt}&=(1-b)\lambda_\text{gas}m_\text{gas}\\
&\quad+\lambda_\text{sul}m_\text{sul}.
\end{aligned}
$$

<a id="theory-1.3.1-p7"></a>
The first two lines have the structure of a textbook sulfur cycle, in which SO₂ is removed or oxidized and sulfate is then removed [[2]](#sp "Seinfeld & Pandis (2016) · §22.1, p. 908, Eqs. 22.1–22.2, and p. 909, Eq. 22.7 · Steady balances for SO₂ and sulfate, and the converted fraction b."). That version is steady, with emissions. We follow a single release and add the collector. Now add the three lines, with the gas loss split into the part $b$ that converts and the part $1-b$ that deposits. Each transfer then leaves one line and enters another, so the total never changes.

<a id="theory-1.3.1-p8"></a>
The gas line does not contain $b$, so the monitor cannot tell the parcels apart. The fraction shows up in the sulfate and on the collector. To see how much, solve the gas line first and let its loss feed the sulfate line.

<a id="theory-1.3.1-eq3"></a>
[Equation 1.3.1.3](#theory-1.3.1-eq3) · Airborne sulfur in µg S, with $t$ as the number of days

$$
\begin{aligned}
m_\text{gas}&=16\,e^{-t}, \\
m_\text{sul}&=32\,b\left(e^{-t/2}-e^{-t}\right).
\end{aligned}
$$

<a id="theory-1.3.1-p9"></a>
The 32 is $16\times1/(1-0.5)$, from the starting mass and the two coefficients. The collector holds the rest of the 16 µg S.

<details class="theory-proof">
<summary>Show full derivation · From one release to three reservoirs</summary>

<a id="theory-1.3.1-p10"></a>
The gas starts at $m_0=16$ µg S and decays as $m_0e^{-\lambda_\text{gas}t}$. Put this into the sulfate balance, move the deposition term to the left and multiply by $e^{\lambda_\text{sul}t}$. The left side becomes one derivative. Integrate it from no sulfate at $t=0$.

<a id="theory-1.3.1-eq4" tabindex="-1"></a>
[Equation 1.3.1.4](#theory-1.3.1-eq4) · Sulfate for any two unequal coefficients

$$
\begin{aligned}
&\frac{d}{dt}\left(m_\text{sul}e^{\lambda_\text{sul}t}\right)\\
&\quad=b\lambda_\text{gas}m_0\,e^{(\lambda_\text{sul}-\lambda_\text{gas})t}, \\[4pt]
&m_\text{sul}=\frac{b\lambda_\text{gas}m_0}{\lambda_\text{gas}-\lambda_\text{sul}}\\
&\quad\times\left(e^{-\lambda_\text{sul}t}-e^{-\lambda_\text{gas}t}\right).
\end{aligned}
$$

<a id="theory-1.3.1-p11"></a>
The factor in front reduces to $32b$. Substitution gives [Equation 1.3.1.3](#theory-1.3.1-eq3). If the two coefficients are equal, the right side of the first line is the constant $b\lambda_\text{gas}m_0$. It integrates to $b\lambda_\text{gas}m_0t$, so $m_\text{sul}=b\lambda_\text{gas}m_0\,t\,e^{-\lambda_\text{gas}t}$.

<a id="theory-1.3.1-p12"></a>
Now test the total without assuming that it is conserved. Integrate each deposition rate by itself. Let $m_\text{direct}$ be the sulfur deposited as SO₂ and $m_\text{via}$ the sulfur deposited as sulfate.

<a id="theory-1.3.1-eq5" tabindex="-1"></a>
[Equation 1.3.1.5](#theory-1.3.1-eq5) · Sulfur on the collector by route

$$
\begin{aligned}
m_\text{direct}&=\int_0^t(1-b)\,16\,e^{-t'}dt'\\
&=16(1-b)\left(1-e^{-t}\right), \\[4pt]
m_\text{via}&=\int_0^t16\,b\\
&\quad\times\left(e^{-t'/2}-e^{-t'}\right)dt'\\
&=16\,b\left(1-e^{-t/2}\right)^2.
\end{aligned}
$$

<a id="theory-1.3.1-p13"></a>
Add both to [Equation 1.3.1.3](#theory-1.3.1-eq3). The terms in $e^{-t/2}$ and $e^{-t}$ cancel and 16 µg S remains, for any $b$. For the average time a sulfur atom spends in the air, integrate $m_\text{gas}+m_\text{sul}$ over all time and divide by 16. The gas contributes 1 day and the sulfate $2b$ days.

</details>

<a id="theory-1.3.1-p14"></a>
Compare the parcels at $t=\ln4\approx1.386$ days. SO₂ has then halved twice, from 16 to 8 to 4 µg S. Airborne sulfate is also at its peak, because at that instant it forms and deposits at the same rate. For $b=0.75$, that rate is 3 µg S per day. For $b=0.25$, it is 1. Direct gas deposition adds 1 and 3 respectively, so both collectors receive 4 µg S per day at this instant. The parcels’ airborne totals are also furthest apart at this time.

| Sulfur at ln 4 days (µg S) | b = 0.75 | b = 0.25 |
| --- | ---: | ---: |
| SO₂ gas | 4 | 4 |
| Airborne sulfate | 6 | 2 |
| **In the air** | **10** | **6** |
| Deposited as SO₂ | 3 | 9 |
| Deposited as sulfate | 3 | 1 |
| **On the collector** | **6** | **10** |
| Total | 16 | 16 |

<a id="theory-1.3.1-p15"></a>
The deposited amounts add up everything since the release. In the b = 0.75 column, 9 of the 12 µg S lost from the gas converted. Six are still airborne, so 3 have deposited as sulfate. The other 3 went straight to the collector.

<a id="theory-1.3.1-p16"></a>
So what has “gone”? From the gas, 12 µg S in both parcels. From the air, 6 µg S in one and 10 in the other. From the air and collector together, none. Each answer belongs to a different boundary. If we booked the 9 µg S that converted as also leaving the whole system, we would claim 16 inside and 9 outside, or 25 µg S from a release of 16.

<a id="theory-1.3.1-fig1"></a>
<img src="../../images/elemental-budgets/plot.svg" width="400" alt="Line plot of calculated sulfur mass in micrograms per parcel against days after release. All three curves start at 16. One dotted curve for sulfur in SO₂ serves both parcels. The curves for all airborne sulfur, SO₂ plus sulfate, separate. At ln 4 days, about 1.39 days, SO₂ holds 4 micrograms in each parcel, while the air holds 10 where 75 percent of the SO₂ loss forms sulfate and 6 where 25 percent does. At 6 days the airborne totals are 1.18 and 0.42 micrograms and SO₂ holds 0.04." />

[**Figure 1.3.1.1.**](#theory-1.3.1-fig1) Sulfur in the air of the two synthetic parcels, from [Equation 1.3.1.3](#theory-1.3.1-eq3). The dotted SO₂ curve is the same in both. The gap above it is airborne sulfate. The key gives the fraction of SO₂ loss that forms sulfate, 75% or 25% ($b=0.75$ or $0.25$). Both parcels have the same sulfate deposition coefficient. The markers show the comparison after two gas half-lives.

<a id="theory-1.3.1-p17"></a>
In the end all 16 µg S lands on the collector in both parcels. What differs is the route, with 12 µg S arriving as sulfate in one and 4 in the other, and the time in the air. A sulfur atom averages $1/\lambda_\text{gas}+b/\lambda_\text{sul}$ there, or 2.5 and 1.5 days. The textbook derives this formula for a steady cycle [[2]](#sp "Seinfeld & Pandis (2016) · §22.1, p. 909, Eq. 22.6 · Residence time of a sulfur atom that may pass through both species."), and it also holds for our single release.

### Slow the sulfate down

<a id="theory-1.3.1-p18"></a>
Suppose the particles deposit half as fast, at 0.25 day⁻¹. Before running the block, predict which entries in the b = 0.75 column will change. The code steps through [Equation 1.3.1.2](#theory-1.3.1-eq2) and uses none of the solutions. Its `loss/day` column is the sulfate deposition coefficient, and the last four columns are in µg S. We use SciPy for this example. Particula has no single process for this combination of prescribed conversion, deposition and collection.

```python
import numpy as np
from scipy.integrate import solve_ivp

gas_loss_rate = 1.0  # 1/day, conversion and deposition together
elapsed_time = np.log(4)  # days

def sulfur_change(time, sulfur, conversion_fraction, sulfate_deposition_rate):
    gas_sulfur, sulfate_sulfur, collector_sulfur = sulfur  # µg S
    gas_loss = gas_loss_rate * gas_sulfur
    conversion = conversion_fraction * gas_loss
    sulfate_deposition = sulfate_deposition_rate * sulfate_sulfur
    return [
        -gas_loss,
        conversion - sulfate_deposition,
        gas_loss - conversion + sulfate_deposition,
    ]

print("   b  loss/day   SO2  sulfate    air  collector")
for case in ((0.75, 0.5), (0.25, 0.5), (0.75, 0.25)):
    solution = solve_ivp(
        sulfur_change,
        (0.0, elapsed_time),
        [16.0, 0.0, 0.0],  # µg S, all released as SO2
        args=case,
        rtol=1e-9,
        atol=1e-9,
    )
    assert solution.success, solution.message
    gas_sulfur, sulfate_sulfur, collector_sulfur = solution.y[:, -1]
    print(
        f"{case[0]:4.2f} {case[1]:9.2f} {gas_sulfur:5.2f} "
        f"{sulfate_sulfur:8.2f} {gas_sulfur + sulfate_sulfur:6.2f} "
        f"{collector_sulfur:10.2f}"
    )
```

```text
   b  loss/day   SO2  sulfate    air  collector
0.75      0.50  4.00     6.00  10.00       6.00
0.25      0.50  4.00     2.00   6.00      10.00
0.75      0.25  4.00     7.31  11.31       4.69
```

<a id="theory-1.3.1-p19"></a>
The SO₂ stays at 4 µg S. Another 1.31 µg S has yet to deposit, so it is still in the air as sulfate. Could we mistake this for more conversion? Yes. Converting 91.42% of the gas loss at the original 0.5 day⁻¹ gives the same gas, sulfate and collector totals to two decimal places at this moment. To distinguish these cases, record how much sulfur deposits directly as SO₂. With slower deposition, 3.00 µg S has arrived as SO₂. With more conversion, only 1.03 µg S has.

<a id="theory-1.3.1-p20"></a>
With $b=0$ no sulfate forms, and the gas does account for all the airborne sulfur. At the other extreme, if sulfate never deposited, 12 or 4 µg S would stay in the air long after the monitor read zero.

<a id="theory-1.3.1-p21"></a>
We chose these coefficients for easy arithmetic. Their inverses are 24 h for SO₂ and 48 h for sulfate. One published set of global estimates gives about 25 h and 80 h [[2]](#sp "Seinfeld & Pandis (2016) · §22.1, p. 911 · Rounded lifetimes of SO₂ and sulfate, credited there to Rodhe (1978)."). How far can we trust a budget assembled from estimates of the real world?

<a id="theory-1.3.2"></a>
## 1.3.2 Water and elemental fluxes

<a id="theory-1.3.2-p1"></a>
Test that on water, where the molecule stays the same. It evaporates from the sea, drifts over land as vapor, falls as rain and runs back in rivers, and it is still H₂O at every step. We can count its mass across vapor, liquid and ice, leaving out the small amounts that reactions make or consume. This is an account of a compound, not of hydrogen or oxygen.

<a id="theory-1.3.2-p2"></a>
Two textbooks give the yearly traffic. One lists volumes of liquid water in km³ [[2]](#sp "Seinfeld & Pandis (2016) · §21.7, Tables 21.1–21.2, pp. 905–906 · Atmospheric water volume and annual exchange fluxes."). The other gives masses in units of 10¹⁵ kg [[3]](#lohmann "Lohmann & Mahrt (2026) · §10.6.1, Fig. 10.16, p. 339 · Annual water fluxes with percentage uncertainties, and the atmospheric stock."). A cubic kilometre of fresh water has a mass of about 10¹² kg, so 1,000 km³ is 10¹⁵ kg. In that common unit both put 13 in the atmosphere, enough to cover Earth’s 5.1 × 10¹⁴ m² with about 25 mm of liquid. That depth is a global average. To add up the vapor above one place, see [§1.5](atmospheric-structure.md).

| Main flows (10¹⁵ kg yr⁻¹) | Seinfeld & Pandis | Lohmann & Mahrt |
| --- | ---: | ---: |
| Evaporation from ocean | 400 | 470 |
| Evaporation from land | 60 | 74 |
| **Total into the air** | **460** | **544** |
| Precipitation on ocean | 370 | 424 |
| Precipitation on land | 90 | 120 |
| **Total out of the air** | **460** | **544** |
| Runoff from land to ocean | 30 | 46 |

<a id="theory-1.3.2-p3"></a>
For just the flows shown, both columns close for the air, the ocean and the land. In the first, 90 falls on land, 60 evaporates and 30 runs off. The table leaves out a net 0.8 of ice and groundwater that the second source shows moving from land to ocean. The columns themselves disagree by far more, 84, on how much water passes through the air each year. Divide the stock by that throughput, as in §1.2, and the disagreement becomes a time.

<a id="theory-1.3.2-eq1"></a>
[Equation 1.3.2.1](#theory-1.3.2-eq1) · Average stay of water in the air, in days, for a steady stock and a 365-day year

$$
\begin{aligned}
\frac{13}{460}\times365&\approx10.3, \\[4pt]
\frac{13}{544}\times365&\approx8.7.
\end{aligned}
$$

<a id="theory-1.3.2-p4"></a>
Why use the whole throughput? In the second column, the net flow of water from ocean to land is only 46. Rain over the ocean offsets 424 of the 470 that evaporates there. Dividing by 46 would ignore that traffic and give 103 days.

<a id="theory-1.3.2-p5"></a>
Which column is closer to the truth? The units match, and closure cannot settle it because both close. The second source gives ±10% for each main flux without specifying a confidence level. For ocean evaporation that is ±47, as large as the net 46. An exact zero built from such numbers shows only that the entries agree. One of the two studies credited for the second set says that its best estimates do not perfectly close [[4]](#ipcc "Douville et al. (2021) · IPCC AR6 WGI, Ch. 8, Fig. 8.1 and caption, p. 1061 · Best estimates of water stocks and fluxes, with a caution about closure."). The first book gives no source, period or uncertainty for its values, so the 18% difference is no evidence that the water cycle sped up between editions.

<a id="theory-1.3.2-p6"></a>
Rain carries sulfur down along with water. A sulfur flux is the rain flux times the sulfur in each kilogram of rain, so closing the water budget does not close the sulfur one. For the main flows in our table, as much water leaves the air as enters it. What if a reservoir is filling up?

<a id="theory-1.3.3"></a>
## 1.3.3 Coupled reservoirs and conservation

<a id="theory-1.3.3-p1"></a>
The air is gaining carbon. Averaged over 2015–2024, fossil fuel burning and cement production added 9.8 ± 0.5 billion tonnes of carbon a year (GtC yr⁻¹, where 1 Gt is 10¹⁵ g), after subtracting the CO₂ that cement takes back up. Land-use change, such as clearing forest, added a net 1.4 ± 0.7. The ocean took up 3.2 ± 0.4 and the land 2.4 ± 0.8. The air kept 5.6 ± 0.02 [[5]](#gcb "Friedlingstein et al. (2026) · Eq. 1, p. 3217, and Table 7, p. 3249 · Mean carbon budget for 2015–2024, with one-standard-deviation uncertainties."). Each ± is the reported estimate of one standard deviation. These are changes on top of a much larger natural exchange, and they cannot be mixed with the preindustrial figures in §1.2.

<a id="theory-1.3.3-p2"></a>
Think again of the leaf. Photosynthesis brings carbon into the plant. Fallen leaves carry it to the soil, and respiration returns carbon to the air [[2]](#sp "Seinfeld & Pandis (2016) · p. 915, items 3–5 · Photosynthesis, litter fall and respiration."). These transfers between living things and their surroundings form part of a *biogeochemical cycle*. When a forest is cleared, the carbon that reaches the air leaves the plants and soils. How does that change the land’s share of the budget? Regroup the terms by store.

<a id="theory-1.3.3-eq1"></a>
[Equation 1.3.3.1](#theory-1.3.3-eq1) · Yearly carbon gain of each store, in GtC yr⁻¹

$$
\begin{aligned}
\text{air}&=9.8+1.4-3.2-2.4\\
&=5.6, \\
\text{ocean}&=3.2, \\
\text{land}&=2.4-1.4=1.0, \\[4pt]
\text{all three}&=5.6+3.2+1.0\\
&=9.8.
\end{aligned}
$$

<a id="theory-1.3.3-p3"></a>
In the sum, each transfer among the stores cancels. In this simplified account only the fossil and cement carbon crosses the outer boundary, and at the printed precision the three gains account for all of it. Land use is a source for the air and an internal transfer for the three stores together, like the sofa’s uptake in §1.2. The method needs no steady state. An imbalance between what enters and what leaves becomes *storage*.

<details class="theory-proof">
<summary>Show full derivation · Why internal transfers cancel</summary>

<a id="theory-1.3.3-p4"></a>
Number the reservoirs and let $i$ and $j$ each stand for any of them. Reservoir $i$ holds a mass $m_i$ of the element. It gains $S_i$ from outside, a net supply that counts losses as negative, and sends $F_{ij}$ to reservoir $j$. Both are masses per time.

<a id="theory-1.3.3-eq2" tabindex="-1"></a>
[Equation 1.3.3.2](#theory-1.3.3-eq2) · One reservoir, then their sum

$$
\begin{aligned}
\frac{dm_i}{dt}&=S_i+\sum_jF_{ji}\\
&\quad-\sum_jF_{ij}, \\[4pt]
\frac{d}{dt}\sum_im_i&=\sum_iS_i\\
&\quad+\sum_i\sum_jF_{ji}\\
&\quad-\sum_i\sum_jF_{ij}\\
&=\sum_iS_i.
\end{aligned}
$$

<a id="theory-1.3.3-p5"></a>
The two double sums list the same transfers in a different order, so they are equal. This holds for *any* values of $F_{ij}$, including wrong ones, as long as each transfer is entered on both sides. The total therefore cannot test the size of an internal transfer.

</details>

### Find the missing debit

<a id="theory-1.3.3-p6"></a>
Transfers cancel in the sum only when both sides are entered. Suppose someone records the land’s gain as 2.4 and forgets the 1.4 it gave up. The line for the air still balances, since every flux in it is correct. The three stores together now gain 11.2 from an input of 9.8, and the larger total exposes the missing debit.

<a id="theory-1.3.3-p7"></a>
A total can also close while two of its boxes do not. In one preindustrial carbon model, described as steady, the printed fluxes give the cool surface ocean 116 and take away 118 GtC yr⁻¹. The deep ocean receives 112 and loses 110 [[2]](#sp "Seinfeld & Pandis (2016) · §22.2.2, p. 915, Fig. 22.8, p. 916, and Table 22.1, p. 919 · Six-reservoir carbon model after Schmitz (2002). The box sums are ours."). The mismatches, −2 and +2, vanish from the sum over all reservoirs. Adding up each box finds them, but it does not tell us the cause. Rounding could be enough, since the figure prints 40 for the flow from deep to cool water that the book’s own rate constant puts near 42. Lowering the opposite flow from 100 to 98 would also repair both boxes.

<a id="theory-1.3.3-p8"></a>
Now let both sides of a transfer be wrong by the same amount, as in the last row of the [map](#theory-1.3-fig2). In the b = 0.75 parcel, 9 µg S had really turned to sulfate by ln 4 days. The record says 5.

| Sulfur at ln 4 days (µg S) | True | Recorded | Error |
| --- | ---: | ---: | ---: |
| SO₂ gas | 4 | 8 | +4 |
| Airborne sulfate | 6 | 2 | −4 |
| On the collector | 6 | 6 | 0 |
| Total | 16 | 16 | 0 |

<a id="theory-1.3.3-p9"></a>
The total sees nothing, and neither do the boxes. The gas is 16 − 3 deposited − 5 converted = 8, the sulfate is 5 − 3 deposited = 2, and the collector is 3 + 3 = 6. The record is consistent and wrong.

<a id="theory-1.3.3-p10"></a>
Which measurement would expose it? Total sulfur on the collector would not, and neither would all the airborne sulfur at once. Measure SO₂ or sulfate separately. The monitor finds 4 µg S where the record says 8. Use the measured stocks with the mistaken transfers. Measured minus predicted is 4 − 8 = −4 µg S for gas and 6 − 2 = +4 µg S for sulfate. These errors still cancel in the air total.

| Check | What it finds | What it can miss |
| --- | --- | --- |
| Total change against what crosses the outer boundary | A transfer entered on one side only | An internal transfer of the wrong size |
| Each reservoir’s change against its own transfers | A stock and its transfers that disagree | A record that is wrong but consistent |
| Each stock or flux against its own measurement | A consistent record that is wrong | Errors smaller than the measurement uncertainty |

### What does a zero residual prove?

<a id="theory-1.3.3-p11"></a>
The printed carbon terms for the decade leave a residual of 0.0 GtC yr⁻¹. If the five uncertainties were independent, they would combine to about ±1.2. That estimate is ours, and shared errors could change it. Equal and opposite errors in two terms could leave the residual at zero. It is also particular to this decade. For 2024 alone the same table prints an imbalance of −1.7, with uptake and storage exceeding emissions [[5]](#gcb "Friedlingstein et al. (2026) · Table 7, p. 3249 · Budget imbalance for 2024, defined on p. 3217 as emissions minus growth and sinks."). The authors keep this imbalance as a line of its own. Folded into the least certain term, it could no longer warn us.

<a id="theory-1.3.3-p12"></a>
We began by asking whether two parcels with the same SO₂ reading had lost the same sulfur from the air. They had not. The gas gave up 12 µg S in each, but the air gave up 6 in one and 10 in the other. We found the difference by counting sulfur in every form, inside a stated boundary, over the same stretch of time. Conservation makes a wrong budget easier to catch. It cannot make a balanced one right.

> Count the element, name the boundary and the time window, and enter every transfer where it leaves and where it arrives. Then check each reservoir against a measurement of its own.

<a id="theory-1.3.3-p13"></a>
Water raises one more question. A moist parcel cools as it climbs. If it reaches saturation, vapor can condense onto droplets. The same account follows the water, since what the vapor loses the liquid gains. The heat released needs an account of energy. How does it change the parcel’s temperature as it rises? The next section, [§1.4](hydrostatic-balance.md), follows that ascent.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="wh"></a>
[1] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 183–184, Figs. 5.14–5.15. Return to [elemental units](#theory-1.3.1-p1).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §21.7, Tables 21.1–21.2, pp. 905–906, §22.1, pp. 908–911, Eqs. 22.1–22.2 and 22.6–22.7, and §22.2, p. 915, Fig. 22.8, p. 916, and Table 22.1, p. 919. Return to [the sulfur balances](#theory-1.3.1-p7), [the time in air](#theory-1.3.1-p17), [published lifetimes](#theory-1.3.1-p21), [the first water budget](#theory-1.3.2-p2), [the leaf and soil](#theory-1.3.3-p2) or [the ocean boxes](#theory-1.3.3-p7).

<a id="lohmann"></a>
[3] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §10.6.1, Fig. 10.16, p. 339. The totals and the 8.7-day quotient are our calculations. [Return to the second water budget](#theory-1.3.2-p2).

<a id="ipcc"></a>
[4] Hervé Douville and colleagues (2021). “Water Cycle Changes.” In *Climate Change 2021: The Physical Science Basis*, Chapter 8. Cambridge University Press. [doi:10.1017/9781009157896.010](https://doi.org/10.1017/9781009157896.010). Fig. 8.1, p. 1061, in the corrected version. [Return to the closure caution](#theory-1.3.2-p5).

<a id="gcb"></a>
[5] Pierre Friedlingstein and colleagues (2026). “Global Carbon Budget 2025.” *Earth System Science Data* 18, 3211–3288. [doi:10.5194/essd-18-3211-2026](https://doi.org/10.5194/essd-18-3211-2026). Eq. 1, p. 3217, and Table 7, p. 3249. A [corrigendum](https://doi.org/10.5194/essd-18-3211-2026-corrigendum) changes a different table and leaves these values as printed. Return to [the decade’s budget](#theory-1.3.3-p1) or [the imbalance](#theory-1.3.3-p11).
