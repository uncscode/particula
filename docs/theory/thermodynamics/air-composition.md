---
theorySection: true
theorySymbols:
  V: local-gas-volume@theory-1.1.1-p2
  n: local-amount@theory-1.1.1-p1
  R: local-molar-gas-constant@theory-1.1.1-p2
  T: local-temperature@theory-1.1.1-p2
  p: local-pressure@theory-1.1.1-p2
  x: local-mole-fraction@theory-1.1.2-p1
  i: local-gas-index@theory-1.1.2-p1
  q: local-specific-humidity@theory-1.1.2-p5
  w: local-water-mixing-ratio@theory-1.1.2-p5
  m: local-mass@theory-1.1.2-p5
  M: local-molar-mass@theory-1.1.2-p4
  ρ: local-mass-concentration@theory-1.1.3-p2
  N: local-molecular-number-density@theory-1.1.3-p2
  k: local-boltzmann-constant@theory-1.1.3-p2
description: Follow a fixed amount of ozone through expansion and added water vapor, and convert between mole fraction, molecules and mass per volume of air.
---

# 1.1 Air composition and concentration measures

<a id="theory-1.1"></a>
<a id="theory-1.1-fig1"></a>
![Six molecule symbols in each cylinder stand for the same amount of ozone. The gas fills 1.00 cubic metre in state A and 1.29 cubic metres in state B, so each cubic metre contains less ozone.](../../images/air-composition/toc.svg)

<a id="theory-1.1-p1"></a>
How can ozone concentration fall from 230.8 to 179.3 µg m⁻³ when the parcel still holds 230.8 µg of ozone? A *parcel* is a chosen body of air that we follow as its volume changes. Ours is sealed and holds synthetic moist air. In state A it fills 1.00 m³ at 298 K and 101,325 Pa. In state B it has expanded to about 1.29 m³ at 303 K and 80,000 Pa. No gas crosses the boundary, reacts or condenses. Each cubic metre holds less because the same molecules now share more space. To check for a loss, multiply each concentration by the volume it describes. The [calculation in §1.1.3](#theory-1.1.3-p18) does this with unrounded values.

## Knowledge graph

<a id="theory-1.1-fig2"></a>
![Three symbols represent the same amount of ozone counted three ways. Expansion with a fixed gas inventory lowers ozone per cubic metre and keeps its share of dry gas and of all gas. Adding water vapor lowers the share of all gas and keeps the share of dry gas. Adding ozone-free dry gas lowers both shares. Either addition enlarges the parcel at fixed temperature and pressure.](../../images/air-composition/graph.svg)

<a id="theory-1.1-p2"></a>
Follow the three ozone symbols upward. As the parcel expands with its gas inventory fixed, the same amount of ozone spreads through a larger volume. Now look down. The dashed outline counts dry gas, including ozone. The solid outline counts all gas, including water vapor. The drawing sorts molecules for counting. In the parcel they mix throughout.

<a id="theory-1.1-p3"></a>
At fixed temperature $T$ and pressure $p$, adding water vapor or ozone-free dry gas enlarges the parcel. Only the dry addition increases both totals. Which total goes with 120 parts per billion (ppb) of ozone? In our example we count 120 ozone molecules per billion molecules of dry gas. Including water vapor gives 117.6 ppb. How much gas does each outline hold?

<a id="theory-1.1.1"></a>
## 1.1.1 Dry and moist air reference states

<a id="theory-1.1.1-p1"></a>
The solid outline holds a total amount $n$ in mol. It combines the water vapor, $n_\text{w}$, with the dry gas inside the dashed outline, $n_\text{dry}$. *Moist air* means all the gas together. Droplets and particles stay out of both totals [[1]](#sp "Seinfeld & Pandis (2016) · §1.6, pp. 10–11 · Water vapor counts in the gas total. Particles and condensed water do not.").

<a id="theory-1.1.1-p2"></a>
The volume, temperature and pressure of state A tell us how many moles that is. Treat the parcel as an ideal gas mixture at temperature $T$ in K and total pressure $p$ in Pa. Its volume $V$ in m³ then follows from $pV=nRT$ [[2]](#devoe "DeVoe (2020) · §9.3.2, p. 241 · Ideal gas equation for a mixture, with n the total amount."). The molar gas constant $R\approx8.314462618$ J mol⁻¹ K⁻¹ is the product of the Boltzmann and Avogadro constants [[3]](#bipm "BIPM · SI defining constants, k and N_A · Exact values whose product gives R."). Since 1 J equals 1 Pa m³, we can divide the 101,325 Pa m³ in state A by $RT$ at 298 K. That gives $n=pV/(RT)\approx 40.895$ mol. Water vapor makes up 2.00% of the molecules, so $n_\text{w}=0.818$ mol. The remaining $n_\text{dry}=40.077$ mol is dry gas, including 4.81 µmol of ozone.

<a id="theory-1.1.1-p5"></a>
Turn the gas law around to see how much space each amount represents. The *equivalent dry volume* $V_\text{dry}$ is the space the dry gas alone would fill at the same $T$ and $p$. We calculate it for reporting. In the parcel, dry gas and vapor both occupy all of $V$.

<a id="theory-1.1.1-eq1"></a>
[Equation 1.1.1.1](#theory-1.1.1-eq1) · Actual and equivalent dry volumes

$$
\begin{aligned}
V&=\frac{nRT}{p}, \\
V_\text{dry}&=\frac{n_\text{dry}RT}{p}.
\end{aligned}
$$

<a id="theory-1.1.1-p3"></a>
Both volumes still change between A and B. To express the same dry gas as the same volume in both states, choose one temperature and pressure. IUPAC’s standard conditions for gases are 273.15 K and 100,000 Pa [[4]](#iupac "IUPAC Gold Book · S05910, standard conditions for gases · Temperature and pressure only."). Those two numbers leave open whether water counts, so we also choose to report a dry volume. Putting $T_\text{std}$, $p_\text{std}$ and $n_\text{dry}$ into the gas law gives

<a id="theory-1.1.1-eq2"></a>
[Equation 1.1.1.2](#theory-1.1.1-eq2)

$$
V_\text{std,dry}=\frac{n_\text{dry}RT_\text{std}}{p_\text{std}}.
$$

| Volume of the same parcel (m³) | A | B |
| --- | ---: | ---: |
| Actual, moist | 1.000 | 1.288 |
| Equivalent dry, same $T$ and $p$ | 0.980 | 1.262 |
| Dry, at 273.15 K and 100,000 Pa | 0.910 | 0.910 |

<a id="theory-1.1.1-p4"></a>
The last row agrees because it measures the same 40.077 mol of dry gas each time. Think of it as an amount expressed in cubic metres. Actually cooling this moist parcel to 273.15 K could condense some of the water, and the gas inventory would no longer be fixed. With the volumes settled, what share of the molecules is ozone?

<a id="theory-1.1.2"></a>
## 1.1.2 Mole and mass fractions

<a id="theory-1.1.2-p1"></a>
We can divide the ozone by either total from the graph. Let $n_i$ be the amount of gas $i$, here ozone. Its dry mole fraction is $x_{i,\text{dry}}=n_i/n_\text{dry}$, which we set to 120 nmol mol⁻¹, or 120 ppb by mole. Its mole fraction in all the gas is $x_i=n_i/n$. Some authors call either one a mixing ratio, so a reported ppb should name its basis [[1]](#sp "Seinfeld & Pandis (2016) · §1.6, p. 11, Eq. 1.6 and text after Eq. 1.8 · Mole fraction in all gas, with dry air as an alternative basis."). If water makes up a fraction $x_\text{w}=n_\text{w}/n$ of the molecules, dry gas makes up the remaining $1-x_\text{w}$. The two ozone fractions are therefore related by

<a id="theory-1.1.2-eq1"></a>
[Equation 1.1.2.1](#theory-1.1.2-eq1)

$$
x_i=(1-x_\text{w})\,x_{i,\text{dry}}.
$$

<a id="theory-1.1.2-p2"></a>
With $x_\text{w}=0.0200$, ozone is 117.6 ppb of all the gas. Between A and B, no molecules enter, leave, react or condense. The number of ozone molecules and both gas totals stay fixed, so both fractions stay the same [[2]](#devoe "DeVoe (2020) · §9.1.5, p. 228 · Fixed composition fixes mole fractions while concentrations can change.").

### What if we add water vapor or dry gas?

<a id="theory-1.1.2-p3"></a>
Both fractions stayed fixed during expansion. Now run two separate trials at 298 K and 101,325 Pa. Each starts with the dry gas from A, which fills 0.980 m³. In the first trial, add 0.818 mol of water vapor. In the second, go back to the same dry start and add 0.818 mol of ozone-free dry gas. The parcel grows each time and nothing flows out, so it keeps its 4.8092 µmol of ozone. At a rounded molar mass of 48 g mol⁻¹, that is 230.842 µg. Dividing by the starting volume gives $230.842/0.980\approx235.6$ µg m⁻³. Watch what each addition does to the share of dry gas.

| Parcel at 298 K and 101,325 Pa | Volume (m³) | Share of dry gas (ppb) | Share of all gas (ppb) | Ozone (µg m⁻³) |
| --- | ---: | ---: | ---: | ---: |
| Dry start | 0.980 | 120.0 | 120.0 | 235.6 |
| Add water vapor | 1.000 | 120.0 | 117.6 | 230.8 |
| Add ozone-free dry gas | 1.000 | 117.6 | 117.6 | 230.8 |

<a id="theory-1.1.2-p6"></a>
The two additions end with the same volume, the same share of all gas and the same ozone per cubic metre. Among the ozone columns, only the share of dry gas tells them apart. If an instrument reports ozone as a share of all gas, we also need the water content to find the dry share. The drop in µg m⁻³ depends on letting the parcel grow. In a rigid 0.980 m³ container held at 298 K, either addition would raise the pressure and leave ozone at 235.6 µg m⁻³. Flushing that container with clean gas would carry some ozone away.

### Weigh the water instead

<a id="theory-1.1.2-p4"></a>
[Equation 1.1.2.1](#theory-1.1.2-eq1) needs water as a mole fraction. If a record gives water by mass, we have to convert it before comparing the ozone shares. A mole fraction counts molecules. For a mass fraction, multiply each amount by its molar mass $M$ in kg mol⁻¹, then divide the species mass by the total mass of the mixture [[2]](#devoe "DeVoe (2020) · §9.1.2, pp. 225–226, Eq. 9.1.2 · Mass fraction from amounts and molar masses."). Parts per billion by mole and by mass can therefore differ for the same gas.

<a id="theory-1.1.2-p5"></a>
Water vapor has two common mass measures. Let $m_\text{w}$ and $m_\text{dry}$ be the masses of vapor and dry gas in kg. Specific humidity $q$ divides the vapor mass by the mass of all the gas. The water mixing ratio $w$ divides it by the dry mass. The italic $w$ is this ratio, and the subscript w means water [[1]](#sp "Seinfeld & Pandis (2016) · §16.3, pp. 670–671, Eq. 16.37 and the first equality of Eq. 16.41 · Specific humidity and water mixing ratio.").

<a id="theory-1.1.2-eq2"></a>
[Equation 1.1.2.2](#theory-1.1.2-eq2) · Water per moist mass and per dry mass

$$
\begin{aligned}
q&=\frac{m_\text{w}}{m_\text{dry}+m_\text{w}}, \\
w&=\frac{m_\text{w}}{m_\text{dry}}=\frac{q}{1-q}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · From moles of water to both mass ratios</summary>

<a id="theory-1.1.2-p7"></a>
Dry gas supplies the rest of the mass, so $1-q=m_\text{dry}/(m_\text{dry}+m_\text{w})$. Divide $q$ by this expression and the total mass cancels, leaving $w$. To start from moles, write each mass as an amount times its molar mass. The amounts are in the ratio $n_\text{w}/n_\text{dry}=x_\text{w}/(1-x_\text{w})$.

<a id="theory-1.1.2-eq3" tabindex="-1"></a>
[Equation 1.1.2.3](#theory-1.1.2-eq3) · Mixing ratio from the water mole fraction

$$
w=\frac{n_\text{w}M_\text{w}}{n_\text{dry}M_\text{dry}}
=\frac{M_\text{w}}{M_\text{dry}}\,\frac{x_\text{w}}{1-x_\text{w}}.
$$

<a id="theory-1.1.2-p8"></a>
Here $M_\text{dry}$ is the mean molar mass of the dry gas. Rearranging [Equation 1.1.2.2](#theory-1.1.2-eq2) gives $q=w/(1+w)$. To recover $x_\text{w}$, multiply [Equation 1.1.2.3](#theory-1.1.2-eq3) by $(1-x_\text{w})M_\text{dry}/M_\text{w}$ and collect the terms in $x_\text{w}$. As the vapor disappears, $q$, $w$ and $x_\text{w}$ all go to zero and the two ozone fractions meet.

</details>

<a id="theory-1.1.2-p9"></a>
Our parcel has $0.0200/0.9800\approx0.0204$ mol of vapor per mol of dry gas. Multiply by the molar mass of water, $M_\text{w}$, over the mean molar mass of the dry gas, $M_\text{dry}$, to get a mass ratio. We use the approximate value for dry air, $M_\text{w}/M_\text{dry}\approx0.622$ [[1]](#sp "Seinfeld & Pandis (2016) · §16.3, p. 670, Eq. 16.39 · Molar mass ratio of water to dry air."). The parcel then has $w\approx0.622\times0.0204=0.0127$ kg of vapor per kg of dry gas, and $q=w/(1+w)\approx0.0125$ kg per kg of all the gas.

<a id="theory-1.1.2-p10"></a>
A humidity record sends us the other way. If it gives $q$, first find $w=q/(1-q)$ from [Equation 1.1.2.2](#theory-1.1.2-eq2). Then turn the mass ratio back into a share of the molecules.

<a id="theory-1.1.2-eq4"></a>
[Equation 1.1.2.4](#theory-1.1.2-eq4) · Water mole fraction from the mixing ratio

$$
x_\text{w}=\frac{w}{M_\text{w}/M_\text{dry}+w}
\approx\frac{w}{0.622+w}.
$$

<a id="theory-1.1.2-p11"></a>
With $w=0.0127$ this returns $x_\text{w}\approx0.0200$, and [Equation 1.1.2.1](#theory-1.1.2-eq1) again gives 117.6 ppb of all the gas. All three water measures stay the same from A to B because the amounts of vapor and dry gas stay fixed. How many ozone molecules does each cubic metre hold?

<a id="theory-1.1.3"></a>
## 1.1.3 Number density and mass concentration

<a id="theory-1.1.3-p1"></a>
Ozone’s share of all the gas molecules is also its share of the pressure. The partial pressure in Pa is defined as $p_i=x_ip$. In an ideal gas mixture it equals $n_iRT/V$ [[2]](#devoe "DeVoe (2020) · §§9.3.1–9.3.2, pp. 241–242, Eqs. 9.3.1 and 9.3.3 · Partial pressure as a definition and its ideal-gas form."). In state A, 117.6 ppb of 101,325 Pa is 0.0119 Pa.

<a id="theory-1.1.3-p2"></a>
At a known temperature, that pressure fixes how many ozone molecules occupy a cubic metre. The Boltzmann constant is $k=1.380649\times10^{-23}$ J K⁻¹ [[3]](#bipm "BIPM · SI defining constants, k · Exact value of the Boltzmann constant."), so $kT$ is an energy per molecule. A pascal is one joule per cubic metre. Dividing $p_i$ by $kT$ therefore gives the molecular number density $N_i$ in molecules per cubic metre, written m⁻³. Here $N_i$ counts molecules of gas $i$. In [§3.1](../properties/size-distributions.md#theory-3.1-p2), the same symbol $N_i$ counts the particles per unit volume in size bin $i$. Weighing the ozone molecules gives the mass concentration $\rho_i$ in kg m⁻³. For ozone we use the rounded molar mass $M_i=0.048$ kg mol⁻¹.

<a id="theory-1.1.3-eq1"></a>
[Equation 1.1.3.1](#theory-1.1.3-eq1) · Molecules and mass per actual volume

$$
\begin{aligned}
N_i&=\frac{x_i\,p}{kT}, \\
\rho_i&=\frac{x_i\,p\,M_i}{RT}.
\end{aligned}
$$

<a id="theory-1.1.3-p20"></a>
What if we know the dry fraction $x_{i,\text{dry}}$? We can use it for all three volumes. For each reporting volume, put the product and temperature from its row in place of $x_ip$ and $T$.

| Reported per | Symbols | In place of $x_ip$ | Temperature |
| --- | --- | --- | --- |
| Actual, moist volume | $\rho_i$, $N_i$ | $x_{i,\text{dry}}(1-x_\text{w})p$ | $T$ |
| Dry volume, same $T$ and $p$ | $\rho_{i,\text{dry}}$, $N_{i,\text{dry}}$ | $x_{i,\text{dry}}\,p$ | $T$ |
| Dry standard volume | $\rho_{i,\text{std,dry}}$, $N_{i,\text{std,dry}}$ | $x_{i,\text{dry}}\,p_\text{std}$ | $T_\text{std}$ |

<a id="theory-1.1.3-p21"></a>
Only the first product is ozone’s partial pressure in the parcel. The other two belong to the calculated dry volumes. Dividing by $V_\text{dry}=(1-x_\text{w})V$ cancels the factor $1-x_\text{w}$, which is why total pressure appears beside the dry fraction. Multiply kg m⁻³ by $10^9$ for µg m⁻³ and m⁻³ by $10^{-6}$ for cm⁻³.

<details class="theory-proof">
<summary>Show full derivation · From a fixed inventory to each concentration</summary>

<a id="theory-1.1.3-p3"></a>
The ozone mass is $n_iM_i$, and it fills $V$. Substitute $n_i=x_in$ and $V=nRT/p$ from [Equation 1.1.1.1](#theory-1.1.1-eq1). The total amount $n$ cancels.

<a id="theory-1.1.3-eq2" tabindex="-1"></a>
[Equation 1.1.3.2](#theory-1.1.3-eq2) · Mass per actual volume

$$
\rho_i=\frac{n_iM_i}{V}
=x_in\,M_i\,\frac{p}{nRT}
=\frac{x_i\,p\,M_i}{RT}.
$$

<a id="theory-1.1.3-p4"></a>
Avogadro’s constant connects the two concentrations. Dividing $M_i$ by that constant gives the mass of one molecule in kg, and dividing $R$ by it gives $k$. Dividing $\rho_i$ by the mass of one molecule therefore leaves the count per volume, $N_i=x_ip/(kT)$.

<a id="theory-1.1.3-p5"></a>
To report ozone per dry volume, divide the same mass by $V_\text{dry}=(1-x_\text{w})V$. For the dry standard volume, use $T_\text{std}$ and $p_\text{std}$ with the dry fraction.

<a id="theory-1.1.3-eq3" tabindex="-1"></a>
[Equation 1.1.3.3](#theory-1.1.3-eq3) · Mass per equivalent dry and dry standard volume

$$
\begin{aligned}
\rho_{i,\text{dry}}&=\frac{\rho_i}{1-x_\text{w}}
=\frac{x_{i,\text{dry}}\,p\,M_i}{RT}, \\
\rho_{i,\text{std,dry}}&=\frac{x_{i,\text{dry}}\,p_\text{std}\,M_i}{RT_\text{std}}.
\end{aligned}
$$

<a id="theory-1.1.3-p6"></a>
The last line contains neither the parcel’s temperature nor its pressure. It is the same for A and B. For the actual volumes, the fixed ozone mass gives a ratio set by the two states.

<a id="theory-1.1.3-eq4" tabindex="-1"></a>
[Equation 1.1.3.4](#theory-1.1.3-eq4) · Expansion from A to B

$$
\begin{aligned}
\frac{\rho_{i,\text{B}}}{\rho_{i,\text{A}}}
&=\frac{V_\text{A}}{V_\text{B}}
=\frac{p_\text{B}}{p_\text{A}}\,\frac{T_\text{A}}{T_\text{B}} \\
&=\frac{80{,}000}{101{,}325}\times\frac{298}{303}
\approx 0.7765.
\end{aligned}
$$

<a id="theory-1.1.3-p7"></a>
Multiplying 230.842 by the unrounded ratio returns 179.251 µg m⁻³. If the states match, the ratio is one.

</details>

<a id="theory-1.1.3-p8"></a>
One mole contains $6.02214076\times10^{23}$ molecules, the number set by Avogadro’s constant [[3]](#bipm "BIPM · SI defining constants, N_A · Exact value of the Avogadro constant."). The parcel holds 4.8092 µmol of ozone throughout. Multiplying by Avogadro’s constant gives $2.896\times10^{18}$ molecules, and multiplying by $M_i$ gives 230.8 µg. Divide either one by each volume from [§1.1.1](#theory-1.1.1). We used unrounded amounts and volumes for the table.

| Divide by | A (µg m⁻³) | B (µg m⁻³) | A (10¹² cm⁻³) | B (10¹² cm⁻³) |
| --- | ---: | ---: | ---: | ---: |
| Actual, moist volume | 230.8 | 179.3 | 2.896 | 2.249 |
| Dry volume, same $T$ and $p$ | 235.6 | 182.9 | 2.955 | 2.295 |
| Dry volume, 273.15 K and 100,000 Pa | 253.6 | 253.6 | 3.182 | 3.182 |

<a id="theory-1.1.3-p9"></a>
Expansion lowers the concentration per actual volume and per dry volume at the parcel’s own $T$ and $p$. The apparent loss disappears in the last row, where both states use one reference volume. Mass and molecules tell the same story because every ozone molecule has the same mass in this calculation. A standard concentration still needs its label. Moving the reference pressure to 101,325 Pa would turn 253.6 into 257.0 µg m⁻³.

<a id="theory-1.1.3-p16"></a>
Particle counts follow the same accounting while the particles stay suspended in the parcel. [Section 3.1](../properties/size-distributions.md#theory-3.1-p3) counts 300 particles per cubic centimetre with diameters from 20 nm up to, but excluding, 80 nm, and holds the sampled air volume fixed. If that air were in state A, reporting per dry standard volume would multiply every height in the size distribution by $V/V_\text{std,dry}\approx1.10$ and turn 300 into about 330 cm⁻³. The particles themselves are untouched, so the peaks stay at the same diameters.

### Bigger sample or expanded parcel?

<a id="theory-1.1.3-p10"></a>
A larger volume can hold air at the same concentration. Compare B with sample C, a larger sample of the air in state A. Both fill 1.29 m³, but only C holds more ozone than A.

<a id="theory-1.1.3-fig1"></a>
![Line plot of ozone mass concentration against air volume. A solid curve for 231 micrograms of ozone falls from 231 micrograms per cubic metre at state A, 1.00 cubic metre, to 179 at state B, 1.29 cubic metres. A dashed horizontal line for different sample volumes of the air at A stays at 231 and reaches sample C, also 1.29 cubic metres, which holds 297 micrograms.](../../images/air-composition/plot.svg)

[**Figure 1.1.3.1.**](#theory-1.1.3-fig1) Ozone mass per cubic metre of actual moist air, plotted against actual moist volume. A is at 298 K and 101.325 kPa. B holds the original 231 µg of ozone at 303 K and 80 kPa. C holds 297 µg at the temperature and pressure of A. The solid curve shows the concentration at each volume for 231 µg of ozone. The path from A to B is unspecified. The vertical axis starts at 145 µg m⁻³. All values come from the synthetic ideal-gas parcel.

<a id="theory-1.1.3-p11"></a>
Collecting more of the same air brings more ozone with it, so C stays on the dashed line. Expanding a sealed parcel brings none. A, B and C all report 253.6 µg per cubic metre of dry gas at standard conditions, yet C holds 297 µg and the other two hold 231 µg. The standard concentration alone cannot tell us how much ozone a sample contains. We also need the volume it refers to.

<a id="theory-1.1.3-p18"></a>
We can check A and B with Particula. Its `get_concentration_from_pressure` takes the partial pressure of one gas in Pa, its molar mass in kg mol⁻¹ and the temperature in K. The code first converts the dry fraction to a fraction of all the gas, then multiplies by the pressure of each state.

```python
import particula as par

ozone_dry_mole_fraction = 120e-9  # mol ozone per mol dry gas
water_mole_fraction = 0.0200  # mol water per mol of all gas
ozone_molar_mass = 0.048  # kg/mol, rounded
ozone_mole_fraction = ozone_dry_mole_fraction * (1 - water_mole_fraction)

initial_temperature, initial_pressure = 298.0, 101325.0  # K, Pa
initial_volume = 1.000  # m³

for state, temperature, pressure in (
    ("A", initial_temperature, initial_pressure),
    ("B", 303.0, 80000.0),
):
    # The same moles of gas fill a new volume at each temperature and pressure.
    volume = (
        initial_volume
        * (temperature / initial_temperature)
        * (initial_pressure / pressure)
    )
    ozone_mass_concentration = par.gas.get_concentration_from_pressure(
        partial_pressure=ozone_mole_fraction * pressure,
        molar_mass=ozone_molar_mass,
        temperature=temperature,
    )  # kg per m³ of moist air
    ozone_mass = ozone_mass_concentration * volume  # kg in the parcel
    print(
        f"{state}: {volume:.4f} m³, "
        f"{ozone_mass_concentration * 1e9:.3f} µg/m³, "
        f"{ozone_mass * 1e9:.3f} µg ozone"
    )
```

```text
A: 1.0000 m³, 230.842 µg/m³, 230.842 µg ozone
B: 1.2878 m³, 179.251 µg/m³, 230.842 µg ozone
```

<a id="theory-1.1.3-p12"></a>
The code multiplies each unrounded concentration by its actual volume and recovers 230.842 µg in both states. This checks the arithmetic for an ideal gas. How real ozone behaves is a separate question.

### Which pressure goes with which fraction?

<a id="theory-1.1.3-p19"></a>
For the actual volume, pair the fraction of all gas with total pressure, or the dry fraction with the pressure of the dry gas, $(1-x_\text{w})p$. Mixing the water bases makes a small error that is easy to overlook. Multiplying the *dry* fraction by the *total* pressure in B gives 182.9 µg m⁻³. That is the correct mass per dry volume and is about 2% too high per actual volume. The [gas chemistry guide](../../guide/processes/gas-chemistry.md#change-concentration-units) applies the same rule to wet and dry mixing ratios.

<a id="theory-1.1.3-p13"></a>
The pressure and temperature must also come from the same state. Using A’s pressure with B’s temperature raises the result for B from 179.3 to 227.0 µg m⁻³, about 27% too high.

<a id="theory-1.1.3-p14"></a>
The basis matters when checking a textbook too. Seinfeld and Pandis convert 120 ppb of *all* gas at 298 K and print 235.6 µg m⁻³ [[1]](#sp "Seinfeld & Pandis (2016) · §1.6, p. 14, conversion box · Ozone at 0.12 ppm, 298 K and a displayed pressure of 1.013 × 10⁵ Pa."). State A holds 230.8 µg per actual cubic metre because our 120 ppb refers to dry gas. The last digit of their value depends on rounding. Our constants and 101,325 Pa give 235.55, while their displayed 8.314 J mol⁻¹ K⁻¹ and 1.013 × 10⁵ Pa give 235.51.

### What a matching number tells us

<a id="theory-1.1.3-p15"></a>
Return to the parcel that seemed to lose ozone. Its mass per actual volume fell by 22%, while its share of dry gas stayed at 120 ppb. We specified that no gas crossed the boundary, reacted or condensed, so expansion explains the whole drop. Without that information, the same readings have a rival explanation. Suppose we start with A in a rigid 1.00 m³ chamber, warm it to 303 K and vent well-mixed gas until the pressure reaches 80,000 Pa at that temperature. It then shows 179.3 µg m⁻³ and 120 ppb too, yet it has lost 51.6 µg of ozone. In these readings, only the volume separates the two histories.

<a id="theory-1.1.3-p22"></a>
Even without a parcel volume, we can compare the dry share in two air samples. If it changes, expansion alone cannot be the cause, and mixing with cleaner air or [chemistry](../chemistry/reaction-kinetics.md#theory-2.1.1) could be. If it holds steady, the record is consistent with expansion, yet a source and a sink could also balance. The dry share is the safer guide when water condenses. If only water leaves the gas phase, ozone’s share of all gas rises and its dry share stays fixed. All of this treats air as an ideal gas and leaves out interactions between molecules.

> Match the temperature, pressure and water basis to compare concentrations. Multiply each concentration by its own volume to compare amounts of ozone.

<a id="theory-1.1.3-p17"></a>
Follow one parcel through time. Pair mass per actual cubic metre with actual volume, or mass per dry standard cubic metre with dry standard volume. A and B return 230.8 µg either way. Multiplying the standard 253.6 µg m⁻³ by B’s actual volume gives 326.6 µg, an apparent gain of 96 µg over the original mass. A real change in gas-phase ozone mass calls for an explanation. Ozone can cross the boundary or move between phases. Chemical reactions can produce or consume it, even inside a sealed parcel. A steady mass can still hide production and removal in balance. If reactions consume ozone, how quickly must a source replace it to keep the mass steady? The next section, [§1.2](residence-times.md), takes up sources and residence times.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §1.6, pp. 10–11, Eqs. 1.6–8, conversion box, p. 14, and §16.3, pp. 670–671, Eqs. 16.37, 16.39 and the first equality of Eq. 16.41. Return to [the gas total](#theory-1.1.1-p1), [the two bases](#theory-1.1.2-p1), [water by mass](#theory-1.1.2-p5), [the molar mass ratio](#theory-1.1.2-p9) or [the ozone conversion](#theory-1.1.3-p14).

<a id="devoe"></a>
[2] Howard DeVoe (2020). [*Thermodynamics and Chemistry*](https://commons.wikimedia.org/wiki/File:DeVoe,_Howard._%C2%ABThermodynamics_and_Chemistry%C2%BB.pdf), 2nd ed., version 10. §9.1.2, pp. 225–226, Eq. 9.1.2, §9.1.5, p. 228, and §§9.3.1–9.3.2, pp. 241–242, Eqs. 9.3.1 and 9.3.3 and the ideal gas equation. Return to [the gas law](#theory-1.1.1-p2), [fixed composition](#theory-1.1.2-p2), [mass fraction](#theory-1.1.2-p4) or [partial pressure](#theory-1.1.3-p1).

<a id="bipm"></a>
[3] Bureau International des Poids et Mesures. [SI defining constants](https://www.bipm.org/en/measurement-units/si-defining-constants). Table entries for the Boltzmann constant $k$ and the Avogadro constant, accessed 22 December 2026. Return to [the gas constant](#theory-1.1.1-p2), [the Boltzmann constant](#theory-1.1.3-p2) or [the Avogadro constant](#theory-1.1.3-p8).

<a id="iupac"></a>
[4] International Union of Pure and Applied Chemistry. “Standard conditions for gases,” *Compendium of Chemical Terminology* (Gold Book), entry S05910. [doi:10.1351/goldbook.S05910](https://doi.org/10.1351/goldbook.S05910), accessed 22 December 2026. [Return to standard conditions](#theory-1.1.1-p3).
