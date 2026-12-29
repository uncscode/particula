---
theorySection: true
theorySymbols:
  c: local-mass-concentration@theory-10.14.1-p7
  Q: local-sampler-air-flow@theory-10.14.1-p7
  E: local-collection-efficiency@theory-10.14.1-p7
  C: local-liquid-mass-concentration@theory-10.14.1-p7
  F: local-liquid-flow@theory-10.14.1-p7
  V: local-volume@theory-10.14.1-p15
  m: local-collected-mass@theory-10.14.1-p15
  B: local-ion-charge-ratio@theory-10.14.1-p18
  W: local-ion-molar-mass@theory-10.14.1-p18
  I: local-xray-line-count-rate@theory-10.14.2-p3
  q: local-thin-film-sensitivity@theory-10.14.2-p3
  x: local-mass-per-area@theory-10.14.2-p3
  A: local-deposit-area@theory-10.14.2-p3
  μ: local-xray-mass-attenuation-coefficient@theory-10.14.2-p6
  χ: local-combined-xray-attenuation@theory-10.14.2-p6
  w: local-element-mass-fraction@theory-10.14.2-p8
  k: local-organic-matter-per-organic-carbon@theory-10.14.3-p9
  s: local-carbon-moved-by-split@theory-10.14.3-p9
  η: local-explained-fraction@theory-10.14.3-p17
  σ: local-standard-uncertainty@theory-10.14.3-p24
description: Follow one day of particles through ion chromatography, X-ray fluorescence and thermal-optical carbon analysis, then add each component once and see how much was detected and how much assigned.
---

# 10.14 Filter chemistry and online soluble ions

<a id="theory-10.14"></a>
<a id="theory-10.14-fig1"></a>
![A round filter deposit divided into slices by mass. Ions make up 54%, carbon 23% and dust elements 3%. A hatched slice of 20% is labelled as assigned by factors.](../../images/filter-chemistry/toc.svg)

<a id="theory-10.14-p1"></a>
A balance gives one number for a whole deposit. Which fraction of that mass can chemistry explain? Three common analyses each see one kind of material. Ion chromatography sees ions, charged atoms or groups that dissolve in water. X-ray fluorescence sees elements from sodium upward. Thermal-optical analysis sees carbon. We follow the calculated day of the [filter section](filter-gravimetry.md#theory-10.12.1-p10), in which 392 µg of dry particles reach the filter. The analyses report 315 µg of them, or 80%. This is the **detected** mass. The other 77 µg is mostly oxygen and hydrogen that none of them reports. We **assign** it with factors, which are multipliers from other studies. Organic carbon, for example, is only the carbon in the organic compounds. Multiplied by 1.8, it gives the whole compounds, called organic matter. The **explained** mass is detected plus assigned, here 100% if the factors are right. Both percentages are shares of the 392 µg that arrived, which we know only because we invented the mixture. A real study divides by the weighed gain. Two analyses see the same sulfur, one as the element and one in sulfate, an ion that contains it. Counting our 87 µg of sulfate twice would give 479 µg, or 122%.

## Knowledge graph

<a id="theory-10.14-fig2"></a>
<img src="../../images/filter-chemistry/graph.svg" width="510" alt="Map titled Which fraction of mass can ions, elements and carbon explain? At the top, 392 µg of dry particles on each of three filters, nylon, PTFE and quartz, beside a PILS. PILS and nylon give the ions: nitrate 71.3, ammonium 53.5 and sulfate 87.2 µg, 212.0 in all. The X-rayed PTFE gives five elements, 12.8 µg, with sulfur, linked to sulfate by the words same sulfur, count once. The heated quartz gives 75 µg of organic and 15 of elemental carbon. The three add 54%, 3% and 23% to the largest box, detected mass, 315 of 392 µg or 80%. Factors assign 77 µg, 60 in organic matter and 17 in dust. Both make the sum of components, 392 µg. It is compared with the weighed mass, which can hold water, 427 µg if the sulfate stays liquid, or lose ammonium nitrate, 300 µg if all goes." />

<a id="theory-10.14-p2"></a>
Read the map from the top. Dry particles land on three filters, because no single material suits every analysis. Washing the nylon filter gives the *Ions*, X-raying the PTFE filter gives the *Elements*, and heating the quartz filter gives the *Carbon*. At the far left, a particle-into-liquid sampler (*PILS*) can replace nylon and report ions during sampling. Sulfur turns up twice, inside sulfate and as an element, so it is counted once. Together the three analyses give the *Detected mass*. Factors assign another 77 µg, 60 µg added to the organic carbon and 17 µg to the dust elements. Detected and assigned mass make the *Sum of components*. Last comes the *Weighed mass*, which can hold water and can lose ammonium nitrate. How does the first analysis turn particles into a number?

<a id="theory-10.14.1"></a>
## 10.14.1 PILS and ion chromatography

<a id="theory-10.14.1-p1"></a>
Three samplers run side by side. Each draws 24.0 m³ of the same air in 24 hours through the same [size cut](filter-gravimetry.md#theory-10.12.1-p1), and each filter receives 392 µg on 11.9 cm². The table follows the United States network IMPROVE in its first three columns [[1]](#improve-351 "UC Davis (2021), SOP 351 v5.1 · §2, p. 6 · Filters and analyses.").

| Filter | Analysis | It reports | Its strength and its limit |
| --- | --- | --- | --- |
| PTFE (Teflon) | Weighing, then X-ray fluorescence | Total mass, elements | Takes up little vapour, but can lose nitrate before weighing or [during drying](mass-closure.md#theory-10.3.2-p14) |
| Nylon | Ion chromatography | Sulfate, nitrate and other ions | [Holds on to nitrate](filter-gravimetry.md#theory-10.12.2-p21), but is itself organic |
| Quartz fiber | Thermal-optical analysis | Organic and elemental carbon | Withstands heating to 840 °C, but takes up organic vapour |

<a id="theory-10.14.1-p2"></a>
Our budget joins separate filters. It is valid if all three collected the same particles, kept them and took up no gas. Nylon also traps nitric acid gas, so a coated passage in front of it, a **denuder**, must remove that gas first. IMPROVE does not measure ammonium. It calculates ammonium from the other ions by assuming which salts are present [[2]](#improve-vi "Hand et al. (2023), IMPROVE Report VI · Table 2.1, p. 2-2, and §2.2.1, p. 2-4 · Ammonium is assumed, not measured."). In our example we do measure it.

<a id="theory-10.14.1-p3"></a>
What is in the 392 µg? The filter section chose the two salts and called the other 180 µg “everything else”. We split that part with numbers picked to add up, so a sum of 392 µg checks our arithmetic and is no evidence that a real filter would close.

| Component | Mass (µg) | What is detected | Detected (µg) | Share detected |
| --- | ---: | --- | ---: | ---: |
| Ammonium sulfate | 120 | Both ions | 120 | 100% |
| Ammonium nitrate | 92 | Both ions | 92 | 100% |
| Organic matter | 135 | Carbon | 75 | 56% |
| Elemental carbon | 15 | Carbon | 15 | 100% |
| Dust | 30 | Five elements | 12.8 | 43% |
| Sum | 392 | | 315 | 80% |

<a id="theory-10.14.1-p4"></a>
The 80% belongs to this mixture. A deposit of mostly dust and organic matter would be detected by only about half, and its sum could still reach 100%.

### How does a PILS put particles into water?

<a id="theory-10.14.1-p5"></a>
The **particle-into-liquid sampler** (PILS) needs no filter. We follow the handbook of the Atmospheric Radiation Measurement (ARM) program. Denuders first remove sulfur dioxide, nitric acid and ammonia, gases that would [dissolve](../chemistry/aqueous-chemistry.md#theory-2.5.1-p2) and be counted as particles. The sampler then mixes about 15 L min⁻¹ of air with steam at 100 °C. The mixture holds more vapour than it can keep, and the particles grow into droplets of about 1 µm or more. These hit a plate, and a small steady flow of water washes them off toward the analysis [[3]](#arm-pils "Watson (2016), DOE/SC-ARM-TR-162 · §9.0, PDF p. 13, and §14.4, PDF p. 19 · Steam growth, impaction and denuders.").

<a id="theory-10.14.1-p6"></a>
The liquid is divided between two **ion chromatographs**, one for negative and one for positive ions. In each, a packed column holds some ions back longer than others, and each ion leaves as a peak in the electrical conductivity. Its area, compared with standards of known strength, gives the concentration in the liquid.

### How does a liquid concentration become an air concentration?

<a id="theory-10.14.1-p7"></a>
What goes in must come out. Let $c$ be the mass of one ion per volume of air, in kg m⁻³, and $Q$ the air flow, in m³ s⁻¹. A fraction $E$ of that ion, the **collection efficiency**, reaches the liquid. The liquid leaves the plate at flow $F_{\mathrm{out}}$, in m³ s⁻¹, and holds the ion at mass concentration $C_{\mathrm{ion}}$, in kg m⁻³. In steady operation the rate collected, $E\,c\,Q$, equals the rate that leaves, $C_{\mathrm{ion}}F_{\mathrm{out}}$.

<a id="theory-10.14.1-p8"></a>
We know the wash flow $F_{\mathrm{wash}}$ that we pump in, but $F_{\mathrm{out}}$ is larger because steam condenses into it. An **internal standard** measures the difference. It is a salt that the air does not contain, added to the wash water at a known concentration $C_{\mathrm{in}}$. The condensed water dilutes it to $C_{\mathrm{out}}$. The same amount of standard passes per second before and after, so $F_{\mathrm{wash}}C_{\mathrm{in}}=F_{\mathrm{out}}C_{\mathrm{out}}$.

<a id="theory-10.14.1-eq1"></a>
[Equation 10.14.1.1](#theory-10.14.1-eq1)

$$
F_{\mathrm{out}}=F_{\mathrm{wash}}\,\frac{C_{\mathrm{in}}}{C_{\mathrm{out}}},
\qquad
c=\frac{C_{\mathrm{ion}}\,F_{\mathrm{out}}}{E\,Q}.
$$

<a id="theory-10.14.1-p9"></a>
This assumes that the standard is neither lost nor formed, that it mixes fully with the sample, and that the added water contains none of the ion. If $Q$ is the flow at outside temperature and pressure, $c$ is on [actual volume](filter-gravimetry.md#theory-10.12.1-p11). The NASA aircraft [PILS files that Particula reads](../../guide/data-model/earthdata.md#read-an-individual-aircraft-or-station-instrument) are per standard cubic metre, so convert them before you compare them with $c$.

<a id="theory-10.14.1-p10"></a>
The handbook's instrument washes with 0.86 mL min⁻¹ of water that contains 2 µmol L⁻¹ of lithium perchlorate as the standard [[3]](#arm-pils "Watson (2016), DOE/SC-ARM-TR-162 · Table 4, PDF p. 18 · Wash flow and internal standard."). We choose the rest. The standard returns at 1.80 µmol L⁻¹, the liquid holds 0.594 µmol L⁻¹ of sulfate, and $E=1$. The outlet flow is 0.86 × 2.00/1.80 = 0.956 mL min⁻¹. Times the molar mass of sulfate, 96.06 g mol⁻¹, the reading becomes the mass concentration $C_{\mathrm{ion}}$, 57.1 µg L⁻¹. Then $c$ = 0.594 × 96.06 × 0.86 × (2.00/1.80)/15.0 = 3.63 µg m⁻³. In the 24.0 m³ that each filter sampled, that is 87.2 µg of sulfate. Without the dilution we would report 3.27, which is 10% low.

### How do the units work?

<a id="theory-10.14.1-p11"></a>
A liquid concentration in µmol L⁻¹, times a molar mass in g mol⁻¹, times a flow in mL min⁻¹, gives ng min⁻¹. Divide by L min⁻¹ of air to get ng L⁻¹, which is the same as µg m⁻³. No other factor is needed.

<a id="theory-10.14.1-p12"></a>
The program does this for three ions and checks their charge.

```python
import numpy as np

air_flow = 15.0  # L/min drawn through the sampler
wash_flow = 0.86  # mL/min pumped onto the impactor
standard_in = 2.00  # µmol/L of internal standard in the wash liquid
standard_out = 1.80  # µmol/L of the same standard at the chromatograph
collected = 1.0  # fraction of each ion that reaches the liquid, assumed

ions = ["sulfate", "nitrate", "ammonium"]
liquid = np.array([0.594, 0.752, 1.940])  # µmol/L at the chromatograph
molar_mass = np.array([96.06, 62.00, 18.04])  # g/mol
charge = np.array([-2, -1, 1])

# Water from the steam dilutes the standard, which reveals the outlet flow.
liquid_flow = wash_flow * standard_in / standard_out  # mL/min
# µmol/L x g/mol x mL/min is ng/min, and ng/min over L/min is µg/m^3.
air = liquid * molar_mass * liquid_flow / (collected * air_flow)

print(f"liquid leaving: {liquid_flow:.3f} mL/min")
for name, value in zip(ions, air, strict=True):
    print(f"{name}: {value:.2f} µg/m^3")
cations = np.sum((liquid * charge)[charge > 0])
anions = -np.sum((liquid * charge)[charge < 0])
print(f"cation charge / anion charge: {cations / anions:.2f}")
```

<a id="theory-10.14.1-p13"></a>
It prints an outlet flow of 0.956 mL min⁻¹, then 3.63, 2.97 and 2.23 µg m⁻³ for sulfate, nitrate and ammonium, and a charge ratio of 1.00.

### What can a PILS miss?

<a id="theory-10.14.1-p14"></a>
It misses anything that does not dissolve, such as soot and most mineral dust. Hot steam may also drive off material that evaporates easily [[4]](#borras-2023 "Borrás et al. (2023) · §6.2.3, pp. 233–234 · Soluble compounds, evaporation."). By our reasoning, that includes ammonium, which can leave the warm liquid as ammonia. We found no size for that loss, so $E=1$ is an assumption. The handbook estimates an overall uncertainty of about 10% for each ion, from flows and calibration [[3]](#arm-pils "Watson (2016), DOE/SC-ARM-TR-162 · §7.4.1, PDF p. 12 · Overall uncertainty."). That passage does not mention collection efficiency or evaporation.

### Is a filter extract any different?

<a id="theory-10.14.1-p15"></a>
It is the same balance over a day. Soak the nylon filter in a volume $V_{\mathrm{ext}}$ of pure water, in m³, and measure the ion's mass concentration $C_{\mathrm{ext}}$ in that extract. Subtract $m_{\mathrm{blank}}$, the mass of the ion, in kg, found on a [field blank](filter-gravimetry.md#theory-10.12.2-p24) extracted in the same way. Divide by the sampled air volume $V$.

<a id="theory-10.14.1-eq2"></a>
[Equation 10.14.1.2](#theory-10.14.1-eq2)

$$
c=\frac{C_{\mathrm{ext}}\,V_{\mathrm{ext}}-m_{\mathrm{blank}}}{V}.
$$

<a id="theory-10.14.1-p16"></a>
Choose 15.0 mL of water, a reading of 5.916 µg mL⁻¹ and a blank of 1.5 µg. The extract holds 88.7 µg, the sample 87.2 µg, and the air 3.63 µg m⁻³ again.

### Do the ions add up?

<a id="theory-10.14.1-p17"></a>
Split our two salts into their ions by molar mass.

| Ion | From the sulfate salt (µg) | From the nitrate salt (µg) | Total (µg) | Charge (nmol) |
| --- | ---: | ---: | ---: | ---: |
| Sulfate | 87.2 | 0 | 87.2 | 1,816 |
| Nitrate | 0 | 71.3 | 71.3 | 1,149 |
| Ammonium | 32.8 | 20.7 | 53.5 | 2,966 |
| Sum | 120.0 | 92.0 | 212.0 | |

<a id="theory-10.14.1-p18"></a>
The last column offers a check. Dry salt has no net charge, so the positive and negative charges should match. Let $m$ now be the mass of each ion, in kg, and $W$ its molar mass, in kg mol⁻¹. Sulfate carries two charges, and nitrate and ammonium carry one. The **ion balance** $B$ is the ratio of positive to negative charge.

<a id="theory-10.14.1-eq3"></a>
[Equation 10.14.1.3](#theory-10.14.1-eq3)

$$
B=\frac{m_{\mathrm{ammonium}}/W_{\mathrm{ammonium}}}
{2\,m_{\mathrm{sulfate}}/W_{\mathrm{sulfate}}+m_{\mathrm{nitrate}}/W_{\mathrm{nitrate}}}.
$$

<a id="theory-10.14.1-p19"></a>
Here $B=2966/(1816+1149)=1.00$. If 10% of the ammonium escapes from the hot liquid, the reading falls from 53.5 to 48.1 µg, and $B$ to 0.90. If each ion is known to 5%, $B$ has a standard uncertainty of 0.06, so one sample with 0.90 is no clear signal. With the handbook's 10% it is 0.12.

<a id="theory-10.14.1-p20"></a>
Even a clear value of $B$ leaves three things open.

1. **It does not name the cause of a gap.** A value below 1 can mean lost ammonium, acid in the particles, or a positive ion that nobody measured, such as sodium or calcium. A value above 1 means a missing negative ion. Every major ion belongs in $B$.
2. **It can miss ammonium nitrate that evaporated.** From an inert filter such as PTFE, both ions leave together, so the charges still match. Lose all 92 µg and $B$ is still 1.00.
3. **It does not give the pH.** That depends on the water the particles held in the air. The chromatograph sees a dilute extract, and it reports bisulfate as sulfate.

<a id="theory-10.14.1-p21"></a>
Nylon behaves differently from PTFE. It holds the nitrate but can let ammonia go, and then $B$ falls without any acid in the particles. A review quotes monthly mean losses of 10–28% of the ammonium in summer at six IMPROVE sites [[5]](#chow-2015 "Chow et al. (2015) · Section on ammonium and nitrate volatilization, quoting Yu et al. (2005, 2006) · Ammonium lost behind a carbonate denuder.").

<a id="theory-10.14.1-p22"></a>
The ions account for 212 of our 392 µg. Most dust does not dissolve. How can we measure it without dissolving anything?

<a id="theory-10.14.2"></a>
## 10.14.2 X-ray fluorescence and elemental budgets

<a id="theory-10.14.2-p1"></a>
In **X-ray fluorescence** (XRF), an X-ray strikes an atom in the deposit and knocks out one of its inner electrons. An outer electron falls into the gap, and the atom can emit a new X-ray, a **line** of that element. Its energy is the difference between the two electron levels, so it identifies the element. The number counted tells us how much of it is there [[6]](#rti-xrf "RTI (2009), XRF SOP Rev. 5 · §1.1, pp. 3–4 · Characteristic lines."). The filter survives, so it can be weighed first.

<a id="theory-10.14.2-p2"></a>
Light elements are a problem. Few of their atoms emit an X-ray after losing an inner electron, and very little matter stops these weak X-rays. The method starts at sodium [[6]](#rti-xrf "RTI (2009), XRF SOP Rev. 5 · §1.0, p. 3 · Elements 11 to 92."), and sodium itself is weak. In IMPROVE its detection limit is 0.046 µg cm⁻², against 0.001 for sulfur [[1]](#improve-351 "UC Davis (2021), SOP 351 v5.1 · Table 10, pp. 28–29 · Detection limits from 2020 onward."). Hydrogen, carbon, nitrogen and oxygen are not reported at all.

### How does a count become a mass?

<a id="theory-10.14.2-p3"></a>
Begin with a deposit too thin to stop X-rays. Let $x_{\mathrm{el}}$ be the mass of one element per area of deposit, in kg m⁻². Let $I$ be the count rate of its line, in s⁻¹, less the background of a clean filter. It is proportional to $x_{\mathrm{el}}$. The constant is the **sensitivity** $q$, in s⁻¹ per kg m⁻², found with a thin film of known mass per area. Multiply by the deposit area $A$, in m², to get the mass $m_{\mathrm{el}}$ of the element on the filter, in kg.

<a id="theory-10.14.2-eq1"></a>
[Equation 10.14.2.1](#theory-10.14.2-eq1)

$$
x_{\mathrm{el}}=\frac{I}{q},\qquad m_{\mathrm{el}}=A\,x_{\mathrm{el}}.
$$

<a id="theory-10.14.2-p4"></a>
The [beta monitor](continuous-mass-monitors.md#theory-10.13.1-p4) uses the same second step, and also needs an even deposit. Our sulfate holds 29.1 µg of sulfur. On 11.9 cm² that is 2.4 µg cm⁻².

### When does the deposit hide its own signal?

<a id="theory-10.14.2-p5"></a>
Real deposits absorb some X-rays on the way in and some on the way out, so the detector counts too few. This is **self-absorption**. For our filter it matters little to the sum, about 1% even if all the dust sits in coarse 1.5 µm grains. It matters more to the dust, a sixth of it.

<a id="theory-10.14.2-p6"></a>
Let $\mu$ be the mass attenuation coefficient, in m² kg⁻¹. In the previous section it described electrons. Here it describes X-rays, and it has one value $\mu_{\mathrm{in}}$ for the incoming X-ray and another $\mu_{\mathrm{line}}$ for the emitted line. The source and the detector stand on the same side of the filter. Suppose both X-rays cross the layer at 90° to each other and 45° to its surface. The slant makes each path longer by $1/\sin45^\circ$. Combine the two in $\chi$, also in m² kg⁻¹. For an even layer of total mass per area $x$, in kg m⁻², the fraction of the signal that escapes is

<a id="theory-10.14.2-eq2"></a>
[Equation 10.14.2.2](#theory-10.14.2-eq2)

$$
\frac{I}{q\,x_{\mathrm{el}}}=\frac{1-e^{-\chi x}}{\chi x},
\qquad
\chi=\frac{\mu_{\mathrm{in}}+\mu_{\mathrm{line}}}{\sin45^\circ}.
$$

<a id="theory-10.14.2-p7"></a>
If $\chi x$ is small, the fraction is close to $1-\chi x/2$. Our 392 µg on 11.9 cm² is 32.9 µg cm⁻². With attenuation coefficients from the National Institute of Standards and Technology (NIST) [[7]](#nist-xray "NIST X-Ray Mass Attenuation Coefficients · Element tables · Interpolated by us.") and an incoming X-ray of 3.69 keV (thousand electronvolts), we find 15.3 m² kg⁻¹ on the way in and 115 for the aluminium line on the way out, so $\chi=130.3/\sin45^\circ=184$ m² kg⁻¹ for this deposit. That gives $\chi x=0.061$, and 97% of the signal escapes. We use the same energy for silicon and sulfur, and 9.88 keV for calcium, titanium and iron, whose line escapes to more than 99%. Energies and angles are our choices.

<details class="theory-proof">
<summary>Show full derivation · Signal from an absorbing layer</summary>

<a id="theory-10.14.2-p8"></a>
Let the element make up a mass fraction $w$ of an even layer, so $x_{\mathrm{el}}=w\,x$. Look at a thin slice at depth $x'$, counted as mass per area from the surface. The incoming X-ray reaches it weakened by $e^{-\mu_{\mathrm{in}}x'/\sin45^\circ}$, and its line leaves weakened by $e^{-\mu_{\mathrm{line}}x'/\sin45^\circ}$. The product is $e^{-\chi x'}$. Without absorption the slice would give $q\,w\,dx'$. Add up all slices.

<a id="theory-10.14.2-eq3" tabindex="-1"></a>
[Equation 10.14.2.3](#theory-10.14.2-eq3) · Sum over depth

$$
\begin{aligned}
I &= \int_0^x q\,w\,e^{-\chi x'}\,dx'
   = q\,w\,\frac{1-e^{-\chi x}}{\chi},\\
\frac{I}{q\,x_{\mathrm{el}}} &= \frac{I}{q\,w\,x}
   = \frac{1-e^{-\chi x}}{\chi x}
   = 1-\frac{\chi x}{2}+\frac{(\chi x)^2}{6}-\cdots
\end{aligned}
$$

<a id="theory-10.14.2-p9"></a>
Units check: (m² kg⁻¹)(kg m⁻²) is a pure number. For aluminium in our deposit, $184\times3.29\times10^{-4}=0.061$ and the fraction is 0.970. For a very thick layer the count rate approaches $qw/\chi$, which depends on composition and no longer on the amount. The derivation assumes one incoming energy, separate lines, and no line excited by another element.

</details>

<a id="theory-10.14.2-p10"></a>
Three percent sounds harmless. But we used the *average* mass per area, and each X-ray meets a single grain. For a round grain, divide its mass by the area of its shadow. The result is two thirds of density times diameter.

<a id="theory-10.14.2-fig1"></a>
<img src="../../images/filter-chemistry/absorption.svg" width="510" alt="Fraction of the X-ray signal that escapes against mass per area from 1 to 10,000 µg per square centimetre. All curves fall from 1, aluminium and silicon first, then sulfur, then iron. A vertical line marks the deposit average at 33, where 3% of the aluminium signal is hidden. Two more mark dust grains of 1 µm at 177, hiding 14%, and 1.5 µm at 265, hiding 20%." />

**Figure 10.14.2.1.** A thin deposit can contain thick grains. The curves are even layers from [Equation 10.14.2.2](#theory-10.14.2-eq2). Aluminium, silicon and iron sit in pure dust, sulfur in ammonium sulfate. The filled circle is aluminium in our mixed deposit. The open marks are single round grains of dust: circles for aluminium, squares for silicon and diamonds for iron. Each grain is placed at its mass over the area of its shadow. All values are calculated, with 90° between the two X-rays.

<a id="theory-10.14.2-p11"></a>
A 1.5 µm grain of our dust, with a density of 2,650 kg m⁻³, has 265 µg cm⁻², 8 times the value of our deposit. It hides 20% of its own aluminium signal, and a 1 µm grain hides 14%. These are averages over all paths through a sphere, and you can estimate them. For pure dust, $\mu_{\mathrm{in}}+\mu_{\mathrm{line}}$ is 155 m² kg⁻¹, against 130 for our mixed deposit. The average path from a point inside a sphere to its surface is 3/8 of the diameter, each way. For 1.5 µm that gives $1-e^{-0.23}=21\%$, close to the full average. An even layer with the same mass per area hides more, 24%, because its slanted paths are longer. Larger grains hide more, but few reach this filter. The 1.5 µm grain already has an [aerodynamic diameter](filter-gravimetry.md#theory-10.12.1-p1) of 2.5 µm, and the inlet stops about half of such grains. If all 30 µg of our dust sat in them, uncorrected, it would read about 25 µg. That is a sixth of the dust, but about 1% of the sum.

<a id="theory-10.14.2-p12"></a>
IMPROVE applies no correction, because the effect inside fine particles is minor for most elements [[8]](#improve-301 "UC Davis (2022), SOP 301 v2.5 · §6, p. 10 · No attenuation correction for fine particles."). Another laboratory corrects for attenuation in the deposit but not for particle size, which is unknown. It puts size effects far below 1% for most elements, but names aluminium as affected [[6]](#rti-xrf "RTI (2009), XRF SOP Rev. 5 · §§4.3 and 4.4 · Size effects and attenuation correction.").

### Is three times sulfur equal to sulfate?

<a id="theory-10.14.2-p13"></a>
XRF counts sulfur atoms, whatever they are bound to. If all are in sulfate, each gram of sulfur means [96.06/32.06 = 3.00 g](../thermodynamics/elemental-budgets.md#theory-1.3.1-p1) of sulfate. Our 29.1 µg of sulfur gives back the 87.2 µg that the chromatograph found.

<a id="theory-10.14.2-p14"></a>
Shakya and Peltier compared XRF sulfur with sulfate at 334 sites in the United States. Without pairs that differed by more than a factor of two, the slope of XRF sulfur against sulfate sulfur lay between 0.90 and 1.10 at most sites. It was higher at 14 and lower at 15. Many sites still had more sulfur than sulfate explains [[9]](#shakya-2015 "Shakya & Peltier (2015) · Abstract, and Results, §3, first paragraph · Slopes by site, for pairs with a ratio between 0.5 and 2."). A higher value can mean sulfur in organic compounds or insoluble minerals, or ions that were not fully collected. A lower value can mean self-absorption or a calibration error.

### Which atoms are we counting twice?

<a id="theory-10.14.2-p15"></a>
Choose one method's sulfur for the sum and use the other as a check. Added beside the ions, our sulfur would contribute 29.1 µg as an element, 87.2 µg as sulfate, or 120 µg as ammonium sulfate. Chlorine overlaps with chloride, and potassium with its ion [[5]](#chow-2015 "Chow et al. (2015) · Introduction · Elements to leave out."). By our reasoning, so does calcium, as an ion and again in dust.

### How do five elements become dust?

<a id="theory-10.14.2-p16"></a>
Mineral dust is mostly oxides, and XRF does not report the oxygen, so we assign it. Aluminium as Al₂O₃ weighs 1.89 times the aluminium alone. The IMPROVE procedure of 2021 assumes that such oxides make up 86% of average sediment, and 1.89/0.86 = 2.20. With $m$ in µg or kg throughout, its **dust sum** is [[1]](#improve-351 "UC Davis (2021), SOP 351 v5.1 · §9.2.5.3 and Eq. 351-31, pp. 33–34 · Soil formula and its assumptions.")

<a id="theory-10.14.2-eq4"></a>
[Equation 10.14.2.4](#theory-10.14.2-eq4)

$$
\begin{aligned}
m_{\mathrm{dust}} &= 2.20\,m_{\mathrm{Al}}+2.49\,m_{\mathrm{Si}}+1.63\,m_{\mathrm{Ca}}\\
&\quad+2.42\,m_{\mathrm{Fe}}+1.94\,m_{\mathrm{Ti}}.
\end{aligned}
$$

<a id="theory-10.14.2-p17"></a>
The iron factor hides an extra ingredient. Potassium also comes from smoke, so the procedure takes soil potassium as 0.6 of the iron and builds its oxide into the 2.42. If you add all the measured potassium, you count the soil part twice. The procedure takes only the rest, potassium minus 0.6 times iron, as a sign of smoke [[1]](#improve-351 "UC Davis (2021), SOP 351 v5.1 · Eq. 351-34, p. 34 · Non-soil potassium."). By our reasoning, calcium bound to nitrate or sulfate makes the formula slightly too high, because the oxygen is already in the ion.

<a id="theory-10.14.2-p18"></a>
Our 30 µg of dust holds 2.35 µg of aluminium, 7.95 of silicon, 1.09 of calcium, 1.25 of iron and 0.12 of titanium. The five weigh 12.8 µg, and the formula turns them into 30.0. The other 17.2 µg, mostly oxygen, is assigned. What remains to be measured is carbon.

<a id="theory-10.14.3"></a>
## 10.14.3 Thermal-optical carbon and charring

<a id="theory-10.14.3-p1"></a>
Particles contain two broad kinds of carbon. **Organic carbon** (OC) is the carbon in organic compounds, many of which evaporate or break up when heated. **Elemental carbon** (EC) is dark, sootlike carbon that mostly stays put when heated until oxygen burns it. Together they are the **total carbon** (TC). Thermal-optical analysis separates them by heating a small punch of the quartz filter, first in helium and then in helium with a little oxygen. The carbon that leaves is converted to carbon dioxide and measured. Multiply by the deposit area over the punch area, which assumes an even deposit, as for XRF.

<a id="theory-10.14.3-p2"></a>
One common temperature program is IMPROVE_A. It holds the punch at 140, 280, 480 and 580 °C in helium, then at 580, 740 and 840 °C in 98% helium and 2% oxygen [[10]](#dri-improve "DRI (2017), SOP 2-231r0 · §1.7, pp. 10–11 · IMPROVE_A steps.").

### Why does the analysis need a laser?

<a id="theory-10.14.3-p3"></a>
The first gas should release the OC and the second the EC. But organic matter chars, as toast does. Part of it turns black in helium, stays on the filter and burns later, in oxygen. Without a correction it would count as EC.

<a id="theory-10.14.3-p4"></a>
A laser watches the punch throughout. As the organic matter chars, the filter gets darker and the signal falls. When oxygen enters, the dark carbon burns and the signal rises again. The moment when it regains its starting value is the **split**. Carbon that leaves before it is called OC, and carbon that leaves after it EC [[10]](#dri-improve "DRI (2017), SOP 2-231r0 · §1.2, p. 6, and §1.7, pp. 10–11 · Charring and the split."). The light can be measured after it bounces off the filter (**reflectance**) or passes through (**transmittance**). The two can disagree, because transmittance also sees char deep inside the filter.

<a id="theory-10.14.3-p5"></a>
Suppose that all organic carbon leaves or chars in helium, and only char and EC absorb the light. The split is then right if char and EC absorb equally per mass. It is also right if no EC leaves in helium and all the char burns before the EC. Neither always holds [[11]](#cavalli-2010 "Cavalli et al. (2010) · §3, p. 81 · The two assumptions of the optical correction.").

### How much does the protocol matter?

<a id="theory-10.14.3-p6"></a>
In one exercise, 17 European laboratories analysed the same five loaded filters with two programs, called NIOSH870 and EUSAAR2. Their hottest helium steps are 870 and 650 °C. NIOSH870 gave 0.98 of the total carbon of EUSAAR2 but, with the transmittance correction, only 0.80 of its elemental carbon [[12]](#panteliadis-2015 "Panteliadis et al. (2015) · Abstract, pp. 779–780, Table 2, p. 782, and §3.3, p. 785 · Temperature steps and ratios."). Both ratios compare averages that give outlying results less weight. With the reflectance correction, these averages and the raw data disagree even on which program finds more EC, so we do not use that ratio. Between the protocols in use by 2010, the share of EC in total carbon could differ by up to a factor of five [[11]](#cavalli-2010 "Cavalli et al. (2010) · Abstract, p. 79 · Range between protocols.").

<a id="theory-10.14.3-p7"></a>
One reason is that hotter step. In twelve prepared samples, on average 2.5% of the light-absorbing carbon had left in helium at 650 °C, and 21% at 850 °C. A hot helium step can therefore make EC too low. A cool one, at 550 °C or below, can leave OC for the oxygen stage and make EC too high [[11]](#cavalli-2010 "Cavalli et al. (2010) · p. 84 · Early loss in helium, and OC left for oxygen."). No certified reference material shows which program is right [[12]](#panteliadis-2015 "Panteliadis et al. (2015) · §2.3.1, p. 783 · Robust mean as the reference value."), so report the program *and* the optical correction with every OC and EC value.

### What happens to the mass if the split moves?

<a id="theory-10.14.3-p8"></a>
Organic matter also contains oxygen, hydrogen and other elements. We assign them with a multiplier.

<a id="theory-10.14.3-p9"></a>
Let $k$ be the mass of organic matter per mass of organic carbon. (In the previous section $k$ was a stiffness.) Write $m_{\mathrm{OC}}$ and $m_{\mathrm{EC}}$ for the two carbon masses, in kg. Another protocol moves a carbon mass $s$, in kg, from EC to OC at fixed total carbon. The explained mass of organic matter (OM) plus EC changes from $m_{\mathrm{OM+EC}}$ to $m_{\mathrm{moved}}$.

<a id="theory-10.14.3-eq1"></a>
[Equation 10.14.3.1](#theory-10.14.3-eq1)

$$
\begin{aligned}
m_{\mathrm{OM+EC}} &= k\,m_{\mathrm{OC}}+m_{\mathrm{EC}},\\
m_{\mathrm{moved}}-m_{\mathrm{OM+EC}} &= k\,s-s=(k-1)\,s .
\end{aligned}
$$

<a id="theory-10.14.3-p10"></a>
Our filter has 75 µg of OC, 15 µg of EC and $k=1.8$, so its organic matter is 75 × 1.8 = 135 µg. Hold total carbon at 90 µg and move the split.

| Moved to OC (µg) | OC (µg) | EC (µg) | Change in EC | Sum of all components (µg) | Change in sum |
| ---: | ---: | ---: | ---: | ---: | ---: |
| −5 | 70 | 20 | +33% | 388 | −1.0% |
| 0 | 75 | 15 | 0 | 392 | 0 |
| +5 | 80 | 10 | −33% | 396 | +1.0% |
| +15 | 90 | 0 | −100% | 404 | +3.1% |

<a id="theory-10.14.3-p11"></a>
Moving a third of the EC changes the sum by only 1%, so agreement with the balance says almost nothing about the split. If our values came from EUSAAR2 with transmittance, NIOSH870 would report 0.80 × 15 = 12 µg of EC and 0.98 × 90 = 88.2 µg of total carbon, which leaves 76.2 µg of OC. The 3 µg that move from EC to OC add 0.8 × 3 = 2.4 µg to the sum. The missing 1.8 µg of total carbon takes away 1.8 × $k$ = 3.2 µg. The sum falls by only 0.8 µg.

### Is all the organic carbon from particles?

<a id="theory-10.14.3-p12"></a>
No. Quartz fibers have a large surface, and organic vapour sticks to it. This [adsorption](../thermodynamics/organic-partitioning.md#theory-4.3.1) adds carbon that was never in a particle. Suppose 10 µg of vapour carbon joins our 75 µg. The filter reads 85 µg of OC, and the multiplier turns the extra into 18 µg of organic matter, 4.6% of the deposit.

<a id="theory-10.14.3-p13"></a>
One remedy is a second quartz filter behind the first, a **backup filter**. The particles stop at the first, and vapour reaches both. Subtract the backup's 10 µg from 85 and we recover 75, if both take up the same vapour and nothing evaporates from the particles. If the backup takes up only half as much, the result is 5 µg too high. If 8 µg of particle carbon evaporates from the first filter and half of it sticks to the backup, the result is 12 µg too low.

<a id="theory-10.14.3-p14"></a>
In 2005 and 2006, backup filters at six IMPROVE sites held on average 0.33 ± 0.09 µg of OC per cubic metre of sampled air [[13]](#chow-2010 "Chow et al. (2010) · Table 3, p. 5229 · Organic carbon on backup filters."). Our 10 µg is 0.42 µg m⁻³. For its routine data, IMPROVE subtracts the median field blank from OC [[1]](#improve-351 "UC Davis (2021), SOP 351 v5.1 · Eq. 351-13, pp. 24–25 · Carbon blank."). Any blank error that is left is multiplied by $k$.

### Where does the multiplier come from?

<a id="theory-10.14.3-p15"></a>
Not from this analysis. Organic matter with more oxygen has a larger $k$, and it usually gains oxygen as it ages. The value 1.4 began as an average over compounds measured in Los Angeles. In a later study across the IMPROVE network, 90% of the long-term estimates fell between 1.37 and 1.94 [[14]](#simon-2011 "Simon et al. (2011) · Abstract and p. 2933 · Origin of 1.4 and range of estimates."). A review gives 1.2 for fresh urban particles up to 2.6 for aged ones [[5]](#chow-2015 "Chow et al. (2015) · Section on organic matter · Reported range of the multiplier.").

<a id="theory-10.14.3-p16"></a>
The IMPROVE procedure of 2021 multiplies all OC by 1.8 [[1]](#improve-351 "UC Davis (2021), SOP 351 v5.1 · Eq. 351-37, p. 35 · Organic mass from organic carbon."). The network's report of 2023 uses a value for each month, from 1.5 in January to March up to 2.1 in August, and raises the dust sum by 15% [[2]](#improve-vi "Hand et al. (2023), IMPROVE Report VI · Tables 2.1 and 2.2, pp. 2-2 to 2-4 · Monthly multipliers and scaled dust."). From the same analyses, our filter would come to 374 µg by the January rule and 419 µg by the August rule. Always name the version.

### What does the whole sum look like?

<a id="theory-10.14.3-p17"></a>
Let $m_{\mathrm{ions}}$ be the mass of the ions we take into the sum, in kg. Here there are three. Let $m_{\mathrm{other}}$ be the mass of elements or ions that no other term counts, such as potassium from smoke. Here it is zero. Let $\Delta m$ be the [weighed gain](filter-gravimetry.md#theory-10.12.1-p9) of the PTFE filter, in kg. The **explained fraction** $\eta$ is the explained mass over the weighed gain. It compares two measurements, so it can exceed 1. It is the share of what arrived only if the weighed gain equals the dry mass that arrived.

<a id="theory-10.14.3-eq2"></a>
[Equation 10.14.3.2](#theory-10.14.3-eq2)

$$
\begin{aligned}
m_{\mathrm{sum}} &= m_{\mathrm{ions}}+k\,m_{\mathrm{OC}}+m_{\mathrm{EC}}+m_{\mathrm{dust}}+m_{\mathrm{other}},\\
\eta &= \frac{m_{\mathrm{sum}}}{\Delta m}.
\end{aligned}
$$

<a id="theory-10.14.3-p18"></a>
The program adds our components, counts sulfate twice, and moves the split.

```python
# Masses found on filters that each sampled the same 24.0 m^3 (µg)
ions = {"sulfate": 87.2, "nitrate": 71.3, "ammonium": 53.5}
organic_carbon, elemental_carbon = 75.0, 15.0
elements = {"Al": 2.35, "Si": 7.95, "Ca": 1.09, "Fe": 1.25, "Ti": 0.12}
other = 0.0  # counted nowhere else, such as potassium from smoke

# Mass assigned per mass found
dust_factor = {"Al": 2.20, "Si": 2.49, "Ca": 1.63, "Fe": 2.42, "Ti": 1.94}
organic_multiplier = 1.8  # not measured by the carbon analysis

total_carbon = organic_carbon + elemental_carbon
detected = sum(ions.values()) + total_carbon + sum(elements.values()) + other
dust = sum(dust_factor[name] * mass for name, mass in elements.items())
fixed = sum(ions.values()) + dust + other  # does not move with the split


def component_sum(shift):
    """Add each component once after moving shift µg from EC to OC."""
    organic_matter = organic_multiplier * (organic_carbon + shift)
    return fixed + organic_matter + elemental_carbon - shift


print(f"detected {detected:.1f} µg, sum {component_sum(0):.1f} µg")
print(f"assigned by factors {component_sum(0) - detected:.1f} µg")
print(f"sulfate counted twice {component_sum(0) + ions['sulfate']:.1f} µg")
for shift in (-5, 5, 15):
    print(f"shift {shift:+d} µg: sum {component_sum(shift):.1f} µg")
```

<a id="theory-10.14.3-p19"></a>
It prints 314.8 µg detected, a sum of 392.0 µg and 77.2 µg assigned. With sulfate counted twice the sum is 479.2 µg. The shifts of −5, +5 and +15 µg give 388.0, 396.0 and 404.0 µg.

### Does a sum near 100% mean that we are right?

<a id="theory-10.14.3-p20"></a>
No. The weighed mass changes with [water and nitrate](filter-gravimetry.md#theory-10.12.2-p30), and the sum has faults of its own. Compare the seven cases.

<a id="theory-10.14.3-fig1"></a>
<img src="../../images/filter-chemistry/reconstruction.svg" width="510" alt="Seven stacked bars of the components, each with a yellow, dark-edged line at the weighed mass. Each component once: 392 divided by 392, 100%, of which 315 is detected and 77 is hatched as assigned. Weighed sulfate holds 35 µg of water: 392 divided by 427, 92%. Sulfate counted twice: 479 divided by 392, 122%. Weighed filter lost its nitrate: 392 divided by 300, 131%. Ions also from PTFE, both lost nitrate: 300 divided by 300, 100%. Two errors cancel, minus 30 and plus 29: 391 divided by 392, 100%. 40 µg of sea salt left out: 392 divided by 432, 91%." />

**Figure 10.14.3.1.** Three of these seven cases reach 100%, and only the first is right. The yellow line with dark edges is the weighed mass. Hatching marks assigned mass, in the first bar only. Cross-hatching marks a second count of sulfur, 87 µg as sulfate in the third bar and 29 µg as the element in the sixth. All values are calculated.

<a id="theory-10.14.3-p21"></a>
In the second bar, sulfate collected in humid air can still be a solution when the filter is weighed at 40% relative humidity. If all of it is, our 120 µg of salt [holds 35 µg of water](filter-gravimetry.md#theory-10.12.2-p5). Crystallized, it would hold none. No analysis reports water, so the sum is 92% and the detected 315 µg only 74% of this weighed mass. In the fourth bar nylon retained the nitrate and PTFE lost the ammonium nitrate before weighing. A deficit measured only after drying cannot establish that timing. The sum is 131% of the weighed mass with no analytical error. In the fifth, the ions came from a second PTFE filter, and both lost the nitrate. The match is perfect, and 92 µg has gone unnoticed. In the sixth, a multiplier of 1.4 removes 30.0 µg, and sulfur added as an element puts back 29.1 µg.

<a id="theory-10.14.3-p22"></a>
The last bar is a new case. Let 40 µg of sea salt, treated as sodium chloride, join the same deposit, which now has a dry mass of 432 µg. The sum is still 392 µg, or 91%, and the balance of the three ions is still 1.00. Raising $k$ to 2.33 would close the gap for the wrong reason. Add 15.7 µg of sodium and 24.3 µg of chloride to $m_{\mathrm{ions}}$, and the sum is 432 µg. Take sodium from the ions, because XRF sees it poorly.

<a id="theory-10.14.3-p23"></a>
Field data show water and nitrate loss at once. Over 168 IMPROVE sites, a regression suggests that water added 12% to the weighed ammonium sulfate, which would be 14 µg for our 120 µg, while sampling lost 25% of the ammonium nitrate [[5]](#chow-2015 "Chow et al. (2015) · Regression section, quoting Malm et al. (2011) · Mean coefficients for 1988–2008."). The two partly cancel.

### How uncertain is the sum?

<a id="theory-10.14.3-p24"></a>
Write $\sigma$ for a standard uncertainty, one standard deviation. A split error that raises OC lowers EC, so we take the total carbon and the split as the independent quantities. We hold EC fixed when total carbon is wrong, so that error falls on OC and is multiplied by $k$. We choose the errors in the table.

| Source of random error | Assumed | Effect on the sum (µg) |
| --- | --- | ---: |
| Sulfate | 5% of 87.2 µg | 4.4 |
| Nitrate | 5% of 71.3 µg | 3.6 |
| Ammonium | 5% of 53.5 µg | 2.7 |
| Total carbon | 5% of 90 µg, times $k$ = 1.8 | 8.1 |
| Split | 4 µg, times $k-1$ = 0.8 | 3.2 |
| Dust | 10% of 30 µg | 3.0 |
| Combined | Root of the sum of squares | 11.1 |

If the total carbon error scaled EC too, its term would be 7.5 instead of 8.1 µg.

<details class="theory-proof">
<summary>Show full derivation · Uncertainty of the sum</summary>

<a id="theory-10.14.3-p25"></a>
Write organic matter plus EC with the total carbon $m_{\mathrm{TC}}=m_{\mathrm{OC}}+m_{\mathrm{EC}}$ and the shift $s$. Hold the EC value $m_{\mathrm{EC}}$ fixed and treat $k$ as exact. An error in total carbon then falls on OC, and $s$ carries the split error, with standard uncertainty $\sigma_{\mathrm{split}}$. The result is $m_{\mathrm{moved}}$ of [Equation 10.14.3.1](#theory-10.14.3-eq1). The errors of the three ions are independent, so their squares add to $\sigma_{\mathrm{ions}}^2$.

<a id="theory-10.14.3-eq3" tabindex="-1"></a>
[Equation 10.14.3.3](#theory-10.14.3-eq3) · Independent variables first

$$
\begin{aligned}
m_{\mathrm{moved}} &= k\,(m_{\mathrm{TC}}-m_{\mathrm{EC}}+s)+(m_{\mathrm{EC}}-s)\\
&= k\,m_{\mathrm{TC}}-(k-1)\,(m_{\mathrm{EC}}-s),\\
\sigma_{\mathrm{sum}}^2 &= \sigma_{\mathrm{ions}}^2+k^2\sigma_{\mathrm{TC}}^2+(k-1)^2\sigma_{\mathrm{split}}^2+\sigma_{\mathrm{dust}}^2\\
&= (4.4^2+3.6^2+2.7^2)+8.1^2+3.2^2+3.0^2\approx 124 .
\end{aligned}
$$

<a id="theory-10.14.3-p26"></a>
The last line is in µg². Its square root is 11.1 µg. If one calibration error is shared by all three ions, their 4.4, 3.6 and 2.7 µg add directly and the total rises to 14.0 µg.

</details>

<a id="theory-10.14.3-p27"></a>
The random part is about 11 µg, or 2.8% of the sum. If the weighing is uncertain by 5 µg and all filters sampled the same volume, $\eta$ is uncertain by 3.1%.

<a id="theory-10.14.3-p28"></a>
The 5% on total carbon is our choice, and real scatter can be larger. Between the 17 laboratories, and without outlying results, the standard deviation was 12% with NIOSH870 and 15% with EUSAAR2, and within one it was 9% and 11% [[12]](#panteliadis-2015 "Panteliadis et al. (2015) · Abstract, pp. 779–780, and §3.3, p. 784 · Repeatability and reproducibility of total carbon."). With 12%, the carbon term is 19.4 µg, the combined error 20.9 µg, or 5.3% of the sum, and $\eta$ is uncertain by 5.5%.

<a id="theory-10.14.3-p29"></a>
The multiplier is a different kind of error. If $k$ is wrong by 0.2, the sum is wrong by 0.2 × 75 = 15 µg. That is about the size of the random error, but it keeps its sign on similar filters. Averaging 100 days would reduce the 2.8% to 0.3% if the random errors were independent from day to day. The 15 µg would stay.

### What breaks each conversion?

| Conversion | It fails if | What you would see |
| --- | --- | --- |
| Liquid to air concentration | Dilution is ignored, or particles escape | 3 × sulfur above sulfate, ion balance still 1 if all ions are equally low |
| Ammonium in the liquid to the air | Ammonia escapes from hot liquid or nylon | Ion balance below 1, sulfate unchanged |
| X-ray count to element mass | Coarse grains absorb their own X-rays | Aluminium and silicon low, iron nearly right |
| Sulfur to sulfate | Sulfur is organic or insoluble | 3 × sulfur above sulfate |
| Elements to dust | Local dust is not average sediment | An error that follows the dust |
| Laser split to OC and EC | Char and EC differ in how they absorb or burn | EC moves with the protocol, total carbon stays |
| OC to organic matter | The multiplier does not suit the source | A gap that follows OC |

### How do we build a sum without counting twice?

<a id="theory-10.14.3-p30"></a>
Work in this order.

1. Subtract the blank that each chemical analysis defines from the mass on its own filter, because filter material and vapour add ions and organic carbon.
2. Only then scale each mass to the air volume of the PTFE filter, because a blank does not grow with the volume. With 60 µg on a filter that sampled 20 m³ and a blank of 8 µg, 52 × 24/20 = 62.4 µg. If the size cuts differ, do not add the results, because the particles differ.
3. Compare 3 × sulfur with sulfate, and calculate the ion balance. If 3 × sulfur is higher, keep the ion value and report the gap. Do not add the extra sulfur before you know its form, because the form sets its mass.
4. Choose one source for each element. Take sulfate, nitrate, ammonium, chloride and sodium from the ions, and aluminium, silicon, calcium, iron and titanium from the dust sum. Leave the potassium and calcium ions out of the sum, but keep them in the ion balance.
5. Take potassium from XRF, and subtract 0.6 times the iron, because the dust sum already holds the soil part. On another filter, with 3.0 µg of potassium and 0.7 µg of iron, 3.0 − 0.6 × 0.7 = 2.58 µg goes into $m_{\mathrm{other}}$. The soil part, 0.42 µg, then counts as assigned although XRF detected it. Keep small negative results if you will average many days, because deleting them would raise the mean.
6. Apply the factors, and record each value and its source, because no analysis here can confirm it.
7. Add the components. Report the detected and assigned mass, the mass that any percentage refers to, the blanks and the carbon program.
8. Ask whether every filter could have lost nitrate or organic matter. No number in the sum reveals it. For nitrate, compare with [nylon behind a denuder](filter-gravimetry.md#theory-10.12.2-p21), above all on warm days.
9. Compare with the weighed mass last. First ask whether the gap exceeds the uncertainty, 3–6% for our filter. If it does, a sum below the weighed mass suggests water, a missing component, ions that were all collected poorly, or a factor that is too low. A sum above it suggests nitrate lost from the weighed filter only, vapour on the quartz, a double count, or a factor that is too high. Do not tune the multiplier to 100%, because it would absorb every other error.

### Check your understanding

1. A PILS draws 16.0 L min⁻¹ of air. The wash flow is 0.50 mL min⁻¹ with 2.00 µmol L⁻¹ of the standard, which returns at 1.60. The liquid holds 1.20 µmol L⁻¹ of nitrate (62.0 g mol⁻¹), and all particles are collected. What is the nitrate concentration in the air, with and without the dilution?
2. A filter holds 48 µg of OC and 12 µg of EC. Another protocol finds 18 µg of EC and the same total carbon. With a multiplier of 1.6, how do the EC and the sum of organic matter and EC change?
3. A filter gains 100 µg. Ion chromatography finds 30.0 µg of sulfate, all of it ammonium sulfate. The salt weighs 1.376 times its sulfate. XRF finds 10.0 µg of sulfur. Organic matter, EC and dust add up to 50 µg. A colleague adds the ammonium sulfate, 3 × sulfur and the 50 µg. What do they get, and what should they get?

<details>
<summary>Show the answers</summary>

1. The standard is diluted by 2.00/1.60 = 1.25. Then 1.20 × 62.0 × 0.50 × 1.25/16.0 = 2.91 µg m⁻³. Without the dilution you would report 2.33, which is 20% low.
2. EC rises by 6 µg, or 50%, so $s=-6$ µg. The sum of organic matter and EC changes by 0.6 × (−6) = −3.6 µg, from 88.8 to 85.2 µg, or 4.1% less.
3. Ammonium sulfate is 1.376 times its sulfate, or 41.3 µg. They get 41.3 + 30.0 + 50 = 121 µg. Counted once, the sum is 91 µg, or 91% of the weighed gain. The missing 9 µg could be water or an unmeasured component.

</details>

### So how much can the three analyses explain?

> On our calculated filter, ions, elements and carbon detect 315 of the 392 µg that arrived, or 80%. Factors assign the other 77 µg, so 100% is explained if the factors are right. The 80% belongs to this mixture, and a real study divides by the weighed mass. The sum equals that mass if the analyses are also accurate and complete, each component is counted once, and no filter gained or lost material. Errors can cancel too, so 100% does not show that these conditions hold.

<a id="theory-10.14.3-p31"></a>
A sum near 100%, like a [balanced elemental budget](../thermodynamics/elemental-budgets.md#theory-1.3.3-p11), is a useful check and a weak proof. Sulfate is the firmest part, because a second method checks its sulfur, though not its form. Total carbon barely depends on the protocol, but it scatters between laboratories, and adsorbed vapour can raise it. The split is soft as a value of EC but barely moves the sum. The organic multiplier and the dust factors are the softest, because their errors are shared by similar filters. The table counts only a random error for dust, but the two IMPROVE rules differ by 15%, or 4.5 µg here.

<a id="theory-10.14.3-p32"></a>
Could an instrument evaporate the particles as they arrive and measure the oxygen and hydrogen along with the carbon? [Aerosol mass spectrometry](aerosol-mass-spectrometry.md#theory-10.15-p1) takes up that question next.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="improve-351"></a>
[1] University of California, Davis (2021). *IMPROVE Standard Operating Procedure 351: Data Processing and Validation*. Version 5.1. [PDF](https://aqrc.ucdavis.edu/sites/g/files/dgvnsk1671/files/inline-files/IMPROVE%20SOP%20351_Data%20Processing%20and%20Validation_2021_final.pdf). Pp. 6, 24–25, 28–29 and 33–35, Eqs. 351-13, 351-31, 351-34 and 351-37. Return to [the filters](#theory-10.14.1-p1), [detection limits](#theory-10.14.2-p2), [the dust sum](#theory-10.14.2-p16), [soil potassium](#theory-10.14.2-p17), [the carbon blank](#theory-10.14.3-p14) or [the multiplier 1.8](#theory-10.14.3-p16).

<a id="improve-vi"></a>
[2] Jenny L. Hand and colleagues (2023). *Spatial and Seasonal Patterns and Temporal Variability of Haze and its Constituents in the United States: Report VI*. IMPROVE program. [Report page](https://vista.cira.colostate.edu/Improve/spatial-and-seasonal-patterns-and-temporal-variability-of-haze-and-its-constituents-in-the-united-states-report-vi-june-2023/). Chapter 2, pp. 2-2 to 2-4. Return to [assumed ammonium](#theory-10.14.1-p2) or [monthly multipliers](#theory-10.14.3-p16).

<a id="arm-pils"></a>
[3] Thomas B. Watson (2016). *Particle-into-Liquid Sampler (PILS) Instrument Handbook*. DOE/SC-ARM-TR-162. [PDF](https://www.osti.gov/servlets/purl/1251405). PDF pp. 11–13, 18 and 19. If you use the conversion printed on p. 11 with the units listed there, multiply by 1000 L m⁻³, which it leaves out. Return to [how it collects particles](#theory-10.14.1-p5), [the wash flow](#theory-10.14.1-p10) or [the uncertainty](#theory-10.14.1-p14).

<a id="borras-2023"></a>
[4] E. Borrás and colleagues (2023). *Sampling for Offline Analysis*. In J.-F. Doussin and colleagues (eds.), *A Practical Guide to Atmospheric Simulation Chambers*, Springer. [DOI 10.1007/978-3-031-22277-1_6](https://doi.org/10.1007/978-3-031-22277-1_6). §6.2.3, pp. 232–234. Return to [what a PILS misses](#theory-10.14.1-p14).

<a id="chow-2015"></a>
[5] Judith C. Chow and colleagues (2015). *Mass reconstruction methods for PM2.5: a review*. Air Quality, Atmosphere & Health 8, 243–263. [DOI 10.1007/s11869-015-0338-3](https://doi.org/10.1007/s11869-015-0338-3). It quotes X.-Y. Yu and colleagues (2005, 2006) and W. C. Malm and colleagues (2011), which we have not read. Return to [ammonium lost from nylon](#theory-10.14.1-p21), [double counting](#theory-10.14.2-p15), [the range of multipliers](#theory-10.14.3-p15) or [opposite effects](#theory-10.14.3-p23).

<a id="rti-xrf"></a>
[6] RTI International (2009). *Standard Operating Procedure for the X-Ray Fluorescence Analysis of Particulate Matter Deposits on Teflon Filters*. Revision 5. [PDF](https://gaftp.epa.gov/air/amtic/Archieve%20Routine%20CSN%20SOPs/pmxrfsop.pdf). §§1.0, 1.1, 4.3 and 4.4. Return to [how a line forms](#theory-10.14.2-p1), [the lightest element](#theory-10.14.2-p2) or [corrections for absorption](#theory-10.14.2-p12).

<a id="nist-xray"></a>
[7] J. H. Hubbell and S. M. Seltzer. *Tables of X-Ray Mass Attenuation Coefficients and Mass Energy-Absorption Coefficients*. National Institute of Standards and Technology. [Element tables](https://physics.nist.gov/PhysRefData/XrayMassCoef/tab3.html), read 25 December 2026. Return to [our calculation](#theory-10.14.2-p7).

<a id="improve-301"></a>
[8] University of California, Davis (2022). *IMPROVE Standard Operating Procedure 301: X-Ray Fluorescence Analysis of Aerosol Deposits on PTFE Filters*. Version 2.5. [PDF](https://improvevisibility.org/docs/Publications/SOPs/UCDavis_SOPs/IMPROVE_SOP_301_v2.5_XRF_Analysis_of_Aerosol_Deposits_on_PTFE_Filters_E5.pdf). §6, p. 10. Return to [absorption in grains](#theory-10.14.2-p12).

<a id="shakya-2015"></a>
[9] Kabindra M. Shakya and Richard E. Peltier (2015). *Non-sulfate sulfur in fine aerosols across the United States: Insight for organosulfate prevalence*. Atmospheric Environment 100, 159–166. [DOI 10.1016/j.atmosenv.2014.10.058](https://doi.org/10.1016/j.atmosenv.2014.10.058). Abstract, and first paragraph of the results. Return to [sulfur against sulfate](#theory-10.14.2-p14).

<a id="dri-improve"></a>
[10] Desert Research Institute (2017). *DRI Model 2015 Multiwavelength Carbon Analysis (TOR/TOT) of Aerosol Filter Samples: Method IMPROVE_A for CSN*. SOP 2-231r0, revision 1. [PDF](https://www.epa.gov/sites/default/files/2018-10/documents/csn_improvea_model2015_2-231r0_053118_508comp-dri.pdf). Pp. 6 and 10–11. Return to [the temperature steps](#theory-10.14.3-p2) or [the split](#theory-10.14.3-p4).

<a id="cavalli-2010"></a>
[11] F. Cavalli, M. Viana, K. E. Yttri, J. Genberg and J.-P. Putaud (2010). *Toward a standardised thermal-optical protocol for measuring atmospheric organic and elemental carbon: the EUSAAR protocol*. Atmospheric Measurement Techniques 3, 79–89. [DOI 10.5194/amt-3-79-2010](https://doi.org/10.5194/amt-3-79-2010). Pp. 79, 81 and 84. Return to [what the split assumes](#theory-10.14.3-p5), [the range between protocols](#theory-10.14.3-p6) or [why protocols differ](#theory-10.14.3-p7).

<a id="panteliadis-2015"></a>
[12] P. Panteliadis and colleagues (2015). *ECOC comparison exercise with identical thermal protocols after temperature offset correction: instrument diagnostics by in-depth evaluation of operational parameters*. Atmospheric Measurement Techniques 8, 779–792. [DOI 10.5194/amt-8-779-2015](https://doi.org/10.5194/amt-8-779-2015). Pp. 779–780 and 782–785. Return to [two protocols](#theory-10.14.3-p6), [the missing reference](#theory-10.14.3-p7) or [scatter between laboratories](#theory-10.14.3-p28).

<a id="chow-2010"></a>
[13] J. C. Chow and colleagues (2010). *Quantification of PM2.5 organic carbon sampling artifacts in US networks*. Atmospheric Chemistry and Physics 10, 5223–5239. [DOI 10.5194/acp-10-5223-2010](https://doi.org/10.5194/acp-10-5223-2010). Table 3, p. 5229. Return to [backup filters](#theory-10.14.3-p14).

<a id="simon-2011"></a>
[14] H. Simon and colleagues (2011). *Determining the spatial and seasonal variability in OM/OC ratios across the US using multiple regression*. Atmospheric Chemistry and Physics 11, 2933–2949. [DOI 10.5194/acp-11-2933-2011](https://doi.org/10.5194/acp-11-2933-2011). Abstract and p. 2933. Return to [the multiplier](#theory-10.14.3-p15).
