---
theorySection: true
theorySymbols:
  i: bin-index@theory-19.4.1-p1
  N: number-concentration@theory-19.4.1-p1
  q: size-coordinate@theory-19.4.1-p2
  w: local-class-supply@theory-19.4.1-p4
  K: local-ambient-response@theory-19.4.1-p4
  A: local-weighted-concentration@theory-19.4.1-p4
  f: local-ambient-share@theory-19.4.1-p4
  I: local-inhalable-target@theory-19.4.1-p5
  T: local-thoracic-target@theory-19.4.1-p5
  R: local-respirable-target@theory-19.4.1-p5
  S: local-conditional-tail@theory-19.4.1-p6
  m: local-tail-median@theory-19.4.1-p6
  Φ: local-normal-cdf@theory-19.4.1-p6
  c: local-coarse-share@theory-19.4.1-p8
  J: local-modeled-entry@theory-19.4.2-p3
  H: local-head-deposition@theory-19.4.2-p3
  B: local-tracheobronchial-deposition@theory-19.4.2-p3
  G: local-alveolar-deposition@theory-19.4.2-p3
  D: local-total-deposition@theory-19.4.2-p3
  u: natural-log-size@theory-19.4.2-p6
  L: local-logistic-factor@theory-19.4.2-p6
  z: local-logistic-argument@theory-19.4.2-p6
  E: local-exponential-factor@theory-19.4.2-p6
  a: local-shape-coefficient@theory-19.4.2-p6
  b: local-log-center@theory-19.4.2-p6
description: Remove one particle in a thousand and predict how much mass an ideal sampler selects. Compare the result with physical deposition from the same room air.
---

# 19.4 Inhalable fractions and physical deposition

<a id="theory-19.4"></a>
<a id="theory-19.4-fig1"></a>
![Tweezers lift a 10 µm sphere from a schematic cloud. At fixed air volume, this one particle in a thousand accounts for 98.78% of the original airborne particle mass.](../../images/inhalable-fractions-physical-deposition/toc.svg)

<a id="theory-19.4-p1"></a>
In a cubic centimetre of our model room air, one particle in a thousand carries 98.78% of the airborne particle mass. Remove that whole size class, the 10 µm spheres. A larger share of the remaining mass now meets the inhalable sampling convention. **Would an ideal sampler collect more mass from the same volume of room air?**

<a id="theory-19.4-p2"></a>
It would collect much less. In our calculation the inhalable share rises from 77.69% to 97.68%, yet each cubic metre yields just 6.306 µg instead of 411.78 µg. The tweezers took almost all the mass. Before removal, how much of the original 530.05 µg in one cubic metre would deposit in the airways?

## Knowledge graph

<a id="theory-19.4-fig2"></a>
<img src="../../images/inhalable-fractions-physical-deposition/graph.svg" width="440" alt="Before removal, the 10 µm spheres supply 0.1% of the count and 98.78% of the mass. Of 530.05 µg per cubic metre of room air, the inhalable target selects 411.78 µg. A separate model predicts 445.20 µg entering through the nose or mouth and 440.06 µg depositing in the airways. Both dark fills end at the same point. The shorter lower outline changes the reference from room mass to entering mass, so the same deposit accounts for 83.02% and 98.85%, respectively. By count, 23.90% of room particles deposit.">

<a id="theory-19.4-p3"></a>
Put the 10 µm spheres back. On the left, a sampling convention tells us how much an ideal instrument should collect. On the right, a model estimates how much enters through the nose or mouth and how much deposits. Both calculations start with the room air. If we fed the sampler catch into the model, we would have already removed some of the particles we want to follow.

<a id="theory-19.4-p4"></a>
At every size in this room, the model predicts that no more material deposits than enters. Together the deposits amount to 440.06 µg per cubic metre drawn from the room. Look at the two bars at the bottom, drawn on a larger scale. The dark fills end at exactly the same point. Only the outline gets shorter, from the whole room supply to the amount that enters. The same deposit therefore fills more of the second bar. Both bars depend heavily on the 10 µm spheres. How can so few particles carry so much mass?

<a id="theory-19.4.1"></a>
## 19.4.1 Occupational sampling conventions

<a id="theory-19.4.1-p1"></a>
Take a snapshot of the room, using the [dry counts per air volume of §19.1](entry-air-exchange.md#theory-19.1.1-p1). Here **ambient** means the surrounding room air. For each size class $i$, let $N_i$ be its mean number of particles per cm³. We chose four exact sizes, so each count covers its whole class without an interval width to multiply by. The [coating example in §19.2 shows how mass can change at fixed total count](indoor-chemistry-surface-reservoirs.md#theory-19.2.2-p4).

<a id="theory-19.4.1-p2"></a>
To convert these counts to mass, first find the mass of one sphere at each size. Our particles are inert, nonvolatile compact spheres of density 1,000 kg/m³. They keep their size. Write $q$ for physical diameter divided by 1 µm. Each sphere is its own [settling reference in §3.4](../properties/equivalent-diameters.md#theory-3.4.2-p1), so its aerodynamic diameter is also $q$ µm. Each cubic micrometre of material weighs one picogram, giving a mass of $\pi q^3/6$ pg per sphere. Multiplying by the count gives the units in the table because one pg/cm³ equals one µg/m³.

| Diameter (µm) | Count per cm³ | Mass (µg/m³) |
| ---: | ---: | ---: |
| 0.1 | 900 | 0.471 |
| 0.3 | 90 | 1.272 |
| 1 | 9 | 4.712 |
| 10 | 1 | 523.599 |

<a id="theory-19.4.1-p19"></a>
*Table note.* We sum before rounding. For the three smaller classes, the displayed masses add to 6.455 µg/m³. The unrounded values give 6.456 µg/m³ to three decimal places. The full sum of 530.0547485… µg/m³ rounds to 530.05 in the graph and 530.055 in the code below.

<a id="theory-19.4.1-p3"></a>
Imagine making the big sphere from little ones of the same material. It takes a hundred 0.1 µm diameters to span it and a million small spheres to supply its mass. The 10 µm class alone accounts for 0.1% of the count and 98.78% of the mass. Remove that class and keep the smaller ones unchanged. That leaves 999 particles per cm³ and just 6.456 µg/m³.

<a id="theory-19.4.1-p4"></a>
Are we counting particles or weighing them? For each class, choose the weight $w_i$ accordingly. Use $N_i$ in cm⁻³ for number. For mass, multiply the count by physical volume and material density. For our unit-density spheres this gives $N_i\pi q_i^3/6$ in µg/m³. Cubing an aerodynamic diameter alone gives no general measure of particle volume. Let $K_i$ be the fraction selected at that size. Add the selected contributions to get a concentration $A(K)$. Setting every response to one gives the ambient concentration $A(1)$. For a positive supply, the dimensionless share $f(K)$ follows by division.

<a id="theory-19.4.1-eq1"></a>
[Equation 19.4.1.1](#theory-19.4.1-eq1) · Selected concentration and ambient share

$$
\begin{aligned}
A(K)&=\sum_i w_i K_i,\\
f(K)&=\frac{A(K)}{A(1)}.
\end{aligned}
$$

### Which particles pass each boundary?

<a id="theory-19.4.1-p5"></a>
ISO 7708:1995 expresses its sampling conventions as **mass fractions**. We use the historical targets for healthy adults, averaged over wind directions for speeds below 4 m/s and sizes up to 100 µm [[1]](#occupational "ISO (1995) · §§1, 2.3, 2.7, 2.11, 4–6 and 7.2 · Mass basis, penetration targets, wind limits and lognormal parameters."). **Inhalable** $I$ represents entry through the nose or mouth. **Thoracic** $T$ represents passage beyond the larynx. **Respirable** $R$ represents penetration to the unciliated airways. One particle can pass all three boundaries and still leave on the outward breath.

<a id="theory-19.4.1-p20"></a>
Which diameter goes into the curves? Start with aerodynamic diameter. Below 0.5 µm aerodynamic diameter, ISO recommends using diffusion diameter, the diameter of a sphere that diffuses equally fast under the same conditions [[1]](#occupational "ISO (1995) · §2.2, Note 1 · Size criterion and diffusion diameter."). Our 0.1 and 0.3 µm spheres are their own diffusion references too. We can use the same $q$ throughout.

<a id="theory-19.4.1-p6"></a>
Start with the inhalable fraction. Of that fraction, the share passing a deeper boundary decreases smoothly with size. Call this share $S_m$. The curve has geometric standard deviation 1.5. Like $q$, its median $m$ is a diameter divided by 1 µm. The standard normal cumulative distribution $\Phi$ gives the area below its argument. Take the area above it for the decreasing response. Use natural logarithms and the ISO medians directly [[1]](#occupational "ISO (1995) · §§6 and 7.2 · Medians and geometric standard deviation for the two conditional curves."). Here $R$ corresponds to [$F$ in §3.4](../properties/equivalent-diameters.md#theory-3.4.3-eq2), which uses Hinds’s rounded logarithmic coefficients [[2]](#hinds "Hinds (1999) · pp. 246, 250–251, 254, Eqs. 11.7, 11.10–11 and 11.15–16 · Ambient targets and rounded arguments.").

<a id="theory-19.4.1-eq2"></a>
[Equation 19.4.1.2](#theory-19.4.1-eq2) · Three targets on the same ambient basis

$$
\begin{aligned}
I&=\frac{1+\exp(-0.06q)}{2},\\
S_m&=1-\Phi\left(\frac{\ln(q/m)}{\ln 1.5}\right),\\
T&=I S_{11.64},\\
R&=I S_{4.25}.
\end{aligned}
$$

<a id="theory-19.4.1-p7"></a>
At its median each tail passes half the inhalable supply. The complete targets reach half the ambient supply earlier, near 10 and 4 µm respectively. At 10 µm, $I=0.77441$, $T=0.50026$ and $R=0.01349$ to five places. Even this largest class contributes about 7.06 µg/m³ to the respirable target. A sharp cutoff at 4 µm would miss that contribution. Multiplying $R$ by $T$ would count selection twice. Adding the three targets would count some particles several times.

<a id="theory-19.4.1-p8"></a>
The inhalable target selects 77.44% of the mass in the big spheres and 97.68% of the mass in the smaller ones. Removing the 10 µm spheres raises the average. How far it rises depends on their share $c$ of the original supply. By mass they carry 98.78% of the weight. By number they carry only one part in a thousand, so the inhalable count share barely shifts, from 99.602% to 99.624%. Try removing the 0.1 µm class instead. Its response exceeds the average, so taking it away lowers both the inhalable share and the selected mass.

<details class="theory-proof">
<summary>Show full derivation · Separate the mass removed from the change in share</summary>

<a id="theory-19.4.1-p9"></a>
Return to removing the 10 µm spheres. Split the sum in [Equation 19.4.1.1](#theory-19.4.1-eq1) into the remaining classes and the 10 µm class. In [Equation 19.4.1.3](#theory-19.4.1-eq3) their supplies are $1-c$ and $c$ times the full supply. Multiply each by its own selected share, then divide through by the full supply. Use “full” for all four classes and “left” for the three remaining classes. Write $K_{10}$ for the response at 10 µm.

<a id="theory-19.4.1-eq3" tabindex="-1"></a>
[Equation 19.4.1.3](#theory-19.4.1-eq3) · The original share as a weighted mean

$$
f_{\text{full}}=(1-c)f_{\text{left}}+cK_{10}.
$$

<a id="theory-19.4.1-p10"></a>
Subtract this mean from the remaining share. For the concentration, subtract the two original sums directly.

<a id="theory-19.4.1-eq4" tabindex="-1"></a>
[Equation 19.4.1.4](#theory-19.4.1-eq4) · Changes at fixed air volume

$$
\begin{aligned}
f_{\text{left}}-f_{\text{full}}&=c(f_{\text{left}}-K_{10}),\\
A_{\text{left}}(K)-A_{\text{full}}(K)&=-w_{10}K_{10}.
\end{aligned}
$$

<a id="theory-19.4.1-p11"></a>
For mass, the common factor $\pi/6$ cancels in $c$. The four products $N_i q_i^3$ are 0.9, 2.43, 9 and 1,000, so $c=1000/1012.33$. The inhalable share gains about 19.99 percentage points while the selected concentration loses $523.599\times0.77441\approx405.48$ µg/m³. For number, $c=1/1000$. If all sizes had equal response, either share would stay fixed even as the concentration fell.

</details>

<a id="theory-19.4.1-p12"></a>
Put all four classes back together and compare the three targets. Small spheres are so numerous that even the respirable target selects nearly every particle. Yet it selects only about one fortieth of the mass. The mass column gives the ISO targets. The count column illustrates another use ISO allows [[1]](#occupational "ISO (1995) · §1 · Mass fractions and use for particle number."). We applied the same size responses to particle counts. A filter weight alone cannot recover those counts.

| Target | Illustrative share of ambient count | ISO share of ambient mass |
| --- | ---: | ---: |
| Inhalable | 99.602% | 77.69% |
| Thoracic | 99.574% | 50.61% |
| Respirable | 99.526% | 2.522% |

<a id="theory-19.4.1-p13"></a>
Now remove the 10 µm class. Follow the respirable bars from the upper panel to the lower one. Which way did the amount in one cubic metre move?

<a id="theory-19.4.1-fig1"></a>
<img src="../../images/inhalable-fractions-physical-deposition/charts.svg" width="350" alt="Removing the 10 µm class at fixed air volume raises each target’s share of airborne mass while reducing the selected mass per cubic metre. Inhalable rises from 77.69% to 97.68% as concentration falls from 411.78 to 6.306 µg/m³. Thoracic rises from 50.61% to 97.68% as concentration falls from 268.24 to 6.306 µg/m³. Respirable rises from 2.522% to 97.66% as concentration falls from 13.37 to 6.305 µg/m³.">

**Figure 19.4.1.1.** Compare the full spectrum (solid) with the remaining classes (striped). Each upper bar shows selected mass divided by all the mass in that version of the room. The lower bars compare ideal selected mass per equal air volume. Even the respirable mass falls by more than half. Both scales start at zero. Inhalable and thoracic results agree only to the displayed precision after removal.

<a id="theory-19.4.1-p14"></a>
Try the inhalable calculation with Python’s standard library. Each pair gives diameter in µm and count per cm³. The last pair is the only one removed. Keep the unrounded masses until printing.

```python
from math import exp, pi

spectrum = [(0.1, 900), (0.3, 90), (1, 9), (10, 1)]
for classes in (spectrum, spectrum[:-1]):
    ambient_mass = inhalable_mass = 0.0
    for diameter, count in classes:
        mass = count * pi * diameter**3 / 6
        ambient_mass += mass
        inhalable_mass += mass * (1 + exp(-0.06 * diameter)) / 2
    share = inhalable_mass / ambient_mass
    print(f"{ambient_mass:.3f} {inhalable_mass:.3f} {share:.2%}")
```

<a id="theory-19.4.1-p15"></a>
The first two columns give ambient and inhalable mass in µg/m³. The last gives the inhalable share.

```text
530.055 411.784 77.69%
6.456 6.306 97.68%
```

<a id="theory-19.4.1-p16"></a>
Double every remaining count. Both mass columns double and their ratio stays fixed. Even a perfectly known share cannot tell us how much mass a sampler will collect without the ambient concentration and sampled volume.

### What would a real inlet collect?

<a id="theory-19.4.1-p17"></a>
In a wind tunnel, Sleeth and Vincent compared samplers with a rotating breathing mannequin using graded alumina dust. At 0.10 m/s they plotted sampler efficiency against mannequin aspiration across particle sizes. A line fitted through zero had a slope of 1.52 for the IOM sampler and 0.35 for a closed-face cassette [[3]](#tunnel "Sleeth & Vincent (2012) · Methods, pp. 208–211, Tables 1–2, pp. 210 and 213, Figs. 3 and 9, pp. 212 and 216, and discussion, p. 217 · Measured sampler and mannequin responses."). A sampler can collect more per unit volume than the mannequin draws in. That explains how a slope can exceed one. Neither slope gives a correction for a particular size.

<a id="theory-19.4.1-p18"></a>
In parallel sampling at 17 cement plants, the median measured inhalable-to-thoracic ratio was 5.9 [[4]](#field "Notø et al. (2016) · Abstract, Methods and Results · Parallel field sampling and denominator."). The reference was another sampler, so 5.9 tells us nothing on its own about the share of room mass collected. Outdoor PM₁₀ and PM₂.₅ inlets have their own size responses [[2]](#hinds "Hinds (1999) · p. 255, Eqs. 11.19–20 · Historical outdoor PM inlet curves.").

<a id="theory-19.4.1-p21"></a>
Back in our room, suppose the downstream count falls at 10 µm. Did the spheres disappear from the air or settle in the line? Compare independent counts at the inlet and downstream over the same interval and on the same [air-volume basis](../measurements/inlet-sampling.md#theory-10.1.3-eq2). If the inlet count holds steady, check flow, wind and orientation at the intake. Then trace losses through [aspiration, line transmission and collection](../measurements/inlet-sampling.md#theory-10.1.1-eq1) and check how much material you recover.

<a id="theory-19.4.1-p22"></a>
Even a perfect count at the inlet leaves a question open. Of the spheres that enter the nose or mouth, how many land on an airway surface?

<a id="theory-19.4.2"></a>
## 19.4.2 Regional deposition as a size weighting

<a id="theory-19.4.2-p1"></a>
Return to the original four classes. Picture a bend in an airway. A large sphere can keep going straight as the air turns and strike the wall. Given enough time, gravity can also carry it to a surface. Very small spheres wander across streamlines by diffusion. Near 0.3 µm these mechanisms are comparatively weak. The total deposition estimate for our 0.3 µm class is about 13%, compared with 25% at 0.1 µm and 42% at 1 µm [[2]](#hinds "Hinds (1999) · pp. 237–240, 244–245, Fig. 11.2 and Eq. 11.5 · Mechanisms, minimum and total fit.").

<a id="theory-19.4.2-p2"></a>
Hinds fitted curves to average results from the International Commission on Radiological Protection model. He used one size of standard-density spheres at a time under standard conditions. The averages include adult men and women sitting, exercising lightly and exercising heavily. The fits agree with model deposition fractions to within 0.03 over 0.001–100 µm. That comparison gives no experimental error bound. We cannot use these averages to predict the effect of switching from nasal to oral breathing. Figure 11.3 shows a separate case of nasal breathing during light exercise [[2]](#hinds "Hinds (1999) · pp. 241, 243–245, Fig. 11.3, Table 11.3 and Eqs. 11.1–5 · Averaging, range and separate nasal example.").

<a id="theory-19.4.2-p19"></a>
Does the same size still work? Hinds uses physical or volume-equivalent diameter below 0.5 µm and aerodynamic diameter above it [[2]](#hinds "Hinds (1999) · p. 245, text after Eq. 11.5 · Diameter choices for deposition."). At 0.3 µm the ISO calculation uses diffusion diameter and the deposition calculation uses physical diameter. Both give $q=0.3$ for our spheres. For a particle of another shape, check those diameters separately before reusing the calculation.

<a id="theory-19.4.2-p3"></a>
Let $J$ be modeled entry through the nose or mouth. Use separate estimates for deposition in the head airways $H$, the trachea and branching bronchi $B$, and [the alveolar region $G$ as in §3.4](../properties/equivalent-diameters.md#theory-3.4.3-eq3). Use $D$ for the independent total fit. Each gives a fraction of the original ambient class. A particle caught in the head on the way in cannot reach a deeper region. The regional fits already account for entry and prior losses. Apply each directly to the room spectrum.

<a id="theory-19.4.2-p4"></a>
**Check every size present before interpreting a fraction among entrants.** At each occupied size $i$, the total fit must satisfy $0\le D_i\le J_i$. A particle must enter before it can deposit. Our four classes pass, with the closest call at 10 µm, where $D=0.83614$ and $J=0.83795$ [[2]](#hinds "Hinds (1999) · pp. 244–245, Eqs. 11.2 and 11.5 · Entry and total fits evaluated at the four room sizes."). For the whole spectrum, compare the same deposited concentration with either the room supply or the entering supply. Both denominators are positive here.

<a id="theory-19.4.2-eq1"></a>
[Equation 19.4.2.1](#theory-19.4.2-eq1) · One numerator and two populations

$$
\begin{aligned}
\frac{A(D)}{A(1)}&\approx\frac{440.06\ \text{µg/m³}}{530.05\ \text{µg/m³}}\approx83.02\%,\\
\frac{A(D)}{A(J)}&\approx\frac{440.06\ \text{µg/m³}}{445.20\ \text{µg/m³}}\approx98.85\%.
\end{aligned}
$$

<a id="theory-19.4.2-p5"></a>
Could the mixture pass while one size fails? Replace the single 10 µm sphere per cm³ with one 20 µm sphere per cm³. Keep all smaller counts fixed. The ratio of total deposition to entry by mass looks plausible at $2582.115/2583.471\approx99.95\%$, with both concentrations in µg/m³. Yet at 20 µm alone, $D=0.615895$ exceeds $J=0.615217$ [[2]](#hinds "Hinds (1999) · pp. 244–245, Eqs. 11.2 and 11.5 · Substitution of 20 µm into the two fits."). The ratio is 100.11%. The smaller spheres leave enough undeposited mass to hide the excess. Keep the raw estimates, flag the failed class and withhold a physical interpretation of the mixture ratio. Clipping the result would conceal the error.

<a id="theory-19.4.2-p20"></a>
Restore the original four classes. This time every class passes, yet dividing the deposited concentration of 440.06 µg/m³ by the ideal sampler catch of 411.78 µg/m³ gives about 107%. What went wrong? At 10 µm, where almost all the mass sits, the sampler selects 77.441% while the model admits 83.795%. The sampler catch is too small to stand in for the entering mass. Use the model’s own 445.20 µg/m³ to recover 98.85%.

<a id="theory-19.4.2-p21"></a>
We can reach that same answer one size at a time. Weight each class’s share deposited among entrants by the mass entering in that class. The entry factor cancels within each contribution to deposited mass. It stays in the denominator because we still need to know how much entered.

<details class="theory-proof">
<summary>Show full derivation · From single-size fits to the share among entrants</summary>

<a id="theory-19.4.2-p6"></a>
For a single size, take $u=\ln q$. To read the fitted terms in small pieces, write $L$ for a decreasing logistic function of argument $z$ and $E$ for an exponential with shape coefficient $a$ and log-size centre $b$. These are dimensionless. The coefficients below come from the printed fits [[2]](#hinds "Hinds (1999) · p. 244, Eqs. 11.1–3 and p. 245, Eqs. 11.4–5 and intervening text · Coefficients and embedded entry.").

<a id="theory-19.4.2-eq2" tabindex="-1"></a>
[Equation 19.4.2.2](#theory-19.4.2-eq2) · Two repeated terms

$$
\begin{aligned}
L(z)&=\frac{1}{1+\exp z},\\
E(a,b)&=\exp[-a(u-b)^2].
\end{aligned}
$$

<a id="theory-19.4.2-p7"></a>
The entry fit gives $J$. Add the two head terms to find the share captured among entrants. Multiply that sum by $J$ for the share of the ambient supply.

<a id="theory-19.4.2-eq3" tabindex="-1"></a>
[Equation 19.4.2.3](#theory-19.4.2-eq3) · Entry and head deposition

$$
\begin{aligned}
J&=\frac12+\frac{0.5}{1+0.00076q^{2.8}},\\
H/J&=L(6.84+1.183u)\\
&\quad+L(0.924-1.885u).
\end{aligned}
$$

<a id="theory-19.4.2-p8"></a>
For the deeper regions the fitted data already included entry. The total fit in [Equation 19.4.2.4](#theory-19.4.2-eq4) uses $J$ explicitly. Multiply its bracket once by $J$ to recover the ambient response.

<a id="theory-19.4.2-eq4" tabindex="-1"></a>
[Equation 19.4.2.4](#theory-19.4.2-eq4) · Regional and total fits

$$
\begin{aligned}
B&=\frac{0.00352}{q}\big[ E(0.234,-3.40)\\
&\quad+63.9 E(0.819,1.61)\big],\\
G&=\frac{0.0155}{q}\big[ E(0.416,-2.84)\\
&\quad+19.11 E(0.482,1.362)\big],\\
D&=J\big[0.0587+0.911 L(4.77+1.485u)\\
&\quad+0.943 L(0.508-2.58u)\big].
\end{aligned}
$$

<a id="theory-19.4.2-p9"></a>
At 10 µm, $u=\ln 10$ gives $H/J=0.96828$. Multiplying by $J$ gives $H=0.81137$. To average deposition among entrants, choose the weights to match the question. For a fraction by number, weight each class by the number that enters. For a fraction by mass, weight it by the mass that enters. With the bound satisfied, a class with zero entry contributes nothing to either sum. If nothing enters, the fraction among entrants is undefined. For each class with $J_i>0$, multiply its entering supply $w_iJ_i$ by its deposition fraction among entrants $D_i/J_i$. Sum over these classes as in [Equation 19.4.2.5](#theory-19.4.2-eq5).

<a id="theory-19.4.2-eq5" tabindex="-1"></a>
[Equation 19.4.2.5](#theory-19.4.2-eq5) · Entry cancels in each numerator term

$$
\frac{\sum_i w_iJ_i(D_i/J_i)}{\sum_i w_iJ_i}
=\frac{\sum_i w_iD_i}{\sum_i w_iJ_i}.
$$

<a id="theory-19.4.2-p10"></a>
The right side gives the second ratio in [Equation 19.4.2.1](#theory-19.4.2-eq1). The 10 µm class alone contributes $523.599\times0.83614\approx437.80$ µg per cubic metre to the numerator. The remaining classes contribute 2.260 µg per cubic metre. Multiplying by entry again would reduce both contributions a second time.

</details>

### Can we add the regions?

<a id="theory-19.4.2-p11"></a>
The original four sizes pass the check on total deposition against entry. Do the three regions agree with that total? Read down each column. For the full spectrum, the alveolar region accounts for the largest estimated number deposited, while the head airways account for the most mass. Every percentage below uses the ambient supply in its own column. The final row comes from the separate total fit.

| Model estimate | By number | By mass |
| --- | ---: | ---: |
| Entry | 99.98% | 83.99% |
| Head airways | 2.64% | 80.41% |
| Tracheobronchial | 2.46% | 1.53% |
| Alveolar | 13.42% | 2.04% |
| Total deposition | 23.90% | 83.02% |

<a id="theory-19.4.2-p12"></a>
Physical deposits in disjoint regions should add to the total. **The fitted curves fail that check.** At 10 µm the regional estimates sum to $0.811368+0.015186+0.019337\approx0.84589$ to five decimal places. That exceeds even the entry estimate of 0.83795. The total fit gives 0.83614. At 0.1 µm the discrepancy reverses, with an ambient regional sum of 0.18978 against a total of 0.24764 [[2]](#hinds "Hinds (1999) · pp. 244–245, Eqs. 11.1–5 · Compare the stated physical sum with separate numerical fits.").

<a id="theory-19.4.2-p13"></a>
The separate approximations do not enforce a common mass balance. Their signed differences matter most at the sizes carrying the most weight. Subtract the total from the regional sum across the room spectrum and the difference is about −5.38 percentage points by number and +0.96 points by mass. This residual measures disagreement between fits. It cannot tell us how much material escaped. Keep the estimates separate. Clipping or rescaling them would hide the failed check.

<a id="theory-19.4.2-p14"></a>
Remove the 10 µm spheres again. Total deposition by ambient count barely moves, from 23.90% to 23.84%. By mass the big spheres had pulled the average up. Their deposition estimate was 83.61%, well above that of the smaller spheres. So while the inhalable share rose in [Figure 19.4.1.1](#theory-19.4.1-fig1), deposition fell from 83.02% to 35.01% of room mass. That leaves 2.260 µg deposited per cubic metre drawn.

<a id="theory-19.4.2-p22"></a>
Would dividing by the inhalable catch work this time? It gives a plausible 35.84%. But the ideal sampler selects 6.306 µg/m³, while 6.454 µg/m³ enters through the nose or mouth. Of that entering mass, **35.02%** deposits.

### What changes if the flow changes?

<a id="theory-19.4.2-p15"></a>
In a separate simulation, follow 10 µm spheres at two flow rates. Inthavong and colleagues tracked unit-density spheres released from a dome in front of one modeled nose. In the original geometry, the left and right nasal deposits together accounted for about 19% of released spheres at 5 L/min and 51% at 15 L/min [[5]](#nasal "Inthavong et al. (2021) · Manuscript pp. 6–9, Figs. 6a and 7a,c · Reference geometry, steady flows and released-sphere denominator."). The two sides share a denominator, so add their plotted shares, about 8% and 11% at the lower flow, 26% and 25% at the higher. These are visual estimates within about two percentage points for each sum.

<a id="theory-19.4.2-p16"></a>
The simulation counts even spheres that miss the nostrils in its starting population. It follows steady inspiration and covers only nasal surfaces. Hinds’s 81% head estimate at this size uses a broader region and an ambient air volume. The flow comparison shows why a single sampling target cannot determine deposition. It cannot validate the head fit. The wind tunnel measured aspiration and sampler performance, while this calculation predicted trajectories. We still lack a single field comparison linking the samplers, size spectrum, airflow and deposition for this example.

<a id="theory-19.4.2-p17"></a>
> Losing one particle in a thousand raised the inhalable share while leaving far less mass to collect. Keep the room spectrum, choose whether to count or weigh, and name the population under each fraction.

<a id="theory-19.4.2-p18"></a>
Suppose the 10 µm spheres reappear an hour later in the next room. Did someone disturb dust there, or did a return duct deliver it? A sampler reading alone cannot locate the source. Use the [supply minus pickup in §19.3](recirculation-connected-rooms.md#theory-19.3.1-p6) to estimate delivery, then [include losses during the rise](recirculation-connected-rooms.md#theory-19.3.2-p15). Compare time-matched size spectra in both rooms and on either side of the filter. Given the measured airflow through and around the filter, could the duct have delivered enough large spheres by the time the second room peaked?

A size limit also matters outdoors. In [two samples of engine exhaust](../transportation/exhaust-particles.md#theory-20.1-p1), what could bring more particles into a counter’s range?

[Part IV opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="occupational"></a>
[1] International Organization for Standardization (1995). [ISO 7708:1995, Air quality — Particle size fraction definitions for health-related sampling](https://www.iso.org/standard/14534.html), first edition. [§1, §2.2 Note 1, §§2.3 and 2.7, PDF p. 5](https://cdn.standards.iteh.ai/samples/14534/551f572b6b814607871302e3ff51a54c/ISO-7708-1995.pdf#page=5) and [§2.11, PDF p. 6](https://cdn.standards.iteh.ai/samples/14534/551f572b6b814607871302e3ff51a54c/ISO-7708-1995.pdf#page=6). In the CDC scan, see [§4, assumptions](https://ftp.cdc.gov/pub/Documents/OEL/02.%20Kuempel/References/ISO_1995-Report%20No%207708.pdf#page=7), [§5, Eq. 1](https://ftp.cdc.gov/pub/Documents/OEL/02.%20Kuempel/References/ISO_1995-Report%20No%207708.pdf#page=8), [§6, thoracic convention](https://ftp.cdc.gov/pub/Documents/OEL/02.%20Kuempel/References/ISO_1995-Report%20No%207708.pdf#page=9) and [§7.2, adult respirable convention](https://ftp.cdc.gov/pub/Documents/OEL/02.%20Kuempel/References/ISO_1995-Report%20No%207708.pdf#page=10).
[Return to the three boundaries](#theory-19.4.1-p5), [diffusion diameter](#theory-19.4.1-p20), [tail parameters](#theory-19.4.1-p6) and [count weighting](#theory-19.4.1-p12).

<a id="hinds"></a>
[2] William C. Hinds (1999). *Aerosol Technology: Properties, Behavior, and Measurement of Airborne Particles*, 2nd ed., Wiley. [Chapter 11](https://ftp.cdc.gov/pub/Documents/OEL/02.%20Kuempel/References/Hinds_1999-Aerosol%20technology.pdf#page=13), pp. 237–246, 250–252 and 254–255, Figs. 11.2–3 and 11.8, Tables 11.3 and 11.5, Eqs. 11.1–7, 11.10–11, 11.15–16 and 11.19–20.
[Return to the conventions](#theory-19.4.1-p6), [outdoor inlets](#theory-19.4.1-p18), [mechanisms](#theory-19.4.2-p1), [fit conditions](#theory-19.4.2-p2), [diameter choices](#theory-19.4.2-p19), [entry check](#theory-19.4.2-p4), [20 µm substitution](#theory-19.4.2-p5), [coefficients](#theory-19.4.2-p6) and [regional sum](#theory-19.4.2-p12).

<a id="tunnel"></a>
[3] Darrah K. Sleeth and James H. Vincent (2012). [Performance study of personal inhalable aerosol samplers at ultra-low wind speeds](https://stacks.cdc.gov/view/cdc/193520). [Experimental methods, pp. 208–211](https://stacks.cdc.gov/view/cdc/193520/cdc_193520_DS1.pdf#page=2), [Table 1, p. 210](https://stacks.cdc.gov/view/cdc/193520/cdc_193520_DS1.pdf#page=4), [IOM, Fig. 3, p. 212](https://stacks.cdc.gov/view/cdc/193520/cdc_193520_DS1.pdf#page=6), [Table 2, p. 213](https://stacks.cdc.gov/view/cdc/193520/cdc_193520_DS1.pdf#page=7), [closed-face cassette, Fig. 9, p. 216](https://stacks.cdc.gov/view/cdc/193520/cdc_193520_DS1.pdf#page=10) and [discussion, p. 217](https://stacks.cdc.gov/view/cdc/193520/cdc_193520_DS1.pdf#page=11).
[Return to the wind tunnel](#theory-19.4.1-p17).

<a id="field"></a>
[4] Hilde P. Notø, Karl-Christian Nordby and Wijnand Eduard (2016). [Relationships between personal measurements of ‘total’ dust, respirable, thoracic, and inhalable aerosol fractions in the cement production industry](https://doi.org/10.1093/annhyg/mev093). [Abstract, Methods and Results](https://pubmed.ncbi.nlm.nih.gov/26755796/).
[Return to the field ratios](#theory-19.4.1-p18).

<a id="nasal"></a>
[5] Kiao Inthavong et al. (2021). [Inhalation and deposition of spherical and pollen particles after middle turbinate resection in a human nasal cavity](https://doi.org/10.1016/j.resp.2021.103769). *Respiratory Physiology & Neurobiology* 294, 103769. [Manuscript pp. 6–9, 11–13](https://arxiv.org/pdf/2108.04679#page=6), [Fig. 6a, p. 26](https://arxiv.org/pdf/2108.04679#page=26) and [Fig. 7a,c, p. 27](https://arxiv.org/pdf/2108.04679#page=27), original geometry, spherical particles only.
[Return to the flow comparison](#theory-19.4.2-p15).
