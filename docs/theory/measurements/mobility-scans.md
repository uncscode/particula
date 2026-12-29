---
theorySection: true
theorySymbols:
  D: diameter@theory-10.7.1-p2
  z: local-charge-number@theory-10.7.1-p2
  Z: local-electrical-mobility@theory-10.7.1-p2
  C: local-slip-correction@theory-10.7.1-p2
  μ: local-air-viscosity@theory-10.7.1-p2
  λ: local-mean-free-path@theory-10.7.1-p2
  e: local-elementary-charge@theory-10.7.1-p2
  π: local-circle-constant@theory-10.7.1-p2
  V: local-voltage@theory-10.7.1-p4
  Q: local-gas-flow@theory-10.7.1-p4
  L: local-column-length@theory-10.7.1-p4
  r: local-rod-and-tube-radius@theory-10.7.1-p4
  ζ: local-relative-mobility@theory-10.7.1-p20
  K: local-classifier-transmission@theory-10.7.1-p20
  β: local-flow-ratio@theory-10.7.1-p20
  s: local-distance-along-column@theory-10.7.1-p6
  v: local-drift-speed@theory-10.7.1-p6
  ψ: local-gas-flow-crossed@theory-10.7.1-p6
  f: local-charge-state-fraction@theory-10.7.1-p9
  N: number-concentration@theory-10.7.1-p9
  y: local-particle-count@theory-10.7.2-p1
  t: local-time@theory-10.7.2-p1
  u: local-standard-uncertainty@theory-10.7.2-p5
  n: number-spectrum@theory-10.7.2-p9
  x: decade-size@theory-10.7.2-p9
  i: bin-index@theory-10.7.2-p9
  j: local-setting-index@theory-10.7.2-p11
  R: local-size-response@theory-10.7.2-p11
  G: local-response-matrix@theory-10.7.2-p11
  h: local-time-from-peak@theory-10.7.3-p9
  τ: local-ramp-time-constant@theory-10.7.3-p2
  a: local-transit-over-ramp-time@theory-10.7.3-p4
  σ: local-diffusion-blur@theory-10.7.3-p13
  k: local-boltzmann-constant@theory-10.7.3-p13
  T: local-temperature@theory-10.7.3-p13
  κ: local-particle-diffusivity@theory-10.7.3-p14
description: Separate two particle sizes that share one voltage setting, turn counts into a size distribution, and learn which errors a second setting, a slower scan or another instrument can reveal.
---

# 10.7 Electrical mobility and scanning size distributions

<a id="theory-10.7"></a>
<a id="theory-10.7-fig1"></a>
![A 100 nm sphere with one charge and a 152 nm sphere with two charges follow the same path through an air channel to one outlet. Of 144 particles counted per cubic centimeter, 120 are 100 nm and 24 are 152 nm.](../../images/mobility-scans/toc.svg)

<a id="theory-10.7-p1"></a>
How can a 20% error survive 14,400 counts? The [counter](condensation-counters.md#theory-10.6.2-p17) of the last section reports only a total. To sort particles by size first, we pull them across a stream of air with an electric field. A large sphere with two charges can keep pace with a smaller one carrying one. In our example one voltage passes 120 spheres of 100 nm and 24 of 152 nm in each cubic centimeter. Sampling 100 cm³ gives 14,400 counts. A neutralizer first leaves a mix of charged and uncharged spheres. We assume that one in five of the 100 nm spheres then enters the classifier with one charge of the selected sign. Taking all 144 for small spheres gives 144/0.20 = **720 per cm³** where the air holds **600**. The error is 24/120, or 20%, while random scatter in 14,400 counts is only 0.8%. Twice the voltage selects the large spheres with one charge and tells us how much to subtract. That works only if the air stays steady, the charge fractions are known and nothing larger interferes. In a sweep, we must also match each count to the voltage that selected it.

## Knowledge graph

<a id="theory-10.7-fig2"></a>
![Concept map for two sizes and assumed charge fractions. Of 144 particles per cm³ at voltage V, 24 are larger spheres, inferred from 80 per cm³ at 2V. The corrected estimate is 600 small spheres. Unseen 197 nm spheres with three charges raise it. Those of 239 nm with two lower it if few carry four. A 2 s delay alone shifts the 100 nm label to 101.4 or 98.7 nm. Diffusion lowers the peaks, drawn as the top 30% at V.](../../images/mobility-scans/graph.svg)

<a id="theory-10.7-p2"></a>
The *classifier* sorts particles by mobility, meaning how fast they drift in a given field. At voltage *V* it passes 144 particles per cm³ of two sizes. Set to *2V*, it passes only the large spheres with one charge, and we read 80. We assume that 20% of the large spheres carry one charge and 6% carry two, so $80\times0.06/0.20=24$ per cm³ of the first reading were large. The other 120 are one fifth of the 600 small spheres in the air.

<a id="theory-10.7-p3"></a>
The lower boxes show what could spoil this result. Unseen larger spheres can enter at either voltage and push the answer in opposite directions. Diffusion lowers the peaks by 5% or less, which looks larger in the sketches because they show only the top 30% at *V*. At each settled voltage we wait for earlier particles to clear, so the delay leaves our estimate of 600 unchanged. If the voltage doubles or halves every 60 s, a 2 s delay by itself makes a 100 nm sphere read as 101.4 nm on the way up and 98.7 nm on the way down. A fully captured peak moves without losing counts, but a fixed time window can miss some of it. Why does one voltage select two sizes at all?

<a id="theory-10.7.1"></a>
## 10.7.1 DMA transfer function and charge states

<a id="theory-10.7.1-p1"></a>
Dry spheres enter a *neutralizer*, where ions of both signs give each size a [steady mix of whole charges](../properties/electrical-mobility.md#theory-3.6.1), including none. They then pass into the classifier, a *differential mobility analyzer* or DMA, which is a tube with a charged rod along its axis. The sample enters as a thin layer along the outer wall, beside a wider *sheath* of clean air. The rod attracts particles of one sign. Those that cross the sheath at the right rate leave through a slit near the end of the rod, and a condensation particle counter counts them [[1]](#wied "Wiedensohler et al. (2012) · p. 660 · Bipolar charger, cylindrical DMA and particle counter in a mobility spectrometer.").

<a id="theory-10.7.1-p2"></a>
What decides the rate of crossing is the drift speed per unit field, the *electrical mobility* $Z$ in m² V⁻¹ s⁻¹. [Section 3.6](../properties/electrical-mobility.md#theory-3.6.3-eq1) derived it by balancing the electric force against drag [[2]](#song "Song et al. (2022) · p. 3514, Eq. 1 · Electrical mobility of a particle from its charge, slip correction and mobility diameter."). Take a sphere of diameter $D$ with $z$ elementary charges, each $e=1.602\times10^{-19}$ C. We use magnitudes, so $z$ is positive and the rod has the attracting sign. The air is that of Section 3.6, at 293.15 K with viscosity $\mu=1.81\times10^{-5}$ Pa s and mean free path $\lambda=66$ nm. The slip correction $C$ allows for gas slipping past a small sphere, and $\pi$ is the usual constant.

<a id="theory-10.7.1-eq1"></a>
[Equation 10.7.1.1](#theory-10.7.1-eq1) · Mobility of a charged sphere

$$
\begin{aligned}
Z(D,z)&=\frac{z\,e\,C(D)}{3\pi\mu D},\\
C(D)&=1+\frac{2\lambda}{D}\left[1.257+0.400\exp\left(-\frac{1.10\,D}{2\lambda}\right)\right].
\end{aligned}
$$

<a id="theory-10.7.1-p3"></a>
At 100 nm, $C=2.889$ and one charge gives $Z=2.713\times10^{-8}$ m² V⁻¹ s⁻¹. A second charge doubles the force, so the partner must have half the value of $C/D$. That happens at [151.74 nm](../properties/electrical-mobility.md#theory-3.6.3-eq3), where $C=2.192$. A DMA therefore measures a *mobility diameter*, the diameter of the sphere that would drift this fast, and only after we have assumed a charge. We round diameters in the text, here to 152 nm, and keep full precision in the calculations. Compare the [single-charge diameter](../properties/equivalent-diameters.md#theory-3.4.4-p16) reported for both groups with their two mobility diameters.

### Which mobility does a voltage select?

<a id="theory-10.7.1-p4"></a>
Our DMA has a rod of radius $r_{\text{in}}=10$ mm in a tube of radius $r_{\text{out}}=20$ mm, with a length $L=0.40$ m between the entry and the exit slit. In this section $r$ is a distance from the axis, not a particle radius. The sheath flow is $Q_{\text{sh}}=10$ L min⁻¹, or $1.667\times10^{-4}$ m³ s⁻¹, and the sample flow $Q_{\text{s}}=1$ L min⁻¹, or $1000/60=16.67$ cm³ s⁻¹. The flows are *balanced*, meaning that the slit withdraws as much air as the sample brings in. At voltage $V$, a particle in the middle of the sample layer reaches the middle of the slit if its mobility has the central value $Z^*$ [[2]](#song "Song et al. (2022) · p. 3514, Eq. 2 · Selected mobility of a cylindrical DMA with balanced flows.").

<a id="theory-10.7.1-eq2"></a>
[Equation 10.7.1.2](#theory-10.7.1-eq2) · Selected mobility

$$
Z^*(V)=\frac{Q_{\text{sh}}\ln(r_{\text{out}}/r_{\text{in}})}{2\pi LV}.
$$

<a id="theory-10.7.1-p5"></a>
Twice the voltage selects half the mobility. Our pair needs $V=1694$ V. To go from voltage to size, find $Z^*$, choose a charge and solve [Equation 10.7.1.1](#theory-10.7.1-eq1) for diameter.

<a id="theory-10.7.1-p20"></a>
The slit has a finite width, so nearby mobilities pass too. Write $\zeta=Z/Z^*$ for a particle’s mobility relative to the central one, and $\beta=Q_{\text{s}}/Q_{\text{sh}}=0.1$ for the ratio of flows. The *transfer function* $K$ is the fraction of particles entering the DMA with a given mobility that leave through the slit. If the particles enter at the same concentration throughout the sample layer and do not diffuse, it is a triangle [[2]](#song "Song et al. (2022) · p. 3515, Eqs. 3–4 · Triangular transfer function for balanced flows with negligible diffusion.").

<a id="theory-10.7.1-eq3"></a>
[Equation 10.7.1.3](#theory-10.7.1-eq3) · Ideal transfer at a settled voltage

$$
K(\zeta)=\max\left(0,\;1-\frac{|\zeta-1|}{\beta}\right).
$$

<details class="theory-proof">
<summary>Show full derivation · A triangle from two equal flows</summary>

<a id="theory-10.7.1-p6"></a>
Between the cylinders the field at radius $r$ is $V/[r\ln(r_{\text{out}}/r_{\text{in}})]$, so the particle drifts toward the rod at speed $v$, given below. The air carries it a distance $ds$ along the column in a time $ds/w(r)$, where $w(r)$ is the local air speed. Meanwhile it moves inward by $v\,ds/w$. The ring it crosses carries a gas flow $d\psi=2\pi r\,w\,(v\,ds/w)$. The air speed cancels, and so does the radius.

<a id="theory-10.7.1-eq4" tabindex="-1"></a>
[Equation 10.7.1.4](#theory-10.7.1-eq4) · Gas flow crossed on the way to the slit

$$
\begin{aligned}
v&=\frac{ZV}{r\ln(r_{\text{out}}/r_{\text{in}})},\\
\psi&=\int_0^L2\pi r\,v\,ds=\frac{2\pi ZVL}{\ln(r_{\text{out}}/r_{\text{in}})}.
\end{aligned}
$$

<a id="theory-10.7.1-p7"></a>
Count the flow inward from the outer wall. The sample fills the first $Q_{\text{s}}$. The slit withdraws the last $Q_{\text{s}}$, between $Q_{\text{sh}}$ and $Q_{\text{sh}}+Q_{\text{s}}$. A particle that starts at the middle of the first layer and ends at the middle of the last crosses $\psi=Q_{\text{sh}}$, which gives [Equation 10.7.1.2](#theory-10.7.1-eq2). Any other mobility crosses $\psi=\zeta Q_{\text{sh}}$. It shifts the whole sample layer to the range from $\zeta Q_{\text{sh}}$ to $\zeta Q_{\text{sh}}+Q_{\text{s}}$, which misses the slit’s range by $|\zeta-1|Q_{\text{sh}}$. Equal flows in the sample layer carry equal numbers of particles, so the fraction that still overlaps is $1-|\zeta-1|Q_{\text{sh}}/Q_{\text{s}}$, or zero if the shift exceeds $Q_{\text{s}}$. This is [Equation 10.7.1.3](#theory-10.7.1-eq3). It holds for any steady air speed profile between the cylinders, provided the voltage is constant and the particles do not diffuse.

</details>

<a id="theory-10.7.1-p8"></a>
Transmission is complete at the center and reaches zero when the mobility is 10% too low or too high. At 1694 V that admits diameters from 94.6 to 106.3 nm with one charge, and from 143.0 to 162.1 nm with two. There is one window for each allowed charge, so two if we stop at two charges.

### What leaves at each voltage?

<a id="theory-10.7.1-p9"></a>
Now fill the air with an invented population of only two sizes. The number concentration of a size is $N$, and $f_z$ is the fraction of its particles entering the DMA with $z$ charges of the selected sign. We exclude three or more charges, and the rest are neutral or carry the opposite sign. The round fractions are our choice, near a published fit for positive particles that gives 0.21 at both sizes with one charge and 0.06 at 152 nm with two [[1]](#wied "Wiedensohler et al. (2012) · pp. 681–682, App. A5 and Table A7 · Fitted bipolar charge fractions. We evaluated the fit at 100 and 151.74 nm.").

| Diameter | Concentration $N$ (cm⁻³) | One charge, $f_1$ | Two charges, $f_2$ |
| ---: | ---: | ---: | ---: |
| 100 nm | 600 | 0.20 | 0.03 |
| 152 nm | 400 | 0.20 | 0.06 |

<a id="theory-10.7.1-p10"></a>
At 1694 V the small spheres contribute $0.20\times600=120$ cm⁻³ and the large ones $0.06\times400=24$ cm⁻³. Before looking at the figure, predict the values at twice this voltage and at half.

<a id="theory-10.7.1-fig1"></a>
![Expected concentration leaving an ideal classifier against voltage. A peak of 18 per cubic centimeter at 847 V is all small particles with two charges. The 144 peak at 1,694 V combines 120 small particles with one charge and 24 large ones with two. The 80 peak at 3,388 V is all large particles with one charge.](../../images/mobility-scans/response.svg)

**Figure 10.7.1.1.** Two sizes with up to two charges make three peaks. The values are concentrations *leaving* an ideal classifier at settled voltages. Only the middle peak mixes sizes. The first peak, at 847 V, would be read as 68 nm if we assumed one charge. The air holds no such particles.

<a id="theory-10.7.1-p11"></a>
The spacing of the peaks can be tested without knowing any size. At fixed flow and size, $z$ times the peak voltage should be the same for every charge $z$. A published scan of latex spheres of nearly one size shows a row of such peaks. For the first six, read from the printed figure, the products agree within about 1% [[3]](#ensor "Liu et al. in Ensor, ed. (2011) · ch. 7, p. 151, Fig. 5 · Counts against rod voltage for a neutralized latex aerosol, with charges marked. Peak voltages of about 9.10, 4.56, 3.01, 2.28, 1.82 and 1.51 kV are our readings."). That supports mobility in whole-number steps of charge. Without a latex diameter or charge fractions, the figure tests neither of ours. How do we get from peaks back to the air?

<a id="theory-10.7.2"></a>
## 10.7.2 SMPS scans and inversion

<a id="theory-10.7.2-p1"></a>
A DMA that sweeps through voltages ahead of a counter is often called an SMPS, for scanning mobility particle sizer. Begin instead with settled steps, and write $t$ for time. Set 1694 V, let it stabilize and wait for earlier particles to clear. With the 2.06 s transit and 2 s delay of [Section 10.7.3](#theory-10.7.3-p2), that takes 4.06 s if every particle spends the same time in the column and the same time in the tubing. Real times are spread, so wait longer. Count for a duration $\Delta t=6$ s, then repeat at 3388 V. The counter examines the full flow $Q_{\text{s}}$ and detects every particle, so each count covers $Q_{\text{s}}\Delta t=100$ cm³. The air and its charge fractions stay the same throughout. The 100 and 152 nm spheres have diameters $D_1$ and $D_2$ and concentrations $N_1$ and $N_2$. The two expected counts are $y_1$ and $y_2$.

<a id="theory-10.7.2-eq1"></a>
[Equation 10.7.2.1](#theory-10.7.2-eq1) · From the air to two counts

$$
\begin{aligned}
y_1&=Q_{\text{s}}\Delta t\,[f_1(D_1)N_1+f_2(D_2)N_2]=14{,}400,\\
y_2&=Q_{\text{s}}\Delta t\,f_1(D_2)N_2=8{,}000.
\end{aligned}
$$

<a id="theory-10.7.2-p2"></a>
Recovering concentrations from counts is called *inversion*. The first count alone cannot give both. It fixes only the sum $N_1+0.3N_2=720$ cm⁻³, so any $N_2$ from 0 to 2400 cm⁻³ fits. The opening’s 720 assumes $N_2=0$. The second count contains only large spheres, so solve it first.

<a id="theory-10.7.2-eq2"></a>
[Equation 10.7.2.2](#theory-10.7.2-eq2) · Back substitution, largest size first

$$
\begin{aligned}
N_2&=\frac{y_2}{Q_{\text{s}}\Delta t\,f_1(D_2)}=\frac{8000}{100\times0.20}=400\ \text{cm}^{-3},\\
N_1&=\frac{y_1/(Q_{\text{s}}\Delta t)-f_2(D_2)N_2}{f_1(D_1)}=\frac{144-24}{0.20}=600\ \text{cm}^{-3}.
\end{aligned}
$$

<a id="theory-10.7.2-p3"></a>
The code repeats the calculation. Particula supplies the slip correction and the *mechanical* mobility, the drift speed per unit force. We supply the charge and the response, because Particula has no DMA model. Its drag functions take the radius.

```python
import numpy as np
from particula.particles import (
    get_aerodynamic_mobility,
    get_cunningham_slip_correction,
    get_knudsen_number,
)
from scipy.constants import elementary_charge
from scipy.optimize import brentq

dynamic_viscosity = 1.81e-5  # Pa s
mean_free_path = 66e-9  # m


def electrical_mobility(diameter, charge_number):
    """Return the mobility magnitude of a sphere in m²/(V s)."""
    knudsen_number = get_knudsen_number(mean_free_path, diameter / 2)
    slip_correction = get_cunningham_slip_correction(knudsen_number)
    mechanical_mobility = get_aerodynamic_mobility(
        diameter / 2, slip_correction, dynamic_viscosity
    )
    return charge_number * elementary_charge * mechanical_mobility


# Find the doubly charged sphere that passes at the 100 nm setting.
small_diameter = 100e-9  # m
shared_mobility = electrical_mobility(small_diameter, 1)
large_diameter = brentq(
    lambda diameter: electrical_mobility(diameter, 2) - shared_mobility,
    small_diameter,
    3 * small_diameter,
)

# Rows are voltage settings. Columns are the small and large spheres.
charge_fraction = np.array([[0.20, 0.06], [0.0, 0.20]])  # assumed
number_concentration = np.array([600.0, 400.0])  # per cm³
sampled_volume = 1000 / 60 * 6  # cm³ at 1 L/min for 6 s
expected_counts = sampled_volume * charge_fraction @ number_concentration

single_charge_estimate = expected_counts / (0.20 * sampled_volume)
recovered_concentration = np.linalg.solve(
    sampled_volume * charge_fraction, expected_counts
)

print(f"Larger diameter: {large_diameter * 1e9:.1f} nm")
print("Expected counts:", expected_counts.round(1))
print("All read as one charge:", single_charge_estimate.round(1), "cm⁻³")
print("With both charge states:", recovered_concentration.round(1), "cm⁻³")
```

```text
Larger diameter: 151.7 nm
Expected counts: [14400.  8000.]
All read as one charge: [720. 400.] cm⁻³
With both charge states: [600. 400.] cm⁻³
```

<a id="theory-10.7.2-p4"></a>
The single-charge reading exceeds the true $N_1$ by the fraction $f_2(D_2)N_2/[f_1(D_1)N_1]=24/120$, or 20%. With 300 small and 900 large spheres per cm³ it would be 90%. Our recovery is exact because the same fractions made the counts and inverted them, so it checks only the algebra.

<a id="theory-10.7.2-p16"></a>
The inversion also needs the same air at both settings. Suppose the air starts with 720 small spheres per cm³ and no large ones, and 400 large ones arrive between the holds. We again read 144 and 80 and report 600 small spheres, although 720 were there throughout. Returning to 1694 V exposes the change, because that setting now reads 168.

### How sure is the corrected value?

<a id="theory-10.7.2-p5"></a>
Real counts scatter by [about the square root of their number](condensation-counters.md#theory-10.6.2-p10). We take the two counts as independent and hold the charge fractions fixed. Write $u(N_1)$ and $u(N_2)$ for the standard uncertainties that this scatter leaves in the concentrations. Here $u$ is absolute, in cm⁻³, not relative as in Section 10.6.

<a id="theory-10.7.2-eq3"></a>
[Equation 10.7.2.3](#theory-10.7.2-eq3) · Counting uncertainty after the correction

$$
\begin{aligned}
u(N_2)&=\frac{\sqrt{y_2}}{Q_{\text{s}}\Delta t\,f_1(D_2)}=4.5\ \text{cm}^{-3},\\
u(N_1)&=\frac{1}{f_1(D_1)}\sqrt{\frac{y_1}{(Q_{\text{s}}\Delta t)^2}+f_2(D_2)^2\,u(N_2)^2}=6.1\ \text{cm}^{-3}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Two independent counts</summary>

<a id="theory-10.7.2-p6"></a>
Each count has a variance equal to its expected value. [Equation 10.7.2.2](#theory-10.7.2-eq2) is linear in the counts, so variances add after each is multiplied by the square of its coefficient. The squares are as follows.

<a id="theory-10.7.2-eq4" tabindex="-1"></a>
[Equation 10.7.2.4](#theory-10.7.2-eq4) · Variances in cm⁻⁶

$$
\begin{aligned}
u(N_2)^2&=\frac{8000}{(100\times0.20)^2}=20,\\
u(N_1)^2&=\frac{14400/100^2+0.06^2\times20}{0.20^2}=\frac{1.440+0.072}{0.04}=37.8.
\end{aligned}
$$

<a id="theory-10.7.2-p7"></a>
The square roots are 4.47 and 6.15 cm⁻³. The subtraction adds only the small second term, so the first count supplies most of the noise.

</details>

<a id="theory-10.7.2-p8"></a>
An error in the charge fraction matters more. If we assume $f_2=0.07$ for the large spheres when 0.06 is true, we subtract 28 cm⁻³ instead of 24 and report 580. That error of 20 cm⁻³ is more than three times the counting uncertainty. Count a hundred times longer and the scatter falls to 0.6 cm⁻³, but the 20 stays. The divisor matters even more. Using 0.21 in place of 0.20 for the small spheres alone gives $120/0.21=571$, which is 29 too low.

### From channels to a size distribution

<a id="theory-10.7.2-p9"></a>
A size distribution also needs the width of each size interval. A scan is usually reported as a [spectrum per decade of diameter](../properties/size-distributions.md#theory-3.1.3-eq1), with $x=\log_{10}(D/D_0)$ for a fixed reference diameter $D_0$. Give each of our sizes one bin, centered on it in $x$. The two bins meet at 123.2 nm, and their outer edges are 81.2 and 186.9 nm. Each has the width $\Delta x=\log_{10}(D_2/D_1)=0.1811$. In bin $i$ the mean of the spectrum $n_x$ is the concentration divided by that width.

<a id="theory-10.7.2-eq5"></a>
[Equation 10.7.2.5](#theory-10.7.2-eq5) · Bin averages

$$
\bar n_{x,i}=\frac{N_i}{\Delta x},\qquad
\bar n_{x,1}=3313\ \text{cm}^{-3},\qquad
\bar n_{x,2}=2209\ \text{cm}^{-3}.
$$

<a id="theory-10.7.2-p10"></a>
Both values are per decade of diameter. They do not resolve a curve. The single-charge window of each setting covers only about 30% of its bin, and we know the rest is empty only because we made the air.

<a id="theory-10.7.2-p11"></a>
In real air many sizes contribute to each setting. Let $\zeta_{jz}(D)=Z(D,z)/Z^*(V_j)$ be the relative mobility at setting $j$. Adding charge fraction times transmission over all charges gives $R_j(D)$, the share of particles of size $D$ that this setting passes. We then add over sizes, as in the [general response integral](../properties/equivalent-diameters.md#theory-3.4.4-eq1). If each bin is narrow enough for a constant spectrum, the integral becomes a sum with a table of coefficients $G_{ji}$.

<a id="theory-10.7.2-eq6"></a>
[Equation 10.7.2.6](#theory-10.7.2-eq6) · Settled counts from a full spectrum

$$
\begin{aligned}
R_j(D)&=\sum_{z\ge1}f_z(D)\,K(\zeta_{jz}(D)),\\
y_j&=Q_{\text{s}}\Delta t\int R_j(D)\,n_x(x)\,dx\\
&\approx\sum_iG_{ji}N_i,\\
G_{ji}&=\frac{Q_{\text{s}}\Delta t}{\Delta x_i}\int_{\text{bin }i}R_j(D)\,dx.
\end{aligned}
$$

<a id="theory-10.7.2-p12"></a>
Our two-size air skips the bin average. All its particles sit exactly at $D_1$ and $D_2$, so the second line becomes $y_j=Q_{\text{s}}\Delta t\sum_iR_j(D_i)N_i$ directly. With $K=1$ at both peaks, the coefficients are those in the code, the first being $100\times0.20=20$ cm³. If we spread the small spheres uniformly in $x$ across their bin and keep $f_1=0.20$ throughout, the coefficient falls to 2.8 cm³ because most miss the window.

<a id="theory-10.7.2-p17"></a>
Losses and counting efficiency would multiply $f_zK$ inside the sum. With many overlapping bins, small noise in the counts can grow in the answer. Inversion programs therefore add conditions, such as no negative concentrations, and the answer depends partly on them.

### What if a larger size is hiding?

<a id="theory-10.7.2-p13"></a>
A third size biases the answer in a direction that depends on where it enters. Spheres of 197 nm with three charges would add counts at 1694 V, and we would report too many small ones. Spheres of 239 nm with two charges would add counts at 3388 V, so we would subtract too much and report too few. If some of those carry four charges, they also pass at 1694 V. The two errors cancel when $f_4=0.3f_2$, which is 0.024 for $f_2=0.08$. Above that we again report too many. For another way a size can go unnoticed, see how [moving particles between bins leaves both readings unchanged](../climate/inverse-problems.md#theory-9.7.1-p4).

<a id="theory-10.7.2-p18"></a>
Now allow at most two charges and take 630, 300 and 250 cm⁻³ of the 100, 152 and 239 nm spheres, in that order, with $f_2=0.08$ at 239 nm. The settings pass $0.20\times630+0.06\times300=144$ cm⁻³ and $0.20\times300+0.08\times250=80$ cm⁻³, the same as before. We would report 600 small spheres where the air holds 630.

<a id="theory-10.7.2-p20"></a>
Our two settings cannot tell 600 from 630. The direct check is a third setting near 6777 V, where 239 nm spheres pass with one charge and the two-size air gives nothing. If the scan cannot reach that far, 847 V is a weaker test. Only 100 nm spheres with two charges pass there, so we expect $0.03\times600=18$ or $0.03\times630=18.9$ cm⁻³, if the assumed 0.03 is right and no other sizes or charges enter. Over 100 cm³ the gap is 90 counts, about two standard deviations of one reading. Counting longer would separate these two cases, not every possible mixture.

<a id="theory-10.7.2-p14"></a>
If the scan stops at 3388 V, something else must rule out larger spheres. Often an *impactor* removes them [[1]](#wied "Wiedensohler et al. (2012) · p. 660 · An impactor removes particles above the size range so that larger multiply charged particles do not disturb the inversion. It may be omitted in most air if the range reaches 800 nm."). In Moroccan dust, one inversion treated every particle in the channel of largest mobility diameter as singly charged. That channel has the lowest mobility and reads 570 nm for one charge. The inversion overestimated the largest sizes and carved a false dip around 50–150 nm. Adding an aerodynamic sizer removed the dip [[4]](#pfeifer "Pfeifer et al. (2014) · §3.2, p. 102 · Dust case inverted with and without an aerodynamic particle sizer to constrain multiply charged large particles.").

<a id="theory-10.7.2-p19"></a>
A second instrument is another way to test the answer. The table compares three readings of our two counts, in cm⁻³. The last column is for an optical counter we invent as a test. It samples the air *before* the DMA, detects 80% of the 152 nm spheres and rejects both 100 and 239 nm spheres, which requires an upper as well as a lower size limit.

| Reading of the same two counts | 100 nm | 152 nm | 239 nm | Total | Optical counter |
| --- | ---: | ---: | ---: | ---: | ---: |
| All detections one charge, divided by 0.20 | 720 | 400 | 0 | 1120 | 320 |
| Two sizes, up to two charges | 600 | 400 | 0 | 1000 | 320 |
| Three sizes, up to two charges | 630 | 300 | 250 | 1180 | 240 |

<a id="theory-10.7.2-p15"></a>
The optical counter separates two sizes from three, 320 against 240 cm⁻³. It cannot catch our original mistake, because the single-charge reading also predicts 320. We found no published scan that withheld an overlapping optical channel from the inversion as a test. For a [synthetic test](electrical-and-optical-sizing.md#theory-10.2.4), predict one optical bin from a mobility scan before looking at its count.

<a id="theory-10.7.2-p21"></a>
An ideal total counter could expose that mistake, 1120 against 1000 cm⁻³. A real one with [10% accuracy](condensation-counters.md#theory-10.6.2-p14) leaves little margin there and could easily confuse 1120 with 1180. Choose a check by asking which rival it would contradict. So far we have held each voltage still. What changes when it sweeps?

<a id="theory-10.7.3"></a>
## 10.7.3 Diffusion losses and time alignment

<a id="theory-10.7.3-p1"></a>
Waiting at every step is slow, so most instruments count while the voltage sweeps, and the air must stay steady throughout the scan. On one research aircraft the smallest and largest particles of a single 45 s scan were sampled about 8 km apart [[5]](#moore "Moore et al. (2021) · p. 4525 · Smallest and largest sizes of a 45 s up-scan sampled about 45 s and 8 km apart in flight."). We take the timing first, then return to settled voltages for diffusion.

### Which voltage does a count belong to?

<a id="theory-10.7.3-p2"></a>
The voltage doubles every 60 s during an *up-scan* and halves every 60 s during a *down-scan*, an exponential with time constant $\tau=60/\ln2=86.6$ s. Two lags separate a count from the voltage that selected it. The particle first drifts through the DMA for a transit time $t_{\text{f}}$. In *plug flow*, an idealization with one axial speed across the gap, this is the volume between the cylinders divided by the total flow, $t_{\text{f}}=\pi(r_{\text{out}}^2-r_{\text{in}}^2)L/(Q_{\text{sh}}+Q_{\text{s}})=2.06$ s. It then takes a further $t_{\text{d}}$, here 2 s, to travel from the DMA exit to the detector. This $t_{\text{d}}$ is a travel time, not the [pulse time](condensation-counters.md#theory-10.6.2-p2) of Section 10.6.

<a id="theory-10.7.3-p20"></a>
**Go back 2 s from the count to the exit, then average the voltage over the preceding 2.06 s.** Follow a singly charged 100 nm sphere at the center of the window on an up-scan. The voltage is 1754 V when we count it, was 1714 V when it left the DMA and averaged 1694 V during the transit. These voltages give 102.06, 100.69 and 100.00 nm.

<a id="theory-10.7.3-p4"></a>
In plug flow, the settled transfer function applies at the mean voltage [[6]](#mai "Mai (2018) · p. 10 and p. 51 · In plug flow, the static transfer function applies at the mean voltage during transit."). Real laminar air moves faster in the middle of the gap than near the walls, so transit times differ. At a settled voltage that does not matter. In a scan, particles of one mobility then meet different voltages, which spreads the peak. We keep plug flow for the example. Write $V_{\text{start}}$ for the voltage at $t=0$, $V_{\text{sel}}(t)$ for the voltage that selected a particle counted at $t$, and $a=\pm t_{\text{f}}/\tau$. Upper signs are for the up-scan.

<a id="theory-10.7.3-eq1"></a>
[Equation 10.7.3.1](#theory-10.7.3-eq1) · The ramp and the voltage that selected a count

$$
\begin{aligned}
V(t)&=V_{\text{start}}\,\exp(\pm t/\tau),\\
V_{\text{sel}}(t)&=V(t)\,\exp(\mp t_{\text{d}}/\tau)\,\frac{1-\exp(-a)}{a}.
\end{aligned}
$$

<a id="theory-10.7.3-p3"></a>
Ignoring a lag makes the voltage too high on the way up, so the diameter comes out too large. On the way down the error reverses. The table gives the diameter read from a true 100 nm sphere. Correcting the clock leaves the two sizes mixed, since equal mobilities shift together.

| Lag left uncorrected | Up-scan (nm) | Down-scan (nm) |
| --- | ---: | ---: |
| None | 100.00 | 100.00 |
| Transit | 100.69 | 99.31 |
| Delay | 101.35 | 98.67 |
| Both | 102.06 | 97.99 |

<a id="theory-10.7.3-p23"></a>
Can one clock shift replace the averaging? On a slow ramp the mean voltage is close to the voltage halfway through the transit, so the shift is the full delay plus *half* the transit, $t_{\text{d}}+t_{\text{f}}/2$. For our column, flows and tubing that is $2+2.06/2=3.03$ s. Clearing the DMA after a voltage step took longer, $t_{\text{d}}+t_{\text{f}}=4.06$ s, because the last earlier particle had to finish the whole transit.

<details class="theory-proof">
<summary>Show full derivation · Two lags and one mean voltage</summary>

<a id="theory-10.7.3-p5"></a>
A particle leaves the DMA at time $t-t_{\text{d}}$ and is counted at $t$. The exit voltage is therefore $V(t)\exp(\mp t_{\text{d}}/\tau)$, the first factor in [Equation 10.7.3.1](#theory-10.7.3-eq1). Selected mobility varies as $1/V$, so reading a voltage $V'$ in place of $V_{\text{sel}}$ gives an apparent diameter $D_{\text{app}}$ that satisfies $Z(D_{\text{app}},1)=Z(D,1)\,V_{\text{sel}}/V'$. With $t_{\text{d}}/\tau=0.0231$, ignoring the delay alone makes the voltage 2.3% too high on the way up.

<a id="theory-10.7.3-p6"></a>
In plug flow every particle spends the same time $t_{\text{f}}$ between entry and slit. From the drift speed in [Equation 10.7.1.4](#theory-10.7.1-eq4), $r^2$ falls at the rate $2ZV/\ln(r_{\text{out}}/r_{\text{in}})$. Its total change depends only on the integral of $V$ over the transit, so the static result applies at the mean voltage. Average the exponential back from the exit.

<a id="theory-10.7.3-eq2" tabindex="-1"></a>
[Equation 10.7.3.2](#theory-10.7.3-eq2) · Mean voltage relative to the exit voltage

$$
\frac{V_{\text{sel}}}{V_{\text{exit}}}=\frac1a\int_0^a\exp(-a')\,da'=\frac{1-\exp(-a)}{a}.
$$

<a id="theory-10.7.3-p7"></a>
With $|a|=0.0238$ this is 0.988 on the way up and 1.012 on the way down. For small $|a|$ the ratio is $1-a/2$ to first order, the same as $\exp(-a/2)$. That is the factor by which the ramp changes in half a transit, $t_{\text{f}}/2$, so averaging acts like a shift of 1.03 s. Without the approximation the combined shift is 3.026 s up and 3.030 s down.

</details>

<a id="theory-10.7.3-p8"></a>
The scan has the same form as the [settled counts](#theory-10.7.2-eq6). Let counting interval $j$ start at $t_j$ and last $\Delta t$. The selecting voltage changes during it, so the response $R$ depends on time and we add over time as well.

<a id="theory-10.7.3-eq3"></a>
[Equation 10.7.3.3](#theory-10.7.3-eq3) · Counts in one interval of a scan

$$
\begin{aligned}
R(D,t)&=\sum_{z\ge1}f_z(D)\,K\!\left(\frac{Z(D,z)}{Z^*(V_{\text{sel}}(t))}\right),\\
y_j&=Q_{\text{s}}\int_{t_j}^{t_j+\Delta t}\!\int R(D,t)\,n_x(x)\,dx\,dt.
\end{aligned}
$$

<a id="theory-10.7.3-p9"></a>
Integrating the response over each bin and over time gives a new table of coefficients to invert. The 14,400 counts from six settled seconds do not carry over. Let $h$ be the time from the center of the peak on an up-scan. Our two sizes share the relative mobility $\zeta=\exp(h/\tau)$, and they arrive at $K(\zeta)$ times the peak rate of $144\times1000/60=2400$ counts per second. From $h=-3$ to $+3$ s, $K$ integrates to 4.96 s, which gives 11,904 counts. The complete peak integrates to 8.67 s and gives 20,810. It runs from $\tau\ln0.9=-9.12$ s to $\tau\ln1.1=+8.25$ s, unequal because equal steps in mobility take unequal times on an exponential ramp.

<a id="theory-10.7.3-p28"></a>
We centered that interval after correcting both lags. Now leave the 2 s delay after the classifier uncorrected and keep the same six seconds on the clock. The peak arrives 2 s late, so the interval runs from $h=-5$ to $+1$ s and collects only 10,861 counts, 9% fewer. The complete peak still gives 20,810 if we count far enough on both sides.

<a id="theory-10.7.3-p24"></a>
The formula assumes one shared lag. In real tubing and counters some particles take longer than others, which widens every peak, and shifting the clock cannot undo it.

<a id="theory-10.7.3-p10"></a>
A steady lag has a signature. Its error changes sign with the direction of the scan and shrinks as the scan slows, while a constant fractional voltage offset does neither. To set the delay, scan latex spheres of known size up and down and adjust it until the peak positions agree. Take at least 2 min each way, because a slow counter smears a fast scan [[1]](#wied "Wiedensohler et al. (2012) · p. 662 and p. 673 · Minimum scan time of 2 min and delay time set by agreement of up- and down-scans.").

1. Find the peak in each direction and adjust the delay until the two agree.
2. If the software already averages over transit, expect $t_{\text{d}}$, here 2 s.
3. If it only shifts the clock, expect $t_{\text{d}}+t_{\text{f}}/2$ on a slow ramp, here 3.03 s, and do not correct for transit again.

<a id="theory-10.7.3-p25"></a>
A wrong sheath flow can shift both peaks together, so also compare their position with the known size.

### Does a real scan behave this way?

<a id="theory-10.7.3-p11"></a>
Mai’s scans of 147 nm latex spheres offer two tests, the spacing of the charge peaks and the total counts. The spheres had a fresh mix of charges. Mai used a longer column than ours, a sheath flow of 2.51 L min⁻¹ and a voltage range of 15 to 9850 V. Each up-scan began with a 20 s hold at the low voltage [[6]](#mai "Mai (2018) · Table 3.1, p. 55 · Column dimensions, flows, voltage range, 20 s initial hold and ramp times."). For a given size, the sphere with two charges needs half the voltage of the sphere with one, so on an exponential ramp their peaks should be $\tau\ln2$ apart. A 45 s ramp has $\tau=45/\ln(9850/15)=6.94$ s, and we predict 4.8 s. The highest measured points lie about 4.5 s apart, at 48.2 and 52.7 s on a clock that includes the hold. The difference from the prediction is less than the 0.5 s between points [[6]](#mai "Mai (2018) · §3.3, p. 47, and Fig. 3.4, p. 57 · Measured peaks of 147 nm latex in up-scans and 0.5 s counting time. The spacing is our reading."). For a 90 s ramp we predict 9.6 s and read about 9.5 s. A fixed delay moves both peaks equally, so the spacing does not test it.

<a id="theory-10.7.3-p12"></a>
The spacing agrees with an exponential ramp. The total counts do not agree with plug flow. Up-scans counted more particles than down-scans, less so in slow scans. The table gives the ratio of totals, up over down, beside a model of the real DMA geometry [[6]](#mai "Mai (2018) · p. 51 and Fig. 3.7, p. 60 · Ratio of total counts in up- and down-scans at 147 nm. Measured and modeled values are our readings, and the ± are the plotted standard deviations. Parallel plug flow predicts a ratio of 1.").

| Ramp time (s) | Measured ratio | Geometric model |
| ---: | ---: | ---: |
| 20 | 1.29 ± 0.07 | 1.32 |
| 45 | 1.13 ± 0.05 | 1.13 |
| 90 | 1.07 ± 0.04 | 1.06 |

<a id="theory-10.7.3-p22"></a>
Could a wrong delay cause this? For the same steady aerosol, a fixed delay moves a peak along the time axis and leaves its area alone, as long as we count the whole peak. So it cannot explain the ratio, and plug flow predicts a ratio of 1. In that apparatus the air takes about 8.2 s to pass the classifier, longer than $\tau$ for the 45 s ramp [[6]](#mai "Mai (2018) · Ch. 2, p. 18 · Mean fluid residence time of 8.21 s in the classifier."). The voltage more than triples in transit, so our small correction would not do.

<a id="theory-10.7.3-p26"></a>
The geometric model lies within the plotted uncertainty at all three ramps, but the fraction of particles surviving the plumbing and charge conditioner was fitted to it. That fit can absorb errors in the assumed charge fractions. At 147 nm it gave 0.706 ± 0.008 for up-scans and 0.647 ± 0.016 for down-scans, a ratio of 1.09 [[6]](#mai "Mai (2018) · pp. 48–49 and Table 3.2, p. 55 · Penetration fitted to the geometric model separately for up-scans and down-scans, including any deviation from the assumed charging probability. The ratio 1.09 is our calculation."). The thesis does not say whether these values enter the plotted ratios, so the agreement is not independent proof of the model. The argument against a fixed delay does not need the model, only counts that cover the whole peak.

### What does diffusion change?

<a id="theory-10.7.3-p13"></a>
Return to our 0.40 m column and hold the voltage steady again. Particles also wander at random, so some miss the slit and others stray in. In relative mobility $\zeta$ this blurs the triangle with a standard deviation $\sigma_\zeta$. Let $k_{\text{B}}$ be the Boltzmann constant and $T=293.15$ K the temperature. The ideal $K(1)=1$ falls to $K_{\text{diff}}(1)$. The settled triangle held for any steady air speed profile, but this blur depends on the profile, so we assume plug flow. We also neglect particles that touch a wall inside the DMA and diffusion along the flow. For a small blur, the width and this peak transmission are as follows.

<a id="theory-10.7.3-eq4"></a>
[Equation 10.7.3.4](#theory-10.7.3-eq4) · Diffusion blur and transmission at the peak

$$
\begin{aligned}
\sigma_\zeta^2&=2(1+\beta)\,\frac{r_{\text{out}}^2+r_{\text{in}}^2}{r_{\text{out}}^2-r_{\text{in}}^2}\,\ln\!\left(\frac{r_{\text{out}}}{r_{\text{in}}}\right)\frac{k_{\text{B}}T}{zeV},\\
K_{\text{diff}}(1)&\approx1-\sqrt{\frac2\pi}\,\frac{\sigma_\zeta}{\beta}\qquad(\sigma_\zeta\ll\beta).
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Random steps during the transit</summary>

<a id="theory-10.7.3-p14"></a>
At equal temperature the [diffusivity](../properties/electrical-mobility.md#theory-3.6.3-eq6) is $\kappa=Zk_{\text{B}}T/(ze)$. In a short time $dt$, random radial steps have variance $2\kappa\,dt$. To leading order a step $\delta r$ changes $r^2$ by $2r\,\delta r$, so the variance of $r^2$ grows by $8\kappa r^2\,dt$. In plug flow $r^2$ falls steadily from about $r_{\text{out}}^2$ to $r_{\text{in}}^2$, so its mean along the path is half their sum. To convert to $\zeta$, note that a central particle crosses the fraction $1/(1+\beta)$ of the total flow, and so of $r_{\text{out}}^2-r_{\text{in}}^2$.

<a id="theory-10.7.3-eq5" tabindex="-1"></a>
[Equation 10.7.3.5](#theory-10.7.3-eq5) · Variance of the end point, then of the relative mobility

$$
\begin{aligned}
\sigma_{r^2}^2&=4\kappa t_{\text{f}}\,(r_{\text{out}}^2+r_{\text{in}}^2),\\
\sigma_\zeta&=\frac{(1+\beta)\,\sigma_{r^2}}{r_{\text{out}}^2-r_{\text{in}}^2}.
\end{aligned}
$$

<a id="theory-10.7.3-p15"></a>
Insert $t_{\text{f}}$ from [the timing rule](#theory-10.7.3-p2), $\kappa$, and $Z^*$ from [Equation 10.7.1.2](#theory-10.7.1-eq2). The flow, the length and one factor of $1+\beta$ cancel, leaving the first line of [Equation 10.7.3.4](#theory-10.7.3-eq4). At the center, a normal error with standard deviation $\sigma_\zeta$ has the mean absolute value $\sigma_\zeta\sqrt{2/\pi}$. The triangle loses that amount divided by $\beta$, as long as errors larger than $\beta$ are rare.

</details>

<a id="theory-10.7.3-p16"></a>
At 1694 V the blur is 0.0062 for the 100 nm spheres with one charge and 0.0044 for the 152 nm spheres with two. At the center of the triangle 95.1% and 96.5% still pass. The blur depends on charge and voltage only through $zV$, so the 152 nm spheres with one charge at 3388 V also pass at 96.5%.

<a id="theory-10.7.3-p21"></a>
The two readings fall to $0.951\times120+0.965\times24=137.3$ and $0.965\times80=77.2$ cm⁻³. An inversion that ignores this gives 571 and 386 cm⁻³ instead of 600 and 400. To correct it, multiply each charge fraction by its peak transmission before inverting. The fractions become $0.20\times0.951$ and $0.06\times0.965$ at 1694 V, and $0.20\times0.965$ at 3388 V. The 5% error in $N_1$, about five times the counting uncertainty, is this large because our sizes sit exactly at the peak. In a smooth spectrum, particles entering through the broadened sides can offset the loss at the center. The blur grows as $1/\sqrt{V}$, so it matters most for the smallest particles, which are selected at the lowest voltages.

<a id="theory-10.7.3-p17"></a>
Diffusion also removes particles for good, on the walls of tubes, neutralizer and DMA. Start again from 600 and 400 cm⁻³, with wall loss as the only error. If 97.7% of the small spheres and 98.5% of the large ones survive, whatever their charge, the inversion returns 586 and 394. **If you left survival out of the response, divide each recovered concentration by the fraction of that size that survives.** Here $586/0.977$ and $394/0.985$ restore 600 and 400.

<a id="theory-10.7.3-p27"></a>
Those fractions are illustrative and come from the [laminar tube formula](inlet-sampling.md#theory-10.1.1-eq7) of Section 10.1 at 1 L min⁻¹, with an *equivalent pipe length* of 7.1 m quoted for one long commercial DMA [[1]](#wied "Wiedensohler et al. (2012) · p. 664, Table 1 · Equivalent pipe length of 7.1 m for the TSI long DMA, credited to Karlsson and Martinsson (2003)."). The same pipe passes only 65% of 10 nm particles. The source does not say whether that length includes peak losses, so applying both corrections could count the same loss twice.

### Which check finds which error?

<a id="theory-10.7.3-p18"></a>
Each error leaves a different trace.

| Error and effect | Useful check | What misses it |
| --- | --- | --- |
| Two charges read as one. Adds to smaller sizes | Twice the voltage, known charge shares | Longer counts |
| Unseen larger sizes. Bias either way | Wider scan, impactor or second sizer | Settings already used |
| Wrong charge fraction. Changes subtraction or division | Measured fractions | Simulated counts using the same fractions |
| Changing air. Mixes two states | Repeat the first setting | A repeat after a brief change ends |
| Uncorrected lag. Shifts size, changes counts in a fixed interval | Known spheres, both ways | Spacing of charge peaks |
| Spread of lags. Widens peaks | Slower scan | Shifted clock |
| Diffusion in the DMA. Lowers and widens peaks | Small known spheres | Shifted clock |
| Wall loss. Removes small sizes | With and without the tube or DMA | Peak positions |

> One voltage selects one window of sizes for each charge. A reading at twice the voltage lowers our estimate of small spheres from 720 to the true 600 per cm³ if the response is ideal or corrected for losses, the air stays steady, we know the charge fractions and nothing larger is hiding. The clock decides which voltage, and so which size, each count receives. Longer counting cannot remove these biases.

<a id="theory-10.7.3-p19"></a>
The 20% error survived 14,400 counts because the count was right and its label was wrong. What remains is a distribution of mobility diameters for particles we took to be spheres. An irregular or denser particle can share a mobility diameter with ours and still respond differently when the air speeds up. The next section [accelerates particles through a nozzle](aerodynamic-time-of-flight.md#theory-10.8-p1) and sizes them by how far they lag behind the gas.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="wied"></a>
[1] Alfred Wiedensohler et al. (2012). “Mobility particle size spectrometers: harmonization of technical standards and data structure to facilitate high quality long-term observations of atmospheric particle number size distributions.” *Atmospheric Measurement Techniques* 5, 657–685. [doi:10.5194/amt-5-657-2012](https://doi.org/10.5194/amt-5-657-2012). Pp. 660, 662, 664, 673 and 681–682, Tables 1 and A7. Return to [the instrument](#theory-10.7.1-p1), [the charge fractions](#theory-10.7.1-p9), [the impactor](#theory-10.7.2-p14), [the delay and scan time](#theory-10.7.3-p10) or [equivalent pipe length](#theory-10.7.3-p27).

<a id="song"></a>
[2] Yao Song et al. (2022). “Characterization of tandem aerosol classifiers for selecting particles: implication for eliminating the multiple charging effect.” *Atmospheric Measurement Techniques* 15, 3513–3526. [doi:10.5194/amt-15-3513-2022](https://doi.org/10.5194/amt-15-3513-2022). Pp. 3514–3515, Eqs. 1–4. Return to [electrical mobility](#theory-10.7.1-p2), [the selected mobility](#theory-10.7.1-p4) or [the triangle](#theory-10.7.1-p20).

<a id="ensor"></a>
[3] Benjamin Y. H. Liu et al. (2011). “Aerosol Research at the University of Minnesota Particle Technology Laboratory.” Chapter 7 in David S. Ensor, ed., *Aerosol Science and Technology: History and Reviews*. [RTI Press](https://www.rti.org/rti-press-publication/aerosol-science-and-technology-history-and-reviews). P. 151, Fig. 5. The figure reproduces work by Knutson and Whitby (1975), which we cite as given there and have not read. Return to [the charge peaks](#theory-10.7.1-p11).

<a id="pfeifer"></a>
[4] S. Pfeifer et al. (2014). “A fast and easy-to-implement inversion algorithm for mobility particle size spectrometers considering particle number size distribution information outside of the detection range.” *Atmospheric Measurement Techniques* 7, 95–105. [doi:10.5194/amt-7-95-2014](https://doi.org/10.5194/amt-7-95-2014). §3.2, p. 102. Return to [larger sizes](#theory-10.7.2-p14).

<a id="moore"></a>
[5] Richard H. Moore et al. (2021). “Sizing response of the Ultra-High Sensitivity Aerosol Spectrometer (UHSAS) and Laser Aerosol Spectrometer (LAS) to changes in submicron aerosol composition and refractive index.” *Atmospheric Measurement Techniques* 14, 4517–4542. [doi:10.5194/amt-14-4517-2021](https://doi.org/10.5194/amt-14-4517-2021). P. 4525. Return to [the moving aircraft](#theory-10.7.3-p1).

<a id="mai"></a>
[6] Huajun Mai (2018). *Scanning Electrical Mobility Methods for Aerosol Characterization*. PhD thesis, California Institute of Technology. [doi:10.7907/9D4H-QS44](https://doi.org/10.7907/9D4H-QS44). Pp. 10, 18, 47–49, 51, 55, 57 and 60, Tables 3.1 and 3.2 and Figs. 3.4 and 3.7. Return to [the mean voltage](#theory-10.7.3-p4), [the peak spacing](#theory-10.7.3-p11), [up-scans and down-scans](#theory-10.7.3-p12), [classifier residence time](#theory-10.7.3-p22) or [the fitted losses](#theory-10.7.3-p26).
