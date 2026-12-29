---
theorySection: true
theorySymbols:
  q: local-particle-charge@theory-10.17.1-p2
  z: local-charge-number@theory-10.17.1-p2
  m: local-particle-mass-and-mobility-subscript@theory-10.17.1-p2
  U: local-voltage@theory-10.17.1-p3
  r: local-radius@theory-10.17.1-p3
  i: local-inner-subscript@theory-10.17.1-p3
  o: local-outer-subscript@theory-10.17.1-p3
  c: local-center-subscript@theory-10.17.1-p3
  ω: local-turning-speed@theory-10.17.1-p3
  R: local-mass-resolution@theory-10.17.1-p10
  B: local-mechanical-mobility@theory-10.17.1-p10
  L: local-cylinder-length@theory-10.17.1-p10
  Q: local-gas-flow@theory-10.17.1-p10
  π: local-circle-constant@theory-10.17.1-p10
  D: diameter@theory-10.17.1-p14
  x: local-mass-exponent@theory-10.17.1-p15
  P: local-peak-ratio@theory-10.17.1-p15
  β: local-dma-half-width@theory-10.17.1-p22
  k: local-mobility-to-mass-factor@theory-10.17.1-p28
  ρ: local-density@theory-10.17.1-p19
  V: local-volume@theory-10.17.2-p2
  v: local-volume-subscript@theory-10.17.2-p2
  p: local-particle-density-subscript@theory-10.17.2-p2
  φ: local-sealed-void-share@theory-10.17.2-p6
  a: local-aerodynamic-subscript@theory-10.17.2-p11
  C: local-slip-correction@theory-10.17.2-p13
  τ: local-response-time@theory-10.17.2-p13
  μ: local-air-viscosity@theory-10.17.2-p15
description: Weigh a particle by mass per charge, divide its mass by the volume of the sphere with the same mobility, and test what the resulting density can and cannot show.
---

# 10.17 Particle mass classifiers and effective density

<a id="theory-10.17"></a>
<a id="theory-10.17-fig1"></a>
![Under the question Which volume? stand an open, branched soot aggregate and a hollow sphere, each with a dashed circle of the same size. A few tips of the soot stand outside its circle. Both are labelled same mass, same drift, 265 kg/m³.](../../images/particle-mass-classifiers/toc.svg)

<a id="theory-10.17-p1"></a>
Which volume defines the reported density of a particle? The volume of a sphere that drifts through air as the particle does. Take a soot particle from a laboratory flame. Its **mobility diameter** is 250 nm, the diameter of the sphere that the same force pulls through the air at the same speed. A **mass classifier**, an instrument that lets particles with one ratio of mass to charge pass, shows that the particle weighs 2.17 fg (1 fg = 10⁻¹⁸ kg) [[1]](#song-2022 "Song et al. (2022) · Table 2, p. 3520 · Mass and mobility diameter of laboratory soot."). Divide this mass by the volume of the 250 nm sphere. The result is the **effective density**, 265 kg m⁻³, although soot material has about 1800 kg m⁻³. A hollow sphere of the same material can have the same mass and the same mobility diameter, and then it also has 265 kg m⁻³. The soot is measured and the hollow sphere is invented, but the number alone cannot tell us which of the two we have.

## Knowledge graph

<a id="theory-10.17-fig2"></a>
<img src="../../images/particle-mass-classifiers/graph.svg" width="510" alt="Map titled Which volume defines the reported density? From top to bottom: charged particles enter a DMA, which fixes charge times mobility: a mobility diameter of 250 nm if z is 1. They pass on to a mass classifier, which fixes mass per charge: 2.17 fg if z is 1. The charge number z affects both. If the second charge of a 415 nm particle is missed, 184 kg/m³ reads as 422. Two arrows lead to the largest box, effective density 265 kg/m³: the mass from the mass classifier, and the mobility volume, 8.2 × 10⁻²¹ m³, from the DMA. A further arrow leads from it to the aerodynamic diameter, predicted 97.6 nm and measured 95.9 nm. No arrow reaches a dashed box with the enclosed volume, material and sealed voids, between 1.2 and 8.2 × 10⁻²¹ m³ and not measured." />

<a id="theory-10.17-p2"></a>
Read the map from the top, first for the 250 nm soot. *Mobility* is the drift speed that a unit force gives to a particle, and small particles have more of it. A *DMA* (differential mobility analyzer) selects particles by their drift in an electric field, so it fixes the product of charge and mobility. The *Mass classifier* fixes the mass per charge. If the particle has one charge, the DMA gives its mobility diameter $D_m$ and the mass classifier its mass $m$. The *Effective density* in the largest box needs both. It is the mass divided by the *mobility volume*, the volume of the sphere with the same mobility. The two results also predict the *Aerodynamic diameter*, which describes how fast the particle settles and which another instrument can test. No arrow reaches the *Enclosed volume*, the material together with its sealed voids, because these instruments do not measure it. We can only [set limits](#theory-10.17.2-p8): the volume of the material, 1.2 × 10⁻²¹ m³ if its density is 1800 kg m⁻³, and the mobility volume.

<a id="theory-10.17-p3"></a>
The *Charge number* $z$ counts the elementary charges on the particle, and it affects both instruments. A soot particle with a mobility diameter of 415 nm has only half the mobility of our 250 nm soot. But with two charges the electric field pulls it twice as hard, so it passes the DMA at the same setting. Its effective density is 184 kg m⁻³. If we miss its second charge, we take half its mass and less than a quarter of its volume, and we report 422 kg m⁻³. So how can an instrument weigh 2.17 fg, and how do we find the charge?

<a id="theory-10.17.1"></a>
## 10.17.1 Mass selection and charge

<a id="theory-10.17.1-p1"></a>
[Section 10.16](single-particle-mass-spectra.md#theory-10.16.3-p57) had to assume a density and a shape to get from the size of a particle to its mass. A mass classifier weighs the particle instead. It balances two forces on a charged particle. The gas carries the particle along a narrow gap between two turning cylinders. A voltage between the cylinders pulls it inward, and the turning throws it outward. If the forces balance, the particle leaves at the far end. If its mass per charge is too high, it hits the outer cylinder, and if it is too low, the inner one. There are two types. In the **APM** (aerosol particle mass analyzer) both cylinders turn at the same speed. In the **CPMA** (centrifugal particle mass analyzer) the inner cylinder turns slightly faster [[2]](#sipkens-2023 "Sipkens et al. (2023) · §4.3 · Balance of forces, losses to the cylinders, and the two types.").

<a id="theory-10.17.1-fig1"></a>
<img src="../../images/particle-mass-classifiers/classifier.svg" width="510" alt="Two panels titled Two forces, one mass per charge. Panel a: cross-section of an inner and an outer cylinder that turn in the same direction. The inner one has the longer turning arrow. Air flows along the gap, into the page. On a positive particle in the gap, the electric force points inward and the centrifugal force outward. Panel b: the forces from the inner to the outer wall, divided by the force at the gap center. The electric force falls from 1.015 to 0.985. The centrifugal force rises from 0.985 to 1.015 in the APM and falls from 1.043 to 0.959 in the CPMA. Arrows below show the net force: to a wall in the APM, back to the center in the CPMA." />

**Figure 10.17.1.1.** A particle passes if the two forces balance. (a) The gap, schematic and not to scale. The symbols ⊗ mark flow into the page. (b) Calculated forces for radii of 100 and 103 mm. The outer cylinder of the CPMA turns at 0.945 times the speed of the inner one. The speed at the center of the gap is the same in both types.

### What does the mass classifier hold fixed?

<a id="theory-10.17.1-p2"></a>
It holds fixed the mass per charge. Let the particle have the mass $m$, in kg, and the charge $q=ze$, in C. The charge number $z$ counts the elementary charges, and $e$ = 1.602 × 10⁻¹⁹ C is one of them. We count $z$ as positive, because only the size of the charge matters here. The equations need $m$ in kg and diameters in m. In the text and the tables we give $m/z$ in fg per charge and diameters in nm.

<a id="theory-10.17.1-p3"></a>
Let $U$ be the voltage. The cylinders have the radii $r_i$ (inner) and $r_o$ (outer), and the center of the gap is at $r_c=(r_i+r_o)/2$. The gas at the center turns with the speed $\omega$, in rad/s. In a CPMA this is very nearly the mean of the two cylinder speeds. The electric field at the center is $U/[r_c\ln(r_o/r_i)]$. The electric force is $q$ times this field, and the centrifugal force is $m\omega^2r_c$. Set them equal and solve for $m/q$ [[3]](#gysel-2011 "Gysel et al. (2011) · Eq. 2, p. 2853 · Mass from voltage, speed and radii.").

<a id="theory-10.17.1-eq1"></a>
[Equation 10.17.1.1](#theory-10.17.1-eq1)

$$
\frac{qU}{r_c\ln(r_o/r_i)}=m\omega^2r_c,\qquad
\frac{m}{q}=\frac{U}{\omega^2r_c^2\ln(r_o/r_i)} .
$$

<a id="theory-10.17.1-p4"></a>
The right side holds only the voltage, the speed and the radii. The size, the shape and the density of the particle are not in it, and the gas is not in it either.

<a id="theory-10.17.1-p5"></a>
Now select our soot particle with one charge. In this section, measured values carry a citation, and calculations without one are ours. We use a published CPMA with radii of 100 and 103 mm and a length of 200 mm [[1]](#song-2022 "Song et al. (2022) · Table 1, p. 3517 · Radii, length and speed ratio of the CPMA."). We choose 1800 turns per minute for the gas at the center of the gap. The inner cylinder must then make about 1852.

- Speed: $\omega$ = 2π × 1800/60 = 188.5 rad/s.
- Geometry: $r_c$ = 0.1015 m, and ln(103/100) = 0.02956.
- Voltage: $U$ = 2.17 × 10⁻¹⁸ × 188.5² × 0.1015² × 0.02956 / (1.602 × 10⁻¹⁹) = 147 V.

The centrifugal force is then 368 times the weight of the particle.

<a id="theory-10.17.1-p6"></a>
A DMA holds another quantity fixed. In its electric field a particle drifts with a speed proportional to $zB$. Here $B$ is the [mechanical mobility](../properties/drag-inertia-settling.md#theory-3.3.1-p3), the drift speed per unit force. So the DMA fixes $zB$ and the mass classifier fixes $m/z$. The charge number is in both, and neither instrument shows it.

### Why does the inner cylinder turn faster?

<a id="theory-10.17.1-p7"></a>
It turns faster so that a particle a little off the center is pushed back. The table gives the values behind Figure 10.17.1.1b: both forces at the two walls, compared with the force at the center. In the CPMA column the gas between the cylinders turns as in the authors' equation [[1]](#song-2022 "Song et al. (2022) · Eq. 7, p. 3515, and Table 1, p. 3517 · Gas speed between the cylinders and speed ratio.").

| Place in the gap | Electric, inward | Centrifugal, APM | Centrifugal, CPMA |
| --- | ---: | ---: | ---: |
| Inner wall | 1.015 | 0.985 | 1.043 |
| Center | 1 | 1 | 1 |
| Outer wall | 0.985 | 1.015 | 0.959 |

<a id="theory-10.17.1-p8"></a>
Look at the outer wall. The electric force falls outward as $r_c/r$ and gives 101.5/103 = 0.985. In the APM the centrifugal force grows as $r/r_c$ and gives 103/101.5 = 1.015. It wins, and the particle moves further out. In the CPMA the gas turns more slowly near the outer cylinder. The centrifugal force is only 0.959, so the electric force wins and pulls the particle back.

<a id="theory-10.17.1-p9"></a>
An APM therefore loses some particles that have exactly the right mass per charge, above all when it is set to select sharply [[2]](#sipkens-2023 "Sipkens et al. (2023) · §4.3 · Loss of transmission in the APM and its solution."). The loss lowers the count. The set value of $m/z$ follows Equation 10.17.1.1 in both types.

### How narrow is the window?

<a id="theory-10.17.1-p10"></a>
Particles near the set value $(m/z)^*$ also pass, because they do not reach a wall before the gap ends. We call this range the **window**. The resolution $R$ is the set value divided by half the width of the window, so a large $R$ means a narrow window. Let $L$ be the length of the cylinders, $Q$ the gas flow in m³/s, $\pi$ the circle constant and $zB$ the product of charge number and mobility of the particle that passes. In $R$, the set value is in kg per charge. For a narrow gap [[1]](#song-2022 "Song et al. (2022) · Eqs. 16 and 17, p. 3515 · Resolution of the CPMA and limits of the mass."),

<a id="theory-10.17.1-eq2"></a>
[Equation 10.17.1.2](#theory-10.17.1-eq2)

$$
R=\frac{2\pi L r_c^2\omega^2}{Q}\,zB\left(\frac{m}{z}\right)^*,\qquad
\text{window: }\left(1\pm\frac{1}{R}\right)\left(\frac{m}{z}\right)^* .
$$

<a id="theory-10.17.1-p11"></a>
A particle that drifts more easily has a larger $zB$, reaches the wall sooner and so has a narrower window. In a simple picture of the CPMA, the share of particles that pass is 1 at the set value and falls in a straight line to 0 at both limits. This triangle is an approximation without diffusion, and it does not hold for the APM [[4]](#sipkens-2020 "Sipkens et al. (2020) · Supplement, Eqs. S11 and S47, pp. 5 and 14 · Resolution and triangular approximation."). Some authors give the inverse, a relative width, and also call it resolution. There a small number means a narrow window. State which one you use.

<a id="theory-10.17.1-p12"></a>
For our soot, $B$ = 3.96 × 10¹⁰ m/s per N in the [air of section 3.4](../properties/equivalent-diameters.md#theory-3.4.2-p1). We choose a flow of 0.3 L/min, which is 5.0 × 10⁻⁶ m³/s. With one charge, $R$ = 2π × 0.200 × 0.1015² × 188.5² × 3.96 × 10¹⁰ × 2.17 × 10⁻¹⁸ / (5.0 × 10⁻⁶) = 7.9.

| Turns per minute | $U$ (V) | $R$ | $1/R$ | Window (fg per charge) |
| ---: | ---: | ---: | ---: | ---: |
| 900 | 37 | 2.0 | 51% | 1.07 to 3.27 |
| 1800 | 147 | 7.9 | 13% | 1.90 to 2.44 |
| 3600 | 586 | 31.6 | 3.2% | 2.10 to 2.24 |

<a id="theory-10.17.1-p13"></a>
The percentages are parts of the set value. At twice the speed, the same mass needs four times the voltage and the window has a quarter of the width. The equation becomes too simple at the highest speed. There the finite gap makes the true window about ±4% wide. If the DMA setting, the speed and the flow stay the same, the half width in fg per charge is the same at every voltage, here 2.17/7.9 = 0.27.

### What does a second charge do?

<a id="theory-10.17.1-p14"></a>
It lets a larger particle through the DMA. Before the DMA, a [neutralizer](../properties/electrical-mobility.md#theory-3.6.1-p10) gives the particles a known mix of charges, and some get two. Let $D_1$ be the [mobility diameter](mobility-scans.md#theory-10.7.1-p3) of the particles that pass a DMA setting with one charge. A particle with two charges also passes if its mobility is half as large. We call its mobility diameter $D_2$, as in the [pair of section 3.6](../properties/electrical-mobility.md#theory-3.6.3-p7).

<a id="theory-10.17.1-p15"></a>
Its mass per charge is usually different. Suppose that the mass of one kind of particle grows as a power $x$ of the mobility diameter. Spheres of one density have $x$ = 3. The soot of our example has $x$ = 2.28, fitted from 80 to 250 nm [[1]](#song-2022 "Song et al. (2022) · §3.2 and Table 2, p. 3520 · Exponent of mass against mobility diameter."), as we expect if larger aggregates are more open. Let $m_1$ and $m_2$ be the masses of the particles with one and with two charges.

<a id="theory-10.17.1-eq3"></a>
[Equation 10.17.1.3](#theory-10.17.1-eq3)

$$
2B(D_2)=B(D_1),\qquad
P=\frac{m_2/2}{m_1}=\frac12\left(\frac{D_2}{D_1}\right)^x .
$$

<a id="theory-10.17.1-p16"></a>
The second expression is the **peak ratio** $P$. It says where the second peak stands when we step the voltage and count the particles that pass. The first program solves the equation for $D_2$ and prints the peak ratio.

```python
"""One mobility setting, two charges: what the mass classifier sees."""

from particula import particles
from scipy.optimize import brentq

viscosity, mean_free_path = 1.81e-5, 66e-9  # Pa s, m


def mobility(diameter):
    """Return speed per unit force in m/s per N for a sphere in nm."""
    radius = diameter * 0.5e-9  # m
    knudsen = particles.get_knudsen_number(mean_free_path, radius)
    slip = particles.get_cunningham_slip_correction(knudsen)
    return particles.get_aerodynamic_mobility(radius, slip, viscosity)


def mismatch(diameter, single):
    """Return zero where two charges drift as fast as one on `single`."""
    return 2 * mobility(diameter) / mobility(single) - 1


for single in [80.0, 250.0]:  # nm, mobility diameter at one charge
    double = brentq(mismatch, single, 2 * single, args=(single,))
    print(f"set {single:.0f} nm: two charges at {double:.1f} nm")
    for name, exponent in [("sphere", 3.0), ("soot", 2.28)]:
        ratio = (double / single) ** exponent / 2
        print(f"  {name}: mass per charge is {ratio:.2f} times as large")
```

<a id="theory-10.17.1-p17"></a>
It prints, for two DMA settings:

```text
set 80 nm: two charges at 119.6 nm
  sphere: mass per charge is 1.67 times as large
  soot: mass per charge is 1.25 times as large
set 250 nm: two charges at 415.3 nm
  sphere: mass per charge is 2.29 times as large
  soot: mass per charge is 1.59 times as large
```

Three more settings give the rest of this table.

| $D_1$ (nm) | $D_2$ (nm) | Peak ratio, spheres, $x$ = 3 | Peak ratio, soot, $x$ = 2.28 |
| ---: | ---: | ---: | ---: |
| 80 | 119.6 | 1.67 | 1.25 |
| 100 | 151.7 | 1.75 | 1.29 |
| 150 | 235.8 | 1.94 | 1.40 |
| 200 | 324.1 | 2.13 | 1.50 |
| 250 | 415.3 | 2.29 | 1.59 |

<a id="theory-10.17.1-p18"></a>
Now change our case. Keep the DMA at 250 nm and step the voltage of the mass classifier. Soot with one charge gives a peak at 2.17 fg per charge. If soot with two charges is present, it gives a second peak at 1.59 × 2.17 = 3.45 fg per charge, at a voltage of 1.59 × 147 = 233 V. This particle weighs 2 × 3.45 = 6.90 fg, and its mobility diameter is 415 nm. Its effective density is 6 × 6.90 × 10⁻¹⁸/[π × (415.3 × 10⁻⁹)³] = 184 kg m⁻³. The exponent was fitted only up to 250 nm, so this is an extrapolation.

<a id="theory-10.17.1-p19"></a>
Suppose we read this second peak as one charge. We then report 3.45 fg and 250 nm, or 422 kg m⁻³. That is 422/184 = 2.29 times too dense. Write $\rho_\text{read}$ for the density that we report and $\rho_\text{eff}$ for the effective density that the particle has.

<a id="theory-10.17.1-eq4"></a>
[Equation 10.17.1.4](#theory-10.17.1-eq4)

$$
\frac{\rho_\text{read}}{\rho_\text{eff}}
=\frac{(m_2/2)/D_1^3}{m_2/D_2^3}
=\frac12\left(\frac{D_2}{D_1}\right)^3 .
$$

<a id="theory-10.17.1-p20"></a>
The mass cancels, so the exponent $x$ is not in this error factor. The ratio $D_2/D_1$ always lies [between √2 and 2](../properties/electrical-mobility.md#theory-3.6.3-eq3). So we divide the mass by 2 but the volume by a number between 2.8 and 8, and the error factor lies between 1.4 and 4. A missed second charge always makes a particle look too dense.

### When does a second charge get through?

<a id="theory-10.17.1-p21"></a>
A window keeps the second charge out if the selected particles are large or compact, but not if they are small and open. This matters if the two classifiers are not scanned, but stay at one size and one mass to deliver equal particles to another instrument. To report a density we scan instead, and that case comes [next](#theory-10.17.1-p27).

<a id="theory-10.17.1-p22"></a>
A simple estimate shows the reason. The DMA has a window too. Let it pass values of $zB$ within a fraction $\beta$ of its set value. Without diffusion, $\beta$ is the sample flow divided by the flow of clean air [[1]](#song-2022 "Song et al. (2022) · Eqs. 3 and 4 with text, p. 3515 · Window of the DMA from the flow ratio."). We take $\beta$ = 0.1. At each size we choose the speed of the mass classifier so that $R$ = 8 for a particle with one charge at the set values. That is about 2650 turns per minute at 80 nm and 2000 at 200 nm.

<a id="theory-10.17.1-p23"></a>
Take soot at 80 nm. A particle with two charges at the center of the DMA window has a diameter of 119.6 nm, and it lies at 1.25 times the set value of the mass classifier. But the DMA also passes lighter ones, down to the diameter $D$ with $2B(D)=1.1B(D_1)$. This is 113.0 nm, and the mass per charge is then only $\frac12(113.0/80)^{2.28}$ = 1.10 times the set value. Does the mass classifier pass this particle? By Equation 10.17.1.2, a $zB$ that is 1.1 times as large raises $R$ from 8 to 8.8. So the mass classifier passes such particles up to 1 + 1/8.8 = 1.11 times its set value. Our particle at 1.10 gets through.

| $D_1$ (nm) | $m/z$ of the lightest soot with two charges, over $(m/z)^*$ | Estimate: below 1.11, so it passes? | Measured share with two charges |
| ---: | ---: | --- | ---: |
| 80 | 1.10 | Yes | 26.7 ± 3.0% |
| 100 | 1.13 | No | 17.6 ± 0.5% |
| 150 | 1.21 | No | 4.2 ± 1.1% |
| 200 | 1.28 | No | Only one peak, one charge |

<a id="theory-10.17.1-p24"></a>
The last column was measured with the soot of our example. Its percentages are shares of the number of particles behind both classifiers [[1]](#song-2022 "Song et al. (2022) · Table 3 and text, p. 3521 · Number fractions by charge behind the DMA and CPMA."). They also depend on the sizes in the sample and on the neutralizer. An aerodynamic classifier behind the two instruments counted them, as [explained below](#theory-10.17.2-p24).

<a id="theory-10.17.1-p25"></a>
At 100 and 150 nm the estimate is too optimistic: it excludes particles with two charges, but they were measured. The authors' own calculation already expects them at 100 nm, but we could not reproduce it from their equation and their stated values. For 150 nm they suggest diffusion [[1]](#song-2022 "Song et al. (2022) · §3.2, pp. 3520–3521 · Expected and measured second charges, and diffusion."), which our estimate leaves out. So do not trust a calculated window alone. Count the charges behind it.

<a id="theory-10.17.1-p26"></a>
Compact spheres are safer. In the same estimate their lightest particle with two charges lies at 1.41 times the set value at 80 nm, and at 1.73 times at 200 nm. Both are far outside the window. The limit of 1.11 belongs to $R$ = 8. With $R$ = 4.2, our value at 100 nm and 1800 turns per minute, it is 1.22, and more soot passes.

### Does a scan show two separate peaks?

<a id="theory-10.17.1-p27"></a>
Yes, if the particles are large or compact. The peaks of small, open particles often overlap. Now we do step the voltage. The first peak belongs to one charge, and the second stands at $P$ times its $m/z$. Both peaks have a width, and if they overlap, a small second peak can hide in the side of the first.

<a id="theory-10.17.1-p28"></a>
Two things make the peaks wide. The first is the mass classifier. It adds $1/R$ to each side of the first peak, if we measure in units of the $m/z$ of this peak. It adds the same width to the second peak, because the half width in fg per charge [does not change with the voltage](#theory-10.17.1-p13). Here $R$ belongs to the first peak.

<a id="theory-10.17.1-p29"></a>
The second is the DMA. It passes particles a little larger and smaller than the center of its window, and these have another mass. A change of $zB$ by the fraction $\beta$ changes $m/z$ by a fraction of about $k\beta$. So the DMA adds $k\beta$ to each side of the first peak and $k\beta P$ to each side of the second. The peaks stay apart if the two sides that face each other fit into the distance $P-1$.

<a id="theory-10.17.1-eq5"></a>
[Equation 10.17.1.5](#theory-10.17.1-eq5)

$$
\frac{2}{R}+k\beta\,(1+P)<P-1 .
$$

<a id="theory-10.17.1-p30"></a>
To find $k$, increase the diameter by 1% and see by how many percent $B$ falls. Divide $x$ by this number. For our soot at 415 nm, $B$ falls by 1.28%, so $k$ = 2.28/1.28 = 1.78. The factor grows with size. We take it at $D_2$, the larger diameter, so that the test is on the safe side. The table shows what our soot needs.

| $D_1$ (nm) | $P-1$ | $k$ at $D_2$ | $R$ needed, $\beta$ = 0.1 | $R$ needed, $\beta$ = 0.05 | $R$ at 1800 turns per minute |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 0.25 | 1.38 | none | 22 | 3.7 |
| 100 | 0.29 | 1.44 | none | 16 | 4.2 |
| 150 | 0.40 | 1.58 | 90 | 10 | 5.2 |
| 200 | 0.50 | 1.69 | 26 | 7 | 6.5 |
| 250 | 0.59 | 1.78 | 16 | 6 | 7.9 |

<a id="theory-10.17.1-p31"></a>
“None” means that no $R$ is large enough for this test. At 80 and 100 nm, a DMA window of ±10% alone makes the peaks touch. The 90 at 150 nm is out of reach as well, because the finite gap of this mass classifier always lets about ±3% pass. So make the window of the DMA narrower first, by using more clean air for the same sample flow, and then raise the speed.

<a id="theory-10.17.1-p32"></a>
The test is strict in one way, because not even the edges of the peaks may touch. If only the edges touch, a scan can still show two clear maxima, and we can read their positions. But a small second peak is then easy to miss. In another way the test is too kind, because it leaves out diffusion and, at large $R$, the finite gap. So a setting that only just passes still needs a count of the charges.

<a id="theory-10.17.1-p33"></a>
We can now weigh a particle, if we know its charge. Which volume do we divide by?

<a id="theory-10.17.2"></a>
## 10.17.2 Tandem classification and equivalent volume

<a id="theory-10.17.2-p1"></a>
Two instruments in a row, here a DMA and a mass classifier, are called a **tandem**. If we know the charge number, the tandem gives the pair $m$ and $D_m$. Here $D_m$ is the [mobility diameter](../properties/equivalent-diameters.md#theory-3.4.2-p10), which is $D_1$ for one charge and $D_2$ for two. The tandem does not measure a volume. We must choose one.

### Which volume is in the density?

<a id="theory-10.17.2-p2"></a>
Three volumes are possible, and each gives its own density. The **mobility volume** $V_m$ is the volume of the sphere with the diameter $D_m$. The particle does not fill this sphere. The **enclosed volume** $V_v$ is the material together with all voids that are sealed off from the gas. It defines the [volume-equivalent diameter](../properties/equivalent-diameters.md#theory-3.4.1-p2) $D_v$ [[5]](#decarlo-2004 "DeCarlo et al. (2004) · p. 1187, Eq. 5 · Enclosed volume with isolated internal spaces."). The **material volume** $V_\text{mat}$ is the solid or liquid alone. The three densities are the effective density $\rho_\text{eff}$, the particle density $\rho_p$ and the material density $\rho_\text{mat}$.

<a id="theory-10.17.2-eq1"></a>
[Equation 10.17.2.1](#theory-10.17.2-eq1)

$$
\begin{aligned}
\rho_\text{eff}&=\frac{m}{V_m}=\frac{6m}{\pi D_m^3},\\
\rho_p&=\frac{m}{V_v}=\frac{6m}{\pi D_v^3},\\
\rho_\text{mat}&=\frac{m}{V_\text{mat}} .
\end{aligned}
$$

<a id="theory-10.17.2-p3"></a>
For our soot, $V_m$ = π × (250 × 10⁻⁹)³/6 = 8.18 × 10⁻²¹ m³, and $\rho_\text{eff}$ = 2.17 × 10⁻¹⁸/(8.18 × 10⁻²¹) = 265 kg m⁻³. The other two volumes need more information. We take $\rho_\text{mat}$ = 1800 kg m⁻³, a common older value. A 2023 review recommends 1860 and gives an uncertainty of about 100 kg m⁻³ [[2]](#sipkens-2023 "Sipkens et al. (2023) · Table 1 with notes a and b · Material density of soot."). Then $V_\text{mat}$ = 2.17 × 10⁻¹⁸/1800 = 1.21 × 10⁻²¹ m³.

<a id="theory-10.17.2-fig1"></a>
<img src="../../images/particle-mass-classifiers/volumes.svg" width="510" alt="Three columns titled One mobility, three volumes. Each particle has a dashed circle of the same size. The compact sphere is all material, 14.73 fg. The open soot has branches with gas between them, and a few tips stand outside the circle, 2.17 fg. The hollow sphere has a thin wall around a sealed void, 2.17 fg. Below, in kg/m³: effective density, mass / mobility volume, 1800, 265 and 265. Particle density, mass / enclosed volume, 1800, 1800 and 265. Material density, mass / material volume, 1800, 1800 and 1800." />

**Figure 10.17.2.1.** Three particles with one mobility diameter of 250 nm. The dashed circle is the mobility volume, which defines the effective density. The drag sets its size. It is not drawn around the particle, so a few tips of the soot stand outside it. The spheres fill it, and the small gap is drawn only to show the circle. Both spheres are invented. For the soot, $m$ and $D_m$ are measured, we assume no sealed voids, and the branches are not to scale.

| Particle | $m$ (fg) | $V_m$ | $V_v$ | $V_\text{mat}$ | $\rho_\text{eff}$ | $\rho_p$ | $\rho_\text{mat}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact sphere | 14.73 | 8.18 | 8.18 | 8.18 | 1800 | 1800 | 1800 |
| Soot, $\varphi$ = 0 | 2.17 | 8.18 | 1.21 | 1.21 | 265 | 1800 | 1800 |
| Hollow sphere | 2.17 | 8.18 | 8.18 | 1.21 | 265 | 265 | 1800 |

Volumes are in 10⁻²¹ m³ and densities in kg m⁻³. The share of sealed voids in the enclosed volume is $\varphi$, which we take as 0 for the soot.

<a id="theory-10.17.2-p4"></a>
The last two rows, shown on the right of Figure 10.17.2.1, are the central result of this section. The hollow sphere encloses 8.18/1.21 = 6.8 times as much volume as the soot, but both have the same $m$, $D_m$ and $\rho_\text{eff}$. Its wall is 6.5 nm thick, and 85% of its enclosed volume is a sealed void.

<a id="theory-10.17.2-p5"></a>
The name “effective density” has other meanings too. One is $\rho_0D_{va}/D_m$, with the [vacuum aerodynamic diameter](aerosol-mass-spectrometry.md#theory-10.15.1-p3) $D_{va}$ and the reference density $\rho_0$ = 1000 kg m⁻³ [[6]](#canagaratna-2007 "Canagaratna et al. (2007) · Eq. 8, p. 204 · Effective density from vacuum aerodynamic and mobility diameters."). It equals ours for a compact sphere and can differ for other shapes. In Particula, `ParticleData.effective_density` is the [mass divided by the material volume](../../guide/data-model/ownership.md), which is 1800 kg m⁻³ for our soot. So always give the definition with the number.

### Can the density change without new material?

<a id="theory-10.17.2-p6"></a>
Yes. The effective density is the material density times two factors. The material fills the share $1-\varphi$ of $V_v$, so $m=\rho_\text{mat}(1-\varphi)V_v$. Divide by $V_m$.

<a id="theory-10.17.2-eq2"></a>
[Equation 10.17.2.2](#theory-10.17.2-eq2)

$$
\rho_\text{eff}=\rho_\text{mat}\,(1-\varphi)\left(\frac{D_v}{D_m}\right)^3 .
$$

<a id="theory-10.17.2-p7"></a>
The first factor describes sealed voids, and the second an open shape. For our soot they give 1800 × 1 × (132/250)³ = 265 kg m⁻³. For the hollow sphere they give 1800 × 0.147 × 1 = 265 kg m⁻³. One measured number cannot separate two factors.

<a id="theory-10.17.2-p8"></a>
We can still set limits. The enclosed volume is at least the material volume, 1.2 × 10⁻²¹ m³ for 1800 kg m⁻³. If the material density is anywhere in the range 1860 ± 100 kg m⁻³, this lower limit lies between 1.1 and 1.2. The enclosed volume is at most the mobility volume, 8.2 × 10⁻²¹ m³, if the particle has at least as much drag as a sphere of the same enclosed volume. We assume this. It holds for ordinary irregular particles, averaged over all orientations. These limits take $m$ and $D_m$ as exact. An image can show whether the particle is open or a closed sphere. The tandem cannot.

<a id="theory-10.17.2-p9"></a>
The second factor can change in the air. In one study, water condensed on open soot and was then removed again. The particles collapsed into a more compact form. The fitted relations of that study give a mobility diameter of 186 nm for open soot of 1 fg, and 142 nm for collapsed soot of the same mass [[7]](#radney-2014 "Radney et al. (2014) · pp. 3170–3171 and Table 2, p. 3172 · Collapse of soot after water uptake, and diameters at 1 fg.").

<a id="theory-10.17.2-p10"></a>
The effective density rises from 297 to 667 kg m⁻³, by the factor (186/142)³ = 2.25. The mass is the same in both, so the whole factor comes from the mobility diameter. A higher effective density alone therefore does not prove that something condensed on a particle, and it does not prove a new material. Weigh the same particles before and after the change. Oil that fills the gaps of our soot raises both the density and the mass. Collapse raises only the density. Two samples at the same DMA setting cannot show this. There $D_m$ is fixed, so the denser particles are always the heavier ones, with or without oil.

### Can the aerodynamic diameter find the volume?

<a id="theory-10.17.2-p11"></a>
No, but it is a good test of the measurement. The [aerodynamic diameter](../properties/equivalent-diameters.md#theory-3.4.2-p1) $D_a$ belongs to a sphere with the density $\rho_0$ = 1000 kg m⁻³ that settles as fast as the particle. An aerodynamic aerosol classifier (**AAC**) measures it without an electric field, so the particles need no known charge [[1]](#song-2022 "Song et al. (2022) · §2.1.3, p. 3516, and §3.1.2, p. 3518 · Classification by response time, without a neutralizer."). See [how a flight time gives this diameter](aerodynamic-time-of-flight.md#theory-10.8.1).

<a id="theory-10.17.2-p12"></a>
We can predict $D_a$ from $m$ and $D_m$ alone. The settling speed is the acceleration of gravity times the [response time](../properties/drag-inertia-settling.md#theory-3.3.2-p2). The response time says how fast a particle follows a change of the air velocity. So two particles that settle equally fast have equal response times.

<a id="theory-10.17.2-p13"></a>
The response time is $\tau=mB$, the mass times the mobility. The tandem gives the mass, and $D_m$ gives the mobility. The gas slips past a small particle, so the drag is lower than in a continuous fluid. The [slip correction](../properties/drag-inertia-settling.md#theory-3.3.1-eq1) $C$ is the factor by which it is lower, 1.69 at 250 nm and more for smaller particles. Equal response times give the next equation [[1]](#song-2022 "Song et al. (2022) · Eq. 18, p. 3516, and Eq. 22, p. 3517 · Response time, and the relation of the three diameters and the mass.").

<a id="theory-10.17.2-eq3"></a>
[Equation 10.17.2.3](#theory-10.17.2-eq3)

$$
\rho_0D_a^2C(D_a)=\frac{6m\,C(D_m)}{\pi D_m}=\rho_\text{eff}D_m^2C(D_m) .
$$

<a id="theory-10.17.2-p14"></a>
The middle expression holds only $m$ and $D_m$. The enclosed volume, the material density and the shape are not in it. So a $D_a$ measured in the same air cannot give us the enclosed volume. But with $D_m$ it gives the effective density without a mass: solve the outer two parts for $\rho_\text{eff}$. This is the route “DMA + AAC” in Figure 10.17.2.2.

<details class="theory-proof">
<summary>Show full derivation · From equal response times to the aerodynamic diameter</summary>

<a id="theory-10.17.2-p15"></a>
Let $\mu$ be the viscosity of the air. The mobility of the particle is $C(D_m)/(3\pi\mu D_m)$, by the definition of $D_m$. The reference sphere has the mass $\rho_0\pi D_a^3/6$ and its own mobility.

<a id="theory-10.17.2-eq4" tabindex="-1"></a>
[Equation 10.17.2.4](#theory-10.17.2-eq4) · The same response time for the sphere and the particle

$$
\begin{aligned}
\tau&=\frac{\rho_0\pi D_a^3}{6}\,\frac{C(D_a)}{3\pi\mu D_a}
=\frac{\rho_0D_a^2C(D_a)}{18\mu},\\
\tau&=m\,\frac{C(D_m)}{3\pi\mu D_m},\\
\rho_0D_a^2C(D_a)&=\frac{6m\,C(D_m)}{\pi D_m} .
\end{aligned}
$$

<a id="theory-10.17.2-p16"></a>
The last line follows when we set the first two equal and multiply by $18\mu$. Put $m=\rho_\text{eff}\pi D_m^3/6$ into it to get the last part of [Equation 10.17.2.3](#theory-10.17.2-eq3). The left side grows steadily with $D_a$, so there is one solution. The derivation needs the same air in both instruments, slow flow around the particle, and the same average orientation of the particle.

</details>

<a id="theory-10.17.2-p17"></a>
For our soot, $C(D_m)$ = 1.69. The right side is 265 × 250² × 1.69 = 2.80 × 10⁷ in units of kg m⁻³ × nm². The slip correction of the unknown $D_a$ is on the left, so we try values. At $D_a$ = 97.6 nm, $C$ = 2.94 and the left side is 1000 × 97.6² × 2.94 = 2.80 × 10⁷. The second program finds this value for all three particles.

```python
"""One mobility diameter, three particles: density, volume, settling match."""

from particula import particles
from scipy.constants import pi
from scipy.optimize import brentq

viscosity, mean_free_path = 1.81e-5, 66e-9  # Pa s, m
mobility_diameter = 250.0  # nm
reference_density = 1000.0  # kg/m^3


def mobility(diameter):
    """Return speed per unit force in m/s per N for a sphere in nm."""
    radius = diameter * 0.5e-9  # m
    knudsen = particles.get_knudsen_number(mean_free_path, radius)
    slip = particles.get_cunningham_slip_correction(knudsen)
    return particles.get_aerodynamic_mobility(radius, slip, viscosity)


def mismatch(diameter, mass):
    """Compare mass times mobility of a reference sphere and the particle."""
    sphere_mass = reference_density * pi / 6e9 * diameter**3  # fg
    product = mass * mobility(mobility_diameter)
    return sphere_mass * mobility(diameter) / product - 1


# mass in fg, density of material plus sealed voids in kg/m^3
cases = [("compact", 14.73, 1800), ("soot", 2.17, 1800), ("hollow", 2.17, 265)]
for name, mass, particle_density in cases:
    density = 6e9 * mass / (pi * mobility_diameter**3)  # kg/m^3
    enclosed = (6e9 * mass / (pi * particle_density)) ** (1 / 3)  # nm
    aerodynamic = brentq(mismatch, 1, 10_000, args=(mass,))  # nm
    print(
        f"{name}: {density:.0f} kg/m^3, {enclosed:.0f} and {aerodynamic:.1f} nm"
    )
```

<a id="theory-10.17.2-p18"></a>
It prints the effective density, then $D_v$ and $D_a$. The third column of `cases` is the particle density, and only $D_v$ uses it.

```text
compact: 1800 kg/m^3, 250 and 359.9 nm
soot: 265 kg/m^3, 132 and 97.6 nm
hollow: 265 kg/m^3, 250 and 97.6 nm
```

<a id="theory-10.17.2-p19"></a>
The soot and the hollow sphere have different $D_v$ and the same $D_a$, 97.6 nm. The AAC measured 95.9 ± 0.9 nm for this soot. This value was not used to find the mass. The table compares all five sizes [[1]](#song-2022 "Song et al. (2022) · Table 2, p. 3520 · Mass and aerodynamic diameter at five mobility diameters."). The predictions are our calculation from the measured $m$ and $D_m$.

| $D_m$ (nm) | $m$ (fg) | $D_a$ predicted (nm) | $D_a$ measured (nm) | Predicted above measured |
| ---: | ---: | ---: | ---: | ---: |
| 80 | 0.16 ± 0.01 | 51.7 | 48.2 ± 0.3 | 7.3% |
| 100 | 0.27 ± 0.01 | 58.1 | 54.8 ± 0.3 | 6.0% |
| 150 | 0.66 ± 0.07 | 69.9 | 67.8 ± 0.3 | 3.1% |
| 200 | 1.28 ± 0.10 | 83.3 | 82.1 ± 0.6 | 1.5% |
| 250 | 2.17 ± 0.16 | 97.6 | 95.9 ± 0.9 | 1.8% |

<a id="theory-10.17.2-p20"></a>
The two routes agree within 8% of the measured diameter, but every prediction is too high. Random errors would usually give both signs, and an error that enters both routes in the same way would cancel. So one route probably has an error of its own, with the same sign at all sizes. The ± values in the table cannot show such an error, because they are standard deviations of repeated measurements.

<a id="theory-10.17.2-p21"></a>
Several errors have about the right size. The authors tested both instruments with latex spheres, plastic spheres of known size and density. There $D_a$ deviated by 5.14% and the mass by 2.75% [[1]](#song-2022 "Song et al. (2022) · §2.2, p. 3516, and §3.2, p. 3520 · Deviations for latex, and meaning of the uncertainties."). The deviation in $D_a$ alone could cover the three larger sizes, but not 7.3 and 6.0% at 80 and 100 nm. A mobility diameter that is 3% too small would raise the prediction by 3.5% at 250 nm and by 4.8% at 80 nm. The slip correction matters less. Another common formula lowers the five differences by 0.4 to 0.8 percentage points. The data cannot tell us which of these errors is the cause.

<a id="theory-10.17.2-p22"></a>
What can this test find? It can find a wrong mass or a wrong mobility. If a wrong mobility makes $D_m$ 3% too large, $\rho_\text{eff}$ is about 8% too low, and the predicted $D_a$ is only about 3% too low at 250 nm. A wrong slip correction is harder to find. It enters $D_m$, and it also enters $D_a$ when the AAC turns the response time into a diameter. If both use the same wrong formula, the two response times still agree, and the error stays hidden.

<a id="theory-10.17.2-p23"></a>
It cannot find a missed second charge if we compare one mass peak with its own $D_a$. The two set values give $(m/z)\times(zB)=mB$, and $z$ cancels. The soot with two charges has $D_a$ = 138.7 nm. The wrong pair of 3.45 fg and 250 nm also predicts 138.7 nm. The test agrees, and the density is still too high by the factor 2.29.

<a id="theory-10.17.2-p24"></a>
An AAC can still count the charges if the DMA and the mass classifier stay fixed. The particles with two charges that get through do not have the set values. They pass at the edges of both windows, so their response time is longer. At the settings of 80 nm and 0.16 fg, the AAC showed three peaks, at 53.9, 60.6 and 70.9 nm, for one, two and three charges [[1]](#song-2022 "Song et al. (2022) · §3.2, pp. 3520–3521 · Three aerodynamic peaks behind fixed classifiers."). The first value is higher than the 48.2 nm in the table above, which was measured without the mass classifier. The pages that we read do not explain the difference. Our lightest soot with two charges, 113.0 nm and 0.35 fg, should show an aerodynamic diameter of 60.9 nm by Equation 10.17.2.3. That is close to the measured 60.6 nm. This is how the [shares above](#theory-10.17.1-p24) were counted.

### What can a latex sphere test?

<a id="theory-10.17.2-p25"></a>
It tests the DMA and the mass classifier together, for a compact sphere with one charge. The material density of latex is known, 1050 kg m⁻³. In a study by two laboratories, the DMA with an APM or a CPMA always gave a value within 10% of it. The diameter of the latex was itself uncertain by about 3% [[3]](#gysel-2011 "Gysel et al. (2011) · p. 2853 · Latex within 10% of 1050 kg/m³, and uncertainty of the latex diameter.").

<a id="theory-10.17.2-p26"></a>
The diameter alone can explain most of the 10%. It enters as a cube, and 1.03³ = 1.09. So a 3% error in the diameter gives an error of 9% in the density. The [choice of the slip correction](../../guide/processes/psl-mobility.md) shifts the diameter as well, by about 1% near 100 nm.

<a id="theory-10.17.2-p27"></a>
A latex sphere of 250 nm weighs 1050 kg m⁻³ × 8.18 × 10⁻²¹ m³ = 8.59 fg. If the DMA shows 250 nm at its highest count and the mass peak stands at 8.59 fg, the ratio $m/D_m^3$ is right. This does not test the charge of the sample particles. It also does not show whether they collapse or evaporate on the way.

### What if mass and diameter are both uncertain?

<a id="theory-10.17.2-p28"></a>
Then calculate all combinations. The mass of our soot is 2.17 ± 0.16 fg, which is ±7.4% of the mass. This error is random. For the diameter we choose ±3%, as for the latex above. This error is shared by all sizes. The table gives $\rho_\text{eff}$ in kg m⁻³.

| | $D_m$ = 242.5 nm (−3%) | $D_m$ = 250 nm | $D_m$ = 257.5 nm (+3%) |
| --- | ---: | ---: | ---: |
| $m$ = 2.01 fg | 269 | 246 | 225 |
| $m$ = 2.17 fg | 291 | 265 | 243 |
| $m$ = 2.33 fg | 312 | 285 | 261 |

<a id="theory-10.17.2-p29"></a>
The mass alone gives 246 to 285, and the diameter alone 243 to 291. Together they give 225 to 312. With more repeats we know the mean mass better, but the error of the diameter stays as it is. So report the two parts separately.

### What does soot in air look like?

<a id="theory-10.17.2-p30"></a>
At one size there can be two groups with very different densities. In the winter of 2012, a DMA and an APM measured particles at a street in Copenhagen. At 250 nm, open soot had 390 ± 40 kg m⁻³ and dense particles had 1420 ± 110 kg m⁻³. The soot was 47 ± 35% of the number of particles at this size [[8]](#rissler-2014 "Rissler et al. (2014) · Table 1, p. 6304, and pp. 6301 and 6303 · Season, two groups of particles, and their densities at 250 nm."). No particles were seen between the groups. The ± values here are standard deviations over time.

<a id="theory-10.17.2-p31"></a>
One average hides both groups. The mean over all particles is 0.47 × 390 + 0.53 × 1420 = 936 kg m⁻³, and hardly any particle has this density. So keep each peak separate.

<a id="theory-10.17.2-fig2"></a>
<img src="../../images/particle-mass-classifiers/density.svg" width="510" alt="Effective density against mobility diameter on logarithmic axes, 50 to 400 nm. Laboratory soot, filled circles from a DMA with a mass classifier, falls from 597 kg/m³ at 80 nm to 265 at 250 nm. Open squares from a DMA with an AAC lie a little lower at every size. A gray line with a band of a factor of 1.2, one geometric standard deviation, shows typical fresh soot. In street air the soot group, triangles, falls from 780 at 75 nm to 310 at 350 nm. The dense group, diamonds, stays between 1300 and 1460. Dashed lines mark latex at 1050 and soot material at 1800, chosen." />

**Figure 10.17.2.2.** The effective density of soot falls with size, far below that of its material. The dense group shows no such fall. Error bars are standard deviations, of repeats for the laboratory soot and over time for the street air of Copenhagen. The open squares are moved to the right to be visible, and their error bars are smaller than the symbols. The street values at 50 nm are left out, because the two groups were not resolved there.

<a id="theory-10.17.2-p32"></a>
Fresh soot from many flames and engines follows $\rho_\text{eff}$ = 510 kg m⁻³ × $(D_m/100\text{ nm})^{-0.52}$, the gray line in Figure 10.17.2.2. The measurements scatter around this line by a factor of about 1.2, one geometric standard deviation [[9]](#olfert-2019 "Olfert and Rogak (2019) · Supplement, pp. 1–2 and Fig. S1 · Fit to fresh soot and scatter of the data."). At 250 nm it gives 317 kg m⁻³. Our soot, with 265, is about one standard deviation below the line, because 317/1.2 = 264. Soot does not have one effective density, so always give the mobility diameter with it.

<a id="theory-10.17.2-p33"></a>
The Copenhagen study did not remove particles with two charges, so its mobility diameters are those for one charge. It estimated their share as 13 ± 4% of the particles, and the effect on the mass as less than 5% [[8]](#rissler-2014 "Rissler et al. (2014) · p. 6302 · Estimated second charges.").

### How do we report an effective density?

<a id="theory-10.17.2-p34"></a>
Work in three stages: test the instruments, find the charge of every peak, then calculate. Use kg and m in the formulas. The brackets at the end of a step hold the numbers of our soot at 250 nm, with a second peak that we add to the scan.

**Stage 1. Test the instruments with latex.**

1. Take latex spheres with a certified diameter, close to the sizes of your sample. Step the DMA and find the count peak nearest to this diameter. Keep the DMA there. Let $D_1$ be the diameter that the DMA shows, and write down how far it is from the certificate.
2. Step the voltage $U$ of the mass classifier at a fixed speed. Convert the voltage of the highest count to mass per charge, $m/z=eU/[\omega^2r_c^2\ln(r_o/r_i)]$, with the speed $\omega$ at the center of the gap.
3. Calculate $6(m/z)/(\pi D_1^3)$ and compare it with 1050 kg m⁻³. If it is more than about 10% away, find the cause first.

**Stage 2. Find the charge of every peak.**

4. Set the DMA to a size $D_1$ of the sample. Choose a speed at which all peaks lie within the voltage range of the mass classifier. Half the speed needs a quarter of the voltage. Step the voltage and convert every peak as in step 2. [250 nm. Peaks at 147 and 233 V, or 2.17 and 3.45 fg per charge.]
5. Find $D_2$ from $2B(D_2)=B(D_1)$, as in the [first program](#theory-10.17.1-p16). Calculate the peak ratio $P$ from [Equation 10.17.1.3](#theory-10.17.1-eq3). Start with $x$ = 3 for compact particles or 2.3 for open soot. [415 nm, $P$ = 1.61.]
6. Calculate the left side of [Equation 10.17.1.5](#theory-10.17.1-eq5) and compare it with $P-1$. Take $R$ from [Equation 10.17.1.2](#theory-10.17.1-eq2) for the lightest peak, with $zB=B(D_1)$. Take $\beta$ from the flows of the DMA, and $k$ [as above](#theory-10.17.1-p30) at $D_2$. [$P-1$ = 0.61, $R$ = 7.9, $k$ = 1.8. For $\beta$ = 0.1, 0.25 + 0.47 = 0.72 is larger, so the test fails. For $\beta$ = 0.05, 0.25 + 0.23 = 0.48 is smaller, so it passes.]
7. If the test fails, make the DMA window narrower, then raise the speed, and return to step 4. If you cannot, look at the scan. With two clear maxima, go on. With only one, count the charges with an AAC, or report the size as unresolved.
8. Repeat steps 4 to 7 at several sizes. Fit $m/z\propto D_1^x$ to the lightest peaks of all resolved sizes. Then repeat steps 5 and 6 with this $x$. If a size now fails, treat it as in step 7. [$x$ = 2.28, $P$ = 1.59.]
9. Read the charge of each peak from the table. A position fits if it agrees within the errors of both peaks. For three charges, find $D_3$ from $3B(D_3)=B(D_1)$ and use the ratio $\frac13(D_3/D_1)^x$. The second and the third peak can still overlap, because the test compares only the first two.

| Position of the peak | Our soot | Possible readings |
| --- | ---: | --- |
| The lightest peak | 2.17 | One charge. Or two, if the sample has few particles of the size $D_1$ and many of the size $D_2$ |
| The lightest peak times $P$ | 3.45 | Two charges, same kind of particle. Or one charge, denser particle |
| The lightest peak times the ratio for three charges | none, it would be 4.79 | Three charges, if the peak for two is there too. Or one charge, denser particle |
| Any other position | none | Another kind of particle, with one or two charges. Repeat steps 5 to 9 with this peak as the lightest one |

10. If a peak has more than one reading, add a second neutralizer between the DMA and the mass classifier. Leave the DMA as it is. Step the voltage around twice the voltage of this peak, with and without this neutralizer. If the peak may have three charges, step it around 1.5 and 3 times the voltage instead. A new peak shows that some of the particles had more than one charge and lost at least one. If another peak already stands there, look for a higher count. A particle that had only one cannot move to a higher $m/z$. If no new peak appears and no count rises, although enough particles are counted to see it, read the peak as one charge. [Around 466 V for the peak at 233 V.]

**Stage 3. Calculate and report.**

11. Calculate the mass $m=z\times(m/z)$. The mobility diameter $D_m$ is $D_1$ if $z$ = 1, $D_2$ if $z$ = 2 and $D_3$ if $z$ = 3.
12. Calculate $\rho_\text{eff}=6m/(\pi D_m^3)$ for each peak. Do not average over peaks.
13. Repeat step 12 with the lowest and the highest likely $m$ and $D_m$, in all combinations. The difference from step 1 and the uncertainty of the certificate set the range of $D_m$.
14. If you have an AAC, compare the measured $D_a$ with [Equation 10.17.2.3](#theory-10.17.2-eq3). A large difference points to a wrong mass or mobility. Agreement does not confirm the charge.
15. Report $\rho_\text{eff}$ with its definition, $D_m$, the charge number and how you found it, $R$ and $\beta$, the latex results of steps 1 and 3, and the state and humidity of the gas.

<a id="theory-10.17.2-p35"></a>
The lightest peak needs step 10 if we do not know the sizes in the sample. Suppose that another sample holds only soot near 415 nm, and that this soot is more open than ours. A single peak at 2.17 fg per charge then belongs to particles of 4.34 fg with two charges, and their effective density is 116 kg m⁻³. We would report 265. The latex test and the AAC would both agree with us.

<a id="theory-10.17.2-p36"></a>
Step 10 has two limits. The new peak shows that particles with two charges are present, but denser particles with one charge can hide in the old peak. If the sample can contain them, report both readings. The other limit is a third charge. Our soot with three charges would be 573 nm in diameter and give a peak at 4.79 fg per charge. Such a particle can lose one charge or two, so its new peaks stand at 1.5 and 3 times this value. The first of them, at 7.18 fg per charge, is close to the 6.90 of our test. So look for a peak at 4.79 before you use step 10. If it is there, a new peak near 7 does not prove that the peak at 3.45 has two charges.

<a id="theory-10.17.2-p37"></a>
Equation 10.17.1.2 is for a CPMA. By our own calculation without diffusion, an APM has nearly the same limits up to about $R$ = 15, but fewer particles between them pass. So step 6 works for both types.

<a id="theory-10.17.2-p38"></a>
Now run stage 3 on the measured soot. We cannot repeat stage 2, because the pages that we read do not give the turning speeds. The study reads its peak at 250 nm as one charge, and we do the same. Then $\rho_\text{eff}$ = 265 kg m⁻³. Step 13 gives 225 to 312 kg m⁻³, and step 14 compares the predicted 97.6 nm with the measured 95.9 nm.

<a id="theory-10.17.2-p39"></a>
Our added second peak at 3.45 fg per charge has two readings. With $z$ = 2 it means 6.90 fg, 415 nm and 184 kg m⁻³. With $z$ = 1 it means 3.45 fg, 250 nm and 422 kg m⁻³. Add the errors of ±7.4% in mass and ±3% in diameter. The first reading becomes 156 to 217 kg m⁻³, and the second 357 to 496 kg m⁻³. The ranges do not overlap, so step 10 is worth the effort.

<a id="theory-10.17.2-p40"></a>
A report for our soot can read: “The effective density, defined as mass divided by the volume of the mobility sphere, is 265 kg m⁻³ at a mobility diameter of 250 nm. The random error is ±20 kg m⁻³, one standard deviation of repeated scans. An assumed error of 3% in the diameter, shared by all sizes, changes the value to 243 or 291. Both together give 225 to 312. We read the peak as one charge and did not test this. The window of the DMA was about ±10%. The resolution $R$ at this size is not known to us. For latex, the mass deviated by 2.75%. The air was dry, below 20% relative humidity.” The study gives the latex deviation for the mass alone. Step 3 tests the mass and the diameter together, so report that value if you have it [[1]](#song-2022 "Song et al. (2022) · §2.2, p. 3516 · Flow ratio of the DMA, repeats, humidity and latex deviation.").

### Check your understanding

1. Our soot particle of 2.17 fg collapses to a mobility diameter of 200 nm. What is its effective density now? Did its material density change?
2. A DMA is set to 100 nm. The mass classifier shows a peak at 0.55 fg per charge and a second one at 0.96. The particles are compact spheres of one density. What are the particles of the second peak? What would you report if you missed the charge?
3. One laboratory uses a DMA with a CPMA, and another a DMA with an AAC. Their effective densities agree within 1%. Name two things that this does not prove.

<details>
<summary>Show the answers</summary>

1. 6 × 2.17 × 10⁻¹⁸/[π × (200 × 10⁻⁹)³] = 518 kg m⁻³. The factor is (250/200)³ = 1.95. The material density did not change.
2. The peak ratio of spheres at 100 nm is 1.75, and 1.75 × 0.55 = 0.96. So the second peak fits spheres with two charges. Their diameter is 152 nm and their mass 2 × 0.96 = 1.92 fg, which gives 1050 kg m⁻³, the same as the first peak. Read as one charge, they would seem to have about 1830 kg m⁻³.
3. It does not prove that all particles had one charge, because $z$ cancels if each peak is compared with its own $D_a$. It does not give the enclosed volume, because no volume is in Equation 10.17.2.3. It also does not prove that the mobility diameter is right. If both laboratories use the same wrong slip correction, both densities can be wrong in the same direction.

</details>

### So which volume defines the reported density?

> The volume of the sphere that drifts through air like the particle. It describes how the particle moves, not how much material it has or how much space it encloses. Our 250 nm soot has an effective density of 265 kg m⁻³, although its material has about 1800. A hollow sphere can give the same number, and an aerodynamic diameter measured in the same air cannot tell the two apart. An image can. Sealed voids and an open shape lower the effective density. A missed second charge raises it, by a factor between 1.4 and 4. So report the definition, the mobility diameter and the charge with every value.

<a id="theory-10.17.2-p41"></a>
This density is what we need to compare a DMA with a filter. It turns the sizes that the DMA counts into mass. For a population of spheres, compare the [volume summed over all sizes](../properties/modes-moments.md#theory-3.2.1-p4). With the density of the material, our soot would seem 6.8 times too heavy. But a mass classifier weighs the whole particle, not one material in it. The next section, on [incandescence and refractory black carbon](incandescence.md#theory-10.18-p1), heats each particle with a laser and measures only the mass that glows.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="song-2022"></a>
[1] Yao Song and colleagues (2022). *Characterization of tandem aerosol classifiers for selecting particles: implication for eliminating the multiple charging effect*. Atmospheric Measurement Techniques 15, 3513–3526. [DOI 10.5194/amt-15-3513-2022](https://doi.org/10.5194/amt-15-3513-2022). Read in part: pp. 3514–3521. Return to [the soot particle](#theory-10.17-p1), [the CPMA](#theory-10.17.1-p5), [the two forces](#theory-10.17.1-p7), [the resolution](#theory-10.17.1-p10), [the exponent](#theory-10.17.1-p15), [the DMA window](#theory-10.17.1-p22), [the measured charges](#theory-10.17.1-p24), [the limits of the estimate](#theory-10.17.1-p25), [the AAC](#theory-10.17.2-p11), [the response time](#theory-10.17.2-p13), [the five sizes](#theory-10.17.2-p19), [the latex test](#theory-10.17.2-p21), [three aerodynamic peaks](#theory-10.17.2-p24) or [the report](#theory-10.17.2-p40).

<a id="sipkens-2023"></a>
[2] Timothy A. Sipkens and colleagues (2023). *Overview of methods to characterize the mass, size, and morphology of soot*. Journal of Aerosol Science, article 106211. [DOI 10.1016/j.jaerosci.2023.106211](https://doi.org/10.1016/j.jaerosci.2023.106211). Read in part: §§2.2 and 4.3, and Table 1. For the faster inner cylinder it quotes Olfert and Collings (2005), which we have not read. Return to [the two types](#theory-10.17.1-p1), [the losses](#theory-10.17.1-p9) or [the density of soot material](#theory-10.17.2-p3).

<a id="gysel-2011"></a>
[3] M. Gysel and colleagues (2011). *Effective density of Aquadag and fullerene soot black carbon reference materials used for SP2 calibration*. Atmospheric Measurement Techniques 4, 2851–2858. [DOI 10.5194/amt-4-2851-2011](https://doi.org/10.5194/amt-4-2851-2011). Read in part: pp. 2852–2853. Its equation for the mass is from Ehara and colleagues (1996), which we have not read. Return to [the balance](#theory-10.17.1-p3) or [latex](#theory-10.17.2-p25).

<a id="sipkens-2020"></a>
[4] Timothy A. Sipkens and colleagues (2020). *New approaches to calculate the transfer function of particle mass analyzers*. Aerosol Science and Technology 54, 111–127. [DOI 10.1080/02786826.2019.1680794](https://doi.org/10.1080/02786826.2019.1680794). Read in part: only the supplement, pp. 5 and 14. Return to [the triangle](#theory-10.17.1-p11).

<a id="decarlo-2004"></a>
[5] Peter F. DeCarlo and colleagues (2004). *Particle morphology and density characterization by combined mobility and aerodynamic diameter measurements. Part 1: Theory*. Aerosol Science and Technology 38, 1185–1205. [DOI 10.1080/027868290903907](https://doi.org/10.1080/027868290903907). Read in part: p. 1187. Return to [the enclosed volume](#theory-10.17.2-p2).

<a id="canagaratna-2007"></a>
[6] M. R. Canagaratna and colleagues (2007). *Chemical and microphysical characterization of ambient aerosols with the Aerodyne aerosol mass spectrometer*. Mass Spectrometry Reviews 26, 185–222. [DOI 10.1002/mas.20115](https://doi.org/10.1002/mas.20115). Read in part: p. 204. Return to [the other definition](#theory-10.17.2-p5).

<a id="radney-2014"></a>
[7] James G. Radney and colleagues (2014). *Dependence of soot optical properties on particle morphology: measurements and model comparisons*. Environmental Science & Technology 48, 3169–3176. [DOI 10.1021/es4041804](https://doi.org/10.1021/es4041804). Read in part: pp. 3170–3172. Return to [collapsed soot](#theory-10.17.2-p9).

<a id="rissler-2014"></a>
[8] Jenny Rissler and colleagues (2014). *Effective density and mixing state of aerosol particles in a near-traffic urban environment*. Environmental Science & Technology 48, 6300–6308. [DOI 10.1021/es5000353](https://doi.org/10.1021/es5000353). Read in part: pp. 6301–6306. Return to [the two groups](#theory-10.17.2-p30) or [second charges](#theory-10.17.2-p33).

<a id="olfert-2019"></a>
[9] Jason Olfert and Steven Rogak (2019). *Universal relations between soot effective density and primary particle size for common combustion sources*. Aerosol Science and Technology 53, 485–492. [DOI 10.1080/02786826.2019.1577949](https://doi.org/10.1080/02786826.2019.1577949). Read in part: only the supplement, pp. 1–2. Return to [typical fresh soot](#theory-10.17.2-p32).
