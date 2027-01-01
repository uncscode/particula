---
theorySection: true
theorySymbols:
  D: diameter@theory-3.2.1-p1
  i: bin-index@theory-3.2.1-p1
  N: number-concentration@theory-3.2.1-p1
  π: local-circle-constant@theory-3.2.1-p2
  M: local-diameter-moment@theory-3.2.1-p3
  k: local-moment-order@theory-3.2.1-p3
  n: number-spectrum@theory-3.2.2-p2
  u: natural-log-size@theory-3.2.2-p2
  g: local-geometric-subscript@theory-3.2.2-p2
  s: local-log-standard-deviation@theory-3.2.2-p2
  μ: local-mean-log-size@theory-3.2.2-p2
  ρ: local-particle-density@theory-3.2.3-p1
  m: local-particle-mass@theory-3.2.3-p1
  C: local-mass-concentration@theory-3.2.3-p1
description: Calculate which sizes carry the most surface, volume and mass, then see how two populations with the same bulk composition can differ particle by particle.
---

# 3.2 Modes, moments and composition

<a id="theory-3.2"></a>
<a id="theory-3.2-fig1"></a>
![A hundred 1 µm spheres and one 10 µm sphere contribute equal surface areas. The large sphere holds ten times the volume of all the small ones together.](../../images/size-moments/toc.svg)

<a id="theory-3.2-p1"></a>
Can one sphere hold most of the material in an air sample? Imagine 1 cm³ of air with 100 dry spheres 1 µm across and one 10 µm across. We exclude water from their sizes and masses. The large sphere matches the combined surface of the hundred small ones and holds ten times their volume. These totals are built from moments, sums that weight particles by powers of diameter. Even within one mode, a group of particles spread over a range of sizes, the sizes that contribute most depend on the weight we choose.

## Knowledge graph

<a id="theory-3.2-fig2"></a>
![One hundred dry spheres of diameter 1 µm match one 10 µm sphere in total surface area. The ring marks the large sphere, which holds 10/11 of the volume and, at equal density, 10/11 of the mass. With equal species densities and additive volumes, both samples contain 1/11 A by mass. At left the small spheres are pure A and the large sphere is pure B. At right every sphere contains 1/11 A by mass.](../../images/size-moments/graph.svg)

<a id="theory-3.2-p2"></a>
Follow the gold ring around the 10 µm sphere. At the top, color distinguishes the two sizes. In each bar the hatched part belongs to the small spheres and the solid part to the large one. The large sphere holds ten elevenths of the volume. When does it also carry ten elevenths of the mass? Now start at the bottom, where color identifies what each sphere contains. Indigo means that both substances occur together. The ring tracks the same sphere throughout, without implying a coating. If substance A accounts for one eleventh of the mass, must that sphere contain any A? First work out what each size contributes.

<a id="theory-3.2.1"></a>
## 3.2.1 Which moments give surface and volume?

<a id="theory-3.2.1-p1"></a>
The dry geometric diameter $D$ is the distance across a sphere through its center. Sort the spheres into two bins, $[0.5,5)$ and $[5,50)$ µm. Divide the count in bin $i$ by the [actual volume of air](size-distributions.md#theory-3.1-p3) to get its number concentration $N_i$. These [bin concentrations](size-distributions.md#theory-3.1.3-p7) already include the whole interval. Here we also know the exact diameter $D_i$ of every sphere in each bin.

<a id="theory-3.2.1-p2"></a>
A tenfold increase in diameter multiplies a smooth sphere’s external surface $\pi D^2$ by 100 and its volume $\pi D^3/6$ by 1,000 [[1]](#sp "Seinfeld & Pandis (2016) · §8.1, p. 330, Eqs. 8.4–8.8 · Spherical surface and volume weights."). Multiply each by the concentration in its row. The hundredfold advantage in number exactly offsets the difference in surface per sphere.

| Diameter (µm) | Number (cm⁻³) | Surface (µm² cm⁻³) | Volume (µm³ cm⁻³) |
| ---: | ---: | ---: | ---: |
| 1 | 100 | $100\pi$ | $100\pi/6$ |
| 10 | 1 | $100\pi$ | $1000\pi/6$ |

<a id="theory-3.2.1-p3"></a>
Each contribution uses a different power $k$ of diameter. The moment $M_k$ adds up $D^k$ for every particle per air volume. Let $dN$ denote the number concentration contributed by sizes in a small interval. Integrate over the size range of interest, or sum over exact size classes [[1]](#sp "Seinfeld & Pandis (2016) · pp. 334–335, Eq. 8.26 and Table 8.2 · Discrete and continuous totals and diameter moments.").

<a id="theory-3.2.1-eq1"></a>
[Equation 3.2.1.1](#theory-3.2.1-eq1) · Moment of order $k$

$$
M_k = \int D^k\,dN = \sum_i N_i D_i^k \quad \text{for exact classes}.
$$

<a id="theory-3.2.1-p4"></a>
With diameter in metres and concentration in m⁻³, $M_k$ has units of $\mathrm{m}^{k-3}$. Total number concentration $N$ is $M_0$, external surface per air volume is $\pi M_2$ and particle volume per air volume is $\pi M_3/6$. In the table the two rows together give $5.7596\times10^{-10}$ m³ of particles per cubic metre of air. For a sphere’s projected disk the area factor is $\pi/4$. If a bin spans many occupied sizes, its exact contribution is $N_i$ times the number average of $D^k$ within it. A bin count alone leaves that average unknown for $k>0$.

<details class="theory-proof">
<summary>Show full derivation · Recover the totals and test a mean diameter</summary>

<a id="theory-3.2.1-p5"></a>
One actual cubic centimetre is $10^{-6}$ m³. Multiply the two counts by $10^6$ to obtain concentrations per cubic metre. The diameters are $10^{-6}$ and $10^{-5}$ m. The third moment is dimensionless because the two volumes use the same units. In SI units the two rows give

<a id="theory-3.2.1-eq2" tabindex="-1"></a>
[Equation 3.2.1.2](#theory-3.2.1-eq2)

$$
\begin{aligned}
M_0 &= 10^8+10^6=1.01\times10^8\,\mathrm{m}^{-3},\\
M_2 &= 10^8(10^{-6})^2+10^6(10^{-5})^2=2\times10^{-4}\,\mathrm{m}^{-1},\\
M_3 &= 10^8(10^{-6})^3+10^6(10^{-5})^3=1.1\times10^{-9}.
\end{aligned}
$$

<a id="theory-3.2.1-p6"></a>
Multiplying by the geometry factors gives $6.2832\times10^{-4}$ m² of surface and $5.7596\times10^{-10}$ m³ of particles per cubic metre of air. Now suppose we know only that two spheres lie in the first bin. Diameters of 1 and 4 µm give a mean cube of $(1+64)/2=32.5$ µm³. Cubing their mean diameter gives just $2.5^3=15.625$ µm³. Even the true mean diameter loses information about volume.

</details>

<a id="theory-3.2.1-p7"></a>
Return to the 101 spheres in the table. At what diameter have we counted at least half of each total? To find a weighted median, divide each row’s contribution by the column total and add the shares from small to large [[1]](#sp "Seinfeld & Pandis (2016) · p. 335, Table 8.2 · Half-integral definitions for number, surface and volume."). For these discrete sizes we choose the lower median, the first diameter where the cumulative share reaches or exceeds half. At 1 µm the shares are $100/101$ by number, $1/2$ by surface and $1/11$ by volume. The cumulative surface share stays exactly at half from 1 µm up to but excluding 10 µm. We therefore report 1 µm for both number and surface, and 10 µm for volume.

<a id="theory-3.2.1-p8"></a>
Does doubling the number of small spheres change the volume median? The volume share below 5 µm rises from $1/11$ to $1/6$. The median stays at 10 µm until the small spheres reach 1,000 in this sample. Then the groups tie by volume and the lower median falls to 1 µm.

<a id="theory-3.2.1-p9"></a>
Now return to the original sample. Split each small sphere into 1,000 spheres of diameter 0.1 µm and extend the size range to include them. The fine volume share stays at $1/11$, yet the count rises to 100,001 per cm³. Each fragment has a hundredth of its parent’s area, so the fine group gains tenfold in area and the whole sample gains a factor of $(10+1)/2=5.5$.

<a id="theory-3.2.2"></a>
## 3.2.2 Why do number, surface and volume peak at different sizes in one mode?

<a id="theory-3.2.2-p1"></a>
The volume median stayed put even as the surface changed. Where does each contribution peak when diameters vary continuously? Set the two exact sizes aside and model a single group with a lognormal distribution of diameters. We call this model component a mode and use peak for the maximum of a plotted curve. Weighting by surface or volume emphasizes the larger particles in the same mode.

<a id="theory-3.2.2-p2"></a>
To compare the peaks, use equal diameter ratios on all three curves. Measure size by the natural logarithm $u=\ln(D/D_0)$ with reference $D_0=1$ µm. Instead of the count per air volume in a whole bin, use the number concentration per unit $u$, $n_u=dN/du$. It follows a normal curve with mean $\mu=\ln(D_g/D_0)$ and standard deviation $s=\ln\sigma_g>0$ [[2]](#lm "Lohmann & Mahrt (2026) · p. 176, Eqs. 6.8–6.10 · Normal density in natural log radius."). The subscript $g$ marks geometric quantities. Exponentiating $\mu$ gives $D_g/D_0$, and exponentiating $s$ gives $\sigma_g$. Use the example from Seinfeld and Pandis with number median $D_g=1$ µm and geometric standard deviation $\sigma_g=2$ [[1]](#sp "Seinfeld & Pandis (2016) · p. 340, after Eq. 8.53 · Example parameters and weighted medians."). One standard deviation on either side of the center takes us from 0.5 to 2 µm.

<a id="theory-3.2.2-p3"></a>
Look for the shift in the peak per unit $u$ from 1.00 µm by number to 2.61 µm by surface and 4.23 µm by volume. We divide each curve by its own total so we can compare where the contributions fall.

<a id="theory-3.2.2-fig1"></a>
![Three bell curves of equal width on a logarithmic diameter axis peak at 1.00 µm for number, 2.61 µm for surface and 4.23 µm for volume.](../../images/size-moments/peaks.svg)

**Figure 3.2.2.1.** One lognormal mode with $D_g=1$ µm and $\sigma_g=2$. The horizontal scale shows dry diameter in µm with equal spacing for equal ratios. Height is the fraction per unit $u$, given by $D^k n_u/M_k$ for $k=0,2,3$. Each full curve integrates to one over all $u$. Integrating between the two corresponding log sizes gives the share in a diameter interval. The plot shows only part of each tail.

<a id="theory-3.2.2-p4"></a>
For one lognormal mode over all positive diameters, weighting by $D^k$ shifts the center in $u$ by $ks^2$ and preserves the width. The new center bisects the area and marks the peak per unit $u$. Lohmann and Mahrt give the median conversion in radius [[2]](#lm "Lohmann & Mahrt (2026) · p. 178, Table 6.3 and Eq. 6.17 · Surface and volume median factors 2 and 3."). Doubling both radii leaves their ratio unchanged. The full moment follows by integration [[3]](#tb "Topping & Bane, eds. (2022) · §1.3.3, p. 25, Eqs. 1.24–1.25 · Full lognormal moment."). Writing $D_{50,k}$ for the weighted median diameter gives

<a id="theory-3.2.2-eq1"></a>
[Equation 3.2.2.1](#theory-3.2.2-eq1)

$$
\begin{aligned}
M_k &= N D_g^k \exp(k^2s^2/2),\\
D_{50,k} &= D_g\exp(ks^2).
\end{aligned}
$$

<a id="theory-3.2.2-p5"></a>
A peak also depends on the [width used to report the density](size-distributions.md#theory-3.1.2-p2). Per unit diameter the peak is at $D_g\exp[(k-1)s^2]$. The volume curve per micrometre now peaks at 2.61 µm, the same diameter as the surface curve per unit $u$ in the figure. Half the volume still lies below 4.23 µm because changing coordinates preserves the amount in each physical interval. Now suppose that over a range of diameters the number per unit log diameter varies as $D^{-3}$ [[5]](#wh "Wallace & Hobbs (2006) · pp. 175–176, Eq. 5.31 and Figs. 5.9–5.10 · A local inverse-cube number distribution gives constant volume per log diameter for spheres."). Doubling the diameter cuts that number eightfold and raises the volume of each sphere eightfold. Equal log intervals in that range thus contribute equal volumes. They also contribute equal masses if density stays constant.

<details class="theory-proof">
<summary>Show full derivation · Complete the square and locate both peaks</summary>

<a id="theory-3.2.2-p6"></a>
As $D$ runs from zero to infinity, $u$ runs from $-\infty$ to $+\infty$. Substitute $D=D_0 e^u$ into the weighted number density. The power of diameter adds a linear term to the exponent.

<a id="theory-3.2.2-eq2" tabindex="-1"></a>
[Equation 3.2.2.2](#theory-3.2.2-eq2) · Contribution per unit $u$

$$
\begin{aligned}
n_u &= \frac{N}{s\sqrt{2\pi}}\exp\left[-\frac{(u-\mu)^2}{2s^2}\right],\\
D^k n_u &= \frac{ND_0^k}{s\sqrt{2\pi}}
\exp\left[ku-\frac{(u-\mu)^2}{2s^2}\right].
\end{aligned}
$$

<a id="theory-3.2.2-p7"></a>
Write $ku=k\mu+k(u-\mu)$. To make a square, subtract $k^2s^2/2$ inside the exponent and add it back outside the square.

<a id="theory-3.2.2-eq3" tabindex="-1"></a>
[Equation 3.2.2.3](#theory-3.2.2-eq3)

$$
\begin{aligned}
ku-\frac{(u-\mu)^2}{2s^2}
&= k\mu-\frac{(u-\mu)^2-2ks^2(u-\mu)}{2s^2}\\
&= k\mu+\frac{k^2s^2}{2}-\frac{(u-\mu-ks^2)^2}{2s^2}.
\end{aligned}
$$

<a id="theory-3.2.2-p8"></a>
Exponentiating the last term gives a bell curve centered at $\mu+ks^2$. Its integral over the real line with the factor $1/(s\sqrt{2\pi})$ is one. The remaining factor $ND_0^k e^{k\mu+k^2s^2/2}$ is the moment since $D_0 e^\mu=D_g$. Symmetry puts half the weighted area on each side of the center. Transforming the center back to diameter gives [Equation 3.2.2.1](#theory-3.2.2-eq1).

<a id="theory-3.2.2-p9"></a>
For a density per unit diameter, multiply by $du/dD=1/D$. Thus $D^k\,dN/dD=D^{k-1}n_u$. Replace $k$ by $k-1$ in the square to locate the maximum. For $k=0$ the linear density peaks at $1\times\exp[-(\ln 2)^2]\approx0.619$ µm. As $s$ approaches zero both peaks approach $D_g$. At zero spread every particle has that diameter and the point mass has no finite density peak.

</details>

<a id="theory-3.2.2-p10"></a>
For a mode with nonzero spread, a [broad bin](equivalent-diameters.md#theory-3.4.4) can hide a peak. If the instrument cuts off a tail, integrate over the observed range and normalize by the amount retained to find the median within that range. Even with full coverage, two overlapping modes [[1]](#sp "Seinfeld & Pandis (2016) · p. 343, Eq. 8.54 · Sum of lognormal components per decade.") can produce a single peak. To find the combined weighted median, start with each full mode’s number curve per unit $u$. Normalize it to unit area, shift it by $ks^2$ using that mode’s own spread and multiply by its $M_k$. Add the curves and integrate from the small end to half the combined total.

<a id="theory-3.2.2-p11"></a>
To see how much volume each mode contributes, take two modes with number medians of 1 and 4 µm, both with $\sigma_g=1.5$. Suppose the first has 16 times as many particles. For volume use $M_3$. The equal spread factors in [Equation 3.2.2.1](#theory-3.2.2-eq1) cancel in the ratio, leaving $16\times1^3$ against $1\times4^3$. The second mode supplies four fifths of the volume despite containing only one particle in seventeen. With unequal spreads, keep the exponential factor for each mode. At a common density the mass shares follow the volume shares. What changes if density varies?

<a id="theory-3.2.3"></a>
## 3.2.3 When does the smaller size carry most of the mass?

<a id="theory-3.2.3-p1"></a>
Return to the original 101 spheres. A particle’s dry mass $m_i$ in kg is the sum of its species masses [[4]](#rw "Riemer & West (2013) · p. 11425, Table 1 · Species masses and total particle mass."). We can also calculate it from its density $\rho_i$ in kg per cubic metre of particle volume. Use $D_i$ in metres and $N_i$ in m⁻³. For exact classes with one density per class, the dry mass concentration $C$ in kg per cubic metre of air is the sum of the class contributions.

<a id="theory-3.2.3-eq1"></a>
[Equation 3.2.3.1](#theory-3.2.3-eq1) · Mass of one sphere and mass per air volume

$$
\begin{aligned}
m_i &= \rho_i\frac{\pi D_i^3}{6},\\
C &= \sum_i N_i m_i = \frac{\pi}{6}\sum_i N_i\rho_i D_i^3.
\end{aligned}
$$

<a id="theory-3.2.3-p2"></a>
A common density gives $C=\rho\pi M_3/6$ [[2]](#lm "Lohmann & Mahrt (2026) · p. 177, Eqs. 6.12–6.13 · Volume and mass weighting at common density."). Then every size has the same share of mass as of volume. If density varies, keep it inside the sum. Two distributions can still have the same median even when their shares differ. For an irregular particle, use its volume or the diameter of a sphere with that volume and a density defined on the same basis. A projected width alone leaves the volume uncertain.

<a id="theory-3.2.3-p3"></a>
Start with all 101 spheres at 1,000 kg m⁻³. Vary the large sphere’s mass per unit volume inside its outer diameter, as we could by thinning a hollow shell. These densities serve as examples. At 500 kg m⁻³ the large sphere has half its original mass. It still carries $5/6$ of the mass, so the mass median stays at 10 µm. Now give that sphere just one twentieth of the original density, 50 kg m⁻³. Its tenfold advantage in volume now gives a mass ratio of $10/20=1/2$. The small spheres carry two thirds of the mass. The mass median falls from 10 to 1 µm while the volume median stays at 10 µm.

<details class="theory-proof">
<summary>Show full derivation · Find the density where the two groups tie</summary>

<a id="theory-3.2.3-p4"></a>
Use indices 1 for the small spheres and 2 for the large sphere. Divide their contributions in [Equation 3.2.3.1](#theory-3.2.3-eq1). The geometry factor cancels, leaving

<a id="theory-3.2.3-eq2" tabindex="-1"></a>
[Equation 3.2.3.2](#theory-3.2.3-eq2)

$$
\frac{N_2 m_2}{N_1 m_1}
=\frac{1}{100}\left(\frac{10}{1}\right)^3\frac{\rho_2}{\rho_1}
=10\frac{\rho_2}{\rho_1}.
$$

<a id="theory-3.2.3-p5"></a>
Setting the ratio to one gives $\rho_2=\rho_1/10=100$ kg m⁻³. At the tie the small spheres account for exactly half the mass, so the lower median is 1 µm. Raising the large sphere’s density to 101 kg m⁻³ gives a small share of $100/201$, just below half. The median jumps to 10 µm.

</details>

<a id="theory-3.2.3-p6"></a>
Use Particula to check three cases. Start with equal densities, then lower the large sphere’s density to 50 kg m⁻³. Finally try 100 kg m⁻³. At that density the two groups tie because the large sphere has ten times the combined volume of the small spheres and one tenth their density. At a common density of 1,000 kg m⁻³, multiplying the [particle volume per cubic metre of air](#theory-3.2.1-p4) by density predicts $5.7596\times10^{-7}$ kg m⁻³. Pass radii in metres and class concentrations in m⁻³. The arrays put the small spheres first, so index 1 selects the large sphere. Each line prints the large sphere’s density, the two masses in kg per particle, total kg per cubic metre of air and the large sphere’s mass share.

```python
import numpy as np
from particula.particles import RadiiBasedMovingBin

bins = RadiiBasedMovingBin()
diameter = np.array([1.0, 10.0]) * 1e-6  # metres
radius = diameter / 2
number_concentration = np.array([100.0, 1.0]) * 1e6  # per m³ of air

for large_sphere_density in (1000.0, 50.0, 100.0):
    density = np.array([1000.0, large_sphere_density])  # kg/m³
    particle_mass = bins.get_mass(radius, density)  # kg per particle
    mass_concentration = bins.get_total_mass(
        radius, number_concentration, density
    )  # kg per m³ of air
    class_mass_concentration = number_concentration * particle_mass
    large_sphere_share = class_mass_concentration[1] / mass_concentration
    print(
        large_sphere_density,
        particle_mass.tolist(),
        mass_concentration,
        large_sphere_share,
    )
```

<a id="theory-3.2.3-p7"></a>
The large sphere’s share falls from about 91% to 33%. Even at the lower density it weighs as much as 50 small spheres. The third calculation checks the tie. Floating-point rounding can put a share on either side of half. The exact mass ratio is one at the tie, so the lower mass median is 1 µm.

| Large sphere density (kg m⁻³) | Total dry mass (kg m⁻³ of air) | Large share |
| ---: | ---: | ---: |
| 1,000 | $5.7596\times10^{-7}$ | $10/11$ |
| 50 | $7.8540\times10^{-8}$ | $1/3$ |
| 100 | $1.0472\times10^{-7}$ | $1/2$ |

<a id="theory-3.2.3-p8"></a>
Try passing the diameters as radii. Doubling both radii multiplies every mass by eight. The first total rises to $4.6077\times10^{-6}$ kg m⁻³ and every share stays the same. Checking the absolute mass catches this error. To repeat the calculation with several substances in a particle, see [Check the mass of a mixture](../../guide/data-model/construction.md#check-the-mass-of-a-mixture).

<a id="theory-3.2.4"></a>
## 3.2.4 Can the same bulk composition describe different particles?

<a id="theory-3.2.4-p1"></a>
Restore the common density of 1,000 kg m⁻³. A bulk measurement tells us that species A accounts for one eleventh of the dry mass. Does the large sphere contain any A? The bulk fraction adds the mass of A across particles and divides by the mass of the whole sample [[4]](#rw "Riemer & West (2013) · p. 11425, Table 1 · Particle and population mass fractions."). That sum loses the identity of the particles carrying A.

<a id="theory-3.2.4-p2"></a>
Assume dry species A and B both have this density and their volumes add. We can now redistribute the species while preserving every diameter and particle mass. With unequal species densities, moving A between spheres of fixed sizes could change their masses. An external mixture separates the species into different particles. In a fully internal mixture every particle has the same mass fractions [[3]](#tb "Topping & Bane, eds. (2022) · §1.3, pp. 16–17, Fig. 1.5 · Particle compositions consistent with a shared size distribution.").

| Sample | Each 1 µm sphere | The 10 µm sphere | Particles containing both |
| --- | --- | --- | ---: |
| External mixture | Pure A | Pure B | 0 of 101 |
| Fully internal mixture | $1/11$ A by mass | $1/11$ A by mass | 101 of 101 |

<a id="theory-3.2.4-p3"></a>
In the first sample, 100 of 101 particles are pure A. Together they carry just $1/11$ of the mass. In the second sample, taking $1/11$ of each particle’s mass gives $1/11$ of their sum. Both samples contain about $5.2360\times10^{-8}$ kg of A per cubic metre of air. Only the second puts any A in the large sphere. How much of this difference could we recover from [spectra of individual particles](../measurements/single-particle-mass-spectra.md#theory-10.16.3-p1)?

<a id="theory-3.2.4-p4"></a>
Measuring A in the 10 µm class would distinguish these two samples. If particles of the same size also differ, a class average can hide that variation. Measuring individual particles can reveal which species occur together. Their mass fractions still leave the spatial arrangement inside each particle open.

> The second and third moments explain how one sphere can match a hundred in surface yet hold ten times their volume. Even within one mode, the peak depends on the weight and the size coordinate. Density converts volume to mass. At equal density the small spheres in this sample carry 1/11 of the mass. At that bulk fraction they could hold all the A. Above it, the large sphere must contain some A too.

<a id="theory-3.2.4-p5"></a>
Follow the large sphere once more. When the air starts moving, how do the sphere’s diameter and mass affect [how quickly it responds to drag](drag-inertia-settling.md#theory-3.3.2)?

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §8.1, p. 330, Eqs. 8.4–8.8, pp. 334–335, Eq. 8.26 and Table 8.2, p. 340 after Eq. 8.53, and §8.2, p. 343, Eq. 8.54. Return to [sphere geometry](#theory-3.2.1-p2), [moments](#theory-3.2.1-p3), [medians](#theory-3.2.1-p7), [the plotted example](#theory-3.2.2-p2) or [overlapping components](#theory-3.2.2-p10).

<a id="lm"></a>
[2] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds*, 2nd ed. Cambridge University Press. [DOI 10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §§6.2.3–6.2.4, p. 176, Eqs. 6.8–6.10, p. 177, Eqs. 6.12–6.13, and p. 178, Table 6.3 and Eq. 6.17. Return to [the number distribution](#theory-3.2.2-p2), [median shifts](#theory-3.2.2-p4) or [common density](#theory-3.2.3-p2).

<a id="tb"></a>
[3] David Topping and Michael Bane, eds. (2022). *Introduction to Aerosol Modelling*. [ISBN 9781119625667](https://books.google.com/books?vid=ISBN9781119625667). §1.3.3, p. 25, Eqs. 1.24–1.25 and §1.3, pp. 16–17, Fig. 1.5. Return to [the full moment](#theory-3.2.2-p4) or [the two mixtures](#theory-3.2.4-p2).

<a id="rw"></a>
[4] Nicole Riemer and Matthew West (2013). *Quantifying aerosol mixing state with entropy and diversity measures*. Atmospheric Chemistry and Physics 13, 11423–11439. [DOI 10.5194/acp-13-11423-2013](https://doi.org/10.5194/acp-13-11423-2013). §2, p. 11425, Table 1. Return to [particle mass](#theory-3.2.3-p1) or [bulk fraction](#theory-3.2.4-p1).

<a id="wh"></a>
[5] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 175–176, Eq. 5.31 and Figs. 5.9–5.10. Return to [equal volume per log interval](#theory-3.2.2-p5).
