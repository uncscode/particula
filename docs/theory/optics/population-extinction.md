---
theorySection: true
theorySymbols:
  β: local-extinction-coefficient@theory-8.3.1-p2
  N: number-concentration@theory-8.3.1-p2
  C: local-extinction-cross-section@theory-8.3.1-p1
  j: local-particle-kind-index@theory-8.3.1-p2
  I: local-direct-beam-irradiance@theory-8.3.1-p3
  A: local-beam-area@theory-8.3.1-p3
  s: local-distance-along-path@theory-8.3.1-p3
  i: bin-index@theory-8.3.2-p2
  D: diameter@theory-8.3.2-p4
  x: decade-size@theory-8.3.2-p4
  a: lower-edge@theory-8.3.2-p4
  b: upper-edge@theory-8.3.2-p4
  n: number-spectrum@theory-8.3.2-p4
  τ: local-optical-depth@theory-8.3.3-p1
  T: local-direct-transmission@theory-8.3.3-p1
  K: local-target-contrast@theory-8.3.4-p2
  L: local-radiance@theory-8.3.4-p2
  J: local-path-source-radiance@theory-8.3.4-p4
  R: local-ideal-visual-range@theory-8.3.4-p8
  ε: local-contrast-threshold@theory-8.3.4-p8
  r: local-effective-radius@theory-8.3.5-p1
  v: local-effective-variance@theory-8.3.5-p1
  M: local-diameter-moment@theory-8.3.5-p1
  G: local-projected-area-concentration@theory-8.3.5-p3
  Q: local-extinction-efficiency@theory-8.3.5-p3
  w: local-area-share@theory-8.3.5-p5
  k: local-size-class-index@theory-8.3.5-p5
description: Find which particles in a size spectrum do most to dim a beam, follow the loss along a path and see what else it takes to say how far away a target stays visible.
---

# 8.3 Population extinction, optical depth and visibility

<a id="theory-8.3"></a>
<a id="theory-8.3-fig1"></a>
![Ten spheres stand in order of size, each representing a tenth of the particles. The three wider than 500 nm are 30% by number. A band from those three widens downward to cover 87% of a bar showing extinction at 550 nm. The seven smaller spheres narrow to the remaining 13%.](../../images/population-extinction/toc.svg)

<a id="theory-8.3-p1"></a>
How can 30.1% of the particles account for 87.4% of the light lost from a beam? Take the lossless spheres of [Section 8.2](sphere-limits.md), with an index of 1.5 in a host of index 1, and let their diameters run from 100 to 1000 nm. In our model haze, each cubic centimetre of air holds 1000 of them, spread evenly over that tenfold range on a logarithmic scale. Fewer than a third of the spheres are wider than 500 nm, yet at a wavelength of 550 nm they account for most of the extinction, the fractional loss of direct light per unit distance. After 1 km, 57% of the direct beam is left. How far you could see through the same air is a harder question, because the answer also depends on the target, the sky behind it and your eye.

## Knowledge graph

<a id="theory-8.3-fig2"></a>
![In a separate example, nine 400 nm spheres remove nearly as much light as one 1000 nm sphere. For the full size distribution at 550 nm, the same particles give the same path loss, an optical depth of 0.56, whether spread along 1 km or packed into a quarter of it. Packing makes the local loss per metre four times as large. The direct beam keeps 57% whatever the sky. Target contrast K also keeps 57% under an ideal sky, equally bright near and far, with the same path light over the target and the sky beside it. In even haze, K falls to 0.02 at 7.0 km for a black target with K₀ = 1 and at 4.1 km for a pale one with K₀ = 0.2.](../../images/population-extinction/graph.svg)

<a id="theory-8.3-p2"></a>
At the top left is a separate example. Swap one 1000 nm sphere for nine 400 nm spheres in the same light and they remove only 0.25% more power. At the top right, go back to the full range of sizes and squeeze all the particles into the first quarter of the path. The loss per metre there is four times as large, and the total over 1 km stays put.

<a id="theory-8.3-p3"></a>
Now read upward from the bottom. The black target and the pale one stand in the same haze, and one is visible 2.9 km farther than the other. The beam keeps 57% under any sky. The target’s contrast $K$, its difference from the sky as a fraction of the sky’s brightness, keeps the same 57% under the conditions at the foot of the map. The sky looks equally bright from near and far, and the haze dims the target and the sky beside it by the same fraction and adds the same light to both. What sets the loss, and what does an observer add?

<a id="theory-8.3.1"></a>
## 8.3.1 From particle cross sections to volume extinction

<a id="theory-8.3.1-p1"></a>
Set the mixture aside for a moment and make every particle the 500 nm sphere from Section 8.2. In 550 nm light its [extinction cross section](cross-sections.md#theory-8.1.3-p2) $C_{\mathrm{ext}}$ is $6.528\times10^{-13}$ m², the area of the beam that carries as much power as the sphere removes. It absorbs nothing, so all of that is scattering. Put $10^9$ such spheres in each cubic metre of air and their areas add up to $6.528\times10^{-4}$ m² per cubic metre. Square metres per cubic metre leave m⁻¹, a loss per metre of path.

<a id="theory-8.3.1-p2"></a>
This sum is the extinction coefficient $\beta_{\mathrm{ext}}$. With several kinds of particle, let $N_j$ be the number of kind $j$ per cubic metre of air and add their contributions [[1]](#bh "Bohren & Huffman (1983) · p. 79, Eq. 3.46 and the unnumbered sum for a mixture · Attenuation coefficient from number and cross section."),

<a id="theory-8.3.1-eq1"></a>
[Equation 8.3.1.1](#theory-8.3.1-eq1)

$$
\beta_{\mathrm{ext}}=\sum_j N_j\,C_{\mathrm{ext},j}.
$$

<details class="theory-proof">
<summary>Show full derivation · Add the light removed in a thin slice</summary>

<a id="theory-8.3.1-p3"></a>
Send a direct beam of irradiance $I$ in W m⁻² and cross-sectional area $A$ through a slice of air of thickness $\Delta s$, where $s$ is distance along the beam. The slice holds $N_jA\,\Delta s$ particles of kind $j$. Each removes a power $I C_{\mathrm{ext},j}$. Make the slice so thin that every particle in it meets practically the same irradiance.

<a id="theory-8.3.1-eq2" tabindex="-1"></a>
[Equation 8.3.1.2](#theory-8.3.1-eq2) · Power lost from the beam in one slice

$$
\begin{aligned}
A\,\Delta I&\approx-\sum_j\left(N_jA\,\Delta s\right)I\,C_{\mathrm{ext},j},\\
\frac{\Delta I}{\Delta s}&\approx-I\sum_jN_j\,C_{\mathrm{ext},j}=-\beta_{\mathrm{ext}}I .
\end{aligned}
$$

<a id="theory-8.3.1-p4"></a>
The beam area cancels. As $\Delta s$ shrinks toward zero, the approximation becomes exact and the last line becomes the attenuation law $dI/ds=-\beta_{\mathrm{ext}}I$ [[1]](#bh "Bohren & Huffman (1983) · p. 80, Eq. 3.47 · Loss of irradiance in proportion to the irradiance and the thickness."). Set every $N_j$ to zero and the coefficient vanishes. Double them all and it doubles. The light lost over a long path less than doubles, because later slices meet a dimmer beam.

</details>

<a id="theory-8.3.1-p5"></a>
Adding areas this way assumes that each particle scatters as if the others were absent. That is reasonable when the spacing between particles is large compared with their size [[2]](#sp "Seinfeld & Pandis (2016) · §15.1.4, pp. 640–641 · Widely spaced particles and additive single-particle scattering.") and their positions are random [[3]](#m06 "Mishchenko, Travis & Lacis (2006) · §8.11, pp. 200–201, assumptions 2 and 5 · Far-field spacing and independent random positions."). Our 1000 particles per cubic centimetre sit about 1 mm apart, a thousand times the largest diameter. We leave out the gas, which would add its own scattering and absorption.

<a id="theory-8.3.1-p6"></a>
The sum accepts any particle whose area you know. For nonspherical particles, bring an area averaged over orientation from another calculation, as in [the guide’s example](../../guide/optics/population-extinction.md#use-areas-from-a-nonspherical-calculation).

<a id="theory-8.3.1-p7"></a>
Now bring back the mixture. Our air holds a continuous range of sizes. Which area should stand for a whole bin?

<a id="theory-8.3.2"></a>
## 8.3.2 Integrating extinction over size bins

<a id="theory-8.3.2-p1"></a>
Split the spheres at 500 nm. The lower bin spans $\log_{10}5=0.699$ decades and holds 699 particles per cubic centimetre. The upper bin spans 0.301 decades and holds 301. These numbers [already include the widths](../properties/size-distributions.md#theory-3.1.3-p7). For a different weighting of the same kind of counts, compare the [surface and volume of dry spheres](../properties/modes-moments.md#theory-3.2.1-p2).

<a id="theory-8.3.2-p2"></a>
Now give each bin the average area of the particles inside it. For bin $i$, let $N_i$ be the number concentration in m⁻³ and $\overline{C}_i$ the mean extinction cross section in m², counting every particle once. Their products add up exactly,

<a id="theory-8.3.2-eq1"></a>
[Equation 8.3.2.1](#theory-8.3.2-eq1)

$$
\beta_{\mathrm{ext}}=\sum_i N_i\,\overline{C}_i .
$$

| Diameter (nm) | Number (cm⁻³) | Mean area (µm²) | Extinction (km⁻¹) | Share of extinction |
| --- | ---: | ---: | ---: | ---: |
| 100–500 | 699.0 | 0.1005 | 0.070 | 12.6% |
| 500–1000 | 301.0 | 1.6217 | 0.488 | 87.4% |
| Whole range | 1000.0 | 0.5584 | 0.558 | 100% |

<a id="theory-8.3.2-p3"></a>
In the same light, spheres in the upper bin remove on average 16 times as much power as those in the lower bin. Their mean projected area is 7.3 times as large. For each square metre of projected area, the upper bin removes 2.2 times as much power. Together that far outweighs being outnumbered 2.3 to 1, which answers our opening question. The share depends on where we draw the line. Move the split to 400 nm and the upper group has 39.8% of the particles and 95.0% of the coefficient, while the total stays the same.

<details class="theory-proof">
<summary>Show full derivation · Integrate the spectrum in either coordinate</summary>

<a id="theory-8.3.2-p4"></a>
Let $n_D$ be the number concentration per unit diameter $D$. The population’s extinction coefficient is the integral of area times number [[2]](#sp "Seinfeld & Pandis (2016) · p. 647, Eq. 15.37 · Extinction coefficient as an integral over the number distribution in diameter."). Let $x=\log_{10}(D/D_0)$ measure size in decades from a fixed reference $D_0$, and let $n_x$ be the concentration per decade. The same particles lie in matching intervals, so $n_D\,dD=n_x\,dx$.

<a id="theory-8.3.2-eq2" tabindex="-1"></a>
[Equation 8.3.2.2](#theory-8.3.2-eq2) · Change the size coordinate

$$
\begin{aligned}
n_D&=n_x\,\frac{dx}{dD}=\frac{n_x}{D\ln10},\\
\beta_{\mathrm{ext}}&=\int C_{\mathrm{ext}}\,n_D\,dD=\int C_{\mathrm{ext}}\,n_x\,dx .
\end{aligned}
$$

<a id="theory-8.3.2-p5"></a>
The factor $1/(D\ln10)$ is the Jacobian. Leave it out and the units no longer give m⁻¹. Now cut the integral at the bin edges. Bin $i$ runs from diameter $a_i$ to $b_i$. If the bin holds any particles, so that $N_i>0$, multiply and divide its part by $N_i$.

<a id="theory-8.3.2-eq3" tabindex="-1"></a>
[Equation 8.3.2.3](#theory-8.3.2-eq3) · The mean that makes the bin sum exact

$$
\begin{aligned}
N_i&=\int_{x(a_i)}^{x(b_i)}n_x\,dx,\\
\overline{C}_i&=\frac{1}{N_i}\int_{x(a_i)}^{x(b_i)}C_{\mathrm{ext}}\,n_x\,dx .
\end{aligned}
$$

<a id="theory-8.3.2-p6"></a>
The product $N_i\overline{C}_i$ is the bin’s part of the integral, and adding the parts gives [Equation 8.3.2.1](#theory-8.3.2-eq1). An empty bin has no defined mean and contributes zero. In our population $n_x$ is a constant $10^9$ m⁻³ per decade, so each mean is a plain average over $x$. Integrating numerically over $D$ with the Jacobian gives the same total to within rounding error.

</details>

### Why one midpoint fails

<a id="theory-8.3.2-p7"></a>
It is tempting to calculate a single sphere at the middle of each bin. On a logarithmic scale the middle of the lower bin is 224 nm, and the cross section of a sphere that size is 81% below the bin’s average. The cross section grows 3350-fold between 100 and 500 nm. The largest particles in the bin do most of the work, and the midpoint misses them. In the upper bin the midpoint is only 1.5% low. Together the two midpoints give 0.494 km⁻¹, 11.6% too little.

<a id="theory-8.3.2-p8"></a>
Finer slices repair this. Four slices in each bin give an error of +0.7%, eight give −0.3% and 64 give −0.007%. The sign flips on the way, so one good result on a coarse grid could be luck. Keep refining until the quantity you need stops changing [[4]](#mtl "Mishchenko, Travis & Lacis (2002) · p. 160 · Increase the number of size points until every quantity of interest converges."). This program uses 2000 slices per bin. Particula takes the radius in metres. The last step looks ahead to a 1 km path. Each metre takes the same fraction of whatever light reaches it, which leads to the exponential in [Section 8.3.3](#theory-8.3.3).

```python
import numpy as np
from particula.optics import get_cross_sections, get_mie_efficiencies

vacuum_wavelength = 550e-9  # m
number_per_decade = 1e9  # particles per m³ of air
bin_edges = np.array([100e-9, 500e-9, 1000e-9])  # diameter, m
slices_per_bin = 2000

bin_number = number_per_decade * np.diff(np.log10(bin_edges))  # m⁻³
bin_extinction = []
for lower_edge, upper_edge, number_concentration in zip(
    bin_edges[:-1], bin_edges[1:], bin_number, strict=True
):
    # Equal steps in log diameter hold equal numbers of these particles.
    slice_edges = np.geomspace(lower_edge, upper_edge, slices_per_bin + 1)
    slice_radii = np.sqrt(slice_edges[:-1] * slice_edges[1:]) / 2  # m
    efficiencies = get_mie_efficiencies(
        slice_radii, vacuum_wavelength, 1.5, medium_index=1.0
    )
    slice_areas = get_cross_sections(efficiencies, slice_radii).extinction
    bin_extinction.append(number_concentration * slice_areas.mean())  # m⁻¹

total_extinction = sum(bin_extinction)  # m⁻¹
for number_concentration, contribution in zip(
    bin_number, bin_extinction, strict=True
):
    print(
        f"{number_concentration / 1e6:.1f} cm⁻³, "
        f"{contribution * 1e3:.3f} km⁻¹, "
        f"{contribution / total_extinction:.1%} of extinction"
    )

# Every metre removes the same fraction of the light that reaches it.
path_length = 1000  # m
direct_transmission = np.exp(-total_extinction * path_length)
print(f"{total_extinction * 1e3:.3f} km⁻¹, {direct_transmission:.3f} left")
```

<a id="theory-8.3.2-p9"></a>
For each bin it prints the number, the contribution to the coefficient and the share. The last line gives a total of 0.558 km⁻¹ and a direct transmission of 0.572 after 1 km.

### When the width is counted twice

<a id="theory-8.3.2-p10"></a>
A quieter mistake is to multiply the bin numbers by their widths again. Even with the correct mean areas, that gives 0.196 km⁻¹, only 35% of the true value. The units still look right, because a width in decades has none. On a grid where every bin is exactly one decade wide, the extra factor is 1 and the mistake is invisible. Test your code on unequal bins.

<a id="theory-8.3.2-p11"></a>
We now know what one metre of this air does to the beam. What happens over a thousand metres, especially if the particles are not spread evenly?

<a id="theory-8.3.3"></a>
## 8.3.3 Path integration and optical depth

<a id="theory-8.3.3-p1"></a>
Let $I(s)$ be the irradiance of the direct beam, in W m⁻², after it has travelled a distance $s$, and let $I(0)$ be its starting value. Each metre removes a fraction of the light that reaches it, so later metres have less to remove. Adding the local coefficient along the path gives the optical depth $\tau$, which has no units. The direct transmission $T$ is the fraction of the original beam that has not been scattered or absorbed,

<a id="theory-8.3.3-eq1"></a>
[Equation 8.3.3.1](#theory-8.3.3-eq1)

$$
\tau(s)=\int_0^s\beta_{\mathrm{ext}}(s')\,ds',\qquad
T=\frac{I(s)}{I(0)}=e^{-\tau}.
$$

<a id="theory-8.3.3-p2"></a>
Here $s'$ marks positions between the start and $s$. For a uniform population of sparse, randomly placed particles, the exponential holds for the direct beam at any depth [[3]](#m06 "Mishchenko, Travis & Lacis (2006) · p. 206, Eq. 8.12.4 · Exponential attenuation of the unscattered, coherent beam for spheres, with all orders of multiple scattering included."). Our derivation extends it to a coefficient that varies along the path. For our air over 1 km, $\tau=0.558$ and $T=0.572$. A second kilometre of the same air keeps 57.2% of what the first let through, so the transmission becomes $0.572^2=0.327$. Doubling the number of particles in the first kilometre does the same. For a volcanic plume, [build the optical depth from the mass of solution overhead](../chemistry/volcanic-sulfate.md#theory-15.2.2-p3).

<details class="theory-proof">
<summary>Show full derivation · Multiply the thin slices</summary>

<a id="theory-8.3.3-p3"></a>
Take the thin-slice loss from [Equation 8.3.1.2](#theory-8.3.1-eq2), let the coefficient vary along the path, and divide by $I$.

<a id="theory-8.3.3-eq2" tabindex="-1"></a>
[Equation 8.3.3.2](#theory-8.3.3-eq2) · Integrate the fractional loss

$$
\begin{aligned}
\frac{dI}{I}&=-\beta_{\mathrm{ext}}(s')\,ds',\\
\ln\frac{I(s)}{I(0)}&=-\int_0^s\beta_{\mathrm{ext}}(s')\,ds'=-\tau(s).
\end{aligned}
$$

<a id="theory-8.3.3-p4"></a>
Take the exponential of both sides to recover [Equation 8.3.3.1](#theory-8.3.3-eq1). For two layers in a row, the integral splits into $\tau_1+\tau_2$.

<a id="theory-8.3.3-eq3" tabindex="-1"></a>
[Equation 8.3.3.3](#theory-8.3.3-eq3) · Depths add and transmissions multiply

$$
T=e^{-(\tau_1+\tau_2)}=e^{-\tau_1}\,e^{-\tau_2}=T_1T_2 .
$$

<a id="theory-8.3.3-p5"></a>
The order of the layers drops out. For the packed column, $\tau=(4\beta_{\mathrm{ext}})(250\ \mathrm{m})+0$, which equals $\beta_{\mathrm{ext}}(1000\ \mathrm{m})$. With no particles, $\tau=0$ and $T=1$.

</details>

<a id="theory-8.3.3-p6"></a>
Now move the particles without adding any. Pack the whole kilometre’s worth into the first 250 m, at four times the concentration, and leave 750 m of clear air behind it. In a third arrangement, put the dense layer last.

| Distance (m) | Spread evenly | Dense layer first | Dense layer last |
| ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 1 |
| 250 | 0.870 | 0.572 | 1 |
| 500 | 0.756 | 0.572 | 1 |
| 1000 | 0.572 | 0.572 | 0.572 |

<a id="theory-8.3.3-p7"></a>
[Figure 8.3.3.1](#theory-8.3.3-fig1) shows how the size distribution shapes the transmitted beam. In the upper panel, the two shaded areas are the bins’ contributions to the coefficient, and the narrower bin on the right holds most of the area. In the lower panel, the packed column, drawn dashed, has done all its dimming by 250 m, and the two curves meet at 1000 m. A reading at the far end cannot tell you where the particles were.

<a id="theory-8.3.3-fig1"></a>
![Two panels. Above, extinction per decade of diameter rises steeply from 100 nm, with ripples above about 700 nm and a peak near 900 nm. Spheres of 100–500 nm are 70% of the particles and add 0.070 per kilometre. Spheres of 500–1000 nm are 30% and add 0.488, for a total of 0.558. Below, direct light falls along 1000 m. At 500 m, 0.756 is left if the particles are spread evenly (solid line) and 0.572 if all sit in the first 250 m (dashed line). Both paths end at 0.572.](../../images/population-extinction/extinction.svg)

[Figure 8.3.3.1](#theory-8.3.3-fig1) · Calculated extinction by lossless spheres of index 1.5 in a host of index 1 at 550 nm, with 1000 particles per cubic centimetre spread evenly over the decade from 100 to 1000 nm. The lower panel compares paths with the same number of particles per unit beam area. The dashed one has four times the concentration in the shaded first 250 m, then clear host. Scattered light that reaches a detector is left out.

### Where did the other 43% go?

<a id="theory-8.3.3-p8"></a>
It is still light. These spheres absorb nothing, so they have only sent it in other directions. A real detector accepts a cone of angles and collects some of that scattered light along with the beam [[3]](#m06 "Mishchenko, Travis & Lacis (2006) · pp. 205–207, Eq. 8.12.2 · Direct and diffuse contributions to a detector facing the source."). We calculated the share for unpolarized light and a sample of our air so thin that light scatters at most once. An ideal detector that counts everything within 5° of the beam equally would collect 3.4% of the scattered light and report that much less extinction. Within 1° the figure is 0.14%. Our 1 km path is too deep for that estimate. [Section 8.5](radiative-transfer.md) follows light that scatters more than once in a different layer.

<a id="theory-8.3.3-p9"></a>
So 57% describes the direct beam alone. If you stood at the far end and looked back, some scattered light would enter your eye too. What would it do to the view?

<a id="theory-8.3.4"></a>
## 8.3.4 Contrast and visibility

<a id="theory-8.3.4-p1"></a>
Look at a black board against the horizon sky. As you back away it turns grey, because the haze between you scatters daylight toward your eye. The direct beam faded with distance, while the board gets brighter. What fades is its difference from the sky. For a weather sensor that reports how far a beam travels before only 5% remains, see [optical range in fog](../dynamics/fog-visibility.md#theory-14.1.2).

<a id="theory-8.3.4-p2"></a>
Let $L$ be radiance, the light arriving from one direction, in W m⁻² sr⁻¹ at our wavelength. Define the contrast $K$ of a dark target as the background radiance minus the target radiance, divided by the background radiance. A black target starts at $K_0=1$. The lines of sight to the target and to the sky beside it pass through the same haze, and we assume that both transmit the same fraction of light and add the same path radiance. That light cancels in the difference and remains in the background we divide by [[5]](#dbp "Duntley, Boileau & Preisendorfer (1957) · pp. 500–501, Eqs. 1–7 · Transmitted radiance plus path radiance, and the general law of contrast reduction."),

<a id="theory-8.3.4-eq1"></a>
[Equation 8.3.4.1](#theory-8.3.4-eq1)

$$
K(s)=K_0\,\frac{L_{\mathrm{back}}(0)}{L_{\mathrm{back}}(s)}\,e^{-\tau(s)}.
$$

<a id="theory-8.3.4-p3"></a>
Distance $s$ now runs from the target to you. If the background looks equally bright at both ends, the ratio is 1 and contrast fades exactly as the direct beam does. That happens for a horizon sky when the light scattered into every metre balances the light lost from it [[2]](#sp "Seinfeld & Pandis (2016) · pp. 644–645, Eqs. 15.31–15.35 · Contrast of a black target against a background that stays constant along the path.").

<details class="theory-proof">
<summary>Show full derivation · Subtract two lines of sight</summary>

<a id="theory-8.3.4-p4"></a>
Along either line of sight, extinction removes radiance and scattering adds some. Write the added part per metre as $\beta_{\mathrm{ext}}J$, where $J$ is the source radiance of the lit haze. For a target small enough not to change the lighting, both lines share the same $\beta_{\mathrm{ext}}$ and $J$ at each distance.

<a id="theory-8.3.4-eq2" tabindex="-1"></a>
[Equation 8.3.4.2](#theory-8.3.4-eq2) · Loss and gain on each line

$$
\begin{aligned}
\frac{dL_{\mathrm{target}}}{ds}&=\beta_{\mathrm{ext}}\left(J-L_{\mathrm{target}}\right),\\
\frac{dL_{\mathrm{back}}}{ds}&=\beta_{\mathrm{ext}}\left(J-L_{\mathrm{back}}\right).
\end{aligned}
$$

<a id="theory-8.3.4-p5"></a>
Subtract the first line from the second. The source $J$ cancels, whatever its value and however it varies along the path.

<a id="theory-8.3.4-eq3" tabindex="-1"></a>
[Equation 8.3.4.3](#theory-8.3.4-eq3) · The difference decays like the direct beam

$$
\begin{aligned}
\frac{d}{ds}\left(L_{\mathrm{back}}-L_{\mathrm{target}}\right)
&=-\beta_{\mathrm{ext}}\left(L_{\mathrm{back}}-L_{\mathrm{target}}\right),\\
L_{\mathrm{back}}(s)-L_{\mathrm{target}}(s)
&=\left[L_{\mathrm{back}}(0)-L_{\mathrm{target}}(0)\right]e^{-\tau(s)}.
\end{aligned}
$$

<a id="theory-8.3.4-p6"></a>
Divide by $L_{\mathrm{back}}(s)$, then multiply and divide by $L_{\mathrm{back}}(0)$ to obtain [Equation 8.3.4.1](#theory-8.3.4-eq1). In the balanced case $J=L_{\mathrm{back}}$ everywhere, so the background never changes and the ratio is 1. The coefficient may still vary along the path. A black target then has

<a id="theory-8.3.4-eq4" tabindex="-1"></a>
[Equation 8.3.4.4](#theory-8.3.4-eq4) · A black target brightens toward the sky

$$
L_{\mathrm{target}}(s)=L_{\mathrm{back}}\left(1-e^{-\tau(s)}\right).
$$

<a id="theory-8.3.4-p7"></a>
After our 1 km it has reached 43% of the sky’s radiance. Now break the balance. Keep $J$ constant and let the background start at $2J$. The contrast after 1 km is 0.728 of its starting value. Start the background at $J/2$ and it is 0.401. The direct transmission is 0.572 in all three cases.

</details>

### Choose a target and a threshold

<a id="theory-8.3.4-p8"></a>
Return to the ideal sky and let the same even haze continue as far as needed, with $\beta_{\mathrm{ext}}>0$. Choose a dark target large enough for the observer to resolve. It disappears when its contrast falls to a threshold $\varepsilon$, the smallest contrast the observer can detect. If it starts above that threshold, so that $K_0>\varepsilon>0$, setting $K=\varepsilon$ in [Equation 8.3.4.1](#theory-8.3.4-eq1) gives the ideal visual range $R$,

<a id="theory-8.3.4-eq5"></a>
[Equation 8.3.4.5](#theory-8.3.4-eq5)

$$
R=\frac{\ln(K_0/\varepsilon)}{\beta_{\mathrm{ext}}}.
$$

<a id="theory-8.3.4-p9"></a>
A common choice is an absolute contrast of 0.02 [[2]](#sp "Seinfeld & Pandis (2016) · p. 645, Eq. 15.36 · A 2% threshold for a black target gives 3.912 divided by the extinction coefficient."). The black target then lasts to $\ln(50)/0.558=7.0$ km. A pale target with $K_0=0.2$ starts at only ten times the threshold and lasts to $\ln(10)/0.558=4.1$ km. If $K_0$ starts below the threshold, you never see the target. If the haze ends after 1 km and the air beyond is clear, the black target’s contrast stays at 0.572 and this formula has no range to offer. These distances belong to the model. A forecast would also need the real particles, the humidity, the lighting and the observer.

<a id="theory-8.3.4-p10"></a>
Meteorology has a standard quantity that sounds similar. The meteorological optical range is the distance over which the luminous flux of a collimated beam from an incandescent lamp at 2700 K falls to 5% [[6]](#wmo "WMO-No. 8 (2008) · Part I, §9.1.1, p. I.9-1 · Definition of meteorological optical range."). Luminous flux weights each wavelength by the eye’s sensitivity, and the definition needs no target. Putting 5% into our formula for a black target gives 5.4 km. That is only a 550 nm analogue, because extinction can vary across the lamp’s visible light.

### What did an observer see in real fog?

<a id="theory-8.3.4-p11"></a>
Early on 30 July 1941, in fog on Nantucket Island, an observer reported the farthest black plywood mark that could be seen steadily. The marks stood in a line, 100 ft or about 30 m apart, and a light beam ran parallel to them about 76 m away. For 17 paired readings over 21 minutes, the reported means were 12.4% of the beam transmitted per 250 m and a visual range of 0.409 km [[7]](#nbs "Douglas & Booker (1977) · pp. 7-2 and 7-4, and Table 7.1, p. 7-11 · Marks, beam and minute-by-minute readings for one fog period. Pp. 7-10 and 7-12, Fig. 7.2 · Threshold fitted to the daytime campaign."). If both paths shared one uniform extinction coefficient, the beam gives $-\ln(0.124)/0.250=8.35$ km⁻¹ and the product $\beta_{\mathrm{ext}}R$ is about 3.4. For a black target and an ideal sky, that implies a threshold near 0.033. A fit to the campaign’s daytime observations, excluding the Weather Bureau readings, gave 0.055, a product of 2.9.

<a id="theory-8.3.4-p12"></a>
The inferred threshold depends on which observations we use. It cannot test the formula it came from. Contrast itself was not measured. The true limit could also lie up to one spacing beyond the last mark seen, which would raise the product by about 0.25. The beam was broadband, and the table gives no humidity or particle sizes. The fog cannot check our synthetic spheres, whose 7.0 km remains a calculation.

<a id="theory-8.3.4-p13"></a>
We could calculate extinction for our own spheres because we chose the whole size spectrum. Suppose a record had kept only two summaries of the sizes, along with the amount of material. Would that have been enough?

<a id="theory-8.3.5"></a>
## 8.3.5 Effective radius, variance and the limits of moment summaries

<a id="theory-8.3.5-p1"></a>
Weight each sphere by its projected area. The effective radius $r_{\mathrm{eff}}$ is the area-weighted mean radius, and the effective variance $v_{\mathrm{eff}}$ is the area-weighted mean of the squared departure of each radius from $r_{\mathrm{eff}}$, divided by $r_{\mathrm{eff}}^2$ [[4]](#mtl "Mishchenko, Travis & Lacis (2002) · p. 161, Eqs. 5.248–5.250 · Effective radius and variance from integrals over radius."). In the [diameter moments](../properties/modes-moments.md#theory-3.2.1-eq1) $M_2$, $M_3$ and $M_4$ of Section 3.2,

<a id="theory-8.3.5-eq1"></a>
[Equation 8.3.5.1](#theory-8.3.5-eq1)

$$
r_{\mathrm{eff}}=\frac{M_3}{2M_2},\qquad
v_{\mathrm{eff}}=\frac{M_2M_4}{M_3^2}-1 .
$$

<a id="theory-8.3.5-p2"></a>
Build two new populations from exact sizes, with the same material and light as before. Both have a projected area of $10^{-4}$ m² per cubic metre of air. The first puts a quarter of that area in 250 nm spheres and the rest in 750 nm spheres. The second puts three quarters in 500 nm spheres and the rest in 1000 nm spheres.

| Quantity | 250 and 750 nm | 500 and 1000 nm |
| --- | ---: | ---: |
| Effective radius (nm) | 312.5 | 312.5 |
| Effective variance | 0.12 | 0.12 |
| Projected area (m² m⁻³) | $10^{-4}$ | $10^{-4}$ |
| Particle volume (m³ m⁻³) | $4.17\times10^{-11}$ | $4.17\times10^{-11}$ |
| Number (cm⁻³) | 679 | 414 |
| Extinction at 550 nm (km⁻¹) | 0.3426 | 0.3274 |

<a id="theory-8.3.5-p3"></a>
Radius, variance, area and volume all agree. The numbers of particles differ, and the second population’s extinction coefficient is 4.5% lower. To see why, write extinction as the projected area per volume of air, $G$, times the area-weighted mean [efficiency](cross-sections.md#theory-8.1.2-p2) $\overline{Q}$,

<a id="theory-8.3.5-eq2"></a>
[Equation 8.3.5.2](#theory-8.3.5-eq2)

$$
\beta_{\mathrm{ext}}=G\,\overline{Q}_{\mathrm{ext}} .
$$

<a id="theory-8.3.5-p4"></a>
We fixed $G$. The two moments fix the mean and spread of the sizes, but $\overline{Q}$ depends on the efficiency at each size actually present. Those are 0.654 and 4.350 in the first population, and 3.325 and 3.121 in the second. If efficiency followed a straight line or a parabola in diameter, its average would need only the mean and the mean square of the diameter. Our two populations share both, so their extinction would match. The real curve rises steeply, peaks and turns down between these sizes.

<details class="theory-proof">
<summary>Show full derivation · Match two moments and miss the efficiency</summary>

<a id="theory-8.3.5-p5"></a>
Let $w_k$ be the share of the projected area held by spheres of diameter $D_k$. The number concentration of size $k$ is $N_k=4Gw_k/(\pi D_k^2)$. Put this into the moments of [Equation 8.3.5.1](#theory-8.3.5-eq1). Each becomes an average over area, written with angle brackets.

<a id="theory-8.3.5-eq3" tabindex="-1"></a>
[Equation 8.3.5.3](#theory-8.3.5-eq3) · Moments as averages over area

$$
\begin{aligned}
r_{\mathrm{eff}}&=\frac12\langle D\rangle,\qquad
\langle D\rangle=\sum_kw_kD_k,\\
v_{\mathrm{eff}}&=\frac{\langle D^2\rangle}{\langle D\rangle^2}-1 .
\end{aligned}
$$

<a id="theory-8.3.5-p6"></a>
Work in nm. The first population has $\langle D\rangle=\tfrac14(250)+\tfrac34(750)=625$ and the second has $\tfrac34(500)+\tfrac14(1000)=625$. Their mean squares are both 437,500. Then $r_{\mathrm{eff}}=312.5$ nm and $v_{\mathrm{eff}}=437500/625^2-1=0.12$ for each. The particle volume per volume of air is $\tfrac23G\langle D\rangle$, so it matches too.

<a id="theory-8.3.5-eq4" tabindex="-1"></a>
[Equation 8.3.5.4](#theory-8.3.5-eq4) · The efficiencies do not average alike

$$
\begin{aligned}
\overline{Q}_{\mathrm{first}}&\approx\tfrac14(0.6544)+\tfrac34(4.3503)\approx3.4263,\\
\overline{Q}_{\mathrm{second}}&\approx\tfrac34(3.3246)+\tfrac14(3.1210)\approx3.2737 .
\end{aligned}
$$

<a id="theory-8.3.5-p7"></a>
Average a parabola in $D$ and you get a constant, a multiple of $\langle D\rangle$ and a multiple of $\langle D^2\rangle$. Those averages match here, so any parabola would give both populations the same $\overline{Q}$. A constant and a straight line are special cases. The mismatch comes from the part of the real curve that no parabola follows.

</details>

<a id="theory-8.3.5-p8"></a>
Many smooth distributions with the same effective radius and variance have similar dimensionless properties, such as the mean efficiency [[4]](#mtl "Mishchenko, Travis & Lacis (2002) · p. 285, with Table 10.1, p. 284 · Similar dimensionless properties expected at equal effective radius and variance."). You still have to supply the amount of area or volume. Our two populations match in both, yet their coefficients differ by 4.5%. That may be close enough for your purpose, but check how far the efficiency departs from a parabola across your sizes.

### Change the light

<a id="theory-8.3.5-p9"></a>
Try predicting one more case. Leave both populations alone, keep the index at 1.5 and switch to a wavelength of 450 nm. Is the second population’s extinction coefficient still 4.5% lower?

<a id="theory-8.3.5-p10"></a>
It is now 13.9% higher. At 650 nm it is 15.9% lower. Every moment stayed the same. Changing the wavelength changed each sphere’s [size parameter](sphere-limits.md#theory-8.2.1-p4), and the efficiencies shifted by different amounts.

> Multiply each bin’s number concentration by its mean cross section and sum to get the extinction coefficient. Integrate that coefficient along the path to get optical depth $\tau$. The fraction of the direct beam left is $e^{-\tau}$. To say how far someone can see, you also need the target, the sky and a threshold.

<a id="theory-8.3.5-p11"></a>
In our air 30.1% of the spheres supplied 87.4% of the extinction coefficient because, on average, a sphere wider than 500 nm removes 16 times as much light as a narrower one. All of that light went somewhere. Some barely turned aside and could slip into a detector’s cone, and some crossed another line of sight and washed out a distant target. Extinction counts the light that left without saying which way it went. [Section 8.4](phase-functions.md) follows it.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="bh"></a>
[1] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pages refer to the 1998 paperback edition, Wiley-VCH printing, ISBN 9780471293408. §3.4.1, pp. 79–80, Eqs. 3.46–3.47. Return to [the sum over particles](#theory-8.3.1-p2) or [the thin slab](#theory-8.3.1-p4).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §15.1.4, pp. 640–641. §15.2, pp. 644–645, Eqs. 15.31–15.36. §15.3, p. 647, Eq. 15.37. Return to [particle spacing](#theory-8.3.1-p5), [the size integral](#theory-8.3.2-p4), [constant background](#theory-8.3.4-p3) or [the 2% threshold](#theory-8.3.4-p9).

<a id="m06"></a>
[3] Michael I. Mishchenko, Larry D. Travis and Andrew A. Lacis (2006). *Multiple Scattering of Light by Particles*. Cambridge University Press. ISBN 9780521834902. [Authors’ electronic edition at NASA GISS](https://www.giss.nasa.gov/staff/mmishchenko/books/Book3.pdf). §8.11, pp. 200–201. §8.12, pp. 205–207, Eqs. 8.12.2 and 8.12.4. Return to [random positions](#theory-8.3.1-p5), [the direct beam](#theory-8.3.3-p2) or [the detector](#theory-8.3.3-p8).

<a id="mtl"></a>
[4] Michael I. Mishchenko, Larry D. Travis and Andrew A. Lacis (2002). *Scattering, Absorption, and Emission of Light by Small Particles*. Cambridge University Press. ISBN 9780521782524. [Authors’ electronic edition at NASA GISS](https://www.giss.nasa.gov/pubs/books/2002_Mishchenko_mi06300n/). Checked in the third electronic release, which keeps the printed page numbers. Pp. 160–161, Eqs. 5.248–5.250. Pp. 284–285, Table 10.1. Return to [grid refinement](#theory-8.3.2-p8), [effective radius and variance](#theory-8.3.5-p1) or [smooth distributions](#theory-8.3.5-p8).

<a id="dbp"></a>
[5] Seibert Q. Duntley, Almerian R. Boileau and Rudolph W. Preisendorfer (1957). Image Transmission by the Troposphere I. *Journal of the Optical Society of America* 47, 499–506. [doi:10.1364/JOSA.47.000499](https://doi.org/10.1364/JOSA.47.000499). [Free reprint in SIO Reference 63-2](https://misclab.umeoce.maine.edu/education/VisibilityLab/reports/SIO_63-2.pdf). Pp. 500–501, Eqs. 1–7. Their contrast has the opposite sign for a dark target. [Return to the contrast law](#theory-8.3.4-p2).

<a id="wmo"></a>
[6] World Meteorological Organization (2008). *Guide to Meteorological Instruments and Methods of Observation*, WMO-No. 8, 7th ed. [Copy at the US National Weather Service](https://www.weather.gov/media/epz/mesonet/CWOP-WMO8.pdf). Part I, §9.1.1, p. I.9-1. Later editions exist. [Return to meteorological optical range](#theory-8.3.4-p10).

<a id="nbs"></a>
[7] C. A. Douglas and R. L. Booker (1977). *Visual Range: Concepts, Instrumental Determination, and Aviation Applications*. National Bureau of Standards Monograph 159. [Free copy at NIST](https://nvlpubs.nist.gov/nistpubs/Legacy/MONO/nbsmonograph159.pdf). Pp. 7-2 and 7-4, and Table 7.1, p. 7-11. Fig. 7.2, pp. 7-10 and 7-12. The extinction coefficient, the products and the 0.033 are our calculations. [Return to the Nantucket fog](#theory-8.3.4-p11).
