---
theorySection: true
theorySymbols:
  D: diameter@theory-10.10.1-p2
  V: local-pulse-height@theory-10.10.1-p2
  γ: local-detector-gain@theory-10.10.1-p2
  I: local-incident-irradiance@theory-10.10.1-p2
  C: local-collected-cross-section@theory-10.10.1-p2
  n: local-real-refractive-index@theory-10.10.1-p2
  Ω: local-solid-angle@theory-10.10.1-p3
  α: local-cone-half-angle@theory-10.10.1-p3
  θ: local-scattering-angle@theory-10.10.1-p8
  φ: local-azimuth@theory-10.10.1-p8
  β: local-angle-from-lens-axis@theory-10.10.1-p10
  π: local-circle-constant@theory-10.10.1-p10
  s: local-log-response-slope@theory-10.10.1-p15
  u: local-standard-uncertainty@theory-10.10.1-p15
  K: local-small-sphere-contrast@theory-10.10.2-p3
  k: local-wavenumber@theory-10.10.2-p4
description: Follow one pulse of light to two different sphere sizes, see how calibration turns the pulse into a diameter, and choose measurements that can test that size.
---

# 10.10 Optical counters and spectrometers

<a id="theory-10.10"></a>
<a id="theory-10.10-fig1"></a>
![Two spheres cross the same light beam in separate passages. The solid blue sphere is 431 nm across with refractive index 1.59. The striped orange sphere is 473 nm across with index 1.53. The two light pulses below reach the same height.](../../images/optical-counters/toc.svg)

<a id="theory-10.10-p1"></a>
An optical counter records a flash of scattered light as an electrical pulse. Can particles of different sizes give the same pulse height, the peak voltage? Yes. In our model, two spheres cross a beam at the same peak irradiance and detector gain. One measures 431 nm across and the other 473 nm, rounded to the nearest nanometer. They give equal peak voltages even though the larger sphere has 32% more volume. The difference lies in how their materials bend light. A counter calibrated with the first material reports 431 nm for both. Even with a single material, several diameters can give the same peak. How can we tell when to trust the size label?

## Knowledge graph

<a id="theory-10.10-fig2"></a>
<img src="../../images/optical-counters/graph.svg" width="460" alt="The particle appears above the instrument and the size claims below it. A dashed link asks whether the calibration spheres match the particle in index and shape. Diameter, index and shape act with the light and lens to set the pulse height. Water uptake can change both size and index. At the center, one pulse fits two calculated dry spheres, 431 nm at index 1.59 and 473 nm at index 1.53. Calibration with model spheres of index 1.59 turns the pulse into a size label of 431 nm, although the sphere of index 1.53 is 473 nm across. A mobility check tests the label with drag and charge instead of light. Shape and water still matter to that check." />

<a id="theory-10.10-p2"></a>
Start with the equal peaks in the center. Follow the thick arrow to the 431 nm label and follow “sets the scale” back to the calibration curve at lower right. The dashed link asks whether the particle matches the spheres used for calibration. The solid blue sphere has refractive index 1.59 and the striped orange one 1.53. This index is the speed of light in vacuum divided by its phase speed in the material. Water uptake can enlarge a salt particle and lower its index. Both changes affect the pulse height. The [mobility check](mobility-scans.md#theory-10.7.1-p1) tests the label through charge and drag. Shape and water uptake can also change the drag.

<a id="theory-10.10.1"></a>
## 10.10.1 Pulse height and optical calibration

<a id="theory-10.10.1-p1"></a>
[Section 10.9](impactors-cyclones-and-electrical-collection-stages.md#theory-10.9.3-p25) ended with a particle crossing a beam of light. An *optical counter* detects the flash that the particle scatters. Each flash becomes an electrical pulse. The counter sorts pulses by height and uses a calibration curve to turn height into size [[1]](#bh "Bohren & Huffman (1983) · §13.5, pp. 403–404 · Single-particle pulses sorted by height and converted with a calibration curve."). It never sees an outline. Before interpreting a missing size class, ask [which particles reached the beam](inlet-sampling.md#theory-10.1.1-eq1).

<a id="theory-10.10.1-p2"></a>
How does the particle set the height? Let a sphere of diameter $D$ and real refractive index $n$ (here an optical property) cross a beam of irradiance $I$, in W m⁻². Its [scattering cross section](../optics/sphere-limits.md#theory-8.2.1-p1) is the total scattered power divided by $I$. The lens catches only part of that power. Call the corresponding area the **collected cross section** $C_{\text{col}}$. We quote it in nm², where $1\,\mathrm{nm}^2=10^{-18}\,\mathrm{m}^2$. For a detector with linear gain $\gamma$, in volts per watt, use the area in m² to obtain the peak voltage $V$.

<a id="theory-10.10.1-eq1"></a>
[Equation 10.10.1.1](#theory-10.10.1-eq1) · Pulse height for a linear detector

$$
V=\gamma\,I\,C_{\text{col}}(D,n).
$$

<a id="theory-10.10.1-p3"></a>
When gain and irradiance are known, dividing the peak voltage by $\gamma I$ gives an area in m². This is what we mean by a pulse expressed as an area. To predict it, add the scattering over the directions that the lens accepts. A small set of directions covers a solid angle $d\Omega$, in steradians. The scattering cross section per steradian is $dC_{\text{sca}}/d\Omega$. Our ideal lens faces the beam from the side, at 90°. It accepts light uniformly inside a circular cone of half-angle $0<\alpha<90^\circ$ about its own axis.

<a id="theory-10.10.1-eq2"></a>
[Equation 10.10.1.2](#theory-10.10.1-eq2) · Scattering collected by the lens

$$
C_{\text{col}}(D,n)=\int_{\text{lens}}\frac{dC_{\text{sca}}}{d\Omega}\,d\Omega.
$$

<a id="theory-10.10.1-p4"></a>
Bohren and Huffman write the response of a real counter in the same way, with added weights for its optics, light source and detector [[1]](#bh "Bohren & Huffman (1983) · §13.5, p. 404, unnumbered response integral · Geometry and spectral weights times the differential scattering cross section. We set one wavelength and uniform collection."). We use unpolarized light of vacuum wavelength 405 nm and dry, uniform, nonabsorbing spheres in air of index 1. With $\alpha=52^\circ$ the lens accepts scattering angles from 38° to 142°. At each angle it collects only the arc facing the lens, a fraction of the full ring around the beam. The ARM network handbook gives this wavelength and range for its modified portable optical particle spectrometer (POPS) [[2]](#arm "Petters & Petters (2026) · §1.2, pp. 5–6 · 405 nm laser and a mirror at 90° to the beam that captures 38° to 142°."). Our uniform lens and unpolarized beam are simplifications, so the numbers below do not predict a POPS reading.

### What size does the counter assign?

<a id="theory-10.10.1-p5"></a>
Gain and irradiance are hard to know well enough, so calibrate with spheres of known size and index $n_{\text{cal}}$. If a later particle crosses the same beam at the same position and gain, those factors cancel. Each crossing in the calibrated range gives a candidate **optical diameter** $D_{\text{opt}}$. A counter that reports one size must choose among any competing crossings.

<a id="theory-10.10.1-eq3"></a>
[Equation 10.10.1.3](#theory-10.10.1-eq3) · The calibration sphere with the same pulse

$$
C_{\text{col}}(D_{\text{opt}},n_{\text{cal}})=C_{\text{col}}(D,n).
$$

<a id="theory-10.10.1-p6"></a>
This is another [equivalent diameter](../properties/equivalent-diameters.md#theory-3.4.1-p1), matched by light instead of volume or settling speed. It belongs to a wavelength, a lens and a calibration material. Take $n_{\text{cal}}=1.59$ for a reference scale and 1.53 for a second material. Both values are illustrative inputs. A pulse worth 40,000 nm² meets the first curve at 430.9 nm and the second at 472.6 nm. On this reference scale both spheres read 431 nm.

<a id="theory-10.10.1-p7"></a>
Could we use a narrower lens and recover the same calibration just by adjusting the gain? Compare two spheres, each 400 nm across, with the same two indices.

| Lens half-angle | Share of all directions | $n=1.59$ (nm²) | $n=1.53$ (nm²) | Second ÷ first |
| --- | ---: | ---: | ---: | ---: |
| 52° | 19.2% | 34,382 | 29,769 | 0.87 |
| 30° | 6.7% | 7,515 | 5,840 | 0.78 |

The larger lens covers 2.9 times the solid angle but collects 4.6 times the light from the first sphere and 5.1 times from the second. Even for index 1.59 alone, that factor falls from 4.6 at 400 nm to 3.5 at 200 nm. No single gain converts one lens into the other. A calibration made with one geometry does not transfer to another.

<details class="theory-proof">
<summary>Show full derivation · Which directions enter a side lens</summary>

<a id="theory-10.10.1-p8"></a>
For $0<\alpha<90^\circ$, send the beam along $z$ and point the lens along $x$. A scattered ray leaves at angle $\theta$ from the beam and azimuth $\varphi$ around it, measured from the $x$ direction. The ray's component along the lens axis is $\sin\theta\cos\varphi$. The lens accepts the ray when that component is at least $\cos\alpha$.

<a id="theory-10.10.1-eq4" tabindex="-1"></a>
[Equation 10.10.1.4](#theory-10.10.1-eq4) · Accepted part of each ring

$$
\begin{aligned}
\sin\theta\cos\varphi &\ge \cos\alpha,\\
|\varphi| &\le \varphi_{\text{max}}(\theta),\\
\varphi_{\text{max}}(\theta)
&=\arccos\!\left(\frac{\cos\alpha}{\sin\theta}\right).
\end{aligned}
$$

<a id="theory-10.10.1-p9"></a>
A solution exists only for $\theta$ within $\alpha$ of 90°. This gives 38° to 142° for a 52° lens. For unpolarized light and a uniform sphere, scattering does not depend on $\varphi$. Each ring from [Section 8.4](../optics/phase-functions.md#theory-8.4.3-p1) therefore contributes an arc of width $2\varphi_{\text{max}}$. Use radians for arc widths and angle increments. Write $d\Omega=\sin\theta\,d\theta\,d\varphi$ and integrate over $\varphi$.

<a id="theory-10.10.1-eq5" tabindex="-1"></a>
[Equation 10.10.1.5](#theory-10.10.1-eq5) · One integral over scattering angle

$$
C_{\text{col}}=\int_{90^\circ-\alpha}^{90^\circ+\alpha}
\frac{dC_{\text{sca}}}{d\Omega}\,
2\varphi_{\text{max}}(\theta)\,\sin\theta\,d\theta.
$$

<a id="theory-10.10.1-p10"></a>
Check the geometry with scattering that is equal in every direction. Dividing the collected area by that constant scattering per steradian must give the solid angle of the lens. Measure an angle $\beta$ from the lens axis instead, where every ring is complete and covers $2\pi\sin\beta\,d\beta$.

<a id="theory-10.10.1-eq6" tabindex="-1"></a>
[Equation 10.10.1.6](#theory-10.10.1-eq6) · Solid angle of the lens

$$
\begin{aligned}
\Omega_{\text{lens}}&=\int_0^{\alpha}2\pi\sin\beta\,d\beta\\
&=2\pi(1-\cos\alpha).
\end{aligned}
$$

<a id="theory-10.10.1-p11"></a>
This is 2.415 sr at 52° and 0.842 sr at 30°, out of $4\pi$ for all directions. Integrating [Equation 10.10.1.5](#theory-10.10.1-eq5) numerically with the scattering term replaced by 1 returns the same values. The solid angle formula also gives $4\pi$ at 180°. The side-lens arc formula above applies only below 90°. A complete band from 38° to 142° around the beam would cover 9.90 sr. The stated range of angles therefore does not define the lens by itself.

</details>

<a id="theory-10.10.1-p12"></a>
Particula calculates the scattering per steradian for a sphere. We supply the lens geometry and calibration here. To find possible sizes, look for crossings of the measured level on the predicted curve.

<details>
<summary>Run the calculation and compare the output</summary>

In the code, `matching_diameters` scans a size range and refines the crossings it detects on a 0.5 nm grid. A grid can miss two close crossings or a point where the curve just touches the level.

```python
import numpy as np
from particula.optics import (
    get_differential_cross_sections,
    get_mie_coefficients,
    get_scattering_amplitudes,
)
from scipy.optimize import brentq

WAVELENGTH = 405.0  # nm in vacuum, with air treated as index 1
nodes, weights = np.polynomial.legendre.leggauss(100)


def collected_area(diameter, index, half_angle=52.0):
    """Return scattering into an ideal lens at 90 degrees, in nm²."""
    if not 0 < half_angle < 90:
        raise ValueError("Choose a half-angle between 0 and 90 degrees")
    half_angle = np.deg2rad(half_angle)
    # This change of variable keeps the rim of the lens smooth.
    position = np.pi / 2 * nodes
    angle = np.pi / 2 + half_angle * np.sin(position)
    step = np.pi / 2 * weights * half_angle * np.cos(position)
    arc = 2 * np.arccos(np.minimum(np.cos(half_angle) / np.sin(angle), 1))
    size_parameter = np.pi * np.atleast_1d(diameter) / WAVELENGTH
    amplitudes = get_scattering_amplitudes(
        get_mie_coefficients(index, size_parameter), angle
    )
    per_steradian = get_differential_cross_sections(
        *amplitudes, WAVELENGTH * 1e-9
    ).unpolarized
    return per_steradian @ (arc * np.sin(angle) * step) * 1e18


def matching_diameters(level, index, low, high):
    """Return the diameters in nm whose collected area equals the level."""

    def excess(diameter):
        return collected_area(diameter, index) - level

    grid = np.append(np.arange(low, high, 0.5), high)
    crossing = np.flatnonzero(np.diff(np.sign(excess(grid))))
    return np.unique(
        [brentq(lambda diameter: excess(diameter)[0], grid[i], grid[i + 1]) for i in crossing]
    )


for half_angle in (52, 30):
    areas = [collected_area(400, index, half_angle)[0] for index in (1.59, 1.53)]
    print(f"400 nm, {half_angle} degrees: {areas[0]:.0f} and {areas[1]:.0f} nm²")
for index in (1.59, 1.53):
    print(f"40000 nm², matches in nm at index {index}:", matching_diameters(4e4, index, 150, 700).round(1))
print("130000 nm², matches in nm at index 1.59:", matching_diameters(1.3e5, 1.59, 880, 1000).round(4))
```

```text
400 nm, 52 degrees: 34382 and 29769 nm²
400 nm, 30 degrees: 7515 and 5840 nm²
40000 nm², matches in nm at index 1.59: [430.9]
40000 nm², matches in nm at index 1.53: [472.6]
130000 nm², matches in nm at index 1.59: [889.919  903.4985 930.4442 957.1898 978.5349 999.4962]
```

</details>

### Does knowing the material settle the size?

<a id="theory-10.10.1-p13"></a>
Not always. Return to the 52° lens. Keep the index at 1.59 and raise the pulse to 130,000 nm². Between 880 and 1000 nm, six diameters match.

<a id="theory-10.10.1-fig1"></a>
<img src="../../images/optical-counters/response.svg" width="460" alt="Two stacked line plots of collected scattering cross section against sphere diameter. In panel a, a pulse level of 40 thousand square nanometers meets the refractive index 1.59 curve at 431 nm and the 1.53 curve at 473 nm. In panel b, the 1.59 curve rises and falls between 880 and 1000 nm, crossing a level of 130 thousand square nanometers at about 890, 903, 930, 957, 979 and 999 nm." />

**Figure 10.10.1.1.** One pulse can fit several diameters. (a) At 40,000 nm², changing the index moves the match from 431 to 473 nm. (b) At 130,000 nm², one index gives six matches between 880 and 1000 nm. The labels round the original roots directly to whole nm. The vertical axis in (b) starts at 100,000 nm². Both panels use the ideal 52° lens, 405 nm light and dry spheres.

<a id="theory-10.10.1-p14"></a>
Light scattered by different parts of the sphere interferes, and the result changes with size. The curve therefore rises and falls. A larger sphere can give a smaller pulse. Bohren and Huffman describe the same problem, with three sizes sharing one response [[1]](#bh "Bohren & Huffman (1983) · §13.5, p. 404 · Several sizes can produce the same response."). Each stretch between a peak and a trough is a *branch*, and each branch can offer its own answer. For this lens and index the first peak is at 709 nm. The next trough, at 728 nm, gives about 101,800 nm², the same height as 697.7 nm on the rising curve. In a scan to 1500 nm no later trough dips lower. Below that height the scan finds just one match. The exact six sizes depend on every input. Treat them as an example of ambiguity, not a table for an instrument.

<a id="theory-10.10.1-p15"></a>
**Noise adds a range to each branch.** Let $s$ be the slope of the curve on logarithmic axes, $s=(D/C_{\text{col}})\,dC_{\text{col}}/dD$. Here $u$ denotes standard uncertainty. At fixed gain and irradiance, differentiating the pulse equation gives $dV/V=s\,dD/D$. For a small relative uncertainty $u(V)/V$ in the pulse, the size on one branch is uncertain by the following amount.

<a id="theory-10.10.1-eq7"></a>
[Equation 10.10.1.7](#theory-10.10.1-eq7) · Local size uncertainty on one branch

$$
\frac{u(D)}{D}\approx\frac{1}{|s|}\,\frac{u(V)}{V}.
$$

<a id="theory-10.10.1-p16"></a>
At 431 nm the slope is 1.9, so 5% in the pulse becomes about 2.6% in size. The formula fails at a peak or trough, where $s=0$. It also says nothing about the other branches. Averaging many pulses reduces random noise but leaves all six matches in the plotted interval intact. Smoothing can leave several crossings. Choosing a branch or fitting a strictly increasing curve forces a single answer. White light and wide apertures can flatten the ripples, and two instruments of that kind had single-valued curves [[1]](#bh "Bohren & Huffman (1983) · §13.5, p. 404 · Two instruments with single-valued responses, presumably because of broadband light and large apertures."). Can we see a reversal even when the material stays the same?

### Can a real counter reverse two sizes?

<a id="theory-10.10.1-p17"></a>
Mei and Pekour sent latex spheres of known size through several counters. The most populated size channel is the peak bin. We read its midpoint in nm from the 22 May 2026 plots. Allow about 1–2% for reading the markers [[3]](#mei26 "Mei & Pekour (2026) · Figs. 4, 5 and 7, pp. 9, 11 and 14 · Peak size against nominal latex size. We digitized the markers, with about 1–2% reading uncertainty."). The passive cavity aerosol spectrometer probe (PCASP) uses 633 nm light and the ultra-high-sensitivity aerosol spectrometer (UHSAS) uses 1054 nm light [[3]](#mei26 "Mei & Pekour (2026) · Table 1, p. 2 · Wavelengths of the three optical counter types.").

| Latex (nm) | POPS 308 | POPS 434 | PCASP | UHSAS |
| ---: | ---: | ---: | ---: | ---: |
| 203 | 193 | 183 | 189 | 201 |
| 303 | 304 | 262 | 287 | 304 |
| 510 | 518 | 502 | 444 | 513 |
| 707 | 622 | 617 | 688 | 735 |
| 799 | 931 | 923 | 688 | 807 |
| 903 | 710 | 703 | 905 | 897 |

<a id="theory-10.10.1-p19"></a>
*Table note.* Mei and Pekour’s Figure 9 calls the 510 ± 7 nm batch the 500 nm challenge and rounds the peak labels to the nearest 10 nm [[3]](#mei26 "Mei & Pekour (2026) · Table 2 and Fig. 9, p. 16 · Peak bin labels in the legend, rounded to 0.01 µm.").

<a id="theory-10.10.1-p18"></a>
Both POPS units put the 903 nm spheres *below* the 799 nm spheres. The other two counters keep that pair in order, although the PCASP puts 707 and 799 nm in the same bin. The report lists a POPS collection range of 30° to 75°, different from the network handbook’s 38° to 142°. It attributes the sizing errors in this region to a response that does not rise steadily with size [[3]](#mei26 "Mei & Pekour (2026) · Table 1 and §4.1.1, p. 8 · Nonmonotonic response between 700 and 1000 nm. The text describes undersizing near 800–900 nm, while Fig. 4 shows oversizing at 799 nm."). Our ideal lens at index 1.59 gives the 903 nm sphere a pulse about 7% *higher* than the 799 nm sphere. It demonstrates ambiguity but does not predict this reversal. As a sensitivity test, changing just the assumed real index to 1.615 makes the larger sphere give about 8% less light. The ordering is sensitive to the assumed index. This test uses one material. What happens when the sample is something else?

<a id="theory-10.10.2"></a>
## 10.10.2 Refractive index, shape and humidity

<a id="theory-10.10.2-p1"></a>
Return to the pair at 40,000 nm². Calibration removed the unknown gain. The two materials still scatter differently. A sphere of 473 nm and index 1.53 is reported as 431 nm. Relative to the 473 nm sphere, the label is 9% low in diameter and 24% low in inferred volume. The error is the same for every such particle, so counting more of them will not reveal it.

<a id="theory-10.10.2-p2"></a>
Would a second lens reveal it? In our model the matched pair separates at 30°, where the 473 nm sphere gives 5.7% more light than the 431 nm sphere. That could settle a choice between two known candidates if noise is well below 5.7%. For an unknown particle, a second reading adds one number while index, absorption and shape may all be unknown.

### How large is the index error for small spheres?

<a id="theory-10.10.2-p3"></a>
For spheres much smaller than the wavelength the lens drops out. All such spheres scatter with the same angular pattern, so the lens catches the same share from each. Only the total matters. Take both indices above 1 and let $K(n)$ measure the contrast between a lossless sphere and air.

<a id="theory-10.10.2-eq1"></a>
[Equation 10.10.2.1](#theory-10.10.2-eq1) · Optical diameter in the small-sphere limit

$$
\frac{D_{\text{opt}}}{D}=\left[\frac{K(n)}{K(n_{\text{cal}})}\right]^{1/3},
\qquad K(n)=\frac{n^2-1}{n^2+2}.
$$

<details class="theory-proof">
<summary>Show full derivation · Why the lens cancels</summary>

<a id="theory-10.10.2-p4"></a>
Let $k=2\pi/\lambda$ be the wavenumber of light with wavelength $\lambda$ in air, treated as index 1. Let $\theta$ be the scattering angle from the beam. For a sphere much smaller than the wavelength and unpolarized light, the scattering per steradian has one simple form [[1]](#bh "Bohren & Huffman (1983) · Eqs. 5.4 and 5.6, pp. 131–132 · Small-sphere scattering for unpolarized light. We rewrite the radius as D/2.").

<a id="theory-10.10.2-eq2" tabindex="-1"></a>
[Equation 10.10.2.2](#theory-10.10.2-eq2) · Scattering by a small sphere

$$
\frac{dC_{\text{sca}}}{d\Omega}
=k^4\left(\frac{D}{2}\right)^{6}K(n)^2\,
\frac{1+\cos^2\theta}{2}.
$$

<a id="theory-10.10.2-p5"></a>
Only the last factor depends on direction, and it contains neither $D$ nor $n$. Its integral over the lens is the same for both spheres. Substitute into [Equation 10.10.1.3](#theory-10.10.1-eq3) and cancel the common factors.

<a id="theory-10.10.2-eq3" tabindex="-1"></a>
[Equation 10.10.2.3](#theory-10.10.2-eq3) · Equal pulses from small spheres

$$
D_{\text{opt}}^{6}\,K(n_{\text{cal}})^2=D^{6}\,K(n)^2.
$$

<a id="theory-10.10.2-p6"></a>
Take the positive sixth root to recover [Equation 10.10.2.1](#theory-10.10.2-eq1). If $n=n_{\text{cal}}$ the ratio is 1, as it should be.

</details>

<a id="theory-10.10.2-p19"></a>
For our two indices, $D_{\text{opt}}/D=0.971$ in this limit. Invert the ratio and the second sphere must be 3.0% larger than the reference. At 40,000 nm² the full calculation gives 9.7% on that same basis. The small-sphere limit is a check on the calculation, not a correction for a few hundred nanometers.

### What does added water do?

<a id="theory-10.10.2-p7"></a>
When salt takes up water, its diameter can increase while its refractive index falls. In this example those changes act in opposite directions. Suppose a dry 200 nm sphere of index 1.53 grows by a factor 1.54 in diameter. It is now 308 nm across. If volumes add and the salt stays in the particle, water occupies 73% of the volume. As an illustration, mixing the indices by volume with 1.34 for water gives 1.392. How much of the growth will the counter report?

<details>
<summary>Run the calculation and compare the output</summary>

Run the first code block above, then run this in the same session. To test wavelength alone, set `WAVELENGTH = 1054.0` and rerun just this block. Restore 405.0 afterward.

```python
dry_diameter, dry_index, water_index = 200.0, 1.53, 1.34
growth = 1.54
dry_fraction = growth**-3
wet_index = dry_fraction * dry_index + (1 - dry_fraction) * water_index
states = {
    "dry": (dry_diameter, dry_index),
    "wet": (growth * dry_diameter, wet_index),
    "wet, index kept at 1.53": (growth * dry_diameter, dry_index),
}
readings = {}
for name, (diameter, index) in states.items():
    level = collected_area(diameter, index)[0]
    (readings[name],) = matching_diameters(level, 1.59, 100, 600)
    ratio = readings[name] / readings["dry"]
    print(f"{name}: true {diameter:.0f} nm, reads {readings[name]:.0f} nm, ratio {ratio:.2f}")
```

```text
dry: true 200 nm, reads 190 nm, ratio 1.00
wet: true 308 nm, reads 229 nm, ratio 1.21
wet, index kept at 1.53: true 308 nm, reads 275 nm, ratio 1.45
```

</details>

<a id="theory-10.10.2-p8"></a>
The sphere grows from 200 to 308 nm (54%), while the optical diameter goes from about 190 to 229 nm (21% using unrounded values). Even holding the index at 1.53 gives only 45% apparent growth. The particle response and the reference calibration have different slopes, so the bias changes with diameter.

<a id="theory-10.10.2-p9"></a>
Mei and coauthors made a related measurement. They took ammonium sulfate of 200 nm from 40% to 90% relative humidity. They report growth factors of about 1.21 for both optical counters and 1.54 for the mobility sizer. Dividing the tabulated peak sizes gives 225/185 for POPS and 234.7/192.4 for UHSAS, both about 1.22. Latex did not change significantly [[4]](#mei20 "Mei et al. (2020) · §3.6, p. 14 and supplement Table S2 · Maximum growth factors of 200 nm ammonium sulfate and the latex control."). The authors suggest that the lower index explains the smaller optical growth. They also report that the mobility value is itself low, because the sheath air was drier than the sample [[4]](#mei20 "Mei et al. (2020) · §3.6, p. 14 · Humidity mismatch between sheath and sample air, and the proposed index effect.").

<a id="theory-10.10.2-p10"></a>
The model’s 1.21 is close to the measured POPS ratio of 1.22. That comparison depends on treating the 40% sample as dry and taking the uncertain mobility growth as an input. Changing just the wavelength to 1054 nm gives 1.39, above the measured UHSAS ratio of about 1.22. Its actual optics and the wavelength dependence of the indices are outside this model. Because partial drying inside a counter could also reduce the reading, measure humidity where the light crosses the sample. [Section 10.19](hygroscopic-growth.md#theory-10.19.2) explains why the same humidity can hold either a crystal or a droplet.

### What if the particle is not a sphere?

<a id="theory-10.10.2-p11"></a>
The optical label still refers to a calibration sphere. Which physical dimension of the particle does it track? It could be the sphere of equal volume, equal surface or equal shadow, and the answer depends on both the instrument and the particle [[1]](#bh "Bohren & Huffman (1983) · §13.5, p. 404 · Meaning of an equivalent radius for a nonspherical particle."). In a second experiment, Mei and coauthors selected particles at a mobility diameter of 500 nm. For ammonium sulfate the mobility sizer gave 502 nm, the POPS geometric mean was 483 nm and the main UHSAS mode had a geometric mean of 455 nm. For irregular test dust the POPS mean was 744 nm and the main UHSAS mode averaged 366 nm [[4]](#mei20 "Mei et al. (2020) · Figs. 5 and 6, pp. 10–11 · Geometric mean diameters. The UHSAS values are for the main mode. A second, larger mode is listed separately.").

<a id="theory-10.10.2-p12"></a>
The two counters moved in opposite directions. Do not assign the whole change to shape. The dust also has another index, a selector passes some larger particles with extra charge, and the POPS dust distribution was broad with no clear main peak [[4]](#mei20 "Mei et al. (2020) · pp. 11–13 · Smeared POPS distribution without a primary peak, and effects of selecting irregular particles by mobility."). The 744 nm value summarizes that broad distribution.

<a id="theory-10.10.2-p20"></a>
To change shape while keeping the material the same, Kasparoglu and coauthors used a modified POPS as they warmed pairs of glucose–sucrose particles. As the two lobes merged between about 60 and 72 °C, the most common mobility diameter fell. The pulse at that mode rose from 305 to 345 digitizer units [[5]](#kasparoglu "Kasparoglu et al. (2022) · §3.5 and Fig. 9 · Mobility mode and digitized pulse height during coalescence."). A brighter pulse need not mean that the particle gained material. Even when the pulse stays fixed, changing the calibration can move the size label.

### Do two sets of size edges share the same pulses?

<a id="theory-10.10.2-p13"></a>
A handbook for POPS instruments run by the U.S. Atmospheric Radiation Measurement (ARM) program prints two lists of 17 bin edges. One comes from latex and the other from a second procedure with ammonium sulfate. The eighth bin runs from 250 to 350 nm in the first list and from 469 to 540 nm in the second [[2]](#arm "Petters & Petters (2026) · §1.1.6, p. 5 · Latex and ammonium sulfate bin boundaries.").

<a id="theory-10.10.2-p14"></a>
It is tempting to read each pair as one pulse with two sizes. The handbook does not say that. The calibrations were measured separately [[2]](#arm "Petters & Petters (2026) · §2.2, p. 7 · Two separately measured calibrations and a smoothed calibration curve."), and it does not state that pulse edges or gain were shared. In our model, changing only the index from 1.59 to 1.53 moves 250 and 350 nm to 273 and 392 nm, well short of the second list. Those indices are illustrative. The tables alone cannot identify the cause. Before converting one scale to the other, ask for the pulse edges, the gain and the calibration particles of that unit.

<a id="theory-10.10.2-p21"></a>
**What stays the same inside one file?** The ARM data definition answers a different question. Its latex and sulfate spectra both start with the same raw count rate in each channel. Both divide by the sample flow to get number per cm³. Each then divides by its own bin width in log₁₀ diameter to give a density in particles per cm³ per decade of diameter [[6]](#armfile "ARM · microaospops1m.b1 v1.0 · Equations and calibration attributes for dN_dlogDp and dN_dlogDp_AS."). The sulfate field specifies index 1.55 and a scaled scattering model. Using the handbook edges, the sulfate value in bin 8 is larger by a factor of log₁₀(350/250) ÷ log₁₀(540/469), about 2.39. Multiply each value by its own logarithmic width and both give the same number per unit volume in the bin. Recovering the same count checks the normalization. It cannot tell us which diameter is closer to the particle’s size.

### Which measurement tests the size?

<a id="theory-10.10.2-p15"></a>
Use one that does not depend on scattered light. A [mobility classifier](mobility-scans.md#theory-10.7.1-p1) selects particles by charge and drag.

1. Start with dry reference spheres. For a wet comparison, match the humidity and the drying or humidifying history in both sample paths. Check humidity inside each instrument.
2. Recheck a reference size on a rising branch, such as 400 nm in our 52° example. If its pulse shifts, check the gain, sample and sheath flows, and where particles cross the beam.
3. Select spheres of known refractive index by mobility and send them to the counter. For other shapes, account for the difference between mobility and volume-equivalent diameters. Look for a second peak from multiply charged particles.
4. Predict the reading with the counter's own wavelength, polarization and lens, and compare. Do not refit the gain to the test. For a full scan, [match the bin edges before comparing counts](electrical-and-optical-sizing.md#theory-10.2.4-p12). The code here assumes unpolarized light and uniform collection inside a side cone.
5. Repeat at another size and with a second material. Dilute the sample to check for [two particles in the beam at once](condensation-counters.md#theory-10.6.2-p2), which can change the size as well as the count. A peak shift on dilution or a change in concentration after correcting for dilution warrants a coincidence check.

<a id="theory-10.10.2-p22"></a>
Before the test, propagate the uncertainty in reference size into the predicted pulse height. Set a tolerance using the combined uncertainty of predicted and measured pulse heights. Agreement within that tolerance supports the response model for the materials and sizes tested. For a sample, infer a diameter only if its index, absorption, shape and water content are also constrained and only one size range fits. Otherwise report the calibration material and optical bin. If several sizes fit, keep the alternatives.

<a id="theory-10.10.2-p16"></a>
**A field comparison gives a weaker test.** Jurányi and coauthors towed a POPS beneath an aircraft that carried a scanning mobility particle sizer. They compared number concentrations from 153 to 850 nm. The POPS was averaged over each mobility scan, and scans with strong variation were left out. The two were correlated, with a coefficient of 0.81, but the fitted slope was 2.12. POPS counted roughly twice as many particles per unit volume. The POPS had flow problems during this campaign [[7]](#juranyi "Jurányi et al. (2025) · §3.2.2, p. 3484, and Fig. 5, p. 3485 · Matched size range, scan averaging, exclusion rule, orthogonal fit and flow problem.").

<a id="theory-10.10.2-p17"></a>
After dividing the POPS spectra by 2.12, the authors found overlapping interquartile bands. The POPS still tended to be high below 250 nm and low above it [[7]](#juranyi "Jurányi et al. (2025) · Fig. 6 and §3.2.2, p. 3485 · Median spectra after scaling, for periods with flow in range, with 25th to 75th percentile bands."). Scaling to match the counts leaves only the shape as an independent test. Besides the different diameter definitions, the authors suggest two possible causes of the shift. Weak sheath flow could let particles cross the dim edge of the beam, or larger particles could have a lower index than latex [[7]](#juranyi "Jurányi et al. (2025) · §3.2.2, p. 3485 · Sheath flow and size-dependent refractive index as possible causes."). Either could make particles look smaller on a rising branch. The data cannot distinguish them or justify using 2.12 for other counters.

### Check your understanding

1. A 400 nm sphere has index 1.53. From panel (a) of Figure 10.10.1.1, what size does the 1.59 scale assign?
2. Two counters calibrated with latex agree on the size of a wet salt droplet. Does this confirm its true size?
3. A counter averages 10,000 pulses from identical spheres. Expressed as collected area, the mean is 130,000 nm² with a standard uncertainty of 100 nm². The index is known to be 1.59. Is the size known?

<details>
<summary>Show the answers</summary>

1. About 350 to 360 nm. Go up to the dashed curve at 400 nm, where the area is just under 30,000 nm². Move left to the solid curve and down to the diameter axis. The calculation gives 354 nm.
2. No. Both can undersize it for the same reason, its lower index. Compare with a mobility measurement at the same humidity.
3. No. Even an exact pulse would leave at least six candidates. Another kind of measurement must choose among them.

</details>

> A pulse height can match one calibration sphere or several. Each match gives an optical diameter. To infer the particle’s size, use the instrument response for its material, absorption, shape and water content. Check that only one diameter fits in the range of interest. Test the result with a measurement that does not rely on the same light.

<a id="theory-10.10.2-p18"></a>
Our two spheres gave equal pulse heights and one label, 431 nm. One pulse height cannot tell us whether the particle was a sphere at all. An image shows the outline from one direction. [What can we learn about shape from that view?](microscopy-morphology-and-particle-images.md#theory-10.11-p1)

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="bh"></a>
[1] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). §13.5, pp. 403–405, and Eqs. 5.4 and 5.6, pp. 131–132. Return to [the pulse](#theory-10.10.1-p1), [the response integral](#theory-10.10.1-p4), [the shared response](#theory-10.10.1-p14), [the smoother designs](#theory-10.10.1-p16), [small spheres](#theory-10.10.2-p4) or [other shapes](#theory-10.10.2-p11).

<a id="arm"></a>
[2] S. S. Petters and M. D. Petters (2026). *Network of Modified Portable Optical Particle Spectrometers Instrument Handbook*. U.S. Department of Energy, DOE/SC-ARM-TR-328. [OSTI 3012391](https://www.osti.gov/biblio/3012391). §§1.1.6, 1.2 and 2.2, pp. 5–7. Return to [the light and angles](#theory-10.10.1-p4), [the two lists](#theory-10.10.2-p13) or [the separate calibrations](#theory-10.10.2-p14).

<a id="mei26"></a>
[3] F. Mei and M. S. Pekour (2026). *Experimental Report: Multi-Instrument Comparison of AAF Size Distribution Instruments*. U.S. Department of Energy, DOE/SC-ARM-TR-342. [OSTI 3409794](https://www.osti.gov/biblio/3409794). Table 1, p. 2, §4.1.1, pp. 7–8, and Figs. 4, 5, 7 and 9, pp. 9, 11, 14 and 16. Return to [the latex test](#theory-10.10.1-p17), [the reversal](#theory-10.10.1-p18) or [the peak labels](#theory-10.10.1-p19).

<a id="mei20"></a>
[4] Fan Mei et al. (2020). “Performance Assessment of Portable Optical Particle Spectrometer (POPS).” *Sensors* 20, 6294. [doi:10.3390/s20216294](https://doi.org/10.3390/s20216294). Figs. 5 and 6, pp. 10–13, §3.6, p. 14 and supplementary Table S2. Return to [the humidity test](#theory-10.10.2-p9), [the dust](#theory-10.10.2-p11) or [its limits](#theory-10.10.2-p12).

<a id="kasparoglu"></a>
[5] Sabin Kasparoglu et al. (2022). “Characterization of a modified printed optical particle spectrometer for high-frequency and high-precision laboratory and field measurements.” *Atmospheric Measurement Techniques* 15, 5007–5018. [doi:10.5194/amt-15-5007-2022](https://doi.org/10.5194/amt-15-5007-2022). §3.5 and Fig. 9. Return to [the merging pair](#theory-10.10.2-p20).

<a id="armfile"></a>
[6] Atmospheric Radiation Measurement user facility. [Network POPS data definition](https://pcm.arm.gov/pcm/api/dods/microaospops1m.b1), version 1.0. See the equations for `dN_dlogDp` and `dN_dlogDp_AS`. Return to [the bin width calculation](#theory-10.10.2-p21).

<a id="juranyi"></a>
[7] Zsófia Jurányi et al. (2025). “The T-Bird – a new aircraft-towed instrument platform to measure aerosol properties and turbulence close to the surface: introduction to the aerosol measurement system.” *Atmospheric Measurement Techniques* 18, 3477–3494. [doi:10.5194/amt-18-3477-2025](https://doi.org/10.5194/amt-18-3477-2025). §3.2.2, pp. 3484–3485, Figs. 5 and 6. Return to [the count comparison](#theory-10.10.2-p16) or [the size comparison](#theory-10.10.2-p17).
