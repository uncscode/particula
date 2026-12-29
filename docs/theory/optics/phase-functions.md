---
theorySection: true
theorySymbols:
  C: local-scattering-cross-section@theory-8.4.1-p1
  θ: local-scattering-angle@theory-8.4.1-p2
  Ω: local-solid-angle@theory-8.4.1-p2
  p: local-phase-function@theory-8.4.1-p3
  π: local-circle-constant@theory-8.4.1-p2
  φ: local-azimuth@theory-8.4.1-p5
  P: local-scattered-power@theory-8.4.1-p7
  I: local-incident-irradiance@theory-8.4.1-p1
  g: local-asymmetry-parameter@theory-8.4.2-p2
  μ: local-cosine-of-angle@theory-8.4.2-p5
  α: local-cone-half-angle@theory-8.4.3-p2
  β: local-detector-axis-angle@theory-8.4.3-p20
  f: local-cone-share@theory-8.4.3-p2
  N: number-concentration@theory-8.4.3-p13
  j: local-particle-kind-index@theory-8.4.3-p13
  V: local-air-volume@theory-8.4.3-p14
  J: local-power-per-steradian@theory-8.4.4-p2
  Q: local-stokes-difference@theory-8.4.4-p2
  S: local-scattering-amplitude@theory-8.4.4-p13
  k: local-host-wavenumber@theory-8.4.4-p13
  M: local-scattering-matrix-element@theory-8.4.4-p8
description: Compare two spheres that scatter equal power, calculate how much of it enters a detector’s cone and see what a polarizer adds to a single side ray.
---

# 8.4 Phase functions and angular scattering

<a id="theory-8.4"></a>
<a id="theory-8.4-fig1"></a>
![Sphere A is 250 nm wide and has a higher refractive index than sphere B, which is 1000 nm wide. Both scatter the same power, shown as ten arrows and a stack of ten cells for each sphere. A shaded forward cone with a 30° half-angle catches two arrows from A and nine from B. The filled cells count those arrows. Dashed arrows mark direct light, which is excluded.](../../images/phase-functions/toc.svg)

<a id="theory-8.4-p1"></a>
Leave the haze of [Section 8.3](population-extinction.md) for a moment and put a small sphere in its 550 nm beam. Then replace it with one four times as wide. Neither absorbs light. We gave the wider sphere a lower refractive index, chosen so that both scatter the same total power. Can a detector tell them apart? Count only scattered light. In our calculation, a cone reaching 30° from the beam catches 21% of the light scattered by the small sphere and 90% of the light scattered by the large one. The picture rounds those shares to two and nine arrows out of ten. Which sphere looks brighter from the side? To predict a reading, we need to know where the light goes and which directions the detector accepts.

## Knowledge graph

<a id="theory-8.4-fig2"></a>
![Dots on circles, each a view of all directions, show where scattered light goes, one dot for each 1%. A 250 nm sphere and a 1000 nm sphere of lower index scatter equal totals, but a forward opening of 30° half-angle collects 21% from the first and 90% from the second. The 1000 nm pattern has a mean cosine g of 0.93, and openings of 10° and 30° collect 22% and 90% of it. Isotropic and ideal dipole patterns both have g = 0, yet the 30° opening collects 7% and 9%.](../../images/phase-functions/graph.svg)

<a id="theory-8.4-p2"></a>
Each circle shows the directions around a particle. Each dot, even a pale one on the far side, counts for 1% of its scattered light. Start with the two patterns at the top. The wider sphere has the lower index. Their totals match, yet the same 30° opening catches 21 dots from the 250 nm sphere and 90 from the 1000 nm one. Widen the opening from 10° to 30° around the second pattern. The share rises from 22% to 90%, even though the dots stay put.

<a id="theory-8.4-p3"></a>
Now start from the pair at the bottom. One pattern sends light equally in all directions. The other belongs to an ideal dipole, the limit of a very small sphere. Score each dot by the cosine of its angle from the beam, +1 straight ahead, 0 at the side and −1 straight back. Each ring of directions in the forward half has an equally bright mirror ring in the backward half. Their scores cancel, so the mean cosine $g$ is zero. The 30° opening still catches 7% from one and 9% from the other. How do we turn dots into the power an opening collects? First we need a fair way to compare directions.

<a id="theory-8.4.1"></a>
## 8.4.1 Angular normalization and solid angle

<a id="theory-8.4.1-p1"></a>
Meet the two spheres. Neither absorbs light. Their surroundings, called the host, have refractive index 1. We illuminate each sphere with an unpolarized plane wave of vacuum wavelength 550 nm. We look from far away. Sphere A is 250 nm wide with an index of 1.5. Sphere B is 1000 nm wide. At A’s index it would scatter 76 times as much power as A, so we lowered its index until the totals matched, at a calculated value of about 1.0257313311. Each sphere now has a [scattering cross section](cross-sections.md#theory-8.1.3-p2) $C_{\mathrm{sca}}$ of $3.212\times10^{-14}$ m². At an incident irradiance $I_0$ of 1 W m⁻², each scatters $3.212\times10^{-14}$ W.

<a id="theory-8.4.1-p2"></a>
Equal totals leave the direction open, so we need a way to describe it. Let $\theta$ be the scattering angle, measured from the direction the beam is travelling. Forward is 0° and straight back is 180°. Seen from the particle, a detector covers a patch of the sky, whose size is its solid angle $\Omega$, in steradians. The whole sky is $4\pi=12.57$ sr, where $\pi$ is the usual circle constant.

<a id="theory-8.4.1-p3"></a>
The differential scattering cross section $dC_{\mathrm{sca}}/d\Omega$ is the power scattered per steradian for each unit of incident irradiance, in m² sr⁻¹ [[1]](#bh "Bohren & Huffman (1983) · p. 383, Eq. 13.2 and the unnumbered unpolarized result · Differential scattering cross section."). Its integral over all directions is $C_{\mathrm{sca}}$ [[1]](#bh "Bohren & Huffman (1983) · §3.4, pp. 71–72, Eq. 3.26 · Integral of the differential cross section over all directions."). Divide by that total and only the pattern is left. This is the phase function $p$, the share of the scattered light per steradian [[1]](#bh "Bohren & Huffman (1983) · p. 384, Eq. 13.3 · Phase function as the differential cross section divided by the total."),

<a id="theory-8.4.1-eq1"></a>
[Equation 8.4.1.1](#theory-8.4.1-eq1)

$$
p(\theta)=\frac{1}{C_{\mathrm{sca}}}\frac{dC_{\mathrm{sca}}}{d\Omega},\qquad
\int_{4\pi}p\,d\Omega=1 .
$$

<a id="theory-8.4.1-p4"></a>
The $4\pi$ under the integral means every direction around the particle. Our $p$ is in sr⁻¹ and needs $C_{\mathrm{sca}}>0$. Some authors use $4\pi p$ instead, which has no units.

<details class="theory-proof">
<summary>Show full derivation · Add the light one ring at a time</summary>

<a id="theory-8.4.1-p5"></a>
Place the particle at the centre of a sphere of radius 1. A small patch of its surface spans $d\theta$ away from the beam and $\sin\theta\,d\phi$ around it, where $\phi$ is the azimuth. The product is the patch’s solid angle. For unpolarized light on a sphere, the pattern does not depend on $\phi$, so we can go all the way around and collect a ring.

<a id="theory-8.4.1-eq2" tabindex="-1"></a>
[Equation 8.4.1.2](#theory-8.4.1-eq2) · Solid angle of a patch and of a ring

$$
\begin{aligned}
d\Omega&=\sin\theta\,d\theta\,d\phi,\\
d\Omega_{\mathrm{ring}}&=\int_0^{2\pi}\sin\theta\,d\theta\,d\phi=2\pi\sin\theta\,d\theta .
\end{aligned}
$$

<a id="theory-8.4.1-p6"></a>
Add the rings from 0 to $\pi$ and the solid angle is $2\pi[1-(-1)]=4\pi$, the whole sky.

<a id="theory-8.4.1-p7"></a>
Let $P$ be scattered power. A ring receives $dP=I_0\,(dC_{\mathrm{sca}}/d\Omega)\,d\Omega_{\mathrm{ring}}$. Replace the differential cross section by $C_{\mathrm{sca}}\,p$ and add the rings.

<a id="theory-8.4.1-eq3" tabindex="-1"></a>
[Equation 8.4.1.3](#theory-8.4.1-eq3) · The rings must add up to the total

$$
\begin{aligned}
P&=I_0C_{\mathrm{sca}}\,2\pi\int_0^{\pi}p(\theta)\sin\theta\,d\theta
=I_0C_{\mathrm{sca}},\\
1&=2\pi\int_0^{\pi}p(\theta)\sin\theta\,d\theta .
\end{aligned}
$$

<a id="theory-8.4.1-p8"></a>
The second line is the integral in [Equation 8.4.1.1](#theory-8.4.1-eq1) written in rings. A pattern that is the same in every direction has $p=1/(4\pi)=0.0796$ sr⁻¹.

</details>

<a id="theory-8.4.1-p9"></a>
From the side, sphere A looks brighter, by a factor of 73 at exactly 90°. The [sphere solution of Section 8.2](sphere-limits.md#theory-8.2.1-p6) supplies the scattering at each angle, and dividing by $C_{\mathrm{sca}}$ gives $p$. Straight ahead, $p$ is 0.277 sr⁻¹ for sphere A and 2.525 sr⁻¹ for sphere B. At exactly 90° it is 0.0480 sr⁻¹ for A and 0.000658 sr⁻¹ for B. With equal totals, the ratios of $p$ are also the ratios of power per steradian. Straight ahead, B is 9.1 times as bright. Even a small turn matters near 90°. B’s pattern dips to a local minimum near 83°, so the factor of 73 cannot describe the whole side view.

### Check which total your phase function uses

<a id="theory-8.4.1-p10"></a>
The $4\pi p$ version averages 1 over all directions [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · §2.8, p. 59, Eqs. 2.167–2.168 · Phase function normalized to an average of 1 over all directions."). Our page on [spectral transport](spectral-transport.md#transport-of-scattered-light) uses it. In Particula, the (1, 1) element of the phase matrix returned by `get_phase_matrix` is our $p$ when scattering is nonzero. Mix them up in a 10° cone and sphere B appears to send in 272% of its light, which is plainly impossible. The same slip gives 33% for sphere A, which looks reasonable and is still $4\pi$ times too large. Check the integral over all directions first. Divide a mean-one pattern by $4\pi$ before using it here.

### How exact is the match?

<a id="theory-8.4.1-p11"></a>
We solved for B’s index, so the equality is built in. Round the index to 1.0257 and B’s total falls 0.25% below A’s. Round it to 1.03 and the total is 36% too high. That long decimal specifies our calculation. It tells us nothing about the precision of an index measured in the laboratory.

<a id="theory-8.4.1-p12"></a>
We can now calculate the whole pattern for each sphere. Could we carry just one number instead?

<a id="theory-8.4.2"></a>
## 8.4.2 Asymmetry and forward scattering

<a id="theory-8.4.2-p1"></a>
Send out each bit of scattered light as an arrow of length 1. How far forward does it get? Straight ahead it scores 1, to the side 0 and straight back −1. The score is $\cos\theta$.

<a id="theory-8.4.2-p2"></a>
Average that score over all the scattered light and you have the asymmetry parameter $g$ [[1]](#bh "Bohren & Huffman (1983) · p. 72, unnumbered display · Asymmetry parameter as the mean cosine of the scattering angle."), which lies between −1 and 1 [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · p. 60, Eq. 2.169 · Range of the asymmetry parameter."),

<a id="theory-8.4.2-eq1"></a>
[Equation 8.4.2.1](#theory-8.4.2-eq1)

$$
g=\int_{4\pi}p(\theta)\cos\theta\,d\Omega .
$$

<a id="theory-8.4.2-p3"></a>
Sphere A has $g=0.449$ and sphere B has $g=0.929$, so B’s light leans much more strongly forward. A growing forward lobe is typical as spheres get larger compared with the wavelength [[1]](#bh "Bohren & Huffman (1983) · §13.1.2, p. 384 · Calculated sphere patterns become more strongly peaked forward with size."), though here we changed the index as well.

<a id="theory-8.4.2-p4"></a>
What does the average throw away? Take two patterns with $g=0$. The isotropic one is the same in every direction. The ideal dipole is brightest forward and backward and half as bright at the side.

| Quantity | Isotropic | Ideal dipole |
| --- | ---: | ---: |
| Phase function $p$ straight ahead (sr⁻¹) | 0.0796 | 0.1194 |
| Phase function $p$ at 90° (sr⁻¹) | 0.0796 | 0.0597 |
| Asymmetry parameter $g$ | 0 | 0 |
| Share of scattered light within 30° | 6.7% | 9.4% |
| Share of scattered light within 90° | 50% | 50% |

<details class="theory-proof">
<summary>Show full derivation · Two patterns with the same mean</summary>

<a id="theory-8.4.2-p5"></a>
Write $\mu=\cos\theta$, so that $\sin\theta\,d\theta$ becomes $-d\mu$ and a full set of rings becomes $2\pi\int_{-1}^{1}d\mu$. A very small sphere in unpolarized light scatters in proportion to $1+\mu^2$ [[1]](#bh "Bohren & Huffman (1983) · p. 132, Eqs. 5.5–5.6 · Angular pattern of a sphere much smaller than the wavelength, unpolarized incident light."). Its integral over the rings is $2\pi(2+\tfrac23)=16\pi/3$. Divide by that to normalize.

<a id="theory-8.4.2-eq2" tabindex="-1"></a>
[Equation 8.4.2.2](#theory-8.4.2-eq2) · Normalized patterns

$$
p_{\mathrm{iso}}=\frac{1}{4\pi},\qquad
p_{\mathrm{dip}}=\frac{3}{16\pi}\left(1+\mu^2\right).
$$

<a id="theory-8.4.2-p6"></a>
Now weight each by $\mu$. Both integrands are odd, so the forward half cancels the backward half.

<a id="theory-8.4.2-eq3" tabindex="-1"></a>
[Equation 8.4.2.3](#theory-8.4.2-eq3) · Both means vanish

$$
\begin{aligned}
g_{\mathrm{iso}}&=\frac12\int_{-1}^{1}\mu\,d\mu=0,\\
g_{\mathrm{dip}}&=\frac38\int_{-1}^{1}\left(\mu+\mu^3\right)d\mu=0 .
\end{aligned}
$$

<a id="theory-8.4.2-p7"></a>
Any pattern that is symmetric about 90° has $g=0$ and puts half its light in each hemisphere. That is why a 90° cone cannot separate these two. A 30° cone can, because the dipole puts more of its forward light near the beam.

</details>

<a id="theory-8.4.2-p8"></a>
The dipole’s share within 30° is 40% larger than the isotropic one, and $g$ gives no hint of it. Nor does a larger $g$ guarantee a larger share in a narrow cone. In a separate calculation, put two spheres of index 1.33 in the same beam. One is 1050 nm wide with $g=0.848$. The other is 3501 nm wide with $g=0.769$. Their totals differ, so compare shares. Which sends the larger share within 5°?

<a id="theory-8.4.2-p9"></a>
The 3501 nm sphere does, with 25.6% against 6.6% for the 1050 nm sphere, despite its smaller $g$. Open the cone to 30° and the order flips, with 70% for the 3501 nm sphere and 79% for the 1050 nm one. The wider sphere has a tight forward beam and also throws more light to wide angles, which pulls its mean cosine down. The cone has to enter the calculation.

<a id="theory-8.4.3"></a>
## 8.4.3 Detector acceptance and measured scattering

<a id="theory-8.4.3-p1"></a>
All the directions at one angle $\theta$ form a ring around the beam. A thin ring of angular width $d\theta$, in radians, covers $2\pi\sin\theta\,d\theta$ steradians. It is tiny near the beam and widest at the side.

<a id="theory-8.4.3-p2"></a>
Point an ideal detector along the beam and let it accept every ray scattered within a half-angle $\alpha$ of forward, all equally. Count scattered light only, leaving out the direct beam and its interference with the scattered wave [[1]](#bh "Bohren & Huffman (1983) · pp. 63–64, Eq. 3.13 and p. 68 · Incident, scattered and interference contributions to the energy flux."). An unpolarized beam favours no direction around its axis, and a sphere looks the same however you turn it about that axis. The scattered light is therefore equally bright all the way around each ring, and we can add whole rings. The share $f$ of the scattered light that enters, and the power that goes with it, are

<a id="theory-8.4.3-eq1"></a>
[Equation 8.4.3.1](#theory-8.4.3-eq1)

$$
f(\alpha)=2\pi\int_0^{\alpha}p(\theta)\sin\theta\,d\theta,\qquad
P_{\mathrm{cone}}=I_0C_{\mathrm{sca}}\,f(\alpha).
$$

<details class="theory-proof">
<summary>Show full derivation · Stop adding rings at the edge</summary>

<a id="theory-8.4.3-p3"></a>
[Equation 8.4.1.3](#theory-8.4.1-eq3) adds rings until they cover the whole sky. The detector accepts only the rings out to $\alpha$, so stop there. Test the result on the two patterns from [Equation 8.4.2.2](#theory-8.4.2-eq2), where the integral can be done by hand.

<a id="theory-8.4.3-eq2" tabindex="-1"></a>
[Equation 8.4.3.2](#theory-8.4.3-eq2) · Shares for the isotropic and dipole patterns

$$
\begin{aligned}
f_{\mathrm{iso}}(\alpha)&=\frac12\int_{\cos\alpha}^{1}d\mu=\frac{1-\cos\alpha}{2},\\
f_{\mathrm{dip}}(\alpha)&=\frac38\int_{\cos\alpha}^{1}\left(1+\mu^2\right)d\mu
=\frac12-\frac{3\cos\alpha+\cos^3\alpha}{8}.
\end{aligned}
$$

<a id="theory-8.4.3-p4"></a>
At 30° these give 0.0670 and 0.0941. At 90° both give one half, and at 180° both give 1. At $\alpha=0$ both vanish. A single direction can have plenty of power per steradian and still deliver none, because it covers no solid angle.

</details>

<a id="theory-8.4.3-p5"></a>
Now put spheres A and B in front of the detector. Their totals match, so the ratio of their shares is also the ratio of the powers collected. At 5° and 1 W m⁻² the powers are $2.12\times10^{-16}$ W from A and $1.89\times10^{-15}$ W from B.

| Cone half-angle | Share of A’s light | Share of B’s light | B’s power over A’s |
| ---: | ---: | ---: | ---: |
| 1° | 0.0265% | 0.241% | 9.10 |
| 5° | 0.661% | 5.88% | 8.89 |
| 10° | 2.61% | 21.7% | 8.29 |
| 30° | 20.9% | 90.2% | 4.32 |
| 90° | 82.1% | 99.5% | 1.21 |
| 180° | 100% | 100% | 1 |

<a id="theory-8.4.3-p6"></a>
Widen the cone to the whole sky and B’s advantage disappears. Wherever the detector points, the cone accepts rays within $\alpha$ of its own axis. Integrate $p$ over those directions to find the share it collects. Which sphere would send more light into a 5° cone turned to the side? We [return to that question](#theory-8.4.3-p22) after the haze.

<a id="theory-8.4.3-p7"></a>
If you know the irradiance and know that the particle is either A or B, one reading in the forward 5° cone can settle which. It cannot give you the size or index of an unknown particle, because many combinations of $C_{\mathrm{sca}}$ and $f$ give the same product.

<a id="theory-8.4.3-p8"></a>
[Figure 8.4.3.1](#theory-8.4.3-fig1) follows both spheres as the cone opens. Find the 5° line in the inset first. Then look at the lower panel, where sphere B is brightest straight ahead per steradian, yet light per degree of angle peaks near 14.6°. The forward direction is bright and the ring around it is tiny.

<a id="theory-8.4.3-fig1"></a>
![Two panels. Above, light collected as a percentage of all scattered light rises with the half-angle of a cone around the beam. An inset enlarges 0–10°. At 5° the cone holds 0.66% of the light from sphere A (250 nm, solid line) and 5.9% from sphere B (1000 nm, dashed line). Both reach 100% at 180°. The lower panel shows sphere B from 0° to 60°. Its light per steradian (dotted) is greatest straight ahead. Light per degree of angle (dashed) is zero straight ahead and peaks near 14.6°. The shaded area out to 5° is 5.9% of the whole area under that curve from 0° to 180°.](../../images/phase-functions/cones.svg)

[Figure 8.4.3.1](#theory-8.4.3-fig1) · Calculated single scattering of unpolarized 550 nm light by two lossless spheres in a host of index 1. Sphere A has index 1.5 and sphere B has an index of about 1.0257313311, chosen so that both scatter the same total power. The direct beam is left out. In the lower panel each curve is divided by its own peak. Light per degree describes how quickly the collected share grows as the cone opens. The shaded 5.9% is a share of the whole area under the dashed curve from 0° to 180°, although the panel stops at 60°.

### Calculate the 5° cone

<a id="theory-8.4.3-p9"></a>
This program adds 1000 thin rings for each sphere, at one wavelength and with equal response across the cone. Particula takes the radius in metres and the angles in radians.

```python
import numpy as np
from particula import optics

vacuum_wavelength = 550e-9  # m
cone_half_angle = np.radians(5)  # rad
irradiance = 1.0  # W/m², unpolarized

# Midpoints of 1000 thin rings between the beam axis and the cone edge.
ring_width = cone_half_angle / 1000  # rad
ring_angles = (np.arange(1000) + 0.5) * ring_width
ring_solid_angles = 2 * np.pi * np.sin(ring_angles) * ring_width  # sr

for diameter, refractive_index in [(250e-9, 1.5), (1000e-9, 1.0257313311)]:
    efficiencies = optics.get_mie_efficiencies(
        diameter / 2, vacuum_wavelength, refractive_index
    )
    total_area = optics.get_cross_sections(
        efficiencies, diameter / 2
    ).scattering  # m²

    # The host index is 1, so the relative index equals the particle's index.
    size_parameter = np.pi * diameter / vacuum_wavelength
    coefficients = optics.get_mie_coefficients(
        refractive_index, size_parameter
    )
    amplitudes = optics.get_scattering_amplitudes(coefficients, ring_angles)
    area_per_steradian = optics.get_differential_cross_sections(
        amplitudes.perpendicular, amplitudes.parallel, vacuum_wavelength
    ).unpolarized  # m²/sr

    cone_area = np.sum(area_per_steradian * ring_solid_angles)  # m²
    print(
        f"{diameter * 1e9:.0f} nm, total {irradiance * total_area:.3e} W, "
        f"cone {irradiance * cone_area:.3e} W, "
        f"share {cone_area / total_area:.2%}, "
        f"g {float(efficiencies.asymmetry):.3f}"
    )
```

<a id="theory-8.4.3-p10"></a>
It prints a total of $3.212\times10^{-14}$ W for each sphere, with $2.123\times10^{-16}$ W from A and $1.888\times10^{-15}$ W from B in the cone. The shares are 0.66% and 5.88%, and $g$ is 0.449 for A and 0.929 for B. Set `cone_half_angle = np.radians(30)` and the shares become 20.86% and 90.21%. The [sphere guide](../../guide/optics/sphere-scattering.md#how-much-scattered-light-enters-a-collection-cone) works through a cone for another sphere.

### Keep the direct beam out

<a id="theory-8.4.3-p11"></a>
A direct beam of only 1 mm² at 1 W m⁻² carries $10^{-6}$ W, about 500 million times what sphere B scatters into the 5° cone. Let it in and it hides the difference between the spheres. A physical stop that blocks the beam also blocks the scattered rays inside its edge. A stop with a half-angle of 1° removes about 4% of the 5° power from either sphere.

<a id="theory-8.4.3-p12"></a>
Integrating nephelometers collect scattered light over a wide range of angles and miss some near forward [[3]](#hz06 "Heintzenberg et al. (2006) · author manuscript PDF pp. 2 and 9–10 · Near-forward light missed by integrating nephelometers."). Heintzenberg and colleagues measured the signals from oil droplets of nearly uniform size and compared them with scattering calculated from the measured sizes. Losses were strong above 1 µm. They broadly followed the calculations once the sizes of those coarse droplets had been adjusted to reduce the mismatch [[3]](#hz06 "Heintzenberg et al. (2006) · author manuscript PDF pp. 2, 6–8, 16–17 and 21 · Droplet tests of nephelometers, with a coarse-droplet sizing correction chosen to reduce the mismatch."). That adjustment limits what the coarse-droplet tests can tell us about the accuracy of the theory. They still show why an instrument’s own angular response belongs in the integral, as a weight on each direction.

### Return to the haze of Section 8.3

<a id="theory-8.4.3-p13"></a>
In [Section 8.3](population-extinction.md#theory-8.3.3-p8) we calculated that an ideal detector accepting everything within 5° would collect 3.4% of the light scattered by a thin sample of our haze. Where did that come from? The haze has 1000 lossless spheres of index 1.5 in each cubic centimetre of air, spread evenly in the logarithm of diameter from 100 to 1000 nm. Let $N_j$ be the number of particles of kind $j$ per cubic metre of air, with cross section $C_{\mathrm{sca},j}$ and share $f_j$ in the cone. If they scatter independently and light scatters at most once, their powers add. Each share is weighted by the power its kind scatters. The asymmetry parameter is also an average over scattered light, so each $g_j$ takes the same weight. As long as something scatters, the whole population’s share is

<a id="theory-8.4.3-eq3"></a>
[Equation 8.4.3.3](#theory-8.4.3-eq3)

$$
f_{\mathrm{pop}}=\frac{\sum_jN_jC_{\mathrm{sca},j}\,f_j}{\sum_jN_jC_{\mathrm{sca},j}} .
$$

<details class="theory-proof">
<summary>Show full derivation · Add power before dividing</summary>

<a id="theory-8.4.3-p14"></a>
Take a small volume of air $V$. It holds $N_jV$ particles of kind $j$, which together scatter $I_0N_jVC_{\mathrm{sca},j}$. A share $f_j$ of that enters the cone. Add the kinds and divide by $V$.

<a id="theory-8.4.3-eq4" tabindex="-1"></a>
[Equation 8.4.3.4](#theory-8.4.3-eq4) · Collected and total power per volume of air, in W m⁻³

$$
\begin{aligned}
\frac{P_{\mathrm{cone}}}{V}&=I_0\sum_jN_jC_{\mathrm{sca},j}\,f_j,\\
\frac{P_{\mathrm{total}}}{V}&=I_0\sum_jN_jC_{\mathrm{sca},j}.
\end{aligned}
$$

<a id="theory-8.4.3-p15"></a>
Divide the first line by the second. The irradiance and volume cancel and the weights stay. The same step with $p_j$ or $g_j$ in place of $f_j$ gives the population’s phase function or its asymmetry parameter [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · §4.10, p. 102, Eqs. 4.71–4.74 · Scattering matrices add over particles, and normalized matrices are weighted by number times scattering cross section."). If every particle had the same $C_{\mathrm{sca}}$, the weights would reduce to number.

</details>

| Quantity for the haze | Weighted by scattered power | Weighted by number |
| --- | ---: | ---: |
| Share of scattered light within 1° | 0.14% | 0.062% |
| Share of scattered light within 5° | 3.4% | 1.5% |
| Share of scattered light within 10° | 12.7% | 5.8% |
| Asymmetry parameter $g$ | 0.716 | 0.484 |

<a id="theory-8.4.3-p16"></a>
Weighting by scattered power describes the detector and recovers the 3.4% and 0.14% of Section 8.3. The number-weighted column averages $f_j$ or $g_j$ with $N_j$ alone, so a faint 100 nm sphere counts as much as a bright 900 nm one. It misses more than half of the light in the 5° cone.

<a id="theory-8.4.3-p24"></a>
To repeat the table, divide the whole decade from 100 to 1000 nm into 2000 equal steps in log diameter and sample each step at its midpoint. Every step then holds the same number of particles, so $N_j$ cancels. The [program in Section 8.3](population-extinction.md#theory-8.3.2-p8) used a separate grid for each bin. For the angles, divide each cone into 1000 thin rings, as in the [5° program](#theory-8.4.3-p9), and find $f_j$ for every size before averaging.

### What does the side detector collect?

<a id="theory-8.4.3-p22"></a>
Leave the haze and put spheres A and B back in front of the detector, one at a time. Keep the 5° half-angle, but turn the cone’s axis to 90° from the beam. Sphere A now sends in more light, 71.5 times as much as B. That is close to the 73 we found for the exact 90° ray.

<a id="theory-8.4.3-p23"></a>
The sideways cone is a small round patch of sky, so it accepts only an arc of each ring between $\theta=85^\circ$ and $95^\circ$. The rest of that belt and all rays outside it miss the detector. Integrate $p$ over those arcs instead of whole rings. [Turn the cone sideways](#theory-8.4.3-p18) derives the arcs and adapts the program.

<details class="theory-proof">
<summary>Show full derivation · Turn the cone sideways</summary>

<a id="theory-8.4.3-p18"></a>
This recipe is for a cone whose axis is at 90° to the beam, with a half-angle $0<\alpha\le90^\circ$. Measure the azimuth $\phi$ around the beam, with $\phi=0$ on the side facing the detector. The cosine of the angle between a ray and the detector’s axis is then $\sin\theta\cos\phi$, and the cone accepts rays with $\sin\theta\cos\phi\ge\cos\alpha$. On one ring, those rays span an arc of $2\arccos(\cos\alpha/\sin\theta)$ radians instead of the full $2\pi$. For $\alpha=5^\circ$ the arc is 10° wide at $\theta=90^\circ$ and shrinks to nothing at 85° and 95°. In the [5° program](#theory-8.4.3-p9), replace the midpoint comment and the three assignments below it with this block. Both limits follow `cone_half_angle`. Start with the original 5° half-angle.

```python
# Midpoints of 1000 thin rings across a cone centred on 90°.
ring_width = 2 * cone_half_angle / 1000  # rad
ring_angles = (
    np.pi / 2 - cone_half_angle + (np.arange(1000) + 0.5) * ring_width
)
ring_solid_angles = (
    2 * np.arccos(np.cos(cone_half_angle) / np.sin(ring_angles))
    * np.sin(ring_angles) * ring_width
)  # sr, one arc for each ring
```

<a id="theory-8.4.3-p19"></a>
With the axis at 90° and a half-angle of 5°, the cone powers become $3.702\times10^{-17}$ W from A and $5.176\times10^{-19}$ W from B, a ratio of 71.5. Compare the watts, because B’s share is so small that it prints as 0.00%. Set `cone_half_angle = np.radians(10)` and the ratio is 65.9.

<a id="theory-8.4.3-p20"></a>
What if the detector points elsewhere? Let its axis make an angle $\beta$ with the beam at azimuth $\phi=0$. The dot product of the axis and ray unit vectors gives the cosine of the angle between them. A ray enters the cone when

<a id="theory-8.4.3-eq5" tabindex="-1"></a>
[Equation 8.4.3.5](#theory-8.4.3-eq5)

$$
\cos\beta\cos\theta+\sin\beta\sin\theta\cos\phi\ge\cos\alpha .
$$

<a id="theory-8.4.3-p21"></a>
Follow one ring around. The left side is largest at $\phi=0$, where it equals $\cos(\theta-\beta)$, and smallest at $\phi=180^\circ$, where it equals $\cos(\theta+\beta)$. If even the smallest value reaches $\cos\alpha$, the cone accepts the whole ring. If even the largest falls short, the cone misses the ring. Otherwise it takes an arc, whose ends lie where the two sides are equal. Point forward and $\beta=0$, so every ring is either whole or missed and the test reduces to $\theta\le\alpha$. Turn to the side and $\beta=90^\circ$, leaving the arc condition we used above.

</details>

<a id="theory-8.4.3-p17"></a>
So far we have recorded only how much light arrives. Narrow the opening to a single ray. Can it tell us anything more?

<a id="theory-8.4.4"></a>
## 8.4.4 Polarization and the scattering matrix

<a id="theory-8.4.4-p1"></a>
Go back to spheres A and B and look from the side along one ray, at exactly 90°. The beam and that ray lie in the scattering plane. Put an ideal polarizer, our analyzer, in front of the detector. Turn it to pass light whose electric field lies in that plane, then light whose field is perpendicular to it. The unpolarized beam carries half its irradiance in each of these field directions. The sphere and the beam stay as they were.

<a id="theory-8.4.4-p2"></a>
Let $J_\parallel$ and $J_\perp$ be the two readings, as scattered power per steradian. Their sum $J$ is the reading with no analyzer. Multiply it by the solid angle of a small opening to get watts, as long as the pattern barely changes across the opening. The sum is the first Stokes parameter, usually written *I*. We call it $J$ to keep it apart from the irradiance $I_0$. The difference between the two analyzer readings is the Stokes parameter $Q$, taken as parallel minus perpendicular [[1]](#bh "Bohren & Huffman (1983) · §3.3, p. 65, Eq. 3.15 · Stokes parameters of the scattered light, with Q as parallel minus perpendicular."),

<a id="theory-8.4.4-eq1"></a>
[Equation 8.4.4.1](#theory-8.4.4-eq1)

$$
J=J_\parallel+J_\perp,\qquad Q=J_\parallel-J_\perp .
$$

<a id="theory-8.4.4-p3"></a>
Here $Q$ has units of power per steradian. In [Section 8.1](cross-sections.md) the same letter stood for a dimensionless efficiency. The ratio $Q/J$ runs from −1, all perpendicular, to +1, all parallel. Bohren and Huffman use the signed ratio $-Q/J$, positive when perpendicular light dominates. For these spheres under unpolarized illumination, the degree of polarization is its magnitude $|Q|/J$ [[1]](#bh "Bohren & Huffman (1983) · p. 113, Eq. 4.78 · Signed polarization ratio and its magnitude."). At 1 W m⁻² the readings are

| At exactly 90° | Sphere A | Sphere B |
| --- | ---: | ---: |
| Parallel, $J_\parallel$ (W sr⁻¹) | $6.62\times10^{-17}$ | $3.45\times10^{-19}$ |
| Perpendicular, $J_\perp$ (W sr⁻¹) | $1.477\times10^{-15}$ | $2.079\times10^{-17}$ |
| Sum, $J$ (W sr⁻¹) | $1.543\times10^{-15}$ | $2.114\times10^{-17}$ |
| Parallel minus perpendicular, over sum, $Q/J$ | −0.914 | −0.967 |

<a id="theory-8.4.4-p4"></a>
The perpendicular share is $(1-Q/J)/2$. Using unrounded readings gives 95.7% for A and 98.4% for B. A stays the brighter sphere through either analyzer.

<a id="theory-8.4.4-p13"></a>
The readings come from two dimensionless [amplitudes](sphere-limits.md#theory-8.2.2-p8), $S_1$ for the perpendicular field and $S_2$ for the parallel field. The [full sphere solution](sphere-limits.md#theory-8.2.1-p6) supplies them at each angle [[1]](#bh "Bohren & Huffman (1983) · p. 112, Eq. 4.74 · Perpendicular and parallel amplitudes of a sphere as sums over its scattering coefficients."). Section 8.1 used $k$ for the imaginary refractive index. Here $k=2\pi/\lambda_{\mathrm{host}}$ is the wavenumber. The wavelength in the host, $\lambda_{\mathrm{host}}$, is 550 nm because the host index is 1. With half the irradiance in each field direction, each analyzer reads half of what light polarized entirely its way would give [[1]](#bh "Bohren & Huffman (1983) · p. 383, unnumbered unpolarized result · Differential cross section for unpolarized light, the sum of the two readings."),

<a id="theory-8.4.4-eq2"></a>
[Equation 8.4.4.2](#theory-8.4.4-eq2)

$$
J_\parallel=\frac{I_0|S_2|^2}{2k^2},\qquad
J_\perp=\frac{I_0|S_1|^2}{2k^2}.
$$

<a id="theory-8.4.4-p5"></a>
The sum gives back the phase function, since $J=I_0C_{\mathrm{sca}}\,p$. In Particula, the `parallel` and `perpendicular` results of `get_differential_cross_sections` each assume light polarized entirely that way. For unpolarized light, multiply them by $I_0$ and divide by two to get $J_\parallel$ and $J_\perp$.

<details class="theory-proof">
<summary>Show full derivation · Split the beam, then test a dipole</summary>

<a id="theory-8.4.4-p6"></a>
The two halves of the unpolarized beam have no fixed phase between them. A sphere scatters each part without turning it into the other [[1]](#bh "Bohren & Huffman (1983) · p. 112, Eq. 4.75 · A sphere’s amplitudes do not mix the parallel and perpendicular fields."). Light arriving entirely parallel would scatter $|S_2|^2/k^2$ per steradian for each unit of irradiance, and light arriving entirely perpendicular would scatter $|S_1|^2/k^2$. Give each half the irradiance and you have [Equation 8.4.4.2](#theory-8.4.4-eq2). For a dipole $|S_2|=|S_1|\,|\cos\theta|$ [[1]](#bh "Bohren & Huffman (1983) · pp. 131–133, Eqs. 5.4–5.5 and the polarization ratio · Scattering matrix of a sphere much smaller than the wavelength."), which gives

<a id="theory-8.4.4-eq3" tabindex="-1"></a>
[Equation 8.4.4.3](#theory-8.4.4-eq3) · A very small sphere

$$
\begin{aligned}
J&=\frac{I_0|S_1|^2}{2k^2}\left(1+\cos^2\theta\right),\\
\frac{Q}{J}&=-\frac{1-\cos^2\theta}{1+\cos^2\theta}.
\end{aligned}
$$

<a id="theory-8.4.4-p7"></a>
The first line is the dipole pattern of [Equation 8.4.2.2](#theory-8.4.2-eq2) before it is normalized. At 0° and 180° the scattering plane is undefined, but the two orthogonal readings agree and the ratio is zero. At 90° it is −1 and the parallel analyzer reads nothing. The angle of the analyzer matters. Set it 45° to either side of the scattering plane and the two readings are equal, even for this fully polarized ray. Each ray also has its own scattering plane, so project each ray onto the analyzer’s axes before adding the powers across a wide opening.

</details>

### Read the first column of the matrix

<a id="theory-8.4.4-p8"></a>
The parallel and perpendicular readings belong to a larger table, the scattering matrix. It turns the four Stokes parameters of the incident light into those of the scattered light. The first two are the sum and difference of our two analyzer readings. The other two give differences in power measured with analyzers at ±45° and with analyzers for opposite senses of circular polarization. Unpolarized light has only the first, so it uses only the first column. For a sphere in scattering-plane axes, only two elements of that column can be nonzero [[1]](#bh "Bohren & Huffman (1983) · p. 112, Eq. 4.77 · Scattering matrix of a sphere."). Divide the published elements by $k^2$ to get $M_{11}$ and $M_{21}$, in m² sr⁻¹,

<a id="theory-8.4.4-eq4"></a>
[Equation 8.4.4.4](#theory-8.4.4-eq4)

$$
\begin{aligned}
M_{11}&=\frac{|S_2|^2+|S_1|^2}{2k^2}=\frac{J}{I_0},\\
M_{21}&=\frac{|S_2|^2-|S_1|^2}{2k^2}=\frac{Q}{I_0}.
\end{aligned}
$$

<a id="theory-8.4.4-p9"></a>
Divide $M_{11}$ by $C_{\mathrm{sca}}$ and you have $p$, the (1, 1) element returned by `get_phase_matrix`. Now give up one measurement at a time and watch information disappear. The two analyzers give both elements. Remove the analyzer and only $M_{11}$ is left, the differential cross section we started with. Integrate it over a cone and the shape inside the cone is gone. Integrate over the whole sky and only $C_{\mathrm{sca}}$ remains, the same for A and B. You cannot run those steps backward.

### Does side light always favour the perpendicular field?

<a id="theory-8.4.4-p10"></a>
An ideal dipole sends only perpendicular light to the side, and spheres A and B come close. Does the haze of Section 8.3 follow them? Predict which analyzer reads more at 90°. Then add the power per steradian from all the particles, one analyzer at a time, and take the ratio last. Divide each sum by the total power the haze scatters in all directions, as in [Equation 8.4.3.3](#theory-8.4.3-eq3), with power per steradian in place of power in a cone. The results are 0.00847 sr⁻¹ parallel and 0.00750 sr⁻¹ perpendicular, the two parts of the haze’s phase function at 90°. This time the parallel reading is larger. Using the unrounded sums gives $Q/J\approx +0.060$. Averaging the spheres’ own ratios would let faint ones count as much as bright ones.

<a id="theory-8.4.4-p12"></a>
Spheres wider than 500 nm supply 84% of this side light. At the haze’s index of 1.5, their combined light favours the parallel field and reverses the sign of $Q$. Size alone does not decide the sign. Hold the diameter at 1000 nm and change only the index. At 1.5, $Q/J$ is +0.067. At B’s lower index it is −0.967, and the perpendicular field wins. Index alone does not decide it either. Sphere A has the haze’s index, yet its ratio is −0.914. For a different population, add the powers again.

### What do you need to predict a reading?

> Equal totals can give unequal readings. For unpolarized light and uniform collection without an analyzer, integrate the phase function over the accepted directions and multiply by the total scattered power. Neither the total nor the mean cosine $g$ can stand in for that integral. With an analyzer, add the powers for each setting before taking the ratio $Q/J$, the parallel reading minus the perpendicular one, divided by their sum. For a mixture of particles, weight each kind’s share by the power it scatters, its number times its scattering cross section.

<a id="theory-8.4.4-p11"></a>
Our two spheres scatter the same power. Narrow the 30° forward cone we began with to 5°, and B’s lead in collected power grows from 4.32 to 8.89 times. Look along the exact 90° ray at 550 nm instead, and A, the 250 nm sphere, is 73 times as bright as B, the 1000 nm one. These calculations assume ideal spheres and ideal detectors, with light scattering only once. In a thicker haze, light leaving one particle can meet another and change direction again. If we neglect polarization, the phase function describes where each scattering sends it. Some reaches the ground and some returns to space. If the particles absorb, some becomes heat. [Section 8.5](radiative-transfer.md) asks how much ends up in each place.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="bh"></a>
[1] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pages refer to the 1998 paperback edition, Wiley-VCH printing, ISBN 9780471293408. Pages 63–64, Eq. 3.13 and p. 68. §3.3, p. 65, Eq. 3.15. §3.4, pp. 71–72, Eq. 3.26 and the unnumbered asymmetry parameter. §4.4, pp. 112–113, Eqs. 4.74, 4.75, 4.77 and 4.78. §5.1, pp. 131–133, Eqs. 5.4–5.6 and the polarization ratio. §13.1, pp. 383–384, Eqs. 13.2–13.3, the unnumbered unpolarized result and §13.1.2. Return to [the differential cross section](#theory-8.4.1-p3), [the mean cosine](#theory-8.4.2-p2), [the forward lobe](#theory-8.4.2-p3), [the dipole pattern](#theory-8.4.2-p5), [the direct beam](#theory-8.4.3-p2), [the sign of Q](#theory-8.4.4-p2), [the degree of polarization](#theory-8.4.4-p3), [the two amplitudes](#theory-8.4.4-p13), [the split beam](#theory-8.4.4-p6) or [the sphere’s matrix](#theory-8.4.4-p8).

<a id="mtl"></a>
[2] Michael I. Mishchenko, Larry D. Travis and Andrew A. Lacis (2002). *Scattering, Absorption, and Emission of Light by Small Particles*. Cambridge University Press. ISBN 9780521782524. [Authors’ electronic edition at NASA GISS](https://www.giss.nasa.gov/pubs/books/2002_Mishchenko_mi06300n/). Checked in the third electronic release, which keeps the printed page numbers. §2.8, pp. 59–60, Eqs. 2.167–2.169. §4.10, p. 102, Eqs. 4.71–4.74. Return to [the other normalization](#theory-8.4.1-p10), [the range of g](#theory-8.4.2-p2) or [the population weights](#theory-8.4.3-p15).

<a id="hz06"></a>
[3] J. Heintzenberg and coauthors (2006). Intercomparisons and Aerosol Calibrations of 12 Commercial Integrating Nephelometers of Three Manufacturers. *Journal of Atmospheric and Oceanic Technology* 23, 902–914. [doi:10.1175/JTECH1892.1](https://doi.org/10.1175/JTECH1892.1). [Author manuscript at NOAA](https://gml.noaa.gov/aftp/aerosol/doc/articles/Heintzenberg_2006_JTech_GAWneph.pdf), dated 25 April 2006. Page numbers are PDF pages of that manuscript, pp. 2, 6–10, 16–17 and 21. [Return to the nephelometer tests](#theory-8.4.3-p12).
