---
theorySection: true
theorySymbols:
  λ: local-photon-wavelength@theory-2.2.1-p2
  h: local-planck-constant@theory-2.2.1-p2
  c: local-speed-of-light@theory-2.2.1-p2
  L: local-spectral-radiance@theory-2.2.1-p4
  Ω: local-solid-angle@theory-2.2.1-p4
  E: local-horizontal-spectral-irradiance@theory-2.2.2-p2
  θ: local-incidence-angle@theory-2.2.2-p2
  F: local-photon-actinic-flux@theory-2.2.2-p2
  G: local-actinic-ratio@theory-2.2.2-p4
  π: local-circle-constant@theory-2.2.2-p4
  μ: local-cosine-of-angle@theory-2.2.2-p7
  r: local-upwelling-fraction@theory-2.2.2-p10
  f: local-direct-share@theory-2.2.2-p12
  A: local-diffuse-ratio@theory-2.2.2-p12
  J: local-branch-photolysis-frequency@theory-2.2.3-p2
  σ: local-absorption-cross-section@theory-2.2.3-p1
  Φ: local-branch-quantum-yield@theory-2.2.3-p1
  i: bin-index@theory-2.2.3-p3
description: Compare two skies that look the same to a horizontal light sensor, count the photons that reach a gas molecule and calculate how often one branch breaks it apart.
---

# 2.2 Actinic flux and photolysis rates

<a id="theory-2.2"></a>
<a id="theory-2.2-fig1"></a>
![Two columns compare an overhead beam with a uniform sky. In the top row, five arrows reach a flat sensor in each column. Both sensors receive the same spectrum and read 3.0 watts per square meter. In the bottom row, the same arrows reach identical gas molecules. Bars below them show relative photolysis frequencies of 1 under the beam and 2 under the uniform sky.](../../images/actinic-flux/toc.svg)

<a id="theory-2.2-p1"></a>
[Section 2.1](reaction-kinetics.md#theory-2.1.3-p26) asked which wavelengths count when sunlight breaks a molecule, and how many photons reach it from all directions. Put a flat light sensor on the ground, facing up, under two different skies. In one, all the light falls straight down in a narrow beam. In the other, the whole sky glows evenly. No light comes from below in either case. The sensor reads **3.0 W m⁻²** both times, with each wavelength contributing just as much under one sky as under the other. Yet for a synthetic gas of randomly oriented molecules beside it, the frequency of one breakup reaction is **4.03 × 10⁻⁵ s⁻¹** under the beam and **8.05 × 10⁻⁵ s⁻¹** under the even sky. Before rounding, the second is exactly twice the first. What does the gas receive that the sensor discounts?

## Knowledge graph

<a id="theory-2.2-fig2"></a>
![A map of why a plane can misjudge photolysis. An upward plane weights an overhead beam by 1, a 60 degree beam by one half and light from below by 0. A gas molecule weights all three by 1. In the center, the plane reads 1 in four cases while J, divided by its overhead-beam value, is 1 for an overhead beam, 2 for a 60 degree beam of doubled strength, 2 for an even sky and 2.4 for that sky plus 20% from below. Below, equal energy buys seven photons at 350 nm for every eight at 400 nm. Wavelength also sets the absorption area, which is twice as large at 350 nm, and the yield, which is one half at 350 nm and one quarter at 400 nm.](../../images/actinic-flux/graph.svg)

<a id="theory-2.2-p2"></a>
The three beams at the top are equally strong. Each brings the same power to a square meter facing it. The upward-facing plane counts the overhead beam in full, the 60° beam by half and the beam from below not at all. The molecule counts all three in full.

<a id="theory-2.2-p3"></a>
Now hold the spectrum on the plane fixed. The plane reads 1 in every row. The other bars show the breakup frequency $J$ divided by its value under the overhead beam. That ratio is 2 for a 60° beam of twice the strength or for an even sky. Under that even sky, add uniform light from below at 20% of the downward irradiance. The ratio rises to 2.4.

<a id="theory-2.2-p4"></a>
The lower boxes help set $J$ itself, in s⁻¹. Equal energy buys seven photons at 350 nm for every eight at 400 nm. The molecule makes a larger target at 350 nm. A larger share of the photons it absorbs there also causes the particular breakup we follow, called a *branch*. Halve that fraction at both wavelengths and every $J$ halves, but the relative bars stay put. How many photons does a joule carry?

<a id="theory-2.2.1"></a>
## 2.2.1 Photon energy and spectral radiance

<a id="theory-2.2.1-p1"></a>
*Irradiance* is the power landing on each square meter of a surface, here our upward-facing sensor. Split its 3.0 W m⁻² into two bands, each 10 nm wide. The *spectral* irradiance, or irradiance per nanometer of wavelength, is 0.20 W m⁻² nm⁻¹ in the band centered at 350 nm and 0.10 W m⁻² nm⁻¹ in the one at 400 nm. Multiply by the width to get the *integrated* irradiance of each band, 2.0 and 1.0 W m⁻². We chose these synthetic values to make the bookkeeping easy to follow, and there is no light outside the two bands.

<a id="theory-2.2.1-p2"></a>
A molecule absorbs light one photon at a time, so divide energy by the energy of a photon. That energy depends on the vacuum wavelength $\lambda$ in meters, Planck’s constant $h$ in J s and the speed of light $c$ in m s⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · p. 88, Eq. 4.1 · Photon energy.").

<a id="theory-2.2.1-eq1"></a>
[Equation 2.2.1.1](#theory-2.2.1-eq1) · Energy per photon and photons per joule

$$
\begin{aligned}
\text{energy per photon}&=\frac{hc}{\lambda},\\
\text{photons per joule}&=\frac{\lambda}{hc}.
\end{aligned}
$$

<a id="theory-2.2.1-p3"></a>
A joule buys more photons at longer wavelengths, 1.76 × 10¹⁸ at 350 nm and 2.01 × 10¹⁸ at 400 nm. The sensor therefore collects 3.52 × 10¹⁸ and 2.01 × 10¹⁸ photons per square meter per second in our two bands. The 350 nm band holds 67% of the energy and 64% of the photons.

<a id="theory-2.2.1-p4"></a>
We still need to say where the photons come from. *Spectral radiance* $L_\lambda$ is the power crossing a unit area that faces the light, per unit of solid angle and wavelength, in W m⁻² sr⁻¹ nm⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · §4.2, p. 91 · Radiance through a surface perpendicular to the beam."). In this section $L$ is radiance, not the Avogadro constant of §2.1. The [solid angle](../optics/phase-functions.md#theory-8.4.1-p2) $\Omega$ measures a patch of sky in steradians, and a hemisphere covers $2\pi$ sr. From a small patch $d\Omega$ and a wavelength step $d\lambda$, the photons crossing a unit area that faces that patch each second number

<a id="theory-2.2.1-eq2"></a>
[Equation 2.2.1.2](#theory-2.2.1-eq2)

$$
\frac{\lambda}{hc}\,L_\lambda\,d\Omega\,d\lambda .
$$

<a id="theory-2.2.1-p5"></a>
Two wavelength units meet here. The step $d\lambda$ is in nanometers because $L_\lambda$ is per nanometer, while the $\lambda$ inside $\lambda/(hc)$ is in meters. For the first band, that $\lambda$ is 3.50 × 10⁻⁷ m. Changing energy to photons leaves the directions alone, so two skies can deliver the same photons to the sensor and still treat the gas differently. How should we add the patches of sky?

<a id="theory-2.2.2"></a>
## 2.2.2 Actinic flux and irradiance

<a id="theory-2.2.2-p1"></a>
Hold a sheet of paper flat under a flashlight, then lower the flashlight to one side while keeping it aimed at the same spot from the same distance. The same beam now covers a longer patch, so each part of the sheet gets less light. At 60° from overhead the patch is twice as long and each square meter gets half the power. The beam itself is as strong as before, and so is the light on a gas molecule inside it. Here we hold the beam strength fixed. Our two skies hold the sensor reading fixed.

<a id="theory-2.2.2-p2"></a>
Let $\theta$ be the angle between straight overhead and the direction the light comes from, so 0° is overhead and 90° is the horizon. This is the *zenith angle*. The *downward horizontal spectral irradiance* $E_\lambda$ in W m⁻² nm⁻¹ is what our sensor measures at each wavelength. It adds the radiance from the upper hemisphere and multiplies each patch by $\cos\theta$ [[1]](#sp "Seinfeld & Pandis (2016) · §4.2, pp. 91–92, Eqs. 4.5–4.6 · Irradiance weights radiance by the cosine. We stop at the upper hemisphere."). The *spectral photon actinic flux* $F_\lambda$, in photons m⁻² s⁻¹ nm⁻¹, adds the patches in every direction with equal weight [[1]](#sp "Seinfeld & Pandis (2016) · §4.4, pp. 95–97, Eqs. 4.24–4.25 · Actinic flux from all directions without the cosine.").

<a id="theory-2.2.2-eq1"></a>
[Equation 2.2.2.1](#theory-2.2.2-eq1) · What the plane and the gas receive

$$
\begin{aligned}
E_\lambda&=\int_{\text{above}}L_\lambda\cos\theta\,d\Omega,\\
F_\lambda&=\frac{\lambda}{hc}\int_{\text{all}}L_\lambda\,d\Omega .
\end{aligned}
$$

<a id="theory-2.2.2-p3"></a>
The second line counts photons instead of joules, drops the cosine and includes light from below. Randomly oriented molecules absorb equally well from every direction on average. That lets us use one absorption cross section for all directions. We avoid the bare word “flux” because it can also mean the *net* irradiance, down minus up. That is a third quantity, and our sensor does not measure it.

<a id="theory-2.2.2-p4"></a>
To compare skies, divide what the gas receives by what the plane reads, using the same unit for both. Energy over energy and photons over photons give the same dimensionless *actinic ratio* $G$ at each wavelength, provided $E_\lambda>0$. Because $F_\lambda$ covers every direction, $G$ already includes any light from below. With the usual circle constant $\pi$ and no light from below, two skies have simple ratios. For the beam we take $0\leq\theta<90^\circ$. A horizontal beam alone would light the gas but leave the sensor reading zero.

<a id="theory-2.2.2-eq2"></a>
[Equation 2.2.2.2](#theory-2.2.2-eq2) · Actinic ratio for a beam and a uniform sky

$$
\begin{aligned}
G&=\frac{hc}{\lambda}\,\frac{F_\lambda}{E_\lambda},\\
G_{\text{beam}}&=\frac{1}{\cos\theta},\\
G_{\text{uniform}}&=\frac{2\pi L_\lambda}{\pi L_\lambda}=2 .
\end{aligned}
$$

<a id="theory-2.2.2-p5"></a>
An overhead beam has $G=1$, so the uniform sky gives the gas twice as much light for the same reading. That is the factor of two in the opening. Diffuse light doesn’t always win, though. A beam at 60° also has $G=2$ and matches the uniform sky exactly. At 75° the beam reaches 3.86 and passes it. Each of these skies has the same angular pattern at every wavelength, so one $G$ serves the whole spectrum. A real sky can need a different $G$ at each wavelength.

<details class="theory-proof">
<summary>Show full derivation · Why the ratio is 1/cos θ or 2 (Equation 2.2.2.3)</summary>

<a id="theory-2.2.2-p6"></a>
Start with the gas. Take a beam of fixed strength and a layer thin enough that it absorbs very little even along the slant. Light crossing this horizontal layer at angle $\theta$ spreads over an area larger by $1/\cos\theta$, and its path through the layer is longer by the same factor. The two cancel, so the absorption per molecule does not depend on the slant [[1]](#sp "Seinfeld & Pandis (2016) · §4.4, pp. 96–97, Fig. 4.6 and text after Eq. 4.26 · Longer path cancels the projected area."). The plane has no thickness to offer a longer path, so it keeps the cosine.

<a id="theory-2.2.2-p7"></a>
A narrow beam sends all its light from one angle. If $E_\perp$ is its spectral irradiance on a surface facing the beam, the plane receives $E_\perp\cos\theta$ and the gas receives $E_\perp$. Their ratio is $1/\cos\theta$. For the uniform sky, write $\mu=\cos\theta$. A ring of sky then has solid angle $2\pi\,d\mu$.

<a id="theory-2.2.2-eq3" tabindex="-1"></a>
[Equation 2.2.2.3](#theory-2.2.2-eq3) · Two sums over a uniform sky

$$
\begin{aligned}
\int_{\text{above}}L_\lambda\,d\Omega
&=2\pi L_\lambda\int_0^1 d\mu=2\pi L_\lambda,\\
E_\lambda&=2\pi L_\lambda\int_0^1\mu\,d\mu=\pi L_\lambda .
\end{aligned}
$$

<a id="theory-2.2.2-p8"></a>
The second result is the standard irradiance of a uniform hemisphere [[1]](#sp "Seinfeld & Pandis (2016) · §4.2, p. 92, text after Eq. 4.6 · Irradiance from uniform radiance."). Divide the first by the second to get 2. With light only from above, $G$ is one over the average of $\mu$, weighted by radiance. For light from above, $\mu$ never exceeds 1, so $G\ge1$ and only an overhead beam reaches the minimum.

</details>

<a id="theory-2.2.2-p9"></a>
Notice what we hold fixed. To keep the sensor at 3.0 W m⁻² as the beam tilts to 75°, its strength on a surface facing the beam must rise from 3.0 to 11.6 W m⁻². If we tilted a beam of fixed strength instead, the gas would notice nothing and the sensor reading would fall [[1]](#sp "Seinfeld & Pandis (2016) · §4.4, p. 97 · For a fixed beam, the actinic flux does not change with its angle."). The real Sun does neither, because the air dims and scatters more of its light as it sinks.

### What does the sensor miss?

<a id="theory-2.2.2-p10"></a>
Snow, cloud tops and pale ground send light back up. Suppose this upwelling light is uniform over the lower hemisphere and its horizontal irradiance is a fraction $r$ of $E_\lambda$ at every wavelength. A uniform hemisphere gives the gas twice its horizontal irradiance, so the gas gains $2rE_\lambda$ in energy units. Write $G_{\text{down}}$ for the ratio with only the downward light counted. The full ratio $G$ adds the rest.

<a id="theory-2.2.2-eq4"></a>
[Equation 2.2.2.4](#theory-2.2.2-eq4) · Add uniform light from below

$$
\begin{aligned}
G&=G_{\text{down}}+2r,\\
E_{\text{net}}&=(1-r)\,E_\lambda .
\end{aligned}
$$

<a id="theory-2.2.2-p11"></a>
Take $r=0.20$ under the uniform sky, where $G_{\text{down}}=2$. The full ratio $G$ is 2.4, so the gas receives 20% more light. The upward-facing sensor still reads 3.0 W m⁻². The net irradiance falls by 20% to 2.4 W m⁻², which matches the ratio 2.4 only by coincidence. It drops while the light on the gas increases. Under the overhead beam the same upwelling light adds 40%, since $G_{\text{down}}$ is only 1.

### What does a real sky do?

<a id="theory-2.2.2-p12"></a>
A real sky mixes a direct beam with scattered light. Consider one wavelength at a time. If a share $f$ of the horizontal irradiance comes directly from the Sun, and the scattered part alone has actinic ratio $A$, the downward ratio $G_{\text{down}}$ is a weighted average [[2]](#kazadzis "Kazadzis et al. (2004) · p. 2217, Eq. 5 · Downwelling actinic flux over global irradiance from the direct share.").

<a id="theory-2.2.2-eq5"></a>
[Equation 2.2.2.5](#theory-2.2.2-eq5) · Direct and scattered light together

$$
G_{\text{down}}=\frac{f}{\cos\theta}+(1-f)A .
$$

<a id="theory-2.2.2-p13"></a>
With $f=1$ we recover the beam, and with $f=0$ and $A=2$ the uniform sky. Any light from below still adds $2r$ if it is uniform. Real scattered light is uneven. Clear-sky simulations over 300–365 nm gave $A$ between 1.55 and 2.15 [[2]](#kazadzis "Kazadzis et al. (2004) · p. 2218 · Modeled clear-sky ratio for diffuse light, and the value 2 for uniform radiance.").

<a id="theory-2.2.2-p14"></a>
On a rooftop in Thessaloniki, Greece, researchers measured the sky with a spectroradiometer from March to July 2003 [[3]](#topaloglou "Topaloglou et al. (2005) · §2 and Table 1, pp. 1646–1647 · Rooftop site and measurement dates."). It switched between an actinic input and a horizontal one within seconds [[2]](#kazadzis "Kazadzis et al. (2004) · p. 2217 · One instrument with separate actinic and irradiance inputs."). At 390 nm the measured $G_{\text{down}}$ was about 1.35 with the Sun high and little aerosol. It rose to about 2.6 in clear air with the Sun near 75° from overhead. Under overcast it stayed near 1.75 at every solar angle [[3]](#topaloglou "Topaloglou et al. (2005) · §3.1, p. 1647, Fig. 2a · Measured ratios of downwelling actinic flux to horizontal irradiance at 390 nm."). The clear-sky value near 75° falls between our uniform sky at 2 and our beam at 3.86, as a mixture of the two can. Light from high in the sky pulls the ratio toward 1. The overcast value below 2 therefore suggests that more light came from there than under a uniform sky.

<a id="theory-2.2.2-p15"></a>
These ratios come from changing skies, so they are not a trial at fixed $E_\lambda$. The actinic input saw only the upper hemisphere [[2]](#kazadzis "Kazadzis et al. (2004) · p. 2217 · The actinic receiver measures downwelling light."). It could not test the effect of upwelling light. The paper refers readers to earlier work for the calibration [[3]](#topaloglou "Topaloglou et al. (2005) · §2, p. 1646 · Instrument description and reference to the earlier calibration paper."). We quote the ratios without an uncertainty, so treat them as approximate. They still show that a single conversion factor would fail at this one site. Once we know the light at the molecule, how much of it causes a breakup?

<a id="theory-2.2.3"></a>
## 2.2.3 Absorption, quantum yield and photolysis frequency

<a id="theory-2.2.3-p1"></a>
Think of each molecule as a tiny target. Its *absorption cross section* $\sigma$, in m² per molecule, is the target area it presents to photons of a given wavelength [[1]](#sp "Seinfeld & Pandis (2016) · p. 94, Eq. 4.19 · Absorption cross section, given there in cm²."). Our gas has 2 × 10⁻²³ m² at 350 nm and half that at 400 nm. A hit is only the start. The *branch quantum yield* $\Phi$ is the fraction of absorbed photons that lead to one named outcome [[1]](#sp "Seinfeld & Pandis (2016) · §4.5, p. 99, text before Eq. 4.29 · Quantum yield of one process."). We set it to 0.50 at 350 nm and 0.25 at 400 nm. These values describe our invented gas.

<a id="theory-2.2.3-p2"></a>
Multiply the photons by the target area and by the yield, then add over wavelength. The result is the *branch photolysis frequency* $J$ in s⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · §4.5, p. 100, Eq. 4.32 · Photolysis rate coefficient with the quantum yield inside the integral.").

<a id="theory-2.2.3-eq1"></a>
[Equation 2.2.3.1](#theory-2.2.3-eq1) · Photolysis frequency of one branch

$$
J=\int F_\lambda\,\sigma(\lambda)\,\Phi(\lambda)\,d\lambda .
$$

<a id="theory-2.2.3-p3"></a>
Now put the sensor’s reading into this integral. Rearrange [Equation 2.2.2.2](#theory-2.2.2-eq2) to get the light at the gas, $F_\lambda=G\,\lambda E_\lambda/(hc)$. Suppose $E_\lambda$, $\sigma$, $\Phi$ and $G$ each stay constant within a band, as they do in our example. Then $F_\lambda$ is proportional to wavelength there, and the integral becomes an exact sum. For band $i$, use the center $\lambda_i$ in meters for photon energy. Multiply the irradiance per nanometer $E_i$ by the width $\Delta\lambda$ in nanometers.

<a id="theory-2.2.3-eq2"></a>
[Equation 2.2.3.2](#theory-2.2.3-eq2) · From horizontal irradiance to frequency

$$
J=\sum_i G_i\,\frac{\lambda_i}{hc}\,E_i\,\Delta\lambda\,\sigma_i\Phi_i .
$$

<a id="theory-2.2.3-p4"></a>
Each factor appears once. The full ratio $G_i$ already counts every direction, including any light from below. In our example it is the same in both bands, so one $G$ can move in front of the sum. Check what your data include, too. If a table gives $\sigma\Phi$, multiplying by the yield again would count it twice.

<details class="theory-proof">
<summary>Show full derivation · When is a band center exact? (Equation 2.2.3.3)</summary>

<a id="theory-2.2.3-p5"></a>
Put $F_\lambda=G\lambda E_\lambda/(hc)$ into [Equation 2.2.3.1](#theory-2.2.3-eq1). In each band $G_i$, $E_i$, $\sigma_i$ and $\Phi_i$ are constant and come out of the integral, which leaves only $\lambda$ inside. Use one wavelength unit throughout this identity.

<a id="theory-2.2.3-eq3" tabindex="-1"></a>
[Equation 2.2.3.3](#theory-2.2.3-eq3) · The center carries the average

$$
\int_{\lambda_i-\Delta\lambda/2}^{\lambda_i+\Delta\lambda/2}\lambda\,d\lambda
=\lambda_i\,\Delta\lambda .
$$

<a id="theory-2.2.3-p6"></a>
The number of photons per joule is linear in wavelength, so its average is its value at the center. Even different angular patterns can give the same $G$, as the 60° beam and the uniform sky do. If $G$ varies within a band, integrate the product there.

<a id="theory-2.2.3-p7"></a>
Real spectra vary within a band. Suppose $\sigma$ and $\Phi$ both rise in a straight line across our 350 nm band, from 20% to 180% of their averages, while $E_\lambda$ stays constant. The product of averages then misses 18% of that band’s contribution, because the strongest absorption coincides with the highest yield. With the same slopes per nanometer, a band 1 nm wide centered at 350 nm misses only 0.2%. Use bands narrow enough to follow the overlap.

</details>

### Work through the uniform sky

<a id="theory-2.2.3-p8"></a>
The uniform sky has $G=2$. Double the photon counts from §2.2.1, then apply the cross section and the yield. Each entry is rounded from the full calculation, so the last digit can differ if you start from a rounded one.

| Quantity | 350 nm | 400 nm |
| --- | ---: | ---: |
| On the plane (10¹⁸ m⁻² s⁻¹) | 3.5239 | 2.0136 |
| At the gas (10¹⁸ m⁻² s⁻¹) | 7.0478 | 4.0273 |
| $\sigma\Phi$ (10⁻²³ m²) | 1.00 | 0.25 |
| Part of $J$ (10⁻⁵ s⁻¹) | 7.0478 | 1.0068 |

<a id="theory-2.2.3-p9"></a>
The two parts add to 8.0546 × 10⁻⁵ s⁻¹, or 8.05 × 10⁻⁵ s⁻¹ to three significant figures. The 350 nm band supplies 64% of the photons and 87.5% of the breakups, because its photons are more likely to be absorbed and more likely to work once they are. The code repeats this sum for each sky. It starts from the horizontal irradiance and applies the actinic ratio in one place.

```python
from math import cos, radians

planck_constant = 6.62607015e-34  # J s
speed_of_light = 299_792_458  # m/s
bin_width = 10  # nm

# Center (nm), irradiance (W/m²/nm), cross section (m²), yield
spectrum = [
    (350, 0.20, 2e-23, 0.50),
    (400, 0.10, 1e-23, 0.25),
]


def branch_frequency(spectrum, actinic_ratio):
    """Return the breakup frequency of one branch in 1/s."""
    frequency = 0.0
    for wavelength, irradiance, cross_section, quantum_yield in spectrum:
        wavelength_in_meters = wavelength * 1e-9
        photon_energy = planck_constant * speed_of_light / wavelength_in_meters
        photons_on_plane = irradiance * bin_width / photon_energy
        photons_at_gas = actinic_ratio * photons_on_plane
        frequency += photons_at_gas * cross_section * quantum_yield
    return frequency


print("J in 1e-5 per s")
for angle in (0, 60, 75):  # degrees from overhead
    frequency = branch_frequency(spectrum, 1 / cos(radians(angle)))
    print(f"beam {angle:2d} deg: {frequency * 1e5:5.2f}")
print(f"uniform sky: {branch_frequency(spectrum, 2) * 1e5:5.2f}")
```

```text
J in 1e-5 per s
beam  0 deg:  4.03
beam 60 deg:  8.05
beam 75 deg: 15.56
uniform sky:  8.05
```

<a id="theory-2.2.3-fig1"></a>
![Branch frequency against beam zenith angle from 0 to 75 degrees at fixed horizontal irradiance. The solid beam curve climbs from 4.03 to 15.56 in units of 10 to the minus 5 per second. A flat dashed line for the uniform sky sits at 8.05, and a square marks where the two cross at 60 degrees.](../../images/actinic-flux/response.svg)

[**Figure 2.2.3.1.**](#theory-2.2.3-fig1) Photolysis frequency of the synthetic branch when the horizontal sensor always reads 3.0 W m⁻² with the same spectrum. The solid curve is a narrow beam at each angle from overhead, strengthened as it tilts to hold that reading. The dashed line is the uniform sky. They cross at 60°, where $1/\cos\theta=2$.

<a id="theory-2.2.3-p10"></a>
Every point in the figure has the same sensor reading, so the reading alone cannot tell us where we are on the plot. Left of the crossing, the uniform sky breaks the gas faster. Right of it, the beam does. The crossing stays at 60° whenever the two skies give the sensor the same irradiance at each wavelength and some photons can drive the reaction. Replace the uniform sky with one that has $G=1.75$ in both bands and the crossing moves to about 55°. The overcast measurement in §2.2.2 gives only the downward ratio at 390 nm. It cannot establish the full ratio in either the 350 nm or the 400 nm band.

<a id="theory-2.2.3-p11"></a>
For each molecule, $J$ works like the [first-order frequencies in §2.1](reaction-kinetics.md#theory-2.1.1-p3). Multiply it by the molecules per cubic meter to get breakups per cubic meter per second. Suppose the light is steady, nothing replenishes the gas and this branch is its only loss. Then the fraction lost after a time $t$ is $1-e^{-Jt}$. After one minute that is 0.24% under the overhead beam and 0.48% under the uniform sky.

### Change the light and predict

<a id="theory-2.2.3-p12"></a>
Keep the uniform sky and try two changes. First, swap the irradiances, so 350 nm gets 0.10 and 400 nm gets 0.20 W m⁻² nm⁻¹. Second, restore the spectrum and add the 20% upwelling light from §2.2.2. The sensor’s total stays at 3.0 W m⁻² throughout. Will each change raise or lower $J$? Decide before running this block, which reuses the first one.

```python
swapped_spectrum = [
    (350, 0.10, 2e-23, 0.50),
    (400, 0.20, 1e-23, 0.25),
]
upwelling_fraction = 0.20
ratio_with_upwelling = 2 + 2 * upwelling_fraction

cases = {
    "original": (spectrum, 2),
    "swapped": (swapped_spectrum, 2),
    "upwelling": (spectrum, ratio_with_upwelling),
    "both": (swapped_spectrum, ratio_with_upwelling),
}
print("J in 1e-5 per s")
for name, (light, actinic_ratio) in cases.items():
    frequency = branch_frequency(light, actinic_ratio)
    print(f"{name:9s} {frequency * 1e5:.2f}")
```

```text
J in 1e-5 per s
original  8.05
swapped   5.54
upwelling 9.67
both      6.65
```

<a id="theory-2.2.3-p13"></a>
The swap lowers $J$ by 31%, even though it delivers 4.5% *more* photons. Energy shifts to the band where this gas absorbs less and a smaller share of the absorbed photons break it. Upwelling raises $J$ by 20%. The two effects multiply, because one changes the spectrum and the other raises $G$ equally in both bands. Neither shows up in the total that the sensor reports. A sensor that separated the wavelengths would catch the swap and still miss the light from below.

<details class="theory-proof">
<summary>Show a worked check · The uniform sky in Particula (Equation 2.2.3.4)</summary>

<a id="theory-2.2.3-p14"></a>
Particula’s [synthetic branch calculation](../../guide/processes/gas-chemistry.md#calculate-a-synthetic-branch-frequency) evaluates [Equation 2.2.3.1](#theory-2.2.3-eq1). We give it the light at the gas as energy per meter of wavelength, and it converts that energy to photons. [Equation 2.2.2.2](#theory-2.2.2-eq2) gives that energy as $hcF_\lambda/\lambda=GE_\lambda$, still per nanometer. The ratio is now in the input, so do not apply it again. A meter holds 10⁹ nm, so multiply by that number to get the input for each band.

<a id="theory-2.2.3-eq4" tabindex="-1"></a>
[Equation 2.2.3.4](#theory-2.2.3-eq4) · From the sensor’s unit to Particula’s input

$$
\begin{aligned}
\text{input}_i&=G_i\,E_i\times10^9\ \text{nm m}^{-1},\\
\text{input}_{350}&=2\times0.20\times10^9\\
&=4.0\times10^8\ \text{W m}^{-2}\,\text{m}^{-1}.
\end{aligned}
$$

<a id="theory-2.2.3-p15"></a>
Multiply 4.0 × 10⁸ W m⁻² m⁻¹ by the band width, 10⁻⁸ m, to recover 4.0 W m⁻². That is twice the 2.0 W m⁻² on the plane, as $G=2$ requires. The 400 nm input is 2.0 × 10⁸ in the same unit. Particula’s bins must touch, so we fill 355–395 nm with zeros. This calculation covers one NO₂ branch and accepts synthetic data only. Our cross sections and yields are still invented.

```python
from particula.dynamics.chemistry.catalog.spectral_photolysis import (
    synthetic_no2_photolysis,
)

box = {
    "format": "particula.closed-gas-inputs/1",
    "provenance": "Synthetic sky comparison",
    "temperature_K": 298,
    "pressure_Pa": 101325,
    "duration_s": 60,
    "units": "mol/m^3",
    "columns": [],
}


def particula_frequency(actinic_ratio):
    """Return J in 1/s from the two horizontal irradiances."""
    light_at_gas = [
        actinic_ratio * irradiance * 1e9  # W/m²/m
        for irradiance in (0.20, 0.0, 0.10)
    ]
    spectrum_input = {
        "format": "synthetic-no2-bins/1",
        "recipe": "Two invented 10 nm bands",
        "version": "1",
        "rights": "Original example",
        "uncertainty": "Defined values only",
        "angular_basis": "actinic-4pi-at-box",
        "branching_included": False,
        "temperature_K": 298,
        "wavelength_units": "nm",
        "band": [345, 405],
        "bins": [[345, 355], [355, 395], [395, 405]],
        "absorption_units": "m^2/molecule",
        "absorption": [2e-23, 0, 1e-23],
        "branch_yield": [0.50, 0, 0.25],
        "flux_units": "W/m^2/m",
        "times_s": [0, 60],
        "flux": [light_at_gas, light_at_gas],
        "qc": [0, 0],
        "max_gap_s": 60,
        "interpolation": "previous",
    }
    history = synthetic_no2_photolysis(inputs=box, spectrum=spectrum_input)
    return history["series"]["values"][0]


print("J in 1e-5 per s")
print(f"light at gas:   {particula_frequency(2.0) * 1e5:.2f}")
print(f"light on plane: {particula_frequency(1.0) * 1e5:.2f}")
```

```text
J in 1e-5 per s
light at gas:   8.05
light on plane: 4.03
```

<a id="theory-2.2.3-p16"></a>
The first value matches our sum. The second shows what happens if we pass the horizontal irradiance by mistake. The label `actinic-4pi-at-box` declares that the light already includes all directions, and Particula cannot check how we made the numbers. It returns half the correct frequency without a warning.

</details>

> With the same spectrum on a horizontal sensor and no light from below, a uniform sky gives twice the photolysis frequency of an overhead beam, because the sensor discounts slanted light and the gas does not. To find the actinic ratio, divide the light at the gas from all directions by the light on the plane, using the same units for both. The same total irradiance can also hide a different spectrum. At each wavelength, convert irradiance to photons and multiply by this ratio once. Then apply the cross section and the branch yield once each and add over wavelength.

<a id="theory-2.2.3-p17"></a>
We took the light at the molecule as given. Working out how air, clouds and the ground shape it belongs to §8.5, on radiative transfer. Real molecules bring their own cross sections and yields, which also depend on temperature. One textbook calculation follows NO₂ at ground level at 298 K, around noon on 1 July at 40°N. It uses photon counts already integrated over each band from 295 to 422.5 nm. The sum gives 8.14 × 10⁻³ s⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · p. 116, Table 4.6 · Calculated NO₂ photolysis rate at 298 K, summed over bands."). That is about 100 times our synthetic value under the uniform sky, and it corresponds to a mean lifetime of about two minutes against photolysis. Each NO₂ molecule that breaks in this way leaves NO and an oxygen atom. [Section 2.3](ozone-chemistry.md#theory-2.3) follows that atom to see when it replaces the ozone that NO consumed and when it makes new ozone.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). P. 88, Eq. 4.1, §4.2, pp. 91–92, Eqs. 4.5–4.6, p. 94, Eq. 4.19, §4.4, pp. 95–97, Eqs. 4.24–4.26 and Fig. 4.6, §4.5, pp. 99–100, Eq. 4.32, and p. 116, Table 4.6. Return to [photon energy](#theory-2.2.1-p2), [radiance](#theory-2.2.1-p4), [irradiance and actinic flux](#theory-2.2.2-p2), [the thin layer](#theory-2.2.2-p6), [the uniform hemisphere](#theory-2.2.2-p8), [the fixed beam](#theory-2.2.2-p9), [the cross section and yield](#theory-2.2.3-p1), [the photolysis frequency](#theory-2.2.3-p2) or [the NO₂ calculation](#theory-2.2.3-p17).

<a id="kazadzis"></a>
[2] S. Kazadzis et al. (2004). “Actinic flux and O¹D photolysis frequencies retrieved from spectral measurements of irradiance at Thessaloniki, Greece.” *Atmospheric Chemistry and Physics* 4, 2215–2226. [doi:10.5194/acp-4-2215-2004](https://doi.org/10.5194/acp-4-2215-2004). Pp. 2217–2218, Eq. 5. Return to [the mixed sky](#theory-2.2.2-p12), [uneven scattered light](#theory-2.2.2-p13), [the instrument](#theory-2.2.2-p14) or [its field of view](#theory-2.2.2-p15).

<a id="topaloglou"></a>
[3] C. Topaloglou et al. (2005). “NO₂ and HCHO photolysis frequencies from irradiance measurements in Thessaloniki, Greece.” *Atmospheric Chemistry and Physics* 5, 1645–1653. [doi:10.5194/acp-5-1645-2005](https://doi.org/10.5194/acp-5-1645-2005). §2 and Table 1, pp. 1646–1647, and §3.1, p. 1647, Fig. 2a. Return to [the site and measured ratios](#theory-2.2.2-p14) or [their limits](#theory-2.2.2-p15).
