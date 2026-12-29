---
theorySection: true
theorySymbols:
  F: local-direct-starlight-flux@theory-22.4.1-p2
  τ: local-extinction-optical-depth@theory-22.4.1-p2
  N: local-hydrogen-column@theory-22.4.1-p2
  H: local-hydrogen-nucleus-label@theory-22.4.1-p2
  σ: local-cross-section-per-hydrogen@theory-22.4.1-p2
  E: local-color-excess@theory-22.4.1-p7
  R: local-total-to-selective-extinction@theory-22.4.1-p10
  A: local-extinction-in-magnitudes@theory-22.4.1-p2
  n: local-hydrogen-number-density@theory-22.4.1-p3
  s: local-distance-along-beam@theory-22.4.1-p3
  f: local-infrared-opacity-multiplier@theory-22.4.2-p4
  U: local-absorbed-power-multiplier@theory-22.4.2-p4
  T: local-grain-temperature@theory-22.4.2-p4
  ν: local-light-frequency@theory-22.4.2-p3
  I: local-infrared-brightness@theory-22.4.2-p6
  B: local-planck-radiance@theory-22.4.2-p6
  P: local-power-per-hydrogen@theory-22.4.2-p7
  π: local-circle-constant@theory-22.4.2-p7
  h: local-planck-constant@theory-22.4.2-p7
  c: local-speed-of-light@theory-22.4.2-p7
  k: local-boltzmann-constant@theory-22.4.2-p7
  x: local-photon-energy-ratio@theory-22.4.2-p8
  β: local-opacity-exponent@theory-22.4.2-p10
  g: local-planck-temperature-sensitivity@theory-22.4.2-p13
description: Redden a star with interstellar dust, predict the dust's infrared glow, and see why one measurement cannot stand in for the other.
---

# 22.4 Interstellar extinction and emission

<a id="theory-22.4"></a>
<a id="theory-22.4-fig1"></a>
![Starlight crosses one interstellar dust cloud toward a telescope. Equal blue and red beams enter, and both leave narrower, with blue reduced more, so the star looks dimmer and redder. Separate wavy arrows leave the cloud in all directions, showing infrared light emitted by the dust. Starlight from all sides heats the dust. Beam widths are schematic.](../../images/interstellar-extinction/toc.svg)

<a id="theory-22.4-p1"></a>
The ring in [§22.3](ring-occultation.md#theory-22.3.2-p24) made a star look slightly bluer, because the receiver recovered more of the scattered light at short wavelengths. Dust between the stars makes a star look redder. Its grains are thousands of times smaller than our ring particles and scatter visible light over wide angles, so almost none of that light returns to a narrow view of the star. This time the color comes from the dust itself. The same dust also glows in the infrared. Can one mixture of grains explain both the reddening and the glow?

<a id="theory-22.4-p2"></a>
Yes, approximately, but the match does not prove that we have found the right grains. To see why, we will keep the reddening fixed and change only how the dust emits and how strongly it is heated. The star will look the same each time. The glow will not.

## Knowledge graph

<a id="theory-22.4-p3"></a>
The opening sketch contrasts blue and red. For the calculation we compare blue (B) with the middle of the visible spectrum (V). The top bar divides the V optical depth between scattering and absorption. Its percentages describe shares of that depth, not fractions of the star’s incoming light. Reddening compares how much the two bands dim.

<a id="theory-22.4-fig2"></a>
<img src="../../images/interstellar-extinction/graph.svg" width="350" alt="Concept map linking reddening and infrared glow. The grain mixture sets how much light one star's beam loses: V optical depth 0.098, with scattering accounting for 67% and absorption for 33%, and reddening of 0.033 magnitudes. That loss is not the heat supply, which is the starlight the grains absorb from every direction. With beam loss held fixed, reference dust at 18.0 K glows at 1.18 and 0.75 MJy/sr at 100 and 350 µm. Doubling the infrared opacity at the same heating cools it to 16.0 K and gives 0.88 and 1.11. Doubling the heating warms it to 20.2 K and gives 2.82 and 1.00. Doubling both matches the glow of twice as much dust, but reddening separates them, 0.033 against 0.066 magnitudes, if both views cover the same dust and the reddening per hydrogen nucleus is fixed." />

<a id="theory-22.4-p4"></a>
The crossed line separates what one beam loses from what grains absorb from all sides. **Infrared opacity** here measures how effectively the grains absorb infrared light per hydrogen nucleus. At a given temperature it also sets how efficiently they emit. Compare the first two sets of bars. When opacity doubles at fixed heating, the 100 µm bar *falls* and the 350 µm bar rises. The heating has not changed, so neither has the total power. The grains cool and send it out at longer wavelengths.

<a id="theory-22.4-p5"></a>
At the bottom, two clouds glow alike. One has twice the dust. The other has twice the infrared opacity and twice the heating per hydrogen nucleus. The arrow down the right edge shows how reddening separates them. The first cloud reddens the star twice as much, provided we see the same dust in both views and keep the same difference between B and V extinction per hydrogen nucleus.

<a id="theory-22.4.1"></a>
## 22.4.1 Extinction curves and composition

### Why does the star look redder?

<a id="theory-22.4.1-p1"></a>
Dust adds no red light to the star. It removes more of the blue. To measure the loss, astronomers compare a reddened star with a star of the same spectral type that has little dust in front of it [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF p. 3, §2 · The pair method for measuring extinction."). Repeating the comparison across many wavelengths gives an *extinction curve*.

<a id="theory-22.4.1-p2"></a>
Let $F_0$ be the flux we would receive without dust and $F$ the direct flux that remains. Dust and gas are mixed, so we count dust by the hydrogen that accompanies it. The **hydrogen column** $N_{\mathrm{H}}$ is the number of hydrogen nuclei along the path per unit area. The extinction cross section per hydrogen nucleus is $\sigma_{\mathrm{ext}}$. Their product is the optical depth $\tau$ of [§8.3](../optics/population-extinction.md#theory-8.3.3-eq1). Astronomers usually quote the loss as $A$, in magnitudes, where a larger number means a fainter star:

<a id="theory-22.4.1-eq1"></a>
[Equation 22.4.1.1](#theory-22.4.1-eq1)

$$
F=F_0e^{-\tau},\qquad
\tau=N_{\mathrm{H}}\,\sigma_{\mathrm{ext}},\qquad
A\approx1.086\,\tau.
$$

<details class="theory-proof">
<summary>Show full derivation · From lost light to magnitudes</summary>

<a id="theory-22.4.1-p3"></a>
**Follow the direct beam.** Let $n$ be the number of hydrogen nuclei per unit volume and $s$ the distance along the beam. A thin slice removes the fraction $n\sigma_{\mathrm{ext}}\,ds$ of the direct light. For the same grains all along the path, add up the slices.

<a id="theory-22.4.1-eq2" tabindex="-1"></a>
[Equation 22.4.1.2](#theory-22.4.1-eq2) · Loss along the path

$$
\begin{aligned}
\frac{dF}{ds}&=-n\,\sigma_{\mathrm{ext}}F,\\
\ln\frac{F_0}{F}&=\sigma_{\mathrm{ext}}\int n\,ds=N_{\mathrm{H}}\,\sigma_{\mathrm{ext}}=\tau.
\end{aligned}
$$

<a id="theory-22.4.1-p4"></a>
**Change to magnitudes.** The astronomical scale uses a base-ten logarithm and a factor of 2.5 [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF p. 3, §2, and p. 29, Table 4, note f · Definition of extinction in magnitudes and its conversion from cross section.").

<a id="theory-22.4.1-eq3" tabindex="-1"></a>
[Equation 22.4.1.3](#theory-22.4.1-eq3) · Extinction in magnitudes

$$
A=2.5\log_{10}\frac{F_0}{F}=\frac{2.5}{\ln 10}\,\tau\approx1.086\,\tau.
$$

<a id="theory-22.4.1-p5"></a>
**Check it.** With no dust, $\tau=0$ and $A=0$. The result needs all the dust in front of the star and almost no scattered light in the receiver. Dust close to the star or a wider aperture can return scattered light to the image. Then we need a scattering calculation for these grains and this aperture. The ring formula in §22.3 assumed opaque grains much larger than the wavelength.

</details>

<a id="theory-22.4.1-p6"></a>
Take a thin cloud with $N_{\mathrm{H}}=2\times10^{20}$ cm⁻². For the grains we borrow cross sections from a published dust model at two wavelengths, one blue (B, 0.44 µm) and one in the middle of the visible (V, 0.55 µm) [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF p. 29, Table 4, B and V rows · Extinction cross sections per H and scattering albedos from the grain model.").

| Band | Extinction per H (cm²) | Optical depth | Extinction (mag) |
| --- | ---: | ---: | ---: |
| B, 0.44 µm | $6.41\times10^{-22}$ | 0.128 | 0.139 |
| V, 0.55 µm | $4.89\times10^{-22}$ | 0.098 | 0.106 |

<a id="theory-22.4.1-p7"></a>
The difference, $A_B-A_V=0.033$ mag, is the **reddening**, written $E(B-V)$. It is small because the cloud is thin. Doubling the column doubles it.

### Where did the light go?

<a id="theory-22.4.1-p8"></a>
Extinction measures the dimming at each wavelength. Reddening compares those losses in magnitudes. A cloud that dims B and V equally leaves the star’s color unchanged. Extinction is [scattering plus absorption](../optics/cross-sections.md#theory-8.1.3-eq1), and in this model 67% of the V extinction is scattering [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF p. 29, Table 4 · V albedo 0.674."). Of the optical depth of 0.098, only 0.032 is absorption.

<a id="theory-22.4.1-p9"></a>
At the end of [§22.2](radiation-forces.md#theory-22.2.2-p29), an absorbing grain and an evenly scattering grain felt the same push from light. In the infrared they would part company. A grain that scatters everything takes in no power, so starlight cannot warm it. **Extinction is not heating.**

### What can the curve say about the grains?

<a id="theory-22.4.1-p10"></a>
The slope mostly speaks about size. Grains much larger than the wavelength remove all colors about equally. Grains much smaller scatter blue far more strongly than red, as in the [small-sphere limit of §8.2](../optics/sphere-limits.md#theory-8.2.2-eq1). A common measure of the slope is $R_V=A_V/E(B-V)$. A small $R_V$ means strong reddening for a given dimming. It averages about 3.1 in diffuse Milky Way dust but runs from 2.1 to 5.8 between directions [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF pp. 3–4, §2.1.1 · Gray and Rayleigh limits, and the range and average of R_V."). Our two single wavelengths give 3.22. The hydrogen column cancels in that ratio.

<a id="theory-22.4.1-p11"></a>
Composition needs finer detail. A broad absorption near 9.7 µm points to silicates, and a strong bump near 0.22 µm probably comes from carbon in graphite-like sheets [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF pp. 9–11, §§3.1–3.2 · The 2175 Å feature and the silicate feature at 9.7 µm."). Two broad colors show neither. They fix a column times a difference of cross sections, and many mixtures can supply the same product.

<a id="theory-22.4.1-p12"></a>
Even the hydrogen count matters. Our cross sections imply $6.1\times10^{21}$ nuclei per cm² for each magnitude of reddening. A 2023 model of high-latitude dust adopts $8.8\times10^{21}$ [[2]](#hensley "Hensley & Draine (2023) · arXiv:2208.12365v2, PDF p. 7, §4.1 · Hydrogen column per unit reddening adopted for the diffuse interstellar medium."), which would give our column 0.023 mag instead of 0.033. Our cloud is an example built on one model. It is not a prediction for a particular direction.

<a id="theory-22.4.1-p13"></a>
The star’s image has told us what failed to arrive. Most of the missing visible light was only turned aside. The rest stayed in the grains, along with starlight absorbed from every other direction. What happens to that energy?

<a id="theory-22.4.2"></a>
## 22.4.2 Thermal emission and abundance constraints

### How warm does a grain become?

<a id="theory-22.4.2-p1"></a>
A grain warms until it emits as much power as it absorbs. The absorbed power adds up all wavelengths of starlight, from all directions. One star’s V extinction cannot supply that sum.

<a id="theory-22.4.2-p2"></a>
A grain that absorbs well at some wavelength also emits well there. [Section 8.5](../optics/radiative-transfer.md#theory-8.5.1-p7) gives the rule. Multiply the orientation-averaged absorption cross section per hydrogen nucleus by the Planck radiance at the grain’s temperature. This gives the power emitted per hydrogen nucleus per steradian and per unit frequency when we use radiance per hertz. Section 8.5 uses radiance per unit wavelength. The cross section need not match the grain’s surface. Interstellar grains are far smaller than the infrared waves they emit, and their emission depends on material, shape and structure.

<a id="theory-22.4.2-p3"></a>
We need a simple law for that cross section. Let $\nu$ be the frequency of the light. For the reference grains we take $\sigma_0=3.58\times10^{-26}$ cm² per H at 350 µm, from the same published model [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF p. 30, Table 5, 350 µm row · Extinction cross section per H. The listed albedo is 0.00000, so we use it as absorption."), and let it grow as $\nu^2$. The tabulated scattering fraction at 350 µm rounds to zero, so we use the extinction cross section as an approximation to absorption. Simple small crystalline spheres follow that law. Real grain materials can depart from it [[3]](#bh "Bohren & Huffman (1983) · §14.5.8, p. 466 · Far-infrared emissivity of small crystalline spheres varies as the inverse square of wavelength, with departures for amorphous grains.").

<a id="theory-22.4.2-p4"></a>
Now give the dust two controls. The **infrared opacity multiplier** $f$ scales the absorption cross section at every far-infrared wavelength that carries power. The **heating multiplier** $U$ scales the starlight power absorbed per hydrogen nucleus. It depends on both the incoming light and how much of it the grains absorb. The grains absorb most of their heating light at much shorter wavelengths than those at which they radiate. In this experiment we can change the infrared opacity while holding absorption of starlight fixed. Both multipliers equal 1 for the reference dust, whose temperature we *choose* to be $T_0=18$ K. Balancing heating and cooling gives the temperature $T$ for the other cases.

<a id="theory-22.4.2-eq1"></a>
[Equation 22.4.2.1](#theory-22.4.2-eq1)

$$
T=T_0\left(\frac{U}{f}\right)^{1/6}.
$$

<a id="theory-22.4.2-p5"></a>
A black surface radiates power proportional to $T^4$. As the grains warm, their radiation shifts to higher frequencies where our $\nu^2$ law gives them a larger emitting cross section. That adds two powers of temperature, so [emitted power](#theory-22.4.2-eq4) grows as $fT^6$. Doubling the heating warms the grains by only 12%, from 18.0 to 20.2 K. Doubling $f$ cools them to 16.0 K.

<a id="theory-22.4.2-p6"></a>
The brightness $I_\nu$ is the power we receive per unit area, solid angle and frequency. Infrared astronomers use the megajansky per steradian, with 1 MJy/sr equal to $10^{-20}$ W m⁻² Hz⁻¹ sr⁻¹. Our cloud is nearly transparent in the infrared, with an optical depth below $2\times10^{-4}$ at 100 µm in all four cases, so the grains’ light simply adds up. With $B_\nu(T)$ the Planck radiance per unit frequency and $\nu_0$ the frequency at 350 µm,

<a id="theory-22.4.2-eq2"></a>
[Equation 22.4.2.2](#theory-22.4.2-eq2)

$$
I_\nu=N_{\mathrm{H}}\,f\,\sigma_0\left(\frac{\nu}{\nu_0}\right)^2B_\nu(T).
$$

<details class="theory-proof">
<summary>Show full derivation · Why the temperature follows a sixth root</summary>

<a id="theory-22.4.2-p7"></a>
**Add up the emitted power.** Let $P$ be the power emitted per hydrogen nucleus. Emission is the same in all directions, which gives a factor $4\pi$, where $\pi$ is the circle constant. The Planck radiance contains the Planck constant $h$, the speed of light $c$ and the Boltzmann constant $k$. Section 8.5 writes it per unit wavelength. Here it is per unit frequency.

<a id="theory-22.4.2-eq3" tabindex="-1"></a>
[Equation 22.4.2.3](#theory-22.4.2-eq3) · Power emitted per hydrogen nucleus

$$
\begin{aligned}
P&=4\pi\int_0^\infty f\sigma_0\left(\frac{\nu}{\nu_0}\right)^2B_\nu(T)\,d\nu,\\
B_\nu(T)&=\frac{2h\nu^3}{c^2}\,\frac{1}{e^{h\nu/kT}-1}.
\end{aligned}
$$

<a id="theory-22.4.2-p8"></a>
**Take the temperature outside.** Let $x=h\nu/(kT)$, the photon energy divided by $kT$. The two factors of $\nu$ from the cross section and three from the Planck law give $x^5$. The step $d\nu$ supplies a sixth factor of $T$.

<a id="theory-22.4.2-eq4" tabindex="-1"></a>
[Equation 22.4.2.4](#theory-22.4.2-eq4) · Emitted power rises as the sixth power of temperature

$$
\begin{aligned}
P&=\frac{8\pi h}{c^2}\,\frac{f\sigma_0}{\nu_0^2}\left(\frac{kT}{h}\right)^6\int_0^\infty\frac{x^5}{e^x-1}\,dx\\
&\propto fT^6.
\end{aligned}
$$

<a id="theory-22.4.2-p9"></a>
**Balance it.** The integral is a number, about 122.1. Absorbed power is $U$ times its reference value, so $fT^6=UT_0^6$. Solving for $T$ gives [Equation 22.4.2.1](#theory-22.4.2-eq1).

<a id="theory-22.4.2-p10"></a>
**Check it.** If $f=U$, the temperature stays at $T_0$. At 18 K the reference dust emits $3.07\times10^{-31}$ W per hydrogen nucleus. A separate numerical integration and root search give the same power and all four temperatures below. The result needs grains at one steady temperature and a $\nu^2$ law across the whole emitted spectrum. For a cross section proportional to $\nu^\beta$ with exponent $\beta>-3$, the exponent $1/6$ becomes $1/(4+\beta)$.

</details>

### Do better emitters glow brighter?

<a id="theory-22.4.2-p11"></a>
The map showed what happens when we double infrared opacity alone. Now double the absorbed power too. Before looking at the last row, predict the temperature and the brightness in both bands. The table gives brightness in MJy/sr and emitted power per hydrogen nucleus relative to the reference cloud.

| Case | $f$ | $U$ | T (K) | 100 µm | 350 µm | Power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 1 | 1 | 18.0 | 1.18 | 0.75 | 1× |
| Higher opacity | 2 | 1 | 16.0 | 0.88 | 1.11 | 1× |
| Heated more | 1 | 2 | 20.2 | 2.82 | 1.00 | 2× |
| Both | 2 | 2 | 18.0 | 2.35 | 1.51 | 2× |

<a id="theory-22.4.2-p12"></a>
**All four clouds redden the star by the same 0.033 mag.** The better emitter is 25% fainter at 100 µm and 47% brighter at 350 µm. A grain can give back only the power it takes in, so it settles at a lower temperature. Cooler dust may therefore be a better emitter. It does not have to sit in weaker starlight.

<a id="theory-22.4.2-p38"></a>
The program uses SI units and prints brightness in MJy/sr.

```python
"""Four clouds with the same reddening and different infrared signals."""

import numpy as np
from scipy.constants import c, h, k

# Convert column from cm^-2 to m^-2 by multiplying by 1e4.
# Cross sections go from cm^2 to m^2 with the opposite factor.
hydrogen_column = 2e24  # H nuclei m^-2
extinction_blue, extinction_visual = 6.41e-26, 4.89e-26  # m^2 per H
absorption_350 = 3.58e-30  # m^2 per H at 350 um, reference grains
wavelengths = np.array([100, 350]) * 1e-6  # m


def temperature(emitting_factor, heating_factor):
    """Return equilibrium temperature (K) for opacity rising as frequency^2."""
    return 18 * (heating_factor / emitting_factor) ** (1 / 6)


def brightness(wavelength, emitting_factor, heating_factor):
    """Return optically thin brightness in MJy/sr."""
    exponent = h * c / (
        wavelength * k * temperature(emitting_factor, heating_factor))
    # B_nu at nu = c / wavelength, still per Hz.
    planck = 2 * h * c / wavelength**3 / np.expm1(exponent)
    infrared_depth = (hydrogen_column * emitting_factor * absorption_350
                      * (350e-6 / wavelength) ** 2)
    return infrared_depth * planck / 1e-20


if __name__ == "__main__":
    visual_depth = hydrogen_column * extinction_visual
    reddening = 2.5 / np.log(10) * hydrogen_column * (
        extinction_blue - extinction_visual)
    print(f"every case: tau_V = {visual_depth:.4f}, "
          f"E(B-V) = {reddening:.3f} mag")
    print("f  U  T (K)  I100  I350  Power per H / reference")
    for f, u in [(1, 1), (2, 1), (1, 2), (2, 2)]:
        t = temperature(f, u)
        i100, i350 = brightness(wavelengths, f, u)  # MJy/sr
        power = f * (t / 18) ** 6
        print(f"{f}  {u}  {t:5.1f}  {i100:.2f}  {i350:.2f}  {power:.0f}x")
```

```text
every case: tau_V = 0.0978, E(B-V) = 0.033 mag
f  U  T (K)  I100  I350  Power per H / reference
1  1   18.0  1.18  0.75  1x
2  1   16.0  0.88  1.11  1x
1  2   20.2  2.82  1.00  2x
2  2   18.0  2.35  1.51  2x
```

<a id="theory-22.4.2-fig1"></a>
![Two brightness spectra from 45 to 1000 µm, on a logarithmic wavelength axis. A solid curve shows reference dust at 18.0 K. A dashed curve shows dust at 16.0 K with twice the emitting cross section. The solid curve is higher at 100 µm, where the dashed one is 25% fainter. The dashed curve is higher at 350 µm, by 47%. They cross near 142 µm.](../../images/interstellar-extinction/plot.svg)

**Figure 22.4.2.1.** Infrared brightness of two model clouds that absorb and emit the same total power. “2× IR opacity” doubles the infrared absorption cross section per hydrogen nucleus. The physical surface area need not double. The curves cross near 142 µm. Areas on this plot do not show power, because the vertical axis is brightness per unit frequency and the horizontal axis is logarithmic wavelength.

<details class="theory-proof">
<summary>Show full derivation · Why the two bands move in opposite directions</summary>

<a id="theory-22.4.2-p13"></a>
**Compare two effects.** Raising $f$ multiplies the emission directly, but it also lowers $T$. Let $g$ be the percentage change in Planck radiance for a 1% change in temperature. With $x=h\nu/(kT)$, differentiating the Planck law gives $g=x/(1-e^{-x})$. From [Equation 22.4.2.1](#theory-22.4.2-eq1), a 1% rise in $f$ at fixed heating lowers $T$ by about 0.17%.

<a id="theory-22.4.2-eq5" tabindex="-1"></a>
[Equation 22.4.2.5](#theory-22.4.2-eq5) · Response to a small change in opacity or heating

$$
\begin{aligned}
\left.\frac{\partial\ln I_\nu}{\partial\ln f}\right|_U&=1-\frac{g}{6},\\
\left.\frac{\partial\ln I_\nu}{\partial\ln U}\right|_f&=\frac{g}{6}.
\end{aligned}
$$

<a id="theory-22.4.2-p14"></a>
**Read the sign.** At 18 K, $g=8.00$ at 100 µm and 2.54 at 350 µm. A 1% rise in $f$ therefore changes the two bands by −0.33% and +0.58%. The sign changes where $g=6$, near 134 µm. For the full doubling the crossing moves to 142 µm. More heating raises every wavelength, since $g$ is always positive.

<a id="theory-22.4.2-p15"></a>
**Find what stays hidden.** Put the temperature into [Equation 22.4.2.2](#theory-22.4.2-eq2).

<a id="theory-22.4.2-eq6" tabindex="-1"></a>
[Equation 22.4.2.6](#theory-22.4.2-eq6) · Only two combinations reach the infrared

$$
I_\nu=(N_{\mathrm{H}}f)\,\sigma_0\left(\frac{\nu}{\nu_0}\right)^2B_\nu\!\left[T_0\left(\frac{U}{f}\right)^{1/6}\right].
$$

<a id="theory-22.4.2-p16"></a>
**Check it.** The spectrum depends only on $N_{\mathrm{H}}f$ and $U/f$. Double $f$ and $U$, or double $N_{\mathrm{H}}$, and the result is the same at *every* wavelength. Adding infrared bands cannot separate the two. The column must come from somewhere else.

</details>

### Which pairs of clouds look alike?

<a id="theory-22.4.2-p17"></a>
Divide the 100 µm brightness by the 350 µm brightness. This **infrared color** is about 1.56 for both the reference and the last row, using unrounded values. The common factor $N_{\mathrm{H}}f$ cancels. The shorter band brightens faster as temperature rises, so the ratio gives the temperature for our opacity law and a single temperature throughout the beam. That fixes $U/f$.

<a id="theory-22.4.2-p39"></a>
**Try a cloud with a known column.** Use that column in the program. Set $f=1$ and vary $U$ until the calculated color matches the observed ratio. Divide the observed 350 µm brightness by the trial brightness to get $f$. Multiply the trial $U$ by that same factor to recover the actual heating multiplier.

<a id="theory-22.4.2-p18"></a>
What if the column is unknown? Give the reference dust twice the column. It glows at 2.35 and 1.51 MJy/sr, exactly like the cloud whose infrared opacity and heating both doubled. Its reddening is 0.066 mag instead of 0.033. **This is why we pair the measurements.** With a known difference between B and V extinction cross sections per hydrogen nucleus, reddening gives the column that the glow cannot.

### Where does the simple model stop?

<a id="theory-22.4.2-p19"></a>
**Tiny grains flash.** We gave every grain one steady temperature. In the 2003 model that works for radii above about 0.02 µm. Below about 0.005 µm, one absorbed photon makes the temperature jump, and the grain cools before the next arrives. About 20% of the absorbed starlight comes back at wavelengths shorter than 12 µm, from tiny carbon-rich particles called PAHs, short for polycyclic aromatic hydrocarbons. About two thirds of the emitted power lies beyond 50 µm, from larger grains near 15 to 20 K [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF pp. 28 and 30, §9 · Steady and spiking grains, and the shares of emitted power, for average diffuse starlight."). Our two bands describe only that second group.

<a id="theory-22.4.2-p20"></a>
**The opacity law is a choice.** Extending the 350 µm value as $\nu^2$ gives $4.39\times10^{-25}$ cm² per H at 100 µm, against $5.07\times10^{-25}$ in the published table [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF p. 30, Table 5, 100 µm row · Tabulated cross section, about 16% above our power law."). We also changed $f$ without touching the visible extinction. That isolates one effect, but we have not shown that any real material would allow it.

<a id="theory-22.4.2-p21"></a>
**The two views may miss each other.** Put the star halfway through a uniform cloud. Only the front half reddens it, while the infrared view takes in the whole cloud. The glow per unit reddening doubles with no change in the grains. A star also samples a thin line, while an infrared map averages over a patch of sky.

### Does more reddening go with more infrared light?

<a id="theory-22.4.2-p22"></a>
Quasars lie behind the Milky Way’s entire dust column. The Planck team compared the colors of 53,399 quasars with the dust radiance in the surrounding patches of sky. Reddening rose with radiance, by about 0.0054 mag for each $10^{-8}$ W m⁻² sr⁻¹ [[4]](#planck11 "Planck Collaboration XI (2014) · arXiv:1312.1300v5, PDF p. 24, §6.1 and Fig. 22 · Regression of quasar reddening on dust radiance at high Galactic latitude."). Radiance here sums the emission over frequency.

<a id="theory-22.4.2-p23"></a>
The team also used neutral atomic hydrogen to estimate the gas column in diffuse high-latitude regions. They found that dust with a larger opacity per hydrogen nucleus at 850 µm tends to be cooler, while its emitted power per nucleus stays about constant [[4]](#planck11 "Planck Collaboration XI (2014) · arXiv:1312.1300v5, PDF p. 1, abstract and p. 21, Fig. 19 · Opacity and temperature anticorrelate while dust luminosity per hydrogen atom stays about constant."). That is the direction of our “Higher opacity” row. The pattern suggests varying grain properties. But the same spectrum sets both the fitted temperature and opacity, so errors in one can affect the other. The radiation field can vary too.

### Can stronger starlight explain the difference?

<a id="theory-22.4.2-p24"></a>
The Planck team grouped quasar directions by a heating parameter fitted to the dust emission. They inferred V extinction from quasar colors using a curve with $R_V=3.1$. From the lowest to the highest of 20 groups, the 100 µm brightness per magnitude of V extinction rose from 10.2 to 19.2 MJy/sr. At 350 µm it hardly moved, from 9.33 to 9.19 MJy/sr [[5]](#planck29 "Planck Collaboration Int. XXIX (2016) · arXiv:1409.2495v3, PDF p. 11, footnote 13, p. 14, §7, p. 18, Table 3, rows 1 and 20, and pp. 22–24, Appendix B · Infrared brightness per unit of quasar V extinction."). These are group estimates. Each group’s normalization may be uncertain by up to about 15%. An error in V extinction shifts both bands together, so it matters that the bands change so differently.

<a id="theory-22.4.2-p36"></a>
**Uniform heating misses the two central estimates in our example.** Start at 18 K. Keep the grains, column and shape of the starlight spectrum fixed. To match the 88% rise at 100 µm, increase the starlight intensity by 64%. Absorbed power rises by the same fraction. The grains warm to 19.55 K and the 350 µm brightness rises by 23%. Starting at 16.9 K to match the first group’s color gives a similar 22% rise.

<a id="theory-22.4.2-p40"></a>
How much does the normalization matter? As a sensitivity check, shift both bands of the first group down 15% and both bands of the last group up 15%. Match the revised 100 µm change from 18 K. The predicted 350 µm ratio now exceeds the revised ratio by only 1.5%. We have no probability for such opposite shifts. This single-wavelength calculation tests the central values without accounting for filter widths or establishing a statistical rejection.

<a id="theory-22.4.2-p37"></a>
A beam can also contain dust at several temperatures. Starting with 18 K dust, put 65.7% of the column at 15 K and the rest at 22.6 K. At unchanged opacity the two brightnesses then shift by about +88% and −1.5%. We chose the warm fraction and temperature to match two changes. That leaves the absolute brightness and the rest of the spectrum untested. Fanciullo and colleagues tested three detailed models against the wider spectrum. Varying only the starlight intensity in those models failed to explain the full variation [[6]](#fanciullo "Fanciullo et al. (2015) · arXiv:1506.07011v1, PDF p. 1, abstract, pp. 2–3, §2.2 and p. 5, §4 · All three tested models fail if radiation intensity is the only variable.").

### Which mixtures recover the average V extinction?

<a id="theory-22.4.2-p33"></a>
The Planck team fitted the emission with the Draine and Li (2007) model. The model reproduced the infrared spectrum over most of the sky but predicted about twice the visible extinction inferred from quasar colors [[5]](#planck29 "Planck Collaboration Int. XXIX (2016) · arXiv:1409.2495v3, PDF p. 1, abstract, and p. 12, §6.2 · The Draine & Li (2007) model overpredicts quasar V extinction by a factor of 2.0 on average."). Fanciullo and colleagues found that the Jones model matched the average V extinction when fitted to the emission [[6]](#fanciullo "Fanciullo et al. (2015) · arXiv:1506.07011v1, PDF p. 3, §3.1 · Average V extinction recovered with the Jones et al. (2013) model."). That narrower test does not establish a match across the entire extinction curve.

### What if we measure the gas independently?

<a id="theory-22.4.2-p34"></a>
Toward the radio source 3C33, Nguyen and colleagues used the 21 cm radio line to measure $3.25\times10^{20}$ neutral hydrogen atoms per cm². A map based on star colors gives $0.0354\pm0.0042$ mag of reddening there [[7]](#nguyen "Nguyen et al. (2018) · pp. 3–5 and 8, Table 2, 3C33 · Atomic hydrogen column and stellar reddening map."). Counting only that gas, our cross sections give 0.054 mag. Working backward from the reddening gives only $2.15\times10^{20}$ hydrogen nuclei per cm². Adding unseen gas would widen this gap. The dust may differ from our model, but the measurements also cover different patches of sky and our two wavelengths only approximate the filters.

<a id="theory-22.4.2-p35"></a>
Toward 3C33 we get $9.2\times10^{21}$ neutral hydrogen atoms per cm² per magnitude. Fitting the 34 directions with no detected molecular gas out of 93 surveyed, the team found $(9.4\pm1.6)\times10^{21}$ neutral hydrogen atoms per cm² per magnitude of reddening [[7]](#nguyen "Nguyen et al. (2018) · p. 15 · Fit through the origin with 95% confidence limits."). Our [model cross sections](#theory-22.4.1-p12) give only $6.1\times10^{21}$. Even the neutral atoms alone outnumber what we would infer from reddening. The radio line misses ionized and molecular gas.

### Is there enough material?

<a id="theory-22.4.2-p25"></a>
A mixture can match both signals and still ask for more atoms than space provides. Astronomers estimate the solid material by taking the total supply of each element and subtracting what remains in the gas. Absorption lines in starlight reveal the gas contribution. The assumed stellar abundances set the total supply.

<a id="theory-22.4.2-p26"></a>
**The 2003 mixture.** Draine combined silicate grains, graphite grains and PAHs. The mixture reproduces the average extinction and the average infrared spectrum of diffuse dust. These are separate averages [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF pp. 23–24, §7, p. 30, §9 and p. 34, Fig. 15 · Extinction model and comparison with diffuse infrared emission."). They do not test both signals along each individual sightline. Draine estimated the available material along the line to ζ Ophiuchi using F and G stars as the abundance standard. In units of $10^{-27}$ cm³ per hydrogen nucleus, the mixture needed 2.10 of carbon against 2.05 available, and 3.68 of silicate against 2.90 available. **It overspent its silicate budget by about a quarter** [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF pp. 34–35, §11 · Volumes required and available. The text gives the silicate excess as about 26%."). The mixture also left out whatever absorbs at 3.4 µm [[1]](#draine "Draine (2003) · arXiv:astro-ph/0304489v1, PDF p. 24, §7 · The provisional model has no component for the observed 3.4 µm feature."). Draine noted that irregular or porous grains might reduce the cost, and did not reject the model.

<a id="theory-22.4.2-p27"></a>
**A 2023 mixture.** That shortfall belongs to one model and the abundances adopted for it. Hensley and Draine later replaced the separate large grains with a single composite material and kept PAHs. Their model fits extinction, emission and polarization together, and its composite grains use 70% of the volume they estimate is available [[2]](#hensley "Hensley & Draine (2023) · arXiv:2208.12365v2, PDF p. 1, abstract, p. 9, §5.1 and p. 29, §7 · Joint fit and composite volume 3.92 of an estimated 5.58, in units of 10⁻²⁷ cm³ per H."). The model also adopts less extinction per hydrogen nucleus [[2]](#hensley "Hensley & Draine (2023) · arXiv:2208.12365v2, PDF p. 4, §2.3.1 · The authors adopt about one third less V extinction per H."). The change in assumptions matters when comparing the budgets. The authors do not claim that their model is the only one the observations allow, or that one fixed model suits every environment [[2]](#hensley "Hensley & Draine (2023) · arXiv:2208.12365v2, PDF pp. 28–29, §§6.3.3–6.3.4 · The authors do not argue for a unique model, and say one static model does not suffice everywhere.").

### Try a changed case

<a id="theory-22.4.2-p28"></a>
Use the same infrared model throughout. For the first three cases keep the same difference between B and V extinction per hydrogen nucleus. Decide what changed in each cloud before reading our answers.

1. The cloud glows at 2.35 and 1.51 MJy/sr at 100 and 350 µm. A quasar behind it is reddened by 0.066 mag.
2. Another cloud glows at 0.44 and 0.55 MJy/sr, and reddens a background quasar by 0.033 mag. Compare the ratio of the two rounded brightnesses with the ratios in the table to estimate the temperature. Has the infrared opacity increased?
3. A third cloud has the glow of cloud 1 but reddens a star of uncertain distance by 0.033 mag. Name two explanations.
4. Now let the visible extinction per nucleus vary. The glow again matches cloud 1. A background quasar shows 0.033 mag of reddening. Suppose we know the total column across all forms of hydrogen is $4\times10^{20}$ hydrogen nuclei per cm². What changed?

<a id="theory-22.4.2-p29"></a>
*Answers.*

1. The column doubled. Reddening is twice the reference, and so is each infrared band, with $f=U=1$. Without the reddening, $f=U=2$ in the original column would fit as well.
2. No. The ratio $0.44/0.55=0.80$ gives about 16 K, so $U/f$ is close to 1/2. The reddening gives the reference column. Both bands are about half the “Higher opacity” values, so $f$ is about 1 and $U$ about 1/2. The dust absorbs half as much power per hydrogen nucleus. The starlight could be weaker, or the grains could scatter more and absorb less at the same extinction.
3. The grains may have $f=U=2$ in the reference column. Or the cloud may have twice the column of ordinary dust with the star halfway through it. A source beyond the cloud tells them apart.
4. The doubled column explains both infrared bands with $f=U=1$. Yet the reddening is only half that of cloud 1. The difference between blue and visual extinction cross sections per nucleus must have halved.

### What did the starlight tell us?

<a id="theory-22.4.2-p30"></a>
One mixture can explain both reddening and infrared emission, on average and approximately. The fit does not identify a unique mixture. Each measurement adds something the others leave out.

| We measure | It tells us | It leaves open |
| --- | --- | --- |
| Gas column from 21 cm | Neutral atomic hydrogen along the path | Molecular and ionized gas |
| Reddening | Column times a difference in extinction cross sections, in magnitude units | How the light divides between scattering and absorption |
| Infrared color | $U/f$, for one temperature and a known opacity law | Better emission or weaker heating |
| Infrared brightness | $N_{\mathrm{H}}f$, once the color fixes the temperature | More dust or better emitters |
| Elements missing from the gas | How much solid material is available | Grain size, shape and optical properties |

<a id="theory-22.4.2-p31"></a>
This chapter asked what a collected grain or a beam of starlight can reveal about unseen dust. Each record kept one property and lost others. In [§22.1](cosmic-dust.md#theory-22.1.1-p8) an outline kept a grain’s area and lost its depth. In [§22.2](radiation-forces.md#theory-22.2.1-p2) area per mass set the scale of the radiation push but could not give the charge. In [§22.3](ring-occultation.md#theory-22.3.2-p2) a dimmed star showed how much light a receiver failed to count, which gave the grain area only after we knew the angle it accepted. Here a star’s color told us how much more the cloud dimmed blue light than visual light. The [glow of a disk around a young star](../disks/what-disk-images-constrain.md#theory-23.4.1-p3) raises a related question. How much dust would it take to make that light?

<a id="theory-22.4.2-p32"></a>
> The two clouds with identical infrared spectra show why we need a second measurement. Reddening separated them while we held reddening per hydrogen nucleus fixed. Once we let that change, we needed a gas measurement too. Compare all three measurements on the same dust, then check whether the proposed grains fit the available supply of elements.

Before interpreting the image, ask [what keeps the grains in a thin layer](../disks/coupling-to-orbiting-gas.md#theory-23.1-p1) as they orbit the star.

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="draine"></a>
[1] B. T. Draine (2003). Interstellar dust grains. *Annual Review of Astronomy and Astrophysics* 41, 241–289. [doi:10.1146/annurev.astro.41.011802.094840](https://doi.org/10.1146/annurev.astro.41.011802.094840). Page numbers refer to the version read, [arXiv:astro-ph/0304489v1](https://arxiv.org/abs/astro-ph/0304489v1). The cross sections are model results from Tables 4 and 5. Return to [the pair method](#theory-22.4.1-p1), [magnitudes](#theory-22.4.1-p4), [the B and V cross sections](#theory-22.4.1-p6), [scattering in V](#theory-22.4.1-p8), [the slope of the curve](#theory-22.4.1-p10), [spectral features](#theory-22.4.1-p11), [the 350 µm cross section](#theory-22.4.2-p3), [tiny grains](#theory-22.4.2-p19), [the 100 µm comparison](#theory-22.4.2-p20) or [the silicate budget](#theory-22.4.2-p26).

<a id="hensley"></a>
[2] B. S. Hensley and B. T. Draine (2023). The Astrodust+PAH model: a unified description of the extinction, emission, and polarization from dust in the diffuse interstellar medium. *The Astrophysical Journal* 948, 55. [doi:10.3847/1538-4357/acc4c2](https://doi.org/10.3847/1538-4357/acc4c2). Page numbers refer to the version read, [arXiv:2208.12365v2](https://arxiv.org/abs/2208.12365v2). Return to [hydrogen per reddening](#theory-22.4.1-p12) or [the 2023 mixture](#theory-22.4.2-p27).

<a id="bh"></a>
[3] C. F. Bohren and D. R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). §14.5.8, p. 466. [Return to the opacity law](#theory-22.4.2-p3).

<a id="planck11"></a>
[4] Planck Collaboration (2014). Planck 2013 results. XI. All-sky model of thermal dust emission. *Astronomy & Astrophysics* 571, A11. [doi:10.1051/0004-6361/201323195](https://doi.org/10.1051/0004-6361/201323195). Page numbers refer to the version read, [arXiv:1312.1300v5](https://arxiv.org/abs/1312.1300v5). Return to [the quasar comparison](#theory-22.4.2-p22) or [opacity and temperature](#theory-22.4.2-p23).

<a id="planck29"></a>
[5] Planck Collaboration (2016). Planck intermediate results. XXIX. All-sky dust modelling with Planck, IRAS, and WISE observations. *Astronomy & Astrophysics* 586, A132. [doi:10.1051/0004-6361/201424945](https://doi.org/10.1051/0004-6361/201424945). Page numbers refer to the version read, [arXiv:1409.2495v3](https://arxiv.org/abs/1409.2495v3). P. 18, Table 3 reports brightness per magnitude from group regressions. P. 14, §7 gives up to about 15% uncertainty in the normalization. Return to [the 20 groups](#theory-22.4.2-p24) or [the predicted extinction](#theory-22.4.2-p33).

<a id="fanciullo"></a>
[6] L. Fanciullo and others (2015). Dust models post-Planck: constraining the far-infrared opacity of dust in the diffuse interstellar medium. *Astronomy & Astrophysics* 580, A136. [doi:10.1051/0004-6361/201525677](https://doi.org/10.1051/0004-6361/201525677). Page numbers refer to the version read, [arXiv:1506.07011v1](https://arxiv.org/abs/1506.07011v1). The study reanalyzes the grouped data from source 5. Return to [starlight alone](#theory-22.4.2-p37) or [the Jones model](#theory-22.4.2-p33).

<a id="nguyen"></a>
[7] H. Nguyen and others (2018). Dust–gas scaling relations and OH abundance in the Galactic ISM. *The Astrophysical Journal* 862, 49. [doi:10.3847/1538-4357/aac82b](https://doi.org/10.3847/1538-4357/aac82b). Journal pp. 3–5, p. 8, Table 2 and p. 15. Return to [the gas column](#theory-22.4.2-p34) or [the 34 directions](#theory-22.4.2-p35).
