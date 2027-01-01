---
theorySection: true
theorySymbols:
  V: local-detector-voltage@theory-10.26.1-p1
  m: local-air-mass@theory-10.26.1-p2
  τ: local-vertical-optical-depth@theory-10.26.1-p2
  d: local-earth-sun-distance-ratio@theory-10.26.1-p2
  E: local-direct-normal-irradiance@theory-10.26.1-p4
  s: local-path-length@theory-10.26.1-p4
  z: local-height@theory-10.26.1-p4
  β: local-extinction-coefficient@theory-10.26.1-p4
  K: local-detector-response@theory-10.26.1-p5
  δ: local-small-error@theory-10.26.1-p10
  c: local-drift-coefficient@theory-10.26.1-p18
  H: local-horizontal-irradiance@theory-10.26.1-p22
  θ: local-solar-zenith-angle@theory-10.26.1-p2
  S: local-hidden-sky-irradiance@theory-10.26.1-p24
  ψ: local-tilt-angle@theory-10.26.1-p25
  α: local-angstrom-exponent@theory-10.26.1-p29
  λ: local-wavelength@theory-10.26.1-p29
  r: radius@theory-10.26.2-p1
  C: local-extinction-cross-section@theory-10.26.2-p1
  n: local-column-number-per-log-radius@theory-10.26.2-p1
  Θ: local-scattering-angle@theory-10.26.2-p7
  φ: local-azimuth-from-sun@theory-10.26.2-p7
  L: local-sky-radiance@theory-10.26.2-p8
  ω: local-single-scattering-albedo@theory-10.26.2-p36
  p: local-phase-function@theory-10.26.2-p36
  t: local-optical-depth-above@theory-10.26.2-p9
  π: local-circle-constant@theory-10.26.2-p10
  f: local-diffracted-fraction@theory-10.26.2-p27
  x: local-diffraction-coordinate@theory-10.26.2-p27
  J: local-bessel-function@theory-10.26.2-p27
description: Turn a sun photometer voltage into aerosol optical depth, then use the brightness of the sky near the Sun to narrow down which particles could be overhead.
---

# 10.26 Sun photometers and sky radiance

<a id="theory-10.26"></a>
<a id="theory-10.26-fig1"></a>
![Schematic, not to scale. Panel A, on the left, shows a column of air with many small particles. Panel B, on the right, has fewer, larger ones. A tube pointed at the Sun reads an optical depth of 0.20 under both. The glow around the Sun is wide and faint in A and tight and bright in B. The difference in glow is exaggerated.](../../images/sun-photometers/toc.svg)

<a id="theory-10.26-p1"></a>
Point a narrow tube at the Sun and read how much green light gets through. Optical depth measures how strongly something dims the beam. With the Sun 60° from overhead, take out the share of air molecules and gases. In our worked case the particles have an optical depth of 0.200, measured straight up. Which particles are they? The picture sketches two calculated columns, meaning all the particles above a patch of ground, with the difference in glow exaggerated. Column B has fewer than half the particles of column A and 1.65 times their volume. The direct beam cannot tell them apart, but the sky can. At 870 nm the sky over column B is about half again as bright 3° from the Sun and a quarter darker at 10°. Suppose every candidate is made of two size groups of spheres, one small and one large, with a known refractive index and light that scatters only once. With optical depth alone, the largest volume that fits is at least eight times the smallest. With the sky added, it is about 1.3 times. What more must we assume under a real sky?

## Knowledge graph

<a id="theory-10.26-fig2"></a>
<img src="../../images/sun-photometers/graph.svg" width="440" alt="A question in the centre asks which columns of particles still fit. From above, a direct-sun voltage and the difference of two shadowband readings each give an optical depth at every wavelength. That step needs no particle model. It needs a calibration constant from a line extended to zero air mass, subtraction of air and gases, and a cloud screen. A red cross marks the wrong constant from a morning that drifted. The error it causes shrinks as one over the air mass. Missed cirrus adds false coarse optical depth, though less than its true amount. All the candidate columns are made of two lognormal modes of spheres with refractive index 1.45 + 0.005i. Optical depth alone allows many of them, with volumes from 0.033 to 0.277 µm³ µm⁻², so the largest is at least eight times the smallest. From below, a sky scan across many angles rules most of them out. Sky brightness within 5% leaves 0.071 to 0.095 µm³ µm⁻², about 1.3 times, if light scatters once. The scan is also inverted, together with optical depth, to give size and absorption. That needs a model of particle shape, ground, layer height and repeated scattering, plus enough haze and wide enough angles. A dashed arrow shows that these assumptions shift the set of columns that fit. The size curves are sketches. The two volume bars are to scale." />

<a id="theory-10.26-p2"></a>
Start in the middle, with the columns that remain possible. The two bars show the particle volume above each square micrometre of ground, before and after the sky scan. Think of it as the thickness of the film you would get by spreading the particles flat.

<a id="theory-10.26-p3"></a>
Two routes lead in, from above in Section 10.26.1 and from below in Section 10.26.2. Optical depth needs no model of the particles. It takes a calibration constant from a line run back to zero air mass, subtraction of air and gases, and a cloud screen, from a tracker or a shadowband. The sky scan rules out many more columns. Inverting it for size and absorption needs assumptions about particle shape, the ground, layer height and repeated scattering, and changing them moves the set that fits. What does the voltage tell us?

<a id="theory-10.26.1"></a>
## 10.26.1 Direct sun and shadowband measurements

<a id="theory-10.26.1-p1"></a>
A sun photometer follows the Sun and passes its light through a narrow filter to a detector. The Cimel instrument accepts light from a cone 1.2° across [[1]](#gregory "Gregory (2011) · pp. 12–13 · Field of view of the Cimel sun photometer."), and its 500 nm channel is about 10 nm wide [[2]](#giles "Giles et al. (2019) · p. 172, Table 1 · Channel bandwidths and the gases subtracted at each."). The voltage $V$ is proportional to the direct-beam power that arrives in that band, and the instrument records it as digital counts. Call the reading above the atmosphere, at the mean Earth–Sun distance, the calibration constant $V_0$.

<a id="theory-10.26.1-p2"></a>
The beam fades exponentially with [optical depth](../optics/population-extinction.md#theory-8.3.3-p1). Section 8.3 measured it along the path. Here $\tau$ is the total straight up through the whole atmosphere. The beam comes in at a slant, with the Sun at an angle $\theta_0$ from overhead, and crosses more air. The air mass $m$, a refractive index in Section 8.1, is here the ratio of the slant optical depth to $\tau$. For flat layers, $m=1/\cos\theta_0$, the $1/\mu_0$ of the [slanted beam in Section 8.5](../optics/radiative-transfer.md#theory-8.5.1-eq1). At 60° that is 2. Let $d$ be the mean Earth–Sun distance divided by today’s distance, so $d^2$ corrects for a nearer or farther Sun. The voltage is then [[2]](#giles "Giles et al. (2019) · p. 171, Eq. 1 · Voltage, calibration constant, Earth–Sun distance and air mass.")

<a id="theory-10.26.1-eq1"></a>
[Equation 10.26.1.1](#theory-10.26.1-eq1)

$$
V=V_0\,d^2e^{-m\tau}.
$$

<a id="theory-10.26.1-p3"></a>
Take the logarithm and solve for $\tau$. This is the loss from everything in the path, so subtract the molecules and the absorbing gases to leave the aerosol optical depth, or AOD, written $\tau_{\mathrm{aer}}$ [[2]](#giles "Giles et al. (2019) · p. 171, Eq. 3 · Aerosol optical depth left after molecular and gas terms are subtracted."),

<a id="theory-10.26.1-eq2"></a>
[Equation 10.26.1.2](#theory-10.26.1-eq2)

$$
\tau_{\mathrm{aer}}=\frac{1}{m}\ln\!\left(\frac{V_0d^2}{V}\right)-\tau_{\mathrm{Ray}}-\tau_{\mathrm{gas}} .
$$

<details class="theory-proof">
<summary>Show full derivation · From a thin slice of air to a voltage</summary>

<a id="theory-10.26.1-p4"></a>
Let $E$ be the irradiance of the beam on a surface that faces it, in W m⁻². Over a short step $ds$ along the path, the beam loses a share $\beta_{\mathrm{ext}}\,ds$, where $\beta_{\mathrm{ext}}$ is the extinction coefficient in m⁻¹ [[3]](#sp "Seinfeld & Pandis (2016) · pp. 641–643, Eqs. 15.25–15.26 · Loss of a beam in a thin slice and its exponential solution."). We leave out light scattered back into the beam and treat the band as one wavelength. Write $E_{\mathrm{top}}$ for the beam above the atmosphere and $z$ for height.

<a id="theory-10.26.1-eq3" tabindex="-1"></a>
[Equation 10.26.1.3](#theory-10.26.1-eq3) · Loss along a slanted path

$$
\begin{aligned}
dE&=-\beta_{\mathrm{ext}}E\,ds,\\
E&=E_{\mathrm{top}}\exp\!\left(-\int\beta_{\mathrm{ext}}\,ds\right),\\
\tau&=\int\beta_{\mathrm{ext}}\,dz,\qquad m=\frac{\int\beta_{\mathrm{ext}}\,ds}{\int\beta_{\mathrm{ext}}\,dz} .
\end{aligned}
$$

<a id="theory-10.26.1-p5"></a>
The last line turns the exponent into $-m\tau$. In flat layers without refraction, $ds=dz/\cos\theta_0$ at every height. The cosine comes out of the integral and $m=1/\cos\theta_0$, wherever the particles are. On a round Earth $m$ depends a little on height, so each gas has its own. [Equation 10.26.1.2](#theory-10.26.1-eq2) uses one $m$ for all of them, which is exact for flat layers and an approximation at a low Sun. There, subtract each gas’s own product of air mass and optical depth from the logarithm, then divide by the air mass of the aerosol. Now let the detector give $V=KE$, with a fixed response $K$ and its dark signal removed. If $E_0$ is the irradiance at the mean distance, the inverse-square law gives $E_{\mathrm{top}}=d^2E_0$.

<a id="theory-10.26.1-eq4" tabindex="-1"></a>
[Equation 10.26.1.4](#theory-10.26.1-eq4) · The detector constant

$$
V=KE_0\,d^2e^{-m\tau}=V_0\,d^2e^{-m\tau},\qquad V_0=KE_0 .
$$

<a id="theory-10.26.1-p6"></a>
With no atmosphere, $\tau=0$ and $V=V_0d^2$, as it should. If a processed reading exceeds $V_0d^2$, the formula returns a negative optical depth. Suspect the calibration. For small errors, marked $\delta$, differentiate $m\tau=\ln V_0+2\ln d-\ln V$. A reading that is too high makes $\tau$ too low by $\delta V/(mV)$, and an error in air mass adds $-\tau\,\delta m/m$.

</details>

### From 4926 counts to 0.200

<a id="theory-10.26.1-p7"></a>
Our synthetic reading uses $V_0=10{,}000$ counts, $V=4926$, $m=2$ and $d=1$. The logarithm of 10,000/4926 is 0.708. Half of that is the total, 0.354. Now subtract what is not aerosol.

| Optical depth at 500 nm | Value | Where it comes from |
| --- | ---: | --- |
| Total | 0.3540 | Voltage, $V_0$ and $m$ |
| Air molecules | −0.1436 | Surface pressure |
| Ozone, 300 DU | −0.0100 | Assumed amount |
| Nitrogen dioxide, $2\times10^{15}$ cm⁻² | −0.0004 | Assumed amount |
| **Aerosol** | **0.2000** | What is left |

<a id="theory-10.26.1-p31"></a>
Air molecules cause Rayleigh scattering, in proportion to surface pressure. At 1013.25 hPa we use $0.008569\,\lambda^{-4}(1+0.0113\,\lambda^{-2}+0.00013\,\lambda^{-4})$, with the wavelength $\lambda$ in µm [[4]](#bodhaine "Bodhaine et al. (1999) · p. 1856, Eq. 15 · Hansen and Travis’s formula for Rayleigh optical depth at standard pressure."). Each gas term is the number of molecules above a square centimetre times an absorption cross section averaged over the band. One Dobson unit (DU) is $2.69\times10^{16}$ molecules cm⁻². The averages are $1.245\times10^{-21}$ cm² for ozone, from laboratory spectra at 221 K [[5]](#burrows99 "Burrows et al. (1999) · digitized 221 K data file · Ozone cross sections, averaged here over 10 nm."), and $2.187\times10^{-19}$ cm² for nitrogen dioxide, at 293 K [[6]](#burrows98 "Burrows et al. (1998) · digitized 293 K data file · Nitrogen dioxide cross sections, averaged here over 10 nm."). We chose both gas amounts for the example.

<a id="theory-10.26.1-p8"></a>
The program below repeats the budget. Particula calculates the molecular term, and the gas terms have one more digit than the table.

```python
import numpy as np
from particula.optics import molecular_column

wavelength = 500e-9  # m
calibration_constant = 10_000.0  # counts, at 1 AU
measured_voltage = 4926.0  # counts, synthetic
relative_air_mass = 1 / np.cos(np.radians(60))
earth_sun_ratio = 1.0  # mean distance / today's distance
surface_pressure = 101_325.0  # Pa
ozone_optical_depth = 0.01003  # vertical, 300 DU
nitrogen_dioxide_optical_depth = 0.00044  # vertical, 2e15 cm⁻²

voltage_above_air = calibration_constant * earth_sun_ratio**2
total_optical_depth = (
    np.log(voltage_above_air / measured_voltage) / relative_air_mass
)
# One layer from space to the ground. Only its pressure difference matters.
air_column = molecular_column(
    [wavelength], [120e3, 0.0], [0.0, surface_pressure], [[0.0]]
)
rayleigh_optical_depth = air_column.optical_depth[0, 0]
aerosol_optical_depth = (
    total_optical_depth
    - rayleigh_optical_depth
    - ozone_optical_depth
    - nitrogen_dioxide_optical_depth
)
calibration_error = 0.01 / relative_air_mass  # 1% error in V0

print(f"total optical depth     {total_optical_depth:.4f}")
print(f"Rayleigh optical depth  {rayleigh_optical_depth:.4f}")
print(
    f"aerosol optical depth   {aerosol_optical_depth:.4f}"
    f" ± {calibration_error:.4f} from calibration"
)
```

```text
total optical depth     0.3540
Rayleigh optical depth  0.1436
aerosol optical depth   0.2000 ± 0.0050 from calibration
```

### A calibration error shrinks as the path grows

<a id="theory-10.26.1-p9"></a>
The ±0.005 comes from calibration. Suppose $V_0$ is 1% too high. Every reading then looks 1% too dim, and $m\tau$ comes out 0.01 too large. Divide by the air mass and the error in optical depth is 0.010 at $m=1$, 0.005 at $m=2$ and 0.002 at $m=5$. In the voltage equation, calibration dominates the other errors [[2]](#giles "Giles et al. (2019) · p. 171, Eq. 2 · Calibration dominates the error, which is largest at an air mass of 1."). To first order,

<a id="theory-10.26.1-eq5"></a>
[Equation 10.26.1.5](#theory-10.26.1-eq5)

$$
\delta\tau\approx\frac{1}{m}\,\frac{\delta V_0}{V_0} .
$$

<a id="theory-10.26.1-p10"></a>
Here $\delta$ marks a small error. The calibration error does not depend on how hazy it is, so it hurts most on clean days with a high Sun. For field instruments in AERONET, a worldwide network, the estimated uncertainty is 0.01–0.02, with the larger value only at 340 and 380 nm. For reference instruments it is 0.0025–0.0055 [[2]](#giles "Giles et al. (2019) · p. 173 · Uncertainty of field instruments and the effect of reference calibration.").

<a id="theory-10.26.1-p11"></a>
The air mass is safer here. AERONET uses Kasten and Young’s formula, which allows for a curved, refracting atmosphere [[2]](#giles "Giles et al. (2019) · pp. 171–172 · Air-mass formulas used by AERONET."). It gives 1.9943 at 60° instead of 2, and the AOD becomes 0.2010 instead of 0.2000. At 75° the flat-layer value is 1.3% too high. That costs 0.0047 in optical depth, the same as a 1.8% error in $V_0$. That leaves $V_0$ as the main worry in the voltage equation.

### Where does the calibration constant come from?

<a id="theory-10.26.1-p12"></a>
You cannot carry the instrument above the atmosphere, but you can extrapolate. As the Sun climbs on a clear morning, the air mass falls. Take the logarithm of [Equation 10.26.1.1](#theory-10.26.1-eq1),

<a id="theory-10.26.1-eq6"></a>
[Equation 10.26.1.6](#theory-10.26.1-eq6)

$$
\ln V=\ln\!\left(V_0d^2\right)-m\tau .
$$

<a id="theory-10.26.1-p13"></a>
If $\tau$ stays constant, $\ln V$ against $m$ is a straight line of slope $-\tau$ that reaches $\ln(V_0d^2)$ at zero air mass. This is a Langley plot [[7]](#wh "Wallace & Hobbs (2006) · p. 132, Box 4.1 and Fig. 4.24 · Extrapolation to zero air mass relies on a stable atmospheric column."). If the aerosol column changes as the Sun climbs, the slope also reflects that change. We made one for a synthetic high site at 680 hPa with an AOD of 0.02 and no absorbing gas, so $\tau=0.1164$. Forty-one readings, evenly spaced in air mass from 6 to 2, return $V_0=10{,}000$ exactly. Now let the haze thicken by just 0.01 while the Sun climbs.

<a id="theory-10.26.1-fig1"></a>
![Langley plot of voltage on a logarithmic scale against air mass from 2 to 6 at 500 nm, extrapolated to an air mass of zero, with an enlarged view of the intercepts. The stable morning meets the axis at the true calibration constant. A morning in which optical depth rises by 0.01 gives an intercept about 2.9% too low. One in which it falls by 0.01 gives an intercept about 3.0% too high. All three sets of points look straight.](../../images/sun-photometers/langley.svg)

<a id="theory-10.26.1-p14"></a>
**Figure 10.26.1.1.** Compare the lines where they reach zero air mass. The voltage axis is logarithmic. If optical depth rises by 0.01 as the Sun climbs and air mass falls from 6 to 2, the inferred $V_0$ is 2.9% too low. If it falls by 0.01, $V_0$ is 3.0% too high. The voltages are calculated for a clean high site, and every fourth reading is marked. The drift is steady in time for an equatorial equinox Sun.

<a id="theory-10.26.1-p15"></a>
Use the low constant later at $m=2$ and every optical depth is about 0.015 too low. The plot gives no warning, because the points typically stray from the line by only about 0.01%. A drift in step with $1/m$ gives about the same error with no scatter at all. The points lie on a perfectly straight line to the wrong intercept. A straight Langley plot does not prove that the air was stable.

<details class="theory-proof">
<summary>Show full derivation · A perfect line with the wrong intercept</summary>

<a id="theory-10.26.1-p18"></a>
Let the optical depth drift as $\tau(m)=\tau_{\mathrm{far}}+c/m$, where $c$ sets the size of the drift and $\tau_{\mathrm{far}}$ is the value approached at large air mass. Take $d=1$ and put this into [Equation 10.26.1.6](#theory-10.26.1-eq6).

<a id="theory-10.26.1-eq7" tabindex="-1"></a>
[Equation 10.26.1.7](#theory-10.26.1-eq7) · Drift that hides in the intercept

$$
\begin{aligned}
m\tau&=m\tau_{\mathrm{far}}+c,\\
\ln V&=\left(\ln V_0-c\right)-m\tau_{\mathrm{far}} .
\end{aligned}
$$

<a id="theory-10.26.1-p19"></a>
The result is exactly linear in $m$. The fit returns $V_0e^{-c}$. For a rise of 0.01 between $m=6$ and $m=2$, $c\,(1/2-1/6)=0.01$ and $c=0.03$. Since $e^{-0.03}=0.970$, the constant is 2.96% low. By [Equation 10.26.1.5](#theory-10.26.1-eq5) the later error at $m=2$ is $-0.03/2=-0.015$. Reverse the drift and $V_0$ is 3.05% high.

<a id="theory-10.26.1-p20"></a>
Why is a steady drift in time so similar? In flat layers $1/m$ is the sine of the Sun’s height above the horizon. On an equatorial equinox the Sun climbs 15° an hour and goes from $m=6$ to $m=2$ in about 82 minutes. At these low angles the sine is nearly proportional to the angle, so it is nearly proportional to time.

</details>

<a id="theory-10.26.1-p16"></a>
Harrison and Michalsky keep air masses from 2 to 6, reject cloud passages and outliers, and accept a morning if enough points remain and the residual standard deviation in $\ln V$ is no more than 0.006 [[8]](#hm "Harrison & Michalsky (1994) · authors’ final draft, section An Objective Langley Regression Algorithm · Air-mass range, filters and acceptance limits."). Our drifting mornings, with residuals of about 0.00014, would pass. The authors warn that a single fit is not a suitable calibration except under remarkably good conditions, such as at Mauna Loa [[8]](#hm "Harrison & Michalsky (1994) · authors’ final draft, section Using E0 for In-Situ Calibration · Single fits and the exception of Mauna Loa.").

<a id="theory-10.26.1-p17"></a>
According to a 2011 handbook, reference Cimels are calibrated by Langley plots at Mauna Loa every two to three months, which fixes $V_0$ to 0.2–0.5% [[1]](#gregory "Gregory (2011) · p. 5 · Langley calibration of reference instruments at Mauna Loa and its uncertainty.").

### The gases are assumed

<a id="theory-10.26.1-p21"></a>
The aerosol part still depends on ozone and nitrogen dioxide, which our instrument did not measure. AERONET takes both from monthly satellite climatologies, 1978–2004 for ozone and 2004–2013 for nitrogen dioxide, and warns that nitrogen dioxide near the ground varies strongly in space and through the day [[2]](#giles "Giles et al. (2019) · pp. 171 and 173 · Ozone and nitrogen dioxide climatologies and their limits."). Suppose we assume $2\times10^{15}$ molecules cm⁻² over a polluted site that really has $2\times10^{16}$. AOD then reads too high by 0.0102 at 380 nm (0.0106 if the cross section is averaged over the channel’s own 2 nm and not our 4 nm), 0.0087 at 440 nm and 0.0039 at 500 nm. At $m=2$ the two larger errors are about twice what a 1% calibration error costs. A longer path does not reduce them, and no Langley plot will find them.

### Find the direct beam with a shadow

<a id="theory-10.26.1-p22"></a>
A shadowband radiometer needs no tracker. Its detector faces straight up and records the irradiance $H$ from the whole sky on a horizontal surface. A motorized band gives four readings, one with the band out of the way, one with the Sun blocked, and one with the band to each side of the Sun [[9]](#hodges "Hodges & Michalsky (2016) · pp. 10–11, §10.2 · Four readings, side-band correction and direct horizontal irradiance."). The band also hides a strip of sky, and the side readings correct for it. Average them, subtract the blocked reading, and the direct beam on the horizontal is left. After a laboratory correction for the detector’s imperfect cosine response, divide by $\cos\theta_0$ to get the beam on a surface facing the Sun,

<a id="theory-10.26.1-eq8"></a>
[Equation 10.26.1.8](#theory-10.26.1-eq8)

$$
E=\frac{\overline{H}_{\mathrm{side}}-H_{\mathrm{blocked}}}{\cos\theta_0} .
$$

<a id="theory-10.26.1-p23"></a>
The division has a cost. Tilt the detector 0.5° toward the Sun and the beam reads 1.5% high at 60° and 3.3% high at 75°. The optical depth comes out 0.0075 and 0.0083 too low. An eastward tilt changes the sign of the error at noon and looks like a daily cycle in the haze.

<details class="theory-proof">
<summary>Show full derivation · Side readings, shadow and tilt</summary>

<a id="theory-10.26.1-p24"></a>
Let the unblocked reading be $H_{\mathrm{total}}=E\cos\theta_0+H_{\mathrm{sky}}$. With the Sun blocked, the band also hides a strip of sky that would have supplied $S$. At the sides it hides strips that supply $S_{\mathrm{side}}$ on average. Estimate the diffuse light as the blocked reading plus the light lost at the sides, $H_{\mathrm{blocked}}+(H_{\mathrm{total}}-\overline{H}_{\mathrm{side}})$, and subtract it from the total.

<a id="theory-10.26.1-eq9" tabindex="-1"></a>
[Equation 10.26.1.9](#theory-10.26.1-eq9) · The unblocked reading cancels

$$
\begin{aligned}
H_{\mathrm{blocked}}&=H_{\mathrm{sky}}-S,\\
\overline{H}_{\mathrm{side}}&=H_{\mathrm{total}}-S_{\mathrm{side}},\\
H_{\mathrm{total}}-\left[H_{\mathrm{blocked}}+\left(H_{\mathrm{total}}-\overline{H}_{\mathrm{side}}\right)\right]&=\overline{H}_{\mathrm{side}}-H_{\mathrm{blocked}}\\
&=E\cos\theta_0+\left(S-S_{\mathrm{side}}\right) .
\end{aligned}
$$

<a id="theory-10.26.1-p25"></a>
If the strips are equally bright, the last bracket vanishes and dividing by $\cos\theta_0$ gives [Equation 10.26.1.8](#theory-10.26.1-eq8). The handbook prints the subtraction and the cosine correction. We add this last division from geometry. The sky is brighter close to the Sun, so $S$ is a little larger than $S_{\mathrm{side}}$, and the beam reads slightly high. Now tilt the detector toward the Sun by a small angle $\psi$, in radians. The beam meets it at $\theta_0-\psi$, but we still divide by $\cos\theta_0$. Use $m=1/\cos\theta_0$ to turn the error into optical depth.

<a id="theory-10.26.1-eq10" tabindex="-1"></a>
[Equation 10.26.1.10](#theory-10.26.1-eq10) · A levelling error

$$
\begin{aligned}
\frac{\delta E}{E}&=\frac{\cos(\theta_0-\psi)}{\cos\theta_0}-1\approx\psi\tan\theta_0,\\
\delta\tau&\approx-\frac{1}{m}\,\frac{\delta E}{E}\approx-\psi\sin\theta_0 .
\end{aligned}
$$

<a id="theory-10.26.1-p26"></a>
For 0.5°, $\psi=0.0087$, and the exact ratios give the values above. The error in optical depth can never be much more than $\psi$ itself, because the long path at a low Sun offsets the growing error in $E$.

</details>

<a id="theory-10.26.1-p27"></a>
At a site in Oklahoma, daily mean AODs at 500 nm from two shadowband radiometers and a Cimel differed by less than 0.01 on average over 1999–2001 [[10]](#michalsky "Michalsky et al. (2010) · pp. 8 and 11, Fig. 7 · Daily mean optical depths from two shadowband radiometers and a Cimel."). We have not examined a comparison at 500 nm matched in time.

### One exponent for the colour of the loss

<a id="theory-10.26.1-p28"></a>
Repeat the calculation in every channel to get a spectrum. For column A, the calculated AOD falls from 0.240 at 440 nm to 0.089 at 870 nm.

<a id="theory-10.26.1-p29"></a>
The Ångström exponent $\alpha$ is the slope of that fall on logarithmic axes. In Sections 8.1 and 8.4 that letter was an absorption coefficient and a cone angle. For wavelength $\lambda$ and two channels 1 and 2,

<a id="theory-10.26.1-eq11"></a>
[Equation 10.26.1.11](#theory-10.26.1-eq11)

$$
\alpha=-\frac{d\ln\tau_{\mathrm{aer}}}{d\ln\lambda}\approx-\frac{\ln(\tau_1/\tau_2)}{\ln(\lambda_1/\lambda_2)} .
$$

<a id="theory-10.26.1-p30"></a>
Here $\tau_1$ and $\tau_2$ are the AODs in the two channels. Between 440 and 870 nm, column A gives 1.448 and column B gives 1.468. By this measure B, with more of its volume in large particles, looks very slightly finer. For independent errors $\delta\tau_1$ and $\delta\tau_2$, the uncertainty is

<a id="theory-10.26.1-eq12"></a>
[Equation 10.26.1.12](#theory-10.26.1-eq12)

$$
\delta\alpha=\frac{1}{\left|\ln(\lambda_2/\lambda_1)\right|}\sqrt{\left(\frac{\delta\tau_1}{\tau_1}\right)^2+\left(\frac{\delta\tau_2}{\tau_2}\right)^2} .
$$

<a id="theory-10.26.1-p32"></a>
With 0.01 in each channel, the field value at $m=1$, this gives ±0.175 for A and ±0.176 for B. Halve the errors, as at $m=2$, and ±0.09 still far exceeds the difference of 0.02. A large $\alpha$ says that small particles supply most of the extinction. It does not give their size, their number or the volume hidden in the coarse ones. You can also use it to [convert AOD between wavelengths](../../guide/data-sources/aeronet.md#match-the-wavelength-and-time). Would the whole spectrum do better than one slope?

<a id="theory-10.26.2"></a>
## 10.26.2 Sky scans, angular inversion and screening

### Seven wavelengths, two different columns

<a id="theory-10.26.2-p1"></a>
Column A is the one that would give the 4926 counts of our worked case. Sizes here are radii, not the diameters of Sections 8.1–8.4. Each column holds spheres in two lognormal modes, with refractive index 1.45 + 0.005i at every wavelength. For radius $r$, let $C_{\mathrm{ext}}(r,\lambda)$ be the extinction cross section of one sphere, in m², and let $n(\ln r)$ be the number of particles above each square metre per unit of $\ln r$. Add up their cross sections,

<a id="theory-10.26.2-eq1"></a>
[Equation 10.26.2.1](#theory-10.26.2-eq1)

$$
\tau_{\mathrm{aer}}(\lambda)=\int C_{\mathrm{ext}}(r,\lambda)\,n(\ln r)\,d\ln r .
$$

<a id="theory-10.26.2-p2"></a>
Different mixtures of sizes can give the same sum. The [weight on each size changes with wavelength](../optics/population-extinction.md#theory-8.3.5-p10), so more channels rule out more mixtures, but neighbouring channels weigh the sizes in much the same way. We searched for another column with the same seven sums as A.

<a id="theory-10.26.2-p31"></a>
Each lognormal mode is a bell curve when plotted against $\ln r$. The fine mode holds the small particles and the coarse mode the large ones. About two thirds of the particles in a mode lie within one geometric standard deviation, a factor, of its median radius. The imaginary part of the refractive index, 0.005, makes the particles absorb.

| Property | Column A | Column B |
| --- | ---: | ---: |
| Fine median radius (µm), geometric standard deviation | 0.08, 1.6 | 0.12, 1.4 |
| Coarse median radius (µm), geometric standard deviation | 0.8, 1.9 | 1.2, 2.0 |
| Fine particles (m⁻²) | $4.677\times10^{12}$ | $1.953\times10^{12}$ |
| Coarse particles (m⁻²) | $3.821\times10^{9}$ | $1.715\times10^{9}$ |
| Total surface (µm² µm⁻²) | 0.655 | 0.524 |
| Total volume (µm³ µm⁻²) | 0.0794 | 0.1314 |
| Effective radius (µm) | 0.364 | 0.752 |

<a id="theory-10.26.2-p3"></a>
Median radii refer to number. B has 0.42 times the particles of A, 0.80 times the surface and 1.65 times the volume. Its [effective radius](../optics/population-extinction.md#theory-8.3.5-eq1), three times the total volume divided by the total surface, is 2.07 times as large. Yet the AODs differ by at most 0.0021.

| Wavelength (nm) | 340 | 380 | 440 | 500 | 675 | 870 | 1020 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AOD, column A | 0.3290 | 0.2897 | 0.2397 | 0.2000 | 0.1273 | 0.0893 | 0.0746 |
| AOD, column B | 0.3269 | 0.2902 | 0.2413 | 0.2013 | 0.1271 | 0.0887 | 0.0741 |

<a id="theory-10.26.2-p4"></a>
Tests of the AERONET inversion take the calibration error in AOD as $0.01/m$ [[11]](#sinyuk "Sinyuk et al. (2020) · p. 3392 · Optical depth perturbed by 0.01 divided by air mass."), or 0.005 at $m=2$. Both columns fit the data within its error.

<a id="theory-10.26.2-p5"></a>
B is one example from a large family. We tried 1.25 million columns, each made of two lognormal modes of spheres with the same refractive index, and fitted the two particle numbers to the AODs. The fine median radius ran from 0.03 to 0.22 µm with a geometric standard deviation of 1.25–2.20, and the coarse one from 0.3 to 1.5 µm with 1.4–2.2. Columns that stay within 0.005 of A at every channel have volumes from 0.033 to 0.277 µm³ µm⁻². That is at least eightfold, because some of the fits sit on the edges of the search. Optical depth does constrain fine size. In A and B the radius that splits the fine-mode volume in half is almost the same, 0.155 and 0.169 µm. Compare the [different size distributions that fit the same pair of readings](../climate/inverse-problems.md#theory-9.7.1-p3) in a simpler instrument.

<a id="theory-10.26.2-p6"></a>
To recalculate column A, run the program below. For column B, swap in its six values from the table. Given particles per square metre of ground instead of per cubic metre, Particula’s population sum returns vertical optical depth. The argument `mode` takes the median radius.

```python
import numpy as np
from particula.optics import (
    get_cross_sections,
    get_mie_efficiencies,
    get_population_optics,
    get_population_weights,
)
from particula.particles import get_lognormal_pdf_distribution

wavelength = np.array([340, 380, 440, 500, 675, 870, 1020]) * 1e-9  # m
refractive_index = 1.45 + 0.005j
radius = np.geomspace(0.004e-6, 90e-6, 1000)  # m
column_number = np.array([4.6772e12, 3.8211e09])  # particles per m² of ground

number_per_radius = get_lognormal_pdf_distribution(
    radius,
    mode=np.array([0.08e-6, 0.8e-6]),  # median radius, m
    geometric_standard_deviation=np.array([1.6, 1.9]),
    number_of_particles=column_number,
)
column_weights = get_population_weights(
    number_per_radius, "continuous_pdf", radius_grid=radius
)  # particles per m² at each radius
efficiencies = get_mie_efficiencies(
    radius, wavelength[:, np.newaxis], refractive_index
)
# Weights per m² of ground turn the summed areas into optical depth.
column = get_population_optics(
    get_cross_sections(efficiencies, radius),
    efficiencies.asymmetry,
    column_weights,
)
aerosol_optical_depth = column.extinction
angstrom_exponent = -np.log(
    aerosol_optical_depth[2] / aerosol_optical_depth[5]
) / np.log(wavelength[2] / wavelength[5])

for channel, optical_depth in zip(
    wavelength, aerosol_optical_depth, strict=True
):
    print(f"{channel * 1e9:4.0f} nm  {optical_depth:.3f}")
print(f"Ångström exponent, 440–870 nm: {angstrom_exponent:.2f}")
```

```text
 340 nm  0.329
 380 nm  0.290
 440 nm  0.240
 500 nm  0.200
 675 nm  0.127
 870 nm  0.089
1020 nm  0.075
Ångström exponent, 440–870 nm: 1.45
```

### What does the sky add?

<a id="theory-10.26.2-p7"></a>
Keep the photometer at the Sun’s height and swing it through the compass directions. It traces a circle called the almucantar. Every view crosses the same air mass as the beam. Only the scattering angle $\Theta$ changes, the turn sunlight must make to reach you. If $\phi$ is the compass angle from the Sun,

<a id="theory-10.26.2-eq2"></a>
[Equation 10.26.2.2](#theory-10.26.2-eq2)

$$
\cos\Theta=\cos^2\theta_0+\sin^2\theta_0\cos\phi .
$$

<a id="theory-10.26.2-p8"></a>
Opposite the Sun the angle reaches its largest value, $2\theta_0$, here 120°. Each thin layer of air sends a little of the beam toward you, and the rest of the path dims it. Add the layers and you have the [radiance](../optics/radiative-transfer.md#theory-8.5.1-p4) $L$, the power arriving per area from each small patch of sky. For light that scatters only once,

<a id="theory-10.26.2-eq3"></a>
[Equation 10.26.2.3](#theory-10.26.2-eq3)

$$
\begin{aligned}
L(\Theta)=E_{\mathrm{top}}\,m\,e^{-m\tau}\bigl[&\omega\,\tau_{\mathrm{aer}}\,p_{\mathrm{aer}}(\Theta)\\
&+\tau_{\mathrm{Ray}}\,p_{\mathrm{Ray}}(\Theta)\bigr] .
\end{aligned}
$$

<a id="theory-10.26.2-p36"></a>
Today’s beam above the atmosphere, $E_{\mathrm{top}}=d^2E_0$, crosses a path of air mass $m$, fades by $e^{-m\tau}$, and the bracket says how much is turned toward you. Here $E_0$ is the beam at the mean Earth–Sun distance and $\tau$ is the total of Section 10.26.1. The phase function $p$ says what share of the scattered light goes into each direction, per steradian, and [adds up to 1 over all directions](../optics/phase-functions.md#theory-8.4.1-eq1). Particles have $p_{\mathrm{aer}}$ and molecules $p_{\mathrm{Ray}}$. The single-scattering albedo $\omega$ is the scattered share of the particles’ extinction. In [Section 8.5](../optics/radiative-transfer.md#theory-8.5.2-p6) it described the whole layer. Section 8.4 wrote $\theta$ for our $\Theta$.

<details class="theory-proof">
<summary>Show full derivation · Single scattering at the Sun’s height</summary>

<a id="theory-10.26.2-p9"></a>
Let $t$ be the vertical optical depth above a thin layer, from 0 at the top to $\tau$ at the ground. The beam reaches the layer with irradiance $E_{\mathrm{top}}e^{-mt}$. The view crosses the layer at the same slant, so its path there has optical depth $m\,dt$. Let $\omega_{\mathrm{mix}}$ be the scattered share of all the extinction in that layer, by particles, molecules and gases together, and $p_{\mathrm{mix}}$ the phase function of the mixture. A share $\omega_{\mathrm{mix}}\,p_{\mathrm{mix}}$ per steradian is scattered toward you, and it still has to cross $m(\tau-t)$.

<a id="theory-10.26.2-eq4" tabindex="-1"></a>
[Equation 10.26.2.4](#theory-10.26.2-eq4) · The height of the layer drops out

$$
\begin{aligned}
L&=\int_0^{\tau}E_{\mathrm{top}}e^{-mt}\,\omega_{\mathrm{mix}}\,p_{\mathrm{mix}}(\Theta)\,e^{-m(\tau-t)}\,m\,dt\\
&=E_{\mathrm{top}}\,m\,e^{-m\tau}\int_0^{\tau}\omega_{\mathrm{mix}}\,p_{\mathrm{mix}}(\Theta)\,dt,\\
\omega_{\mathrm{mix}}\,p_{\mathrm{mix}}\,dt&=\omega\,p_{\mathrm{aer}}\,d\tau_{\mathrm{aer}}+p_{\mathrm{Ray}}\,d\tau_{\mathrm{Ray}} .
\end{aligned}
$$

<a id="theory-10.26.2-p10"></a>
The two exponentials multiply to $e^{-m\tau}$ at every $t$. The last line adds up the light that each layer scatters. Particles scatter a share $\omega$ of what they remove, molecules scatter all of it, and absorbing gases scatter nothing, so they appear only in $\tau$. Take $\omega$ and $p_{\mathrm{aer}}$ to be the same at every height, and the integral is $\omega\tau_{\mathrm{aer}}p_{\mathrm{aer}}+\tau_{\mathrm{Ray}}p_{\mathrm{Ray}}$, which gives [Equation 10.26.2.3](#theory-10.26.2-eq3). If they vary with height, read $\omega p_{\mathrm{aer}}$ as its average over the column, weighted by aerosol optical depth. For the molecules we neglect the small effect of their shape.

<a id="theory-10.26.2-eq5" tabindex="-1"></a>
[Equation 10.26.2.5](#theory-10.26.2-eq5) · Rayleigh pattern

$$
p_{\mathrm{Ray}}(\Theta)=\frac{3}{16\pi}\left(1+\cos^2\Theta\right) .
$$

<a id="theory-10.26.2-p11"></a>
As $\tau$ goes to zero, $L$ becomes proportional to $\tau$. In a very deep column it goes to zero, because single scattering ignores the light that arrives after many turns. For the geometry, take the dot product of two unit vectors, both at $\theta_0$ from overhead and $\phi$ apart. The vertical parts give $\cos^2\theta_0$ and the horizontal parts give $\sin^2\theta_0\cos\phi$. At $\phi=180°$ the result is $\cos2\theta_0$.

</details>

<a id="theory-10.26.2-p32"></a>
Check the opening claim with a calculator. We calculated $\omega p_{\mathrm{aer}}$ from Mie theory, adding the light each sphere sends into the angle over the whole column and dividing by the column’s extinction. At 870 nm and 10°, $\omega p_{\mathrm{aer}}$ is 0.752 sr⁻¹ for column A and 0.566 sr⁻¹ for B, and $\tau_{\mathrm{aer}}$ is 0.0893 and 0.0887. Molecules add $0.0152\times0.1176$ sr⁻¹ to each, and we count no gas absorption here. With $m=2$ and totals of 0.1045 and 0.1039, $L/E_{\mathrm{top}}$ is 0.1119 and 0.0845 sr⁻¹. Their ratio is 0.755. The Sun’s height nearly cancels from it, because both columns have almost the same $me^{-m\tau}$.

<a id="theory-10.26.2-p12"></a>
Dubovik and King write the almucantar radiance in the same form, with a further term for multiple scattering [[12]](#dk "Dubovik & King (2000) · p. 20,675, Eq. 1b · Almucantar radiance with a single-scattering term and a multiple-scattering term."). Large particles send much of their light into a narrow forward cone and make the bright ring around the Sun, the aureole.

<a id="theory-10.26.2-fig1"></a>
![Three panels compare columns A and B. In the first, the volume distribution of B has a much larger coarse peak at a larger radius than A. In the second, their aerosol optical depth spectra from 340 to 1020 nm nearly overlap, and an inset shows their difference inside a band of ±0.005. In the third, the single-scattering ratio of sky radiance, B over A, leaves a 5% band around 1. At 440 nm it dips to 0.845 near 5°. At 870 nm it reaches 1.47 at 3°, falls to 0.749 near 11° and returns to the band near 56°.](../../images/sun-photometers/columns.svg)

<a id="theory-10.26.2-p13"></a>
**Figure 10.26.2.1.** The columns in (a) have different volumes, yet their optical depths in (b) differ by less than the ±0.005 shaded in the inset, at the same seven wavelengths. Panel (c) shows the sky radiance of B divided by that of A, with a ±5% band. Counting only differences above 5%, B is brighter within about 5° of the Sun and darker from about 6° to 56° at 870 nm, and darker from about 3° to 12° at 440 nm. All curves are calculated for synthetic columns of spheres, and (c) includes single scattering only.

<a id="theory-10.26.2-p14"></a>
At 870 nm B is 47% brighter at 3°, because its larger particles throw light closer to the Sun, and 25% darker near 11°. Both stand out against the 5% error that the AERONET inversion assumes in sky radiance [[13]](#inv "AERONET, Inversion Products (Version 3) · p. 2 · Assumed errors of 0.01 in optical depth and 5% in sky radiance."). At 440 nm molecules supply much of the light away from the Sun, and B is darker by more than 5% only from about 3° to 12°, by at most 15.5%. These differences count light scattered once, between 3° and 120°.

### Does the contrast survive more scattering?

<a id="theory-10.26.2-p15"></a>
To count repeated scattering, we ran a Monte Carlo calculation, which follows random light paths. It used three million paths for each value, up to 12 scatterings, an evenly mixed layer and black ground. Standard errors of the ratios are 0.003 or less.

| Wavelength, scattering angle | B/A, single scattering | B/A, all orders | All orders over single, column A |
| --- | ---: | ---: | ---: |
| 440 nm, 5° | 0.845 | 0.868 | 1.17 |
| 440 nm, 10° | 0.925 | 0.943 | 1.27 |
| 440 nm, 60° | 0.978 | 0.985 | 2.00 |
| 440 nm, 120° | 0.980 | 0.980 | 2.42 |
| 870 nm, 4° | 1.200 | 1.209 | 1.02 |
| 870 nm, 10° | 0.755 | 0.765 | 1.06 |
| 870 nm, 60° | 0.958 | 0.944 | 1.21 |
| 870 nm, 120° | 0.965 | 0.948 | 1.37 |

<a id="theory-10.26.2-p16"></a>
Start with the right-hand column of the table. At 440 nm and 60°, half the light has scattered more than once, so the single-scattering formula cannot be used to fit a real sky. Yet near the Sun B is still 13% darker at 440 nm and 5°, 24% darker at 870 nm and 10°, and 21% brighter at 870 nm and 4°. Three rows sit near 0.94–0.95: 440 nm at 10°, 870 nm at 60° and 120°. Reflecting ground would add more light.

<a id="theory-10.26.2-p17"></a>
For this pair, repeated scattering moved the B/A ratios by 0.025 at most at the angles we ran, although it more than doubled some radiances. So we use single scattering to compare model columns, not to fit a measured sky. We have not repeated the family search with all orders.

<a id="theory-10.26.2-p37"></a>
Return to the two-mode columns. Refit the two particle numbers of each shape to keep AOD within 0.005 of A and radiance within 5%, from 3° to 120° at both wavelengths. With optical depth alone the largest volume that fits is at least 8 times the smallest. With the sky added it is about 1.3 times, from 0.071 to 0.095 µm³ µm⁻², or a little more, since the upper end sits on the edge of our search. Particle number runs much wider, from $1.5\times10^{12}$ to $3.6\times10^{13}$ m⁻², a factor of at least 24, because the smallest particles scatter very little light. These limits are one assumed standard error used as a sharp cut, so the range is not a confidence interval.

<a id="theory-10.26.2-p33"></a>
The range belongs to this family of columns. Give column A a third mode of giant particles, with a volume median radius of 20 µm, a geometric standard deviation of 1.3 and only 2.5 million particles above each square metre. No AOD changes by more than 0.005, and the single-scattering sky brightness changes by less than 3% from 3° to 120°. Yet the volume rises from 0.079 to 0.141 µm³ µm⁻².

### What the operational inversion assumes

<a id="theory-10.26.2-p18"></a>
AERONET Version 3 fits optical depth and sky radiance together. It returns the volume distribution at 22 radii from 0.05 to 15 µm, a complex refractive index and the percentage of spherical particles [[13]](#inv "AERONET, Inversion Products (Version 3) · p. 3, §3.1 · Retrieved size distribution, refractive index and percent of spheres."). The nonspherical share is modelled as randomly oriented spheroids, and the index is the same at every size [[13]](#inv "AERONET, Inversion Products (Version 3) · p. 1 · Particle shape model, size-independent index and plane-parallel atmosphere."). Over land, surface reflection comes from the MODIS satellite instruments and the vertical profile from the MERRA-2 reanalysis [[11]](#sinyuk "Sinyuk et al. (2020) · p. 3379 · Surface reflectance and vertical profile inputs in Version 3."). The photometer measures none of these. The profile changes the almucantar little, and only through repeated scattering, so the scan cannot return it.

<a id="theory-10.26.2-p19"></a>
In the fine mode, a higher real refractive index can be offset by a smaller volume [[11]](#sinyuk "Sinyuk et al. (2020) · p. 3401 · Trade-off between the real refractive index and fine-mode volume."). AERONET sets conditions on the haze and the Sun before it reports a product at Level 2.0, its best quality level [[11]](#sinyuk "Sinyuk et al. (2020) · p. 3395, §5.3 · Version 3 Level 2.0 criteria for size parameters and single-scattering albedo."). The table applies them to column A, whose AOD at 440 nm is 0.24.

| Product at Level 2.0, from an almucantar | Needs | Does column A qualify? |
| --- | --- | --- |
| Median radius and width of the volume distribution | AOD at 440 nm above 0.02, Sun more than 50° from overhead | Yes |
| Single-scattering albedo | AOD at 440 nm above 0.4, Sun more than 50° from overhead | No, too little haze |
| Imaginary refractive index | Same as albedo | No, too little haze |

<a id="theory-10.26.2-p34"></a>
Size qualifies, but not exactly. In simulated retrievals of spheres, the volume distribution was off by 15–35% for radii of 0.1–7 µm and by up to 100% outside them [[14]](#dubovik "Dubovik et al. (2000) · p. 9800, Table 4 · Simulated errors of the retrieved volume distribution for the sphere model."). Albedo would be a weak clue here. Its estimated uncertainty at NASA Goddard is 0.037 for an AOD of 0.2 and 0.023 for 0.4 [[11]](#sinyuk "Sinyuk et al. (2020) · p. 3398, Table 14 · Uncertainty of single-scattering albedo against optical depth at Goddard."), and our two columns differ by only 0.014. The Sun must be low because the scan reaches only twice its angle from overhead. Light near the Sun mostly tells size, and the wider angles help to separate the refractive index from size [[14]](#dubovik "Dubovik et al. (2000) · pp. 9791 and 9800 · Aureole sensitivity to size and loss of index information when wide angles are missing.").

### Was it a cloud?

<a id="theory-10.26.2-p20"></a>
A scan through thin cloud hands the same inversion false coarse particles, so the record is screened first. Three readings in a row, called a triplet, should agree. Version 3 rejects a triplet when its AOD spreads too widely at 675, 870 and 1020 nm together. The limit is 0.01 and loosens in thick haze. It also removes jumps faster than 0.01 per minute and requires an Ångström exponent between −1 and 3 [[2]](#giles "Giles et al. (2019) · pp. 179–181, Table 2 · Triplet, smoothness and Ångström exponent screens in Version 3.").

<a id="theory-10.26.2-p21"></a>
An older US ARM procedure dropped everything with an exponent below 0.5 [[1]](#gregory "Gregory (2011) · p. 4, §5.1.1 · Triplet inspection and removal of data with an exponent below 0.5."). Cloud gives low exponents, but so do desert dust and sea salt. Such a cut presumably removes them as well.

<a id="theory-10.26.2-p22"></a>
Thin, even cirrus can pass the triplet test, so Version 3 also looks at the aureole. Ice crystals make the sky brighten steeply toward the Sun, so the curvature of the 1020 nm radiance between 3.2° and 6.0° can give them away [[2]](#giles "Giles et al. (2019) · pp. 179–183, Table 2 and Fig. 4 · Cirrus check from the curvature of aureole radiance.").

<a id="theory-10.26.2-p24"></a>
Missed cirrus adds false coarse aerosol, though less than its true depth. Large crystals bend much of the light so little that it stays inside the field of view, and the detector [counts it as direct beam](../optics/phase-functions.md#theory-8.4.3-eq1). For a crystal that acts like a disk 30 µm in radius, at 500 nm, about half the extinction is diffraction, and 84% of that light stays inside the 1.2° cone. The apparent optical depth is 0.58 of the true value, so cirrus of optical depth 0.05 is booked as 0.029 of aerosol. A sphere of radius 0.8 µm sends 0.3% of the diffracted light into the cone, under 0.2% of the extinction.

<details class="theory-proof">
<summary>Show full derivation · Diffracted light inside the field of view</summary>

<a id="theory-10.26.2-p27"></a>
A disk of radius $r$, much larger than the wavelength, diffracts light into rings. For a small scattering angle $\Theta$, let $x=(2\pi r/\lambda)\sin\Theta$. The power in each ring is proportional to $J_1^2(x)/x$, where $J_0$ and $J_1$ are Bessel functions. Let $f$ be the share of the diffracted light inside $x$, unlike the $f$ of [Equation 8.4.3.1](../optics/phase-functions.md#theory-8.4.3-eq1), which counts all scattered light. Use $J_0'=-J_1$ and $J_1'=J_0-J_1/x$ to integrate.

<a id="theory-10.26.2-eq6" tabindex="-1"></a>
[Equation 10.26.2.6](#theory-10.26.2-eq6) · From diffraction to apparent optical depth

$$
\begin{aligned}
\frac{d}{dx}\left(J_0^2+J_1^2\right)&=-\frac{2J_1^2}{x},\\
f(x)&=2\int_0^x\frac{J_1^2(x')}{x'}\,dx'=1-J_0^2(x)-J_1^2(x),\\
\tau_{\mathrm{apparent}}&\approx\tau_{\mathrm{cirrus}}\left(1-\frac{f}{2}\right) .
\end{aligned}
$$

<a id="theory-10.26.2-p28"></a>
As $x$ grows, $f$ goes to 1, so all the diffracted light is counted. The factor 1/2 is there because diffraction supplies half the extinction of a large particle. For $r=30$ µm, $\lambda=500$ nm and $\Theta=0.6°$, $x=3.95$ and $f=0.838$, which gives $1-0.419=0.581$. Our own Mie calculation for an ice sphere of this size, with refractive index 1.31, puts 0.409 of the extinction in the cone, close to 0.419. For $r=0.8$ µm, $x=0.105$ and $f=0.003$. The disk is only a rough guide at that size, but Mie theory also finds a very small share, 0.0016 of the extinction. Real crystals are neither disks nor spheres, and this estimate allows each ray one scattering.

</details>

<a id="theory-10.26.2-p23"></a>
Level 1.0 may still contain cloud. Level 1.5 has automatic cloud screening and instrument checks. Level 2.0 adds calibration from both before and after the field deployment [[2]](#giles "Giles et al. (2019) · pp. 174 and 178 · Meaning of data quality levels 1.0, 1.5 and 2.0."). Each step removes observations, so a monthly mean can change while the air stays the same.

### Try three changes

<a id="theory-10.26.2-p25"></a>
Start from the 4926 counts of column A. Column B would read 4913 counts, 13 fewer. Its AOD is 0.2013, a step of about a quarter of a 1% calibration error.

<a id="theory-10.26.2-p29"></a>
Next, give column A particles that do not absorb at all. In our calculation its AOD moves by no more than 0.0019 in any channel, while its single-scattering albedo at 440 nm goes from 0.943 to 1. The direct beam cannot tell you whether the haze absorbs.

<a id="theory-10.26.2-p30"></a>
Last, clean the air. A 1% error in $V_0$ exceeds a tenth of the AOD once $m\tau_{\mathrm{aer}}$ falls below 0.1. At $m=2$ that means an AOD below 0.05.

<a id="theory-10.26.2-p35"></a>
So what can you report? With direct-sun data only, report optical depth and the Ångström exponent, and no size distribution. With an almucantar, check the Sun’s angle and the AOD at 440 nm against the table. If they pass, quote the size distribution with its assumptions about shape, index, ground and layer profile.

### The sky narrows the choice, height stays open

<a id="theory-10.26.2-p26"></a>
Can a column observation identify the particle distribution? Not on its own. The direct beam gives a dependable total, 0.200 ± 0.005 from calibration here, and the largest volume that fits is at least 8 times the smallest. In our single-scattering test with two modes of spheres and a known index, the sky brings that down to about 1.3 times. Particle number stays open, and a few giant particles would escape both. A real sky also needs the ground, the layer profile and repeated scattering, and a real inversion must also solve for index and shape. We have not calculated that range. The height of the haze stays open too, because it [drops out of single scattering](#theory-10.26.2-eq4) on the almucantar and matters little to the full signal [[14]](#dubovik "Dubovik et al. (2000) · p. 9800 · Almucantar retrievals nearly insensitive to vertical structure."). Are these particles in the air you breathe or three kilometres up? [Elastic lidar and ceilometers](elastic-lidar.md), in the next section, time the echo of a laser pulse to find out.

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="gregory"></a>
[1] L. Gregory (2011). *Cimel Sunphotometer (CSPHOT) Handbook*. DOE/SC-ARM/TR-056. [doi:10.2172/1020262](https://doi.org/10.2172/1020262). §5.1.1, p. 4. P. 5. Pp. 12–13. Return to [the instrument](#theory-10.26.1-p1), [calibration in practice](#theory-10.26.1-p17) or [the older cut](#theory-10.26.2-p21).

<a id="giles"></a>
[2] D. M. Giles, A. Sinyuk, M. G. Sorokin and coauthors (2019). Advancements in the Aerosol Robotic Network (AERONET) Version 3 database – automated near-real-time quality control algorithm with improved cloud screening for Sun photometer aerosol optical depth (AOD) measurements. *Atmospheric Measurement Techniques* 12, 169–209. [doi:10.5194/amt-12-169-2019](https://doi.org/10.5194/amt-12-169-2019). Eqs. 1–3, p. 171. Table 1, p. 172. Table 2, p. 179. Pp. 171–174, 178 and 180–183. AERONET’s air-mass formula is by Kasten and Young (1989). We took its coefficients from the open pvlib code and did not check that paper. Return to [the instrument](#theory-10.26.1-p1), [the voltage equation](#theory-10.26.1-p2), [the subtraction](#theory-10.26.1-p3), [the calibration error](#theory-10.26.1-p9), [published uncertainties](#theory-10.26.1-p10), [the air mass](#theory-10.26.1-p11), [the assumed gases](#theory-10.26.1-p21), [the triplet](#theory-10.26.2-p20), [the cirrus check](#theory-10.26.2-p22) or [the levels](#theory-10.26.2-p23).

<a id="sp"></a>
[3] J. H. Seinfeld and S. N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd edition. Wiley. Chapter 15, pp. 641–643, Eqs. 15.25–15.26. Return to [the loss in a slice](#theory-10.26.1-p4).

<a id="bodhaine"></a>
[4] B. A. Bodhaine, N. B. Wood, E. G. Dutton and J. R. Slusser (1999). On Rayleigh optical depth calculations. *Journal of Atmospheric and Oceanic Technology* 16, 1854–1861. [doi:10.1175/1520-0426(1999)016&lt;1854:ORODC&gt;2.0.CO;2](https://doi.org/10.1175/1520-0426%281999%29016%3C1854%3AORODC%3E2.0.CO%3B2). P. 1856, Eq. 15. We checked Hansen and Travis’s coefficients here and not in their 1974 paper. The authors’ own fit, Eq. 30, gives 0.1434 at 500 nm. Return to [the 500 nm budget](#theory-10.26.1-p31).

<a id="burrows99"></a>
[5] J. P. Burrows and coauthors (1999). Atmospheric remote-sensing reference data from GOME: Part 2. Temperature-dependent absorption cross sections of O₃ in the 231–794 nm range. *Journal of Quantitative Spectroscopy and Radiative Transfer* 61, 509–517. [doi:10.1016/S0022-4073(98)00037-5](https://doi.org/10.1016/S0022-4073%2898%2900037-5). We used the data file in the [MPI-Mainz spectral atlas](https://uv-vis-spectral-atlas-mainz.org) and did not read the paper. Return to [the 500 nm budget](#theory-10.26.1-p31).

<a id="burrows98"></a>
[6] J. P. Burrows and coauthors (1998). Atmospheric remote-sensing reference data from GOME: Part 1. Temperature-dependent absorption cross-sections of NO₂ in the 231–794 nm range. *Journal of Quantitative Spectroscopy and Radiative Transfer* 60, 1025–1031. [doi:10.1016/S0022-4073(97)00197-0](https://doi.org/10.1016/S0022-4073%2897%2900197-0). We used the data file in the [MPI-Mainz spectral atlas](https://uv-vis-spectral-atlas-mainz.org) and did not read the paper. Return to [the 500 nm budget](#theory-10.26.1-p31).

<a id="wh"></a>
[7] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). P. 132, Box 4.1 and Fig. 4.24. Return to [the Langley plot](#theory-10.26.1-p13).

<a id="hm"></a>
[8] L. Harrison and J. Michalsky (1994). Objective algorithms for the retrieval of optical depths from ground-based measurements. *Applied Optics* 33, 5126–5132. [doi:10.1364/AO.33.005126](https://doi.org/10.1364/AO.33.005126). We read the [authors’ final draft](https://www.gml.noaa.gov/grad/neubrew/docs/publications/Harrison_ApplOpt1994.pdf), so we cite its sections and not the printed pages. Return to [the Langley screen](#theory-10.26.1-p16).

<a id="hodges"></a>
[9] G. B. Hodges and J. J. Michalsky (2016). *Multifilter Rotating Shadowband Radiometer Instrument (MFRSR) Handbook*. DOE/SC-ARM-TR-144. [doi:10.2172/1251387](https://doi.org/10.2172/1251387). Pp. 10–11, §10.2. Return to [the four readings](#theory-10.26.1-p22).

<a id="michalsky"></a>
[10] J. Michalsky, F. Denn, C. Flynn and coauthors (2010). Climatology of aerosol optical depth in north-central Oklahoma: 1992–2008. *Journal of Geophysical Research* 115, D07203. [doi:10.1029/2009JD012197](https://doi.org/10.1029/2009JD012197). Pp. 8 and 11, Fig. 7. Return to [the comparison](#theory-10.26.1-p27).

<a id="sinyuk"></a>
[11] A. Sinyuk, B. N. Holben, T. F. Eck and coauthors (2020). The AERONET Version 3 aerosol retrieval algorithm, associated uncertainties and comparisons to Version 2. *Atmospheric Measurement Techniques* 13, 3375–3411. [doi:10.5194/amt-13-3375-2020](https://doi.org/10.5194/amt-13-3375-2020). Pp. 3379, 3392 and 3401. §5.3, p. 3395. Table 14, p. 3398. Return to [the size of the error](#theory-10.26.2-p4), [the inversion’s assumptions](#theory-10.26.2-p18), [its limits](#theory-10.26.2-p19) or [the size and albedo limits](#theory-10.26.2-p34).

<a id="dk"></a>
[12] O. Dubovik and M. D. King (2000). A flexible inversion algorithm for retrieval of aerosol optical properties from Sun and sky radiance measurements. *Journal of Geophysical Research* 105(D16), 20673–20696. [doi:10.1029/2000JD900282](https://doi.org/10.1029/2000JD900282). P. 20,675, Eq. 1b. Return to [the almucantar radiance](#theory-10.26.2-p12).

<a id="inv"></a>
[13] AERONET. *Inversion Products (Version 3)*. NASA Goddard Space Flight Center. [Document at NASA](https://aeronet.gsfc.nasa.gov/new_web/Documents/Inversion_products_for_V3.pdf). Pp. 1–2. §3.1, p. 3. Return to [the 5% error](#theory-10.26.2-p14) or [the inversion’s assumptions](#theory-10.26.2-p18).

<a id="dubovik"></a>
[14] O. Dubovik, A. Smirnov, B. N. Holben and coauthors (2000). Accuracy assessments of aerosol optical properties retrieved from Aerosol Robotic Network (AERONET) Sun and sky radiance measurements. *Journal of Geophysical Research* 105(D8), 9791–9806. [doi:10.1029/2000JD900040](https://doi.org/10.1029/2000JD900040). Pp. 9791 and 9800, Table 4. Return to [the size and albedo limits](#theory-10.26.2-p34) or [the missing height](#theory-10.26.2-p26).
