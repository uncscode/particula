---
theorySection: true
theorySymbols:
  r: local-range@theory-10.28.1-p5
  P: local-counts-per-bin@theory-10.28.1-p5
  C: local-calibration-constant@theory-10.28.1-p5
  O: local-overlap@theory-10.28.1-p5
  β: local-backscatter-coefficient@theory-10.28.1-p5
  σ: local-extinction-coefficient@theory-10.28.1-p5
  T: local-one-way-transmission@theory-10.28.1-p5
  R: local-backscatter-ratio@theory-10.28.1-p7
  S: local-lidar-ratio@theory-10.28.1-p7
  F: local-filter-share@theory-10.28.1-p6
  G: local-normalized-molecular-signal@theory-10.28.1-p11
  τ: local-vertical-optical-depth@theory-10.28.1-p14
  N: local-nitrogen-number-density@theory-10.28.1-p17
  λ: local-wavelength@theory-10.28.1-p17
  k: local-angstrom-exponent@theory-10.28.1-p17
  ρ: local-count-rate-per-length@theory-10.28.2-p2
  b: local-background-rate-per-length@theory-10.28.2-p2
  t: local-averaging-time@theory-10.28.2-p2
  L: local-window-length@theory-10.28.2-p2
  δ: local-random-error@theory-10.28.2-p2
  M: local-signal-counts@theory-10.28.2-p4
  B: local-background-counts@theory-10.28.2-p4
  y: local-log-signal@theory-10.28.2-p4
  x: local-height-from-window-centre@theory-10.28.2-p4
  n: local-number-of-bins@theory-10.28.2-p4
  i: local-bin-number@theory-10.28.2-p4
  K: local-slope-kernel@theory-10.28.2-p12
  u: local-position-in-window@theory-10.28.2-p12
  w: local-layer-thickness@theory-10.28.2-p14
description: Add a channel that sees only air molecules, read aerosol extinction from its slope and backscatter from a channel ratio, then count what the averaging costs.
---

# 10.28 Raman and high-spectral-resolution lidar

<a id="theory-10.28"></a>
<a id="theory-10.28-fig1"></a>
![Above, the returned light is drawn as a spectrum: a tall narrow spike labelled particles sits on a low broad hump labelled air molecules, and a narrow filter covers the spike. Below, the light that is left is drawn against height. It falls steadily through the haze, stays level in clean air and dips once more at a thin layer, always below a dashed line marked with no particles. Underneath: extinction 0.100 per kilometre, no lidar ratio assumed. Schematic.](../../images/raman-hsrl-lidar/toc.svg)

<a id="theory-10.28-p1"></a>
A lidar sends laser pulses upward and times the light that returns. [Section 10.27](elastic-lidar.md) ended with one lidar return and two unknowns at every height. One is the backscatter of the particles, the light they send straight back. The other is their extinction, the light they remove from the beam. Which extra signal separates them? A second channel, a detector behind its own filter, that sees only air molecules. Molecules scatter a known amount, set by the density of the air. If their return fades faster with height than clean air predicts, something else is dimming the beam, and the extra fading is the aerosol extinction. Dividing the ordinary channel by the molecular one gives the backscatter. Extinction over backscatter is the lidar ratio, in steradians (sr), and now it is measured. For the layer of Section 10.27, the molecular channel gives back 0.100 km⁻¹, the channel ratio gives the backscatter, and their quotient is 50 sr, which that section could only assume. The price is a weak signal, and an extinction that has to be read from a slope. The slope of a noisy signal must be averaged over time and over a window, the stretch of height used for each slope. With the illustrative settings used below, a 300 m window and ten minutes give ±0.008 km⁻¹ at 1 km at night and ±0.027 km⁻¹ by day. A longer window helps, but it blurs. A layer 200 m thick, centred at 3.1 km, reads less than half its extinction through a 600 m window. Its lidar ratio comes out as 24 sr if the backscatter is left sharp and 72 sr if it is averaged evenly. Averaged the same way the slope averages the extinction, it gives back 50.

## Knowledge graph

<a id="theory-10.28-fig2"></a>
<img src="../../images/raman-hsrl-lidar/graph.svg" width="440" alt="A map read from top to bottom. The elastic return of Section 10.27 is one equation with two unknowns, extinction and backscatter. A second channel that sees only air, whose backscatter is known from air density, is built in one of two ways: Raman light shifted in colour by nitrogen from 355 to 387 nanometres, sketched as a laser line and a separate nitrogen line, which assumes an Ångström exponent, or high spectral resolution, where a narrow filter removes the particle line and leaves the molecular wings. The slope of the molecular channel gives extinction, 0.100 per kilometre; it needs air density, is hurt by overlap and noise and needs smoothing, so it is blurred in height. The ratio of the two channels gives backscatter, 0.00200 per kilometre per steradian; it needs air density, overlap cancels and it is sharp in height. Dividing gives the lidar ratio, 50 steradians with no lidar ratio assumed, but only if both have the same height resolution. Separately, and directly from the molecular channel rather than from the slope, the channel read at two heights where overlap is complete or corrected gives the optical depth between them, 0.140 between 0.6 and 2.0 kilometres. That optical depth is checked against the Sun photometer of Section 10.26: 0.200 is 0.140 measured above 0.6 kilometres plus 0.060 assumed below." />

<a id="theory-10.28-p2"></a>
Read the map from the top. The elastic return of Section 10.27 was one equation with two unknowns. A channel that sees only air supplies the second equation, because the backscatter of air is known from its density. Section 10.28.1 shows the two ways to build such a channel. A Raman lidar uses light that nitrogen has shifted in colour, from 355 to 387 nm, and has to assume how extinction changes between the two colours, the Ångström exponent. A high-spectral-resolution lidar uses a narrow filter that removes the light from particles. Two measurements follow. The slope of the molecular channel gives extinction, and the ratio of the two channels gives backscatter.

<a id="theory-10.28-p3"></a>
The two branches are not equally sturdy, which is the subject of Section 10.28.2. The slope is hurt by overlap, the share of the beam the receiver sees near the ground, and by noise. It has to be smoothed, so extinction is blurred. The ratio cancels the overlap and needs no slope, so backscatter stays sharp in height. Both need the density of the air. Their quotient is the lidar ratio, 50 sr with no lidar ratio assumed, and it is right only if both have the same resolution in height. Separately, the molecular channel itself, not its slope, gives an optical depth, the extinction added up over height. Read it at two heights where the overlap is complete or corrected. The sun photometer of Section 10.26 checks the column. It measured 0.200, the lidar measured 0.140 above 0.6 km, and the remaining 0.060 below is assumed.

<a id="theory-10.28.1"></a>
## 10.28.1 Molecular reference channels

<a id="theory-10.28.1-p1"></a>
An elastic lidar counts light at the wavelength it sent. Air molecules and particles both return such light, and the detector cannot tell them apart. That is why [Section 10.27](elastic-lidar.md#theory-10.27.2-eq1) had to assume a lidar ratio. A simple backscatter lidar gives one profile for two unknowns [[1]](#hsrl "Bambha et al. (2025) · p. 2, §1.2 · One profile, two unknowns, and a second profile as the remedy."). There are two ways to make a channel that sees only molecules.

### Two ways to see only molecules

<a id="theory-10.28.1-p2"></a>
**Raman lidar.** Most light scattered by a molecule keeps its wavelength. A small part leaves the molecule vibrating and comes back with less energy and a longer wavelength. This is Raman scattering. The shift belongs to the molecule. For nitrogen it is 2331 cm⁻¹, counted in waves per centimetre. Light sent at 355 nm has 28,169 waves per centimetre, so nitrogen returns 25,838, which is 387 nm. The laser line is really at 354.7 nm, which gives 386.7 nm. The ARM Raman lidar has a nitrogen channel centred there, about 0.3 nm wide [[2]](#rl "Newsom et al. (2026) · theory of operation and channel table · Transmitted wavelength, nitrogen and water vapour channels and filter widths."). Particles do not scatter at that wavelength, so the channel sees nitrogen only. Nitrogen is a fixed share of air, so its number follows the air density. The return is weak. In the instrument that established the method, the Raman signal was about a thousand times smaller than the ordinary molecular one [[3]](#ansmann "Ansmann et al. (1992) · pp. 7114–7115 · Raman signal three orders of magnitude below the Rayleigh signal, for a 308 nm system.").

<a id="theory-10.28.1-p3"></a>
**High-spectral-resolution lidar (HSRL).** This instrument stays at the laser wavelength and separates the two returns by the width of their spectral lines. Light scattered by a moving object changes frequency, and the change grows with the speed along the beam. This is the Doppler shift. For light sent straight back it is $2v/\lambda$, with $v$ the speed along the beam and $\lambda$ the wavelength. Air molecules move at about 300 m s⁻¹ in random directions, which shifts the light by about 1 GHz either way. The relation gives 1.1 GHz at 532 nm. Particles drift with the wind at about 10 m s⁻¹, which is a few tens of MHz [[1]](#hsrl "Bambha et al. (2025) · p. 2, §1.2 · Typical Doppler shifts from molecular motion, wind and turbulence."). The molecular return is therefore smeared into a broad line, called Doppler broadening, while the particle return stays as narrow as the laser. We calculate the width of the molecular line from thermal motion alone. The speed along the beam has a spread of 293 m s⁻¹ at 300 K. That is the square root of Boltzmann’s constant times the air temperature over the mean mass of an air molecule. A bell-shaped line is 2.355 times its spread across at half its height. So the line is $2.355\times293\times2/\lambda=2.6$ GHz wide at 532 nm, and 2.4 GHz at 250 K. That is a calculation for a gas of molecules that do not collide, not a measured line shape.

<a id="theory-10.28.1-p4"></a>
A filter that absorbs a narrow band at the laser frequency removes the particle light and the middle of the molecular line. The wings of the molecular line pass. The ARM HSRL uses an absorption line of iodine vapour, 1.8 GHz wide, at 532 nm [[1]](#hsrl "Bambha et al. (2025) · pp. 1–2, §1.0, Table 1 · Iodine line 1109 and its bandwidth."). In an earlier instrument with a 43 cm iodine cell, less than a thousandth of the light at the line centre passed [[4]](#piironen "Piironen (1994) · section “Iodine absorption filter” · Line-centre transmission of the cell and the separation it gives."). That number belongs to that cell, not to the ARM instrument. The share of the molecular line that passes depends on the width of the line, and so on the air temperature [[4]](#piironen "Piironen (1994) · section “Iodine absorption filter” · Temperature dependence of the molecular transmission."). A little particle light still leaks through the filter into the molecular channel. Instruments measure that leak by calibration and remove it. We take it as already removed, and size what a remainder would do further down.

### Two channels, two equations

<a id="theory-10.28.1-p5"></a>
Keep the notation of [Equation 10.27.1.2](elastic-lidar.md#theory-10.27.1-eq2). The lidar points straight up, so range $r$ is height, in km. $P$ is the counts in one range step, as in that equation without its background term. $\beta$ is backscatter, the light sent straight back per km and [per steradian](../optics/phase-functions.md#theory-8.4.1-eq1), in km⁻¹ sr⁻¹. $\sigma$ is extinction, in km⁻¹. Each is the sum of an aerosol part and a molecular part. $T$ is the one-way transmission. $O$ is the overlap. $C$ is a calibration constant. For an HSRL both channels share the laser, the wavelength and the path, so they share $T$. These equations and the derivation below are ours, built on the lidar equation of Section 10.27. The handbook describes the method in words [[1]](#hsrl "Bambha et al. (2025) · p. 3, §§2.1–2.2 · Backscatter from the channel ratio and extinction from the slope of the molecular return."). Sections 8.3 and 10.26 used $\beta$ for extinction. Here, as in Section 10.27, it is backscatter.

<a id="theory-10.28.1-eq1"></a>
[Equation 10.28.1.1](#theory-10.28.1-eq1)

$$
\begin{aligned}
P_{\mathrm{tot}}(r)&=\frac{C_{\mathrm{tot}}\,O(r)}{r^2}\left[\beta_{\mathrm{aer}}(r)+\beta_{\mathrm{mol}}(r)\right]T^2(r),\\
P_{\mathrm{mol}}(r)&=\frac{C_{\mathrm{mol}}\,O(r)}{r^2}\,F(r)\,\beta_{\mathrm{mol}}(r)\,T^2(r),\\
T(r)&=\exp\!\left(-\int_0^r\left(\sigma_{\mathrm{aer}}+\sigma_{\mathrm{mol}}\right)dr'\right).
\end{aligned}
$$

<a id="theory-10.28.1-p6"></a>
The second line holds only one unknown, $T$. The molecular backscatter $\beta_{\mathrm{mol}}$ is calculated from the air density, and the density comes from a temperature and pressure profile, usually a weather balloon. The molecular extinction follows from it, $\sigma_{\mathrm{mol}}=(8\pi/3)\,\beta_{\mathrm{mol}}$, which is 8.38 sr times $\beta_{\mathrm{mol}}$ ([Equation 10.27.2.1](elastic-lidar.md#theory-10.27.2-eq1)). $F$ is the share of the molecular line that passes the filter. It depends on the air temperature, and so on height, and it is calculated from the same profile. [Equation 10.28.1.1](#theory-10.28.1-eq1) is the HSRL form. In our worked example $F=1$. We assume each photon scatters once, which fails in cloud and fog, and that no gas absorbs at these wavelengths. Where the overlap is complete, $O=1$, the slope of the logarithm gives the aerosol extinction,

<a id="theory-10.28.1-eq2"></a>
[Equation 10.28.1.2](#theory-10.28.1-eq2)

$$
\sigma_{\mathrm{aer}}(r)=-\frac12\,\frac{d}{dr}\ln\!\left[\frac{P_{\mathrm{mol}}(r)\,r^2}{F(r)\,\beta_{\mathrm{mol}}(r)}\right]-\sigma_{\mathrm{mol}}(r)\qquad(O=1).
$$

<a id="theory-10.28.1-p7"></a>
No constant and no lidar ratio appear. In the slope term only the shape with height of $F\beta_{\mathrm{mol}}$ matters, because a constant factor vanishes there. The subtracted $\sigma_{\mathrm{mol}}$ needs the true density, and so does $\beta_{\mathrm{aer}}$ below, and both use the unfiltered $\beta_{\mathrm{mol}}$. An error in $F$ that changes with height enters the slope just as the overlap does in [Equation 10.28.1.7](#theory-10.28.1-eq7). Now divide the first line by the second at the same height. Range, overlap and transmission cancel. What is left is the backscatter ratio $R$, the total backscatter over the molecular backscatter. It is 1 in clean air. The lidar ratio $S$ follows.

<a id="theory-10.28.1-eq3"></a>
[Equation 10.28.1.3](#theory-10.28.1-eq3)

$$
\begin{aligned}
R(r)&=\frac{\beta_{\mathrm{aer}}+\beta_{\mathrm{mol}}}{\beta_{\mathrm{mol}}}=\frac{C_{\mathrm{mol}}}{C_{\mathrm{tot}}}\,F(r)\,\frac{P_{\mathrm{tot}}(r)}{P_{\mathrm{mol}}(r)},\\
\beta_{\mathrm{aer}}&=(R-1)\,\beta_{\mathrm{mol}},\qquad S=\frac{\sigma_{\mathrm{aer}}}{\beta_{\mathrm{aer}}} .
\end{aligned}
$$

<a id="theory-10.28.1-p8"></a>
The ratio of the two constants is one number. Set it where the air is known to be clean, so that $R=1$ there, or take it from the calibration of the filter. An error of 1% in that number changes $\beta_{\mathrm{aer}}$ by $R/(R-1)$ percent, which is 1.7% at $R=2.40$ and far more in thin haze, where $R$ is close to 1.

<details class="theory-proof">
<summary>Show full derivation · From the molecular channel to extinction and optical depth</summary>

<a id="theory-10.28.1-p9"></a>
Multiply the molecular channel by $r^2$ and divide by the calculated $F\beta_{\mathrm{mol}}$ to get $G$. Take the logarithm and differentiate. The constant drops out.

<a id="theory-10.28.1-eq4" tabindex="-1"></a>
[Equation 10.28.1.4](#theory-10.28.1-eq4) · Slope of the logarithm

$$
\begin{aligned}
G(r)&=\frac{P_{\mathrm{mol}}\,r^2}{F\,\beta_{\mathrm{mol}}}=C_{\mathrm{mol}}\,O(r)\,T^2(r),\\
\ln G&=\ln C_{\mathrm{mol}}+\ln O-2\int_0^r\left(\sigma_{\mathrm{aer}}+\sigma_{\mathrm{mol}}\right)dr',\\
\frac{d\ln G}{dr}&=\frac{d\ln O}{dr}-2\left(\sigma_{\mathrm{aer}}+\sigma_{\mathrm{mol}}\right).
\end{aligned}
$$

<a id="theory-10.28.1-p10"></a>
With $O=1$ the third line is [Equation 10.28.1.2](#theory-10.28.1-eq2). The units are right, since the derivative of a pure number per km is km⁻¹. Integrating it between two heights gives [Equation 10.28.1.5](#theory-10.28.1-eq5). A slope taken from two heights is that optical depth divided by their distance, so it is the exact mean extinction between them, whatever the profile does in between.

</details>

### The layer at 1.0 km, by hand

<a id="theory-10.28.1-p11"></a>
Take [the layer of Section 10.27](elastic-lidar.md#theory-10.27.1-p12), which reaches from the ground to 2.0 km with an aerosol extinction of 0.100 km⁻¹ and a lidar ratio of 50 sr. The molecules follow the US Standard Atmosphere of 1976 at 532 nm, as they did there. Set both constants and $F$ to 1. Call $G=P_{\mathrm{mol}}\,r^2/(F\beta_{\mathrm{mol}})$, the bracket in [Equation 10.28.1.2](#theory-10.28.1-eq2). It holds the constant, the overlap and the two-way loss, and nothing else. Read the molecular channel at 0.9 and 1.1 km, where the channel times $r^2$ is 0.0011755 and 0.0011022 km⁻¹ sr⁻¹. The rows for 0.6 and 2.0 km are used further down.

| Height (km) | Calculated $\beta_{\mathrm{mol}}$ (km⁻¹ sr⁻¹) | $G$ | $\ln G$ |
| ---: | ---: | ---: | ---: |
| 0.6 | 0.0014824 | 0.87342 | −0.13534 |
| 0.9 | 0.0014396 | 0.81653 | −0.20269 |
| 1.1 | 0.0014116 | 0.78078 | −0.24747 |
| 2.0 | 0.0012908 | 0.63901 | −0.44783 |

<a id="theory-10.28.1-p12"></a>
Between 0.9 and 1.1 km the logarithm falls by 0.04478 over 0.2 km, a slope of −0.2239 km⁻¹. Half of it with the sign changed is the total extinction, 0.1119 km⁻¹. At the middle height $\beta_{\mathrm{mol}}=0.0014256$ km⁻¹ sr⁻¹, so the molecules account for $8.38\times0.0014256=0.0119$ km⁻¹. The aerosol extinction is $0.1119-0.0119=0.1000$ km⁻¹. At 1.0 km the two channels times $r^2$ are 0.0027351 and 0.0011382, so $R=2.403$. Then $\beta_{\mathrm{aer}}=1.403\times0.0014256=0.00200$ km⁻¹ sr⁻¹. The lidar ratio is $0.1000/0.00200=50$ sr. Both numbers were inputs of Section 10.27. Here they are outputs.

<a id="theory-10.28.1-fig1"></a>
![Height from 0 to 5 kilometres against signal divided by the clean-air signal. The molecular channel is a straight sloping line from 1.00 at the ground to 0.67 at 2 kilometres, is vertical in clean air above the haze top, and bends to 0.59 across a thin layer at 3.0 to 3.2 kilometres. The total channel starts at 2.27 at the ground, reaches 1.71 just below 2 kilometres, drops onto the molecular channel in clean air and jumps to about 4 inside the thin layer.](../../images/raman-hsrl-lidar/channels.svg)

<a id="theory-10.28.1-p13"></a>
**Figure 10.28.1.1.** Each channel divided by what clean air would return, for the layer with a thin layer added at 3.0–3.2 km (Section 10.28.2). The molecular channel (solid) leans only inside the haze and the thin layer, where particles take light, and fades with height at twice the extinction. Between the haze top and the thin layer it stays at 0.670. The total channel (dashed) also carries the particles’ backscatter, so it jumps at the thin layer where the molecular channel only bends. It is larger by the backscatter ratio wherever there are particles. Shading marks the haze (0–2 km) and the thin layer (3.0–3.2 km). Calculated at 532 nm without noise and with complete overlap.

### Optical depth between two heights needs no slope

<a id="theory-10.28.1-p14"></a>
Integrate the slope between two heights $r_1$ and $r_2$ where the overlap is complete, and the derivative disappears. What is left is the aerosol [optical depth](../optics/population-extinction.md#theory-8.3.3-eq1) $\tau_{\mathrm{aer}}$ between them, the extinction added up over height,

<a id="theory-10.28.1-eq5"></a>
[Equation 10.28.1.5](#theory-10.28.1-eq5)

$$
\tau_{\mathrm{aer}}(r_1\to r_2)=-\frac12\ln\frac{G(r_2)}{G(r_1)}-\tau_{\mathrm{mol}}(r_1\to r_2),\qquad
\tau_{\mathrm{mol}}(r_1\to r_2)=\int_{r_1}^{r_2}\sigma_{\mathrm{mol}}\,dr' .
$$

<a id="theory-10.28.1-p15"></a>
Between 0.9 and 1.1 km the ratio of the two values of $G$ is 0.9562. Minus half its logarithm is 0.0224, the molecules take $0.0119\times0.2=0.0024$, and the aerosol optical depth is 0.0200. Between 0.6 and 2.0 km the ratio is $0.63901/0.87342=0.7316$, and minus half its logarithm is 0.1562. The calculated molecular optical depth there is 0.0162, which is 8.38 sr times the 0.00194 sr⁻¹ of molecular backscatter added up between the two heights. That leaves 0.140.

<a id="theory-10.28.1-p16"></a>
This 0.140 is only part of the haze. The lower height lies inside the haze and the upper one at its top, and both are point values without noise. In practice, average the upper value wholly above 2.0 km. A 300 m average centred on 2.0 km would lose about 0.004. The lower value may be averaged inside uniform haze, where $\ln G$ is a straight line. A difference of two values needs no fitted line. Section 10.28.2 shows that smoothing leaves the optical depth of a layer unchanged when both heights lie in clean air outside it, and that photon noise still limits it.

### The Raman version has two wavelengths

<a id="theory-10.28.1-p17"></a>
In a Raman lidar the light goes up at the laser wavelength $\lambda_0$ and returns at the Raman wavelength $\lambda_{\mathrm{Ram}}$. The two legs are dimmed differently. Let $N$ be the number of nitrogen molecules per volume, known from the air density, and $P_{\mathrm{Ram}}$ the counts in the nitrogen channel, $P_{\mathrm{Ram}}=C_{\mathrm{Ram}}\,O\,N\,T(\lambda_0)\,T(\lambda_{\mathrm{Ram}})/r^2$. Divide by $N/r^2$ and take the logarithm. With $O=1$ its slope is $-[\sigma(\lambda_0)+\sigma(\lambda_{\mathrm{Ram}})]$. There is no ½, because each leg is travelled once. Put $\sigma_{\mathrm{aer}}(\lambda_{\mathrm{Ram}})=\sigma_{\mathrm{aer}}(\lambda_0)\,(\lambda_0/\lambda_{\mathrm{Ram}})^{k}$, with the exponent $k$ explained below, and solve [[3]](#ansmann "Ansmann et al. (1992) · p. 7115, Eqs. 2–3 · Raman lidar equation and the aerosol extinction derived from it."),

<a id="theory-10.28.1-eq6"></a>
[Equation 10.28.1.6](#theory-10.28.1-eq6)

$$
\sigma_{\mathrm{aer}}(\lambda_0)=\frac{\dfrac{d}{dr}\ln\!\left[\dfrac{N(r)}{P_{\mathrm{Ram}}(r)\,r^2}\right]-\sigma_{\mathrm{mol}}(\lambda_0)-\sigma_{\mathrm{mol}}(\lambda_{\mathrm{Ram}})}{1+\left(\lambda_0/\lambda_{\mathrm{Ram}}\right)^{k}} .
$$

<a id="theory-10.28.1-p18"></a>
The slope measures the sum of the aerosol extinctions at the two wavelengths. To split it you assume how extinction changes with wavelength, $\sigma_{\mathrm{aer}}\propto\lambda^{-k}$. The exponent $k$ is the Ångström exponent, which [Section 10.26](sun-photometers.md#theory-10.26.1-eq11) wrote as $\alpha$. It is not the $k$ of Section 10.27, and $N$ above is not that section’s photon number. The usual choice is $k=1$ for haze and droplets about as large as the wavelength, and $k=0$ for ice crystals much larger than it [[3]](#ansmann "Ansmann et al. (1992) · p. 7115, after Eq. 3 · Assumed wavelength dependence of particle extinction."). For 355 and 387 nm the ratio of wavelengths is 0.917, so the denominator is 2.000, 1.917 or 1.841 for $k=0$, 1 or 2. An HSRL is the case of equal wavelengths, with the denominator 2 and no exponent assumed.

<a id="theory-10.28.1-p19"></a>
How much does the assumption cost? Assume $k=1$. If the true exponent is 0, the result is 4.3% too high, and if it is 2, 4.0% too low. That is about 4% for each unit of error in $k$, at every height and for any amount of haze. A published table for 355 nm gives errors of the same size [[5]](#veselovskii "Veselovskii et al. (2015) · §3, Table 2 · Extinction error at 355 nm for a wrong Ångström exponent."). Particula’s Mie calculation for columns A and B of [Section 10.26](sun-photometers.md#theory-10.26.2-p3), with one refractive index at all wavelengths, gives $k=1.18$ and 1.12 between 355 and 387 nm. Section 10.26 found 1.448 and 1.468 for the same columns between 440 and 870 nm, because the exponent itself changes with wavelength. Assuming 1 then makes the extinction 0.7% and 0.5% too low. The error is small, but it changes wherever the particle size changes, for example in a layer of dust above haze.

<a id="theory-10.28.1-p20"></a>
The molecular terms are larger in the ultraviolet. In our atmosphere the molecular extinction at the ground is 0.0703 km⁻¹ at 355 nm and 0.0489 at 387 nm. Their sum, 0.119 km⁻¹, is subtracted in full. A molecular extinction wrong by 1% therefore puts an error of 0.0012 km⁻¹ into the numerator and 0.0006 km⁻¹ into the extinction. Scaling the 532 nm value by $\lambda^{-4}$ would be 5.5% and 3.9% too low at the two wavelengths, so use a proper cross section. The backscatter comes from the ratio of the elastic channel to the nitrogen channel, set to the molecular value at a clean height [[3]](#ansmann "Ansmann et al. (1992) · p. 7113, abstract · Backscatter from the ratio of the elastic and Raman signals, and the lidar ratio from both profiles."). The overlap still cancels there. The transmission does not cancel exactly, because the return legs differ in wavelength. The ratio is multiplied by $\exp[\int(\sigma(\lambda_{\mathrm{Ram}})-\sigma(\lambda_0))\,dr']$, taken from the height to the reference height. For the molecules alone, between 1 km and a clean reference at 5 km, that factor is 0.94.

### What each instrument needs from outside

<a id="theory-10.28.1-p21"></a>
Both need the air density, from temperature and pressure. The ARM Raman product takes them from a weather balloon, and takes the Ångström exponent for each site from sun photometer and satellite records [[6]](#fex "Chand et al. (2023) · §3 · Radiosonde pressure and temperature, site Ångström exponents and overlap functions as inputs."). An HSRL needs no exponent. It needs the share of the molecular line that its filter passes, and that share changes with temperature. Neither needs the calibration constant of Section 10.27 or a lidar ratio.

<a id="theory-10.28.1-p22"></a>
The density must be right in its slope, not only in its size. If the assumed density is wrong by a fraction that changes by $\varepsilon$ across a layer, [Equation 10.28.1.5](#theory-10.28.1-eq5) reports $\varepsilon/2$ of false optical depth. This $\varepsilon$ is not the signal error of Section 10.27. Suppose the balloon missed a warming of 5 K over 100 m near 275 K. The air above is 1.8% thinner than assumed, and the false optical depth is $\tfrac12\ln(280/275)=0.009$. That is 0.090 km⁻¹ over 100 m, with almost no backscatter to match, and averaging longer does not remove it. For an HSRL an error in $F$ does the same.

<a id="theory-10.28.1-p23"></a>
A leak of particle light has its own signature. Suppose the molecular channel still receives particle backscatter, with a share $\ell$ times the share $F$ of the molecular light. The channel then holds $F\beta_{\mathrm{mol}}+\ell F\beta_{\mathrm{aer}}$, which multiplies $G$ by $1+\ell\,(R-1)$. Inside a uniform layer the factor is constant and the slope is unharmed. At the edges it jumps, and the slope reports false extinction, negative at the base and positive at the top. Section 10.28.2 puts numbers on both errors.

### Overlap cancels in the ratio, not in the slope

<a id="theory-10.28.1-p24"></a>
Keep $O$ in the third line of [Equation 10.28.1.4](#theory-10.28.1-eq4). If you ignore it, the slope reports

<a id="theory-10.28.1-eq7"></a>
[Equation 10.28.1.7](#theory-10.28.1-eq7)

$$
\sigma_{\mathrm{reported}}=\sigma_{\mathrm{aer}}-\frac12\,\frac{d\ln O}{dr} .
$$

<a id="theory-10.28.1-p25"></a>
The overlap rises with height, so the reported extinction is too low. The handbook says the same in words, that extinction from the slope is more sensitive to overlap than backscatter from the ratio [[1]](#hsrl "Bambha et al. (2025) · p. 3, §2.2 · Extinction needs longer averaging and is more sensitive to overlap."). Take an invented overlap, $O=1-e^{-(r/0.2679)^2}$ with $r$ in km, which reaches 0.99 at 0.575 km. This receiver fills far sooner than the micropulse lidar of Section 10.27, whose overlap was complete only at 4–6 km.

| Height (km) | $O$ | $\tfrac12\,d\ln O/dr$ (km⁻¹) | Reported extinction (km⁻¹, true 0.100) | $R$, with or without overlap |
| ---: | ---: | ---: | ---: | ---: |
| 0.4 | 0.892 | 0.672 | −0.572 | 2.323 |
| 0.5 | 0.969 | 0.221 | −0.121 | 2.336 |
| 0.575 | 0.990 | 0.081 | 0.019 | 2.346 |
| 0.7 | 0.9989 | 0.011 | 0.089 | 2.362 |
| 0.8 | 0.9999 | 0.0015 | 0.0985 | 2.376 |

<a id="theory-10.28.1-p26"></a>
Where the receiver sees 99% of the beam, the slope is still wrong by 0.081 km⁻¹, four fifths of the layer’s extinction. The slope needs an overlap that has stopped changing, which is a stricter demand than an overlap near 1. Here the error falls below 0.01 km⁻¹ only just above 0.70 km. The backscatter ratio is right at every height, provided both channels look through the same telescope. The ARM HSRL lists its region of overlap as about 575 m and above for its wide field of view and about 6 km and above for the narrow one [[1]](#hsrl "Bambha et al. (2025) · p. 2, Table 1 · Fields of view and regions of geometrical overlap."). The ARM Raman lidar reaches full overlap near 800 m in its wide field and near 4 km in its narrow one [[2]](#rl "Newsom et al. (2026) · §5.5 · Heights of full overlap of the wide and narrow fields of view.") [[6]](#fex "Chand et al. (2023) · §2 · Full overlap near 800 m for the wide and below about 4 km for the narrow field of view."). Below those heights extinction rests on an overlap correction, as in [Section 10.27](elastic-lidar.md#theory-10.27.1-p14).

### The column check against the sun photometer

<a id="theory-10.28.1-p27"></a>
The sun photometer of [Section 10.26](sun-photometers.md#theory-10.26.1-eq2) gave an aerosol optical depth of 0.200 for the whole column. The molecular channel measures 0.140 from 0.6 to 2.0 km. The other 0.060, or 30%, lies below and has to be filled in. Extending the lowest measured extinction, 0.100 km⁻¹, down to the ground adds $0.100\times0.6=0.060$, and the sum is $0.140+0.060=0.200$. That works because our haze is uniform. If the air below 0.6 km were 20% hazier, the photometer would read 0.212 and the sum would still be 0.200. The disagreement would be real, and it would point at the lowest 600 m, the part this lidar cannot measure.

<a id="theory-10.28.1-p28"></a>
Four conditions stand behind that sum. The first is wavelength. The photometer measured at 500 nm, and as in Section 10.27 we take its 0.200 at the lidar wavelength. A real comparison first moves the value to 532 nm with its Ångström exponent, and for column A of Section 10.26 that step is from 0.200 to 0.182 ([Section 10.27](elastic-lidar.md#theory-10.27.2-p24)). The second is the floor. We take the overlap as corrected down to 0.6 km, as Section 10.27 did, where that height came from a tolerance of 5% on the signal error. Uncorrected, with the invented overlap above, the slope would be usable only from just above 0.70 km. The optical depth uses the overlap at its two heights alone and would be short by only $\tfrac12\ln(1/0.9934)=0.003$. The third is the thin layer of Section 10.28.2, which is left out here. With it the photometer would read 0.260. The fourth is time. The photometer needs the Sun, and the lidar’s extinction is best at night.

<a id="theory-10.28.2"></a>
## 10.28.2 Spectral filtering and vertical resolution

<a id="theory-10.28.2-p1"></a>
The filters that isolate the molecules also throw light away. An HSRL keeps only the wings of the molecular line. A Raman lidar keeps a line about a thousand times weaker than the ordinary molecular return. By day the sky adds a background. A narrow field of view and a narrow filter keep most of it out. The HSRL handbook says its small field of view and narrow bandwidth nearly eliminate noise from sunlight [[1]](#hsrl "Bambha et al. (2025) · p. 1, §1.0 · Small field of view and narrow bandwidth against scattered sunlight."). The Raman lidar has a wide field of view, which overlaps from 800 m, and a narrow one. The wide one is far more sensitive to sunlight [[2]](#rl "Newsom et al. (2026) · theory of operation and §5.5 · Sensitivity of the wide field of view to solar background."). So the channel that reaches lowest is the noisiest by day. Neither handbook gives a number for the extinction error, and the settings below are ours.

### A longer window buys far more than a longer time

<a id="theory-10.28.2-p2"></a>
Photon counts scatter at random, and summing over time or height reduces the scatter at the cost of resolution [[1]](#hsrl "Bambha et al. (2025) · p. 3, §2.2 · Photon-counting noise and the trade between averaging and resolution."). Let the molecular channel collect $\rho$ signal counts per km of height per minute and $b$ background counts per km per minute. Fit a straight line to the logarithm of the signal over a window of length $L$, in km, after averaging for $t$ minutes. Here $t$ is averaging time, not the travel time of Section 10.27, and $L$ is not the radiance of Section 8.5. The random error $\delta\sigma_{\mathrm{aer}}$, one standard deviation, is

<a id="theory-10.28.2-eq1"></a>
[Equation 10.28.2.1](#theory-10.28.2-eq1)

$$
\delta\sigma_{\mathrm{aer}}=\sqrt{\frac{3\left(1+b/\rho\right)}{\rho\,t\,L^{3}}} .
$$

<a id="theory-10.28.2-p3"></a>
The width of the range steps does not appear, as long as the window holds many of them. Time enters as $t^{-1/2}$, as for any count. The window enters as $L^{-3/2}$. A longer window collects more counts, which gives one factor of $L^{-1/2}$, and it gives the line a longer lever, which gives $L^{-1}$. Doubling the window cuts the error 2.8 times. The same gain from time alone takes eight times as long. That is why averaging in height is so tempting.

<details class="theory-proof">
<summary>Show full derivation · Photon noise in a fitted slope</summary>

<a id="theory-10.28.2-p4"></a>
Let bin $i$, of width $\Delta r$, hold $M$ signal counts and $B$ background counts, as in [Equation 10.27.1.6](elastic-lidar.md#theory-10.27.1-eq6). The raw count $M+B$ has variance $M+B$. Subtract a well-known background and take the logarithm $y_i$ of what is left. A small error in $M$ changes $\ln M$ by that error over $M$. Fit a line through $n$ bins whose centres lie at heights $x_i$ from the middle of the window. We treat the counts as nearly equal across the window. Here $n$ counts bins and is not a size spectrum, and $x$ is not the depth into a cloud of Section 10.27.

<a id="theory-10.28.2-eq2" tabindex="-1"></a>
[Equation 10.28.2.2](#theory-10.28.2-eq2) · Variance of the slope of a line

$$
\begin{aligned}
\mathrm{var}(y_i)&=\frac{M+B}{M^2}=\frac{1+b/\rho}{\rho\,\Delta r\,t},\qquad M=\rho\,\Delta r\,t,\quad B=b\,\Delta r\,t,\\
\mathrm{var}(\text{slope})&=\frac{\mathrm{var}(y_i)}{\sum_i x_i^2},\qquad \sum_i x_i^2=\frac{\Delta r^2\,n\,(n^2-1)}{12},\\
\delta\sigma_{\mathrm{aer}}&=\frac12\sqrt{\mathrm{var}(\text{slope})}=\sqrt{\frac{3\left(1+b/\rho\right)}{\rho\,t\,\Delta r^3\,n\,(n^2-1)}}\;\approx\;\sqrt{\frac{3\left(1+b/\rho\right)}{\rho\,t\,L^3}} .
\end{aligned}
$$

<a id="theory-10.28.2-p5"></a>
The factor ½ comes from [Equation 10.28.1.2](#theory-10.28.1-eq2). The molecular term there is calculated, so the aerosol extinction carries the whole error. The last step uses $L=n\,\Delta r$ and many bins, so that $n(n^2-1)\approx n^3$. For a Raman lidar the ½ becomes $1/1.917$, which is 4% more. A simulation of 40,000 noisy profiles agreed with the exact form, 0.0259 km⁻¹, to within 0.3%. For very low counts the logarithm adds a small bias.

</details>

<a id="theory-10.28.2-p6"></a>
Now choose an illustrative instrument. These are not the settings of any real lidar, nor of the instrument of Section 10.27 with its 15 m steps. At night the molecular channel collects 10,000 counts per minute from each 60 m at 1 km, so $\rho=166{,}667$ per km per minute. By day the background is ten times the signal there, $b/\rho=10$. At night we take $b=0$. The table gives the error in extinction at 1 km, in km⁻¹. The layer’s extinction is 0.100. The table uses 30 m bins and the exact form for a whole number $n$ of bins, in which $n(n^2-1)\,\Delta r^3$ takes the place of $L^3$ ([Equation 10.28.2.2](#theory-10.28.2-eq2)). For the two bins of the 60 m row that matters. The exact value is 0.333, where [Equation 10.28.2.1](#theory-10.28.2-eq1) would give 0.289. Every bin is given the count rate at the centre of the window.

| Window | Night, 1 min | Night, 10 min | Night, 30 min | Day, 1 min | Day, 10 min | Day, 30 min |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 m | 0.333 | 0.105 | 0.061 | 1.106 | 0.350 | 0.202 |
| 300 m | 0.0259 | 0.0082 | 0.0047 | 0.0861 | 0.0272 | 0.0157 |
| 600 m | 0.0091 | 0.0029 | 0.0017 | 0.0303 | 0.0096 | 0.0055 |

<a id="theory-10.28.2-p7"></a>
Check one entry with [Equation 10.28.2.1](#theory-10.28.2-eq1). For 300 m and one minute at night, $3/(166{,}667\times1\times0.3^3)=0.000667$, and its square root is 0.0258 km⁻¹. The exact form with ten bins gives 0.0259. Daylight multiplies every entry by $\sqrt{1+10}=3.3$. To reach 0.010 km⁻¹, a tenth of the layer, a 300 m window needs 6.7 minutes at night and 74 by day. In truth the signal falls across the window. A fit with equal weights on that falling signal, for ten minutes, comes out 1% worse than the table for 300 m at night and 5% worse by day. For 600 m it is 4% worse at night and 20% by day. At night a Raman channel a thousand times weaker on the same telescope would have errors $\sqrt{1000}\approx32$ times larger. By day the background does not shrink with the signal, and against the daytime entries of the table the factor would be $\sqrt{1000\times10{,}001/11}\approx950$.

### Daylight hides the thin layer

<a id="theory-10.28.2-p8"></a>
Now add a thin layer to the example, in place of the cloud that Section 10.27 put at 3.0 km. It is 200 m thick, from 3.0 to 3.2 km, with an extinction of 0.300 km⁻¹ and the same lidar ratio of 50 sr. Its backscatter is 0.0060 km⁻¹ sr⁻¹ and its optical depth 0.060. The signal falls with height. In the middle of this layer, at 3.1 km, our channel collects only 6.2% of the counts it had at 1 km. Distance costs a factor of 0.104 and thinner air 0.81. The two-way loss through the rest of the haze, the air between and the lower half of the thin layer costs 0.74. The background does not fall. Here $\rho$ falls to $0.062\times166{,}667=10{,}300$ per km per minute and $b/\rho$ rises to $10/0.062=161$. Put both into [Equation 10.28.2.1](#theory-10.28.2-eq1). A 300 m window and ten minutes give 0.033 km⁻¹ there at night and 0.42 by day. Daylight now costs a factor of 12.7, not 3.3. The layer’s extinction is 0.300 km⁻¹, so by day this setting cannot see it at all. Even 600 m and thirty minutes leave 0.085 km⁻¹ by day. The next part shows that such a window also lowers the layer’s peak to 0.145 km⁻¹. The layer is then barely detected, and its lidar ratio is uncertain by more than half.

<a id="theory-10.28.2-p9"></a>
Does the optical depth of the layer escape the noise? Take it from two values of $G$, each averaged over 300 m of clean air, one below the layer and one above. If each average holds $M$ signal counts and $B$ background counts, the error of the optical depth is $\tfrac12\sqrt{2\,(M+B)/M^2}$. In ten minutes at the count rate of 3.1 km, $M$ is about 31,000, and by day $B$ is 5,000,000. The error is ±0.004 at night and ±0.05 by day, against a layer of 0.060. Divide the optical depth by the backscatter added up over the layer, 0.00120 sr⁻¹, and you have a mean lidar ratio for the layer, $0.060/0.00120=50$ sr, with no smoothing to match. With these errors it works at night only.

### A long window flattens a thin layer and keeps its optical depth

<a id="theory-10.28.2-p10"></a>
Retrieve the thin layer without noise, from 30 m bins, with a straight line fitted over 60, 300 and 600 m.

| Window | Peak extinction (km⁻¹) | Width at half the peak (km) | Optical depth, added over the whole smoothed layer |
| ---: | ---: | ---: | ---: |
| Truth | 0.300 | 0.200 | 0.060 |
| 60 m | 0.300 | 0.203 | 0.060 |
| 300 m | 0.256 | 0.229 | 0.060 |
| 600 m | 0.145 | 0.416 | 0.060 |

<a id="theory-10.28.2-p11"></a>
Added up over the whole smoothed layer, the optical depth survives every window. The peak does not. With 600 m the layer seems to have half its extinction and twice its thickness. The sum must reach at least half a window beyond each edge. Added up only between the true edges, 3.0 and 3.2 km, the 300 m window returns about 0.043 of the 0.060 and the 600 m window 0.028.

<a id="theory-10.28.2-p12"></a>
Why does the peak fall while the optical depth survives? A fitted slope replaces the extinction at each height by a weighted average over the window. Let $u$ run from 0 to $L$ through the window. The weights $K(u)$, not the $K$ of Section 10.27, form a parabola,

<a id="theory-10.28.2-eq3"></a>
[Equation 10.28.2.3](#theory-10.28.2-eq3)

$$
\hat\sigma_{\mathrm{aer}}(r)=\int_0^{L}K(u)\,\sigma_{\mathrm{aer}}\!\left(r-\tfrac{L}{2}+u\right)du,\qquad K(u)=\frac{6\,u\,(L-u)}{L^{3}} .
$$

<a id="theory-10.28.2-p13"></a>
The weights add up to 1, which is why the optical depth is kept. They are never negative, so without noise the retrieved extinction is never negative either. They are largest in the middle, $1.5/L$, and fall to zero at the ends. The width of the parabola at half its height is $L/\sqrt2=0.707\,L$. Call that the effective resolution of the extinction, the scale below which the retrieval cannot follow the air. It is 212 m for a 300 m window and 424 m for a 600 m one. This half-height width is our measure, and published criteria give somewhat different numbers. A plain running mean over the same window, called a boxcar, has equal weights $1/L$ and an effective resolution of $L$. The spacing of the range bins is a third number, and it is not a resolution at all once a filter has been applied [[7]](#iarlori "Iarlori et al. (2015) · pp. 5161–5162, §3.1 · Smoothing filters lower the resolution below the raw sampling."). Compare [the weights in a retrieved size bin](../climate/inverse-problems.md#theory-9.7.2-p12). Here the averaging runs over height.

<details class="theory-proof">
<summary>Show full derivation · The fitted slope as a weighted average</summary>

<a id="theory-10.28.2-p14"></a>
Write the logarithm of the corrected molecular signal as $y$, and measure height $x$ from the centre of the window. A least-squares line through a continuous signal has the slope shown in the first line. The signal obeys $dy/dx=-2\sigma$. Integrate by parts, with the function $x^2/2-L^2/8$, which vanishes at both ends of the window. Then shift to $u=x+L/2$. The last line puts a uniform layer of thickness $w$ and extinction $\sigma_{\mathrm{aer}}$ in the centre of a longer window.

<a id="theory-10.28.2-eq4" tabindex="-1"></a>
[Equation 10.28.2.4](#theory-10.28.2-eq4) · Integrate the slope by parts

$$
\begin{aligned}
\text{slope}&=\frac{12}{L^{3}}\int_{-L/2}^{L/2}x\,y\,dx
=-\frac{12}{L^{3}}\int_{-L/2}^{L/2}\left(\frac{x^{2}}{2}-\frac{L^{2}}{8}\right)\frac{dy}{dx}\,dx,\\
\hat\sigma&=-\frac12\,\text{slope}=\int_{-L/2}^{L/2}\frac{6}{L^{3}}\left(\frac{L^{2}}{4}-x^{2}\right)\sigma\,dx=\int_0^{L}\frac{6\,u\,(L-u)}{L^{3}}\,\sigma\,du,\\
\hat\sigma_{\mathrm{centre}}&=\sigma_{\mathrm{aer}}\,\frac{w}{L}\left(\frac32-\frac{w^{2}}{2L^{2}}\right)\qquad(w<L).
\end{aligned}
$$

<a id="theory-10.28.2-p15"></a>
Here $\sigma$ is the total extinction. The molecular part changes slowly, so the same weights apply to the aerosol part. For $w=0.2$ km the last line gives $0.300\times0.852=0.256$ km⁻¹ at $L=0.3$ km and $0.300\times0.481=0.144$ at 0.6 km. The retrieval on 30 m bins gave 0.256 and 0.145. A boxcar would give $\sigma_{\mathrm{aer}}\,w/L$. The ratio of the two is $\tfrac32-w^{2}/(2L^{2})$, which tends to 1.5 for a very thin layer.

</details>

### The same window is not the same resolution

<a id="theory-10.28.2-p16"></a>
The backscatter comes from a ratio and needs no slope, so it can be kept sharp. That is tempting, and it is a trap. A lidar ratio is consistent only if extinction and backscatter have the same effective resolution [[7]](#iarlori "Iarlori et al. (2015) · pp. 5161–5162, §3.1, Fig. 5 · Wrong lidar ratio in a thin layer when extinction and backscatter differ in effective resolution."). Divide the smoothed extinction at the centre of our thin layer by three versions of the backscatter.

| Window | Backscatter as measured | Boxcar of the same length | Same weights as the slope |
| ---: | ---: | ---: | ---: |
| 60 m | 50.0 sr | 50.0 sr | 50.0 sr |
| 300 m | 42.7 sr | 64.0 sr | 50.6 sr |
| 600 m | 24.1 sr | 72.3 sr | 50.1 sr |

<a id="theory-10.28.2-p17"></a>
The true value is 50 sr everywhere in the layer. Backscatter left as measured gives too low a ratio. A 600 m window reports 24 sr, which [Section 10.27](elastic-lidar.md#theory-10.27.2-p3) listed for clean sea air (22 ± 13 sr), whatever the particles are. Just outside the layer it is worse. The smoothed extinction spills up to half a window beyond each edge, into air whose backscatter is zero, and the ratio there has no upper limit.

<a id="theory-10.28.2-p18"></a>
A boxcar of the same length gives too high a ratio. It is wider than the parabola, so it dilutes the backscatter more, and the ratio rises to 64 and 72 sr. For a very thin layer the limit is $1.5\,S$, here 75 sr. Away from the centre the same choice falls toward zero. With the 300 m window it is 4.5 sr where the smoothed backscatter is still about 5% of its peak.

<a id="theory-10.28.2-p19"></a>
Only the third column is right. Smooth the backscatter with the weights of [Equation 10.28.2.3](#theory-10.28.2-eq3), and the ratio at the centre returns to 50 sr to within about 1%. What remains comes from the 30 m grid, whose bins do not meet the edges of the layer. With the 300 m window the ratio stays between 49.6 and 50.6 sr across the layer and falls to 48.8 and 45.5 sr in the two outermost drawn bins on each side. Apart from that grid effect, the first two columns depend only on the layer’s thickness divided by the window, $w/L$, and the third is always 50. A 100 m layer through a 300 m window behaves like our 200 m layer through 600 m. If the lidar ratio changes inside the window, matched smoothing returns its backscatter-weighted mean, not the value at that height.

<a id="theory-10.28.2-p20"></a>
Matched weights do not repair an error that was already in the signal. The missed warming of Section 10.28.1, 0.090 km⁻¹ over 100 m, passes through a 300 m window as in [Equation 10.28.2.4](#theory-10.28.2-eq4), and $0.090\times0.481=0.043$ km⁻¹ is left at the peak. A leak of $\ell=0.3\%$ in the thin layer, where $R=6.2$, makes the matched lidar ratio read 35 sr at 2.98 km and 67 sr at 3.22 km where it should read 50. The leak also lowers the channel ratio, so the backscatter is 1.8% low and the centre reads 51.5 sr, not 50.6. The optical depth of the layer is unchanged.

<a id="theory-10.28.2-fig1"></a>
![Two stacked panels with height from 2.6 to 3.6 kilometres. In the first, a true layer between 3.0 and 3.2 kilometres has extinction 0.300 per kilometre; the retrieved peak is 0.300 for a 60 metre window (thick solid line), 0.256 for 300 metres (dotted) and 0.145 for 600 metres (thin dashed), and the wider curves spread well beyond the layer. In the second, the apparent lidar ratio for the 300 metre window is compared with a vertical line at the true 50 steradians: 43 at the centre, about 35 nearer the edges and off the scale at the layer edges with backscatter as measured (circles), 64 at the centre falling toward zero in the wings for a boxcar (squares), and 51 at the centre, between 49.6 and 50.6 across the layer and 45.5 at the outermost drawn points with the same weights (thick line).](../../images/raman-hsrl-lidar/thinlayer.svg)

<a id="theory-10.28.2-p21"></a>
**Figure 10.28.2.1.** The thin layer retrieved without noise from 30 m bins. In (a) a longer window lowers and widens the extinction, from a peak of 0.300 km⁻¹ at 60 m (thick solid) to 0.256 at 300 m (dotted) and 0.145 at 600 m (thin dashed), while the optical depth added over the whole curve stays 0.060. In (b), for the 300 m window, the lidar ratio depends on the backscatter it is divided by. As measured (circles), it gives 43 sr at the centre, about 35 sr nearer the edges, and no limit at the edges themselves. It dips because the smoothed extinction falls toward the edges while the backscatter does not. It rises again because the edge bins lie only partly inside the layer. A plain running mean (boxcar) of the same length (squares) gives 64 sr in the centre and far too little in the wings. The same weights as the slope (thick line) give 51 sr in the centre and 49.6 to 50.6 sr across the layer. Each curve is drawn only where its backscatter is at least about 5% of its peak. Calculated at 532 nm.

<a id="theory-10.28.2-p22"></a>
The same window length is therefore not the same resolution. Which product comes out sharper depends on the filters. For a fitted line against a boxcar it is the extinction, by a factor of 1.4. For other filters it can be the other way round, and published formulas for the effective resolution of derivative filters and of smoothing filters differ [[7]](#iarlori "Iarlori et al. (2015) · p. 5164, Eq. 14, and p. 5165, Eq. 20 · Effective resolution of derivative and smoothing filters of the same length."). Work out both before you divide.

<a id="theory-10.28.2-p23"></a>
The program below repeats the thin-layer test with NumPy alone. It forms the molecular signal in 30 m bins, already divided by its clean-air value, fits the slope and divides by the three backscatters. A fitted slope is a weighted sum of the steps between bin centres. So the weights act on the mean backscatter between centres, `between`, and their running sum, `kernel`, is [Equation 10.28.2.3](#theory-10.28.2-eq3) in steps. Ten bins give nine weights.

```python
import numpy as np

step = 0.030  # km, one range bin
height = 0.025 + step * np.arange(170)  # km, bin centres
edges = np.append(height - step / 2, height[-1] + step / 2)


def depth(z):
    """Return the optical depth of the thin layer below height z."""
    return 0.30 * np.clip(z - 3.0, 0.0, 0.2)


fine = edges[:-1, None] + (np.arange(300) + 0.5) / 300 * step
# Molecular channel over its clean-air value, averaged over each bin
log_signal = np.log(np.exp(-2 * depth(fine)).mean(axis=1))
backscatter = np.diff(depth(edges)) / step / 50.0  # km⁻¹ sr⁻¹, bin means
between = (backscatter[1:] + backscatter[:-1]) / 2  # centre to centre

print("window  extinction          lidar ratio (sr), backscatter")
print("   (m)      (km⁻¹)  column  as is  boxcar  same weights")
for count in (2, 10, 20):
    offset = (np.arange(count) - (count - 1) / 2) * step
    slope_weights = offset / (offset**2).sum()  # least-squares line
    kernel = -np.cumsum(slope_weights)[:-1] * step  # weights on extinction
    extinction = -np.convolve(log_signal, slope_weights[::-1], "valid") / 2
    centre = np.convolve(height, np.ones(count) / count, "valid")
    boxcar = np.convolve(backscatter, np.ones(count) / count, "valid")
    same = np.convolve(between, kernel, "valid")
    i = np.argmin(abs(centre - 3.1))  # middle of the layer
    as_is = np.interp(centre[i], height, backscatter)
    print(
        f"{count * 30:6d} {extinction[i]:11.3f} {extinction.sum() * step:7.3f}"
        f" {extinction[i] / as_is:6.1f} {extinction[i] / boxcar[i]:7.1f}"
        f" {extinction[i] / same[i]:13.1f}"
    )
```

```text
window  extinction          lidar ratio (sr), backscatter
   (m)      (km⁻¹)  column  as is  boxcar  same weights
    60       0.300   0.060   50.0    50.0          50.0
   300       0.256   0.060   42.7    64.0          50.6
   600       0.145   0.060   24.1    72.3          50.1
```

<a id="theory-10.28.2-p24"></a>
The columns agree with the two tables. For another layer change 3.0 and 0.2 in `depth` and the centre 3.1. A window is `count` × 30 m.

### What Particula supplies

<a id="theory-10.28.2-p25"></a>
Particula has no lidar model. It does not simulate a Raman or high-spectral-resolution channel, a molecular backscatter profile, an overlap function or a retrieval, and the calculations on this page are plain NumPy. It supplies the particle side. The Mie chain shown in [Section 10.27](elastic-lidar.md#theory-10.27.2-p23) gives the extinction and backscatter of a size distribution at any wavelength (divide Particula’s backscatter by $4\pi$, as there). For column A, with a refractive index of 1.45 + 0.005i at all wavelengths, it gives a lidar ratio of 69 sr at 355 nm against 57 sr at 532 nm, and for column B 80 against 71 sr. So a Raman lidar in the ultraviolet and an HSRL in the green should not report the same lidar ratio for the same haze. `particula.optics.molecular_column` gives the molecular optical depth of a layer of air, 0.111 at 532 nm and 0.592 at 355 nm for the whole atmosphere at sea-level pressure. It does not give a profile of molecular backscatter.

### What to report

<a id="theory-10.28.2-p26"></a>
Which additional signal separates aerosol scattering and extinction? A return from molecules alone, shifted in wavelength by nitrogen or sorted out by its Doppler width. Its slope gives extinction, and its ratio to the ordinary channel gives backscatter. Report these together.

- **Extinction and backscatter, each with its effective resolution** in height and its averaging time. For a fitted line it is 0.71 of the window, and for a plain average the whole window.
- **The lidar ratio only at matched resolution**, with both profiles smoothed by the same weights. Where the extinction is not well above its noise, give none.
- **The lowest height you trust.** For extinction it is where the overlap has stopped changing, which is higher than where it is nearly complete. Say how the column below was filled.
- **The assumed Ångström exponent**, for a Raman lidar. A wrong value costs about 4% in extinction for each unit.
- **The density profile used**, its source and its time, and for an HSRL the temperature used for the filter and how its leak of particle light was calibrated.
- **Optical depths of layers with clean air on both sides**, taken between heights at least half a window outside the layer. They need no slope and smoothing does not change them, but photon noise still limits them.

<a id="theory-10.28.2-p27"></a>
Even with the overlap corrected, the lowest 600 m, 30% of our column, is still filled in, and only the sun photometer checks it. At 3.1 km by day, a 300 m window and ten minutes leave ±0.42 km⁻¹ on a layer of 0.300 km⁻¹. Prefer night for extinction, and say when a profile was taken by day. The sun photometer works only by day, so a night profile is checked against the evening before or the morning after, and only if the haze has not changed. None of this tells you the shape of the particles. That needs the polarization of the return, which this section does not treat. For motion, follow the [Doppler shift](doppler-lidar-cloud-radar.md#theory-10.29.1). Which drops contribute most to the velocity we report?

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="hsrl"></a>
[1] R. Bambha, J. Garcia, I. Razenkov and E. Eloranta (2025). *High-Spectral-Resolution Lidar (HSRL) Instrument Handbook*. DOE/SC-ARM-TR-157. §§1.0–1.2, pp. 1–2, Table 1. §§2.1–2.2, p. 3. The handbook describes the retrieval in words and refers to equations it does not print, so the equations on this page are ours. Return to [the claim](#theory-10.28.1-p1), [the two line widths](#theory-10.28.1-p3), [the iodine filter](#theory-10.28.1-p4), [the claim](#theory-10.28.1-p5), [the claim](#theory-10.28.1-p25), [the full-overlap heights](#theory-10.28.1-p26), [why the signal is weak](#theory-10.28.2-p1) or [photon noise](#theory-10.28.2-p2).

<a id="rl"></a>
[2] R. K. Newsom, D. Chand and R. Bambha (2026). *Raman Lidar (RL) Instrument Handbook*. DOE/SC-ARM-TR-038. We read the theory of operation, the channel table, the specifications and §§5.3 and 5.5 in part. The narrow-field overlap is printed there with a stray minus sign, and [6] confirms about 4 km. Return to [the nitrogen line](#theory-10.28.1-p2), [the full-overlap heights](#theory-10.28.1-p26) or [why the signal is weak](#theory-10.28.2-p1).

<a id="ansmann"></a>
[3] A. Ansmann, U. Wandinger, M. Riebesell, C. Weitkamp and W. Michaelis (1992). Independent measurement of extinction and backscatter profiles in cirrus clouds by using a combined Raman elastic-backscatter lidar. *Applied Optics* 31, 7113–7131. [doi:10.1364/AO.31.007113](https://doi.org/10.1364/AO.31.007113). We read pp. 7113–7115. P. 7115, Eqs. 1–3. The instrument described sends 308 nm, not 355 nm, so we cite it for the method. We did not read the page with its backscatter equation. Return to [the nitrogen line](#theory-10.28.1-p2), [the Raman extinction equation](#theory-10.28.1-p17), [the assumed exponent](#theory-10.28.1-p18) or [the claim](#theory-10.28.1-p20).

<a id="piironen"></a>
[4] P. Piironen (1994). *A high spectral resolution lidar based on an iodine absorption filter*. PhD thesis, University of Joensuu. We read a summary of the section “Iodine absorption filter” of the [web edition](https://lidar.ssec.wisc.edu/papers/pp_thes/node15.htm), which has no page numbers. Its numbers are for a 43 cm cell in an earlier instrument. Return to [the iodine filter](#theory-10.28.1-p4).

<a id="veselovskii"></a>
[5] I. Veselovskii, D. N. Whiteman, M. Korenskiy, A. Suvorina and D. Pérez-Ramírez (2015). Use of rotational Raman measurements in multiwavelength aerosol lidar for evaluation of particle backscattering and extinction. *Atmospheric Measurement Techniques* 8, 4111–4122. [doi:10.5194/amt-8-4111-2015](https://doi.org/10.5194/amt-8-4111-2015). We read p. 4111 and §3 with Table 2. Return to [the size of the assumption](#theory-10.28.1-p19).

<a id="fex"></a>
[6] D. Chand, R. Newsom, R. Bambha, E. Cromwell, T. Thorsen and J. Comstock (2023). *Aerosol and Cloud Optical Properties from the ARM Raman Lidars: The Feature Detection and Extinction (FEX) Value-Added Product*. DOE/SC-ARM-TR-224. [Copy at ARM](https://www.arm.gov/publications/tech_reports/doe-sc-arm-tr-224.pdf). We read parts of §§2–3. Return to [the outside inputs](#theory-10.28.1-p21) or [the full-overlap heights](#theory-10.28.1-p26).

<a id="iarlori"></a>
[7] M. Iarlori, F. Madonna, V. Rizi, T. Trickl and A. Amodeo (2015). Effective resolution concepts for lidar observations. *Atmospheric Measurement Techniques* 8, 5157–5176. [doi:10.5194/amt-8-5157-2015](https://doi.org/10.5194/amt-8-5157-2015). §3.1, pp. 5161–5162, Fig. 5. P. 5164, Eq. 14. P. 5165, Eq. 20. Return to [effective resolution](#theory-10.28.2-p13), [matched resolution](#theory-10.28.2-p16) or [filter formulas](#theory-10.28.2-p22).
