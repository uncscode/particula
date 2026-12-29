---
theorySection: true
theorySymbols:
  σ: local-optical-coefficient@theory-10.24.1-p1
  A: local-area@theory-10.24.1-p3
  V: local-air-volume@theory-10.24.1-p3
  I: local-transmitted-light@theory-10.24.1-p3
  t: local-time@theory-10.24.1-p3
  τ: local-absorption-depth@theory-10.24.1-p5
  J: local-diffuse-light-stream@theory-10.24.1-p10
  x: local-relative-depth-in-filter@theory-10.24.1-p10
  a: local-absorption-depth-in-diffuse-light@theory-10.24.1-p10
  s: local-backscatter-depth-in-filter@theory-10.24.1-p10
  y: local-combined-depth@theory-10.24.1-p11
  η: local-filter-enhancement@theory-10.24.1-p9
  f: local-loading-function@theory-10.24.1-p15
  K: local-response-factor@theory-10.24.1-p16
  u: local-uncertainty-limit@theory-10.24.1-p25
  r: local-scattering-to-absorption-ratio@theory-10.24.1-p24
  ω: local-single-scattering-albedo@theory-10.24.1-p2
  k: local-aethalometer-loading-parameter@theory-10.24.1-p34
  M: local-equivalent-black-carbon-mass@theory-10.24.1-p37
  α: local-mass-absorption-cross-section@theory-10.24.1-p37
  p: local-pressure@theory-10.24.2-p2
  P: local-modulated-laser-power@theory-10.24.2-p2
  Q: local-resonator-quality-factor@theory-10.24.2-p2
  ν: local-resonance-frequency@theory-10.24.2-p2
  γ: local-heat-capacity-ratio@theory-10.24.2-p2
  π: local-circle-constant@theory-10.24.2-p2
  E: local-stored-sound-energy@theory-10.24.2-p6
  L: local-tube-length@theory-10.24.2-p5
  ρ: local-gas-density@theory-10.24.2-p6
  c: local-speed-of-sound@theory-10.24.2-p6
  S: local-microphone-signal@theory-10.24.2-p10
  B: local-cell-calibration-constant@theory-10.24.2-p10
  n: local-gas-molecule-number-density@theory-10.24.2-p15
  C: local-gas-absorption-cross-section@theory-10.24.2-p15
  φ: local-latent-share@theory-10.24.2-p24
  ε: local-vapor-expansion-ratio@theory-10.24.2-p24
  Λ: local-latent-heat@theory-10.24.2-p24
  R: local-specific-gas-constant@theory-10.24.2-p24
  T: local-gas-temperature@theory-10.24.2-p24
  λ: local-wavelength@theory-10.24.2-p17
  D: diameter@theory-10.24.2-p31
  q: local-absorbed-power-per-particle@theory-10.24.2-p25
description: Calculate how much a filter photometer overstates light absorption, how scattering and loading corrections work, and how gases and humidity change a photoacoustic reading.
---

# 10.24 Filter absorption and photoacoustic measurements

<a id="theory-10.24"></a>
<a id="theory-10.24-fig1"></a>
![The same soot and bright particles measured in two ways. On the left they sit in a white fiber filter. One light path bends at the fibers, passes through several soot particles and reaches the detector weak, while a bright particle turns another path back. On the right they float in a pulsed laser beam between two walls, where heated soot and gas molecules make sound for a microphone. Bars below share a scale with a dashed line for the true absorption. The filter bar is the raw attenuation, before any correction, on a clean filter at an albedo of 0.90. It stands about two and a half times as high as the line, from fiber bounces and bright particles. The sound bar, with 10 ppb of nitrogen dioxide above background in green light at 532 nm, stands about a fifth too high.](../../images/filter-absorption/toc.svg)

<a id="theory-10.24-p1"></a>
When is attenuation a poor estimate of absorption? On a filter, almost always, until it is corrected. *Attenuation* is all the light that fails to get through, whatever the reason. The *absorption coefficient* is only the share that particles absorb in a metre of air, and the *scattering coefficient* is the share they turn aside. Take soot-like particles that absorb 16.8 Mm⁻¹ of green light (inverse megametres, $10^{-6}$ m⁻¹). On a clean white filter, light bounces between the fibers and meets the same soot again. Using the spot area the instrument assumes, we get a *raw attenuation* 2.2 times the absorption. Bright particles that absorb nothing raise it further, to 2.5 times in the case drawn above. As the filter darkens the raw value falls, although the air has not changed. Corrections undo most of this, but they fail when nearly all the lost light is scattered. A photoacoustic cell avoids the filter and hears the heat that floating particles give to the air. It has its own faults. For this amount of soot, ten parts per billion of nitrogen dioxide above background raise the reading by about 22% in green light and up to 77% in violet. Evaporating water lowers it.

## Knowledge graph

<a id="theory-10.24-fig2"></a>
<img src="../../images/filter-absorption/graph.svg" width="440" alt="A map asking when dimming misleads. Four things in the air sit at the top: bright scattering, particle absorption of 16.8 inverse megametres at 530 nm, evaporating water or a volatile coating, and a gas that absorbs. Scattering and absorption both dim the beam through a filter. For soot alone, the raw attenuation falls from 37 on a clean spot to 30 on a darker one. After the loading function, absorption supplies 87% of the instrument reading at albedo 0.90 and 50% at 0.984. In the sound branch, pulses of light heat particles and a microphone listens, and scattered light is silent. As a share of the particle signal, ten ppb of nitrogen dioxide above background adds up to 77% at 405 nm and 22% at 532 nm, and evaporation takes heat away. Filter corrections undo the darkening once, which the bars already include, then subtract a share of the measured scattering and divide by a constant. Divide each microphone signal by its own laser power, subtract the filtered-air signal per watt from the sample signal per watt, then divide by the calibration constant B. A note under the sound says low if damp, dry below 30% relative humidity. A card named One absorption, two biases holds a table of what biases each raw signal. More scattering raises the raw attenuation and leaves the sound reading the same. A darker spot lowers the raw attenuation. Nitrogen dioxide raises the sound and barely moves the filter. Evaporating water or a volatile coating lowers the sound, and its effect on the filter is outside this calculation. A tinted strip below the table asks which change makes the gap grow. At the bottom, an assumed cross section reports 1.3 micrograms per cubic metre of equivalent black carbon at 880 nm where 2.6 are present." />

<a id="theory-10.24-p2"></a>
Follow the arrows down from four things in the air. On the left is the filter. Absorbing particles dim the beam, and bright particles dim it too. The raw attenuation falls as the spot darkens. A loading function allows for that and turns the raw attenuation into what we call the *instrument reading*. The bars show how much of the reading comes from absorption. The *single-scattering albedo* is the scattered share of all the light that the particles remove. At an albedo of 0.90, absorption supplies 87% of the reading, and at 0.984 about half. The bars already include the loading step, so of the corrections listed below them only the scattering and the absorption response factor 1.22 remain. The scattering comes down the outer arrow from a separate instrument, so an error in a [nephelometer](nephelometers.md) becomes an error in absorption.

<a id="theory-10.24-p3"></a>
On the right is sound. Absorbed light becomes heat, and heat becomes sound, so bright particles drop out. Gas molecules that absorb the laser’s color add heat that the microphone cannot tell from soot. The bars assume 10 ppb of nitrogen dioxide in the sample and none in the background. Equal amounts cancel. Evaporating water or a volatile coating carries heat away. A gas of known absorption sets the scale, which is the outer arrow on this side.

<a id="theory-10.24-p5"></a>
The branches meet in the card. Its table shows what biases each raw signal. Match the wavelength, temperature and pressure first. Then compare the difference between the two *corrected* absorption estimates with both uncertainties. To narrow down the cause, look for a gap that changes with scattering, humidity or gas concentration. The last arrow divides absorption by an assumed cross section, the absorbing area of a gram of carbon, to get a mass. In our example it reports half of what is there. The table below follows the same soot at two wavelengths. It absorbs 16.8 Mm⁻¹ in green light at 530 nm and 20.2 Mm⁻¹ in violet light at 405 nm. Transmittance is the share of its clean-spot light that a filter still passes.

| Change in the air or the instrument | Filter, raw attenuation at 530 nm, assumed spot area | Photoacoustic reading |
| --- | --- | --- |
| Bright particles added beside the soot, to an albedo of 0.98 | Rises on a clean filter, 36.9 to 66.1 Mm⁻¹ | No change, to first order |
| Filter darkens to 70% transmittance, soot alone | Falls, 36.9 to 30.2 Mm⁻¹ | Has no filter |
| 10 parts per billion (ppb) of nitrogen dioxide (NO₂) above background, photoacoustic cell at 405 nm | Nearly no change at any color | Rises from 20.2 to as much as 35.7 Mm⁻¹ |
| Water or a volatile coating evaporates in the beam | Outside this calculation | Falls |

<a id="theory-10.24-p4"></a>
We take the filter first, because its reading is the easier one to define and the harder one to interpret.

<a id="theory-10.24.1"></a>
## 10.24.1 Spot attenuation and loading

<a id="theory-10.24.1-p1"></a>
Fix the particles. The soot-like group has 2000 particles in each cubic centimetre, a [median diameter](../properties/modes-moments.md) of 0.08 µm and a geometric standard deviation of 1.6. We give it a complex refractive index of $1.95+0.79i$ at every wavelength, where the imaginary part makes it [absorb](../optics/cross-sections.md#theory-8.1.1). The absorption coefficient $\sigma_{\mathrm{ap}}$ is the total absorption cross section of the particles in a cubic metre of air, in m⁻¹. The scattering coefficient $\sigma_{\mathrm{sp}}$ is the same sum for scattering, and the two add up to [extinction](../optics/population-extinction.md#theory-8.3.1). At 530 nm this group absorbs 16.8 Mm⁻¹ and scatters 7.4. We chose a density of 1800 kg m⁻³, which makes the soot mass 2.61 µg m⁻³. All coefficients in this section refer to air at 20 °C and 1 atm unless we say otherwise. These are chosen spheres. Real soot is made of small beads joined into branching clusters, so treat the numbers as a worked example and not as properties of soot.

<a id="theory-10.24.1-p2"></a>
Beside it we add bright particles that absorb nothing, with a median diameter of 0.20 µm, the same width and an index of 1.53. They are the fine mode of [Section 10.23](nephelometers.md#theory-10.23.1-p1). A thousand per cubic centimetre scatter 88.8 Mm⁻¹ at 530 nm. The two kinds stay separate particles. That matters, because a clear coating *on* soot can change how much the soot absorbs. Lewis and colleagues cite experiments and calculations in which it absorbs more [[1]](#lewis "Lewis et al. (2009) · p. 8956, §4 · Clear coatings around a carbon core found to enhance absorption."). The single-scattering albedo $\omega=\sigma_{\mathrm{sp}}/(\sigma_{\mathrm{sp}}+\sigma_{\mathrm{ap}})$ is the scattered share of the extinction. The soot alone has $\omega=0.31$. Adding bright particles raises it toward 1 while $\sigma_{\mathrm{ap}}$ stays fixed.

### What does the filter measure?

<a id="theory-10.24.1-p3"></a>
A filter photometer draws air through a white filter and collects the particles on a small spot. A lamp shines on one side and a detector sits on the other. Let $A$ be the area of the spot in m², $V$ the volume of air drawn since the spot was clean in m³ and $\dot V$ the volume flow in m³ s⁻¹. The light that gets through is $I$. A clean reference spot corrects for drift of the lamp. The transmittance $\mathrm{Tr}$ is $I$ divided by its value for the clean spot, so it starts at 1 and falls as the spot darkens. During a time step $\Delta t$ it falls from $\mathrm{Tr}_1$ to $\mathrm{Tr}_2$. The attenuation coefficient, our raw attenuation, is [[2]](#bond "Bond, Anderson & Campbell (1999) · p. 585, Eq. 2 · Uncorrected coefficient from spot area, air volume and the ratio of two transmitted intensities.")

<a id="theory-10.24.1-eq1"></a>
[Equation 10.24.1.1](#theory-10.24.1-eq1)

$$
\sigma_{\mathrm{atn}}=\frac{A}{\dot V\,\Delta t}\,\ln\frac{\mathrm{Tr}_1}{\mathrm{Tr}_2} .
$$

<a id="theory-10.24.1-p4"></a>
Picture the air as a column standing on the spot. In time $\Delta t$ a length $\dot V\Delta t/A$ of it passes through. The particles in that length are pressed onto the filter, and the logarithm says how much light they removed. If they removed it only by absorbing, once, as they did in the air, $\sigma_{\mathrm{atn}}$ would equal $\sigma_{\mathrm{ap}}$. Area and flow enter directly. A flow meter that reads 5% high makes the coefficient 5% low.

<details class="theory-proof">
<summary>Show full derivation · From a column of air to a dark spot</summary>

<a id="theory-10.24.1-p5"></a>
Assume that the filter catches every particle, that the spot is uniform, and that the deposited particles absorb as they did in the air. Assume also that light passes straight through once and nothing scatters. In a short time $dt$ the volume $\dot V\,dt$ passes the spot. It came from a column of length $\dot V\,dt/A$. The absorption depth $\tau$ of that column, a pure number, is its coefficient times its length. Pressing the column flat does not change the absorbing area above each square metre of the spot.

<a id="theory-10.24.1-eq2" tabindex="-1"></a>
[Equation 10.24.1.2](#theory-10.24.1-eq2) · An ideal spot obeys Beer–Lambert

$$
\begin{aligned}
d\tau&=\sigma_{\mathrm{ap}}\,\frac{\dot V}{A}\,dt,\qquad \frac{dI}{I}=-d\tau,\\
\ln\frac{1}{\mathrm{Tr}}&=\tau=\frac1A\int_0^{t}\sigma_{\mathrm{ap}}\,\dot V\,dt',\\
\sigma_{\mathrm{ap}}&=\frac{A}{\dot V}\,\frac{d}{dt}\ln\frac1{\mathrm{Tr}}\qquad\text{(ideal spot only)} .
\end{aligned}
$$

<a id="theory-10.24.1-p6"></a>
Check the units. Square metres divided by cubic metres per second, times one over seconds, leaves m⁻¹. Replacing the derivative by a finite step gives [Equation 10.24.1.1](#theory-10.24.1-eq1). The step form belongs to the air drawn during that step. The total $\ln(1/\mathrm{Tr})\,A/V$ is an average since the spot was clean. A real instrument measures the right-hand side of the last line. Calling the result absorption uses every assumption at the top.

</details>

<a id="theory-10.24.1-p7"></a>
The spot area must be the one the calibration used, even if a ruler disagrees. The Particle Soot Absorption Photometer (PSAP), a widely used design, computes with a spot of 17.83 mm² in its firmware. The spot on the unit that served as the manufacturer’s reference is 5.1 mm across, or 20.43 mm² [[2]](#bond "Bond, Anderson & Campbell (1999) · pp. 585–586, Eq. 6 · Firmware spot area, the 5.1 mm reference diameter and the spot factor."). The calibration below absorbs that difference, so we use 17.83 mm² with it. We use this assumed area for PSAP raw attenuation unless we explicitly recalculate it with the measured area. If your spot is not 5.1 mm across, multiply 17.83 mm² by (its diameter ÷ 5.1 mm)².

<a id="theory-10.24.1-p46"></a>
Use scattering at the filter’s wavelength and report both coefficients at the same temperature and pressure. At fixed pressure, converting a coefficient from 0 °C to 20 °C multiplies it by $273.15/293.15=0.932$ because the same parcel of air expands. The ARM (Atmospheric Radiation Measurement) program, for example, reports its filter photometer data at 0 °C and 1 atm [[3]](#psap "Springston et al. (2025) · §§3–4, PDF pp. 8–11 · Nominal flow, filter change limit, size of the scattering correction and reporting conditions.").

### Why is the attenuation too large?

<a id="theory-10.24.1-p8"></a>
A white filter is bright because it scatters light many times. That breaks the picture of one straight pass, in three ways.

<a id="theory-10.24.1-p9"></a>
First, light that bounces between fibers crosses the dark deposit several times, and each crossing removes some. The filter multiplies the absorption. We call the number of times it counts a small absorption the *enhancement* $\eta$. A value of 1 would mean no extra crossings. The calibration below makes it 2.18 on a clean spot, using the area that the firmware assumes. With the measured area it is $2.18\times20.43/17.83=2.50$. (That matches the 2.5 of the opening picture only by chance. There, bright particles raised 2.2 to 2.5.) Second, a bright particle sends some light back toward the lamp. It absorbs nothing, but less light arrives at the detector, and the detector knows only that. Third, as soot builds up, the longest and most crooked paths are the first to go dark. Those paths caused the multiplication, so it weakens. New soot on a dark spot counts for less than the same soot on a clean one. The first two effects raise the reading, and the third lowers it with time. A simple model, in the derivation below, shows all three.

<details class="theory-proof">
<summary>Show full derivation · Two streams of light in a scattering layer</summary>

<a id="theory-10.24.1-p10"></a>
Treat the loaded filter as a uniform layer lit by diffuse light. Let $x$ run from 0 at the lamp side to 1 at the detector side. A stream $J_+$ travels toward the detector and $J_-$ travels back. Across the whole layer the absorption depth is $a$ and the backscatter depth is $s$, both without units. Diffuse light takes slanted paths that average twice the thickness, so $a=2\tau$, with $\tau$ from [Equation 10.24.1.2](#theory-10.24.1-eq2). Each stream loses light to absorption and to the other stream, and gains what the other loses by scattering.

<a id="theory-10.24.1-eq3" tabindex="-1"></a>
[Equation 10.24.1.3](#theory-10.24.1-eq3) · Two streams exchange light

$$
\begin{aligned}
\frac{dJ_+}{dx}&=-(a+s)J_++s\,J_-,\\
-\frac{dJ_-}{dx}&=-(a+s)J_-+s\,J_+ .
\end{aligned}
$$

<a id="theory-10.24.1-p11"></a>
No light enters from the detector side, so $J_-(1)=0$. Solve the pair and form the transmitted share $J_+(1)/J_+(0)$. With $y=\sqrt{a(a+2s)}$,

<a id="theory-10.24.1-eq4" tabindex="-1"></a>
[Equation 10.24.1.4](#theory-10.24.1-eq4) · Light that reaches the detector

$$
\frac{J_+(0)}{J_+(1)}=\cosh y+(s+a)\,\frac{\sinh y}{y} .
$$

<a id="theory-10.24.1-p12"></a>
Expand for a little absorption. Then $y^2\approx2as$, $\cosh y\approx1+as$ and $\sinh y/y\approx1+as/3$. The right side becomes $1+s+a(1+s+s^2/3)$. In this layer the enhancement $\eta$ is the attenuation gained per unit of true absorption depth $\tau$, and $\eta_0$ is its value without load. Without absorption the right side is simply $1+s$, which gives the response to added backscatter. The transmittance of a filter is this transmitted share divided by its clean value, so the clean layer cancels in the slope. For absorption alone $\eta$ is then $\sigma_{\mathrm{atn}}/\sigma_{\mathrm{ap}}$, computed with the true spot area.

<a id="theory-10.24.1-eq5" tabindex="-1"></a>
[Equation 10.24.1.5](#theory-10.24.1-eq5) · Response to absorption and to backscatter

$$
\begin{aligned}
\eta_0&=\left.\frac{d}{d\tau}\ln\frac{J_+(0)}{J_+(1)}\right|_{\tau\to0}
=\frac{2\left(1+s+s^2/3\right)}{1+s},\\
\left.\frac{d}{ds}\ln\frac{J_+(0)}{J_+(1)}\right|_{a=0}&=\frac{1}{1+s} .
\end{aligned}
$$

<a id="theory-10.24.1-p13"></a>
Take a layer with $s=10$ as an illustration. A little absorption counts $\eta_0=8.1$ times. A unit of backscatter depth counts only 0.09, because the filter has already scrambled the light. Both are positive, and absorption counts far more. Now load the layer. The local enhancement falls from 8.1 on a clean layer to 7.1, 6.4 and 4.2 at $\tau=0.05$, 0.1 and 0.5. With no scattering in the layer, $s=0$, the enhancement is 2 at every loading, from the slanted paths alone. So the loading effect needs scattering and absorption together.

<a id="theory-10.24.1-p14"></a>
The layer explains the signs. It does not predict an instrument, and its 8.1 is not the enhancement of any real filter. Real particles collect mostly near the front, penetrate to depths that depend on their size, and send much of their scattered light forward. For real filters the size of each effect comes from calibration.

</details>

### Correct a reading

<a id="theory-10.24.1-p15"></a>
A calibration gives each effect its own number. Loading comes first. Multiply the raw attenuation by a loading function $f(\mathrm{Tr})$, which has no units and rises as the spot darkens. The PSAP firmware uses [[2]](#bond "Bond, Anderson & Campbell (1999) · p. 585, Eq. 3 · Firmware loading function, valid for transmittance above 0.7.")

<a id="theory-10.24.1-eq6"></a>
[Equation 10.24.1.6](#theory-10.24.1-eq6)

$$
f(\mathrm{Tr})=\frac{1}{1.0796\,\mathrm{Tr}+0.71},\qquad
\sigma_{\mathrm{rd}}=f(\mathrm{Tr})\,\sigma_{\mathrm{atn}}\qquad\text{for }\mathrm{Tr}>0.7 .
$$

<a id="theory-10.24.1-p47"></a>
On a clean spot $f$ is 0.56, not 1. The function already allows for part of the enhancement. Its rise to 0.68 at $\mathrm{Tr}=0.7$ is the loading correction. (We always write $f$ with its argument, since [Section 10.23](nephelometers.md#theory-10.23.2-p2) used $f(\mathrm{RH})$ for something else.)

<a id="theory-10.24.1-p16"></a>
We call $\sigma_{\mathrm{rd}}$ the instrument reading, because it is what this instrument displays. The raw attenuation $\sigma_{\mathrm{atn}}$ comes before it, and the absorption $\sigma_{\mathrm{ap}}$ after one more step. Bond, Anderson and Campbell then compared instrument readings with particles of known absorption. They found that the instrument reading contains the true absorption times a factor $K_2$ and a small share $K_1$ of the scattering. The first line below is that statement turned around, which is the correction. The second runs forward and predicts the raw attenuation [[2]](#bond "Bond, Anderson & Campbell (1999) · p. 596, Eq. 12 · Correction for scattering and absorption response, with K1 = 0.02 ± 0.02 and K2 = 1.22 ± 0.20.")

<a id="theory-10.24.1-eq7"></a>
[Equation 10.24.1.7](#theory-10.24.1-eq7)

$$
\begin{aligned}
\sigma_{\mathrm{ap}}&=\frac{\sigma_{\mathrm{rd}}-K_1\,\sigma_{\mathrm{sp}}}{K_2},\qquad
K_1=0.02\pm0.02,\quad K_2=1.22\pm0.20,\\
\sigma_{\mathrm{atn}}&=\frac{K_2\,\sigma_{\mathrm{ap}}+K_1\,\sigma_{\mathrm{sp}}}{f(\mathrm{Tr})} .
\end{aligned}
$$

<a id="theory-10.24.1-p17"></a>
The ± values are 95% limits. For $K_2$ the fit itself gave ±0.11, and the authors widened it to ±0.20 by judgment for atmospheric particles [[2]](#bond "Bond, Anderson & Campbell (1999) · p. 593, Table 4, and p. 596 · Fitted uncertainty of K2 and the wider value adopted."). We leave out the small noise and slope terms of the original. The constants were fitted to absorption at 550 nm, and we apply them at 530 nm. Davies and colleagues point out that there is no empirical basis for using them across the visible spectrum [[4]](#davies19 "Davies et al. (2019) · p. 3420, Eqs. 3–5 · Correction derived at 550 nm, without an empirical basis at other visible wavelengths.").

<a id="theory-10.24.1-p48"></a>
Put in the soot alone on a clean spot, where $f(1)=0.559$. The forward line gives $(1.22\times16.8+0.02\times7.4)/0.559=36.9$ Mm⁻¹. Absorption by itself enters $\eta=K_2/f(1)=2.18$ times, so $K_2$ is not the whole enhancement.

<a id="theory-10.24.1-p56"></a>
Many instruments already apply $f(\mathrm{Tr})$. Apply it a second time to a clean spot and the instrument reading is nearly halved. Check the file metadata before using the original Bond recipe below. Steps 3 and 4 assume that the spot area and volume flow have already been checked. For a firmware value based on the reference spot, multiply by (measured diameter ÷ 5.1 mm)² if that adjustment is still needed. Apply any outstanding flow correction before subtracting scattering. Use volume flow at the same temperature and pressure as the scattering measurement.

| If your file contains | Where to start |
| --- | --- |
| Two transmittances and the elapsed time | Step 1, with the spot area and flow |
| Raw attenuation and transmittance | Check spot and flow, then start at step 3 |
| Instrument reading after loading correction | Check spot and flow, then start at step 4 |
| Corrected absorption | Stop. Check the calibration and reporting conditions before comparing instruments. |

<a id="theory-10.24.1-p18"></a>
Try one record by hand. Air with $\omega=0.90$ scatters 151.1 Mm⁻¹ at 530 nm. The flow is 1.0 L min⁻¹ at 20 °C and 1 atm, the same conditions used for scattering. In 220 s the transmittance falls from 0.7050 to 0.7000.

1. Divide area by flow. 17.83 mm² over 1.0 L min⁻¹ is 1.070 s m⁻¹.
2. Take the logarithm. $\ln(0.7050/0.7000)=0.007117$. Then $\sigma_{\mathrm{atn}}=1.070\times0.007117/220\approx3.46\times10^{-5}$ m⁻¹, or 34.6 Mm⁻¹.
3. Correct for loading. At the middle, $\mathrm{Tr}=0.7025$ and $f(\mathrm{Tr})=0.681$, so $\sigma_{\mathrm{rd}}=23.6$ Mm⁻¹.
4. Subtract the scattering share, $0.02\times151.1=3.0$ Mm⁻¹. That leaves 20.5.
5. Divide by 1.22. The answer is 16.8 Mm⁻¹, half the raw attenuation.

<a id="theory-10.24.1-p54"></a>
The steps carry unrounded values, so the last printed digit can differ by one.

### Calculate the sample and the readings

<a id="theory-10.24.1-p19"></a>
Run this first program, then keep the session open, because the next two reuse its variables. All three together take a few seconds. It finds the particles’ absorption at five wavelengths, then adds bright particles at 530 nm. The numbers of bright particles were chosen to land on the round albedos in the last column.

```python
import numpy as np
from particula import optics


def lognormal_mode(number_concentration, median_diameter, geometric_std):
    """Return diameters (m) and the number in each size step (m⁻³)."""
    deviations = np.linspace(-5, 6, 401)  # in units of ln(geometric_std)
    diameter = median_diameter * geometric_std**deviations
    share = np.exp(-(deviations**2) / 2)
    return diameter, number_concentration * share / share.sum()


def mode_optics(mode, refractive_index, wavelength):
    """Return absorption and scattering coefficients, in m⁻¹."""
    diameter, number = mode
    radius = diameter / 2  # the Mie functions take a radius
    efficiencies = optics.get_mie_efficiencies(
        radius, wavelength, refractive_index
    )
    areas = optics.get_cross_sections(efficiencies, radius)  # m²
    total = optics.get_population_optics(areas, efficiencies.asymmetry, number)
    return total.absorption, total.scattering


soot_mode = lognormal_mode(2000e6, 0.08e-6, 1.6)  # m⁻³, m, -
soot_index = 1.95 + 0.79j  # positive imaginary part absorbs
bright_mode = lognormal_mode(1000e6, 0.20e-6, 1.6)

diameter, number = soot_mode
soot_density = 1800  # kg/m³, assumed
soot_mass = soot_density * (np.pi / 6 * diameter**3 * number).sum()  # kg/m³
print(f"soot mass: {soot_mass * 1e9:.2f} µg/m³")
print("wavelength (nm) | absorption (Mm⁻¹) | per mass (m²/g)")
for wavelength in (405e-9, 530e-9, 532e-9, 870e-9, 880e-9):
    absorbed, _ = mode_optics(soot_mode, soot_index, wavelength)
    per_mass = absorbed / soot_mass / 1000  # m²/g
    print(
        f"{wavelength * 1e9:.0f} | {absorbed * 1e6:.2f} | {per_mass:.2f}"
    )

absorption, soot_scattering = mode_optics(soot_mode, soot_index, 530e-9)
_, bright_scattering = mode_optics(bright_mode, 1.53, 530e-9)

samples = {}  # albedo: total scattering, m⁻¹
print("bright particles (cm⁻³) | absorption, scattering (Mm⁻¹) | albedo")
# cm⁻³, chosen to give albedos of 0.50, 0.80, 0.90, 0.95 and 0.98
for bright_number in (0, 105, 672, 1617, 3507, 9177):
    scattering = soot_scattering + bright_number / 1000 * bright_scattering
    albedo = scattering / (scattering + absorption)
    samples[round(float(albedo), 2)] = scattering
    print(
        f"{bright_number} | {absorption * 1e6:.1f}, "
        f"{scattering * 1e6:.1f} | {albedo:.2f}"
    )
```

```text
soot mass: 2.61 µg/m³
wavelength (nm) | absorption (Mm⁻¹) | per mass (m²/g)
405 | 20.16 | 7.73
530 | 16.79 | 6.44
532 | 16.74 | 6.42
870 | 10.23 | 3.92
880 | 10.10 | 3.87
bright particles (cm⁻³) | absorption, scattering (Mm⁻¹) | albedo
0 | 16.8, 7.4 | 0.31
105 | 16.8, 16.8 | 0.50
672 | 16.8, 67.1 | 0.80
1617 | 16.8, 151.1 | 0.90
3507 | 16.8, 319.0 | 0.95
9177 | 16.8, 822.7 | 0.98
```

<a id="theory-10.24.1-p20"></a>
The first column of the lower table is the number of bright particles. Absorption stays at 16.8 Mm⁻¹ in every row. The last row needs 823 Mm⁻¹ of scattering, which is very thick haze or smoke. Read the rows as a sweep of the albedo. Halving every concentration halves both coefficients and leaves the albedo alone.

<a id="theory-10.24.1-p21"></a>
**Try this.** Before you run it, predict what larger soot does to absorption per gram. Change the soot’s median diameter from `0.08e-6` to `0.16e-6`, rerun the first program and look at the 530 nm row. The mass rises eightfold, to 20.86 µg m⁻³. Absorption at 530 nm rises only 5.6 times, to 93.58 Mm⁻¹, so the value per mass drops from 6.44 to 4.49 m² g⁻¹. The inside of a larger sphere sits partly in the shade. The albedos in the lower table shift too, because the soot changed and the bright particles did not. Restore 0.08 and rerun.

<a id="theory-10.24.1-p22"></a>
Particula has no function that corrects a filter measurement, so the second program writes the published equations out. It builds the raw attenuation that this calibration implies and then corrects it. Forward and backward use the same equations, so getting 16.8 back is guaranteed and tests nothing. What the program can show is how large each term is, and what happens when the constant used in the correction differs from the one that made the reading. The middle columns do that. The raw attenuation is always made with $K_1=0.02$, then corrected with 0, 0.02 and 0.04, the center and ends of its stated range. The last column corrects the same record with a second published scheme, Virkkula’s, which we [come to below](#theory-10.24.1-p33).

```python
scattering_response = 0.02  # K1
absorption_response = 1.22  # K2
firmware_area = 17.83e-6  # m², the spot the firmware assumes
measured_area = 20.43e-6  # m², the reference unit's 5.1 mm circle
flow = 1.0e-3 / 60  # m³/s, 1.0 L/min
spot_transmittance = 0.7  # Tr at which the corrections are compared


def loading_factor(transmittance):
    """Return f(Tr), which lowers the raw attenuation."""
    return 1 / (1.0796 * transmittance + 0.71)


def attenuation(scattering, transmittance):
    """Return the raw attenuation coefficient, in m⁻¹."""
    response = (
        absorption_response * absorption + scattering_response * scattering
    )
    return response / loading_factor(transmittance)


def corrected(raw, scattering, transmittance, k1=0.02, k2=1.22):
    """Return the absorption coefficient after Bond et al., in m⁻¹."""
    reading = loading_factor(transmittance) * raw
    return (reading - k1 * scattering) / k2


def corrected_second(raw, scattering, transmittance):
    """Apply the 530 nm constants attributed to Virkkula (2010)."""
    raw = raw * measured_area / firmware_area  # this scheme uses the true spot
    estimate = 0.4 * raw
    for _ in range(50):  # the correction needs the albedo it helps to find
        albedo = scattering / (scattering + estimate)
        slope = -0.640 * (1.17 - 0.71 * albedo)
        factor = 0.358 + slope * np.log(transmittance)
        estimate = factor * raw - 0.017 * scattering
    return estimate


print("albedo | raw at Tr = 1, 0.7, 0.5 (Mm⁻¹) | hours to Tr = 0.7")
steps = np.linspace(0.7, 1.0, 3001)
for albedo, scattering in samples.items():
    raw = [attenuation(scattering, tr) * 1e6 for tr in (1.0, 0.7, 0.5)]
    slowness = 1 / (steps * attenuation(scattering, steps))
    seconds = firmware_area / flow * np.trapezoid(slowness, steps)
    print(
        f"{albedo:.2f} | {raw[0]:.1f}, {raw[1]:.1f}, "
        f"{raw[2]:.1f} | {seconds / 3600:.2f}"
    )

print(
    "albedo | corrected with K1 = 0, 0.02, 0.04 (raw made with 0.02)"
    " | second scheme (Mm⁻¹)"
)
for albedo, scattering in samples.items():
    raw = attenuation(scattering, spot_transmittance)
    trials = [
        corrected(raw, scattering, spot_transmittance, k1=k1) * 1e6
        for k1 in (0.0, 0.02, 0.04)
    ]
    second = corrected_second(raw, scattering, spot_transmittance) * 1e6
    print(
        f"{albedo:.2f} | {trials[0]:.1f}, {trials[1]:.1f}, "
        f"{trials[2]:.1f} | {second:.1f}"
    )

raw = attenuation(samples[0.9], spot_transmittance)
for k2 in (1.02, 1.42):
    value = corrected(raw, samples[0.9], spot_transmittance, k2=k2)
    print(f"albedo 0.90, K2 = {k2}: {value * 1e6:.1f} Mm⁻¹")
```

```text
albedo | raw at Tr = 1, 0.7, 0.5 (Mm⁻¹) | hours to Tr = 0.7
0.31 | 36.9, 30.2, 25.8 | 3.19
0.50 | 37.3, 30.5, 26.0 | 3.16
0.80 | 39.1, 32.0, 27.3 | 3.01
0.90 | 42.1, 34.5, 29.4 | 2.80
0.95 | 48.1, 39.4, 33.6 | 2.45
0.98 | 66.1, 54.1, 46.2 | 1.78
albedo | corrected with K1 = 0, 0.02, 0.04 (raw made with 0.02) | second scheme (Mm⁻¹)
0.31 | 16.9, 16.8, 16.7 | 20.0
0.50 | 17.1, 16.8, 16.5 | 18.9
0.80 | 17.9, 16.8, 15.7 | 17.0
0.90 | 19.3, 16.8, 14.3 | 16.3
0.95 | 22.0, 16.8, 11.6 | 15.8
0.98 | 30.3, 16.8, 3.3 | 14.9
albedo 0.90, K2 = 1.02: 20.1 Mm⁻¹
albedo 0.90, K2 = 1.42: 14.4 Mm⁻¹
```

<a id="theory-10.24.1-p23"></a>
Read the first table across. Its raw values use the firmware’s 17.83 mm². The same air loses about a fifth of its raw attenuation as the spot goes from clean to 0.7. When a dark filter is replaced by a clean one, an uncorrected record jumps upward while the air stays the same. Then read down. Bright particles that absorb nothing raise the clean-spot raw attenuation from 36.9 to 66.1. They also shorten the life of the spot, from 3.2 to 1.8 hours. The calibration holds for $\mathrm{Tr}>0.7$ [[2]](#bond "Bond, Anderson & Campbell (1999) · p. 585 · Calibration limit in transmittance."). The values at 0.7 show the limit approached from above. The column for 0.5 continues the formula beyond that range and has no calibration behind it.

<details class="theory-proof">
<summary>Show full derivation · How long one spot lasts</summary>

<a id="theory-10.24.1-p39"></a>
Hold the air and the flow steady. [Equation 10.24.1.1](#theory-10.24.1-eq1) for a short step gives $d\ln(1/\mathrm{Tr})/dt=(\dot V/A)\,\sigma_{\mathrm{atn}}$. In the published model $\sigma_{\mathrm{atn}}=\sigma_{\mathrm{rd}}/f(\mathrm{Tr})$, and $\sigma_{\mathrm{rd}}=K_2\sigma_{\mathrm{ap}}+K_1\sigma_{\mathrm{sp}}$ stays constant. Separate the variables and integrate from a clean spot down to $\mathrm{Tr}$.

<a id="theory-10.24.1-eq8" tabindex="-1"></a>
[Equation 10.24.1.8](#theory-10.24.1-eq8) · Time to reach a given transmittance

$$
\begin{aligned}
t&=\frac{A}{\dot V}\int_{\mathrm{Tr}}^{1}\frac{f(\mathrm{Tr}')}{\sigma_{\mathrm{rd}}}\,\frac{d\mathrm{Tr}'}{\mathrm{Tr}'}\\
&=\frac{A}{\dot V\,\sigma_{\mathrm{rd}}}\,\frac{1}{0.71}
\left[\ln\frac{\mathrm{Tr}'}{1.0796\,\mathrm{Tr}'+0.71}\right]_{\mathrm{Tr}}^{1} .
\end{aligned}
$$

<a id="theory-10.24.1-p40"></a>
Down to 0.7, the bracket divided by 0.71 is 0.2212. For the soot alone $\sigma_{\mathrm{rd}}=20.6$ Mm⁻¹, so $t=1.070\times0.2212/(20.6\times10^{-6})=1.15\times10^4$ s, or 3.2 hours. Halve every concentration and the time doubles.

</details>

### How bright is too bright?

<a id="theory-10.24.1-p24"></a>
Follow the scattering term. Let $r=\sigma_{\mathrm{sp}}/\sigma_{\mathrm{ap}}=\omega/(1-\omega)$ be the scattering for each unit of absorption. In the instrument reading, the scattering share compares with the absorption share as $K_1r/K_2$. With $K_1$ at exactly 0.02, that ratio is under 1% at $\omega=0.31$ and 15% at 0.90. The two shares are equal at 0.984, and above that the reading is mostly scattering. The crossing is no firmer than $K_1$. At its upper limit of 0.04 it falls to 0.968, and at 0 scattering never enters.

<a id="theory-10.24.1-p25"></a>
The subtraction would be harmless if we knew $K_1$. We do not know it well, since its stated range runs from 0 to 0.04. Let $u(K_1)$ be the uncertainty of $K_1$ and $u(K_2)$ that of $K_2$. Treat the two as independent. Leave aside errors in the instrument reading and in $\sigma_{\mathrm{sp}}$. We treat both input limits as having the same coverage factor. For approximately normal errors this gives a first-order estimate of a 95% limit, not a guaranteed detection threshold. The actual range can be asymmetric because we divide by $K_2$. The relative uncertainty of the corrected absorption is then

<a id="theory-10.24.1-eq9"></a>
[Equation 10.24.1.9](#theory-10.24.1-eq9)

$$
\frac{u(\sigma_{\mathrm{ap}})}{\sigma_{\mathrm{ap}}}=
\sqrt{\left[\frac{u(K_2)}{K_2}\right]^2+\left[\frac{u(K_1)}{K_2}\,\frac{\omega}{1-\omega}\right]^2} .
$$

<details class="theory-proof">
<summary>Show full derivation · Two uncertain constants and the bright limit</summary>

<a id="theory-10.24.1-p26"></a>
Differentiate [Equation 10.24.1.7](#theory-10.24.1-eq7) for each constant in turn, with the instrument reading and the scattering held fixed. A change in $K_2$ rescales the whole answer. A change in $K_1$ moves it in proportion to the scattering.

<a id="theory-10.24.1-eq10" tabindex="-1"></a>
[Equation 10.24.1.10](#theory-10.24.1-eq10) · Sensitivity to each constant

$$
\begin{aligned}
\frac{1}{\sigma_{\mathrm{ap}}}\frac{\partial\sigma_{\mathrm{ap}}}{\partial K_2}&=-\frac{1}{K_2},\\
\frac{1}{\sigma_{\mathrm{ap}}}\frac{\partial\sigma_{\mathrm{ap}}}{\partial K_1}&=-\frac{1}{K_2}\,\frac{\sigma_{\mathrm{sp}}}{\sigma_{\mathrm{ap}}}
=-\frac{r}{K_2} .
\end{aligned}
$$

<a id="theory-10.24.1-p27"></a>
Multiply each by the uncertainty of its constant and add the squares, which gives [Equation 10.24.1.9](#theory-10.24.1-eq9). Write $u_{K_1}(\sigma_{\mathrm{ap}})$ for the contribution from $K_1$ alone. To find where it contributes a share $r\,u(K_1)/K_2$ of the answer, solve for the albedo.

<a id="theory-10.24.1-eq11" tabindex="-1"></a>
[Equation 10.24.1.11](#theory-10.24.1-eq11) · Albedo at which one constant spoils the answer

$$
r=\frac{K_2}{u(K_1)}\,\frac{u_{K_1}(\sigma_{\mathrm{ap}})}{\sigma_{\mathrm{ap}}},\qquad
\omega=\frac{r}{1+r} .
$$

<a id="theory-10.24.1-p28"></a>
With $u(K_1)=0.02$ and $K_2=1.22$, a share of 20% needs $r=12.2$, so $\omega=0.924$. A share of 50% needs $r=30.5$, so $\omega=0.968$. The uncertainty from $K_1$ alone reaches 100% of the signal at $r=61$ and $\omega=0.984$. The two shares are equal there too, but by coincidence. $K_1$ and its uncertainty are both 0.02. Concentration cancels, so cleaner air is no safer at the same albedo. If $K_1$ and $K_2$ came out of one fit, their errors would be related and a cross term would appear. We have left it out.

</details>

<a id="theory-10.24.1-p29"></a>
The first term is a fixed 16%. The second grows without limit as the aerosol brightens. The $K_1$ range alone reaches 20% of the answer at an albedo of 0.924 and 50% at 0.968. Both together give 22% at 0.90, 35% at 0.95 and 82% at 0.98. In the program’s last row, a raw attenuation made with $K_1=0.02$ becomes anything from 3.3 to 30.3 Mm⁻¹. [Figure 10.24.1.1](#theory-10.24.1-fig1) draws the part that comes from $K_1$. Look at how the shaded band opens on the right while the corrected line stays flat.

<a id="theory-10.24.1-fig1"></a>
![Two panels. Above, against single-scattering albedo at 530 nm from 0.31 to 0.98, on an axis stretched toward 1, with the part below 0.5 hatched and marked not tested, true absorption stays at 16.8 inverse megametres. The instrument reading, after the loading function (dashed), rises from 20.6 to 36.9 as the scattering term (dotted) grows from 0.1 to 16.5. A shaded band around the corrected value, for K1 between 0 and 0.04, reaches plus or minus 20% at albedo 0.924 and 50% at 0.968. Below, the loading function rises from 0.56 at transmittance 1 to 0.68 at 0.7, the end of the calibrated range, and to 0.80 at 0.5 by extrapolation.](../../images/filter-absorption/correction.svg)

[Figure 10.24.1.1](#theory-10.24.1-fig1) · Calculated filter correction for soot-like spheres that absorb 16.8 Mm⁻¹ at 530 nm, with nonabsorbing particles added beside them. (a) The dashed line is the instrument reading $\sigma_{\mathrm{rd}}$, after the loading function. Its 36.9 at an albedo of 0.98 matches the raw attenuation of soot alone on a clean spot only by coincidence. Also shown are the scattering term $K_1\sigma_{\mathrm{sp}}$ (dotted) and the corrected absorption (solid). The corrected line equals the true value because the same equations made the reading. Shading shows the corrected value for $K_1$ from 0 to 0.04, with bars where it reaches ±20% and ±50%. The band leaves out $K_2$, which adds about 16% at every albedo. Bond and colleagues tested albedos of 0.50 to 1.0, so the left end, from 0.31, is an extension, marked “not tested”. (b) The loading function $f(\mathrm{Tr})$. Hatching and the broken line mark transmittance below 0.7, where the calibration no longer applies.

### Does the correction work on real particles?

<a id="theory-10.24.1-p30"></a>
On real particles a corrected filter still tends to read above a photoacoustic cell. Every slope in the comparison below is above 1, and the choice of correction can move the answer by about a fifth.

<a id="theory-10.24.1-p55"></a>
Start with what the constants were fitted to. Bond and colleagues used dry laboratory particles, a dark dye called nigrosin with ammonium sulfate, alone and mixed, and salt. Diameters were 0.1 to 0.5 µm and albedos 0.50 to 1.0. The reference absorption was extinction minus scattering at 550 nm [[2]](#bond "Bond, Anderson & Campbell (1999) · pp. 592–593, Table 3 · Calibration aerosols, size range, albedo range and reference method."). No clusters of soot were included, and our soot alone, at 0.31, is darker than anything they tested. Their $K_1$ also goes with nephelometer data that had *not* been corrected for [truncation](nephelometers.md#theory-10.23.1). Our example uses the true scattering, which changes the scattering term by only about 2% for these fine particles.

<a id="theory-10.24.1-p49"></a>
Dust and other coarse particles are harder. When coarse particles up to 5 µm were included, Bond and colleagues found a smaller $K_1$, 0.014, and thought it might be as low as 0.01 for coarse particles that do not absorb [[2]](#bond "Bond, Anderson & Campbell (1999) · p. 595 · Smaller scattering response with coarse particles."). Using 0.02 there subtracts too much. A nephelometer that misses forward scattering makes us subtract too little. The two errors pull in opposite directions, so for bright dust we cannot promise even the sign of what is left.

### How does it compare with a photoacoustic cell?

<a id="theory-10.24.1-p31"></a>
A better test puts a photoacoustic instrument beside the filter. Davies and colleagues did so with a related filter photometer, the Tricolor Absorption Photometer (TAP), at 467, 528 and 652 nm. They corrected its data with several published schemes and fitted a line through the origin for each one [[4]](#davies19 "Davies et al. (2019) · p. 3426, Table 2 · Slopes of corrected filter absorption against photoacoustic absorption, by scheme.").

<a id="theory-10.24.1-p50"></a>
Two of the schemes use fitted formulas like the one above. The other two use a two-stream model, which follows light forward and backward through the filter and the particles on it. It is a fuller relative of the layer in our derivation. Its answers are still tied to the fitted constants of either Bond or Virkkula, which is why it appears twice [[4]](#davies19 "Davies et al. (2019) · p. 3420, §2.1.3 · Two-stream model of filter and particles, constrained by a fitted correction.").

| Correction applied to the filter | Corrected filter ÷ photoacoustic |
| --- | ---: |
| Bond, as revised by Ogren | 1.18–1.45 |
| Virkkula 2010 | 1.08–1.38 |
| Two-stream, with Bond parameters | 1.04–1.26 |
| Two-stream, with Virkkula parameters | 1.01–1.18 |

<a id="theory-10.24.1-p32"></a>
Even after correction, that filter read 1% to 45% higher than the photoacoustic cell. The range covers different aerosol sources and wavelengths for absorption above 1 Mm⁻¹. The air was dried, the particles were smaller than 1.3 µm, and the filters were one glass-fiber type, E70. Other filters, humid air and coarse particles are not covered. The photoacoustic cell has its own uncertainty, which we reach below, so a slope is a comparison and not a direct measure of filter error.

<a id="theory-10.24.1-p42"></a>
Long records tell the same story. At eight stations that used the Bond correction, Ogren and colleagues put the median uncertainty of 30-minute averages at 30%, at 95% confidence. It was about 20% where strongly absorbing particles were plentiful, and 100% or more for low loadings of weakly absorbing aerosol. The two constants dominated it [[5]](#ogren17 "Ogren et al. (2017) · abstract, p. 4805, and Fig. 9, PDF p. 8 · Uncertainty of 30-minute average absorption at eight sites, at 95% confidence."). The ARM handbook advises a new filter once transmittance drops below 0.7. It also warns that the scattering correction can reach half the instrument reading at high albedo [[3]](#psap "Springston et al. (2025) · §§3–4, PDF pp. 8–11 · Filter change below 0.7 and a scattering correction up to 50%.").

<a id="theory-10.24.1-p43"></a>
Some particles do not stay particles. Liquid-like organic material may spread along the fibers, and then the deposit is no longer the aerosol that was calibrated. Davies and colleagues cite two studies of this. Over the Gulf of Mexico, Lack and colleagues (2008) found filter values from 12% to over 200% too high at 532 nm, growing with the organic mass. In the laboratory, Cappa and colleagues (2008) found up to a factor of 2.6. A UK study saw no such bias, though it had no photoacoustic cell to compare with [[4]](#davies19 "Davies et al. (2019) · pp. 3418–3419 · Reported organic bias in filter absorption, and a study without it."). So the size of the effect varies, and no correction in this section accounts for it.

### What if you change the correction?

First, match the spot area to the correction. For the reference PSAP, the two conventions give these results for soot alone on a clean spot. We use more digits than in the opening example, about 16.789 and 7.439 Mm⁻¹ for absorption and scattering, respectively.

| Correction | Area used for raw attenuation | Raw attenuation (Mm⁻¹) | Corrected absorption (Mm⁻¹) |
| --- | --- | ---: | ---: |
| Original Bond | Firmware, 17.83 mm² | 36.9 | 16.8 |
| Revised Bond | Measured, 20.43 mm² | 42.3 | 16.3 |

<a id="theory-10.24.1-p52"></a>
The revised form multiplies the raw attenuation calculated with the *measured* area by 0.85 [[5]](#ogren17 "Ogren et al. (2017) · p. 4806, Eq. 3 · Revised form of the Bond correction with the factor 0.85."). That factor accounts for both spot size and wavelength [[6]](#muller "Müller et al. (2014) · p. 4058, Eqs. 28–30 · Revised constants include corrections for spot size and wavelength."). The other steps stay as they were, so $\sigma_{\mathrm{ap}}=[0.85\,f(\mathrm{Tr})\,\sigma_{\mathrm{atn}}-K_1\sigma_{\mathrm{sp}}]/K_2$. Here $\sigma_{\mathrm{atn}}$ uses the measured area. The multiplier on the original attenuation term is therefore $0.85\times20.43/17.83\approx0.974$, which explains why the two results differ slightly.

Using 20.43 mm² in Bond’s original form overstates the attenuation term by 15%. Using 17.83 mm² in the revised form understates it by 13%. Subtracting the scattering contribution leaves the same absolute error in a smaller signal. In the revised formula, substituting the firmware area for the measured area lowers the inferred absorption by 13% for soot alone, 15% at an albedo of 0.90 and 23% at 0.98.

<a id="theory-10.24.1-p33"></a>
Second, another scheme gives another answer. The last column of the second program’s correction table uses Virkkula’s, which fits different constants and lets the loading function depend on the albedo. The scheme finds the albedo as it goes, by repeated steps that are stated to settle for $\mathrm{Tr}>0.5$ and an albedo above 0.3 [[7]](#virk05 "Virkkula et al. (2005) · pp. 74–75 · Repeated solution for the albedo and its stated range."). We took its 530 nm constants from Davies and colleagues’ table [[4]](#davies19 "Davies et al. (2019) · p. 3420, Eqs. 7–8 and Table 1 · Constants of the second scheme, as taken there from Virkkula (2010)."), since we have read only the abstract of Virkkula (2010) [[8]](#virk10 "Virkkula (2010) · abstract · Flow correction and reanalysis of the three-wavelength calibration."). Our program gives it the same raw attenuation, rescaled to the measured spot. For the soot alone at $\mathrm{Tr}=0.7$ it returns 20.0 Mm⁻¹, 19% above Bond. The iteration uses its own absorption estimate, so its final albedo is $7.4/(7.4+20.0)\approx 0.27$, below the stated range even though the input albedo was 0.31. On a clean spot it returns 15.0, which is 11% below. Neither result says which scheme is right.

<a id="theory-10.24.1-p41"></a>
**Try this.** Set `spot_transmittance = 0.5` and rerun the second program. The Bond column still says 16.8, as it must. The second scheme now gives 23.6 for the soot alone, 40% above. This run lies outside Bond’s range. It also fails both conditions for the second scheme. Transmittance is exactly 0.5 and the final albedo is only $7.4/(7.4+23.6)\approx 0.24$. A formula that returns its own input looks perfect on a filter that is too dark to trust. Restore 0.7 and rerun.

### From attenuation to black carbon

<a id="theory-10.24.1-p34"></a>
The same light-loss idea also runs on a moving tape, with one more step at the end. An aethalometer collects particles on the tape, usually at several wavelengths, and reports a mass. It uses the percentage attenuation $\mathrm{ATN}=-100\ln(I/I_0)$, where $I_0$ is the light through the clean spot. The 100 is only for convenience. At $\mathrm{ATN}=100$ the tape still passes 37% of the light. One published form divides by the tape’s enhancement $\eta$, a calibration constant, and by a loading term that falls in a straight line with a parameter $k$ [[9]](#drin "Drinovec et al. (2015) · pp. 1968 and 1970, Eqs. 1 and 15–17 · Attenuation in percent, enhancement and linear loading compensation."). Without the small correction for air that leaks sideways through the tape,

<a id="theory-10.24.1-eq12"></a>
[Equation 10.24.1.12](#theory-10.24.1-eq12)

$$
\sigma_{\mathrm{ap}}=\frac{A}{\dot V\,\Delta t}\,\frac{\Delta\mathrm{ATN}/100}{\eta\,(1-k\,\mathrm{ATN})} .
$$

<a id="theory-10.24.1-p35"></a>
Tape and loading each change the answer by a large factor. Here $\eta$ carries the fiber bounces and $1-k\,\mathrm{ATN}$ carries the loading. Drinovec and colleagues take $\eta=2.14$ for quartz tape from Weingartner and colleagues (2003), and scale it to 1.57 for a coated glass tape. In one winter campaign they found $k=0.0054\pm0.0011$ per unit of ATN at 880 nm [[9]](#drin "Drinovec et al. (2015) · p. 1970 and p. 1974, Table 3 · Enhancement for two tapes and loading parameter at 880 nm."). With 2.14, our soot at 880 nm absorbs 10.1 Mm⁻¹ and shows a clean-tape attenuation coefficient of 21.6 Mm⁻¹, computed with the tape’s own spot area. By $\mathrm{ATN}=50$, with $k=0.0054$, the same soot darkens the tape 27% more slowly. Their dual-spot instrument collects on two spots at different rates and finds $k$ from the difference, so the loading correction can follow the aerosol.

<a id="theory-10.24.1-p36"></a>
[Equation 10.24.1.12](#theory-10.24.1-eq12) has no scattering term, but the tape is not blind to scattering. Arnott and colleagues compared an aethalometer with a photoacoustic instrument and found that scattering data are needed at high albedo. Without correction, a clean tape read high and a loaded one low, with momentary errors up to 50% either way [[10]](#arn05 "Arnott et al. (2005) · abstract, p. 17, and p. 19 · Bias with loading and a scattering offset measured with ammonium sulfate.").

<a id="theory-10.24.1-p37"></a>
The last step turns absorption into mass. Divide by a mass absorption cross section $\alpha_{\mathrm{abs}}$, the absorption area of a gram of material, in m² g⁻¹. With $\sigma_{\mathrm{ap}}$ in m⁻¹, the result is the equivalent black carbon mass concentration $M_{\mathrm{eBC}}$ in g m⁻³.

<a id="theory-10.24.1-eq13"></a>
[Equation 10.24.1.13](#theory-10.24.1-eq13)

$$
M_{\mathrm{eBC}}=\frac{\sigma_{\mathrm{ap}}}{\alpha_{\mathrm{abs}}} .
$$

<a id="theory-10.24.1-p38"></a>
The word *equivalent* matters. The dual-spot aethalometer assumes 7.77 m² g⁻¹ at 880 nm [[9]](#drin "Drinovec et al. (2015) · supplement, Table S2 · Assumed mass absorption cross sections by wavelength."). Our spheres have 3.87, with the density we chose. Dividing 10.1 Mm⁻¹ by 7.77 gives 1.30 µg m⁻³, half of the 2.61 µg m⁻³ that is there. The light was measured perfectly, and the mass is still wrong, because the assumed material is not ours. Equivalent black carbon is absorption expressed in units of mass. It is not the same quantity as *elemental carbon*, found by methods specific to carbon, or *[refractory black carbon](incandescence.md#theory-10.18-p1)*, found by heating particles until they glow. Our 2.61 is none of these. It is the true mass of the spheres, known only because we chose them. Petzold and colleagues recommend these separate names. They ask authors to state the cross section used with every equivalent mass, and prefer that instruments report the absorption coefficient itself [[11]](#petz "Petzold et al. (2013) · p. 8373, §5 · Recommended terms for black carbon and reporting of the cross section.").

<a id="theory-10.24.1-p53"></a>
The rule is general. Equivalent mass in µg m⁻³ is absorption in Mm⁻¹ divided by the assumed cross section in m² g⁻¹. So the reported mass over the true mass equals the actual cross section over the assumed one, here 3.87/7.77. To return to absorption, multiply the reported mass by the value the instrument assumed. Check what that value means. An older convention uses 16.6 at 880 nm to divide *attenuation* [[10]](#arn05 "Arnott et al. (2005) · p. 19, Eq. 3 · Older attenuation cross section, 14625 divided by the wavelength in nm."). That is $2.14\times7.77$, so it already contains $\eta$, and multiplying by it returns raw attenuation and not absorption.

<a id="theory-10.24.1-p44"></a>
Instrument files differ in the same way. Particula’s [ARM readers](../../guide/data-model/arm-aerosol.md) return the transmittance of the PSAP and the TAP, with no correction. For the Continuous Light Absorption Photometer (CLAP), a relative of both, they return absorption that ARM has already calculated. For the aethalometer they return equivalent black carbon mass at 880 nm. Before comparing two files, ask which of $\mathrm{Tr}$, $\sigma_{\mathrm{atn}}$, $\sigma_{\mathrm{rd}}$, $\sigma_{\mathrm{ap}}$ and $M_{\mathrm{eBC}}$ each one holds.

<a id="theory-10.24.1-p45"></a>
Every correction here tries to undo what the filter did. The other choice is to leave the particles in the air.

<a id="theory-10.24.2"></a>
## 10.24.2 Photoacoustic response and gas interference

<a id="theory-10.24.2-p1"></a>
Shine a laser through a tube of air and particles, and switch it on and off about 1500 times a second. Each flash warms the soot. The soot passes the heat to the air around it within microseconds, and the air expands. In the dark it cools and shrinks. The air pulses in time with the light, and that is sound. A microphone in the wall hears it. Tune the flashes to a note at which the tube rings and the sound grows many times louder. No heat means no sound, so light that only scatters stays silent.

<a id="theory-10.24.2-p2"></a>
Now put numbers on the ring. Let $P$ be the strength, in watts, of the part of the laser power that varies at the resonance frequency $\nu$, in s⁻¹. The tube has a cross-sectional area $A_{\mathrm{res}}$ in m². Its quality factor $Q$, a pure number, equals $\nu$ divided by the width of the resonance. The higher $Q$ is, the longer the tube rings and the louder it gets. The ratio of the heat capacities of air at constant pressure and constant volume is $\gamma=1.4$, and $\pi$ is the circle constant. For one common design, a tube one sound wavelength long, the pressure amplitude $p_1$ at the microphone, in Pa, is [[12]](#blu "Bluvshtein et al. (2017) · p. 1204, Eqs. 1–2 · Absorption coefficient from microphone pressure, laser power and resonator properties, rearranged here.") [[1]](#lewis "Lewis et al. (2009) · p. 8961, Eq. 4 · The same signal equation.")

<a id="theory-10.24.2-eq1"></a>
[Equation 10.24.2.1](#theory-10.24.2-eq1)

$$
p_1=\frac{(\gamma-1)\,Q\,P}{\pi^2\,\nu\,A_{\mathrm{res}}}\;\sigma_{\mathrm{ap}} .
$$

<a id="theory-10.24.2-p3"></a>
The signal is proportional to absorption, with no scattering term. It also grows with laser power, which attenuation does not. A stronger laser gives a louder signal from the same particles. The sounds are faint. With round numbers of our own choosing ($Q=80$, $\nu=1500$ s⁻¹, a tube of 1.5 cm² and 0.1 W), 10 Mm⁻¹ makes 14 µPa.

<details class="theory-proof">
<summary>Show full derivation · How heat becomes a standing sound wave</summary>

<a id="theory-10.24.2-p4"></a>
Assume that all absorbed energy warms the gas within one cycle, that absorption is proportional to the light, and that the beam is hardly weakened along the tube. The laser intensity varies at frequency $\nu$, and its varying part, summed over the beam, is $P$. The heat released in each metre of tube then varies with amplitude $\sigma_{\mathrm{ap}}P$, in W m⁻¹.

<a id="theory-10.24.2-p5"></a>
The tube has length $L$, rigid ends and position $z$ along it. Drive it at the note whose wavelength equals $L$. The pressure is $p_1\cos(2\pi z/L)\cos(2\pi\nu t)$. It vanishes at $z=L/4$ and $3L/4$. Send the beam along the axis between those two points and put the microphone in the middle, where the sound is loud.

<a id="theory-10.24.2-p6"></a>
Heat does work on a sound wave when it arrives while the pressure is high. In an ideal gas of density $\rho$ and sound speed $c$, the power fed in is $(\gamma-1)/(\rho c^2)$ times the average of pressure times heating, summed along the beam. The integral of $|\cos(2\pi z/L)|$ between the two points is $L/\pi$. The wave stores an energy $E$ and loses a power $2\pi\nu E/Q$, which is the definition of $Q$.

<a id="theory-10.24.2-eq2" tabindex="-1"></a>
[Equation 10.24.2.2](#theory-10.24.2-eq2) · Power in, energy stored

$$
\begin{aligned}
E&=\frac{p_1^2\,A_{\mathrm{res}}\,L}{4\rho c^2},\\
\frac{2\pi\nu}{Q}\,E&=\frac{\gamma-1}{\rho c^2}\cdot\frac12\,p_1\,\sigma_{\mathrm{ap}}P\cdot\frac{L}{\pi} .
\end{aligned}
$$

<a id="theory-10.24.2-p7"></a>
Substitute the first line into the second. The density, the sound speed, the length and one factor of $p_1$ cancel.

<a id="theory-10.24.2-eq3" tabindex="-1"></a>
[Equation 10.24.2.3](#theory-10.24.2-eq3) · Solve for the pressure

$$
\frac{2\pi\nu}{Q}\,\frac{p_1A_{\mathrm{res}}}{4}=\frac{(\gamma-1)\,\sigma_{\mathrm{ap}}P}{2\pi}
\quad\Longrightarrow\quad
p_1=\frac{(\gamma-1)\,Q\,P}{\pi^2\,\nu\,A_{\mathrm{res}}}\;\sigma_{\mathrm{ap}} .
$$

<a id="theory-10.24.2-p8"></a>
Watts times m⁻¹, divided by s⁻¹ and m², is J m⁻³, which is Pa. The factor $\pi^2$ belongs to this tube and beam path. A tube half a wavelength long with open ends, lit along its whole length, gives twice the pressure for the same $Q$, $\nu$ and area. A beam along the *whole* of our tube gives nothing, because the outer parts push against the middle. Pressure and power must both be amplitudes or both be averages of the same kind. For a laser switched fully on and off with equal times, $P$ is $4/\pi$ times the mean power.

</details>

### Calibrate with a gas

<a id="theory-10.24.2-p9"></a>
No one trusts the constants in [Equation 10.24.2.1](#theory-10.24.2-eq1) well enough to use them directly. $Q$ and $\nu$ shift with temperature and humidity, and the microphone has its own response. So the cell is calibrated. Fill it with a gas that absorbs a known amount, and note the signal.

<a id="theory-10.24.2-p10"></a>
Let $S$ be the microphone signal and $B$ the calibration constant, the signal per unit of laser power and absorption. The gas has a known absorption coefficient $\sigma_{\mathrm{gas}}$. Windows and walls absorb a little light too, and they make sound when nothing is in the air. The two backgrounds serve different purposes. For calibration, measure a blank without the calibration gas. For the sample, use filtered air from the same inlet so that the background retains the ambient gases. Divide each signal by the laser power used for that measurement before subtracting the background. Otherwise a change in power can look like particle absorption. What the cell then reports is the *photoacoustic reading* $\sigma_{\mathrm{pa}}$. It equals $\sigma_{\mathrm{ap}}$ only if nothing else makes or removes sound. Unlike the filter’s $\sigma_{\mathrm{rd}}$, it is the cell’s final output, with no further constants to apply.

<a id="theory-10.24.2-eq4"></a>
[Equation 10.24.2.4](#theory-10.24.2-eq4)

$$
B=\frac{(S/P)_{\mathrm{gas}}-(S/P)_{\mathrm{blank}}}{\sigma_{\mathrm{gas}}},\qquad
\sigma_{\mathrm{pa}}=\frac{(S/P)_{\mathrm{sample}}-(S/P)_{\mathrm{filtered}}}{B} .
$$

<a id="theory-10.24.2-p11"></a>
The window sound may not be in step with the particle sound. The signal has a phase as well as a size, so subtract the background as a vector. $\nu$ and $Q$ must be the same in both steps, or be tracked and divided out. The gas absorption is found separately, from how much it dims a long light path. For a gas in which scattering has been allowed for, extinction and absorption are the same.

<a id="theory-10.24.2-p12"></a>
This chain has two weak links. The gas must turn its absorbed light into heat, fully and quickly. And it must do so at the laser’s own color. Ozone is one choice, and near 405 nm it tests both links at once. Bluvshtein and colleagues found that at 404 nm the ozone calibration slope was about twice the one from nigrosin and two other absorbing aerosols, and could not explain it [[12]](#blu "Bluvshtein et al. (2017) · p. 1210 · Ozone calibration slope about twice the aerosol slope at 404 nm."). Davies and colleagues calibrated with ozone and then measured nigrosin particles. They agreed with sphere calculations within 8% at 405, 514 and 658 nm [[13]](#davies18 "Davies et al. (2018) · pp. 2317–2318 and 2322 · Ozone calibration checked with nigrosin at three wavelengths."). We cannot settle that conflict here. A factor of two in $B$ goes straight into every absorption coefficient, so a cell used near 405 nm deserves a check with absorbing particles of known size.

<a id="theory-10.24.2-p13"></a>
How good is a careful instrument? Compare the two at nearly one color. The filter example ran at 530 nm, and the cell runs at 532 nm, where our soot absorbs 0.997 times as much, 16.7 in place of 16.8 Mm⁻¹. Davies and colleagues give a total photoacoustic uncertainty of 29% to 55% at 1 Mm⁻¹ and about 8% at 100 Mm⁻¹, for 30-second averages in airborne cells. The background contributes 0.27 to 0.54 Mm⁻¹ and the calibration 8% [[4]](#davies19 "Davies et al. (2019) · pp. 3423–3424, §2.2.3 · Photoacoustic uncertainty at low and high absorption and its parts."). Combining those two parts for 16.7 Mm⁻¹ gives 8% to 9%. The filter’s two constants alone give a first-order estimate of at least 16%. The two studies may use different coverage factors, so these numbers give only a rough comparison. In clean air the background dominates and the advantage shrinks.

### What if a gas absorbs too?

<a id="theory-10.24.2-p14"></a>
The calibration works because gas makes sound. In outdoor air that same fact is a problem. Nitrogen dioxide, NO₂, absorbs strongly in violet light and more weakly in green. It passes any particle filter.

<a id="theory-10.24.2-p15"></a>
Heat from the two sources adds. Let $n_{\mathrm{gas}}$ be the number of gas molecules in a cubic metre and $C_{\mathrm{gas}}$ the absorption cross section of one molecule in m². If all the energy becomes prompt heat, and the background was taken in air without the gas, the photoacoustic reading is

<a id="theory-10.24.2-eq5"></a>
[Equation 10.24.2.5](#theory-10.24.2-eq5)

$$
\sigma_{\mathrm{pa}}=\sigma_{\mathrm{ap}}+n_{\mathrm{gas}}\,C_{\mathrm{gas}} .
$$

<a id="theory-10.24.2-p16"></a>
At 20 °C and 1 atm a cubic metre of air holds $2.50\times10^{25}$ molecules, and one part per billion (ppb) is $10^{-9}$ of that. For NO₂ we use $6.2\times10^{-23}$ m² at 405 nm, $1.5\times10^{-23}$ m² at 532 nm and $8.7\times10^{-25}$ m² at 660 nm, averages over 1 nm on either side of laboratory data taken at 294 K [[14]](#vand "Vandaele et al. (1996) · data file, 370–714 nm at 294 K · NO2 cross sections, averaged here over ±1 nm at 405, 532 and 660 nm."). The spectrum is jagged. Within the narrow band at 405 nm single points run from $5.6\times10^{-23}$ to $7.3\times10^{-23}$ m² per molecule, so the exact laser line matters. Each ppb then adds 1.55 Mm⁻¹ at 405 nm, 0.376 at 532 nm and 0.022 at 660 nm.

<a id="theory-10.24.2-p17"></a>
The program adds 0 to 50 ppb, amounts we chose, to our soot. It prints the gas term, the total reading, and the absorption Ångström exponent between 405 and 532 nm. That is the negative slope of $\ln\sigma$ against $\ln\lambda$, where $\lambda$ is the wavelength. It says how steeply absorption rises toward violet.

```python
boltzmann = 1.380649e-23  # J/K
pressure, temperature = 101325.0, 293.15  # Pa, K
air_density = pressure / (boltzmann * temperature)  # molecules/m³
# m² per molecule, averages over ±1 nm
no2_cross_section = {405e-9: 6.2e-23, 532e-9: 1.5e-23, 660e-9: 8.7e-25}

particle_absorption = {
    wavelength: mode_optics(soot_mode, soot_index, wavelength)[0]
    for wavelength in no2_cross_section
}

print("at 405, 532, 660 nm: NO₂ (ppb) | gas | reading (Mm⁻¹) | exponent")
for no2_ppb in (0, 1, 10, 50):
    gas, reading = [], []
    for wavelength, cross_section in no2_cross_section.items():
        gas.append(no2_ppb * 1e-9 * air_density * cross_section)  # m⁻¹
        reading.append(particle_absorption[wavelength] + gas[-1])
    # between 405 and 532 nm
    exponent = -np.log(reading[0] / reading[1]) / np.log(405 / 532)
    print(
        f"{no2_ppb} | {gas[0] * 1e6:.1f}, {gas[1] * 1e6:.1f}, "
        f"{gas[2] * 1e6:.1f} | {reading[0] * 1e6:.1f}, "
        f"{reading[1] * 1e6:.1f}, {reading[2] * 1e6:.1f} | {exponent:.2f}"
    )

heat_ratio, quality_factor = 1.4, 80.0
resonance_frequency = 1500.0  # Hz
tube_area, laser_power = 1.5e-4, 0.1  # m², W at the modulation frequency
sound = (heat_ratio - 1) * quality_factor * laser_power
sound /= np.pi**2 * resonance_frequency * tube_area  # Pa per m⁻¹
print(f"sound from 10 Mm⁻¹: {sound * 10e-6 * 1e6:.1f} µPa")
```

```text
at 405, 532, 660 nm: NO₂ (ppb) | gas | reading (Mm⁻¹) | exponent
0 | 0.0, 0.0, 0.0 | 20.2, 16.7, 13.8 | 0.68
1 | 1.6, 0.4, 0.0 | 21.7, 17.1, 13.8 | 0.87
10 | 15.5, 3.8, 0.2 | 35.7, 20.5, 14.0 | 2.03
50 | 77.6, 18.8, 1.1 | 97.8, 35.5, 14.9 | 3.71
sound from 10 Mm⁻¹: 14.4 µPa
```

<a id="theory-10.24.2-p18"></a>
Ten ppb above background adds up to three quarters to the violet reading. It rises from 20.2 to at most 35.7 Mm⁻¹, up to 77% too high. In green the error is 22%, and in red it is under 2%. The unequal errors also fake a color. The exponent rises from 0.68 to as much as 2.03, again an upper estimate. Read as particles, that would point to a material far more selective for violet light than our soot. The cause is a gas. [Figure 10.24.2.1](#theory-10.24.2-fig1) compares the wavelengths. Follow the hatched part of the bars from violet to red.

<a id="theory-10.24.2-fig1"></a>
![Horizontal bars of photoacoustic reading in inverse megametres, solid for particles and hatched for nitrogen dioxide. At 405 nm particles alone read 20.2, with 10 ppb of gas above background up to 35.7 and with 50 ppb up to 97.8, both upper estimates. At 532 nm the readings are 16.7, 20.5 and 35.5. At 660 nm they are 13.8, 14.0 and 14.9. At 870 nm particles read 10.2, and no checked value for the gas is available.](../../images/filter-absorption/interference.svg)

[Figure 10.24.2.1](#theory-10.24.2-fig1) · Calculated photoacoustic readings for the soot-like spheres alone and with 10 and 50 ppb of NO₂ above background, at 20 °C and 1 atm. Solid bars are particles and hatched bars are gas. The calculation assumes that all absorbed energy promptly heats the gas. This overstates the gas contribution at 405 nm. The 35.7 and 97.8 there are upper estimates. The NO₂ data used here end at 714 nm, so nothing is drawn for the gas at 870 nm.

<a id="theory-10.24.2-p19"></a>
Our gas term at 405 nm is an upper estimate. Violet light can split NO₂, and the energy spent on breaking the molecule does not appear as ordinary sound [[1]](#lewis "Lewis et al. (2009) · pp. 8960–8961, §4.3 · Energy used in photodissociation or evaporation is missing from the sound."). Bluvshtein and colleagues quote a quantum yield of 0.44 at 404 nm, meaning that about 44 of every 100 absorbed photons split a molecule. They take it from Troe (2000) [[12]](#blu "Bluvshtein et al. (2017) · p. 1204 · NO2 photolysis at 404 nm as a problem for calibration."). The same fact makes NO₂ a doubtful *calibration* gas there. If the signal of the gas falls short, $B$ comes out too small and every particle reads too high.

<a id="theory-10.24.2-p20"></a>
Two remedies follow from [Equation 10.24.2.5](#theory-10.24.2-eq5). Remove the gas before the cell with a denuder, a tube whose walls take up the gas while particles fly through. Or take the background of [Equation 10.24.2.4](#theory-10.24.2-eq4) in the *same* air, passed through a particle filter. Then the gas is in both terms and cancels. A background taken in clean bottled air leaves the full gas term in the reading. If NO₂ rises between two background checks, the change is counted as particles.

<a id="theory-10.24.2-p21"></a>
Does the filter photometer suffer in the same way? Hardly. Its light crosses only a few millimetres of air. Ten ppb of NO₂ removes about 16 parts in a billion of violet light in each millimetre, and the reference spot sees the same gas. The filter gathers hours of particles in one place, while the gas moves on. Gases that stick to the filter are another matter, which we do not treat.

<a id="theory-10.24.2-p22"></a>
**Try this.** Suppose the same 10 ppb is measured at 0 °C, still at 1 atm. Will the gas add more or less? Set `temperature` to `273.15` and rerun the third program. Colder air is denser, so 10 ppb now means more molecules in each cubic metre, and the gas term at 405 nm, still an upper estimate, rises from 15.5 to 16.7 Mm⁻¹. The program keeps the cross section, and still counts 2000 soot particles in each cubic centimetre of that colder air. Restore 293.15.

### When the heat goes into water

<a id="theory-10.24.2-p23"></a>
Now let the air be humid, so that the soot carries water. During each flash the particle warms and some water evaporates. Evaporation needs heat, and that heat leaves with the vapor and not as warmth. A volatile coating does the same. In the dark, vapor condenses again. The air receives less of the pulsing heat, and the reading falls.

<a id="theory-10.24.2-p24"></a>
Write $\varphi$ for the share of the pulsing absorbed energy that goes into evaporation. The latent heat of water is $\Lambda$, in J kg⁻¹, $R_{\mathrm{vap}}$ is the gas constant for water vapor, 461.5 J kg⁻¹ K⁻¹, and $T$ is the gas temperature in K. The new vapor also pushes the air outward. That restores a fraction $\varepsilon$ of the lost sound. For the same absorbed light, the wet signal compared with the dry one is

<a id="theory-10.24.2-eq6"></a>
[Equation 10.24.2.6](#theory-10.24.2-eq6)

$$
\frac{S_{\mathrm{wet}}}{S_{\mathrm{dry}}}=1-\varphi\,(1-\varepsilon),\qquad
\varepsilon=\frac{\gamma}{\gamma-1}\,\frac{R_{\mathrm{vap}}T}{\Lambda} .
$$

<a id="theory-10.24.2-p27"></a>
For water at 25 °C, $\varepsilon=0.20$. It is less than 1, so evaporation always lowers the signal in this model. A dry particle with nothing to evaporate has $\varphi=0$ and loses nothing. For a particle whose whole surface is water in balance with its vapor, $\varphi$ is about 0.75, and the signal falls to 0.40 of its dry value. We call that the ideal limit. Dissolved material, a partial coating or a very small size makes $\varphi$ smaller, so 0.40 is a limit and not a forecast. Lewis and colleagues give a related form that also follows the delay of the heat [[1]](#lewis "Lewis et al. (2009) · p. 8961, Eqs. 5–11 · Source term with heat and mass transfer from a wet particle.").

<a id="theory-10.24.2-p35"></a>
Humid city air has both faults at once. Evaporation shrinks only the particle term, and the gas term adds to what is left, so $\sigma_{\mathrm{pa}}\approx\sigma_{\mathrm{ap}}\,[1-\varphi(1-\varepsilon)]+n_{\mathrm{gas}}C_{\mathrm{gas}}$. Take our soot at 405 nm with 10 ppb of NO₂ above background at 20 °C and 1 atm. Suppose the water leaves particle absorption unchanged. At this temperature the ideal wet signal is about 0.434 of the dry signal, so the particles contribute only $0.434\times 20.2 \approx 8.8$ Mm⁻¹. The gas can add another 15.5 Mm⁻¹. Together they give up to 24.3 Mm⁻¹, only 20% above the true 20.2 Mm⁻¹, although each error is much larger. A plausible total proves little.

<details class="theory-proof">
<summary>Show full derivation · Sound from heat and sound from vapor</summary>

<a id="theory-10.24.2-p25"></a>
In this derivation $\dot V$ is an expansion rate, not the flow through a filter. A particle absorbs pulsing power $q$, in W. A share $(1-\varphi)q$ reaches the gas as heat, and $\varphi q=\Lambda\,\dot m$ evaporates water at a rate $\dot m$, in kg s⁻¹. Sound comes from the rate at which the gas around the particle expands. At constant pressure $p_{\mathrm{air}}$, heat expands an ideal gas by $(\gamma-1)/(\gamma p_{\mathrm{air}})$ cubic metres per joule. Vapor adds its own volume, $R_{\mathrm{vap}}T/p_{\mathrm{air}}$ per kilogram.

<a id="theory-10.24.2-eq7" tabindex="-1"></a>
[Equation 10.24.2.7](#theory-10.24.2-eq7) · Expansion from heat plus expansion from vapor

$$
\begin{aligned}
\dot V_{\mathrm{wet}}&=\frac{\gamma-1}{\gamma\,p_{\mathrm{air}}}\,(1-\varphi)\,q+\frac{R_{\mathrm{vap}}T}{p_{\mathrm{air}}}\,\frac{\varphi\,q}{\Lambda},\qquad
\dot V_{\mathrm{dry}}=\frac{\gamma-1}{\gamma\,p_{\mathrm{air}}}\,q,\\
\frac{\dot V_{\mathrm{wet}}}{\dot V_{\mathrm{dry}}}&=1-\varphi+\varphi\,\frac{\gamma}{\gamma-1}\,\frac{R_{\mathrm{vap}}T}{\Lambda} .
\end{aligned}
$$

<a id="theory-10.24.2-p26"></a>
Collect the terms in $\varphi$ to recover [Equation 10.24.2.6](#theory-10.24.2-eq6). With $\Lambda=2.44\times10^6$ J kg⁻¹ and $T=298.15$ K, $\varepsilon=3.5\times461.5\times298.15/(2.44\times10^6)=0.20$.

<a id="theory-10.24.2-p28"></a>
How large can $\varphi$ be? For a surface of pure water that stays in balance with its vapor, heat and vapor both leave by diffusion through still air. Their ratio follows from the thermal conductivity of air, 0.026 W m⁻¹ K⁻¹, the diffusivity of vapor, $2.5\times10^{-5}$ m² s⁻¹, and the rise of the saturated vapor density with temperature, $1.29\times10^{-3}$ kg m⁻³ K⁻¹ at 25 °C. Multiply the diffusivity by the vapor density slope and latent heat to get the heat carried by vapor per unit temperature gradient. Divide that product by the sum of the product and the thermal conductivity to obtain $\varphi$. These values give $\varphi=0.75$ and a wet signal of 0.40. For the 20 °C example, use $T=293.15$ K and a vapor density slope of about $1.005\times10^{-3}$ kg m⁻³ K⁻¹. Estimate the slope at either temperature by multiplying the saturated vapor density by $[\Lambda/(R_{\mathrm{vap}}T)-1]/T$ (ideal vapor and the Clausius–Clapeyron relation). The saturation pressures are about 2339 Pa at 20 °C and 3169 Pa at 25 °C. Keeping the transport coefficients and latent heat fixed at their values above gives $\varphi=0.702$ and $\varepsilon=0.194$, so the wet signal rises to 0.434 of the dry signal. Very small particles fall short of this limit because vapor exchange at their surface is slow.

</details>

<a id="theory-10.24.2-p29"></a>
Measurements show the direction clearly and the size less so. In the laboratory, Langridge and colleagues saw readings fall to as little as 0.4 of the expected value at 90% relative humidity for particles that take up water. The cell’s own response *rose* by about 1.25 times from dry air to 90%. A heat and vapor model did not reproduce the bias well, and they recommend working at 10% to 30% [[15]](#lang "Langridge et al. (2013) · abstract · Low bias at high humidity, change of cell response and recommended humidity range."). We have read only the abstract. Our ideal limit is also 0.40. The match is a coincidence and does not explain their result. Lewis and colleagues place the start of the effect at about 60% relative humidity, and include volatile particles too [[1]](#lewis "Lewis et al. (2009) · pp. 8960–8961, §4.3 · Mass transfer matters above about 60% relative humidity and for volatile aerosol."). Drying below 30% therefore leaves a margin. Between 30% and 60%, treat the bias as unknown.

<a id="theory-10.24.2-p30"></a>
A falling signal is not proof of evaporation. For biomass smoke at 870 nm, Lewis and colleagues saw photoacoustic absorption drop by 20% as humidity rose. They blame both evaporation and soot clusters that collapse when wet, which changes the true absorption [[1]](#lewis "Lewis et al. (2009) · abstract, p. 8949 · A 20% drop at 870 nm attributed to particle collapse and mass transfer."). A clear shell can push the other way and make soot absorb more, as in the work Lewis and colleagues cite [[1]](#lewis "Lewis et al. (2009) · p. 8956, §4 · Clear coatings around a carbon core found to enhance absorption."). In humid or coated aerosol, then, a photoacoustic cell mixes a real change in absorption with a change in how well it hears. Drying the sample removes the second, and with it the humid state you may have wanted to study.

### When the heat arrives late

<a id="theory-10.24.2-p31"></a>
Large particles bring one more limit, even when dry. They pass on their heat slowly. For a sphere of diameter $D$, with density 1800 kg m⁻³ and a heat capacity of 1000 J kg⁻¹ K⁻¹ (our assumptions), the time scale is $1800\times1000\,D^2/(12\times0.026)$ in SI units, where 0.026 W m⁻¹ K⁻¹ is the thermal conductivity of air. That is 6 µs at 1 µm, short beside a cycle of 670 µs, and the loss is under 0.2%. At 2.5 µm it is 5%. Coarse dust needs more care than soot does.

### Compare the two instruments

<a id="theory-10.24.2-p36"></a>
For dry, dark aerosol at moderate concentrations, either instrument serves once it is corrected or calibrated. As the aerosol brightens, prefer the photoacoustic cell. If you have only a filter at an albedo of 0.90 to 0.97, report the corrected value with its limit from [Equation 10.24.1.9](#theory-10.24.1-eq9), which grows from 22% to 55% across that range. That limit covers the two constants only. Errors in area, flow, noise and the nephelometer add to it. For violet light near traffic, remove NO₂ before trusting the cell. In very clean air neither is easy. The cell’s background takes over in short averages, while a filter can gather particles for hours but still carries its scattering error.

<a id="theory-10.24.2-p32"></a>
To compare them, put both beside the same air. Convert both results to the same air-volume conditions, meaning one temperature and pressure, and then to one color. If absorption follows a power law between the wavelengths $\lambda_1$ and $\lambda_2$, with the absorption Ångström exponent defined above,

<a id="theory-10.24.2-eq8"></a>
[Equation 10.24.2.8](#theory-10.24.2-eq8)

$$
\sigma_{\mathrm{ap}}(\lambda_2)=\sigma_{\mathrm{ap}}(\lambda_1)\left(\frac{\lambda_2}{\lambda_1}\right)^{-\text{exponent}} .
$$

<a id="theory-10.24.2-p37"></a>
The exponent must be measured or assumed, and it can differ between pairs of wavelengths. With an assumed exponent of 1.5, 10 Mm⁻¹ at 530 nm becomes 7.2 at 660 nm. For our soot the first program gives the factor directly. From 530 to 880 nm it is 0.601, so an infrared aethalometer and a green filter cannot be compared as they stand.

<a id="theory-10.24.2-p38"></a>
Then weigh the gap against both uncertainties. At an albedo of 0.90 the filter’s constants allow 22%, and 10 ppb of NO₂ above background adds the same 22% in green. A single gap of that size identifies nothing. A gap that keeps following scattering, humidity or NO₂ over many records says more than its size does, and the table lists what to look for. A test with the same air, dried, with NO₂ removed, at an albedo below about 0.9 and on a filter above a transmittance of 0.7, leaves the fewest excuses. If the gap still exceeds what both uncertainties can reasonably explain, suspect the constants $K_1$ and $K_2$, the calibration constant $B$, or particles unlike those used to calibrate either one.

| What you notice | A likely cause | What to check |
| --- | --- | --- |
| Filter value jumps up at each filter change | Loading correction too weak | Compare just before and just after, in steady air |
| Filter excess grows with scattering | $K_1$ or the scattering input may be wrong. Other causes include liquid-like organic matter on the fibers or evaporation in a humid photoacoustic cell | Dry both streams and vary scattering at fixed soot concentration to separate it from a calibration error. Plot the filter minus the photoacoustic value against $\sigma_{\mathrm{sp}}$, then against organic mass at similar scattering |
| Photoacoustic reading exceeds the filter result at the same 405 nm wavelength | Absorbing gas or a calibration bias at 405 nm | Measure particle-free air and check calibration with absorbing particles |
| Both instruments read higher at 405 nm than at 870 nm | Particles that absorb more strongly in violet light | Check the wavelength dependence after removing gas interference |
| Photoacoustic value drops as humidity rises | Evaporation of water or a volatile coating, or particles that changed shape | Dry the sample again. Recovery suggests evaporation, while a persistent shift may indicate a lasting change in shape |

<a id="theory-10.24.2-p33"></a>
These are first suspects, not proofs. Organic matter scatters too, so do not tune $K_1$ until you have ruled it out. Its effect has been large in some studies and absent in another. Two faults can cancel, and agreement between instruments that share a calibration means little.

### So when is attenuation a poor estimate?

> Attenuation counts every photon that fails to arrive. On a filter, extra crossings and light turned back inflate the raw value. With the instrument’s assumed spot area, a clean filter gives 2.2 times the absorption for soot alone and 2.5 times at an albedo of 0.90. First find out whether your file holds transmittance, raw attenuation, an instrument reading or corrected absorption. Apply only the missing steps, using scattering at the filter’s wavelength and the same reference temperature and pressure. Use this PSAP calibration only above a transmittance of 0.7. With the stated uncertainties, avoid relying on it above an albedo of 0.97, where the $K_1$ range alone moves it by half. In between, the two constants alone leave 16% for dark aerosol, 22% at an albedo of 0.90 and 55% at 0.97. Liquid-like organic matter can add an excess that no correction here removes.
>
> A photoacoustic cell ignores scattering but not gases or evaporating water. Remove NO₂, dry the sample below 30% relative humidity and check the calibration. Match wavelengths and compare the gap with the uncertainties of both instruments. In one study of dried fine aerosol, the corrected filter photometer read 1% to 45% above a photoacoustic cell.

<a id="theory-10.24.2-p34"></a>
Each wrong number in this section has a cause you can test. All of them rest on ideal spheres and on constants measured with other particles, so your own aerosol needs its own check. One check remains open. Absorption and scattering must add up to extinction, and extinction can be measured by itself. [Section 10.25](cavity-extinction.md), on cavity extinction and optical closure, asks whether they do.

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="lewis"></a>
[1] K. A. Lewis and coauthors (2009). Reduction in biomass burning aerosol light absorption upon humidification: roles of inorganically-induced hygroscopicity, particle collapse, and photoacoustic heat and mass transfer. *Atmospheric Chemistry and Physics* 9, 8949–8966. [doi:10.5194/acp-9-8949-2009](https://doi.org/10.5194/acp-9-8949-2009). Abstract, p. 8949. P. 8956, §4. §4.3, pp. 8960–8961, Eqs. 4–11. Return to [the clear coating](#theory-10.24.1-p2), [the signal equation](#theory-10.24.2-p2), [the split molecules](#theory-10.24.2-p19), [the evaporation model](#theory-10.24.2-p27), [the humidity bias](#theory-10.24.2-p29) or [the smoke experiment and the clear shell](#theory-10.24.2-p30).

<a id="bond"></a>
[2] Tami C. Bond, Theodore L. Anderson and Dave Campbell (1999). Calibration and intercomparison of filter-based measurements of visible light absorption by aerosols. *Aerosol Science and Technology* 30, 582–600. [doi:10.1080/027868299304435](https://doi.org/10.1080/027868299304435). [Copy at NOAA](https://gml.noaa.gov/aftp/aerosol/doc/articles/Bond_1999_AST_PSAP.pdf). Pp. 585–586, Eqs. 2, 3 and 6. Pp. 592–593, Tables 3 and 4. P. 595. P. 596, Eq. 12. Return to [the attenuation coefficient](#theory-10.24.1-p3), [the spot area](#theory-10.24.1-p7), [the loading function](#theory-10.24.1-p15), [the two constants](#theory-10.24.1-p16), [the stated limits and the fitted wavelength](#theory-10.24.1-p17), [the calibrated range](#theory-10.24.1-p23), [the calibration aerosols](#theory-10.24.1-p55) or [the coarse particles](#theory-10.24.1-p49).

<a id="psap"></a>
[3] S. R. Springston, C. Hayes, R. Trojanowski and C. Flynn (2025). *Particle Soot Absorption Photometer (PSAP) Instrument Handbook*. DOE/SC-ARM-TR-176. §§3–4, PDF pp. 8–11. Return to [the reporting conditions](#theory-10.24.1-p46) or [the station uncertainties and filter changes](#theory-10.24.1-p42).

<a id="davies19"></a>
[4] N. W. Davies and coauthors (2019). Evaluating biases in filter-based aerosol absorption measurements using photoacoustic spectroscopy. *Atmospheric Measurement Techniques* 12, 3417–3434. [doi:10.5194/amt-12-3417-2019](https://doi.org/10.5194/amt-12-3417-2019). Pp. 3418–3419. P. 3420, Eqs. 3–5 and 7–8, Table 1 and §2.1.3. Pp. 3423–3424, §2.2.3. P. 3426, Table 2. They report the results of Lack and colleagues (2008) and Cappa and colleagues (2008), which we have not read. Return to [the stated limits and the fitted wavelength](#theory-10.24.1-p17), [the measured slopes](#theory-10.24.1-p31), [the two-stream schemes](#theory-10.24.1-p50), [the organic bias](#theory-10.24.1-p43), [the second scheme](#theory-10.24.1-p33) or [the photoacoustic uncertainty](#theory-10.24.2-p13).

<a id="ogren17"></a>
[5] J. A. Ogren, J. Wendell, E. Andrews and P. J. Sheridan (2017). Continuous light absorption photometer for long-term studies. *Atmospheric Measurement Techniques* 10, 4805–4818. [doi:10.5194/amt-10-4805-2017](https://doi.org/10.5194/amt-10-4805-2017). Abstract, p. 4805. P. 4806, Eq. 3. Fig. 9, PDF p. 8. The revised correction is credited to J. A. Ogren (2010), [doi:10.1080/02786826.2010.482111](https://doi.org/10.1080/02786826.2010.482111), which we have not read. Return to [the station uncertainties and filter changes](#theory-10.24.1-p42) or [the revised form](#theory-10.24.1-p52).

<a id="muller"></a>
[6] T. Müller, A. Virkkula and J. A. Ogren (2014). Constrained two-stream algorithm for calculating aerosol light absorption coefficient from the Particle Soot Absorption Photometer. *Atmospheric Measurement Techniques* 7, 4049–4070. [doi:10.5194/amt-7-4049-2014](https://doi.org/10.5194/amt-7-4049-2014). P. 4058, Eqs. 28–30. Return to [the revised form](#theory-10.24.1-p52).

<a id="virk05"></a>
[7] A. Virkkula and coauthors (2005). Modification, calibration and a field test of an instrument for measuring light absorption by particles. *Aerosol Science and Technology* 39, 68–83. [doi:10.1080/027868290901963](https://doi.org/10.1080/027868290901963). [Copy at NOAA](https://gml.noaa.gov/aftp/aerosol/doc/articles/Virkkula_2005_AST_RAOS_3wPSAP.pdf). Pp. 74–75. We use it for the range of the repeated solution and not for its constants, which the 2010 paper replaced. Return to [the second scheme](#theory-10.24.1-p33).

<a id="virk10"></a>
[8] A. Virkkula (2010). Correction of the calibration of the 3-wavelength Particle Soot Absorption Photometer (3λ PSAP). *Aerosol Science and Technology* 44, 706–712. [doi:10.1080/02786826.2010.482110](https://doi.org/10.1080/02786826.2010.482110). We have read only the abstract. Return to [the second scheme](#theory-10.24.1-p33).

<a id="drin"></a>
[9] L. Drinovec and coauthors (2015). The “dual-spot” Aethalometer: an improved measurement of aerosol black carbon with real-time loading compensation. *Atmospheric Measurement Techniques* 8, 1965–1979. [doi:10.5194/amt-8-1965-2015](https://doi.org/10.5194/amt-8-1965-2015). P. 1968, Eq. 1. P. 1970, Eqs. 15–17. P. 1974, Table 3. Supplement, Table S2. The value 2.14 is credited to E. Weingartner and colleagues (2003), [doi:10.1016/S0021-8502(03)00359-8](https://doi.org/10.1016/S0021-8502%2803%2900359-8), which we have not read. Return to [the percentage attenuation](#theory-10.24.1-p34), [the tape constants](#theory-10.24.1-p35) or [the assumed cross section and the names](#theory-10.24.1-p38).

<a id="arn05"></a>
[10] W. P. Arnott, K. Hamasha, H. Moosmüller, P. J. Sheridan and J. A. Ogren (2005). Towards aerosol light-absorption measurements with a 7-wavelength aethalometer: evaluation with a photoacoustic instrument and 3-wavelength nephelometer. *Aerosol Science and Technology* 39, 17–29. [doi:10.1080/027868290901972](https://doi.org/10.1080/027868290901972). [Copy at NOAA](https://gml.noaa.gov/aftp/aerosol/doc/articles/Arnott_2005_AST_RAOS_aethalometer.pdf). Abstract, p. 17. P. 19 and Eq. 3. Return to [the tape’s scattering offset](#theory-10.24.1-p36) or [the older cross section](#theory-10.24.1-p53).

<a id="petz"></a>
[11] A. Petzold and coauthors (2013). Recommendations for reporting “black carbon” measurements. *Atmospheric Chemistry and Physics* 13, 8365–8379. [doi:10.5194/acp-13-8365-2013](https://doi.org/10.5194/acp-13-8365-2013). §5, p. 8373. Return to [the assumed cross section and the names](#theory-10.24.1-p38).

<a id="blu"></a>
[12] N. Bluvshtein and coauthors (2017). Calibration of a multi-pass photoacoustic spectrometer cell using light-absorbing aerosols. *Atmospheric Measurement Techniques* 10, 1203–1213. [doi:10.5194/amt-10-1203-2017](https://doi.org/10.5194/amt-10-1203-2017). P. 1204, Eqs. 1–2 and text. P. 1210. The NO₂ quantum yield is credited there to Troe (2000), which we have not read. Return to [the signal equation](#theory-10.24.2-p2), [the calibration conflict](#theory-10.24.2-p12) or [the split molecules](#theory-10.24.2-p19).

<a id="davies18"></a>
[13] N. W. Davies and coauthors (2018). On the accuracy of aerosol photoacoustic spectrometer calibrations using absorption by ozone. *Atmospheric Measurement Techniques* 11, 2313–2324. [doi:10.5194/amt-11-2313-2018](https://doi.org/10.5194/amt-11-2313-2018). Pp. 2317–2318 and 2322. Return to [the calibration conflict](#theory-10.24.2-p12).

<a id="vand"></a>
[14] A. C. Vandaele and coauthors (1996). Fourier transform measurement of NO₂ absorption cross-section in the visible range at room temperature. *Journal of Atmospheric Chemistry* 25, 289–305. [doi:10.1007/BF00053797](https://doi.org/10.1007/BF00053797). We used the data file for 294 K, 370–714 nm, from the [MPI-Mainz UV/VIS Spectral Atlas](https://uv-vis-spectral-atlas-mainz.org/uvvis/), and have not read the article. Return to [the gas cross sections](#theory-10.24.2-p16).

<a id="lang"></a>
[15] J. M. Langridge and coauthors (2013). Limitations of the photoacoustic technique for aerosol absorption measurement at high relative humidity. *Aerosol Science and Technology* 47. [doi:10.1080/02786826.2013.827324](https://doi.org/10.1080/02786826.2013.827324). We have read only the abstract. Return to [the humidity bias](#theory-10.24.2-p29).
