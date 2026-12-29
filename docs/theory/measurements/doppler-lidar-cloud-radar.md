---
theorySection: true
theorySymbols:
  f: local-frequency@theory-10.29.1-p2
  v: local-velocity-along-beam@theory-10.29.1-p2
  λ: local-wavelength@theory-10.29.1-p2
  φ: local-phase-of-return@theory-10.29.1-p4
  r: local-range@theory-10.29.1-p4
  t: local-time@theory-10.29.1-p4
  π: local-circle-constant@theory-10.29.1-p4
  w: local-upward-air-velocity@theory-10.29.1-p9
  D: diameter@theory-10.29.1-p9
  W: local-instrument-weight@theory-10.29.1-p11
  n: number-spectrum@theory-10.29.1-p11
  M: local-moment@theory-10.29.1-p13
  k: local-moment-order@theory-10.29.1-p13
  N: number-concentration@theory-10.29.1-p13
  s: local-log-width@theory-10.29.1-p13
  u: natural-log-size@theory-10.29.1-p14
  C: local-backscatter-cross-section@theory-10.29.2-p1
  K: local-dielectric-factor@theory-10.29.2-p2
  m: local-complex-refractive-index@theory-10.29.2-p2
  η: local-volume-reflectivity@theory-10.29.2-p5
  Z: local-reflectivity-factor@theory-10.29.2-p5
  L: local-liquid-water-content@theory-10.29.2-p31
  S: local-drizzle-share-of-reflectivity@theory-10.29.2-p22
  ε: local-relative-permittivity-of-water@theory-10.29.2-p15
  T: local-temperature@theory-10.29.2-p15
  i: local-imaginary-unit@theory-10.29.2-p15
  a: local-liquid-attenuation-per-water@theory-10.29.2-p37
  ρ: local-density-of-water@theory-10.29.2-p31
description: Read motion along the beam from a frequency shift, weigh a drop spectrum by the sixth power of diameter, and see how one drizzle drop per litre takes over a cloud radar's reflectivity and velocity.
---

# 10.29 Doppler lidar and cloud radar

<a id="theory-10.29"></a>
<a id="theory-10.29-fig1"></a>
![A dark panel holds many small cloud droplets and one drizzle drop about twelve times wider, labelled one drizzle drop among 100,000 cloud droplets. Three bars below give the drizzle drop's share: of the number, 1 in 100,000, an empty bar; of the water, 1.3 percent, a thin sliver; of the radar echo, 90 percent, a nearly full bar. Underneath: radar weighs each drop by diameter to the sixth power.](../../images/doppler-lidar-cloud-radar/toc.svg)

<a id="theory-10.29-p1"></a>
Can a few drizzle drops dominate a cloud observation? Drizzle drops are about 0.05 to 0.5 mm across, roughly ten times wider than cloud droplets. The answer is yes for a cloud radar, if the drops are large or numerous enough, and no for the water and the light. [Section 10.27](elastic-lidar.md) and [Section 10.28](raman-hsrl-lidar.md) measured how much light particles send back and how much they remove from the beam, their extinction. This section adds three things. The first is motion. Light or radio waves returned by a moving drop change frequency, and the change gives the drop's speed along the beam. The second is a new weighting. A cloud radar sends millimetre waves, far longer than any cloud drop, and at that long wavelength each drop returns power in proportion to the sixth power of its diameter. The sum of those sixth powers over all drops is the radar reflectivity. Liquid water goes as the third power and a lidar's signal roughly as the second. The third is reach. A lidar, which sends laser pulses, loses its beam within about 50 m of liquid cloud. A millimetre radio wave crosses the whole layer.

<a id="theory-10.29-p2"></a>
Take a calculated cloud of 100 droplets per cm³ near 16 µm, and add one drizzle drop of about 200 µm to each litre. That is one drop in 100,000. It holds 1.3% of the liquid water. It supplies 90% of the radar reflectivity. Drops fall through the air, large ones faster, and the radar's mean velocity counts each drop by the power it returns. In an updraft of 0.5 m s⁻¹ that mean changes from 0.46 m s⁻¹ upward to 0.34 m s⁻¹ downward. A radar reflectivity is not the water of a cloud layer, and it cannot count the droplets.

## Knowledge graph

<a id="theory-10.29-fig2"></a>
<img src="../../images/doppler-lidar-cloud-radar/graph.svg" width="440" alt="A map read from top to bottom. A cloud with a little drizzle holds many small droplets, 100 per cubic centimetre near 16 micrometres, and few large drops, 1 per litre near 200 micrometres. The same drops are weighed three ways. Light, as a lidar sees it, goes as diameter squared: extinction 50.5 per kilometre, so the beam is gone within about 50 metres; drizzle share 0.13 percent. Liquid water goes as diameter cubed: 0.362 grams per cubic metre, drizzle share 1.3 percent. Radar reflectivity goes as diameter to the sixth power: minus 8.9 dBZ, a beam that crosses the whole layer, drizzle share 90 percent, so drizzle owns the echo. Lidar and radar can also measure motion: the Doppler frequency shift is minus twice the velocity divided by the wavelength, with velocity positive away from the instrument, and gives the speed of the drops along the beam. The lidar velocity stays near the air motion, but only in the first metres of cloud. For the radar, averaged over the echo, it is the radar mean velocity, air motion minus fall speed with each drop weighted by diameter to the sixth. In air rising at 0.5 metres per second it reads plus 0.46 metres per second, upward, for cloud only and minus 0.34, downward, with drizzle: it follows the drizzle, not the air. The spectrum shows two peaks if turbulence is weak. Left open: cloud radar alone cannot give droplet number, because twice the droplets in the same water lowers reflectivity by only 3 decibels, the size of the calibration uncertainty; a test needs a withheld cloud-probe spectrum and an independent air motion." />

<a id="theory-10.29-p3"></a>
Read the map from the top. It starts with the cloud used on this page, many small droplets and a few drizzle drops. The same drops are weighed three ways. Light, as a lidar sees it, goes roughly as the square of the diameter. Liquid water goes as the cube. Radar reflectivity goes as the sixth power, which Section 10.29.2 derives. The drizzle is 0.13% of the extinction and 1.3% of the water, and 90% of the reflectivity. The reflectivity is quoted in dBZ, a decibel scale defined in Section 10.29.2. The page takes motion first, then the weighting.

<a id="theory-10.29-p4"></a>
The lower half of the map is about motion. Section 10.29.1 shows that the frequency shift of a return gives the velocity of the drops along the beam, which is the air motion minus their fall speed. The lidar's velocity stays near the air motion, but only in the first metres of cloud, where its beam ends. The radar's beam crosses the whole layer. A radar reports the mean over its echo, with each drop counted by the sixth power of its diameter. In air rising at 0.5 m s⁻¹ it reads +0.46 m s⁻¹ for the cloud alone and −0.34 m s⁻¹ with drizzle. Read as air motion, that is wrong in sign. A radar also records how its echo is spread over velocity, the Doppler spectrum. It shows cloud and drizzle as two peaks if turbulence is weak. The dashed box is what a cloud radar alone leaves open, the number of droplets. Twice the droplets in the same water lower the reflectivity by 3 dB, which is the size of the radar's calibration uncertainty. The cloud probe named in the box is an instrument carried through the cloud that sizes drops one at a time. All numbers on the map are calculated for a synthetic spectrum.

<a id="theory-10.29.1"></a>
## 10.29.1 Doppler shifts and velocity weighting

<a id="theory-10.29.1-p1"></a>
This subsection shows how a frequency gives a velocity, and whose velocity it is. Two instruments stand side by side and point straight up. A Doppler lidar sends infrared laser pulses. The Doppler lidar of the U.S. Atmospheric Radiation Measurement (ARM) facility sends 1548 nm, and its light is returned by aerosol and cloud particles, because molecules scatter very little in the infrared [[1]](#dl "Newsom and Krishnamurthy (2022) · §6.1, p. 33 · Wavelength, the scatterers and the weakness of molecular scattering in the infrared."). A cloud radar sends radio pulses with a wavelength of a few millimetres. The ARM zenith radar, KAZR, works at about 35 GHz. For each height it reports how strong the return is and the mean velocity of the scatterers. It also reports the spread of their velocities and their full spectrum. Section 10.29.2 defines these as the reflectivity, the mean Doppler velocity, the spectrum width and the Doppler spectrum [[2]](#kazr "Widener et al. (2012) · §1.1, pp. 1–2 · A zenith-pointing Doppler cloud radar at about 35 GHz and the moments it records."). Other cloud radars work near 94 GHz. Our calculations use 34.86 GHz, a wavelength of 8.60 mm, and 94 GHz, 3.19 mm. Both instruments find range from the delay of the return, as the lidar of [Section 10.27](elastic-lidar.md#theory-10.27.1) did.

### A moving drop changes the frequency

<a id="theory-10.29.1-p2"></a>
Let $v$ be the velocity of a scatterer along the beam, in m s⁻¹, counted positive when it moves away from the instrument. Let $\lambda$ be the wavelength sent, in m, and $\Delta f$ the change in frequency of the return, in Hz. The return of a scatterer moving away comes back lower in frequency.

<a id="theory-10.29.1-eq1"></a>
[Equation 10.29.1.1](#theory-10.29.1-eq1)

$$
\Delta f=-\frac{2v}{\lambda}
$$

<a id="theory-10.29.1-p3"></a>
The factor 2 is there because the wave travels out and back. [Section 10.28](raman-hsrl-lidar.md#theory-10.28.1) used the same relation for the random motion of air molecules. Here it is used for the steady motion of drops. Both ARM instruments count velocity as positive away from the instrument [[1]](#dl "Newsom and Krishnamurthy (2022) · §6.1, p. 36, Eq. 39 · Radial velocity from the frequency shift, positive away from the lidar.") [[2]](#kazr "Widener et al. (2012) · §5.1, p. 6 · Data file header: positive velocity is motion away from the radar."). For an instrument that looks straight up, positive is upward. A falling drop reads negative. We keep this sign throughout. Section 10.28 wrote only the size of the shift, $2v/\lambda$. We add the sign.

<details class="theory-proof">
<summary>Show full derivation · The two-way path and the factor 2</summary>

<a id="theory-10.29.1-p4"></a>
Let $r$ be the range of the scatterer, in m, and $t$ the time, in s. The wave goes out and back, a path of $2r$. Each wavelength of path delays the return by one cycle, so the phase $\phi$ of the return, in radians and measured against the wave still being sent, lags by $2\pi$ for each wavelength.

<a id="theory-10.29.1-eq2" tabindex="-1"></a>
[Equation 10.29.1.2](#theory-10.29.1-eq2) · phase of the return

$$
\phi(t)=-\frac{2\pi}{\lambda}\,2r(t)
$$

<a id="theory-10.29.1-p5"></a>
The rate of change of this phase difference, divided by $2\pi$, is the change in frequency. The scatterer moves away at $v=dr/dt$.

<a id="theory-10.29.1-eq3" tabindex="-1"></a>
[Equation 10.29.1.3](#theory-10.29.1-eq3) · frequency change

$$
\Delta f=\frac{1}{2\pi}\frac{d\phi}{dt}=-\frac{2}{\lambda}\frac{dr}{dt}=-\frac{2v}{\lambda}
$$

<a id="theory-10.29.1-p6"></a>
Only motion along the beam changes $r$, so motion across the beam is not seen. The result holds for speeds far below the speed of light.

</details>

<a id="theory-10.29.1-p7"></a>
The shifts are small. For 1 m s⁻¹, [Equation 10.29.1.1](#theory-10.29.1-eq1) gives 1.292 MHz at 1548 nm, 233 Hz at 8.60 mm and 627 Hz at 3.19 mm. Light at 1548 nm has a frequency near 194 THz, so the lidar must find a change of 7 parts in a billion. Compare the iodine filter of [Section 10.28](raman-hsrl-lidar.md#theory-10.28.1). At its own wavelength of 532 nm, 1 m s⁻¹ shifts the light by 3.76 MHz. The filter was 1.8 GHz wide, about 480 times that, so a filter of that kind cannot resolve such a shift. These instruments take another way. Both keep a steady copy of the wave they sent and add the return to it. The sum rises and falls slowly, at the difference between the two frequencies, as two notes close in pitch make a slow beat. The instrument measures that beat. This is called heterodyne detection, or coherent detection, because it uses the phase of the wave and not only its power. The lidar offsets its pulse in frequency, so that the beat tells an approaching scatterer from a receding one [[1]](#dl "Newsom and Krishnamurthy (2022) · §6.1, pp. 33–35, Eqs. 28–38 · The return is mixed with a continuous local oscillator and the pulse is offset in frequency.").

<a id="theory-10.29.1-p8"></a>
A frequency can be resolved to about one over the time spent watching it. Two velocities 0.1 m s⁻¹ apart differ in shift by $2\times0.1$ m s⁻¹ over $\lambda$, so the time needed to separate them in one spectrum is $\lambda/(2\times0.1\ \mathrm{m\,s^{-1}})$. That is 7.7 µs at 1548 nm, 43 ms at 8.60 mm and 16 ms at 3.19 mm. For the lidar this is long. In 7.7 µs its light covers 1.16 km of range, out and back. A range step of 100 m lasts 0.67 µs and separates only velocities 1.2 m s⁻¹ apart. That is more than the 0.9 m s⁻¹ that Section 10.29.2 finds between cloud droplets and drizzle. A radar gets its long watch from many pulses returned from one range, so telling two peaks apart belongs to the radar. The one-over-time rule limits only the separation of two peaks. The centre of a single peak can be found much more finely by averaging many pulses, so the uncertainty of a mean velocity is not set by this rule. The KAZR handbook lists 0.1 m s⁻¹ as the uncertainty of the mean velocity [[2]](#kazr "Widener et al. (2012) · Table 3, p. 8 · Uncertainties of reflectivity, mean Doppler velocity and spectrum width.").

### What moves

<a id="theory-10.29.1-p9"></a>
The instrument measures the velocity of the scatterers, not of the air [[1]](#dl "Newsom and Krishnamurthy (2022) · §6.1, p. 36 · The radial velocity is that of the scatterers."). The scatterers here are cloud droplets and drizzle. By drizzle we mean drops between about 0.05 and 0.5 mm in diameter. Definitions differ, and one text sets the lower edge at a radius of 25 µm [[3]](#lohmann "Lohmann and Mahrt (2026) · Chapter 1, Table 1.2 · Size ranges of cloud droplets and drizzle drops."). A drop of diameter $D$, in m, is carried by the air and falls through it. Let $w$ be the upward velocity of the air, in m s⁻¹, and $v_{\mathrm{fall}}(D)$ the terminal fall speed, the steady speed at which drag balances weight, as a positive number in m s⁻¹.

<a id="theory-10.29.1-eq4"></a>
[Equation 10.29.1.4](#theory-10.29.1-eq4)

$$
v(D)=w-v_{\mathrm{fall}}(D)
$$

<a id="theory-10.29.1-p10"></a>
[Equation 10.29.1.4](#theory-10.29.1-eq4) is [Equation 3.3.3.1](../properties/drag-inertia-settling.md#theory-3.3.3-eq1) with upward positive. Section 3.3.3 wrote the air velocity as $u$ and the settling speed as $w_s$, with downward positive, and used $w$ for the relative velocity. Our $w$ is its $-u$ and our $v_{\mathrm{fall}}$ its $w_s$. Fall speed grows quickly with size. For still air at 288.15 K and 1013.25 hPa, a rigid water sphere of 16 µm falls at 0.79 cm s⁻¹. One of 100 µm falls at 0.25 m s⁻¹, one of 200 µm at 0.71 m s⁻¹ and one of 400 µm at 1.61 m s⁻¹. These are our calculations with a drag law for rigid spheres, described under "What Particula supplies". They are not measurements. At cloud height, where the air is thinner, drizzle drops fall a few percent faster. A cloud droplet is therefore close to a tracer of the air, and a drizzle drop is not.

### Every instrument takes a weighted mean

<a id="theory-10.29.1-p11"></a>
A pulse fills a volume that holds many drops of many sizes. Let $n(D)$ be the number spectrum, so that $n(D)\,dD$ is the number of drops per m³ with diameters between $D$ and $D+dD$. Let $W(D)$ be the power one drop of diameter $D$ returns to the instrument, in any unit. The drops sit at random positions and move relative to each other, so their returns arrive with random phases. In the average over many pulses the cross terms between different drops cancel, and the powers of the drops add. The mean velocity the instrument reports is then the mean over drops, each counted by the power it returns.

<a id="theory-10.29.1-eq5"></a>
[Equation 10.29.1.5](#theory-10.29.1-eq5)

$$
\bar v=w-\frac{\int_0^\infty W(D)\,v_{\mathrm{fall}}(D)\,n(D)\,dD}{\int_0^\infty W(D)\,n(D)\,dD}
$$

<a id="theory-10.29.1-p12"></a>
This assumes one air velocity in the volume. Section 10.29.2 adds turbulence. The mean $\bar v$ is the air velocity only if the drops that carry the weight fall slowly. Which drops carry the weight depends on $W$, and $W$ depends on the instrument. For light, a drop much larger than the wavelength returns power roughly in proportion to its cross-sectional area, so $W$ goes about as $D^2$. For a radar, Section 10.29.2 shows that $W$ goes as $D^6$.

<a id="theory-10.29.1-p13"></a>
The moment of order $k$ is $M_k=\int D^k n(D)\,dD$, as in [Equation 3.2.1.1](../properties/modes-moments.md#theory-3.2.1-eq1). $M_0$ is the number concentration $N$, in m⁻³. We use one calculated cloud throughout. It is synthetic, not a measured spectrum. A mode is one hump of the spectrum. The cloud mode has $N=100$ cm⁻³ and a lognormal spectrum, a bell curve in $\ln D$, with a median diameter $D_{\mathrm{med}}$ of 16 µm and a geometric standard deviation of 1.4, the factor in diameter that one standard deviation in $\ln D$ spans. We write $s$ for the natural logarithm of the geometric standard deviation, so $s=\ln 1.4$. For such a spectrum every moment has a closed form. The lidar's $D^2$ and the radar's $D^6$ are the moments $M_2$ and $M_6$. These are moments in size.

<a id="theory-10.29.1-eq6"></a>
[Equation 10.29.1.6](#theory-10.29.1-eq6)

$$
M_k=N\,D_{\mathrm{med}}^{\,k}\,e^{k^2s^2/2}
$$

<details class="theory-proof">
<summary>Show full derivation · Moments of a lognormal spectrum</summary>

<a id="theory-10.29.1-p14"></a>
Write $u=\ln D$. The lognormal spectrum is a normal curve in $u$, centred at $\ln D_{\mathrm{med}}$ with standard deviation $s$.

<a id="theory-10.29.1-eq7" tabindex="-1"></a>
[Equation 10.29.1.7](#theory-10.29.1-eq7) · lognormal spectrum

$$
n(D)\,dD=\frac{N}{\sqrt{2\pi}\,s}\exp\!\left[-\frac{(u-\ln D_{\mathrm{med}})^2}{2s^2}\right]du
$$

<a id="theory-10.29.1-p15"></a>
Since $D^k=e^{ku}$, the moment is an integral of $e^{ku}$ times a normal curve. Add the two exponents and complete the square in $u$.

<a id="theory-10.29.1-eq8" tabindex="-1"></a>
[Equation 10.29.1.8](#theory-10.29.1-eq8) · completing the square

$$
ku-\frac{(u-\ln D_{\mathrm{med}})^2}{2s^2}=-\frac{(u-\ln D_{\mathrm{med}}-ks^2)^2}{2s^2}+k\ln D_{\mathrm{med}}+\frac{k^2s^2}{2}
$$

<a id="theory-10.29.1-p16"></a>
The first term on the right is a normal curve centred at $\ln D_{\mathrm{med}}+ks^2$. With the factor in front it integrates to $N$. The other two terms do not depend on $u$. They give $e^{k\ln D_{\mathrm{med}}}=D_{\mathrm{med}}^{\,k}$ and $e^{k^2s^2/2}$.

<a id="theory-10.29.1-eq9" tabindex="-1"></a>
[Equation 10.29.1.9](#theory-10.29.1-eq9) · the moment

$$
M_k=\int_{-\infty}^{\infty}e^{ku}\,\frac{N}{\sqrt{2\pi}\,s}\exp\!\left[-\frac{(u-\ln D_{\mathrm{med}})^2}{2s^2}\right]du
=N\,D_{\mathrm{med}}^{\,k}\,e^{k^2s^2/2}
$$

<a id="theory-10.29.1-p17"></a>
The same step shows where the weight sits. Weighting by $D^k$ moves the median of the curve from $D_{\mathrm{med}}$ to $D_{\mathrm{med}}\,e^{ks^2}$. For our cloud mode half the number is below 16 µm, and half the sixth moment is above 31.6 µm.

</details>

<a id="theory-10.29.1-p18"></a>
The factor $e^{k^2s^2/2}$ is 1.25 for $k=2$, 1.66 for $k=3$ and 7.67 for $k=6$ in the cloud mode. A wide spectrum has much more sixth moment than its median suggests.

### Letters that change meaning

<a id="theory-10.29.1-p19"></a>
Several letters change meaning from Sections 10.27 and 10.28. The table lists them, with those that Section 10.29.2 introduces. $\lambda$, $r$, $D$ and $v$ keep their meanings. Part I wrote the geometric standard deviation as $\sigma_g$. We use $s=\ln\sigma_g$ and keep $\sigma$ free, since it was the extinction coefficient of the last two sections.

| Letter | Here | In Sections 10.27 and 10.28 |
| --- | --- | --- |
| $N$, $n$ | number of drops per volume, number spectrum | photons per pulse, nitrogen number density, number of bins |
| $k$, $M_k$ | order of a moment, the moment | inverse lidar ratio, Ångström exponent, signal counts |
| $f$, $t$ | frequency, time | detected fraction, travel or averaging time |
| $u$ | logarithm of diameter | position in the window (the air velocity in Section 3.3.3) |
| $w$, $W$ | upward air velocity, weight of a drop | layer thickness |
| $C$ | cross section of a drop | calibration constant |
| $K$ | dielectric factor | reference ratio, slope kernel |
| $\eta$, $Z$ | volume reflectivity, reflectivity factor | multiple-scattering factor, adjusted signal |
| $L$, $\rho$ | liquid water content, density of water | window length, count rate |
| $S$ | drizzle share of $Z$ | lidar ratio |
| $T$ | temperature | one-way transmission |
| $\varepsilon$, $i$ | permittivity of water, imaginary unit | relative signal error, bin number |

### The lidar sees the base of the cloud

<a id="theory-10.29.1-p20"></a>
A droplet far larger than the wavelength of light removes about twice its cross-sectional area from a beam. The [extinction coefficient](../optics/population-extinction.md#theory-8.3.1-eq1) of the cloud, written $\beta_{\mathrm{ext}}$ in Section 8.3, is then $(\pi/2)M_2$. With [Equation 10.29.1.6](#theory-10.29.1-eq6) that is 50.4 km⁻¹ for the cloud mode. The [optical depth](../optics/population-extinction.md#theory-8.3.3-eq1) reaches one 19.8 m into the cloud. The return crosses that path twice. After 45.7 m of the cloud mode alone only 1% of the light comes back. A cloud with the extinction of 20 km⁻¹ used in Section 10.27 would take 115 m to do the same. Scattering more than once, which [Section 10.27](elastic-lidar.md#theory-10.27.2) discussed, returns some extra light and does not change the scale. A lidar is extinguished within tens of metres of liquid cloud. It still marks the cloud base, even with drizzle falling below [[4]](#hogan "Hogan et al. (2005) · abstract and §4 · Rapid attenuation of the lidar signal in liquid cloud locates the cloud base.").

<a id="theory-10.29.1-p21"></a>
The lidar's velocity is a weighted mean too, with $W$ near $D^2$. In the lowest metres of the cloud it follows the cloud droplets. Their extinction-weighted fall speed is 1.5 cm s⁻¹ in our cloud mode. In air rising at 0.5 m s⁻¹ such a lidar would read +0.4846 m s⁻¹, and +0.4835 m s⁻¹ with the drizzle of Section 10.29.2 inside the cloud, a difference far below what an instrument resolves. So its velocity there is close to the air velocity. Below the cloud it follows aerosol particles, but only where no drizzle is falling. The drizzle mode of Section 10.29.2 (1 drop per litre, median 200 µm, geometric standard deviation 1.2) alone has an extinction of 0.067 km⁻¹, and its drops fall at 0.79 m s⁻¹ when weighted by extinction. As a rough guide, where the aerosol extinction is no larger than that, the drizzle pulls the lidar's velocity down as well. We weigh the lidar by extinction. Its true weight is backscatter. The two agree only if cloud and drizzle drops share one lidar ratio, which we assume. We have not calculated an aerosol return at 1548 nm, so we give no size for this bias. The radar passes through the whole cloud. What it weighs is the subject of the next subsection.

<a id="theory-10.29.2"></a>
## 10.29.2 Radar moments, attenuation and drizzle

### Why the sixth power

<a id="theory-10.29.2-p1"></a>
A water drop much smaller than the radar wavelength sits in a field that is the same all through it. The field pulls the charges in every part of the drop the same way, so the drop becomes one small antenna, a dipole. Its strength is proportional to the amount of water, that is to the volume, $D^3$. Radiated power goes as the square of the strength, so as $D^6$. This is the limit of [Equation 8.2.2.3](../optics/sphere-limits.md#theory-8.2.2-eq3), where the total scattered power already grew as $D^6/\lambda^4$. Radar texts call it the Rayleigh regime. The name refers to drops small against the wavelength. It is the same physics as the scattering by air molecules in Sections 10.27 and 10.28, applied to a different scatterer. Radar work quotes backscatter, not total scattering, so two factors enter. Radar work defines the backscatter cross section $C_{\mathrm{back}}$, in m², from the power a drop sends straight back per steradian, divided by the incoming power per area. That ratio is multiplied by $4\pi$. The result is 3/2 of the total of Equation 8.2.2.3, as the derivation below shows [[3]](#lohmann "Lohmann and Mahrt (2026) · §10.3.1, p. 321, Eq. 10.6 · Backscatter cross section of a sphere small against the wavelength.").

<a id="theory-10.29.2-eq1"></a>
[Equation 10.29.2.1](#theory-10.29.2-eq1)

$$
C_{\mathrm{back}}=\frac{\pi^5\,|K|^2\,D^6}{\lambda^4}
$$

<a id="theory-10.29.2-p2"></a>
$K$ is the dielectric factor and $m$ the complex refractive index of water at the radar frequency. Neither has a unit.

<a id="theory-10.29.2-eq2"></a>
[Equation 10.29.2.2](#theory-10.29.2-eq2)

$$
K=\frac{m^2-1}{m^2+2}
$$

<details class="theory-proof">
<summary>Show full derivation · The factor 3/2</summary>

<a id="theory-10.29.2-p3"></a>
A small sphere scatters as a dipole. Averaged over the two polarizations, the power it sends into a direction at angle $\theta$ from the beam goes as $1+\cos^2\theta$. The mean of $1+\cos^2\theta$ over all directions is 4/3. Straight back, $\cos^2\theta=1$ and the value is 2. So the dipole sends $2\div(4/3)=3/2$ as much straight back as it does on average. This is the same 3/2 that gave molecules a lidar ratio of $8\pi/3$ sr in Section 10.27, which is $4\pi$ divided by 3/2. The total cross section of Equation 8.2.2.3, for a drop in air, is $(2\pi^5/3)|K|^2D^6/\lambda^4$.

<a id="theory-10.29.2-eq3" tabindex="-1"></a>
[Equation 10.29.2.3](#theory-10.29.2-eq3) · backscatter from the total

$$
C_{\mathrm{back}}=\frac{3}{2}\cdot\frac{2\pi^5}{3}\,\frac{|K|^2D^6}{\lambda^4}=\frac{\pi^5\,|K|^2\,D^6}{\lambda^4}
$$

</details>

<a id="theory-10.29.2-p4"></a>
Note that $C_{\mathrm{back}}$ here already holds the $4\pi$ that the backscatter coefficient $\beta$ of Sections 10.27 and 10.28 left out.

<a id="theory-10.29.2-p5"></a>
Add the cross sections of all drops in a cubic metre. The sum is the volume reflectivity $\eta$, in m⁻¹. All that depends on the drops is the sixth moment, which is named the radar reflectivity factor $Z$ [[3]](#lohmann "Lohmann and Mahrt (2026) · §10.3.1, p. 322, Eqs. 10.8–10.9 · Reflectivity factor as the sum of the sixth powers of the diameters, and its decibel unit."). The first line below is our own step, [Equation 10.29.2.1](#theory-10.29.2-eq1) summed over the spectrum.

<a id="theory-10.29.2-eq4"></a>
[Equation 10.29.2.4](#theory-10.29.2-eq4)

$$
\begin{aligned}
\eta&=\int_0^\infty C_{\mathrm{back}}(D)\,n(D)\,dD=\frac{\pi^5|K|^2}{\lambda^4}\,Z,\\
Z&=\int_0^\infty D^6\,n(D)\,dD=M_6
\end{aligned}
$$

<a id="theory-10.29.2-p6"></a>
$Z$ is given in mm⁶ m⁻³, diameters in mm and number per m³. One mm⁶ m⁻³ is 10⁻¹⁸ m³. Values span many powers of ten, so they are quoted on a decibel scale, 10 times the base-ten logarithm of $Z$ over 1 mm⁶ m⁻³, written dBZ. Ten dB is a factor of 10 and 3 dB is a factor of 2.0. The radar does not measure $Z$ directly. It measures power and converts it with a calibration constant, the range, the losses along the path and a value of $|K|^2$ [[2]](#kazr "Widener et al. (2012) · pp. 7 and 10 · Reflectivity from the radar equation with a calibration constant, path loss and the dielectric factor of water."). The calibration constant, the losses and $|K|^2$ are outside inputs.

### One drizzle drop per litre

<a id="theory-10.29.2-p7"></a>
Now add drizzle to the cloud of Section 10.29.1. The drizzle mode is lognormal with a median diameter of 200 µm and a geometric standard deviation of 1.2, and holds 1000 drops per m³, one per litre. The table gives four moments of each mode, from [Equation 10.29.1.6](#theory-10.29.1-eq6). Liquid water content is the mass of liquid per volume of air, $(\pi/6)\rho_{\mathrm{water}}M_3$ with a water density of 1000 kg m⁻³. All values are calculated for these synthetic spectra.

| | Number, $M_0$ (m⁻³) | Extinction, from $M_2$ (km⁻¹) | Liquid water, from $M_3$ (g m⁻³) | $Z=M_6$ (mm⁶ m⁻³) | dBZ |
| --- | --- | --- | --- | --- | --- |
| Cloud mode | 100,000,000 | 50.43 | 0.3570 | 0.0129 | −18.90 |
| Drizzle mode | 1000 | 0.067 | 0.0049 | 0.1164 | −9.34 |
| Both | 100,001,000 | 50.50 | 0.3618 | 0.1293 | −8.88 |
| Drizzle share (last column: gain over the cloud mode) | 1 in 100,000 | 0.13% | 1.3% | 90% | +10.02 dB |

<a id="theory-10.29.2-p8"></a>
Read the bottom row from left to right. The same thousand drops are a hundred-thousandth of the number, a thousandth of what a lidar or a sun photometer responds to, a hundredth of the water and nine tenths of the radar signal. Fewer are needed to match the cloud. A drizzle mode of 111 drops per m³, one in nine litres, has the same $Z$ as all the cloud droplets together.

<a id="theory-10.29.2-fig1"></a>
![Two stacked panels on a logarithmic diameter axis from 2 to 600 micrometres. In the first, number peaks at 16 micrometres, extinction at 20 and water at 22, all about 1.2 high and all in the cloud mode; reflectivity has a small bump of 0.12 near 32 micrometres and a tall peak of 1.97 near 245 micrometres in the drizzle mode. In the second, the running totals of number, extinction and water rise between 8 and 50 micrometres to 99.999, 99.87 and 98.65 percent at 80 micrometres; reflectivity is 9.9 percent there and climbs to 100 percent only between 180 and 400 micrometres.](../../images/doppler-lidar-cloud-radar/moments.svg)

<a id="theory-10.29.2-p9"></a>
**Figure 10.29.2.1.** (a) Where number (solid), light extinction (∝ $D^2$, dashed), liquid water (∝ $D^3$, dash-dot) and radar reflectivity (∝ $D^6$, dotted) sit along the diameter axis for the worked cloud with drizzle; each curve is the share per unit $\ln D$ and has unit area. (b) The same four as running totals from the smallest drops upward. Number, extinction and water are almost complete before the drizzle mode begins; reflectivity has reached only 10% at 80 µm (vertical line), and the other 90% comes from the drizzle. Calculated for a synthetic spectrum: 100 cm⁻³ with median 16 µm and 1 per litre with median 200 µm.

<a id="theory-10.29.2-p10"></a>
How far the result reaches depends on the size and number of the drizzle drops. The next table changes both. Each row is one case. The worked case is in bold.

| Drizzle median | Drops per litre | Total (dBZ) | Drizzle share of $Z$ | Drizzle share of water |
| --- | --- | --- | --- | --- |
| 100 µm | 0.1 | −18.8 | 1.4% | 0.017% |
| 100 µm | 1 | −18.3 | 12% | 0.17% |
| 100 µm | 10 | −15.1 | 59% | 1.7% |
| 200 µm | 0.1 | −16.1 | 47% | 0.14% |
| **200 µm** | **1** | **−8.9** | **90%** | **1.3%** |
| 200 µm | 10 | +0.7 | 98.9% | 12% |
| 400 µm | 0.1 | −1.2 | 98% | 1.1% |
| 400 µm | 1 | +8.7 | 99.8% | 9.8% |
| 400 µm | 10 | +18.7 | 99.98% | 52% |

<a id="theory-10.29.2-p11"></a>
Drops of 100 µm must be common before they matter. Drops of 400 µm take over at one in ten litres. At 10 per litre and 400 µm the drizzle holds half the water. That is light rain, not a trace. In every cell the share of $Z$ is far above the share of water. Measurements agree in kind. Drops larger than about 50 µm can dominate the reflectivity of stratocumulus while adding almost nothing to its liquid water [[4]](#hogan "Hogan et al. (2005) · §1 · Drizzle drops dominate reflectivity yet contribute negligibly to liquid water content."). One textbook table lists typical values of −40 to −20 dBZ for cloud droplets and −20 to 0 dBZ for drizzle [[3]](#lohmann "Lohmann and Mahrt (2026) · §10.3.1, p. 323, Table 10.2 · Typical reflectivities of cloud droplets and drizzle."). These are typical ranges, not thresholds. Our cloud mode alone, at −18.9 dBZ, already sits just above the first range, because it is wide and holds a good deal of water. The radar calculation starts with the drops already present. For [how collisions change the spectrum](../clouds/droplet-spectra-warm-rain.md#theory-6.2.4-p1), follow the drops as they grow.

<a id="theory-10.29.2-p12"></a>
The result also depends on how wide the cloud mode is. Keep the number at 100 cm⁻³ and the water at 0.357 g m⁻³, and change the geometric standard deviation. At 1.2 the median is 18.0 µm, the cloud mode gives −22.0 dBZ, and one drizzle drop per litre holds 95% of $Z$. At 1.4, our case, it holds 90%. At 1.6 the median is 13.6 µm, the cloud mode gives −14.7 dBZ, and the drizzle holds 77%. Fewer droplets at the same water act the same way. With 30 cm⁻³ the cloud mode gives −13.7 dBZ, the drizzle holds 73% of a total of −8.0 dBZ, and the reading is −0.20 m s⁻¹. The sixth-power mechanism stands in every case. The 90% belongs to our choice of width and droplet number.

### Where the sixth power stops

<a id="theory-10.29.2-p13"></a>
A common illustration goes as follows. One drop of 5 mm diameter in a cubic metre has $Z=5^6=15{,}625$ mm⁶ m⁻³. So do 15,625 drops of 1 mm, which hold 125 times more water [[3]](#lohmann "Lohmann and Mahrt (2026) · §10.3.1, p. 322 · One large drop and 15,625 small drops with the same reflectivity factor."). The arithmetic is right, and it belongs to weather radars with wavelengths of several centimetres. It does not carry over to a cloud radar. What decides is the size parameter $\pi D/\lambda$ of [Equation 8.2.1.1](../optics/sphere-limits.md#theory-8.2.1-eq1). [Equation 10.29.2.1](#theory-10.29.2-eq1) needs it to be small. For a 5 mm drop it is 1.8 at 8.60 mm and 4.9 at 3.19 mm.

<a id="theory-10.29.2-p14"></a>
The sixth-power law is good to a few percent below about half a millimetre. It is off by 3 dB at a diameter of 2.9 mm for the 8.60 mm wavelength, and already at 1.05 mm for the 3.19 mm wavelength. We tested [Equation 10.29.2.1](#theory-10.29.2-eq1) against the full solution for a sphere, with Particula's Mie code. The refractive index of water at 10 °C came from the formulas of an ITU recommendation for the permittivity of water. The permittivity measures how water responds to an electric field, and its square root is the refractive index [[5]](#itu "ITU-R P.840-9 (2023) · formulas for the complex permittivity of liquid water · Double-Debye permittivity of liquid water as a function of frequency and temperature."). The refractive indices we used are 4.682 + 2.690i at 34.86 GHz and 3.138 + 1.705i at 94 GHz. The table gives the backscatter of the full solution divided by that of [Equation 10.29.2.1](#theory-10.29.2-eq1).

| Drop diameter | at 8.60 mm (34.86 GHz) | at 3.19 mm (94 GHz) |
| --- | --- | --- |
| 16 µm | 1.0000 | 1.0001 |
| 200 µm | 0.9992 | 1.0075 |
| 400 µm | 0.9979 | 1.033 |
| 0.6 mm | 1.0011 | 1.082 |
| 5 mm | 0.0077 | 0.00018 |
| First departs by 3 dB at | 2.9 mm | 1.05 mm |

<details class="theory-proof">
<summary>Show full derivation · The permittivity of water used here</summary>

<a id="theory-10.29.2-p15"></a>
These are the formulas as used in our calculation, transcribed from the recommendation. We did not record their equation numbers. $f$ is the frequency in GHz and $T$ the temperature in K. The relative permittivity of water, $\varepsilon=\varepsilon'+i\varepsilon''$ with $i$ the imaginary unit, is the sum of two relaxation terms and a constant.

<a id="theory-10.29.2-eq5" tabindex="-1"></a>
[Equation 10.29.2.5](#theory-10.29.2-eq5) · real and imaginary parts

$$
\begin{aligned}
\varepsilon'&=\frac{\varepsilon_0-\varepsilon_1}{1+(f/f_{\mathrm{low}})^2}+\frac{\varepsilon_1-\varepsilon_2}{1+(f/f_{\mathrm{high}})^2}+\varepsilon_2,\\
\varepsilon''&=\frac{f\,(\varepsilon_0-\varepsilon_1)}{f_{\mathrm{low}}\left[1+(f/f_{\mathrm{low}})^2\right]}+\frac{f\,(\varepsilon_1-\varepsilon_2)}{f_{\mathrm{high}}\left[1+(f/f_{\mathrm{high}})^2\right]}
\end{aligned}
$$

<a id="theory-10.29.2-p16"></a>
The coefficients depend on temperature only.

<a id="theory-10.29.2-eq6" tabindex="-1"></a>
[Equation 10.29.2.6](#theory-10.29.2-eq6) · coefficients

$$
\begin{aligned}
\varepsilon_0&=77.66+103.3\left(\frac{300}{T}-1\right),\qquad \varepsilon_1=0.0671\,\varepsilon_0,\qquad \varepsilon_2=3.52,\\
f_{\mathrm{low}}&=20.20-146\left(\frac{300}{T}-1\right)+316\left(\frac{300}{T}-1\right)^2,\qquad f_{\mathrm{high}}=39.8\,f_{\mathrm{low}}
\end{aligned}
$$

<a id="theory-10.29.2-p17"></a>
The refractive index is the square root, $m=\sqrt{\varepsilon'+i\varepsilon''}$, and $K$ follows from [Equation 10.29.2.2](#theory-10.29.2-eq2). At 34.86 GHz and 283.15 K these give $\varepsilon'=14.686$ and $\varepsilon''=25.186$, and so $m=4.682+2.690i$.

</details>

<a id="theory-10.29.2-p18"></a>
Summed over each spectrum, the reflectivity from the full solution is within 0.2% of $Z$ at 8.60 mm for the cloud mode, the 200 µm drizzle mode and the 400 µm drizzle mode. At 3.19 mm it is 0.02% above for the cloud mode, 1.2% above for the 200 µm mode and 5.4% above for the 400 µm mode. So $D^6$ is a good weight for the worked case at both wavelengths, and the 400 µm column of the table above is a few percent off at 3.19 mm. For a 0.6 mm drop at the 3.19 mm wavelength the full solution is 8% above. Measurements at 94 GHz place the onset near 0.6 mm as well [[4]](#hogan "Hogan et al. (2005) · abstract and §3c · Drops larger than about 600 µm scatter outside the Rayleigh regime at 94 GHz."). A 5 mm drop returns more than a hundred times less than $D^6$ predicts at both wavelengths in our calculation. That value sits in a deep minimum and is sensitive to size and temperature. These are calculations for spheres with one model of water, not measurements.

<a id="theory-10.29.2-p19"></a>
The radar measures $\eta$, and [Equation 10.29.2.4](#theory-10.29.2-eq4) turns it into $Z$ by dividing by $|K|^2$. For the same measured $\eta$, a smaller assumed $|K|^2$ gives a larger $Z$. Weather radars use $|K|^2=0.93$, the value for water at centimetre wavelengths [[3]](#lohmann "Lohmann and Mahrt (2026) · §10.3.1, p. 322 · Dielectric factor of water at the usual meteorological radar wavelengths."). At millimetre wavelengths it is lower and changes with temperature. KAZR processing uses 0.88, for water at 0 °C [[2]](#kazr "Widener et al. (2012) · §5.4, p. 10 · The dielectric factor used in the reflectivity calculation."). The same permittivity formulas give 0.88 at 34.86 GHz and 0 °C, 0.90 at 10 °C, and 0.77 at 94 GHz and 10 °C. At 94 GHz and 0 °C they give 0.70. Processing that assumes 0.77 reports a $Z$ that is 0.8 dB higher than processing that assumes 0.93, for the same cloud. With 0.70 the difference is 1.2 dB. That is small beside the 10 dB a few drizzle drops add, but the value used should be stated with every reflectivity.

### The radar's velocity follows the drizzle

<a id="theory-10.29.2-p20"></a>
Put $W=D^6$ into [Equation 10.29.1.5](#theory-10.29.1-eq5). The mean Doppler velocity of a radar is the air velocity minus the reflectivity-weighted fall speed. For drops outside the Rayleigh regime the weight is the true backscatter cross section, not $D^6$.

<a id="theory-10.29.2-eq7"></a>
[Equation 10.29.2.7](#theory-10.29.2-eq7)

$$
\bar v=w-\frac{1}{Z}\int_0^\infty D^6\,v_{\mathrm{fall}}(D)\,n(D)\,dD
$$

<a id="theory-10.29.2-p21"></a>
Take an updraft of $w=+0.5$ m s⁻¹. The reflectivity-weighted fall speed of the cloud mode alone is 0.04 m s⁻¹, and the radar reads +0.46 m s⁻¹. It is close to the air. With 0.1 drizzle drops per litre the weighted fall speed is 0.46 m s⁻¹ and the radar reads +0.04 m s⁻¹. With one per litre it is 0.84 m s⁻¹ and the radar reads −0.34 m s⁻¹. The air is rising and the radar reports sinking. Yet at one drop per litre 98.7% of the water is in cloud droplets. Weighted by their water they fall at 1.9 cm s⁻¹, so the water is still rising at 0.48 m s⁻¹. A mean Doppler velocity read as air motion would be wrong in sign here. With one drizzle drop per litre the radar reads 0.84 m s⁻¹ below the air velocity whatever the air does. Without drizzle it reads 0.04 below. So the sign is reversed in updrafts between 0.04 and 0.84 m s⁻¹. In an updraft of 1.0 m s⁻¹ the radar would still read upward, +0.16 m s⁻¹. Measured mean velocities carry both fall speed and air motion in the same way [[4]](#hogan "Hogan et al. (2005) · §3c · Mean Doppler velocity is affected by vertical air motion.").

<a id="theory-10.29.2-p22"></a>
With two modes the weighted fall speed is a mixture. Let $S$ be the drizzle share of $Z$, a number between 0 and 1. In the last two sections $S$ was the lidar ratio. Let $\bar v_{\mathrm{cloud}}$ and $\bar v_{\mathrm{drizzle}}$ be the reflectivity-weighted fall speeds of each mode alone. They are 0.037 m s⁻¹ for the cloud mode and 0.933 m s⁻¹ for the 200 µm drizzle mode.

<a id="theory-10.29.2-eq8"></a>
[Equation 10.29.2.8](#theory-10.29.2-eq8)

$$
\bar v=w-\left[(1-S)\,\bar v_{\mathrm{cloud}}+S\,\bar v_{\mathrm{drizzle}}\right]
$$

<a id="theory-10.29.2-p23"></a>
With $S=0.90$ this gives $0.5-(0.10\times0.037+0.90\times0.933)=-0.34$ m s⁻¹, as before. The reading is zero where $S=(w-\bar v_{\mathrm{cloud}})/(\bar v_{\mathrm{drizzle}}-\bar v_{\mathrm{cloud}})$, which is 0.52 here. The sign changes at 0.118 drops per litre, where 99.84% of the water is still in cloud droplets. The table gives the weighted fall speed and the reading for the nine cases of the earlier table. Alone, the three drizzle modes fall at 0.36, 0.93 and 2.00 m s⁻¹.

| Drizzle median | Drops per litre | Weighted fall speed (m s⁻¹) | Reading $\bar v$ (m s⁻¹) |
| --- | --- | --- | --- |
| 100 µm | 0.1 | 0.04 | +0.46 |
| 100 µm | 1 | 0.08 | +0.42 |
| 100 µm | 10 | 0.22 | +0.28 |
| 200 µm | 0.1 | 0.46 | +0.04 |
| **200 µm** | **1** | **0.84** | **−0.34** |
| 200 µm | 10 | 0.92 | −0.42 |
| 400 µm | 0.1 | 1.97 | −1.47 |
| 400 µm | 1 | 2.00 | −1.50 |
| 400 µm | 10 | 2.00 | −1.50 |

<a id="theory-10.29.2-p24"></a>
The 100 µm mode never changes the sign under this updraft. Its drops fall at 0.36 m s⁻¹, slower than the air rises. The 400 µm mode changes it at 24% of $Z$. Does the reflectivity warn of the error? Only if the reflectivity of the cloud droplets alone is known. At one drop per litre the total is 10 dB above the cloud mode, which is hard to miss. At 0.1 drops per litre it is 2.8 dB above, inside the 3 dB uncertainty of the radar discussed below, and the velocity is already wrong by 0.46 m s⁻¹. The better warning is in the shape of the Doppler spectrum, as long as turbulence leaves it readable.

### The spectrum can separate what the mean mixes

<a id="theory-10.29.2-p25"></a>
A Doppler radar records more than the mean. It sorts the returned power by velocity. The result is the Doppler spectrum, $Z$ per unit velocity, in mm⁶ m⁻³ per m s⁻¹. Its area is $Z$. Its centre of mass is $\bar v$. Its spread about that centre, a standard deviation in m s⁻¹, is the spectrum width. Radar work calls these three the moments of the Doppler spectrum: its area, its mean and its width. They are moments in velocity, not the size moments $M_k$.

<a id="theory-10.29.2-p26"></a>
The spectra shown here are built by a short recipe. Each step in drop size puts its share of $Z$ into a normal curve centred at $w-v_{\mathrm{fall}}(D)$, with the turbulence as its standard deviation, and the curves are summed.

<a id="theory-10.29.2-p27"></a>
In still, smooth air the cloud droplets would form a narrow peak just below the air velocity, and the drizzle a second peak at a fall speed of 0.89 m s⁻¹. That is a little less than the drizzle's mean of 0.93 m s⁻¹, because the peak has a longer tail toward fast drops. The two mean fall speeds differ by 0.90 m s⁻¹. The peaks in Figure 10.29.2.2a are 0.86 m s⁻¹ apart. Fall speeds alone give the cloud mode a width of 0.03 m s⁻¹, the drizzle mode 0.21 m s⁻¹ and the two together 0.33 m s⁻¹. A width near 0.3 m s⁻¹ was computed the same way from droplet spectra measured by aircraft in stratocumulus, and 0.4 m s⁻¹ where there were two modes [[4]](#hogan "Hogan et al. (2005) · §4 · Spectral width from differential fall speed alone, computed from aircraft spectra.").

<a id="theory-10.29.2-p28"></a>
Turbulence spreads every peak. Inside the pulse volume and during the averaging time the air velocity varies, with a standard deviation we take as given. Wind shear and wind blowing across the finite beam broaden the spectrum in the same way, and we fold them into this one number. It is independent of the fall speeds, so the variances add. With turbulence of 0.1 m s⁻¹ the width is $\sqrt{0.334^2+0.1^2}=0.349$ m s⁻¹, and the spectrum keeps two peaks, with a deep valley between them. The cloud peak sits at +0.465 m s⁻¹, just below the air velocity. Reading the air velocity from that peak works because its drops fall slowly. With turbulence of 0.5 m s⁻¹ the width is 0.60 m s⁻¹ and one peak is left, near −0.40 m s⁻¹. The cloud droplets are still there, hidden under the wing of the drizzle. The mean is −0.34 m s⁻¹ in both cases. Turbulence does not move the mean, as long as the drops are spread evenly through the volume. It removes the means of telling the two populations apart. For this cloud the second peak survives up to 0.22 m s⁻¹ of broadening and is gone at 0.23 m s⁻¹. That is for calculated spectra without noise. No receiver noise or velocity folding is included, and a weak cloud peak must also stand above the radar's noise. Small drizzle, near 100 µm, merges with the cloud peak sooner. At 10 per litre two maxima survive only to 0.13 m s⁻¹ of broadening.

<a id="theory-10.29.2-fig2"></a>
![Two stacked panels of reflectivity per unit velocity, on a logarithmic axis from 0.0001 to 1.5 millimetres to the sixth per cubic metre per metre per second, against velocity away from the radar from minus 2.5 to plus 2 metres per second. A dotted vertical line marks the air at plus 0.5 and a dash-dot vertical line the radar mean at minus 0.34. Cloud is a dark solid curve, drizzle a red dashed curve and their sum a wide pale band. In the first panel, turbulence 0.1 metres per second, a narrow cloud peak of 0.050 at plus 0.465 and a broader drizzle peak of 0.204 at minus 0.395 are separated by a deep valley. In the second, turbulence 0.5, there is a single maximum of 0.088 at minus 0.40; the cloud curve peaks at 0.010 at plus 0.46, below the drizzle curve at that velocity.](../../images/doppler-lidar-cloud-radar/spectrum.svg)

<a id="theory-10.29.2-p29"></a>
**Figure 10.29.2.2.** Calculated, synthetic Doppler spectra for a radar looking straight up at the worked cloud with drizzle, in air rising at 0.5 m s⁻¹ (dotted line). Velocity is positive away from the radar, so falling drops lie to the left. (a) With 0.1 m s⁻¹ of turbulence broadening, the echo (pale band) has two peaks: cloud droplets (dark solid line) just below the air velocity, at +0.465 m s⁻¹, and drizzle (red dashed line) shifted down by its fall speed. (b) With 0.5 m s⁻¹ the two merge into one maximum and the cloud peak is hidden under the drizzle. The mean Doppler velocity (dash-dot vertical line, −0.34 m s⁻¹) is the same in both and sits near the drizzle peak, not at the air velocity. The vertical axis is logarithmic. The area under each total curve is $Z=0.129$ mm⁶ m⁻³.

### A 3 dB calibration error does not change the answer

<a id="theory-10.29.2-p30"></a>
The handbook gives the uncertainty of KAZR reflectivity as 3 dB, without saying whether that is one standard deviation [[2]](#kazr "Widener et al. (2012) · Table 3, p. 8 · Uncertainty of the measured reflectivity."). Three dB is a factor of 2.0 in $Z$. Because $Z$ goes as $ND^6$, the error rule is short. At a fixed number, a factor of 2 in $Z$ is a factor of $2^{1/6}=1.12$ in diameter, and so 1.41 in water. At a fixed size it is a factor of 2 in number. For our case, with the cloud mode known, a reading 3 dB low or high gives 0.45 or 2.1 drizzle drops per litre where there is 1. Some conclusions survive. Even 3 dB low, the reading is five times the cloud mode's own $Z$, so drizzle still dominates. A calibration error multiplies the whole spectrum by one factor. It does not change the mean velocity, the width or the shape.

### Reflectivity does not count droplets

<a id="theory-10.29.2-p31"></a>
Let $L$ be the liquid water content, in kg m⁻³, and $\rho_{\mathrm{water}}$ the density of water. For one lognormal mode, [Equation 10.29.1.6](#theory-10.29.1-eq6) with $k=3$ and $k=6$ gives a relation between $Z$, $L$ and $N$.

<a id="theory-10.29.2-eq9"></a>
[Equation 10.29.2.9](#theory-10.29.2-eq9)

$$
Z=\frac{e^{9s^2}}{N}\left(\frac{6L}{\pi\rho_{\mathrm{water}}}\right)^{2}
$$

<details class="theory-proof">
<summary>Show full derivation · Reflectivity from water and number</summary>

<a id="theory-10.29.2-p32"></a>
Write [Equation 10.29.1.6](#theory-10.29.1-eq6) for $k=3$ and $k=6$, then square the first and divide.

<a id="theory-10.29.2-eq10" tabindex="-1"></a>
[Equation 10.29.2.10](#theory-10.29.2-eq10) · third and sixth moments

$$
M_3=N\,D_{\mathrm{med}}^{3}\,e^{9s^2/2},\qquad M_6=N\,D_{\mathrm{med}}^{6}\,e^{18s^2},\qquad M_6=\frac{e^{9s^2}}{N}\,M_3^{2}
$$

<a id="theory-10.29.2-p33"></a>
The liquid water content is $L=(\pi/6)\rho_{\mathrm{water}}M_3$, so $M_3=6L/(\pi\rho_{\mathrm{water}})$, and $Z=M_6$.

</details>

<a id="theory-10.29.2-p34"></a>
So $Z$ falls as the number rises at fixed water. Double the droplets of our cloud mode to 200 cm⁻³ with the same water and width. The median shrinks to 12.7 µm, the extinction rises from 50.4 to 63.5 km⁻¹, and $Z$ falls by 3.0 dB to −21.9 dBZ. A doubling of droplet number is the size of the calibration uncertainty. That alone would make a count from $Z$ poor. With drizzle, a count from the total $Z$ is impossible. Apply [Equation 10.29.2.9](#theory-10.29.2-eq9) with the cloud's true number and width to the $Z$ of the two modes together, and it returns 1.13 g m⁻³ where the truth is 0.36. Give it the true water and width instead, and it returns 10 droplets per cm³ where there are 100. One $Z$ stands against three unknowns, $N$, $L$ and $s$. A radar alone supplies none of the three. Where the spectrum shows a separate cloud peak, its area gives the cloud's own $Z$. That removes the drizzle error, but one $Z$ still faces three unknowns. Profiles of $Z$ and of liquid water measured in drizzling stratocumulus differ in shape for this reason, and methods that read water from $Z$ are expected to fail there [[4]](#hogan "Hogan et al. (2005) · §4 · Reflectivity and liquid water profiles differ in drizzle, so reflectivity-based water retrievals are likely to fail.").

<a id="theory-10.29.2-p35"></a>
The number of droplets depends on the cloud condensation nuclei, the particles on which they formed. It also depends on the updraft that activates them and on losses by collision. So even a perfect droplet number would not be a count of nuclei. We conclude, as our own argument from the moments, that a cloud radar alone cannot measure the abundance of those nuclei. It measures $M_6$, and the droplet number is $M_0$.

<a id="theory-10.29.2-p36"></a>
The same limit holds for rain. Rain rate is a different moment again, and a single relation between $Z$ and rain rate holds only when something else fixes the spectrum, in Bohren and Huffman's example a fixed number of drops of one size [[6]](#bh "Bohren and Huffman (1983) · §14.4, pp. 454–455 · Reflectivity and rain rate are different moments, so no single relation connects them.").

### Liquid water weakens the radar beam

<a id="theory-10.29.2-p37"></a>
Liquid water absorbs millimetre waves. The loss along the path is called attenuation. For small drops the loss is proportional to the liquid water content and does not depend on drop size, and it rises with frequency [[4]](#hogan "Hogan et al. (2005) · §§1–2 · Liquid water attenuation in the Rayleigh regime is proportional to liquid water content and increases with frequency."). From the ITU formulas, at 10 °C, the loss one way is 0.79 dB km⁻¹ for each g m⁻³ at 34.86 GHz and 4.24 at 94 GHz [[5]](#itu "ITU-R P.840-9 (2023) · formulas for the permittivity of liquid water and the specific attenuation coefficient · Cloud liquid attenuation per unit liquid water content."). At 0 °C the 34.86 GHz value is 1.01, so the temperature must be known too. A small drop absorbs in proportion to its volume, so the loss sums over $M_3$, the liquid water. Let $a$ be the one-way loss in dB km⁻¹ for each g m⁻³, with $\lambda$ in mm.

<a id="theory-10.29.2-eq11"></a>
[Equation 10.29.2.11](#theory-10.29.2-eq11)

$$
a=81.86\,\frac{\operatorname{Im}K}{\lambda}
$$

<a id="theory-10.29.2-p38"></a>
Here the refractive index is written $m$ with a positive imaginary part, so the imaginary part of $K$ is positive. It is 0.0828 at 34.86 GHz and 0.165 at 94 GHz, both at 10 °C, which gives the 0.79 and 4.24 above. A layer 300 m thick with the 0.357 g m⁻³ of our cloud mode costs, out and back, 0.17 dB at 34.86 GHz and 0.91 dB at 94 GHz. The reflectivity from the far side of the cloud reads low by that much unless it is corrected, and the correction needs the liquid water. Oxygen and water vapour absorb as well. We give no numbers for them. Compare the lidar. The same 300 m has an optical depth of 15 for light. The radar loses less than 1 dB in a layer whose first 46 m removes 99% of the lidar's return.

### The program behind the tables

<a id="theory-10.29.2-p39"></a>
The program below computes the moments and the mean Doppler velocity for the cloud mode with 0, 0.1, 1 and 10 drizzle drops per litre. Fall speeds come from Particula 0.5.0. The moments are sums over a grid in $\ln D$. The column `V_D` is $\bar v$ of [Equation 10.29.2.7](#theory-10.29.2-eq7) for the updraft of 0.5 m s⁻¹, positive upward. The last two columns are the terms of [Equation 10.29.2.8](#theory-10.29.2-eq8): the drizzle share $S$ of $Z$ and the reflectivity-weighted fall speed of the drizzle mode alone. With no drizzle that speed is undefined and prints as `nan`.

```python
import numpy as np
import particula as par

T, P, RHO_W, UPDRAFT = 288.15, 101325.0, 1000.0, 0.5  # K, Pa, kg m-3, m s-1 (up)
d = np.logspace(-6.5, -2.5, 2001)  # drop diameter grid, m
dlnd = np.log(d[1] / d[0])
mu = par.gas.get_dynamic_viscosity(temperature=T)
path = par.gas.get_molecule_mean_free_path(temperature=T, pressure=P, dynamic_viscosity=mu)
knudsen = par.particles.get_knudsen_number(mean_free_path=path, particle_radius=d / 2)
slip = par.particles.get_cunningham_slip_correction(knudsen_number=knudsen)
fall = par.particles.get_particle_settling_velocity_with_drag(
    particle_radius=d / 2, particle_density=RHO_W, fluid_density=P / (287.05 * T),
    dynamic_viscosity=mu, slip_correction_factor=slip)  # m s-1, downward


def lognormal(number, median, gsd):
    """Drops per m3 in each grid step of ln(diameter)."""
    s = np.log(gsd)
    return number * dlnd * np.exp(-0.5 * (np.log(d / median) / s) ** 2) / (np.sqrt(2 * np.pi) * s)


cloud = lognormal(100e6, 16e-6, 1.4)
print("drizzle/L  LWC g/m3  ext 1/km     dBZ  fall m/s  V_D m/s  share  v_driz")
for per_litre in (0.0, 0.1, 1.0, 10.0):
    drizzle = lognormal(per_litre * 1e3, 200e-6, 1.2)
    n = cloud + drizzle
    lwc = np.pi / 6 * RHO_W * np.sum(n * d**3) * 1e3  # g m-3
    ext = np.pi / 2 * np.sum(n * d**2) * 1e3  # km-1, extinction efficiency 2
    z = np.sum(n * d**6)  # m6 m-3
    v_z = np.sum(n * d**6 * fall) / z  # reflectivity-weighted fall speed
    dbz = 10 * np.log10(z * 1e18)  # Z in mm6 m-3
    z_d = np.sum(drizzle * d**6)  # drizzle part of Z
    v_d = np.sum(drizzle * d**6 * fall) / z_d if z_d > 0 else np.nan
    print(f"{per_litre:9.1f} {lwc:9.4f} {ext:9.2f} {dbz:7.2f} {v_z:9.4f} {UPDRAFT - v_z:+8.4f} {z_d / z:6.4f} {v_d:7.4f}")
```

```text
drizzle/L  LWC g/m3  ext 1/km     dBZ  fall m/s  V_D m/s  share  v_driz
      0.0    0.3570     50.43  -18.90    0.0374  +0.4626 0.0000     nan
      0.1    0.3574     50.44  -16.11    0.4628  +0.0372 0.4749  0.9332
      1.0    0.3618     50.50   -8.88    0.8440  -0.3440 0.9004  0.9332
     10.0    0.4056     51.10    0.71    0.9234  -0.4234 0.9891  0.9332
```

<a id="theory-10.29.2-p40"></a>
The columns match the tables and the text. The `fall m/s` column is the second term of [Equation 10.29.2.7](#theory-10.29.2-eq7). The last row shows the effect saturating. Ten times more drizzle moves the mean only from −0.34 to −0.42 m s⁻¹, because drizzle already held 90% of $Z$. The number 287.05 in the code is the gas constant of dry air, in J kg⁻¹ K⁻¹. The program does not compute the Doppler spectra of Figure 10.29.2.2, the test against the full sphere solution, $|K|^2$ or attenuation. Change `UPDRAFT`, or the 200e-6 in the loop, to try other cases.

### What Particula supplies

<a id="theory-10.29.2-p41"></a>
Particula has no cloud radar or Doppler lidar model. It has no reflectivity factor, no dBZ, no dielectric factor or permittivity of water at radio frequencies, no Doppler spectrum and no attenuation. The moments on this page are computed in the program above with NumPy. Particula supplies two parts. The first is the fall speed. `par.particles.get_particle_settling_velocity_with_drag` balances weight against the drag on a rigid sphere and is valid beyond the slow-flow limit. For a 16 µm droplet it returns 0.7863 cm s⁻¹. [Equation 3.3.3.3](../properties/drag-inertia-settling.md#theory-3.3.3-eq3) by hand, with no slip correction and no air density, gives 0.7795 cm s⁻¹ with the same viscosity. State in your methods that you used the drag function. The plain Stokes function `get_particle_settling_velocity` has no check on its range and is 1.7 times too fast at 200 µm and 3.0 times at 400 µm. The drag function treats drops as rigid spheres. Drops of a millimetre and more flatten as they fall, so it is not a law for raindrops.

<a id="theory-10.29.2-p42"></a>
The second part is the test of the sixth-power law. `particula.optics.get_mie_efficiencies`, available after `import particula.optics`, returns backscatter in the radar convention, with the $4\pi$ included, and accepts any complex refractive index. The index of water at these frequencies must come from the reader. Ours came from the ITU formulas.

### What to compare, and what to report

<a id="theory-10.29.2-p43"></a>
Everything above is calculated from two assumed modes. It shows that the result is possible, not that it holds in a given cloud. A test needs two measurements the radar did not supply. One is a droplet spectrum from a [cloud probe](airborne-cloud-probes.md#theory-10.22.2), an instrument on an aircraft or tethered balloon that sizes drops one at a time. Keep it back until the radar has been interpreted. From it compute $M_3$, $M_6$ and the weighted fall speed, and compare with the radar. Agreement means within the radar's 3 dB in $Z$ and 0.1 m s⁻¹ in velocity, for probe passes within the radar's beam and averaging time. The other is an independent air velocity, for example from the aircraft, or from the Doppler lidar in the base of the cloud or in drizzle-free air below it. Where drizzle falls, the lidar's velocity is itself a weighted mean and is not independent of the drops.

<a id="theory-10.29.2-p44"></a>
Without the first, the split into cloud and drizzle rests on the spectrum showing two peaks, and has not been tested. Without the second, a mean Doppler velocity from a single broad peak cannot be split into air and fall. An aircraft probe rarely flies through the radar's beam. Unless the two sample the same air at the same time, the comparison is between statistics of the cloud, not between single values.

<a id="theory-10.29.2-p45"></a>
The probe must also sample enough air. At one drop per litre, 100 drizzle drops take 100 litres of air. A count of 100 is good to 10%. The sixth moment is less certain, about 18% for this mode or 0.7 to 0.9 dB, because the few largest drops carry it. That is still inside the radar's 3 dB.

### The answer: drizzle dominates the radar, not the water

<a id="theory-10.29.2-p46"></a>
Can a few drizzle drops dominate a cloud observation? For the radar, yes, if they are large or numerous enough. With drops near 200 µm, one in nine litres matches the reflectivity of the whole cloud mode, and one per litre gives 90% of $Z$. Drops near 100 µm at one per litre give only 12%. With one drizzle drop per litre the radar reads 0.84 m s⁻¹ below the air velocity whatever the air does, and without drizzle 0.04 below. That reverses the sign in our updraft of 0.5 m s⁻¹. The drops do not dominate the water, the extinction or the droplet number. The lidar is hardly affected inside the cloud. In its first metres it reads about +0.48 m s⁻¹ in air rising at 0.5 m s⁻¹, with or without the drizzle, but it sees no deeper. So the radar resolves the layer in height and crosses it, but at each height it reports the sixth moment, not the number or the water. The lidar sees only the base of the cloud.

<a id="theory-10.29.2-p47"></a>
Look at the Doppler spectrum first. If a separate cloud peak is present, it gives nearly the air velocity. If there is only one peak, broad or narrow, the mean cannot be split without an independent air velocity. In the worked case two peaks survive only up to about 0.2 m s⁻¹ of broadening, before receiver noise is counted. Report these with any cloud radar or Doppler lidar result.

- **Reflectivity with its frequency, the $|K|^2$ used and the calibration uncertainty.** Three dB is a factor of 2 in $Z$.
- **Whether attenuation by liquid water and gases was corrected**, and with what liquid water.
- **Velocity with its sign convention.** Here positive is away from the instrument, upward for a radar looking up.
- **For a lidar velocity, the height relative to cloud base and whether drizzle was falling there.**
- **Whether a velocity is the mean or a peak of the spectrum**, and the spectrum width. A mean in drizzle is not the air velocity.
- **What was assumed about drizzle** when water or drop size was derived from $Z$.
- **That no droplet number and no abundance of cloud condensation nuclei is claimed** from the radar alone.

<a id="theory-10.29.2-p48"></a>
This section left out ice, whose dielectric factor and shapes differ, the polarization of the return, winds from scanning instruments, rain-rate relations beyond the remark above, and the evaporation of drizzle below cloud base, which changes its spectrum with height. It also treated one height at a time. The next section looks down from satellites, with [radiometers that map aerosol over whole regions](satellite-radiometers.md#theory-10.30-p1).

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="dl"></a>
[1] R. K. Newsom and R. Krishnamurthy (2022). *Doppler Lidar (DL) Instrument Handbook*. DOE/SC-ARM-TR-101. §6.1, pp. 33–36, Eqs. 28–39. The handbook's worked shift for 30 m s⁻¹ on p. 33 disagrees with its own Eq. 39, so we use the equation and our own numbers. Return to [the claim](#theory-10.29.1-p1), [the claim](#theory-10.29.1-p3), [the claim](#theory-10.29.1-p7) or [the claim](#theory-10.29.1-p9).

<a id="kazr"></a>
[2] K. Widener, N. Bharadwaj and K. Johnson (2012). *Ka-Band ARM Zenith Radar (KAZR) Instrument Handbook*. DOE/SC-ARM/TR-106. [Copy at ARM](https://www.arm.gov/publications/tech_reports/handbooks/kazr_handbook.pdf). §1.1, pp. 1–2. §5.1, pp. 6–8, Table 3. §5.4, p. 10. The pages we read give the frequency as about 35 GHz and give no sensitivity, range resolution or largest measurable velocity, so we state none. Return to [the claim](#theory-10.29.1-p1), [the claim](#theory-10.29.1-p3), [the claim](#theory-10.29.1-p8), [the claim](#theory-10.29.2-p6), [the claim](#theory-10.29.2-p19) or [the claim](#theory-10.29.2-p30).

<a id="lohmann"></a>
[3] U. Lohmann and F. Mahrt (2026). *An Introduction to Clouds: From the Microscale to Climate*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §10.3.1, pp. 321–323, Eqs. 10.6–10.10 and Table 10.2. The drop size ranges are from Table 1.2. The book describes $|K|^2$ loosely, so we use the standard form in terms of the refractive index. Return to [the claim](#theory-10.29.1-p9), [the claim](#theory-10.29.2-p1), [the claim](#theory-10.29.2-p5), [the claim](#theory-10.29.2-p11), [the claim](#theory-10.29.2-p13) or [the claim](#theory-10.29.2-p19).

<a id="hogan"></a>
[4] R. J. Hogan, N. Gaussiat and A. J. Illingworth (2005). Stratocumulus liquid water content from dual-wavelength radar. *Journal of Atmospheric and Oceanic Technology* 22, 1207–1218. [doi:10.1175/JTECH1768.1](https://doi.org/10.1175/JTECH1768.1). We read the authors' [revised manuscript](https://www.met.reading.ac.uk/~swrhgnrj/publications/sclwc.pdf): abstract, §§1–2, §3c and §4. Its attenuation figure for 35 and 94 GHz is a difference for the two-way path, so our one-way values come from [5]. Return to [the claim](#theory-10.29.1-p20), [the claim](#theory-10.29.2-p11), [the claim](#theory-10.29.2-p18), [the claim](#theory-10.29.2-p21), [the claim](#theory-10.29.2-p27), [the claim](#theory-10.29.2-p34) or [the claim](#theory-10.29.2-p37).

<a id="itu"></a>
[5] International Telecommunication Union (2023). *Recommendation ITU-R P.840-9: Attenuation due to clouds and fog*. [Copy at ITU](https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.840-9-202308-I!!PDF-E.pdf). We read its formulas for the complex permittivity of liquid water and for the specific attenuation coefficient, and did not record their equation numbers. The values of $|K|^2$, the refractive index and the attenuation on this page are our evaluations of those formulas. Return to [the claim](#theory-10.29.2-p14) or [the claim](#theory-10.29.2-p37).

<a id="bh"></a>
[6] C. F. Bohren and D. R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. §14.4, pp. 454–455. The argument there is for raindrops and centimetre wavelengths. We did not read past p. 455. Return to [the claim](#theory-10.29.2-p36).
