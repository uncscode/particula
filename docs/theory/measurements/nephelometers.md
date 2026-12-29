---
theorySection: true
theorySymbols:
  σ: local-scattering-coefficient@theory-10.23.1-p1
  β: local-angular-scattering-coefficient@theory-10.23.1-p2
  θ: local-scattering-angle@theory-10.23.1-p2
  π: local-circle-constant@theory-10.23.1-p3
  F: local-collected-fraction@theory-10.23.1-p3
  φ: local-angle-from-source-normal@theory-10.23.1-p6
  L: local-source-radiance@theory-10.23.1-p6
  A: local-flat-area@theory-10.23.1-p6
  h: local-source-distance-from-axis@theory-10.23.1-p6
  E: local-irradiance@theory-10.23.1-p7
  W: local-detected-power@theory-10.23.1-p8
  Ω: local-viewing-solid-angle@theory-10.23.1-p8
  R: local-rayleigh-label@theory-10.23.1-p12
  r: local-distance-to-detector@theory-10.23.1-p8
  J: local-bessel-function@theory-10.23.1-p22
  w: local-scaled-diffraction-angle@theory-10.23.1-p22
  z: local-position-along-axis@theory-10.23.1-p8
  μ: local-cosine-of-angle@theory-10.23.1-p13
  C: local-correction-factor@theory-10.23.1-p14
  G: local-instrument-gain@theory-10.23.1-p16
  p: local-particle-label@theory-10.23.1-p14
  b: local-backscatter-fraction@theory-10.23.1-p25
  a: local-angstrom-exponent@theory-10.23.1-p28
  c: local-fitted-coefficient@theory-10.23.1-p29
  f: local-scattering-enhancement@theory-10.23.2-p2
  g: local-diameter-growth-factor@theory-10.23.2-p3
  κ: local-hygroscopicity-parameter@theory-10.23.2-p3
  D: diameter@theory-10.23.2-p3
  m: local-refractive-index@theory-10.23.2-p4
  N: number-concentration@theory-10.23.2-p6
  i: bin-index@theory-10.23.2-p6
  γ: local-humidity-exponent@theory-10.23.2-p14
  s: local-fit-scale@theory-10.23.2-p14
  q: local-fit-exponent@theory-10.23.2-p14
description: Calculate how much scattered light a nephelometer misses, why a gas calibration cannot restore it for large particles, and how to tell water uptake from extra particles.
---

# 10.23 Integrating and humidified nephelometers

<a id="theory-10.23"></a>
<a id="theory-10.23-fig1"></a>
![Two groups of particles, each drawn as one particle, lit from the left by the same beam, each inside a ring that stands for the angles a nephelometer collects, 7° to 170°. Every line carries an equal amount of scattered light. Light from the fine mode, median 0.2 µm, spreads over the ring, with two lines slipping through the forward opening from 0° to 7°, marked unseen. For this mode 98% is reported. Light from the coarse mode, median 2 µm, crowds forward, and many of its lines pass through the opening. For it 63% is reported.](../../images/nephelometers/toc.svg)

<a id="theory-10.23-p1"></a>
Two groups of particles share the same air. A thousand fine particles in each cubic centimetre scatter 84 Mm⁻¹ of green light (inverse megametres, $10^{-6}$ m⁻¹). That means scattering removes about 84 millionths of a beam in each metre of air. Five coarse ones scatter 71. Each group, called a mode, spans a range of sizes. An integrating nephelometer measures scattering by collecting light over a wide range of angles, here 7° to 170°. Calibrated with a gas, our ideal instrument reports 83 Mm⁻¹ for the fine group and only 45 for the coarse group. Large particles send much of their light so nearly straight ahead that it never enters the collected range. Losing the light outside the limits is called truncation. Now raise the humidity to 74% (73.9% in the calculations below). In our calculation the fine particles take up water and scatter twice as much. Twice as many dry particles would do the same. Can the instrument tell which happened? It can if it also compares blue light with red, and backward light with the total, provided the mix of dry sizes stayed the same. Doubling the number of every particle leaves both ratios alone. Water changes them.

## Knowledge graph

<a id="theory-10.23-fig2"></a>
<img src="../../images/nephelometers/graph.svg" width="440" alt="A map asking whether there are more particles or bigger ones. Number, humidity and size sit at the top, and humidity makes particles 1.36 times as wide. A central card compares two ways to double the light from one fine mode, using true values, with dashed lines at the dry start. Doubling the number keeps the Ångström exponent at 1.53 and the backward share at 9.4%. Humid growth lowers them to 1.32 and 6.1%, because larger size flattens color, and the lower refractive index that water brings damps the rise and cuts the back share. The number column ends with the words fits number, and the humid column with fits water. In a mix of modes the exponent alone can mislead. Below, larger size narrows the forward lobe, and a window from 7° to 170° cuts it. A small beam arrow enters the window from the left. A card titled Share reported, after gas calibration, gives 98% for the fine mode, median 0.2 µm, and 63% for the coarse mode, median 2 µm. Another line gives 96% for the humid fine mode at 74% RH. The fine and coarse discs in the window are not drawn to scale. The window keeps 98.3% of the light from the calibration gas, which sets the 100% mark. Number leaves the reported share alone. Because growth lowers that share, an arrow from the Share reported card reads trims the reported rise: 1.96×, not 2×." />

<a id="theory-10.23-p2"></a>
Start at the card in the middle. Two changes double the light from the fine particles, and the bars below the total show how they differ. The Ångström exponent says how much more strongly blue is scattered than red. The backward share is the part of the light scattered past 90°. With twice the number, both stay on the dashed line, because number scales every signal alike. With growth, both fall short of it. Humidity acts along two arrows. It makes the particles larger, which flattens the color. It also lowers their refractive index, a measure of how strongly the material bends light. The lower index damps the rise and cuts the backward share. So the humid column fits water, and the other one fits number. These are true values, before any instrument.

<a id="theory-10.23-p3"></a>
Now follow size down the right side. A larger particle narrows its forward lobe, the bright cone of light nearly straight ahead. The window from 7° to 170° cuts away the center of that cone, and the share that gets reported drops. The humid fine mode at 74% RH has 96% of its light reported, against 98% when dry. That trims the reported rise to 1.96 times, not 2. So size acts twice, once on the light and once on the instrument. Number leaves the reported share alone. The window cuts light from the gas at the bottom too, and the gas still reads 100% because it sets the scale. Before we can use the card, we need to know what the instrument did with the light. Which angles does it collect, and how much does each one count?

<a id="theory-10.23.1"></a>
## 10.23.1 Angular truncation and calibration

<a id="theory-10.23.1-p1"></a>
Fix the air sample. Both groups are nonabsorbing spheres of refractive index 1.53 in air of index 1, lit by unpolarized light at 450, 550 and 700 nm. Each is lognormal in number. That means the logarithm of diameter follows a bell curve, set by a [median and a geometric standard deviation](../properties/modes-moments.md#theory-3.2.2-p2). We want the scattering coefficient $\sigma_{\mathrm{sp}}$, the total scattering cross section of all the particles in a cubic metre of air, in m⁻¹. It is the scattering part of the [extinction coefficient of Section 8.3](../optics/population-extinction.md#theory-8.3.1). Light scatters only once on its way to the detector. These are chosen inputs, not a measured aerosol.

| Dry sample | Fine mode (A) | Coarse mode (B) |
| --- | ---: | ---: |
| Number (cm⁻³) | 1000 | 5 |
| Median diameter (µm) | 0.20 | 2.0 |
| Geometric standard deviation | 1.6 | 1.8 |
| True $\sigma_{\mathrm{sp}}$ at 550 nm (Mm⁻¹) | 84.2 | 71.2 |

<a id="theory-10.23.1-p2"></a>
Let $\theta$ be the scattering angle, 0° straight ahead and 180° straight back. The angular scattering coefficient $\beta(\theta)$ is the scattering per metre of path and per steradian, in m⁻¹ sr⁻¹. It is the sum over particles of their [differential cross sections](../optics/phase-functions.md#theory-8.4.1-p3), per volume of air. Dividing $\beta$ by $\sigma_{\mathrm{sp}}$ gives a phase function whose integral over all directions is 1.

<a id="theory-10.23.1-p3"></a>
All directions at one angle form a ring, which covers $2\pi\sin\theta\,d\theta$ steradians, where $\pi$ is the circle constant. Adding every ring gives the true coefficient. Adding only those between the limits $\theta_1$ and $\theta_2$ gives the collected part $\sigma_{\mathrm{col}}$. Their ratio is the collected fraction $F$, which has no units,

<a id="theory-10.23.1-eq1"></a>
[Equation 10.23.1.1](#theory-10.23.1-eq1)

$$
\begin{aligned}
\sigma_{\mathrm{sp}}&=2\pi\int_0^{\pi}\beta(\theta)\sin\theta\,d\theta,\\
\sigma_{\mathrm{col}}&=2\pi\int_{\theta_1}^{\theta_2}\beta(\theta)\sin\theta\,d\theta,\qquad
F=\frac{\sigma_{\mathrm{col}}}{\sigma_{\mathrm{sp}}}.
\end{aligned}
$$

<a id="theory-10.23.1-p4"></a>
How does one detector add the rings with the right weight? The TSI 3563, a widely used three-color instrument, looks along a tube of air lit from the side by an opal glass plate. Its nominal limits are 7° and 170° [[1]](#tsi "TSI Incorporated (2009) · ch. 7, p. 7-2 · Aperture and shadow plate that set the limits, and the opal glass as a cosine source."). The plate acts as a cosine source, equally bright from every direction, so it sends less power out at a slant. With that source, the light scattered into each small step in angle carries the weight $\sin\theta$ [[1]](#tsi "TSI Incorporated (2009) · p. 7-4, Eqs. 7-4 and 7-5 · Detected flux as an integral of the angular scattering function times sin θ."). Air between the source and the detector sends forward-scattered light toward the detector, and air beyond the source sends backward-scattered light. If the air is uniform, the length of tube stands for the ring of directions around one particle. The weight belongs to a step in angle, not to a length of tube. The optics do the integral. No one has to measure each angle.

<details class="theory-proof">
<summary>Show full derivation · Why each angle counts as sin θ</summary>

<a id="theory-10.23.1-p6"></a>
Put a small flat source of area $A_s$ at distance $h$ from the viewing axis, facing it squarely. Its size is small compared with $h$. Its radiance $L$, in W m⁻² sr⁻¹, is the same in every direction. The light is unpolarized and the particles are spheres, so $\beta$ depends on $\theta$ alone and one side view represents the whole ring. Measure the angle $\phi$ from the line that drops straight from the source to the axis, and count it as negative on the detector’s side. Seen from $\phi$, the source shows an area $A_s\cos\phi$. The point it lights is a distance $h/\cos\phi$ away. We neglect losses along the way and let the air be uniform.

<a id="theory-10.23.1-p7"></a>
The irradiance $E$, on a surface that faces the ray, follows from the shown area and the inverse square of the distance. Face the surface to the ray, because a scattering cross section is defined against the light that arrives. No further cosine enters.

<a id="theory-10.23.1-eq2" tabindex="-1"></a>
[Equation 10.23.1.2](#theory-10.23.1-eq2) · Light on the axis, in W m⁻²

$$
E(\phi)=\frac{L\,A_s\cos\phi}{(h/\cos\phi)^2}=\frac{L\,A_s}{h^2}\cos^3\phi .
$$

<a id="theory-10.23.1-p8"></a>
The detector looks along the axis through a narrow cone of solid angle $\Omega_{\mathrm{view}}$. Let $z$ be position along the axis, with $z=0$ opposite the source and increasing away from the detector. The detector sits far along the axis at negative $z$, beyond the air that scatters through 7°, so that air lies between the source and the detector. At a distance $r$ from the detector, the cone holds a volume $\Omega_{\mathrm{view}}r^2\,dz$ in a step $dz$. The detector has an aperture $A_d$, which covers $A_d/r^2$ steradians as seen from there. The power $W$ it receives from the step is the irradiance times $\beta$, the volume and that solid angle.

<a id="theory-10.23.1-eq3" tabindex="-1"></a>
[Equation 10.23.1.3](#theory-10.23.1-eq3) · The distance to the detector cancels

$$
dW=E\,\beta(\theta)\,\left(\Omega_{\mathrm{view}}r^2\,dz\right)\frac{A_d}{r^2}
=E\,\beta(\theta)\,\Omega_{\mathrm{view}}A_d\,dz .
$$

<a id="theory-10.23.1-p9"></a>
Far air is dimmer, but the cone holds more of it. Position now becomes angle. Light reaching $z=h\tan\phi$ travels in the direction $(\sin\phi,-\cos\phi)$, with the first component along the axis. To reach the detector it must leave along $(-1,0)$. The dot product gives $\cos\theta=-\sin\phi$, so $\theta=90^\circ+\phi$. Then $\cos\phi=\sin\theta$ and $z=-h\cot\theta$. Air between the source and the detector shows forward scattering, and air beyond the source shows backward scattering.

<a id="theory-10.23.1-eq4" tabindex="-1"></a>
[Equation 10.23.1.4](#theory-10.23.1-eq4) · Three sines from the light, two back from the path

$$
\begin{aligned}
dz&=\frac{h\,d\theta}{\sin^2\theta},\\
dW&=\frac{L\,A_s}{h^2}\sin^3\theta\;\beta(\theta)\,\Omega_{\mathrm{view}}A_d\,\frac{h\,d\theta}{\sin^2\theta}
=\frac{L\,A_s\Omega_{\mathrm{view}}A_d}{h}\,\beta(\theta)\sin\theta\,d\theta .
\end{aligned}
$$

<a id="theory-10.23.1-p10"></a>
Integrate from $\theta_1$ to $\theta_2$ and use [Equation 10.23.1.1](#theory-10.23.1-eq1).

<a id="theory-10.23.1-eq5" tabindex="-1"></a>
[Equation 10.23.1.5](#theory-10.23.1-eq5) · The detector reads the collected coefficient

$$
W=\frac{L\,A_s\Omega_{\mathrm{view}}A_d}{2\pi h}\,\sigma_{\mathrm{col}} .
$$

<a id="theory-10.23.1-p11"></a>
Check the units. Multiply $L$ in W m⁻² sr⁻¹ by two areas in m², a solid angle in sr and a coefficient in m⁻¹, then divide by $h$ in m. Watts are left. The ends of the tube are $z=-h\cot7^\circ=-8.14h$ and $z=-h\cot170^\circ=5.67h$. The cosine source matters. Replace it with a small lamp of equal intensity in every direction and one factor of $\sin\theta$ goes missing, so every angle would count the same and light near 0° and 180° would count far too much.

</details>

<a id="theory-10.23.1-p5"></a>
An aperture and a shadow plate set the limits. No finite tube could reach 0° or 180°, because that light would have to come from air infinitely far away on one side or the other. With the source a distance $h$ from the viewing axis, collecting 7° to 170° already takes a length of $13.8h$.

### What does the gas calibration cancel?

<a id="theory-10.23.1-p12"></a>
The detector gives a signal in proportion to $\sigma_{\mathrm{col}}$, not a coefficient in inverse metres. To set the scale, fill the tube with a clean gas of known scattering. Subtract the reading of filtered air first, so that only the particles remain. Every coefficient here is per cubic metre of air at the temperature and pressure inside the instrument, and the gas value must be the one for those conditions. The TSI procedure uses air and then carbon dioxide [[1]](#tsi "TSI Incorporated (2009) · PDF pp. 89 and 92 · Air as the low-span gas and carbon dioxide as the high-span gas."). Gas molecules are far smaller than the wavelength, so they scatter in the even [dipole pattern](../optics/phase-functions.md#theory-8.4.2-p5), called Rayleigh scattering. The instrument misses a little of that too. From 7° to 170° it collects $F_{\mathrm{R}}=0.9831$ of it. The other 1.7% is hidden inside the calibration.

<a id="theory-10.23.1-p14"></a>
Set the instrument so the gas reads its true value, and every reading is scaled up by $1/F_{\mathrm{R}}$. For particles that is the right scale only if they scatter like a gas. Write $F_{\mathrm{p}}$ for the fraction collected from the particles. The reported coefficient, and the factor $C$ that would correct it, are [[2]](#mul "Müller et al. (2011) · p. 1292, Eqs. 4, 5 and 8 · Gas calibration, and the correction factor as true over measured, relative to a Rayleigh gas.")

<a id="theory-10.23.1-eq6"></a>
[Equation 10.23.1.6](#theory-10.23.1-eq6)

$$
\sigma_{\mathrm{rep}}=\sigma_{\mathrm{sp}}\frac{F_{\mathrm{p}}}{F_{\mathrm{R}}},\qquad
C=\frac{\sigma_{\mathrm{sp}}}{\sigma_{\mathrm{rep}}}=\frac{F_{\mathrm{R}}}{F_{\mathrm{p}}} .
$$

<details class="theory-proof">
<summary>Show full derivation · Calibrate with a gas, then measure particles</summary>

<a id="theory-10.23.1-p13"></a>
A gas scatters in proportion to $1+\mu^2$, with $\mu=\cos\theta$, if we neglect the slight unevenness of real molecules. The rings become $2\pi\,d\mu$ and the whole integral of $1+\mu^2$ is $8/3$ [[3]](#teri "Teri et al. (2022) · p. 3163, Eq. 3 and the expression above it · Normalized Rayleigh pattern and its truncated integral.").

<a id="theory-10.23.1-eq7" tabindex="-1"></a>
[Equation 10.23.1.7](#theory-10.23.1-eq7) · Share of Rayleigh scattering between two angles

$$
F_{\mathrm{R}}(\theta_1,\theta_2)=\frac38\int_{\cos\theta_2}^{\cos\theta_1}\left(1+\mu^2\right)d\mu
=\frac38\left[\mu+\frac{\mu^3}{3}\right]_{\cos\theta_2}^{\cos\theta_1} .
$$

<a id="theory-10.23.1-p15"></a>
From 7° to 170° this gives 0.98312. The ends below 7° and above 170° hold 0.56% and 1.13%. From 90° to 170° it gives 0.48869. All directions give 1.

<a id="theory-10.23.1-p16"></a>
Let $G$ hold the lamp, geometry and detector factors of [Equation 10.23.1.5](#theory-10.23.1-eq5). The gas has a known coefficient $\sigma_{\mathrm{gas}}$ and gives a signal $W_{\mathrm{gas}}$. Particles give $W_{\mathrm{p}}$, after the signal of filtered air has been subtracted.

<a id="theory-10.23.1-eq8" tabindex="-1"></a>
[Equation 10.23.1.8](#theory-10.23.1-eq8) · The gain cancels and the pattern stays

$$
\begin{aligned}
W_{\mathrm{gas}}&=G\,F_{\mathrm{R}}\,\sigma_{\mathrm{gas}},\qquad
W_{\mathrm{p}}=G\,F_{\mathrm{p}}\,\sigma_{\mathrm{sp}},\\
\sigma_{\mathrm{rep}}&=\frac{\sigma_{\mathrm{gas}}}{W_{\mathrm{gas}}}\,W_{\mathrm{p}}
=\sigma_{\mathrm{sp}}\frac{F_{\mathrm{p}}}{F_{\mathrm{R}}} .
\end{aligned}
$$

<a id="theory-10.23.1-p17"></a>
If the particles share the gas pattern, $F_{\mathrm{p}}=F_{\mathrm{R}}$ and $C=1$. For a mixture, add the true and the collected coefficients separately before dividing. Nothing requires $C\ge1$. A 0.2 µm sphere of index 1.53 loses less than the gas does behind 170°, and its $C$ is 0.998.

</details>

<a id="theory-10.23.1-p18"></a>
Now put our sample in the instrument. The fine mode needs a correction of 1.018 and the coarse mode 1.582. Before you read the last column, predict where the mixture falls between them.

| Dry, 550 nm | Fine | Coarse | Both together |
| --- | ---: | ---: | ---: |
| True $\sigma_{\mathrm{sp}}$ (Mm⁻¹) | 84.2 | 71.2 | 155.3 |
| Collected from 7° to 170° | 96.5% | 62.1% | 80.8% |
| Reported after gas calibration (Mm⁻¹) | 82.7 | 45.0 | 127.6 |
| Still missing after calibration | 1.8% | 36.8% | 17.8% |
| Correction $C$ | 1.018 | 1.582 | 1.217 |

<a id="theory-10.23.1-p19"></a>
The mixture lands in between, because each group counts by the light it scatters. Add the true and the collected light of both groups first, then divide. Averaging the two correction factors gives the wrong answer. The coarse group has five particles for every thousand fine ones and accounts for nearly all the missing light.

<a id="theory-10.23.1-p40"></a>
Keep two shares apart. The instrument collects 96.5% of the fine mode’s light and 98.3% of the gas’s, so it reports 96.5 ÷ 98.3, or 98.2%. The shares also belong to whole modes, not to single sizes. One 2 µm sphere reports about 75% and one 0.2 µm sphere about 100%. The coarse mode reports only 63% because its larger particles scatter most of its light. [Figure 10.23.1.1](#theory-10.23.1-fig1) shows where that light went. Look below 7° in the upper panel, then find the diameter where the lower curve starts to fall.

<a id="theory-10.23.1-fig1"></a>
![Two panels for green light at 550 nm. Above, scattering per degree against angle on a logarithmic axis. The coarse mode (dashed) peaks at 5.7 inverse megametres per degree near 2°, inside the shaded range below 7° that is not collected, and 62% of its light is collected. The fine mode (solid) peaks at 1.6 near 24°, and 97% is collected. The range from 170° to 180° is shaded too. Below, reported over true scattering against sphere diameter from 0.05 to 20 µm. The curve stays near 1 for small spheres, falls to 10% low at an open circle at 1.38 µm and ripples around one half beyond about 5 µm. Shaded bands mark the sizes that matter most, about 0.30 to 0.62 µm for the fine mode and 2.1 to 7.0 µm for the coarse mode.](../../images/nephelometers/truncation.svg)

[Figure 10.23.1.1](#theory-10.23.1-fig1) · Calculated scattering of unpolarized 550 nm light by lossless spheres of index 1.53. (a) Light per degree, $(\pi/180)\,2\pi\beta(\theta)\sin\theta$, from the fine mode A (solid; 1000 cm⁻³, median 0.20 µm, geometric standard deviation 1.6) and the coarse mode B (dashed; 5 cm⁻³, 2.0 µm, 1.8). Shading marks the angles outside 7–170°. The percentages are the shares collected, before gas calibration. They become 98% and 63% once the gas sets the scale. The logarithmic axis stretches small angles, so area on the page does not measure light. (b) Reported over true scattering for one sphere, after calibration with a Rayleigh gas and with ideal $\sin\theta$ weighting. The dotted line is the true value, and the open circle marks where the reading is 10% low. The bands hold the central 68% of each mode’s scattering.

### How large is too large?

<a id="theory-10.23.1-p20"></a>
A particle much wider than the wavelength casts a shadow, and light spreads around it by diffraction. Let the size parameter be the circumference divided by the wavelength. Published rules put the diffracted light within an angle of about 7 [[4]](#mtl "Mishchenko, Travis & Lacis (2002) · §8.1, p. 227 · Seven over the size parameter as the angular scale of the diffraction peak.") or 10 [[5]](#bh "Bohren & Huffman (1983) · pp. 110–111, Eq. 4.73 · Angular pattern of diffraction, with almost all of it inside ten over the size parameter.") divided by the size parameter, in radians. Set 7 over the size parameter equal to 7° and you get a 10 µm particle in green light. Is that where the trouble starts?

<a id="theory-10.23.1-p21"></a>
No, by then the loss has nearly levelled off. The rule marks an angle that contains about nine tenths of the diffracted light, not half. In the full sphere calculation, the reported value is already 8% low at 1 µm and 10% low at 1.38 µm. At 1 µm the rule gives 70°, a lobe far wider than the 7° opening, and yet the center of that lobe is bright enough to matter. Use the rule to see why size and wavelength enter as a ratio. Use the sphere solution to find a correction.

<details class="theory-proof">
<summary>Show full derivation · Test the shadow estimate against spheres</summary>

<a id="theory-10.23.1-p22"></a>
Diffraction by a disk of the particle’s width has a known pattern. Let $F_{\mathrm{D}}(\theta)$ be the share of the diffracted light inside $\theta$, for small angles. Unlike $F$, this is a share that is lost. With $J_0$ and $J_1$ the Bessel functions and $w=(\pi D/\lambda)\sin\theta$, where $D$ is diameter and $\lambda$ wavelength, integrating the disk pattern gives

<a id="theory-10.23.1-eq9" tabindex="-1"></a>
[Equation 10.23.1.9](#theory-10.23.1-eq9) · Share of diffracted light inside an angle

$$
F_{\mathrm{D}}=1-J_0^2(w)-J_1^2(w) .
$$

<a id="theory-10.23.1-p23"></a>
Half the diffracted light lies inside $w=1.68$. The first dark ring is at $w=3.83$ and encloses 84%. The second, at $w=7.02$, encloses 91%, so the rule of 7 sits at the second dark ring. At 7° and 550 nm the first ring belongs to a 5.5 µm sphere. A large sphere that absorbs nothing sends out about as much light by diffraction as by reflection and refraction, so the forward loss should be near $0.84/2=0.42$. The losses in this derivation are shares not collected, before gas calibration. The sphere solution, averaged over diameters within 10% of 5.5 µm, gives 0.43. Exactly at 5.505 µm it gives 0.36, because the light interferes and single sizes wiggle.

<a id="theory-10.23.1-p24"></a>
The estimate fails for smaller spheres. For a single 2 µm sphere it gives 0.19, and the sphere solution gives 0.26, because refracted light also leans forward. It fails for absorbing spheres too. They remove the refracted light and keep the shadow. A 10 µm sphere of index 1.53 collects 52% of its light between 7° and 170°. Add an imaginary index of 0.05 and it collects 15%.

</details>

### Do real instruments lose this much?

<a id="theory-10.23.1-p33"></a>
For the coarse mode, about this much. The evidence is thin.

<a id="theory-10.23.1-p42"></a>
The ARM handbook for the TSI 3563 quotes truncation errors of 5–10% for particles below 1 µm and 30–50% from 1 to 10 µm [[6]](#arm "Uin (2024) · §7.3, p. 5 · Quoted truncation errors for submicrometre and coarse particles."). Our ideal instrument read 37% low for the coarse mode, inside that range. The fine mode misses 3.5% before calibration and 1.8% after, below it. The comparison is loose, because the handbook gives no size distribution, index or wavelength. Its ranges also trace back to the same studies by Anderson and coworkers that underlie most TSI corrections, so it is not an independent test of them.

<a id="theory-10.23.1-p43"></a>
The study by Heintzenberg and colleagues is the only test among these sources. They sent droplets of nearly uniform size, up to 1.9 µm, through 12 instruments of three makes, and losses reached 60% for the largest. The TSI instruments broadly followed sphere calculations [[7]](#hz06 "Heintzenberg et al. (2006) · author manuscript PDF pp. 2, 16–17 and 21 · Measured truncation for test aerosol up to 1.9 µm, against sphere calculations, by make of instrument."), and another make lost more of the coarse droplets’ light than calculated. The sizes of the coarse droplets had first been [adjusted to reduce the mismatch](../optics/phase-functions.md#theory-8.4.3-p12). Neither source says whether its losses are counted before or after gas calibration.

### The backward channel has its own correction

<a id="theory-10.23.1-p25"></a>
A shutter can block the source for angles below 90°, leaving the light scattered backward. The backscatter coefficient $\sigma_{\mathrm{bsp}}$ is the true scattering from 90° to 180°, and $b$ is its share of the total [[8]](#sp "Seinfeld & Pandis (2016) · p. 637, Eq. 15.12 · Hemispheric backscatter ratio."). The instrument collects 90° to 170° and calibrates that channel separately [[2]](#mul "Müller et al. (2011) · p. 1292, Eq. 9 · Correction factor for the backscatter channel, relative to a Rayleigh gas."). Let $F_{\mathrm{b}}$ be the share of the particles’ total light collected there, so $F_{\mathrm{b}}/b$ is the collected share of their backward half. A gas sends half its light backward and has $F_{\mathrm{R}}(90^\circ,170^\circ)=0.489$ collected. Of a gas’s backward half, the instrument collects 97.7%. The backward correction divides the gas’s share by the particles’, as before,

<a id="theory-10.23.1-eq10"></a>
[Equation 10.23.1.10](#theory-10.23.1-eq10)

$$
b=\frac{\sigma_{\mathrm{bsp}}}{\sigma_{\mathrm{sp}}},\qquad
C_{\mathrm{back}}=\frac{F_{\mathrm{R}}(90^\circ,170^\circ)/(1/2)}{F_{\mathrm{b}}/b},\qquad
b_{\mathrm{rep}}=b\,\frac{C}{C_{\mathrm{back}}} .
$$

<a id="theory-10.23.1-p26"></a>
The forward lobe never enters, so $C_{\mathrm{back}}$ stays close to 1. It is 0.995 for the fine mode and 1.11 for the coarse mode. The coarse value is higher because about 12% of that mode’s backward light falls past 170°, against 2.3% for the gas. The reported backscatter fraction $b_{\mathrm{rep}}$ divides a nearly correct number by one that is too small. It reads 0.096 instead of 0.094 for the fine mode, and 0.109 instead of 0.076 for the coarse mode. This $b$ covers half of all directions. Lidar and radar backscatter refer to 180° alone, and so does the `backscatter` area in Particula.

<a id="theory-10.23.1-p27"></a>
A real shutter has a soft edge and lets in some light from below 90°. Heintzenberg and colleagues found backward readings up to 11% above the true backscatter for diameters of 0.2 to 1 µm [[7]](#hz06 "Heintzenberg et al. (2006) · author manuscript PDF p. 21 · Backscatter over-reported because light from below 90° is admitted."). Our sharp edge cannot show that.

### Calculate the sample

<a id="theory-10.23.1-p34"></a>
Run the three blocks in order in one session (about 30 seconds). The first adds the angular scattering of every size in four sectors, 0–7°, 7–90°, 90–170° and 170–180°. A 2 nm sphere stands in for the gas. The helper functions belong to this page. Particula supplies the sphere solution, which takes angles in radians and lengths in metres.

```python
import numpy as np
from particula import optics
from scipy.special import roots_legendre

angle_edges = np.radians([0, 7, 90, 170, 180])  # rad


def lognormal_mode(number_concentration, median_diameter, geometric_std, steps):
    """Return diameters (m) and the number in each size step (m⁻³)."""
    deviations = np.linspace(-5, 6, steps)  # in units of ln(geometric_std)
    diameter = median_diameter * geometric_std**deviations
    share = np.exp(-(deviations**2) / 2)
    return diameter, number_concentration * share / share.sum()


def scattering_by_sector(diameter, number, refractive_index, wavelength):
    """Return the scattering in each of the four angular sectors, in m⁻¹."""
    size_parameter = np.pi * diameter / wavelength
    refractive_index = np.broadcast_to(refractive_index, diameter.shape)
    widths = np.diff(angle_edges)
    sectors = np.zeros(4)
    groups = diameter.size // 20 + 1  # similar sizes work together
    for step in np.array_split(np.arange(diameter.size), groups):
        coefficients = optics.get_mie_coefficients(
            refractive_index[step], size_parameter[step]
        )
        # Larger spheres have finer angular ripples and need more angles.
        counts = (16 + 0.7 * size_parameter[step].max() * widths).astype(int)
        angles, solid_angles = [], []
        for start, width, count in zip(angle_edges, widths, counts):
            nodes, weights = roots_legendre(count)
            angle = start + width * (nodes + 1) / 2
            angles.append(angle)
            solid_angles.append(np.pi * np.sin(angle) * width * weights)  # sr
        amplitudes = optics.get_scattering_amplitudes(
            coefficients, np.concatenate(angles)
        )
        area_per_steradian = optics.get_differential_cross_sections(
            amplitudes.perpendicular, amplitudes.parallel, wavelength
        ).unpolarized  # m²/sr
        light = (number[step, None] * area_per_steradian).sum(axis=0)
        light *= np.concatenate(solid_angles)
        sectors += np.add.reduceat(light, np.cumsum(counts) - counts)
    return sectors


# A 2 nm sphere scatters like the calibration gas.
gas = scattering_by_sector(np.array([2e-9]), np.array([1.0]), 1.53, 550e-9)
gas_share = gas[1:3].sum() / gas.sum()
print(f"gas: {gas_share:.2%} collected")


def report(sectors):
    """Return the total scattering a gas-calibrated instrument reports."""
    return sectors[1:3].sum() / gas_share


fine_mode = lognormal_mode(1000e6, 0.20e-6, 1.6, steps=401)  # m⁻³, m, -
coarse_mode = lognormal_mode(5.0e6, 2.0e-6, 1.8, steps=3001)
dry_sample = {}
for wavelength in (450e-9, 550e-9, 700e-9):
    fine = scattering_by_sector(*fine_mode, 1.53, wavelength)
    coarse = scattering_by_sector(*coarse_mode, 1.53, wavelength)
    dry_sample[wavelength] = {
        "fine": fine,
        "coarse": coarse,
        "both": fine + coarse,
    }

for name, sectors in dry_sample[550e-9].items():
    true, reported = sectors.sum(), report(sectors)
    print(
        f"{name}: true {true * 1e6:.1f} Mm⁻¹, "
        f"collected {sectors[1:3].sum() / true:.1%}, "
        f"reported {reported * 1e6:.1f} Mm⁻¹, "
        f"correction {true / reported:.3f}"
    )
```

```text
gas: 98.31% collected
fine: true 84.2 Mm⁻¹, collected 96.5%, reported 82.7 Mm⁻¹, correction 1.018
coarse: true 71.2 Mm⁻¹, collected 62.1%, reported 45.0 Mm⁻¹, correction 1.582
both: true 155.3 Mm⁻¹, collected 80.8%, reported 127.6 Mm⁻¹, correction 1.217
```

<a id="theory-10.23.1-p35"></a>
The total from the four sectors matches the sphere solution’s own scattering cross sections, summed over the same sizes. The coarse mode has sharp resonances in size, so it needs finer steps than the fine mode. Trust it to three figures, and do not rely on the last digit of 155.3.

<a id="theory-10.23.1-p44"></a>
Now predict a change. Some instruments start at 10° instead of 7° [[2]](#mul "Müller et al. (2011) · p. 1294, Table 1 · Aurora 3000 angular range of 10° to 171°."). Which mode’s correction moves more?

1. Change 7 to 10 in `angle_edges`.
2. Rerun the first block.
3. Compare. The gas share becomes 97.74%. The corrections rise to 1.047 for the fine mode, 1.747 for the coarse mode and 1.283 for both.
4. Restore the 7.
5. Rerun the first block before you continue.

<a id="theory-10.23.1-p45"></a>
The coarse correction moves farther, yet the fine mode’s shortfall grows from 1.8% to 4.5%, which is 2.5 times as large.

### Can color replace a size measurement?

<a id="theory-10.23.1-p28"></a>
The correction depends on size, and the instrument does not measure size. It does measure color. Small particles scatter blue more strongly than red, and large ones scatter the two about equally. The scattering Ångström exponent $\mathring{a}$ puts a number on that. From 450 and 700 nm,

<a id="theory-10.23.1-eq11"></a>
[Equation 10.23.1.11](#theory-10.23.1-eq11)

$$
\mathring{a}=-\frac{\ln\left[\sigma(450\ \mathrm{nm})/\sigma(700\ \mathrm{nm})\right]}{\ln(450/700)} .
$$

<a id="theory-10.23.1-p36"></a>
Put $\sigma_{\mathrm{sp}}$ in for the true exponent and $\sigma_{\mathrm{rep}}$ for the reported one, $\mathring{a}_{\mathrm{rep}}$. The true exponents are 1.53 for the fine mode and −0.09 for the coarse mode. Truncation changes the exponents as well as the total, because the lost share differs with color. The instrument reports 1.50 and −0.35. The mixture goes the other way, from a true 0.75 to a reported 0.80. The instrument loses mostly coarse light, so the fine mode, with its steeper color, counts for more of what is left.

<a id="theory-10.23.1-p29"></a>
Anderson and Ogren proposed estimating $C$ as a straight line in the reported exponent, with coefficients $c_0$ and $c_1$ for each color, as Müller and colleagues describe it [[2]](#mul "Müller et al. (2011) · pp. 1294–1295, Eq. 12 · Linear correction in the uncorrected Ångström exponent, attributed to Anderson and Ogren (1998)."). They recalculated the coefficients. The exponent's pair of wavelengths changes with the color being corrected. They use 450 and 550 nm for blue, 450 and 700 nm for green, and 550 and 700 nm for red [[2]](#mul "Müller et al. (2011) · p. 1297, Table 3b caption · Wavelength pairs used for the exponent in each color."). For the TSI 3563 in green light, with no size cut at the inlet, they find [[2]](#mul "Müller et al. (2011) · p. 1297, Table 3b · Coefficients 1.319 and −0.129 for the TSI 3563, green, no cut.")

<a id="theory-10.23.1-eq12"></a>
[Equation 10.23.1.12](#theory-10.23.1-eq12)

$$
C\approx c_0+c_1\,\mathring{a}_{\mathrm{rep}}=1.319-0.129\,\mathring{a}_{\mathrm{rep}} .
$$

<a id="theory-10.23.1-p30"></a>
Their aerosols always had two modes, with 10% to 90% of the volume in the fine one, volume median diameters of 0.2–0.4 µm and 2–4 µm, and real indices from 1.40 to 1.52 [[2]](#mul "Müller et al. (2011) · p. 1295, §3.3 · Size distributions and refractive indices behind the fitted coefficients."). Our sample leaves that range in several places. Its index is 1.53. The coarse mode has a volume median near 5.6 µm. Each mode alone is 0% or 100% fine by volume, outside their 10–90%. Try the line anyway.

```python
def angstrom_exponent(blue, red):
    """Return the exponent between 450 and 700 nm."""
    return -np.log(blue / red) / np.log(450 / 700)


for name, green_sectors in dry_sample[550e-9].items():
    exponent = angstrom_exponent(
        report(dry_sample[450e-9][name]), report(dry_sample[700e-9][name])
    )
    # Müller et al. (2011), Table 3b: TSI 3563, green, no size cut.
    estimate = 1.319 - 0.129 * exponent
    needed = green_sectors.sum() / report(green_sectors)
    print(
        f"{name}: reported exponent {exponent:.2f}, "
        f"estimated correction {estimate:.3f}, needed {needed:.3f}, "
        f"error {estimate / needed - 1:+.1%}"
    )
```

```text
fine: reported exponent 1.50, estimated correction 1.126, needed 1.018, error +10.6%
coarse: reported exponent -0.35, estimated correction 1.364, needed 1.582, error -13.8%
both: reported exponent 0.80, estimated correction 1.215, needed 1.217, error -0.2%
```

<a id="theory-10.23.1-p31"></a>
The published line contains the measured angular response of a real TSI, which our ideal instrument lacks, so the two calculations do not describe the same device. Against our spheres, the line overcorrects the fine mode by 11% and undercorrects the coarse mode by 14%. For the mixture it comes within 0.2%. Mixtures are what the line was built from, and here the differences happen to cancel. That last agreement is no validation.

<a id="theory-10.23.1-p39"></a>
The mixture reports an exponent of 0.80 and needs $C=1.217$. A single fine mode with a median of 0.2885 µm and the same width also reports 0.80, and it needs only 1.032. Color alone cannot say which sample you have.

<a id="theory-10.23.1-p32"></a>
A line fitted to the wrong family fails for the same reason. As our own illustration, we took 91 single modes, 13 medians evenly spaced in logarithm from 0.05 to 0.4 µm at each of 7 geometric standard deviations from 1.4 to 2.0, and fitted $C=1.058-0.020\,\mathring{a}_{\mathrm{rep}}$. These numbers are ours, for ideal optics, and are not for use on data. This line is within 1% for the fine mode, 33% low for the coarse mode and 14% low for the mixture.

<a id="theory-10.23.1-p41"></a>
A change in color still tells you something. If the exponent moved, the particles did not simply all multiply by one factor. If coarse particles may be present, measure the size distribution, or remove them with an inlet and use coefficients made for that cut.

### What the ideal instrument leaves out

<a id="theory-10.23.1-p37"></a>
Our numbers describe ideal spheres in an ideal instrument. They are not a performance claim for any real one. Müller and colleagues describe the TSI 3563 response as proportional to $(\sin\theta)^{1.175}$ between 7° and 170° [[2]](#mul "Müller et al. (2011) · p. 1294, Eq. 10 and p. 1295, Table 2 · Parameterized angular sensitivity of the TSI 3563."). That is a separate correction, and the numbers here do not include it. To include it, put the measured response in place of $\sin\theta$ for the particles and for the gas. Particles that are not spheres, and coarse particles lost in the inlet, need corrections of their own.

<a id="theory-10.23.1-p38"></a>
For one steady sample, the correction follows once we know the sizes. Next the humidity rises, and the sizes themselves change.

<a id="theory-10.23.2"></a>
## 10.23.2 Wet and dry scattering enhancements

<a id="theory-10.23.2-p1"></a>
A humidified nephelometer measures the same air twice, once dried and once at a chosen relative humidity. One design runs two instruments in series with a humidifier between them [[6]](#arm "Uin (2024) · §4, p. 1 · Dry nephelometer, humidifier and wet nephelometer in series."). Follow the fine mode through it. We assume that the humidifier loses no particles and that both instruments measure at the same temperature, pressure and dilution. The number in each cubic metre then stays the same, and only the water changes.

<a id="theory-10.23.2-p2"></a>
Write relative humidity RH as a fraction, so 85% is 0.85. The scattering enhancement $f(\mathrm{RH})$ is the humid coefficient over the dry one at the same wavelength [[9]](#z13 "Zieger et al. (2013) · p. 10610, Eq. 1 · Definition of the scattering enhancement factor."),

<a id="theory-10.23.2-eq1"></a>
[Equation 10.23.2.1](#theory-10.23.2-eq1)

$$
f(\mathrm{RH})=\frac{\sigma_{\mathrm{sp}}(\mathrm{RH})}{\sigma_{\mathrm{sp}}(\mathrm{dry})} .
$$

<a id="theory-10.23.2-p31"></a>
We always write its argument, since a bare $f$ in [Section 8.4](../optics/phase-functions.md#theory-8.4.3-p2) was the share of light in a cone.

<a id="theory-10.23.2-p3"></a>
How much does a particle grow? Start from a dry state with no water at all. The hygroscopicity parameter $\kappa$, which has no units, ties the volume of water a particle holds to its dry volume, for dissolved material in balance with the vapor. Curvature makes it harder for small droplets to hold water. We neglect that here, so the [equilibrium curve](../thermodynamics/kappa-kohler-activation.md#the-equilibrium-barrier) loses its exponential factor. The [growth factor](hygroscopic-growth.md#theory-10.19.1-p2) $g$ is the wet diameter over the dry diameter $D$, both in metres. It is [[10]](#pk "Petters & Kreidenweis (2007) · p. 1962, Eq. 2 and p. 1967, Eq. 11 · Definition of kappa and its growth relation, rearranged here without the curvature term.")

<a id="theory-10.23.2-eq2"></a>
[Equation 10.23.2.2](#theory-10.23.2-eq2)

$$
g=\frac{D_{\mathrm{wet}}}{D}=\left(1+\kappa\,\frac{\mathrm{RH}}{1-\mathrm{RH}}\right)^{1/3} .
$$

<a id="theory-10.23.2-p32"></a>
This $g$ is not the asymmetry parameter $g$ of [Section 8.4](../optics/phase-functions.md#theory-8.4.2-p2).

<a id="theory-10.23.2-p4"></a>
We give every particle $\kappa=0.53$, the value found for ammonium sulfate from growth measurements [[10]](#pk "Petters & Kreidenweis (2007) · p. 1965, Table 1 · Growth-derived kappa of ammonium sulfate, 0.53 with a range of 0.33 to 0.72."). At 85% it holds three times its dry volume in water and $g=1.588$. Water, with an index of 1.333, also dilutes the refractive index, from 1.53 to 1.380. We mix by volume with the Lorentz–Lorenz rule, which averages $(m^2-1)/(m^2+2)$ instead of the index $m$. The two changes pull in opposite directions. At 550 nm, growth alone would raise the fine mode’s scattering 4.12 times. The lower index brings that down to 3.03.

<details class="theory-proof">
<summary>Show full derivation · Grow the particles, keep the count</summary>

<a id="theory-10.23.2-p5"></a>
Water activity in the droplet equals RH when curvature is neglected. By the definition of $\kappa$, the water volume divided by the dry volume is then $\kappa\,\mathrm{RH}/(1-\mathrm{RH})$. Volumes add, and the cube root of the total over the dry volume is $g$.

<a id="theory-10.23.2-p6"></a>
The water share of the wet volume is $1-g^{-3}$. The Lorentz–Lorenz rule weights each material by its share. This is our choice of model. Then split the dry sample into size steps. Step $i$ holds $N_i$ particles per cubic metre with dry diameter $D_i$. A humidifier that loses nothing keeps every $N_i$. Below, $C_{\mathrm{sca}}(D,m)$ with its subscript is the scattering cross section of one sphere, in m², and not the correction factor.

<a id="theory-10.23.2-eq3" tabindex="-1"></a>
[Equation 10.23.2.3](#theory-10.23.2-eq3) · Same count, new size and index

$$
\begin{aligned}
\frac{m_{\mathrm{wet}}^2-1}{m_{\mathrm{wet}}^2+2}
&=\frac{1}{g^3}\,\frac{m_{\mathrm{dry}}^2-1}{m_{\mathrm{dry}}^2+2}
+\left(1-\frac{1}{g^3}\right)\frac{m_{\mathrm{water}}^2-1}{m_{\mathrm{water}}^2+2},\\
f(\mathrm{RH})&=\frac{\sum_iN_i\,C_{\mathrm{sca}}(gD_i,m_{\mathrm{wet}})}{\sum_iN_i\,C_{\mathrm{sca}}(D_i,m_{\mathrm{dry}})} .
\end{aligned}
$$

<a id="theory-10.23.2-p7"></a>
At RH = 0, $g=1$ and $f=1$. If all $N_i$ are multiplied by the same number, it cancels. If the wet instrument sees a different temperature, pressure or dilution from the dry one, or the humidifier loses particles, the ratio of the counts does not cancel and must be corrected first.

</details>

### Why does the instrument report too little enhancement here?

<a id="theory-10.23.2-p8"></a>
Wet particles are larger, so more of their light passes under the 7° edge. The instrument misses a larger share after humidification than before. Apply [Equation 10.23.1.6](#theory-10.23.1-eq6) to both readings and the reported enhancement is

<a id="theory-10.23.2-eq4"></a>
[Equation 10.23.2.4](#theory-10.23.2-eq4)

$$
f_{\mathrm{rep}}(\mathrm{RH})=f(\mathrm{RH})\,\frac{C(\mathrm{dry})}{C(\mathrm{RH})} .
$$

| At 85% RH, 550 nm | Fine | Coarse | Both together |
| --- | ---: | ---: | ---: |
| True $\sigma_{\mathrm{sp}}$ (Mm⁻¹) | 255.4 | 174.0 | 429.4 |
| Correction $C$, dry | 1.018 | 1.582 | 1.217 |
| Correction $C$, 85% RH | 1.049 | 1.757 | 1.254 |
| True $f(85\%)$ | 3.03 | 2.44 | 2.76 |
| Reported $f(85\%)$ | 2.94 | 2.20 | 2.68 |
| Reported $f(85\%)$ too low by | 3.0% | 9.9% | 3.0% |

<a id="theory-10.23.2-p9"></a>
Correct each reading with its own factor. To find the humid one, measure the dry size distribution and grow it with a trial $\kappa$, using Equations [10.23.2.2](#theory-10.23.2-eq2) and [10.23.2.3](#theory-10.23.2-eq3). Compute $C(\mathrm{RH})$ and the reported enhancement that [Equation 10.23.2.4](#theory-10.23.2-eq4) then gives. Adjust $\kappa$ until that calculated reported value matches the measured one. This recipe assumes that every size takes up water alike and that the dry index is known. Correcting only for the dry size leaves the whole error in $f(\mathrm{RH})$. A color-based correction gets harder here, too. In sphere calculations for mostly submicrometre aerosol on the North China Plain, the needed factor rose with humidity and points scattered farther from the single-line estimate [[11]](#qiu "Qiu et al. (2021) · p. 4887 and Fig. 12, p. 4889 · Calculated truncation correction against humidity for an Aurora 3000."). That study used a different instrument. We know of no measurement of this bias in $f(\mathrm{RH})$ itself.

<a id="theory-10.23.2-p28"></a>
The bias can also change sign. Suppose the coarse mode is dust that takes up no water, while the fine mode grows as before. At 85% RH the fine light then makes up more of the total, and $C$ falls instead of rising. The true $f(85\%)$ is 2.10 and [Equation 10.23.2.4](#theory-10.23.2-eq4) gives a reported 2.26, which is too high. A single $\kappa$ fitted to that reported value fails here, because it wets the dust too. The fit gives $\kappa=0.39$ and a “corrected” $f(85\%)$ of 2.32, farther from the true 2.10 than the uncorrected value. You need growth measured size by size, or the composition of each mode.

### Same κ, different enhancement

<a id="theory-10.23.2-p10"></a>
Set the instrument aside and compare the true values. Both groups have the same $\kappa$ and the same index, yet $f(85\%)$ is 3.03 for the fine mode and 2.44 for the coarse one. [Tiny spheres scatter as the sixth power of diameter, and very large ones, on average, as the second](../optics/sphere-limits.md). So $f(\mathrm{RH})$ is not a property of composition alone. Zieger and colleagues found that small particles that take up little water can show the same enhancement as large ones that take up a lot [[9]](#z13 "Zieger et al. (2013) · p. 10614, Fig. 2 and text · The same enhancement from different sizes and hygroscopicities.").

### How does 3.03 compare with real air?

<a id="theory-10.23.2-p11"></a>
The same authors compared European campaigns. Each value is a campaign mean at 85% RH and 550 nm, and the ± is the spread over the campaign, not the measurement error [[9]](#z13 "Zieger et al. (2013) · p. 10615, Table 2 · Measured enhancement at 85% RH and 550 nm, mean and standard deviation.").

| Measured aerosol | $f(85\%)$ |
| --- | ---: |
| Saharan dust, Jungfraujoch | 1.28 ± 0.10 |
| Polluted marine, Mace Head | 1.80 ± 0.26 |
| Continental south, Cabauw | 1.86 ± 0.17 |
| Clean marine, Mace Head | 2.28 ± 0.19 |
| Free troposphere and boundary layer, Jungfraujoch | 2.32 ± 0.31 |
| Rural continental, Melpitz | 2.77 ± 0.37 |
| Maritime, Cabauw | 3.38 ± 0.31 |
| Arctic without sea salt, Ny-Ålesund | 3.41 ± 0.66 |

<a id="theory-10.23.2-p12"></a>
The authors corrected their readings for truncation, so compare the table with our true 3.03, not the reported 2.94. Our value lies inside the measured span. That makes it plausible and no more, because we chose the size and $\kappa$ freely. The dry states differ as well. “Dry” in practice usually means below 30–40% RH [[12]](#z10 "Zieger et al. (2010) · p. 3875 · Recommended dry reference below 30–40% relative humidity."). Our fine mode at 40% already scatters 1.23 times its dry value, so measured against a 40% reference our 3.03 becomes 2.47. State the reference with every $f(\mathrm{RH})$.

<a id="theory-10.23.2-p13"></a>
Our shortcuts matter less than the humidity itself. Keep the curvature term, with a surface tension of 0.072 N m⁻¹ at 298 K, and the fine mode’s $f(85\%)$ falls from 3.03 to 2.98. Mix the index linearly by volume instead, as Zieger and colleagues do [[9]](#z13 "Zieger et al. (2013) · p. 10614, Eq. 6 and text below Eq. 3 · Volume-weighted index, and curvature neglected above 80 nm."), and $f(85\%)$ rises from 3.03 to 3.06. The shortcut without curvature overstates $g$ more as particles get smaller. The error reaches 1% at a dry diameter of 219 nm, near the fine mode’s median, and 5% at 42 nm. An error of two percentage points either way at 85% RH moves $f$ between 2.75 and 3.40.

### Curves that summarize a humidity scan

<a id="theory-10.23.2-p14"></a>
Measured scans are often reduced to one or two numbers. One form has a single exponent $\gamma$ [[12]](#z10 "Zieger et al. (2010) · p. 3883, Eq. 8 · One-parameter fit of the enhancement."). Another adds a scale $s$ to an exponent $q$, which its authors write as *a* and *b* [[13]](#aeb "Flynn et al. (2012) · §3.3, item 6, p. 9 · Two-parameter humidity fit used for ARM data."),

<a id="theory-10.23.2-eq5"></a>
[Equation 10.23.2.5](#theory-10.23.2-eq5)

$$
f(\mathrm{RH})\approx(1-\mathrm{RH})^{-\gamma}\qquad\text{or}\qquad
f(\mathrm{RH})\approx s\,(1-\mathrm{RH})^{-q} .
$$

<a id="theory-10.23.2-p15"></a>
These are fits, not laws. Force the first through our fine mode at 85% and $\gamma=0.585$. It then predicts 1.35 at 40% RH, where the sphere calculation gives 1.23. When a scan cannot be fitted, ARM processing falls back on default values of $s$ and $q$, which do not describe any particular aerosol [[13]](#aeb "Flynn et al. (2012) · p. 9, Table 1 · Default coefficients used when a fit fails quality limits.").

### More water or more particles?

<a id="theory-10.23.2-p16"></a>
Now return to the question from the opening. The fine mode’s green scattering has doubled from 84.2 to 168.3 Mm⁻¹. Raising RH to 73.9% does it. So does putting 2000 dry particles in each cubic centimetre instead of 1000. By true green scattering alone, the two look the same. Before you read the table, predict which of the other signals can move when only the number changes.

| Fine mode, true values | Dry | Twice the number, dry | 73.9% RH |
| --- | ---: | ---: | ---: |
| $\sigma_{\mathrm{sp}}$ at 550 nm (Mm⁻¹) | 84.2 | 168.3 | 168.3 |
| Ångström exponent, 450 and 700 nm | 1.53 | 1.53 | 1.32 |
| Backscatter fraction $b$ at 550 nm | 0.094 | 0.094 | 0.061 |

<a id="theory-10.23.2-p17"></a>
When only the number changes, neither of the other signals moves. Multiplying the count of every particle, in every mode, by one factor multiplies $\beta$ at every angle and color by that factor, which cancels from each ratio. We call this comparison the ratio test. Humidity moves both signals, and it does so in two ways at once. The spheres get larger, and water lowers their index. The next table applies one change at a time.

| Fine mode, true values | Ångström exponent, 450 and 700 nm | Backscatter fraction $b$ at 550 nm |
| --- | ---: | ---: |
| Dry | 1.53 | 0.094 |
| Larger size only, index kept at 1.53 | 0.96 | 0.088 |
| Lower index only, dry size | 1.81 | 0.074 |
| Both, 73.9% RH | 1.32 | 0.061 |

<a id="theory-10.23.2-p29"></a>
Compare each middle row with the dry row to see what that change does alone. Growth lowers the exponent, and the diluted index partly restores it. The diluted index causes most of the fall in $b$, and growth adds a little.

<a id="theory-10.23.2-p30"></a>
The color signal needs a caution. At 85% RH instead, our single fine mode gives a true $f(85\%)$ of 2.83 at 450 nm and 3.33 at 700 nm, a strong color dependence. For the coarse mode alone, that humidity hardly moves the true exponent, from −0.09 to −0.07, while the true $b$ still falls from 0.076 to 0.054. Field data lie nearer the coarse case. At their five European sites, Zieger and colleagues report that the enhancement at 85% RH varied by less than 5% from 450 to 700 nm [[9]](#z13 "Zieger et al. (2013) · p. 10610 · Enhancement at 85% RH nearly the same at 450, 550 and 700 nm, as site means."), which leaves room for only a small change in the exponent. The field values are site means, so single hours may differ. In ambient air, then, color can be a weak signal of water, and the backscatter fraction carries more of the test.

<details class="theory-proof">
<summary>Show full derivation · A common factor leaves every ratio alone</summary>

<a id="theory-10.23.2-p18"></a>
Let every $N_i$ become $2N_i$ with sizes and index fixed. The angular coefficient is a sum over particles, each in proportion to its number. It doubles at every angle and wavelength, and so does every integral of it.

<a id="theory-10.23.2-eq6" tabindex="-1"></a>
[Equation 10.23.2.6](#theory-10.23.2-eq6) · Twice every number

$$
\begin{aligned}
\beta&\to2\beta,\qquad
\sigma_{\mathrm{sp}}\to2\sigma_{\mathrm{sp}},\qquad
\sigma_{\mathrm{bsp}}\to2\sigma_{\mathrm{bsp}},\\
b&\to\frac{2\sigma_{\mathrm{bsp}}}{2\sigma_{\mathrm{sp}}}=b,\\
\mathring{a}&\to-\frac{\ln\left[2\sigma(450\ \mathrm{nm})/2\sigma(700\ \mathrm{nm})\right]}{\ln(450/700)}=\mathring{a} .
\end{aligned}
$$

<a id="theory-10.23.2-p19"></a>
The same cancellation holds for $F_{\mathrm{p}}$, $C$ and $f(\mathrm{RH})$. The reported coefficients double with the true ones, so the reported ratios stay fixed as well.

</details>

<a id="theory-10.23.2-p20"></a>
Truncation does not spoil the ratio test. For our fine mode at 73.9% RH, the reported exponent falls from 1.50 to 1.27 and the reported backscatter fraction from 0.096 to 0.064. [Figure 10.23.2.1](#theory-10.23.2-fig1) follows the true values from dry air to 92%. Compare each falling curve with its dashed line.

<a id="theory-10.23.2-fig1"></a>
![Three panels against relative humidity from 0 to 92% for the fine mode. In the first, scattering relative to dry rises slowly and then steeply. It crosses a dashed line at 2, which marks dry particles at twice the number, at 74%. A vertical line and an open circle mark that humidity in every panel. At 85% a filled circle marks the true value, 3.03, and an open square marks the reported one, 2.94, on a dotted curve just below. In the second, the Ångström exponent falls from 1.53 dry to 1.32 at 74%. In the third, the backscatter fraction falls from 0.094 to 0.061. Dashed lines in both show that doubling the number leaves the dry values unchanged.](../../images/nephelometers/humidity.svg)

[Figure 10.23.2.1](#theory-10.23.2-fig1) · Calculated response of the fine mode (1000 cm⁻³, dry median 0.20 µm, geometric standard deviation 1.6, dry index 1.53, $\kappa=0.53$) to humidity, without the curvature term. (a) Scattering at 550 nm relative to dry, true (solid) and as reported by an ideal 7–170° instrument calibrated with a gas (dotted). (b) True Ångström exponent between 450 and 700 nm. (c) True backscatter fraction at 550 nm. Solid curves are true values for the humidified mode, and dashed lines show the dry population at twice the number. The vertical line and open circles mark 74% RH, where the true scattering has doubled. At 85% RH, the filled circle is the true value and the open square the reported one.

### Calculate the two cases

<a id="theory-10.23.2-p21"></a>
Run this in the same session, after the first two blocks, with 7° restored. It prints the humidity that doubles the fine mode’s green scattering, then the signals for each change in the sample, then the values at 85% RH. In the dust cases the coarse mode stays dry.

```python
from particula.optics.humidity import hydrate_index, subsaturated_growth
from scipy.optimize import brentq


def humidify(mode, relative_humidity):
    """Return wet diameters (m), unchanged numbers (m⁻³) and wet indices."""
    dry_diameter, number = mode
    # Humidity is a fraction, growth takes a radius, and a Kelvin length of
    # zero neglects curvature.
    wet_radius, water_to_dry_volume = subsaturated_growth(
        dry_diameter / 2, relative_humidity, kappa=0.53, kelvin_length=0.0
    )
    wet_index = hydrate_index(1.53, 1.333, water_to_dry_volume)
    return 2 * wet_radius, number, wet_index


def three_colors(mode, relative_humidity):
    """Return the four sectors at 450, 550 and 700 nm, one row per color."""
    wet_mode = humidify(mode, relative_humidity)
    return np.array(
        [
            scattering_by_sector(*wet_mode, wavelength)
            for wavelength in dry_sample
        ]
    )


def distance_from_double(relative_humidity):
    """Return the green enhancement of the fine mode minus 2."""
    wet_mode = humidify(fine_mode, relative_humidity)
    return scattering_by_sector(*wet_mode, 550e-9).sum() / fine[1].sum() - 2


fine, coarse = (
    np.array([sectors[name] for sectors in dry_sample.values()])
    for name in ("fine", "coarse")
)
# The search returns a fraction, printed below as a percentage.
double = brentq(distance_from_double, 0.5, 0.9, xtol=1e-5)
print(f"fine mode doubles at {double:.1%} RH")
fine_double, coarse_double = (
    three_colors(mode, double) for mode in (fine_mode, coarse_mode)
)

# Each case: the sample, then the dry sample it is compared with.
both = fine + coarse
cases = {
    "fine, dry": (fine, fine),
    "fine, twice the number": (2 * fine, fine),
    "fine, doubling RH": (fine_double, fine),
    "coarse, dry": (coarse, coarse),
    "both, dry": (both, both),
    "both, fine number doubled": (2 * fine + coarse, both),
    "both, coarse number doubled": (fine + 2 * coarse, both),
    "both, doubling RH": (fine_double + coarse_double, both),
    "dust, doubling RH": (fine_double + coarse, both),
}
# The gas sends half its light backward and sets the backward scale.
gas_back_share = gas[2] / (gas.sum() / 2)
print("true | reported: σ (Mm⁻¹), times dry, exponent, b")
for name, (sample, dry) in cases.items():
    blue, green, red = sample
    true = (
        f"{green.sum() * 1e6:.1f}, {green.sum() / dry[1].sum():.2f}, "
        f"{angstrom_exponent(blue.sum(), red.sum()):.2f}, "
        f"{green[2:].sum() / green.sum():.3f}"
    )
    reported = (
        f"{report(green) * 1e6:.1f}, {report(green) / report(dry[1]):.2f}, "
        f"{angstrom_exponent(report(blue), report(red)):.2f}, "
        f"{green[2] / gas_back_share / report(green):.3f}"
    )
    print(f"{name}: {true} | {reported}")

fine_85, coarse_85 = (
    scattering_by_sector(*humidify(mode, 0.85), 550e-9)
    for mode in (fine_mode, coarse_mode)
)
print("at 85% RH, true | reported: σ (Mm⁻¹), times dry; C")
for name, green, dry in (
    ("fine", fine_85, fine[1]),
    ("coarse", coarse_85, coarse[1]),
    ("both", fine_85 + coarse_85, both[1]),
    ("dust", fine_85 + coarse[1], both[1]),
):
    true, reported = green.sum(), report(green)
    print(
        f"{name}: {true * 1e6:.1f}, {true / dry.sum():.2f} | "
        f"{reported * 1e6:.1f}, {reported / report(dry):.2f}; "
        f"C {true / reported:.3f}"
    )
```

<a id="theory-10.23.2-p34"></a>
In the output, values left of the bar are true, and those right of it are what the ideal instrument reports. $C$ is the correction for the total.

```text
fine mode doubles at 73.9% RH
true | reported: σ (Mm⁻¹), times dry, exponent, b
fine, dry: 84.2, 1.00, 1.53, 0.094 | 82.7, 1.00, 1.50, 0.096
fine, twice the number: 168.3, 2.00, 1.53, 0.094 | 165.3, 2.00, 1.50, 0.096
fine, doubling RH: 168.3, 2.00, 1.32, 0.061 | 162.3, 1.96, 1.27, 0.064
coarse, dry: 71.2, 1.00, -0.09, 0.076 | 45.0, 1.00, -0.35, 0.109
both, dry: 155.3, 1.00, 0.75, 0.086 | 127.6, 1.00, 0.80, 0.100
both, fine number doubled: 239.5, 1.54, 1.02, 0.088 | 210.3, 1.65, 1.07, 0.099
both, coarse number doubled: 226.5, 1.46, 0.48, 0.083 | 172.6, 1.35, 0.49, 0.103
both, doubling RH: 296.7, 1.91, 0.69, 0.060 | 237.7, 1.86, 0.75, 0.074
dust, doubling RH: 239.5, 1.54, 0.88, 0.066 | 207.2, 1.62, 0.89, 0.073
at 85% RH, true | reported: σ (Mm⁻¹), times dry; C
fine: 255.4, 3.03 | 243.3, 2.94; C 1.049
coarse: 174.0, 2.44 | 99.0, 2.20; C 1.757
both: 429.4, 2.76 | 342.4, 2.68; C 1.254
dust: 326.5, 2.10 | 288.3, 2.26; C 1.133
```

### When does the ratio test fail?

<a id="theory-10.23.2-p22"></a>
The ratio test asks whether color and the backward share moved, and it needs every particle count, in all modes, to change by the same factor. Bring back the coarse mode and change the mixture in four ways. In the last row the coarse particles are dust that takes up no water, so only the fine mode grows.

| Fine and coarse together | True $\sigma_{\mathrm{sp}}$ at 550 nm (Mm⁻¹) | Ångström exponent (450 and 700 nm), true / reported | $b$ at 550 nm, true / reported |
| --- | ---: | ---: | ---: |
| Dry | 155.3 | 0.75 / 0.80 | 0.086 / 0.100 |
| Fine number doubled, dry | 239.5 | 1.02 / 1.07 | 0.088 / 0.099 |
| Coarse number doubled, dry | 226.5 | 0.48 / 0.49 | 0.083 / 0.103 |
| Every mode at 73.9% RH | 296.7 | 0.69 / 0.75 | 0.060 / 0.074 |
| Fine mode at 73.9% RH, dust dry | 239.5 | 0.88 / 0.89 | 0.066 / 0.073 |

<a id="theory-10.23.2-p33"></a>
Extra fine particles raise the exponent with no water involved. With dust present, water on the fine mode raises it too, so a rising exponent does not exclude water. Extra coarse particles lower it, so a falling exponent does not prove water either. The backscatter fraction still separates these cases. It moves by no more than about 3% when either number doubles, and it falls by 23–30%, true or reported, when water arrives. Small changes in it need care, because the true and reported values can move in opposite directions, as they do when the coarse number doubles. The reported values here also assume a sharp shutter, and [a real one has a soft edge](#theory-10.23.1-p27).

<a id="theory-10.23.2-p23"></a>
A different dry population can copy one signal. Replace the fine mode by 1370 dry particles per cubic centimetre with a median of 0.224 µm. It gives the same doubled true green scattering and the same true exponent, 1.32, as the humid sample. Its true backscatter fraction is 0.090 instead of 0.061, so backward light separates these two. Change the width or the index as well and there are more unknowns than signals. Then even all three signals cannot settle it. Several changes can also cancel, for example fewer particles as the humidity rises. The safest evidence is a dry instrument measuring the same air at the same time, or a particle counter beside it.

<a id="theory-10.23.2-p24"></a>
The humidity itself can mislead. Zieger and colleagues put the uncertainty in the cell at 1.5 to 2 percentage points, worth less than 14% in $f(85\%)$ for very hygroscopic aerosol and less than 20% once both scattering readings are included [[9]](#z13 "Zieger et al. (2013) · p. 10612 · Uncertainty of cell humidity and of the enhancement at 85% RH."). Burgos and colleagues estimate more, 18% to 32% at 85% RH. Their range covers aerosol up to 10 µm that scatters 50 Mm⁻¹ in green light, averaged over one minute, and it grows with $\gamma$ from 0.2 to 0.9 [[14]](#b19 "Burgos et al. (2019) · p. 10, Table 4 · Uncertainty of the enhancement at 85% RH for three values of gamma.").

<a id="theory-10.23.2-p26"></a>
Over a range of lower humidities, some salts can be either crystals or solution. A dry crystal turns to liquid at one humidity and dries out again only at a lower one, so the same RH can give two sizes, depending on the path [[15]](#b20 "Burgos et al. (2020) · PDF p. 14 · Hysteresis between efflorescence and deliquescence, and 85% RH chosen above it."). Our $\kappa$ curve assumes dissolved particles. A crystalline salt takes up no water until it reaches the humidity at which it dissolves, its deliquescence humidity. So as the humidity rises, a dry ammonium sulfate particle would stay dry at 73.9% RH, and its scattering would not double.

<a id="theory-10.23.2-p27"></a>
The contrast in this section is a calculation, not an observation. Field records that pair dry and humid scattering with particle counts do exist, such as the [Prague-Suchdol hours](../../studies/validation/material-properties/optical-integration.md#prague-suchdol-optical-retrieval-inputs) kept with Particula. In them the count changes from hour to hour along with the humidity, so the scattering would first have to be divided by the count. Even that works only if the mix of dry sizes holds.

### What do you need besides the total?

> A gas calibration fixes the scale for particles that scatter like a gas. For larger ones, multiply by the gas’s collected fraction over the particles’ own, which you calculate from their size distribution. To separate water from number, compare ratios. Doubling every dry particle leaves the Ångström exponent and the backscatter fraction where they were. In a fine mode alone, water lowers both, though in a mixture with dust it can raise the exponent. If they move, suspect water or a changed dry mix. If they stay put, check with a parallel dry instrument or a particle counter.

<a id="theory-10.23.2-p25"></a>
So the 45 Mm⁻¹ reported for five coarse particles stood for 71, and the instrument read 37% low even after a perfect calibration. For the fine particles it read 2% low. When their scattering doubled at 74% RH, the reported value rose 1.96 times, and the color and direction of the light still pointed to water. All of this holds for lossless spheres, sharp angular limits and a dry population that keeps its shape. If the particles also absorb, the light they keep never reaches any angle, and a nephelometer cannot see it. How do we measure that part? [Section IV.1.2 on filter absorption and photoacoustic measurements](filter-absorption.md) takes up the question.

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="tsi"></a>
[1] TSI Incorporated (2009). *Model 3563 Integrating Nephelometer: Operation and Service Manual*. P/N 1933563, Revision G. [Copy at NOAA](https://www.gml.noaa.gov/aero/docs/TSI_neph_manual_2009-10.pdf). Ch. 7, p. 7-2 and p. 7-4, Eqs. 7-4 and 7-5. PDF pp. 89 and 92. Return to [the angular limits and weighting](#theory-10.23.1-p4) or [the calibration gases](#theory-10.23.1-p12).

<a id="mul"></a>
[2] T. Müller, M. Laborde, G. Kassell and A. Wiedensohler (2011). Design and performance of a three-wavelength LED-based total scatter and backscatter integrating nephelometer. *Atmospheric Measurement Techniques* 4, 1291–1303. [doi:10.5194/amt-4-1291-2011](https://doi.org/10.5194/amt-4-1291-2011). P. 1292, Eqs. 4, 5, 8 and 9. Pp. 1294–1295, Eqs. 10 and 12, Tables 1 and 2, and §3.3. P. 1297, Table 3b. They attribute the linear correction to T. L. Anderson and J. A. Ogren (1998), [doi:10.1080/02786829808965551](https://doi.org/10.1080/02786829808965551), which we have not read. Return to [the correction factor](#theory-10.23.1-p14), [the backscatter fraction](#theory-10.23.1-p25), [the 10° limit](#theory-10.23.1-p44), [the linear correction](#theory-10.23.1-p29), [the basis of the fit](#theory-10.23.1-p30) or [the real angular response](#theory-10.23.1-p37).

<a id="teri"></a>
[3] M. Teri and coauthors (2022). Impact of particle size, refractive index, and shape on the determination of the particle scattering coefficient – an optical closure study evaluating different nephelometer angular truncation and illumination corrections. *Atmospheric Measurement Techniques* 15, 3161–3187. [doi:10.5194/amt-15-3161-2022](https://doi.org/10.5194/amt-15-3161-2022). P. 3163, Eq. 3. Return to [the Rayleigh share](#theory-10.23.1-p13).

<a id="mtl"></a>
[4] Michael I. Mishchenko, Larry D. Travis and Andrew A. Lacis (2002). *Scattering, Absorption, and Emission of Light by Small Particles*. Cambridge University Press. ISBN 9780521782524. [Authors’ electronic edition at NASA GISS](https://www.giss.nasa.gov/pubs/books/2002_Mishchenko_mi06300n/). §8.1, p. 227. Return to [the diffraction angle](#theory-10.23.1-p20).

<a id="bh"></a>
[5] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pages refer to the 1998 paperback edition, Wiley-VCH printing, ISBN 9780471293408. Pp. 110–111, Eq. 4.73. Return to [the diffraction angle](#theory-10.23.1-p20).

<a id="arm"></a>
[6] J. Uin (2024). *Nephelometer Instrument Handbook*. DOE/SC-ARM-TR-165. [Copy at ARM](https://www.arm.gov/publications/tech_reports/handbooks/nephelometer_handbook.pdf). §4, p. 1. §7.3, p. 5. Return to [the quoted losses](#theory-10.23.1-p42) or [the paired instruments](#theory-10.23.2-p1).

<a id="hz06"></a>
[7] J. Heintzenberg and coauthors (2006). Intercomparisons and Aerosol Calibrations of 12 Commercial Integrating Nephelometers of Three Manufacturers. *Journal of Atmospheric and Oceanic Technology* 23, 902–914. [doi:10.1175/JTECH1892.1](https://doi.org/10.1175/JTECH1892.1). [Author manuscript at NOAA](https://gml.noaa.gov/aftp/aerosol/doc/articles/Heintzenberg_2006_JTech_GAWneph.pdf), dated 25 April 2006. Page numbers are PDF pages of that manuscript, pp. 2, 16–17 and 21. Return to [the measured losses](#theory-10.23.1-p43) or [the soft shutter edge](#theory-10.23.1-p27).

<a id="sp"></a>
[8] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics: From Air Pollution to Climate Change*, 3rd edition. Wiley. P. 637, Eq. 15.12. Return to [the backscatter fraction](#theory-10.23.1-p25).

<a id="z13"></a>
[9] P. Zieger and coauthors (2013). Effects of relative humidity on aerosol light scattering: results from different European sites. *Atmospheric Chemistry and Physics* 13, 10609–10631. [doi:10.5194/acp-13-10609-2013](https://doi.org/10.5194/acp-13-10609-2013). P. 10610, Eq. 1 and text. P. 10612. P. 10614, Eqs. 3 and 6 and Fig. 2. P. 10615, Table 2. Return to [the enhancement](#theory-10.23.2-p2), [size against composition](#theory-10.23.2-p10), [the measured values](#theory-10.23.2-p11), [the shortcuts](#theory-10.23.2-p13), [the color dependence measured in the field](#theory-10.23.2-p30) or [the humidity limits](#theory-10.23.2-p24).

<a id="pk"></a>
[10] M. D. Petters and S. M. Kreidenweis (2007). A single parameter representation of hygroscopic growth and cloud condensation nucleus activity. *Atmospheric Chemistry and Physics* 7, 1961–1971. [doi:10.5194/acp-7-1961-2007](https://doi.org/10.5194/acp-7-1961-2007). P. 1962, Eq. 2. P. 1965, Table 1. P. 1967, Eq. 11. Return to [the growth relation](#theory-10.23.2-p3) or [the value for ammonium sulfate](#theory-10.23.2-p4).

<a id="qiu"></a>
[11] J. Qiu and coauthors (2021). New correction method for the scattering coefficient measurements of a three-wavelength nephelometer. *Atmospheric Measurement Techniques* 14, 4879–4891. [doi:10.5194/amt-14-4879-2021](https://doi.org/10.5194/amt-14-4879-2021). P. 4887 and Fig. 12, p. 4889. Return to [the correction in humid air](#theory-10.23.2-p9).

<a id="z10"></a>
[12] P. Zieger and coauthors (2010). Effects of relative humidity on aerosol light scattering in the Arctic. *Atmospheric Chemistry and Physics* 10, 3875–3890. [doi:10.5194/acp-10-3875-2010](https://doi.org/10.5194/acp-10-3875-2010). P. 3875. P. 3883, Eq. 8. Return to [the dry reference](#theory-10.23.2-p12) or [the fitted curves](#theory-10.23.2-p14).

<a id="aeb"></a>
[13] C. Flynn, D. Turner, A. Koontz, D. Chand and C. Sivaraman (2012). *Aerosol Best Estimate (AEROSOLBE) Value-Added Product*. DOE/SC-ARM/TR-115. [Copy at ARM](https://www.arm.gov/publications/tech_reports/doe-sc-arm-tr-115.pdf). §3.3, item 6, and Table 1, p. 9. Return to [the fitted curves](#theory-10.23.2-p14) or [the default coefficients](#theory-10.23.2-p15).

<a id="b19"></a>
[14] M. A. Burgos and coauthors (2019). A global view on the effect of water uptake on aerosol particle light scattering. *Scientific Data* 6, 157. [doi:10.1038/s41597-019-0158-7](https://doi.org/10.1038/s41597-019-0158-7). P. 10, Table 4. Return to [the humidity limits](#theory-10.23.2-p24).

<a id="b20"></a>
[15] M. A. Burgos and coauthors (2020). A global model–measurement evaluation of particle light scattering coefficients at elevated relative humidity. *Atmospheric Chemistry and Physics* 20, 10231–10258. [doi:10.5194/acp-20-10231-2020](https://doi.org/10.5194/acp-20-10231-2020). PDF p. 14. Return to [the crystal and solution states](#theory-10.23.2-p26).
