---
theorySection: true
theorySymbols:
  α: local-phase-angle@theory-21.4.1-p1
  θ: local-scattering-angle@theory-21.4.1-p1
  τ: local-vertical-optical-depth@theory-21.4.1-p15
  μ: local-cosine-of-zenith-angle@theory-21.4.1-p3
  T: local-direct-transmission@theory-21.4.1-p15
  e: local-natural-base@theory-21.4.1-p15
  P: local-phase-function@theory-21.4.1-p15
  f: local-onward-scattered-fraction@theory-21.4.1-p15
  A: local-ground-albedo@theory-21.4.1-p15
  R: local-reflectance-factor@theory-21.4.1-p2
  p: local-grain-polarization@theory-21.4.1-p5
  q: local-signed-polarization@theory-21.4.1-p5
  I: local-radiance@theory-21.4.1-p7
  E: local-direct-normal-irradiance@theory-21.4.1-p7
  t: local-optical-depth-below-cloud-top@theory-21.4.1-p7
  π: local-circle-constant@theory-21.4.1-p7
  J: local-polarized-radiance@theory-21.4.1-p9
  δ: local-transit-depth@theory-21.4.2-p2
  r: local-distance-from-planet-center@theory-21.4.2-p2
  b: local-closest-distance-to-center@theory-21.4.2-p2
  F: local-mean-ring-loss@theory-21.4.2-p3
  h: local-equivalent-height@theory-21.4.2-p3
  z: local-cloud-top-height@theory-21.4.2-p3
  L: local-path-length-in-cloud@theory-21.4.2-p8
  Δ: local-cloud-thickness@theory-21.4.2-p8
  a: local-median-grain-radius@theory-21.4.2-p18
  D: local-data-set@theory-21.4.2-p16
  y: local-measured-value@theory-21.4.2-p16
  i: local-measurement-index@theory-21.4.2-p16
  m: local-modeled-value@theory-21.4.2-p16
  σ: local-standard-error@theory-21.4.2-p16
  χ: local-scaled-misfit@theory-21.4.2-p16
  w: local-prior-weight@theory-21.4.2-p18
description: Hide two different clouds behind one shadow, then add reflected light and polarization to see how strongly they favor one and why the other stays in play. Find out what a spectrum of a distant planet measures and what the answer borrows from its assumptions.
---

# 21.4 Retrieving layers on distant worlds

<a id="theory-21.4"></a>
<a id="theory-21.4-fig1"></a>
![Starlight reaches an observer from one cloudy world in two ways. In front, light reflects from the cloud and from the ground beneath it. From behind, light grazes the cloud and dims while the opaque body casts a shadow. Below, a large body with low cloud and a small body with high cloud cast the same shadow.](../../images/retrieving-layers-on-distant-worlds/toc.svg)

<a id="theory-21.4-p1"></a>
Most planets around other stars are too far away to show us a disk. At one point in the orbit we catch light that the planet reflects. If the orbit brings the planet across its star, we can also catch starlight that skimmed the planet’s edge. Neither beam arrives with a map of where it traveled. Measure the reflected brightness and the shadow at a series of wavelengths. Each series gives us a spectrum. Can the two spectra tell us both cloud height and grain size?

<a id="theory-21.4-p5"></a>
We test the idea on a world we invent. Its cloud top stands 30 km above the ground, and half of its grains are smaller than 1 µm in radius. Now build a rival with the same grains, a top 10 km higher and 38% less *vertical optical depth*. That quantity measures how strongly the cloud weakens a beam passing straight down through it. It is not the fraction of light blocked, so 38% less of it need not mean a shadow 38% smaller. The rival matches both spectra well within the errors we assume.

<a id="theory-21.4-p6"></a>
One matching rival does not tell us how likely its height is. For that we compare nine pairs of height and size that start out equally likely. Each pair may use any haze amount and ground brightness within a stated range. The two spectra give the correct pair a probability of 58%. Adding *polarization*, the preference of reflected light for one direction of vibration, raises it to 82%. The pair with the rival’s height and size keeps most of the rest. Let the lit side hold less haze than the edge, and the same method can favor the wrong height.

## Knowledge graph

<a id="theory-21.4-fig2"></a>
<img src="../../images/retrieving-layers-on-distant-worlds/map.svg" width="400" alt="Two rings around the same ground cast the same shadow. One reaches 10 km and blocks all the light in its ring. The other reaches 20 km and blocks about half on average. Height and optical depth can trade. Grain size and count affect optical depth. Polarization changes with grain size and phase angle. In a thin layer, more haze adds polarized light, and ground light dilutes it. Brightness and polarization together constrain haze amount. The shadow then helps constrain height. In a separate test of nine pairs, the 30 km cloud with 1 µm grains made the data. It gets 82.2% probability and 40 km with 1 µm gets 17.5%. This model has no gas, a known ground radius and the same cloud on the lit side and the edge. Dashed arrows show inference.">

<a id="theory-21.4-p2"></a>
Before returning to the 30 and 40 km clouds, try the simpler pair in the dark panel. Each bar is a ring of cloud around the same ground. Its height shows how far the cloud reaches and its width the share of light it blocks, averaged over the ring. One ring is low and opaque. The other reaches twice as high and lets about half the light through. To the precision of the drawing the bars have equal areas, so at one wavelength the two rings cast the same shadow. Raise the cloud, thin the haze by the right amount, and the shadow stays the same. The opening picture matched its shadows another way, with opaque clouds around bodies of different size.

<a id="theory-21.4-p3"></a>
Now look for a test that does not use the shadow. Grain size sets how the polarization of reflected light changes with the *phase angle*, the angle at the planet between star and observer. In a thin layer, more haze returns more polarized light. Light from the ground dilutes it. A bright surface can therefore hide the effect of extra haze. Measuring brightness as well as polarization helps constrain the amount of haze, measured here by its vertical optical depth. In this model, which contains no gas, it says nothing directly about height.

<a id="theory-21.4-p4"></a>
The dashed arrows lead to a separate test, with cloud tops at 30 and 40 km instead of the two rings above. Once brightness and polarization limit how much haze there is, the shadow helps locate it. The 30 km cloud made the data. Each percentage below the clouds gives the probability of one of nine *pairs* of height and grain size. With brightness, polarization and the shadow together, 30 km with 1 µm gets 82.2%. The rival pair, 40 km with 1 µm, keeps 17.5%, because a higher layer with less haze can still fit. We assumed a known ground radius. Allow 5 km of uncertainty and the first pair falls to 51%. We also assumed that the lit side, where we see reflected light, and the edge, where starlight passes through, share the same cloud.

<a id="theory-21.4.1"></a>
## 21.4.1 Phase and polarization

<a id="theory-21.4.1-p1"></a>
Begin with the reflected light. The phase angle $\alpha$ is 0° when we see the full lit face and approaches 180° when the planet is nearly in front of its star [[1]](#karalidi "Karalidi & Stam (2012) · PDF 3, Eqs. 3–4 and text below · Phase angle and polarization sign."). The incoming ray travels opposite to the direction from planet to star. A single scattering therefore turns it through the supplementary angle $\theta=180^\circ-\alpha$ to reach us. Light that scatters several times has no single $\theta$.

### Can the ground hide a change of grain?

<a id="theory-21.4.1-p2"></a>
Yes. [Section 21.2](martian-dust-cycles.md#theory-21.2.2) split the brightness of a Martian scene into light from the dust and light from the ground. Do the same here, for one small patch of a cloudy world. A telescope sees the whole lit portion facing us. To predict that signal we would have to combine patches with different illumination and viewing angles. The *reflectance factor* $R$ is its brightness relative to a perfectly white, matte surface under the same light.

<a id="theory-21.4.1-p3"></a>
Choose the patch midway between the point that faces the star and the point that faces us. From there, the directions to the star and to us both make an angle $\alpha/2$ with the vertical, with cosine $\mu=\cos(\alpha/2)$. The patch moves as the phase changes, and the starlight in a transit crosses the edge instead. To compare these views, we assume the same ground and cloud at every patch and all around the edge.

<a id="theory-21.4.1-p15"></a>
Now follow the light down and back at one wavelength, where the cloud has vertical optical depth $\tau$. The direct beam keeps a fraction $T=e^{-\tau/\mu}$ on each crossing, with $e$ the base of natural logarithms. The grains absorb nothing. Their [phase function](../optics/phase-functions.md#theory-8.4.1-p10) $P(\theta)$ says how strongly they scatter toward us, with a mean of 1 over all directions. A share $f$ of the once-scattered light carries on toward the ground. The ground reflects a fraction $A$, its albedo, equally bright in every direction. Its light crosses the cloud twice, once down and once up, which gives the square below. We approximate each crossing by the direct beam plus light scattered once onward. That suits a thin cloud, not one as thick as that of Venus. Then $R=R_\text{cloud}+R_\text{ground}$, with

<a id="theory-21.4.1-eq1"></a>
[Equation 21.4.1.1](#theory-21.4.1-eq1)

$$
\begin{aligned}
R_\text{cloud}&=\frac{P(\theta)}{8\mu}\left(1-T^2\right),\\
R_\text{ground}&=A\left[T+f(1-T)\right]^2.
\end{aligned}
$$

<a id="theory-21.4.1-p4"></a>
The cloud adds light of its own and dims the ground. Grain size changes $P$ and $f$ directly. If the optical depth is fixed at one wavelength, $T$ stays the same there. At other wavelengths grain size also sets the optical depth, and $T$ changes with it. At any one wavelength, a different ground albedo can hide a change in the cloud, provided the required $A$ lies in the allowed range. **Cloud height appears nowhere.** In this flat patch model there is no gas above the cloud. Moving it from 20 km to 40 km at fixed optical depth and grain properties leaves the reflected light unchanged.

### Ask how the light vibrates

<a id="theory-21.4.1-p5"></a>
Turn a polarizing filter in the reflected beam and compare two readings. One passes light vibrating perpendicular to the plane that contains star, planet and observer. The other passes light vibrating in that plane. Their difference divided by their sum is the *signed polarization* $q$, positive when the perpendicular reading is larger and negative when the parallel one is. Light scattered once by the grains has polarization $p(\theta)$, set by the [two amplitudes of a sphere](../optics/phase-functions.md#theory-8.4.4) [[2]](#bh "Bohren & Huffman (1983) · pp. 112–113, Eqs. 4.74–4.78 · Perpendicular and parallel amplitudes and signed polarization."). We treat ground light as unpolarized, so it adds equally to both readings.

<a id="theory-21.4.1-eq2"></a>
[Equation 21.4.1.2](#theory-21.4.1-eq2)

$$
q=p(\theta)\,\frac{R_\text{cloud}}{R_\text{cloud}+R_\text{ground}}.
$$

<a id="theory-21.4.1-p6"></a>
Try two clouds seen at a phase angle of 90° and a wavelength of 0.85 µm. Both have an optical depth of 0.1 at that wavelength, so $T$ is the same for both. One has grains with a median radius of 1 µm and the other 0.25 µm. Here and in the test below, the grains are spheres of refractive index 1.44 whose radii follow a lognormal distribution by number with a geometric standard deviation of 1.3. We chose the second ground so that the brightness matches.

| Median radius (µm) | Ground albedo $A$ | Reflectance $R$ | Grain polarization $p$ | Observed $q$ |
| ---: | ---: | ---: | ---: | ---: |
| 1.00 | 0.0500 | 0.0575 | −16% | −2.6% |
| 0.25 | 0.0489 | 0.0575 | +20% | +3.5% |

<a id="theory-21.4.1-p13"></a>
A change of about 2% in the ground’s albedo hides a fourfold change in radius. Polarization exposes it with opposite signs. Yet only about a sixth of the light comes from the cloud, and the signal shrinks in proportion. Brighter ground would shrink it further. Brightness at a second wavelength could also break this match, because we adjusted the ground for one wavelength only.

<details class="theory-proof">
<summary>Show full derivation · Equations 21.4.1.3 to 21.4.1.4 · Add the light from each depth</summary>

<a id="theory-21.4.1-p7"></a>
Let $E$ be the starlight falling on a surface that faces the star, in W m⁻² per unit wavelength, and $t$ the optical depth measured down from the cloud top. Light reaching depth $t$ and returning keeps a fraction $e^{-2t/\mu}$. A thin layer $dt$ scatters a fraction $dt/\mu$ of what crosses it along the slant, spread over $4\pi$ steradians with weight $P$. Here $\pi$ is the circle constant. Add the layers to find the radiance $I_\text{cloud}$.

<a id="theory-21.4.1-eq3" tabindex="-1"></a>
[Equation 21.4.1.3](#theory-21.4.1-eq3) · Light scattered once in the cloud

$$
\begin{aligned}
I_\text{cloud}&=\frac{E\,P(\theta)}{4\pi}\int_0^{\tau}e^{-2t/\mu}\,\frac{dt}{\mu}\\
&=\frac{E\,P(\theta)}{8\pi}\left(1-e^{-2\tau/\mu}\right).
\end{aligned}
$$

<a id="theory-21.4.1-p8"></a>
A white, matte surface would return a radiance $\mu E/\pi$. Divide by it to get $R_\text{cloud}$. For the ground, a fraction $T$ of the beam arrives directly. We find $f$ by integrating $P/(4\pi)$ over all downward directions for that incoming beam. We let $f(1-T)$ arrive after one scattering and ignore any further loss of that light on its way down. We use the same factor on the way out, because the two paths make equal angles with the vertical. The square follows, multiplied by $A$. Set $\tau=0$ and only $A$ remains. The ground term is therefore an approximation, while the cloud term is exact for light scattered once.

<a id="theory-21.4.1-p9"></a>
Let $J$ be the perpendicular radiance minus the parallel one. Particula’s scattering matrix subtracts in the other order, so its sign is opposite. The cloud supplies $J=pI_\text{cloud}$ and the ground none.

<a id="theory-21.4.1-eq4" tabindex="-1"></a>
[Equation 21.4.1.4](#theory-21.4.1-eq4) · Unpolarized light dilutes the signal

$$
q=\frac{J}{I_\text{cloud}+I_\text{ground}}
=\frac{p\,I_\text{cloud}}{I_\text{cloud}+I_\text{ground}}.
$$

<a id="theory-21.4.1-p10"></a>
Divide every radiance by $\mu E/\pi$ to recover [Equation 21.4.1.2](#theory-21.4.1-eq2). The ground term allows one scattering on each crossing. We omitted repeated scattering within a crossing, multiple scattering in the light reflected by the cloud, light that bounces repeatedly between ground and cloud, and any polarization that ground light picks up while crossing the cloud. The formulas therefore suit thin clouds. A simpler model keeps only the direct beam, so its ground term is $AT^2$. For the 1 µm row above it gives $R=0.0471$ and $q=-3.2\%$ instead of 0.0575 and −2.6%. Every reflectance and polarization in our tables and figures uses the fuller ground term of [Equation 21.4.1.1](#theory-21.4.1-eq1).

</details>

### Venus gave more than size

<a id="theory-21.4.1-p11"></a>
On Venus, many phase angles and colors did the work. Hansen and Hovenier pooled eight published sets of measurements and fitted one uniform cloud of spheres. They found an effective radius of 1.05 ± 0.1 µm [[3]](#hansen "Hansen & Hovenier (1974) · pp. 197–198 · Pooled observations, uniform cloud model, effective radius and its definition."). This is a mean weighted by each grain’s cross-sectional area. It can differ from the number median. For the lognormal distribution we use here, it is 19% larger.

<a id="theory-21.4.1-p12"></a>
They also inferred how deep we see. The authors attributed part of the ultraviolet polarization to gas mixed with the droplets. Assuming a uniform mixture let them convert the gas contribution into a pressure at optical depth one [[4]](#bailey "Bailey et al. (2026) · Preprint PDF 5 · Gas scattering at 365 nm in the 1974 interpretation."). They put that level near a pressure of 50 mbar and judged the error to be 25 mbar at most. The authors add the decisive condition themselves. Droplet size, shape and refractive index do not depend on assuming a uniform atmosphere, but the pressure does [[3]](#hansen "Hansen & Hovenier (1974) · p. 199 · Pressure near 50 mbar at optical depth one, and its dependence on the homogeneous model."). **So reflected light can sense a level if gas marks it. The answer is a pressure on a stated model, not a height in kilometers or a sharp edge.**

<a id="theory-21.4.1-p14"></a>
Two things made Venus easier than a distant world. It is bright, and its cloud is so thick that the ground does not matter. For a thin cloud over unknown ground, what can the shadow add?

<a id="theory-21.4.2"></a>
## 21.4.2 Limb paths and exoplanet spectra

<a id="theory-21.4.2-p1"></a>
When a planet crosses its star, the star dims. The *transit depth* is the fraction of light lost. When the entire shadow falls on an evenly bright stellar disk, the depth is the fraction of that disk blocked. We need the star’s radius to turn the area ratio into a distance. The solid body blocks everything behind it. Around it, at the planet’s edge or *limb*, starlight filters through a ring of air and cloud.

### Add up the shadow

<a id="theory-21.4.2-p2"></a>
Label each straight ray by $b$, its closest distance to the planet’s center. A ray outside the opaque ground, of radius $r_0$, loses a fraction $1-e^{-\tau_\text{slant}(b)}$, where $\tau_\text{slant}$ is the optical depth along its whole path. Add the rings of area $2\pi b\,db$ [[5]](#brown "Brown (2001) · PDF 15–16, Eqs. 10–11 · Optical depth along a tangent ray and the area it obstructs."). The *transit radius* $r_\text{transit}$ is that of an opaque disk with the same shadow. With stellar radius $r_\text{star}$, the transit depth $\delta$ is

<a id="theory-21.4.2-eq1"></a>
[Equation 21.4.2.1](#theory-21.4.2-eq1)

$$
\begin{aligned}
\delta&=\left(\frac{r_\text{transit}}{r_\text{star}}\right)^2,\\
r_\text{transit}^2&=r_0^2+2\int_{r_0}^{\infty}\left[1-e^{-\tau_\text{slant}(b)}\right]b\,db.
\end{aligned}
$$

<a id="theory-21.4.2-p3"></a>
The integral forgets which ray lost what. Let $z$ be the height of the cloud top, and $F$ the light lost in the ring between ground and top, averaged over its area. Write the result as an *equivalent height* $h=r_\text{transit}-r_0$. Every combination of $z$ and $F$ that satisfies

<a id="theory-21.4.2-eq2"></a>
[Equation 21.4.2.2](#theory-21.4.2-eq2)

$$
F\,z\,(2r_0+z)=h\,(2r_0+h)
$$

<a id="theory-21.4.2-p4"></a>
gives the same transit depth. Hold the ground at 6371 km, the size of Earth, and ask for an equivalent height of 10 km.

```python
from math import sqrt

ground_radius = 6371.0  # km
for top_height in (10.0, 20.0, 40.0):
    ring_area_over_pi = top_height * (2 * ground_radius + top_height)
    loss_fraction = 10 * (2 * ground_radius + 10) / ring_area_over_pi
    transit_radius = sqrt(ground_radius**2 + loss_fraction * ring_area_over_pi)
    print(top_height, round(loss_fraction, 4), transit_radius - ground_radius)
```

<a id="theory-21.4.2-p5"></a>
It prints the top height in km, the mean loss and the equivalent height in km.

```text
10.0 1.0 10.0
20.0 0.4996 10.0
40.0 0.2494 10.0
```

<a id="theory-21.4.2-p6"></a>
The first two rows are the two rings on the map. **The three tops differ by up to 30 km, yet at one wavelength a perfect measurement cannot tell them apart.** Individual rays need not lose equal shares. Only the average counts. If the ground radius is unknown as well, the opening picture adds another escape, a smaller body under a higher opaque cloud.

<details class="theory-proof">
<summary>Show full derivation · Equations 21.4.2.3 to 21.4.2.4 · From the ring to a path through cloud</summary>

<a id="theory-21.4.2-p7"></a>
The ring between ground and top has area $\pi[(r_0+z)^2-r_0^2]=\pi z(2r_0+z)$, and by the definition of $F$ it blocks a fraction $F$ of that area. Rays above the cloud top lose nothing in this model, so the integral in [Equation 21.4.2.1](#theory-21.4.2-eq1) can stop at $r_0+z$. Divide the blocked area by $\pi$ to obtain

<a id="theory-21.4.2-eq3" tabindex="-1"></a>
[Equation 21.4.2.3](#theory-21.4.2-eq3) · Mean loss as an area average

$$
2\int_{r_0}^{r_0+z}\left[1-e^{-\tau_\text{slant}(b)}\right]b\,db
=F\,z\,(2r_0+z).
$$

<a id="theory-21.4.2-p17"></a>
Set this equal to $r_\text{transit}^2-r_0^2=h(2r_0+h)$ to recover [Equation 21.4.2.2](#theory-21.4.2-eq2). For 20 km, $F=(10\times12{,}752)/(20\times12{,}762)=0.4996$.

<a id="theory-21.4.2-p8"></a>
Now place a uniform cloud layer of thickness $\Delta$ in the ring, with clear air below it. Its top radius is $r_\text{top}=r_0+z$ and its base radius $r_\text{base}=r_\text{top}-\Delta$. A ray meets the top sphere at a distance $\sqrt{r_\text{top}^2-b^2}$ on either side of its closest point. If it dips below the base, subtract the clear stretch inside. Let $L(b)$ be the path length in cloud.

<a id="theory-21.4.2-eq4" tabindex="-1"></a>
[Equation 21.4.2.4](#theory-21.4.2-eq4) · Path through a spherical layer

$$
\begin{aligned}
L(b)&=2\sqrt{r_\text{top}^2-b^2}&&(r_\text{base}\le b<r_\text{top}),\\
L(b)&=2\sqrt{r_\text{top}^2-b^2}\\
&\quad-2\sqrt{r_\text{base}^2-b^2}&&(r_0\le b<r_\text{base}),\\
\tau_\text{slant}(b)&=\tau\,\frac{L(b)}{\Delta}.
\end{aligned}
$$

<a id="theory-21.4.2-p9"></a>
The path is longest for the ray that grazes the base. For a layer from 20 to 30 km it is $2\sqrt{6401^2-6391^2}=715$ km, about 72 times the layer’s thickness. We ignore bending of the rays and starlight scattered forward into the telescope.

</details>

### Thin from above, opaque from the side

<a id="theory-21.4.2-p10"></a>
Path length explains why haze matters so much here. Now lift the cloud off the ground. Take a layer from 20 to 30 km with clear air below it and a vertical optical depth of 0.05 at a wavelength of 0.55 µm. From above it removes about 5% of a vertical beam. A ray grazing its base travels 715 km through haze, so its optical depth is 3.6 and it loses 97%. Rays that pass well below the base cross the layer twice, more steeply, and lose less.

<a id="theory-21.4.2-p49"></a>
[Equation 21.4.2.2](#theory-21.4.2-eq2) still holds, because $F$ averages the loss over the whole ring from ground to top, including the rays that pass beneath the layer. Here $F$ is 81%, and the shadow has an equivalent height of 24.4 km. That is neither the top at 30 km nor the base at 20 km. **A transit radius is an average over the limb, not the height of the cloud.**

<a id="theory-21.4.2-p37"></a>
We have now met three levels that are easily confused. The *cloud top* $z$ is a distance above the ground. The *equivalent height* $h$ says where the edge of an opaque disk would cast the same shadow, and it can change with wavelength. A *pressure level*, like the 50 mbar on Venus, says how much gas lies above. Turning a pressure into a height takes the makeup of the gas, its temperature, the planet’s gravity and a radius at which we know the pressure.

### Two spectra, two clouds

<a id="theory-21.4.2-p11"></a>
Could several wavelengths, in both kinds of light, succeed where one shadow fails? Build a world in which we know everything. The layer above is the truth, with grains of 1 µm median radius over ground of albedo 0.05. Write $\tau_{0.55}$ for the vertical optical depth at 0.55 µm, our measure of the haze amount. The depth at every other wavelength follows from it and the grain size. The rival’s top is at 40 km and its $\tau_{0.55}$ is 0.0309 instead of 0.05. Its layer is just as thick, 10 km, so each kilometer holds 38% less haze. Its grains and ground are the same.

<a id="theory-21.4.2-p50"></a>
Compare the two clouds at four wavelengths from 0.45 to 0.85 µm. The two spectra are the reflectance at a phase angle of 60° and the equivalent height from the transit, labeled height below. At the same four wavelengths we also measure signed polarization $q$ at 90°. We fit this ratio without separately fitting the brightness at 90°. At each wavelength assume standard errors of 0.002 in reflectance, 1 km in equivalent height and 0.5 percentage points in polarization.

| Band (µm) | 0.45 | 0.55 | 0.65 | 0.85 |
| --- | ---: | ---: | ---: | ---: |
| Reflectance, truth | 0.05048 | 0.05067 | 0.05091 | 0.05139 |
| Reflectance, rival | 0.05031 | 0.05043 | 0.05058 | 0.05088 |
| Height (km), truth | 24.22 | 24.38 | 24.33 | 24.63 |
| Height (km), rival | 24.32 | 24.57 | 24.50 | 24.99 |
| $q$ (%), truth | −0.42 | −0.71 | −1.03 | −1.53 |
| $q$ (%), rival | −0.27 | −0.46 | −0.67 | −1.00 |

<a id="theory-21.4.2-p12"></a>
The polarization rows divide by the reflectance at 90°, not by the 60° values at the top. For the truth at 0.85 µm that reflectance is 0.0541. The [earlier example](#theory-21.4.1-p6) had the same grains, ground, wavelength and phase angle, but an optical depth of 0.1 instead of 0.052. The thinner haze, not the height of the cloud, shrinks $q$ from −2.6% there to −1.5% here.

<a id="theory-21.4.2-p51"></a>
Why do the first two measurements agree so well? The higher layer intercepts more rays. A ray passing 35 km above the ground now meets haze where it used to see clear sky. But each kilometer traveled through the rival’s haze removes less light. The two changes nearly cancel at every wavelength. The reflectances agree as closely, within a third of the assumed error. Polarization separates the two clouds a little better, by about one error bar at 0.85 µm. Its negative sign means that slightly more light vibrates in the plane of star, planet and observer than across it.

<a id="theory-21.4.2-p39"></a>
We chose these errors for teaching. They do not forecast what a telescope can do. By [Equation 21.4.2.1](#theory-21.4.2-eq1), adding 1 km to this world’s transit radius of 6,395 km would hide only another 0.026 parts per million of an evenly bright star 700,000 km in radius. How sure should even such good data make us?

### Weigh every pair

<a id="theory-21.4.2-p13"></a>
Let the cloud top be 20, 30 or 40 km and the median radius 0.25, 0.50 or 1 µm. That makes nine pairs. Every layer is 10 km thick. Give each pair the same probability before looking at the data. This starting judgment is the [prior](../climate/inverse-problems.md#theory-9.7.2-p1), and an answer inherits it wherever the data are silent. The haze amount and the ground are unknown too. We allow $\tau_{0.55}$ from 0.003 to 0.3, with the same weight for each tenfold range. Ground albedos from 0 to 0.5 get equal weight per equal interval, and one albedo must serve all four wavelengths.

<a id="theory-21.4.2-p52"></a>
Each choice of haze and ground earns a *likelihood*, which is larger the closer its predictions fall to the data, counted in error bars. For each pair we add up the likelihoods with their prior weights. The score for 40 km and 1 µm therefore covers every haze amount and albedo we allow, not just the rival cloud in the table. A pair that fits over a wide range of haze can outscore one that fits only at a single value. Divide each sum by the total of all nine to get probabilities, given the data, the model and the prior.

<a id="theory-21.4.2-fig1"></a>
<img src="../../images/retrieving-layers-on-distant-worlds/posterior.svg" width="400" alt="Four grids show probability for cloud tops of 20, 30 and 40 km against median grain radii of 0.25, 0.50 and 1.00 µm. A solid outline marks the true pair, 30 km and 1 µm, and a dashed outline the rival at 40 km and 1 µm. With reflected light alone, every pair holds 10 to 12%. With transit alone, the true pair holds 57.4%, the rival 34.9% and 30 km with 0.50 µm 7.6%. With both spectra these become 57.8%, 34.7% and 7.3%. Adding polarization gives 82.2%, 17.5% and 0.24%. No pair at 20 km reaches 0.01% once the transit is included.">

**Figure 21.4.2.1. Grain size settles before height.** Probability of each pair in a synthetic world whose true cloud top is 30 km and true median radius 1 µm. Each grid adds to 100% before rounding. We calculate row and column totals before rounding the cells. Reflected light is seen at a phase angle of 60° and polarization at 90°. The data are exact model values without random noise, and the probabilities use the errors stated above the table. These grids show what the measurements could separate among nine choices. They are not observations of a planet.

<a id="theory-21.4.2-p14"></a>
Read the grids in order. Add along a row to get the probability of a height with any grain size. Reflected light alone leaves the three heights exactly where the prior put them, at one third each, because nothing in that model depends on height. The transit all but rules out 20 km. With the ground radius known, a cloud cannot cast a shadow that reaches above its own top, and the equivalent height is about 24 km.

<a id="theory-21.4.2-p53"></a>
The transit also favors large grains. From 0.45 to 0.85 µm the extinction of the 1 µm grains changes by only about 5%, so the shadow hardly changes with wavelength. The extinction of the 0.25 µm grains falls by more than half, which would shrink the shadow at long wavelengths.

<a id="theory-21.4.2-p54"></a>
Yet the transit splits most of the probability between two heights. Adding reflected light barely helps. The true pair rises from 57.4% to 57.8%, and the 30 km row holds 65%. Polarization takes the pair to 82.2% and its row to 82.5%, because smaller grains add little there. The 40 km row holds 17.5%, nearly all of it with 1 µm grains. That much chance of the wrong height remains.

<a id="theory-21.4.2-p15"></a>
How did polarization move the height if it cannot sense height? For a given grain size, polarization tells us what share of the light comes from the cloud. Brightness helps separate the ground and cloud contributions. Together they limit the haze amount. The shadow then turns that amount into a height. Take the transit away, keep reflected light and polarization, and the heights fall back to one third each while 1 µm grains still hold 92%. **Only the shadow carries height in this model. The other measurements help through the properties we assume the two regions share, here both grain size and haze amount.**

<details class="theory-proof">
<summary>Show full calculation · Equations 21.4.2.5 to 21.4.2.6 · Score the nine pairs</summary>

<a id="theory-21.4.2-p20"></a>
**Grains.** Take the nonabsorbing spheres [described earlier](#theory-21.4.1-p6), with an index of 1.44 in every color and a geometric standard deviation of 1.3. The effective radius is 1.19 times the median. Use Particula’s Mie functions for each sphere [[2]](#bh "Bohren & Huffman (1983) · pp. 101–103, Eqs. 4.56–4.57 and 4.61–4.62, and pp. 112–113 · Sphere coefficients, extinction, scattering and amplitudes."). Add scattered intensities over 1,281 equally spaced log radii, with Gaussian weights out to four standard deviations on each side, before taking ratios. This gives $P$, $p$, $f$ and the mean extinction cross section in each color, with every grain counted equally.

<a id="theory-21.4.2-p19"></a>
**Predictions.** The colors are 0.45, 0.55, 0.65 and 0.85 µm. To get $\tau$ in each one, multiply $\tau_{0.55}$ by the mean extinction cross section in that color over the mean at 0.55 µm. Use this $\tau$ in [Equation 21.4.1.1](#theory-21.4.1-eq1) for reflectance at a phase angle of 60°. Evaluate the same equation again at 90°, with $\mu$, $P$ and $f$ for that angle, and use both of its terms in [Equation 21.4.1.2](#theory-21.4.1-eq2) for $q$. At 0.85 µm the true world has $\tau=0.0516$, and it has $R=0.05414$ and $q=-1.53\%$ at 90°. Use $\tau$ in [Equation 21.4.2.4](#theory-21.4.2-eq4) and [Equation 21.4.2.1](#theory-21.4.2-eq1) for the equivalent height.

<a id="theory-21.4.2-p16"></a>
**Misfit.** Generate the observations at the true parameters and keep full precision throughout the fit. The table rounds the values for display. Let $D$ be the set of measured values $y_i$, $m_i$ the values the model predicts and $\sigma_i$ their standard errors, with $i$ counting colors and kinds of light. The errors are 0.002 in reflectance, 1 km in equivalent height and 0.005 in $q$. For independent Gaussian errors, the misfit is

<a id="theory-21.4.2-eq5" tabindex="-1"></a>
[Equation 21.4.2.5](#theory-21.4.2-eq5) · Misfit in units of the error

$$
\chi^2=\sum_i\left(\frac{y_i-m_i}{\sigma_i}\right)^2.
$$

<a id="theory-21.4.2-p43"></a>
At exactly $\tau_{0.55}=0.0309$ and $A=0.05$, the rival’s $\chi^2$ is 0.11 for reflected light, 0.20 for the transit and 1.99 for polarization. We chose those values as an illustration. They are not the best fit for its height and size, and the probability of the pair does not rest on them alone.

<a id="theory-21.4.2-p18"></a>
**Weights.** Let $a$ be the median radius. Add the likelihood $e^{-\chi^2/2}$ over all haze amounts $\tau_{0.55}$ and albedos $A$, with prior weights $w$.

<a id="theory-21.4.2-eq6" tabindex="-1"></a>
[Equation 21.4.2.6](#theory-21.4.2-eq6) · Probability of one pair

$$
\Pr(z,a\mid D)\propto
w_{z}\,w_{a}\sum_{\tau_{0.55},A}w_\tau\,w_A\,e^{-\chi^2/2}.
$$

<a id="theory-21.4.2-p44"></a>
Divide by the total over nine pairs. The haze amount takes 161 values from 0.003 to 0.3 with equal weight per step in $\ln\tau_{0.55}$. Albedo takes 801 values from 0 to 0.5 with equal weight. End points count half. Halving both step sizes leaves the 58% and the 82% unchanged. That checks the sums over haze and albedo. Adding new heights or grain sizes would change the competition itself. A much coarser set of albedos would not do, because at a given haze amount the brightness errors pin $A$ to about 0.001.

<a id="theory-21.4.2-p45"></a>
**Changed cases.** Keep the grid and the errors above unless the case names a change. For an uncertain ground radius, average the likelihood over one unknown offset shared by all four equivalent heights, using a Gaussian prior with a standard deviation of 5 km. This is an integral, not a random draw. The paths through the cloud are still calculated for a ground at 6371 km. For bright ground, make all the data with $A=0.30$. For unequal haze, make the reflectance and polarization with $\tau_{0.55}=0.0309$ and the transit with 0.05, both at 30 km and 1 µm over ground of albedo 0.05. For the reversed truth, make all the data with a top at 40 km, $\tau_{0.55}=0.0309$, 1 µm grains and $A=0.05$. Fit these last three worlds with the unchanged model, which has one cloud.

<a id="theory-21.4.2-p46"></a>
**Noise.** Start one NumPy generator with `default_rng(214)`. For each of 400 copies in turn, draw four standard normal numbers for reflectance, then four for equivalent height, then four for polarization, each set in order of increasing wavelength. Multiply by the errors and add to the exact values. Score the same copies with and without polarization, and rank the pairs by the probability in [Equation 21.4.2.6](#theory-21.4.2-eq6).

<a id="theory-21.4.2-p55"></a>
**Best fits.** To rank the pairs by their single best fit to the two spectra, use the same copies and the same 161 haze amounts. At each haze amount, let the albedo vary continuously from 0 to 0.5 and keep the value that gives the smallest $\chi^2$. Then keep the smallest $\chi^2$ over haze for each pair. The true pair comes first in 222 copies. Restrict the albedo to the 801 grid values instead, and the count is 219. For the intermediate check, integrate the likelihood over albedo with the uniform prior and keep the largest such integral over the 161 haze amounts.

</details>

### Was it really polarization?

<a id="theory-21.4.2-p21"></a>
We gave polarization an advantage. It came from a second phase angle, 90° instead of 60°, and any new view might help. So replace it with plain brightness at 90°, with the same error of 0.002 as before. The true pair reaches only 63%. **At the assumed errors, extra brightness gains about 5 percentage points and polarization gains about 24.** The 19-point difference is not a fixed credit to polarization, because the two measurements differ in kind and in assumed error. The clearest contrast is in grain size. Before either is added, 0.50 µm grains hold 7.5%, summed over the three heights. The extra brightness leaves them 6.8%. Polarization leaves them 0.25%.

### Change what we assumed

<a id="theory-21.4.2-p22"></a>
Before reading the next table, guess which change does most damage. The percentages are for the true pair, 30 km and 1 µm. The first row repeats the figure.

| Change one assumption | True pair, both spectra | With polarization |
| --- | ---: | ---: |
| None | 58% | 82% |
| Prior three times higher for 40 km | 34% | 61% |
| Prior equal per step in $\tau_{0.55}$, not in $\ln\tau_{0.55}$ | 67% | 88% |
| Ground radius uncertain by 5 km, one shift for all wavelengths | 29% | 51% |
| All errors doubled | 42% | 56% |
| All errors halved | 64% | 99% |
| Grains made with index 1.40, fitted with 1.44 | 56% | 71% |

<a id="theory-21.4.2-p23"></a>
**Of the changes in this table, losing the ground radius hurts most.** With a known stellar radius we infer a distance from the planet’s center, and a height means nothing until we say where the ground is. Ruling out the 20 km top depended on that knowledge. With 5 km of uncertainty, the two spectra give tops of 20, 30 and 40 km probabilities of 38%, 45% and 17%. Polarization changes them to 18%, 51% and 31%. It still finds the size at better than 99%, yet all three heights stay in play.

<a id="theory-21.4.2-p56"></a>
The prior matters too. If we had thought 40 km three times as likely as each of the other tops, the two spectra would have put 62% on the wrong height.

<a id="theory-21.4.2-p40"></a>
Now leave the fit alone and change the planet. Brighten the ground from an albedo of 0.05 to 0.30. Ground light dilutes the signal, and at 0.85 µm $q$ shrinks from −1.5% to −0.28%, below its error of 0.5 percentage points. The two spectra give the true pair 58%, and polarization now lifts it only to 59%.

### When polarization favors the wrong height

<a id="theory-21.4.2-p41"></a>
Restore the dark ground and thin the haze on the lit side only, from an optical depth of 0.05 to 0.0309 at 0.55 µm. The edge keeps its original cloud, and both tops stay at 30 km. The fit still assumes one cloud everywhere.

| Data in the fit | True pair at the edge, 30 km and 1 µm | Rival, 40 km and 1 µm |
| --- | ---: | ---: |
| Both spectra | 57% | 35% |
| With polarization | 37% | 63% |

<a id="theory-21.4.2-p47"></a>
Polarization now favors the wrong height. It correctly reports less haze on the lit side. The model applies that amount to the edge, where a higher cloud now fits the shadow better.

<a id="theory-21.4.2-p57"></a>
The mismatch leaves almost no trace. Measure each miss in units of its assumed error, square it, and add all twelve. A single miss of one full error bar would contribute 1, yet the best fit totals only 0.19. The data here are exact, so this tells us that the mismatch is small beside the errors we assumed. It does not tell us how often a check on noisy data would catch it.

<a id="theory-21.4.2-p58"></a>
If the two regions may differ, decide what they still share. Suppose they share a grain size but not a haze amount. At each grain size, average the two likelihoods separately over the haze amounts on each side, including the ground albedo in the reflected light calculation. Multiply the results and normalize over edge height and grain size. Reflected light can still help choose the grains at the edge. Give each region a fully independent cloud, and reflected light and polarization say nothing about the edge. Its true pair returns to the 57.4% of the transit alone, even with the ground radius known. **Bright ground weakens the signal. Assuming the same haze in two different regions can make the wrong height look more likely.**

### Test our own test

<a id="theory-21.4.2-p24"></a>
We chose the original world deliberately. After exploratory trials, we kept a case with a visible rival, over ground dark enough for polarization to show. We did not archive those trials, so read the 82% as an example and not as a typical result. One check can be repeated. Make each of the nine pairs the truth in turn, at the same haze amount and albedo. With all three measurements and no added noise, our pair receives the least probability of the nine true pairs. The others reach 91% or more.

<a id="theory-21.4.2-p59"></a>
That check gives every world the same haze. What if our thinner rival were the real cloud? Make the data with its top at 40 km and its own optical depth of 0.0309, keeping the grains and ground. The two spectra then favor the wrong pair, with 55% for 30 km and 1 µm against 34% for the truth. Polarization reverses the order, but gives the truth only 66% against 34%.

### More probability, fewer first-place finishes

<a id="theory-21.4.2-p48"></a>
Real data also carry random noise. Return to the original world and score 400 noisy copies, with and without polarization.

| Over the same 400 noisy copies | Both spectra | With polarization |
| --- | ---: | ---: |
| Average probability of the true pair | 53% | 69% |
| Copies in which the true pair comes first | 348 (87%) | 318 (79.5%) |

<a id="theory-21.4.2-p60"></a>
Polarization raises the average yet lowers the count. The average says how much probability the truth receives. The count says only how often it leads, whether by a little or a lot. Without polarization, much of that lead comes from adding over haze amounts, because a wider range of haze fits at 30 km than at 40 km.

<a id="theory-21.4.2-p62"></a>
Rank the same copies by each pair’s single best fit to the two spectra. The true pair leads in 222 copies. Averaging over ground brightness alone raises that to just 225. Averaging over haze amount as well brings it to 348. Polarization narrows the range of haze amounts that fit, reducing that advantage.

<a id="theory-21.4.2-p25"></a>
The same equations made the data and fitted them, so the test cannot reveal missing physics. Its reflected light comes from one patch, while a telescope would add up the whole lit face. Real spectra also contain gas. On Venus gas marked a level, and in a transit its absorption can show how much air lies above the cloud. What happens when real data arrive and no probe can check them?

### GJ 1214 b: high cloud, unknown grains

<a id="theory-21.4.2-p26"></a>
GJ 1214 b is a planet larger than Earth and smaller than Neptune. Its first transit spectrum, in 2010, was nearly flat. Clear air rich in hydrogen would have been so deep that its gases left visible marks. Two explanations survived. The air could be heavy, like steam, and hug the planet. Or it could be hydrogen with cloud or haze higher than the 200 mbar level [[6]](#bean "Bean et al. (2010) · PDF 3 and 8 · Clear hydrogen atmosphere rejected, with steam or high cloud both consistent.").

<a id="theory-21.4.2-p27"></a>
In 2014, much more precise Hubble data were still flat. They ruled out clear air made mostly of water, methane, carbon monoxide or carbon dioxide, so none of those clear models explained the spectrum. For an opaque gray cloud, the fit put the top at a pressure below 0.01 mbar if the gas has the mean molecular mass of a solar mixture, or below 0.1 mbar if water dominates, both at 3σ [[7]](#kreidberg "Kreidberg et al. (2014) · PDF 3 and Figs. 2–3, PDF 8–9 · Clear compositions rejected and cloud-top pressure limits for two mean molecular masses."). Low pressure means high up. The limit moves tenfold with the assumed gas. A gray cloud blocks every color equally, so this fit contains no grain size to report.

<a id="theory-21.4.2-p28"></a>
The James Webb Space Telescope added two views. Heat from the planet, followed around its orbit, implied that it reflects about half of the starlight, 0.51 ± 0.06, although the choice of data reduction could double that uncertainty [[8]](#kempton "Kempton et al. (2023) · PDF 4, 15 and 16 · Bond albedo inferred from measured thermal emission."). That points to bright aerosol, but it comes from an energy budget, not from a measurement of reflected light. Then infrared transits gave hints of carbon dioxide and methane, at 2.4σ and 2.0σ in the most flexible fit. The same fit left the cloud properties largely unconstrained [[9]](#schlawin "Schlawin et al. (2024) · PDF 7 for the two significances and PDF 15 for the cloud properties · Free retrieval with 29 parameters."). **Hubble ruled out the clear atmospheres tested. These observations still leave cloud height and grain size open.**

### WASP-17 b: the processing changes the answer

<a id="theory-21.4.2-p29"></a>
The hot giant WASP-17 b shows how far a wider range of colors can go. Grant and colleagues combined Hubble and Spitzer transits with Webb data from 5 to 12 µm, where they saw a feature near 8.6 µm that matches quartz. They fitted a slab of quartz spheres with its top pressure and grain size both free [[10]](#grant "Grant et al. (2023) · PDF 10–11 and Fig. 5 · Cloud slab model, quartz feature and joint fit."). The grain radius at the center of the assumed size distribution came out near 0.012 µm, with a 68% range from 0.0085 to 0.017 µm. The top came out near 8 microbar (0.008 mbar), with a 68% range from 0.5 to 112 microbar [[10]](#grant "Grant et al. (2023) · PDF 15, Table 3 · Priors, medians and 68% intervals, converted here from logarithms.").

<a id="theory-21.4.2-p30"></a>
So a transit spectrum can constrain both at once, *given a cloud of this kind*. The slope at short wavelengths and the strength of the quartz feature together set the size [[10]](#grant "Grant et al. (2023) · PDF 16, Fig. 7 · Size constrained by the optical slope and the mid-infrared feature."). How firm is it? The authors’ archive holds fits to parts of the data, and fits that use different software to turn raw Webb images into a spectrum. The table lists the width of each 68% range in powers of ten. A width of 1 means a factor of ten between its ends, and 2.4 a factor of about 250.

| Data in the fit | Grain size, width of 68% range (powers of ten) | Top pressure, width of 68% range (powers of ten) |
| --- | ---: | ---: |
| Hubble and Spitzer only | 2.5 | 6.4 |
| With Webb, ExoTiC-MIRI | 0.3 | 2.4 |
| With Webb, Eureka! | 1.9 | 6.7 |

<a id="theory-21.4.2-p31"></a>
Without Webb, both archived ranges are broad. With the first reduction of the Webb data both narrow. Measured in powers of ten, size keeps about 12% of its former width and pressure about 37%. But the last row uses the *same* Webb observation, processed another way, and the gain in pressure is gone along with about three quarters of the gain in size [[11]](#grantdata "Grant et al. (2023) data archive · POSEIDON.zip, results by data subset and reduction · Interval widths calculated here."). The two spectra agree beyond 8 µm. At shorter wavelengths they differ because the teams corrected the detector response differently. The authors judged the first reduction more reliable. The second still favors cloud but loses the preference for quartz over a generic aerosol [[10]](#grant "Grant et al. (2023) · PDF 5–6 and 10 · Detector corrections and model comparisons."). The stated errors still cannot include this choice, because each fit takes its spectrum as given.

<a id="theory-21.4.2-p32"></a>
Two more cautions concern the evidence itself. The published table allows sizes only from 0.001 to 0.1 µm, yet without Webb the archived 68% range alone reaches 1.2 µm and the archived five-standard-deviation limits run from 0.001 to 10 µm. These results cannot come from the printed range, and we could not verify the prior actually used [[11]](#grantdata "Grant et al. (2023) data archive · POSEIDON.zip · Upper limits on particle size above the printed prior range."). Later work added another Webb spectrum and again found small grains and low pressure [[12]](#louie "Louie et al. (2025) · Preprint PDF 31, Table 5 · Updated size and pressure from a fit that includes the earlier spectra."). It reused the earlier data and the same fitting code [[12]](#louie "Louie et al. (2025) · PDF 19 · Reuse of the spectra and retrieval method."), so it extends one line of evidence and does not independently confirm it.

<a id="theory-21.4.2-p42"></a>
Settle every one of those doubts, and the fit still gives a pressure at the top of an assumed slab. **The slab’s upper edge need not be opaque. It differs from the opaque deck used for GJ 1214 b and the level where optical depth reaches one on Venus. None of those pressures alone gives a height in kilometers.** To convert it we would need the gas makeup, temperature, gravity and reference radius [described earlier](#theory-21.4.2-p37).

### What should we measure next?

<a id="theory-21.4.2-p33"></a>
First check what you can do with the data in hand. With transit spectra alone, compare cloud models and data reductions, as for WASP-17 b. If you also have reflected light, fit the lit side and the edge separately to see whether the answer depends on one shared cloud. If the two clouds are independent, height at the edge still trades with haze there, even when the ground radius is known.

<a id="theory-21.4.2-p61"></a>
Then choose the next measurement by the doubt you most want to remove. Try one case, back in our teaching world with its solid ground and one shared cloud. A fit has settled the grain size, but the ground radius is uncertain by 5 km. Which row addresses the height?

| Measure next | It can test | It leaves open |
| --- | --- | --- |
| The same wavelengths again | Whether random noise hid a difference | Any pair that predicts the same spectrum |
| A wider range of wavelengths | Grain size and material, if a slope or feature appears | Height in kilometers, and materials nobody tried |
| Absorption by a gas of known abundance | How much air lies above the cloud | Grain size |
| Polarization at several phase angles | Grain size and refractive index | Height in kilometers without a way to locate the grains |
| The radius of solid ground below the cloud | The shadow’s equivalent height | Grain size and the trade between cloud top and haze amount |

<a id="theory-21.4.2-p38"></a>
Choose the ground radius. In our example with polarization, pinning it down raises the probability of the correct pair from 51% to 82%. That remedy needs a ground. On a planet wrapped in deep gas, such as WASP-17 b, the absorption row is the one to try, and it places the cloud at a pressure.

<a id="theory-21.4.2-p34"></a>
> Can a spectrum determine cloud height and grain size together? Sometimes it can narrow both, within a stated model. A transit adds up a shadow, so a higher cloud with less haze can stand in for a lower one with more. Reflected light adds an unknown ground. In our test polarization sharpened the grain size, but the height still leaned on the ground radius, the prior and one shared cloud. For WASP-17 b the fit gave a pressure, not a height in kilometers. **Report the pair together, with the assumptions that separate it, before quoting either number alone.**

### What survives a change of planet?

<a id="theory-21.4.2-p35"></a>
This chapter asked which aerosol physics carries over from Earth. The laws did. The shortcuts did not, and each section needed a different test to expose them. Weaker gravity gave dust no advantage over one scale height, so [suspension](suspension.md#theory-21.1.1-p3) turned on how strongly the air mixes. Dusty air and bright ground [looked alike from above](martian-dust-cycles.md#theory-21.2.2-p9), until we modeled the direct solar beam. Two histories [drew one haze profile](venus-clouds-and-titan-haze.md#theory-21.3.2-p17), until we imagined weighing the haze beside its light. Here two clouds nearly shared two spectra, and polarization favored one without proving it. Every one of these tests works only for the rivals we stated in advance. On Mars, Venus and Titan an instrument can go and look. For a distant world, a range with its assumptions attached may be the most honest result we have.

<a id="theory-21.4.2-p36"></a>
Some dust from space saves us the journey and comes to Earth. We can put a grain under a microscope. Does [holding the grain](../grains/cosmic-dust.md#theory-22.1) finally tell us its mass, and which grains never entered the catalog?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="karalidi"></a>
[1] T. Karalidi and D. M. Stam (2012). Modeled flux and polarization signals of horizontally inhomogeneous exoplanets applied to Earth-like planets. *Astronomy & Astrophysics* 546, A56. [doi:10.1051/0004-6361/201219297](https://doi.org/10.1051/0004-6361/201219297). [Preprint](https://arxiv.org/pdf/1210.3198#page=3), PDF 3, Eqs. 2–7.
[Return to phase angle](#theory-21.4.1-p1).

<a id="bh"></a>
[2] C. F. Bohren and D. R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pages refer to the 1998 paperback printing. §4.4, pp. 101–103, Eqs. 4.56–4.57 and 4.61–4.62, and pp. 112–113, Eqs. 4.74–4.78.
Return to [signed polarization](#theory-21.4.1-p5) or [the grain calculation](#theory-21.4.2-p20).

<a id="hansen"></a>
[3] J. E. Hansen and J. W. Hovenier (1974). Nature of the Venus clouds as derived from their polarization. *Symposium of the International Astronomical Union* 65, 197–200. [doi:10.1017/S0074180900025432](https://doi.org/10.1017/S0074180900025432), pp. 197–199.
Return to [the droplet size](#theory-21.4.1-p11) or [the pressure level](#theory-21.4.1-p12).

<a id="bailey"></a>
[4] J. Bailey, D. V. Cotton, K. Bott and I. Boiko (2026). One hundred years of Venus polarimetry: PICSARR observations of the phase curves. [Preprint](https://arxiv.org/pdf/2603.08151v1#page=5), PDF 5. We use their account of the 1974 model.
[Return to the gas contribution](#theory-21.4.1-p12).

<a id="brown"></a>
[5] T. M. Brown (2001). Transmission spectra as diagnostics of extrasolar giant planet atmospheres. *The Astrophysical Journal* 553, 1006–1026. [doi:10.1086/320950](https://doi.org/10.1086/320950). [Preprint](https://arxiv.org/abs/astro-ph/0101307), PDF 15–16, Eqs. 10–11. Equation 11 gives the ring alone, and the text treats the body beneath it as opaque.
[Return to the shadow](#theory-21.4.2-p2).

<a id="bean"></a>
[6] J. L. Bean, E. Miller-Ricci Kempton and D. Homeier (2010). A ground-based transmission spectrum of the super-Earth exoplanet GJ 1214b. *Nature* 468, 669–672. [doi:10.1038/nature09596](https://doi.org/10.1038/nature09596). [Preprint](https://arxiv.org/abs/1012.0331v1), PDF 3 and 8.
[Return to the first spectrum](#theory-21.4.2-p26).

<a id="kreidberg"></a>
[7] L. Kreidberg, J. L. Bean, J.-M. Désert, B. Benneke and others (2014). Clouds in the atmosphere of the super-Earth exoplanet GJ 1214b. *Nature* 505, 69–72. [doi:10.1038/nature12888](https://doi.org/10.1038/nature12888). [Preprint](https://arxiv.org/abs/1401.0022v1), PDF 3, 8 and 9, Figs. 2–3.
[Return to the cloud-top limits](#theory-21.4.2-p27).

<a id="kempton"></a>
[8] E. M.-R. Kempton, M. Zhang, J. L. Bean, M. E. Steinrueck and others (2023). A reflective, metal-rich atmosphere for GJ 1214b from its JWST phase curve. *Nature* 620, 67–71. [doi:10.1038/s41586-023-06159-5](https://doi.org/10.1038/s41586-023-06159-5). [Preprint](https://arxiv.org/abs/2305.06240v1), PDF 4, 15 and 16.
[Return to the energy budget](#theory-21.4.2-p28).

<a id="schlawin"></a>
[9] E. Schlawin, K. Ohno, T. J. Bell, M. M. Murphy and others (2024). Possible carbon dioxide above the thick aerosols of GJ 1214 b. *The Astrophysical Journal Letters* 974, L33. [doi:10.3847/2041-8213/ad7fef](https://doi.org/10.3847/2041-8213/ad7fef). [Preprint](https://arxiv.org/abs/2410.10183v1), PDF 7 and 15.
[Return to the infrared transits](#theory-21.4.2-p28).

<a id="grant"></a>
[10] D. Grant, N. K. Lewis, H. R. Wakeford, N. E. Batalha and others (2023). JWST-TST DREAMS: Quartz clouds in the atmosphere of WASP-17b. *The Astrophysical Journal Letters* 956, L32. [doi:10.3847/2041-8213/acfc3b](https://doi.org/10.3847/2041-8213/acfc3b). [Preprint](https://arxiv.org/abs/2310.08637v2), PDF 5–6, PDF 10–11, Fig. 5, PDF 15, Table 3, and PDF 16, Fig. 7.
Return to [the joint fit](#theory-21.4.2-p29), [what sets the size](#theory-21.4.2-p30) or [the detector correction](#theory-21.4.2-p31).

<a id="grantdata"></a>
[11] D. Grant and others (2023). Data archive for the quartz clouds of WASP-17b. [doi:10.5281/zenodo.8360121](https://doi.org/10.5281/zenodo.8360121), file `POSEIDON.zip`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). In table order, use the results for `model_SiO2_data_hst_spitzer` and the runs with suffixes `_miri_exotic` and `_miri_eureka`. We subtracted each lower logarithmic limit from its upper limit.
Return to [the two reductions](#theory-21.4.2-p31) or [the size range](#theory-21.4.2-p32).

<a id="louie"></a>
[12] D. R. Louie, E. Mullens, L. Alderson, A. Glidden and others (2025). JWST-TST DREAMS: A precise water abundance for hot Jupiter WASP-17b from the NIRISS SOSS transmission spectrum. *The Astronomical Journal* 169, 86. [doi:10.3847/1538-3881/ad9688](https://doi.org/10.3847/1538-3881/ad9688). [Preprint](https://arxiv.org/abs/2412.03675), PDF 19 and 31, Table 5.
[Return to the later fit](#theory-21.4.2-p32).
