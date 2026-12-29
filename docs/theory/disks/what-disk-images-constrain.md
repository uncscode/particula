---
theorySection: true
theorySymbols:
  I: local-specific-intensity@theory-23.4.1-p1
  ν: local-light-frequency@theory-23.4.1-p1
  B: local-planck-intensity@theory-23.4.1-p2
  T: local-dust-temperature@theory-23.4.1-p2
  h: local-planck-constant@theory-23.4.1-p2
  k: local-boltzmann-constant@theory-23.4.1-p2
  c: local-speed-of-light@theory-23.4.1-p2
  τ: local-optical-depth@theory-23.4.1-p3
  κ: local-absorption-opacity@theory-23.4.1-p3
  Σ: local-mass-per-disk-area@theory-23.4.1-p3
  β: local-opacity-exponent@theory-23.4.1-p3
  t: local-depth-coordinate@theory-23.4.1-p4
  ω: local-single-scattering-albedo@theory-23.4.1-p11
  μ: local-direction-cosine@theory-23.4.1-p21
  u: local-scaled-depth@theory-23.4.1-p23
  R: local-column-pressure-width-ratio@theory-23.4.2-p37
  q: local-root-of-absorbed-share@theory-23.4.1-p11
  y: local-two-ray-brightness-variable@theory-23.4.1-p11
  J: local-mean-of-two-rays@theory-23.4.1-p13
  F: local-half-difference-of-two-rays@theory-23.4.1-p13
  S: local-source-intensity@theory-23.4.1-p13
  A: local-integration-constant@theory-23.4.1-p14
  s: local-pressure-slope@theory-23.4.2-p21
  v: local-speed@theory-23.4.2-p18
  P: local-gas-pressure@theory-23.4.2-p18
  ρ: local-gas-density@theory-23.4.2-p18
  r: local-orbital-radius@theory-23.4.2-p18
  Ω: local-orbital-angular-frequency@theory-23.4.2-p18
  w: local-gaussian-width@theory-23.4.2-p25
  α: local-turbulence-strength@theory-23.4.2-p25
  x: local-distance-from-crest@theory-23.4.2-p27
  ε: local-dust-to-gas-column-ratio@theory-23.4.2-p27
  H: local-gas-scale-height@theory-23.4.2-p27
  D: local-radial-diffusivity@theory-23.4.2-p27
description: Match one bright ring with two different amounts of dust, test them with a third frequency, and see what gas rotation adds.
---

# 23.4 What disk images constrain

<a id="theory-23.4"></a>
<a id="theory-23.4-fig1"></a>
![A synthetic bright ring has matching brightness at 100 and 230 GHz under two explanations. One has twice the dust at 20 K, drawn as 20 filled grains. The other has half that dust column, warmer grains at 35 K and a different opacity, drawn as 10 open grains. At 345 GHz the models separate, at 43 and 52 GJy/sr.](../../images/what-disk-images-constrain/toc.svg)

<a id="theory-23.4-p1"></a>
A telescope sees one bright patch in a ring. Two models predict exactly the same brightness there at 100 and 230 GHz. One puts twice as much dust in the patch as the other. The model with less dust makes it warmer, 35 K against 20 K, and gives the grains different absorbing properties. At 345 GHz that warmer model predicts about 20% more light. In [Section 23.3](growth-barriers-and-drift.md#theory-23.3.2-p28) we tagged packets of dust and knew which had stayed. An image has no tags. It gives us brightness, and we have to work back to the dust.

<a id="theory-23.4-p2"></a>
Can a bright ring identify a *dust trap*, a region where drift toward a pressure crest keeps grains concentrated despite turbulent spreading? At a *pressure crest* the gas pressure is higher than on either side. We take the question in two steps. First we build a small synthetic ring and ask how much dust its light can reveal. Then we ask the gas whether there is a crest. In the opening drawing each mark represents the same dust mass per unit area, the *column* contributed by that mark. Count the marks to compare columns. Their fill distinguishes the two grain models. The ring is an invented example, separate from the disk of Section 23.3 and from any observed disk.

## Knowledge graph

<a id="theory-23.4-fig2"></a>
<img src="../../images/what-disk-images-constrain/map.svg" width="400" alt="Two groups of evidence bear on one dust trap. Warmth, absorption depth (column times opacity) and scattering all shape a ring's brightness. Warmer dust with fitted opacity can match both bands. Albedo is the scattered share of the light removed. Varying it can change brightness at fixed absorption. The sketch assumes circular balance in the same layer. The dashed line marks zero speed difference. The bright ring shows where to look and is not proof of a trap. Separately, gas rotation is compared with the circular speed set by gravity alone. It is faster on the inner flank of a pressure crest, slower on the outer flank and equal at the crest. With no radial gas flow, the winds along the orbit cause radial drift toward the crest. Drift gathers dust while spreading widens the ring. A speed ripple is not enough. Speed must cross from faster to slower than gravity alone with distance from the star.">

<a id="theory-23.4-p3"></a>
Read the top of the map from left to right. Warmer dust with different absorbing properties can match a cooler ring at two observing frequencies, or *bands*, as in the opening drawing. The middle pair of boxes shows a second way to match. Each circle stands for the same amount of dust. The double outlines mean twice the *opacity*, the absorbing area per kilogram of dust. Four such circles absorb as much as eight ordinary ones. If the factor of two holds at every frequency and both patches have the same temperature, they match at **every** band in the absence of scattering.

<a id="theory-23.4-p5"></a>
At the top right, keep absorption fixed and change the *albedo*, the share of removed light that grains scatter. Scattering can send light toward us or away. The three arrows pointing down to the ring show how each process affects brightness. Follow the dashed arrow from the bright ring to the radius where we can test the gas.

<a id="theory-23.4-p4"></a>
In the blue panel the curve shows just the two flanks of a crest in one layer. The dashed horizontal line marks zero speed difference. Just inside the crest the gas orbits a little faster than gravity alone would allow, and just outside a little slower. The winds act along the orbit. The tailwind on the inner flank sends grains outward and the headwind on the outer flank sends them inward. This is the pressure-driven part of the drift. Here we assume the gas has no radial flow. Turbulence spreads the dust again, so the map calls the result a possible trap. The speed offsets are exaggerated. We come back to them once we know what the light can say.

<a id="theory-23.4.1"></a>
## 23.4.1 Millimeter continuum and optical thickness

### What makes a patch of dust shine?

<a id="theory-23.4.1-p1"></a>
Cold dust glows faintly at millimeter wavelengths. The smooth spectrum it emits is called the *continuum*. A telescope that resolves the ring measures its *specific intensity* $I_\nu$, the power per area, per solid angle and per unit of frequency $\nu$. We quote it in megajanskys per steradian (MJy sr⁻¹), where 1 MJy sr⁻¹ is $10^{-20}$ W m⁻² Hz⁻¹ sr⁻¹. The opening drawing uses gigajanskys per steradian, each worth 1,000 MJy sr⁻¹. We call each observing frequency a *band*. Our bands at 100 and 230 GHz have wavelengths of 3.0 and 1.3 mm.

<a id="theory-23.4.1-p2"></a>
Look straight down on a flat layer of dust in local thermodynamic equilibrium at one temperature $T$, in kelvin. If the layer were completely opaque, and only absorbed and emitted, it would shine with the [Planck intensity](../optics/radiative-transfer.md#theory-8.5.1-p7) $B_\nu(T)$. We use radiance per unit frequency where the atmospheric example uses radiance per unit wavelength. Here $h$ is the Planck constant, $k$ the Boltzmann constant and $c$ the speed of light.

<a id="theory-23.4.1-p3"></a>
Most layers are partly transparent. Compare the [interstellar cloud](../grains/interstellar-extinction.md#theory-22.4.2-p4), where we scaled the absorption cross section per hydrogen nucleus. Here the column counts dust mass per area. Let $\Sigma_\text{dust}$ be the dust column in kg m⁻². Let $\kappa_\nu$ be the *absorption opacity*, the absorbing area per kilogram of *dust*, in m² kg⁻¹. Section 8.3 counts both scattering and absorption in extinction. Here absorption opacity times dust column $\kappa_\nu\Sigma_\text{dust}$ gives only the absorption [optical depth](../optics/population-extinction.md#theory-8.3.3-eq1) $\tau_\nu$. We let the opacity follow a power law with exponent $\beta$ and value $\kappa_{100}$ at 100 GHz. With nothing shining from behind and no scattering, the layer emits [[1]](#birnstiel2024 "Birnstiel (2024) · preprint p. 32, Eq. 43 and text · Isothermal slab without scattering or background, with a power-law opacity.")

<a id="theory-23.4.1-eq1"></a>
[Equation 23.4.1.1](#theory-23.4.1-eq1)

$$
\begin{aligned}
I_\nu&=B_\nu(T)\left(1-e^{-\tau_\nu}\right),
&\tau_\nu&=\kappa_\nu\,\Sigma_\text{dust},\\
B_\nu(T)&=\frac{2h\nu^3}{c^2}\,\frac{1}{e^{h\nu/(kT)}-1},
&\kappa_\nu&=\kappa_{100}\left(\frac{\nu}{100\ \text{GHz}}\right)^{\beta}.
\end{aligned}
$$

<a id="theory-23.4.1-p19"></a>
For a thin layer, $I_\nu\approx B_\nu\tau_\nu$. For a thick one the brightness approaches $B_\nu$. Looking through a tilted layer increases the path. Divide the face-on depth by the cosine of the angle from the normal, assuming a uniform slab wide enough to cross from face to face.

<details class="theory-proof">
<summary>Show full derivation · Emission and absorption through one layer</summary>

<a id="theory-23.4.1-p4"></a>
Let $t$ be the absorption depth measured upward from the bottom of the layer. In local thermodynamic equilibrium the dust emits as much as a black body would for the light it absorbs. A thin slice therefore adds $B_\nu\,dt$ and removes $I_\nu\,dt$ from an upward ray. Nothing enters at the bottom, so $I_\nu(0)=0$.

<a id="theory-23.4.1-eq2" tabindex="-1"></a>
[Equation 23.4.1.2](#theory-23.4.1-eq2)

$$
\begin{aligned}
\frac{dI_\nu}{dt}&=B_\nu-I_\nu,\\
\frac{d}{dt}\left(e^{t}I_\nu\right)&=e^{t}B_\nu,\\
I_\nu(\tau_\nu)&=B_\nu\left(1-e^{-\tau_\nu}\right).
\end{aligned}
$$

<a id="theory-23.4.1-p5"></a>
The last line uses a uniform temperature, which lets $B_\nu$ come outside the integral. For small $\tau_\nu$ it gives $B_\nu\tau_\nu$, in proportion to the dust. For large $\tau_\nu$ it gives $B_\nu$ and the amount of dust drops out.

</details>

### Does twice the dust look twice as bright?

<a id="theory-23.4.1-p6"></a>
Take a patch beside the ring at 20 K with 2 kg m⁻² of dust, $\kappa_{100}=0.1$ m² kg⁻¹ and $\beta=1.5$. Put the ring at the same temperature and double its column. Each patch fills one resolution element at both bands.

| Patch | $\tau$ at 100 GHz | $\tau$ at 230 GHz | 100 GHz (MJy sr⁻¹) | 230 GHz (MJy sr⁻¹) |
| --- | ---: | ---: | ---: | ---: |
| Reference | 0.20 | 0.70 | 986 | 12,233 |
| Ring, twice the dust | 0.40 | 1.40 | 1,792 | 18,322 |

<a id="theory-23.4.1-p7"></a>
Twice the dust gives 1.82 times the light at 100 GHz and only 1.50 times at 230 GHz. Dust near the top of the layer hides some of what lies beneath. Keep adding dust and the brightness levels off at the Planck intensity. Once the difference from the Planck intensity falls below the measurement error, we can put a lower bound on the column only if we know the temperature and opacity.

<a id="theory-23.4.1-p8"></a>
Now restore the reference column of 2 kg m⁻² and double $\kappa_{100}$ to 0.2 m² kg⁻¹. Both changes give an absorption depth of 0.40 at 100 GHz. The product $\kappa_\nu\Sigma_\text{dust}$ is the same, so the ring has the same brightness at *every* frequency. No extra band can separate these two rings while the temperature and the exponent $\beta$ stay the same. That takes separate knowledge of the grains.

### What does the slope of the spectrum tell us?

<a id="theory-23.4.1-p9"></a>
Astronomers often summarize two bands by a *spectral slope*, $\ln(I_{230}/I_{100})/\ln(230/100)$. For a thin layer that is warm enough for $h\nu\ll kT$, the slope is $2+\beta$. In the same warm limit a thick layer without scattering gives 2 regardless of the opacity exponent [[1]](#birnstiel2024 "Birnstiel (2024) · preprint p. 32, §5.1.1 · Slopes of 2 + β and 2 in the Rayleigh–Jeans limit, and smaller values outside it."). Our ring has $\beta=1.5$, yet its slope is 2.79. Someone who subtracted 2 would report $\beta=0.79$.

<a id="theory-23.4.1-p10"></a>
The thin, warm prediction is $2+1.5=3.50$. Two effects bring it down to 2.79. At 20 K, $h\nu/(kT)$ is 0.55 at 230 GHz, which is not small. The Planck intensity itself then rises with a slope of 1.80 instead of 2, and a thin layer would show 3.30. The ring’s optical depth takes the slope down the rest of the way to 2.79. The reference patch has the same grains and a slope of 3.02. The grains did not change between the patches. Only the column did.

### What if the grains also scatter?

<a id="theory-23.4.1-p11"></a>
Grains also redirect light. The *single-scattering albedo* $\omega$ is the scattered [share of the light a grain removes](../optics/cross-sections.md#theory-8.1.3-p20). We take the albedo to be uniform through the layer and require $0\leq\omega<1$ and write $q=\sqrt{1-\omega}$. We keep the absorption depth $\tau_\nu$ fixed and add scattering, in the simplest model we can solve by hand. Light travels along just two rays, straight up and straight down. Scattering sends half of the light each way and keeps its frequency. No light enters from outside. In terms of a helper variable $y$, the layer emits

<a id="theory-23.4.1-eq3"></a>
[Equation 23.4.1.3](#theory-23.4.1-eq3)

$$
\frac{I_\nu}{B_\nu}=\frac{2y}{1+y},
\qquad
y=q\tanh\!\left(\frac{\tau_\nu}{2q}\right).
$$

<details class="theory-proof">
<summary>Show full derivation · Two rays through a scattering layer</summary>

<a id="theory-23.4.1-p12"></a>
Again count upward from the bottom, now measuring $t$ in *extinction* depth, which counts absorption and scattering together. Absorption is the share $1-\omega=q^2$ of extinction, so the whole layer has depth $\tau_\text{ext}=\tau_\nu/q^2$. Let $I_+$ be the upward ray and $I_-$ the downward one, both along the vertical.

<a id="theory-23.4.1-p13"></a>
Let $J$ be the mean of the two rays and $F$ half their difference. The source $S$ combines emission with scattered light. Drop the subscript $\nu$ for now.

<a id="theory-23.4.1-eq4" tabindex="-1"></a>
[Equation 23.4.1.4](#theory-23.4.1-eq4)

$$
\begin{aligned}
J&=\tfrac12(I_++I_-),\qquad F=\tfrac12(I_+-I_-),\qquad S=(1-\omega)B+\omega J,\\
\frac{dI_+}{dt}&=S-I_+,\qquad \frac{dI_-}{dt}=I_--S,\\
\frac{dJ}{dt}&=-F,\qquad \frac{dF}{dt}=S-J=q^2(B-J).
\end{aligned}
$$

<a id="theory-23.4.1-p14"></a>
Differentiate the first equation in the last line to get $d^2J/dt^2=q^2(J-B)$. The layer is symmetric about its middle, so only the even solution survives, with one constant $A$. No light enters at the top, so $I_-=0$ and $J=F$ there. That fixes $A$. The light leaving is $I_+=J+F=2F$.

<a id="theory-23.4.1-eq5" tabindex="-1"></a>
[Equation 23.4.1.5](#theory-23.4.1-eq5)

$$
\begin{aligned}
J&=B+A\cosh\!\left[q\left(t-\tfrac12\tau_\text{ext}\right)\right],\qquad
F=-Aq\sinh\!\left[q\left(t-\tfrac12\tau_\text{ext}\right)\right],\\
A&=-\frac{B}{\cosh(q\tau_\text{ext}/2)+q\sinh(q\tau_\text{ext}/2)},\\
\frac{I_+}{B}&=\frac{2q\tanh(q\tau_\text{ext}/2)}{1+q\tanh(q\tau_\text{ext}/2)}.
\end{aligned}
$$

<a id="theory-23.4.1-p15"></a>
Substitute $q\tau_\text{ext}=\tau_\nu/q$ to recover [Equation 23.4.1.3](#theory-23.4.1-eq3). Check three limits. With no scattering, $q=1$ and the result is $1-e^{-\tau_\nu}$, as before. For fixed albedo below one and $\tau_\nu/q\ll1$, the leading term is $\tau_\nu$. For large $\tau_\nu/q$ it approaches $2q/(1+q)$, which is below 1 whenever the grains scatter.

<a id="theory-23.4.1-p23"></a>
The two-ray model also predicts dimming at every positive absorption depth. Write $u=\tau_\nu/(2q)$. Then $y=(\tau_\nu/2)\tanh(u)/u$. The graph of $\tanh$ starts at zero and bends downward for positive arguments, so the slope from the origin $\tanh(u)/u$ decreases as $u$ grows. At fixed absorption depth a higher albedo lowers $q$, raises $u$ and therefore lowers both $y$ and the outgoing intensity.

</details>

<a id="theory-23.4.1-p16"></a>
Give the ring’s grains an albedo of 0.75 at both bands, chosen for illustration. The extinction depths, counting scattering as well as absorption, are now $4\times0.40=1.60$ and $4\times0.40\times2.3^{1.5}\approx5.58$, since only a quarter of the extinction is absorption. In the two-ray model the brightness falls to 1,736 MJy sr⁻¹ at 100 GHz, a drop of 3%. At 230 GHz, where the layer is thicker, it falls to 14,935, a drop of 18%. The slope sinks from 2.79 to 2.58 although neither $\beta$ nor the albedo varies with frequency. In the thick limit the brightness approaches $2q/(1+q)$ times the Planck intensity. Here $q=0.5$, so the ceiling in this model is two-thirds. Without scattering $q=1$ and the ceiling rises to the full Planck intensity. This block repeats the numbers. It needs only the Python standard library.

```python
from math import expm1, log, log1p, sqrt, tanh


def planck(gigahertz, kelvin):
    # Planck intensity in MJy/sr
    frequency = gigahertz * 1e9
    planck_constant, boltzmann = 6.62607015e-34, 1.380649e-23
    light_speed = 299792458
    ratio = planck_constant * frequency / (boltzmann * kelvin)
    scale = 2 * planck_constant * frequency**3 / light_speed**2
    return 1e20 * scale / expm1(ratio)


def ring(gigahertz, kelvin, depth_100, exponent, albedo=0):
    # depth_100 is the absorption depth at 100 GHz
    if not 0 <= albedo < 1:
        raise ValueError("Fixed absorption requires 0 <= albedo < 1")
    depth = depth_100 * (gigahertz / 100)**exponent
    root = sqrt(1 - albedo)
    factor = root * tanh(depth / (2 * root))
    return planck(gigahertz, kelvin) * 2 * factor / (1 + factor)


for name, depth_100, albedo in [
    ("reference", 0.2, 0), ("ring", 0.4, 0), ("scattering ring", 0.4, 0.75)
]:
    low, high = [ring(band, 20, depth_100, 1.5, albedo) for band in (100, 230)]
    print(name, round(low), round(high), round(log(high / low) / log(2.3), 2))
```

```text
reference 986 12233 3.02
ring 1792 18322 2.79
scattering ring 1736 14935 2.58
```

<a id="theory-23.4.1-p17"></a>
Does scattering always dim a ring? In our two-ray model it does, at fixed absorption. That is a limit of the model. Real light also travels at a slant, crosses more emitting dust on the way and can then scatter toward us. Add a second pair of rays, inclined so that the cosine of their angle to the vertical is 0.5, and give all four rays equal weight. The scattering ring now shines at 1,975 MJy sr⁻¹ at 100 GHz, 10% *brighter* than with absorption alone. At 230 GHz it is still dimmer, by 11%. The review we follow describes the same pattern, brighter where the layer is thin and dimmer where it is thick [[1]](#birnstiel2024 "Birnstiel (2024) · preprint p. 34, §5.1.1 · Scattering raises optically thin emission and reduces optically thick emission by an amount that depends on albedo."). Both approximations dim the 230 GHz ring, but at 100 GHz even the sign changes. Four directions still give no guarantee of accuracy.

<details class="theory-proof">
<summary>Show full derivation · Checking the sign with four rays</summary>

<a id="theory-23.4.1-p21"></a>
Measure extinction depth $t$ upward as in the two-ray proof. For each signed direction cosine $\mu$ in $1, 0.5, -0.5, -1$, the vertical step is $\mu$ times the step along the ray. The transfer equation becomes

<a id="theory-23.4.1-eq6" tabindex="-1"></a>
[Equation 23.4.1.6](#theory-23.4.1-eq6)

$$
\mu\frac{dI_\mu}{dt}=S-I_\mu.
$$

<a id="theory-23.4.1-p22"></a>
Use the arithmetic mean of all four intensities for $J$ in $S=(1-\omega)B+\omega J$. Set the upward rays to zero at the bottom and the downward rays to zero at the top.

<a id="theory-23.4.1-p20"></a>
To reproduce the numbers, start with $J=0$ in 4,096 equal cells. Hold each cell’s source fixed during one sweep. For a cell of extinction thickness $\Delta t$, carry the incoming intensity across it as $I_\text{out}=S+(I_\text{in}-S)e^{-\Delta t/|\mu|}$. Use half that distance to evaluate the intensity at the centre. Sweep each ray from its incoming boundary, then replace $J$ at each centre with the new mean. Repeat until the largest change in $J/B$ falls below $10^{-10}$. Read the vertical ray ($\mu=1$) leaving the top. It gives 1,975 and 16,291 MJy sr⁻¹ at 100 and 230 GHz.

</details>

<a id="theory-23.4.1-p18"></a>
We now know how to go from dust to light. The telescope gives us the light. Can we go back?

<a id="theory-23.4.2"></a>
## 23.4.2 Size inference and gas constraints

### Can a warmer ring send the same light?

<a id="theory-23.4.2-p1"></a>
Set scattering aside again. Suppose we know only the ring’s two intensities, 1,792 and 18,322 MJy sr⁻¹. Pick a temperature. Each band then gives one absorption depth, and the two depths give the exponent.

<a id="theory-23.4.2-eq1"></a>
[Equation 23.4.2.1](#theory-23.4.2-eq1) · Working back from two bands at an assumed temperature

$$
\tau_\nu=-\ln\!\left[1-\frac{I_\nu}{B_\nu(T)}\right],
\qquad
\beta=\frac{\ln(\tau_{230}/\tau_{100})}{\ln(230/100)}.
$$

<a id="theory-23.4.2-p2"></a>
This works for any temperature high enough that $I_\nu<B_\nu(T)$ at both bands. For our ring the lower temperature limit is about 16.2 K. The fits use the unrounded intensities and reproduce them exactly before rounding the entries below. The fourth entry gives the dust column for $\kappa_{100}=0.1$ m² kg⁻¹.

| Temp. (K) | Depth at 100 GHz | Exponent | Dust (kg m⁻²) | 345 GHz (MJy sr⁻¹) |
| ---: | ---: | ---: | ---: | ---: |
| 18 | 0.464 | 1.75 | 4.64 | 39,438 |
| 20 | 0.400 | 1.50 | 4.00 | 43,372 |
| 25 | 0.297 | 1.24 | 2.97 | 48,319 |
| 35 | 0.197 | 1.06 | 1.97 | 51,925 |
| 50 | 0.131 | 0.96 | 1.31 | 53,820 |

<a id="theory-23.4.2-p3"></a>
Between 18 and 50 K the column changes by a factor of 3.6 and the light at our two bands does not change at all. To get the opening pair, now change the opacity normalization too. At 35 K the ring needs no extra dust. Keep the reference column of 2 kg m⁻², use an opacity of about 0.0984 m² kg⁻¹ at 100 GHz and an exponent of about 1.06, and it matches the 20 K ring with twice the dust. In [Section 9.7](../climate/inverse-problems.md#theory-9.7.1-eq2) we met a change that two channels could not see. There it lay along a straight line. Here it follows a curve, because brightness depends on temperature and depth in a nonlinear way. A perfect fit to two bands shows that a model is possible. It leaves many others possible too.

### Would a third band settle it?

<a id="theory-23.4.2-p4"></a>
Hold back a third band at 345 GHz (0.87 mm) and predict it from each fit. The 20 K ring is already thick there and its brightness is leveling off. The thinner, warmer ring keeps climbing.

<a id="theory-23.4.2-fig1"></a>
<img src="../../images/what-disk-images-constrain/spectra.svg" width="400" alt="Dark dots mark the synthetic matches. The solid 20 K and dashed 35 K curves meet at 1,792 MJy/sr at 100 GHz and 18,322 MJy/sr at 230 GHz. The 35 K fit falls up to 4.9% below the 20 K curve between those points, then reaches 51,925 versus 43,372 MJy/sr at 345 GHz, a 19.7% excess.">

**Figure 23.4.2.1.** Two synthetic rings match at 100 and 230 GHz. At 345 GHz the 35 K fit predicts 51,925 MJy sr⁻¹, 19.7% more than the 43,372 of the 20 K ring. The lower panel shows the difference as a percentage of the 20 K curve. The solid curve stands for two rings, one with twice the dust and one with twice the opacity.

<a id="theory-23.4.2-p5"></a>
A perfect third measurement could rule out at least one of these two fits. It cannot tell twice the dust from twice the opacity, which share the solid curve. How good must the data be? Suppose first that both predictions are exact and only the 345 GHz brightness scale is uncertain. Ranges of ±5% around the two predictions stay apart. At ±10% they overlap. They first touch at ±9.0%.

<a id="theory-23.4.2-p6"></a>
Allow calibration errors in the first two bands and the answer changes. **Refitting the warm model’s opacity lets both models explain all three readings.** Keep the warm dust at 35 K and its column at 2 kg m⁻². For a second warm fit, take possible true intensities 5% above the cold prediction at 100 GHz and 5% below it at 230 GHz. We will compare both models with the same set of readings. Suppose each band’s scale could be off by up to 5%, independently of the others. Choose a reading halfway between the predictions in **fractional error**. For predictions $a$ and $b$, the reading $2ab/(a+b)$ is as far above one in percent as it is below the other. This gives 1,836, 17,852 and 45,417 MJy sr⁻¹. Run this block after the first one to compare each reading with both rings.

```python
def fit(kelvin, low, high):
    # absorption depth at 100 GHz and opacity exponent
    depths = [
        -log1p(-value / planck(band, kelvin))
        for band, value in ((100, low), (230, high))
    ]
    return depths[0], log(depths[1] / depths[0]) / log(2.3)


bands = (100, 230, 345)
cold = [ring(band, 20, 0.4, 1.5) for band in bands]
exact = fit(35, cold[0], cold[1])
print([round(value, 3) for value in exact], round(ring(345, 35, *exact)))

refit = fit(35, 1.05 * cold[0], 0.95 * cold[1])
warm = [ring(band, 35, *refit) for band in bands]
readings = [2*a*b/(a+b) for a, b in zip(cold, warm)]
print([round(value, 3) for value in refit], round(warm[2]))
for model in (cold, warm):
    print([round(100 * (reading / value - 1), 1)
           for reading, value in zip(readings, model)])
```

```text
[0.197, 1.06] 51925
[0.208, 0.917] 47664
[2.4, -2.6, 4.7]
[-2.4, 2.6, -4.7]
```

<a id="theory-23.4.2-p7"></a>
The last two lines give the percentage error each band would need. Divide the first number in each fit by the warm column of 2 kg m⁻² to get the opacity at 100 GHz. The original fit has opacity 0.0984 m² kg⁻¹ and exponent 1.060. The refit gives 0.1039 m² kg⁻¹ and 0.917. These rounded values describe the fits. Use `exact` and `refit` for the unrounded pairs of depth and exponent. At 345 GHz the prediction falls from 51,925 to 47,664 MJy sr⁻¹. Both rings now explain all three readings with errors below 5%. This example shows one way the models can agree. It gives neither the smallest errors that work nor the probability of such a match. One shared calibration factor cannot produce the opposite signs in the last two lines.

<a id="theory-23.4.2-p47"></a>
For measured data, start with the readings. If the scale in a band can be off by 5%, divide its reading by 1.05 and by 0.95 to get the lower and upper limits on the true intensity. The third reading allows 43,254 to 47,807 MJy sr⁻¹. Fitting the first two rounded readings exactly at 35 K predicts 49,755, outside that range. The refitted prediction of 47,664 lies inside. When you test two models with a withheld band, refit each one within the errors of the bands you used. As in [Section 9.7](../climate/inverse-problems.md#theory-9.7.2-p20), a failed prediction would also test every assumption at once, including the single temperature, zero scattering and the power law.

### Can the slope measure the grains?

<a id="theory-23.4.2-p8"></a>
A low $\beta$ is often read as a sign of large grains. We have already seen that optical depth and cold dust lower the slope, so $\beta$ has to be recovered first. Then comes the step from $\beta$ to size. It depends on what the grains are made of and how many sizes are mixed together. In one published comparison, both the carbon-bearing material and the calculation method affect the absorption opacity, in both strength and shape [[1]](#birnstiel2024 "Birnstiel (2024) · preprint pp. 32–33, §5.1.1 and Fig. 9 · Opacity and its exponent for three dust models and two size distributions."). The opacity also sets the scale of the dust mass. If the true $\kappa_{100}$ is half the assumed one, the ring holds twice the dust.

<a id="theory-23.4.2-p9"></a>
Polarized light offers another estimate, because grains near a particular size scatter their neighbors’ glow into a polarized pattern. It has pointed to grains of about 0.1 to 0.2 mm, while fits to continuum brightness at several bands often give about 1 mm. Optically thick emission might explain the difference [[1]](#birnstiel2024 "Birnstiel (2024) · preprint p. 34, §5.1.1 · Polarization and multi-wavelength continuum sizes, and thick emission as a proposed reconciliation."). Report a size together with the method and the opacity behind it.

### Did both images see the same ring?

<a id="theory-23.4.2-p10"></a>
So far each patch has filled the beam at both bands. A real image is blurred by the telescope’s *beam*. Suppose the beam is as wide as the ring at 230 GHz and twice as wide at 100 GHz, with an isolated, locally straight ring on a dark background. Give both bands the same Gaussian brightness profile apart from amplitude. For a Gaussian beam the widths add in quadrature. The area under the profile stays the same, so the peak varies inversely with width.

<a id="theory-23.4.2-eq2"></a>
[Equation 23.4.2.2](#theory-23.4.2-eq2)

$$
\frac{\text{blurred peak}}{\text{original peak}}
=\frac{1}{\sqrt{1+(\text{beam width}/\text{ring width})^2}}.
$$

<a id="theory-23.4.2-p36"></a>
The peak falls to 71% of its true value at 230 GHz and to 45% at 100 GHz. The slope measured at the peak rises from 2.79 to 3.34 and the dust has not changed. Blur the sharper image to match the coarser one and the slope returns to 2.79, although the ring still looks fainter than it is. Matching the beams gives both bands the same spatial weighting. It recovers the original slope here only because the profiles have the same shape. A bright background with its own spectrum would still mix with the ring.

<a id="theory-23.4.2-p11"></a>
Published work on the disk HD 163296 takes this step. One study smoothed its 1.25 mm image to the beam of its 2.14 mm image before fitting the rings [[2]](#doi2023 "Doi & Kataoka (2023) · preprint p. 4 · Band 6 image smoothed to the Band 4 beam before the ring fit."). Calibration is a real limit too. Another study of the same disk quotes brightness scale errors of 5% near 100 and 230 GHz and 10% near 345 GHz [[3]](#guidi2022 "Guidi et al. (2022) · preprint p. 3, §2.4 · Adopted flux-scale errors of 5% in Bands 3 and 6 and 10% in Bands 4 and 7."). In our example, ±10% ranges at 345 GHz overlap even before we refit anything.

<a id="theory-23.4.2-p12"></a>
Better images and more bands would narrow the temperature and the optical depth. They would still show only the dust. A ring can hold more dust and have no pressure crest beneath it. In Section 23.3 two disks ended with [18 packets each in the ring](growth-barriers-and-drift.md#theory-23.3.2-p31), and only one of them had a crest. To find the crest we need to look at the gas.

### What can the gas tell us?

<a id="theory-23.4.2-p18"></a>
In a circular orbit, gravity and the pressure force together supply the inward acceleration. Let $v_\text{K}=\Omega r$ be the *Kepler speed* at orbital radius $r$, set by the star’s gravity alone, with $\Omega$ the angular frequency. Let $v_\text{gas}$ be the gas speed, $\rho_\text{gas}$ the gas density in kg m⁻³ and $P$ the gas pressure in Pa. At the midplane, with only a small pressure effect, the difference is

<a id="theory-23.4.2-eq3"></a>
[Equation 23.4.2.3](#theory-23.4.2-eq3)

$$
v_\text{gas}-v_\text{K}\approx\frac{1}{2\,\Omega\,\rho_\text{gas}}\,\frac{dP}{dr}.
$$

<details class="theory-proof">
<summary>Show full derivation · Rotation from the force balance</summary>

<a id="theory-23.4.2-p19"></a>
Start from the [gas balance in Section 23.1](coupling-to-orbiting-gas.md#theory-23.1.1-eq6). Substitute $v_\text{gas}=v_\text{K}+(v_\text{gas}-v_\text{K})$, use $v_\text{K}^2/r=\Omega^2r$ and drop the square of the small difference.

<a id="theory-23.4.2-eq4" tabindex="-1"></a>
[Equation 23.4.2.4](#theory-23.4.2-eq4)

$$
\begin{aligned}
\frac{v_\text{gas}^2}{r}&=\Omega^2r+\frac{1}{\rho_\text{gas}}\frac{dP}{dr},\\
\frac{2v_\text{K}\,(v_\text{gas}-v_\text{K})}{r}&\approx\frac{1}{\rho_\text{gas}}\frac{dP}{dr}.
\end{aligned}
$$

<a id="theory-23.4.2-p20"></a>
Divide by $2v_\text{K}/r=2\Omega$. The result is the gas lag of [Equation 23.1.1.5](coupling-to-orbiting-gas.md#theory-23.1.1-eq5) with the opposite sign, because the lag was defined as Kepler speed minus gas speed.

</details>

<a id="theory-23.4.2-p21"></a>
The gas speed difference is the [lag in Section 23.1](coupling-to-orbiting-gas.md#theory-23.1.1-eq5) with the sign reversed. Write $s=d\ln P/d\ln r$ for the pressure slope and $c_\text{gas}^2=P/\rho_\text{gas}$ for the squared isothermal sound speed. Then the speed difference is $s\,c_\text{gas}^2/(2\Omega r)$. Positive means a tailwind and negative a headwind. Go outward through a pressure crest and the gas passes from faster than Kepler to slower. Go outward through a pressure minimum and it passes from slower to faster. A point where the speeds match could be either one. The direction of the crossing decides.

<a id="theory-23.4.2-p22"></a>
Return to the [disk of Section 23.3](growth-barriers-and-drift.md#theory-23.3.2-p11), now to its gas. The Kepler speed at 30 astronomical units (au) is 5,463 m s⁻¹. The table gives gas speed minus Kepler speed at the midplane. In the smooth disk the logarithmic pressure slope is −2.75 at every radius.

| Distance (au) | Smooth disk offset (m s⁻¹) | Bump offset (m s⁻¹) |
| ---: | ---: | ---: |
| 24.5 | −46 | −7 |
| 26 | −46 | +10 |
| 28.02 (crest) | −46 | 0 |
| 30 | −46 | −46 |
| 33 | −46 | −115 |

<a id="theory-23.4.2-p23"></a>
At the midplane the smooth disk always lags. With the bump the gas first crosses from slower to faster at 24.97 au, a pressure minimum. The bump takes the gas from +10 to −46 m s⁻¹ between 26 and 30 au, through zero at the crest. Even at its fastest relative to gravity the gas leads by only 0.21%, about 12 m s⁻¹. We used no dust brightness to find either crossing. What about the two disks that each held 18 packets? At 26.7 au the gas lags by 3.1 m s⁻¹ for bump amplitude 0.65 and leads by 1.6 m s⁻¹ for 0.75. Only the second disk has a crest. The difference between these predictions is less than 0.1% of the orbital speed. An observer has to choose what to subtract with care.

- **Subtract gravity, not a smooth fit.** A smooth curve fitted to the rotation already contains the background pressure slope. Remove it here and the difference vanishes at 30 au, where the gas column multiplier peaks, instead of at 28.02 au, where the pressure does.
- **Use the height of the glowing gas.** Compare with gravity at the height sampled by the spectral line. At twice the gas scale height of the 28.02 au crest, the pressure peak shifts to 30.73 au. Even the smooth disk has a crest in that horizontal slice at 35.59 au. A crest overhead can exist without one in the dust layer.
- **Check the geometry.** Overestimate the star’s mass by 1% and the speed you subtract rises by about 0.5%. At 26 au the apparent lead of 10 m s⁻¹ becomes a lag of 19 m s⁻¹. Both crossings disappear. The opposite error can invent a crest. With bump amplitude 0.65, underestimating the mass by just 0.2% produces an apparent crossing from faster to slower at 27.49 au. Errors in tilt or distance, the disk’s own gravity, gas flowing in or out and blurring across a bright edge can also shift the measured speed. A local change of sign in the right direction is safer evidence than the size of the offset. It still depends on where zero is.

<details class="theory-proof">
<summary>Show full derivation · Checking the speeds and the elevated crest</summary>

<a id="theory-23.4.2-p42"></a>
Run the code in Section 23.3 through the definition of `disk`. For the full bump at 26 au, use `frequency, sound, slope, _, _ = disk(26, 1, 10)`. The threshold of 10 m s⁻¹ has no effect on those three values. Evaluate `slope * sound**2 / (2 * frequency * 26 * au)` to get +10.3 m s⁻¹.

<a id="theory-23.4.2-p43"></a>
Take the temperature to be constant with height and use a Gaussian vertical pressure profile. Because the gas scale height grows as $r^{5/4}$, the same height above the midplane samples fewer scale heights farther out. At the fixed height chosen above, multiply the midplane pressure by $\exp[-2(28.02\ \text{au}/r)^{5/2}]$. Taking the logarithmic derivative at that height gives

<a id="theory-23.4.2-eq5" tabindex="-1"></a>
[Equation 23.4.2.5](#theory-23.4.2-eq5)

$$
s_\text{slice}=s_\text{midplane}+5(28.02\ \text{au}/r)^{5/2}.
$$

<a id="theory-23.4.2-p44"></a>
For the smooth disk set $s_\text{midplane}=-2.75$ and solve for zero. With the bump, use the slope returned by `disk` and look for the positive-to-negative crossing between 30 and 31 au. A real line can trace a curved surface. The force balance uses the radial derivative at fixed height at each point, so a pressure change measured along that surface also needs a correction for the change in height.

</details>

<a id="theory-23.4.2-p24"></a>
Such variations in rotation have been observed around rings and gaps, and they are used to look for planets. A ring alone cannot establish the presence of a planet [[1]](#birnstiel2024 "Birnstiel (2024) · preprint pp. 13–14, §2.5 · Rotation variations around substructure, and why rings do not map one to one onto planets."). A crest tells us where pressure peaks. What raised it is a separate question.

### How tightly could a crest hold dust?

<a id="theory-23.4.2-p25"></a>
Suppose the gas shows a crest. Do these grains respond to it? Drift can concentrate grains at first. As the concentration builds, more grains diffuse back out. A narrow ring can persist even when the two fluxes cancel. Let $w_\text{gas}$ be the standard deviation of a Gaussian pressure crest and let $\alpha$ set the radial mixing that Section 23.3 switched off. The gas diffusivity is $\alpha$ times the sound speed times the gas scale height. The [Stokes number](coupling-to-orbiting-gas.md#theory-23.1.1-p6) $\mathrm{St}$ says how loosely the gas holds a grain. Divide the dust column by the gas column to measure how enriched the gas is in dust. When no dust passes through on balance, both the dust-to-gas ratio and the dust column settle into Gaussians. Their widths $w_\text{ratio}$ and $w_\text{dust}$ are [[1]](#birnstiel2024 "Birnstiel (2024) · preprint pp. 11–12, Eqs. 18 and 23 · Gaussian ring with no net radial flux. We use the full drift law, which agrees with the printed width at small St.")

<a id="theory-23.4.2-eq6"></a>
[Equation 23.4.2.6](#theory-23.4.2-eq6)

$$
w_\text{ratio}=w_\text{gas}\sqrt{\frac{\alpha}{\mathrm{St}}},
\qquad
w_\text{dust}=w_\text{gas}\sqrt{\frac{\alpha}{\alpha+\mathrm{St}}}.
$$

<a id="theory-23.4.2-p26"></a>
This is a local approximation with positive $\alpha$ and $\mathrm{St}$. Even a single grain size can have different Stokes numbers as the gas column varies. Here we assume that the sound speed, $\Omega$, $\alpha$ and $\mathrm{St}$ are constant across a crest much narrower than its orbit. We take the radial dust diffusivity to be the gas diffusivity divided by $1+\mathrm{St}^2$. Gas has no radial flow, there is one grain size and the dust is too sparse to push the gas.

<details class="theory-proof">
<summary>Show full derivation · Drift balanced by mixing</summary>

<a id="theory-23.4.2-p27"></a>
Let $v_r$ be the grain’s radial drift speed, positive outward, $x$ the distance outward from the crest and $\varepsilon=\Sigma_\text{dust}/\Sigma_\text{gas}$. Write $H_\text{gas}$ for the gas scale height, so the sound speed is $H_\text{gas}\Omega$. The gas diffusivity is $D_\text{gas}=\alpha H_\text{gas}^2\Omega$. For radial mixing on an orbit the dust diffusivity is $D_\text{dust}=D_\text{gas}/(1+\mathrm{St}^2)$. For a Gaussian crest $d\ln P/dx=-x/w_\text{gas}^2$. Put this into the [drift law](coupling-to-orbiting-gas.md#theory-23.1.1-eq5) and set the flux in [Equation 23.3.1.1](growth-barriers-and-drift.md#theory-23.3.1-eq1) to zero.

<a id="theory-23.4.2-eq7" tabindex="-1"></a>
[Equation 23.4.2.7](#theory-23.4.2-eq7)

$$
\begin{aligned}
v_r&=-\frac{x}{w_\text{gas}^2}\,H_\text{gas}^2\,\Omega\,\frac{\mathrm{St}}{1+\mathrm{St}^2},\\
\frac{d\ln\varepsilon}{dx}&=\frac{v_r}{D_\text{dust}}
=-\frac{x}{w_\text{gas}^2}\,\frac{\mathrm{St}}{\alpha}
=-\frac{x}{w_\text{ratio}^2},\\
\frac{1}{w_\text{dust}^2}&=\frac{1}{w_\text{gas}^2}+\frac{1}{w_\text{ratio}^2}
=\frac{1}{w_\text{gas}^2}\,\frac{\alpha+\mathrm{St}}{\alpha}.
\end{aligned}
$$

<a id="theory-23.4.2-p28"></a>
The last line uses $\Sigma_\text{dust}=\varepsilon\Sigma_\text{gas}$. With a constant sound speed and $\Omega$, the gas column has the same width as the pressure, and multiplying two Gaussians adds their inverse variances. The factors $1+\mathrm{St}^2$ cancel. The review prints $\alpha+\mathrm{Sc}\,\mathrm{St}$ in place of $\alpha+\mathrm{St}$, where $\mathrm{Sc}=1+\mathrm{St}^2$. That follows from the drift law at small $\mathrm{St}$, where the two agree.

</details>

| $\alpha$ | $\mathrm{St}$ | $w_\text{ratio}/w_\text{gas}$ | $w_\text{dust}/w_\text{gas}$ |
| ---: | ---: | ---: | ---: |
| 0.01 | 0.001 | 3.16 | 0.95 |
| 0.001 | 0.01 | 0.32 | 0.30 |
| 0.01 | 0.1 | 0.32 | 0.30 |
| 0.001 | 0.1 | 0.10 | 0.10 |

<a id="theory-23.4.2-p29"></a>
In the first row strong mixing keeps the enrichment nearly uniform even though the inward and outward fluxes still balance. The dust ring is almost as wide as the gas crest, and the dust-to-gas ratio is nearly even across it. The middle rows have identical widths, although both the turbulence and the Stokes number differ tenfold. Width constrains the ratio $\alpha/\mathrm{St}$. The [vertical thickness of the dust layer](coupling-to-orbiting-gas.md#theory-23.1.2-p18) likewise constrained a ratio, there involving vertical mixing. Getting $\mathrm{St}$ alone needs $\alpha$, or the grain’s size and density with the gas column.

<a id="theory-23.4.2-p30"></a>
Using the brightness width directly can put the inferred ratio on the wrong side of one. Measure the pressure width from the gas. For the dust, account for how the brightness levels off at the peak. With uniform temperature and opacity and absorption alone, a Gaussian column with $\tau=1.4$ at its peak appears 25% wider at half its maximum. At half peak brightness the absorption depth is $\tau_{1/2}=-\ln[(1+e^{-1.4})/2]$. For a Gaussian column the ratio of brightness width to column width is therefore $\sqrt{\ln(1.4/\tau_{1/2})/\ln 2}=1.252$.

<a id="theory-23.4.2-p37"></a>
This flat-topped profile is no longer Gaussian. Fit its predicted brightness through the telescope beam instead of subtracting squared widths. If the grains scatter appreciably, include scattering in that fit too. Suppose the intrinsic brightness width at peak absorption depth 1.4 in this example is 80% of the gas pressure width. Compare full widths at half maximum throughout, with no background. The dust column width divided by the gas pressure width is then $0.80/1.252\approx0.639$. Call this ratio $R$. The two underlying Gaussians have the same conversion from standard deviation to full width, so solving Equation 23.4.2.6 gives $\alpha/\mathrm{St}=R^2/(1-R^2)$. The corrected estimate is 0.69. Using 0.80 directly would give 1.78 and reverse our judgment about which is larger. A dust-column to pressure width ratio $R\geq1$ cannot give a finite positive answer in this model.

<a id="theory-23.4.2-p38"></a>
Could a narrow ring be spreading? Suppose we independently know $\alpha=0.01$ and $\mathrm{St}=0.001$. The equilibrium width ratio would be 0.953. If fresh dust arrives in a Gaussian with ratio 0.639, its concentration falls more steeply away from the crest than equilibrium requires. Diffusion then carries more dust away than drift brings back on each flank. A single image cannot tell us that the fluxes balance.

<a id="theory-23.4.2-p45"></a>
We leave the bump of Section 23.3 out of this formula. Its pressure minimum lies only 3.05 au inside the crest, dust keeps arriving, and we had switched radial mixing off.

### Why is the ring at 100 au still a candidate trap?

<a id="theory-23.4.2-p31"></a>
HD 163296 has bright rings near 67 and 100 au. Across both, the rotation inferred from the ¹²CO line falls outward relative to a smooth curve, with fitted fractional slopes of $-0.20\pm0.02$ and $-0.15\pm0.01$ percentage points per au, respectively. That is the direction expected at a pressure crest [[4]](#rosotti2020 "Rosotti et al. (2020) · preprint pp. 3–4 and 6–7, Table 1 · Rotation slopes at the two rings, the fitted baseline and the marginal test for a maximum."). Rosotti and colleagues fitted their baseline instead of deriving it from gravity. A constant offset in the fractional residual moves its zero without changing the slope. An error that varies with radius can change both. They find the change barely larger than a true maximum needs. To see the problem, imagine a linear speed difference across a ring. A fall from −8 to −18 m s⁻¹ has the same slope as a fall from +5 to −5 m s⁻¹ over the same distance. Only the second crosses zero.

<a id="theory-23.4.2-p39"></a>
Lines can sample different heights at different radii. Izquierdo and colleagues infer an outer pressure maximum near 100 au in two rarer forms of carbon monoxide (¹³CO and C¹⁸O) that trace gas close to the midplane, and near 120 au in the common form (¹²CO), which traces gas higher up [[5]](#izquierdo2023 "Izquierdo et al. (2023) · preprint pp. 20 and 23–24, Table 4 · Emission heights, and pressure maxima near 100 and 120 au for different isotopologues."). These are interpretations of the rotation gradients. A negative gradient alone does not establish a crossing of the gravity-only speed.

<a id="theory-23.4.2-p32"></a>
The dust is harder to read. In images matched to about 0.08 arcseconds across 0.9–3.2 mm, the ring near 100 au has the lower spectral slope, $2.4\pm0.1$ against $2.8\pm0.1$ at 67 au [[3]](#guidi2022 "Guidi et al. (2022) · preprint p. 9, Fig. 5 · Spectral slopes from the matched images."). Two studies share some images but infer maximum grain radii more than a factor of 100 apart.

<a id="theory-23.4.2-p46"></a>
Guidi and colleagues include scattering in the extinction depth, with a correction for forward scattering [[3]](#guidi2022 "Guidi et al. (2022) · preprint pp. 8 and 11–13 · Effective scattering opacity and maximum grain radius in the outer rings."). Doi and Kataoka count absorption alone and use a trapping model to infer grain sizes [[2]](#doi2023 "Doi & Kataoka (2023) · preprint pp. 4–6 and 13, Table 3 · Temperature, absorption depths and limits on grain size.").

| Fit near 100 au | Treatment of the light | Maximum grain radius |
| --- | --- | --- |
| Guidi and colleagues | Optically thick at 1.3 mm including scattering | About 0.2 mm |
| Doi and Kataoka | Fixed temperature, no scattering, absorption depth about 0.42 at 1.25 mm | Above 30 mm assuming trapping |

<a id="theory-23.4.2-p40"></a>
The teams also choose different carbon-bearing materials, which explains part of the gap [[2]](#doi2023 "Doi & Kataoka (2023) · preprint p. 13 · Effect of changing carbon material."). The two depths describe different ways of removing light, so comparing them directly would be misleading.

<a id="theory-23.4.2-p41"></a>
What evidence for sorting survives? After accounting for the beam, Doi and Kataoka find the absorption-depth profile $1.27\pm0.04$ times as wide at 1.25 mm as at 2.14 mm [[2]](#doi2023 "Doi & Kataoka (2023) · preprint pp. 5–6, Table 3 · Width ratio after accounting for the beam."). The narrowing at the longer wavelength fits the idea that a crest gathers larger grains more tightly, if those grains contribute more of that light. A change in the opacity ratio with radius could also give different widths for the same dust column profile. Guidi and colleagues find no clear contrast in grain size between rings and gaps [[3]](#guidi2022 "Guidi et al. (2022) · preprint p. 13 · Maximum grain radii in the outer rings and adjacent gaps."). Doi and Kataoka assume trapping to infer grain sizes, so those sizes cannot independently confirm a trap. The rotation and the narrowing make this ring a candidate. How strongly it sorts grains by size remains open.

### So is the bright ring a trap?

<a id="theory-23.4.2-p33"></a>
Each observation answers a different part of the question. The two- and three-band tests below assume one temperature, absorption alone and a power law for opacity.

| Observation | What it supports | What it leaves open |
| --- | --- | --- |
| One bright band | Where to look | Column, temperature, opacity, scattering |
| Two matched bands | A family of temperatures, depths and exponents | Which member is right |
| A third band | Rejects some temperatures if calibration allows | Column against opacity, and the pressure |
| Gas going from faster to slower than gravity alone at the same height | A pressure crest at the height observed | Whether the dust layer has a crest too, whether dust gathers and why |
| Dust column and gas pressure widths | The ratio $\alpha/\mathrm{St}$, for a Gaussian ring with zero net radial dust flux | Supply, loss and age |

<a id="theory-23.4.2-p34"></a>
Try a changed case. A ring is bright at every band. Going outward, its gas passes from slower than Kepler to faster. Is it a trap? The crossing runs the wrong way. It marks a pressure *minimum* at the height observed. If the gas traces the dust layer and has no radial flow, pressure-driven drift carries grains away on both sides and the brightness needs another explanation. If the line comes from above the dust, a midplane crest is still possible.

> A bright ring tells us where to look. For one patch, a 20 K model and a 35 K model with half the dust matched two bands exactly. Their third-band predictions were too far apart for 5% errors to explain. After refitting the warm model’s opacity, both models explained our three readings with independent errors below 5% per band. Gas rotation tests for a pressure crest without using the dust’s brightness. A crest in the dust layer and a dust column narrower than the gas pressure profile support confinement by drift if the ring is in balance. No single image shows how much dust arrived, how much left or how long the ring has lasted.

<a id="theory-23.4.2-p35"></a>
That brings this chapter back to a single grain. With no radial gas flow, the [pressure slope and the grain’s coupling to the gas](coupling-to-orbiting-gas.md#theory-23.1.1-p15) set its drift. [Its collisions](collision-outcomes.md#theory-23.2) decide whether it grows, bounces or breaks, and so how tightly it follows the gas. In the tagged example, [flows across the ring’s edges](growth-barriers-and-drift.md#theory-23.3.1-p2) decide whether it gains or loses dust because none of the dust converts to planetesimals. From far away we see only the light from all the grains together. Even a confirmed trap leaves the chapter’s question open. To tell whether grains grew before they escaped, we need their collision and drift times and the history of dust crossing the ring. Take the gas away and the question changes. Once a [grain breaks free on the Moon](../airless/regolith-and-ballistic-motion.md#theory-24.1.2-p1), how much of its launch can we recover from where it lands?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="birnstiel2024"></a>
[1] Tilman Birnstiel (2024). “Dust Growth and Evolution in Protoplanetary Disks.” *Annual Review of Astronomy and Astrophysics* 62, 157–202. [doi:10.1146/annurev-astro-071221-052705](https://doi.org/10.1146/annurev-astro-071221-052705). Pages and equations are those of the [preprint, arXiv 2312.13287v1](https://arxiv.org/abs/2312.13287v1). pp. 11–14 and 32–34, Eqs. 18, 23 and 43 and Fig. 9. Return to [the emitting layer](#theory-23.4.1-p3), [the spectral slope](#theory-23.4.1-p9), [scattering in thin and thick layers](#theory-23.4.1-p17), [opacity and grain size](#theory-23.4.2-p8), [polarization](#theory-23.4.2-p9), [rotation and planets](#theory-23.4.2-p24) or [the width of a ring](#theory-23.4.2-p25).

<a id="doi2023"></a>
[2] Kiyoaki Doi and Akimasa Kataoka (2023). “Constraints on the Dust Size Distributions in the HD 163296 Disk from the Difference of the Apparent Dust Ring Widths between Two ALMA Bands.” *The Astrophysical Journal* 957(1), 11. [doi:10.3847/1538-4357/acf5df](https://doi.org/10.3847/1538-4357/acf5df). Pages are those of the [preprint, arXiv 2308.16574v1](https://arxiv.org/abs/2308.16574v1). pp. 4–6 and 13 and Table 3. Return to [matching the beams](#theory-23.4.2-p11), [the fits](#theory-23.4.2-p46), [carbon materials](#theory-23.4.2-p40) or [the width ratio](#theory-23.4.2-p41).

<a id="guidi2022"></a>
[3] G. Guidi, A. Isella, L. Testi, C. J. Chandler, H. B. Liu, H. M. Schmid, G. Rosotti, C. Meng, J. Jennings, J. P. Williams, J. M. Carpenter, I. de Gregorio-Monsalvo, H. Li, S. F. Liu, S. Ortolani, S. P. Quanz, L. Ricci and M. Tazzari (2022). “Distribution of solids in the rings of the HD 163296 disk: a multiwavelength study.” *Astronomy & Astrophysics* 664, A137. [doi:10.1051/0004-6361/202142303](https://doi.org/10.1051/0004-6361/202142303). Pages are those of the [preprint, arXiv 2207.01496v1](https://arxiv.org/abs/2207.01496v1). pp. 3, 8–9 and 11–13. Return to [calibration errors](#theory-23.4.2-p11), [the fits](#theory-23.4.2-p46), [the spectral slopes](#theory-23.4.2-p32) or [the size contrast](#theory-23.4.2-p41).

<a id="rosotti2020"></a>
[4] Giovanni P. Rosotti, Richard Teague, Cornelis Dullemond, Richard A. Booth and Cathie J. Clarke (2020). “The efficiency of dust trapping in ringed protoplanetary discs.” *Monthly Notices of the Royal Astronomical Society* 495(1), 173–181. [doi:10.1093/mnras/staa1170](https://doi.org/10.1093/mnras/staa1170). Pages are those of the [preprint, arXiv 2004.11394v1](https://arxiv.org/abs/2004.11394v1). pp. 3–4 and 6–7 and Table 1. Return to [the gas rotation](#theory-23.4.2-p31).

<a id="izquierdo2023"></a>
[5] A. F. Izquierdo, L. Testi, S. Facchini, G. P. Rosotti, E. F. van Dishoeck, L. Wölfer and T. Paneque-Carreño (2023). “The Disc Miner. II. Revealing gas substructures and kinematic signatures from planet-disc interaction through line profile analysis.” *Astronomy & Astrophysics* 674, A113. [doi:10.1051/0004-6361/202245425](https://doi.org/10.1051/0004-6361/202245425). Pages are those of the [preprint, arXiv 2304.03607v2](https://arxiv.org/abs/2304.03607v2). pp. 20 and 23–24 and Table 4. Return to [the height of the gas](#theory-23.4.2-p39).
