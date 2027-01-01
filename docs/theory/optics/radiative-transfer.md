---
theorySection: true
theorySymbols:
  E: local-direct-normal-irradiance@theory-8.5.1-p2
  μ: local-cosine-from-vertical@theory-8.5.1-p2
  τ: local-vertical-optical-depth@theory-8.5.1-p2
  F: local-horizontal-flux@theory-8.5.1-p2
  L: local-radiance@theory-8.5.1-p4
  Ω: local-solid-angle@theory-8.5.1-p4
  π: local-circle-constant@theory-8.5.1-p4
  A: local-layer-absorption@theory-8.5.2-p4
  ω: local-single-scattering-albedo@theory-8.5.2-p6
  p: local-phase-function@theory-8.5.2-p6
  s: local-direction@theory-8.5.2-p6
  S: local-scattering-source@theory-8.5.2-p6
  Φ: local-all-direction-irradiance@theory-8.5.2-p8
  k: local-encounter-number@theory-8.5.2-p11
  C: local-power-meeting-matter@theory-8.5.2-p11
  U: local-power-leaving-the-top@theory-8.5.2-p11
  G: local-power-reaching-the-ground@theory-8.5.2-p11
  T: local-air-temperature@theory-8.5.2-p16
  t: local-time@theory-8.5.2-p16
  ρ: local-air-density@theory-8.5.2-p16
  c: local-heat-capacity@theory-8.5.2-p16
  z: local-height@theory-8.5.2-p16
  h: local-layer-thickness@theory-8.5.2-p16
  P: local-echo-power@theory-8.5.5-p2
  K: local-instrument-factor@theory-8.5.5-p2
  β: local-backscatter-coefficient@theory-8.5.5-p2
  r: local-range@theory-8.5.5-p2
  Z: local-radar-reflectivity-factor@theory-8.5.5-p9
  N: number-concentration@theory-8.5.5-p9
  D: diameter@theory-8.5.5-p9
  j: local-particle-kind-index@theory-8.5.5-p9
description: Follow the sunlight missing from a beam, work out how much of it heats a layer of air and see why one view from above cannot tell you.
---

# 8.5 Radiative transfer, heating and remote sensing

<a id="theory-8.5"></a>
<a id="theory-8.5-fig1"></a>
![A slanted beam brings 100 W m⁻² of sunlight to a pale layer above black ground. Four streams show where the power ends up, with widths in proportion. 53.5 goes straight through to the ground as direct light, 15.4 fans down to the ground as diffuse light, 16.7 turns back up and leaves through the top, and 14.4 stops inside the layer, absorbed. Light leaves the beam throughout the layer, although the drawing splits it at the top.](../../images/radiative-transfer/toc.svg)

<a id="theory-8.5-p1"></a>
In [Section 8.4](phase-functions.md), we followed light from one particle to a detector. Now follow a beam through a different haze, a kilometre thick, above black ground. This one absorbs a little. In our chosen band of sunlight, 500–600 nm, 100 W enters each horizontal square metre at the top. Only 53.5 W reaches the ground in the direct beam. Where are the other 46.5? It is tempting to say that they heated the air. In our calculation only 14.4 did. Another 15.4 still landed on the ground, arriving from all over the sky, and 16.7 went back up. Nearly half the sunlight left the beam, and less than a third of that became heat. The picture sorts the power by where it ends up. The beam loses light all the way through the layer. Now look straight down from a satellite. You get a single brightness reading. Can it tell you how much heat stayed behind?

## Knowledge graph

<a id="theory-8.5-fig2"></a>
<img src="../../images/radiative-transfer/graph.svg" width="400" alt="Two pairs of layers, tested in three ways. In the first pair, both layers are 1000 m thick and look equally bright from straight above, at 3.68 W m⁻² sr⁻¹. At this Sun angle, the layer of optical depth 0.5 scatters and absorbs light and keeps 14.4 W m⁻² as heat. The layer of optical depth 0.3402 only scatters and keeps none. At 60° they read 6.02 and 6.35, in that order. That tells these two apart, but finding heat from the readings needs a model. Summing the power in and out, direct and scattered, gives the heat. For light scattered once only, the echo lasts 6.7 µs for both. In the second pair, both layers have optical depth 0.5 and absorb 14.4 W m⁻². One is spread over 1000 m and warms by 1.0 K per day. The other is packed, still evenly mixed, into the top 250 m and warms by 4.1 K per day. These are means for the heated air, if all the heat stays in it. Views from above and power totals are the same for both. For light scattered once only, their echoes last 6.7 and 1.7 µs from near edge to far edge. That shows the thickness if a very short pulse is sent straight down, the laser and receiver overlap fully and both edges are detected. The drawn echoes are range corrected." />

<a id="theory-8.5-p2"></a>
Start with the two layers at the top. From straight above they are equally bright. The one on the left absorbs 14.4 W m⁻² and the one on the right absorbs nothing. A second view tells these two layers apart. To infer the heating from those readings, we need a model of the layer, the ground and how light scatters. Add up the power going in and out through the top and the bottom, direct and scattered, and the heat follows by subtraction.

<a id="theory-8.5-p3"></a>
Now drop to the pair at the bottom. The thin layer holds the same particles and absorbing gas, still evenly mixed, packed into the top quarter. The views from above and the power totals stay the same, but a quarter of the air now takes up the heat. At the same density, it warms four times as fast on average if all the heat stays there. A lidar, which times the return of a short laser pulse, can show the thickness. We come to its conditions in [Section 8.5.5](#theory-8.5.5). First go back to the 100 W that came in. What kinds of light do we have to count?

<a id="theory-8.5.1"></a>
## 8.5.1 Direct, diffuse and emitted radiation

<a id="theory-8.5.1-p1"></a>
Build a simple layer. It is 1000 m thick, the same everywhere, and it lies over black ground that reflects nothing. Steady sunlight, with equal power in every nanometre from 500 to 600 nm, is the only light that enters. In this ideal model, nothing between the top of the layer and the satellite alters the light. The layer absorbs a little. It scatters equally in all directions, the [isotropic pattern of Section 8.4](phase-functions.md#theory-8.4.2-p4), while the haze of [Section 8.3](population-extinction.md) scattered mostly forward. We chose these properties to keep the bookkeeping clear. They do not describe a measured haze.

<a id="theory-8.5.1-p2"></a>
Hold a surface square to the beam and it receives an irradiance $E_0=125$ W m⁻². This is the starting value written $I(0)$ in [Section 8.3](population-extinction.md#theory-8.3.3-p1). The Sun stands 36.9° from vertical, and the cosine of that angle is $\mu_0=0.8$. The same beam spreads over a larger patch of level ground, so each horizontal square metre receives $\mu_0E_0=100$ W m⁻². Let $\tau$ be the [optical depth](population-extinction.md#theory-8.3.3-p1) measured straight down from the top. It counts how strongly the air above removes light. Straight down through a depth of 0.5, a share $e^{-0.5}=0.61$ would survive. The slanted beam has farther to go and crosses $\tau/\mu_0$. The direct flux $F_{\mathrm{dir}}$, the power through a horizontal square metre, is then

<a id="theory-8.5.1-eq1"></a>
[Equation 8.5.1.1](#theory-8.5.1-eq1)

$$
F_{\mathrm{dir}}(\tau)=\mu_0E_0\,e^{-\tau/\mu_0}.
$$

<a id="theory-8.5.1-p3"></a>
Our original layer has a vertical depth of 0.5. Scattering supplies 0.40, absorption by particles 0.05 and absorption by gas 0.05. The beam crosses $0.5/0.8=0.625$ and 53.5 W m⁻² survives. Scattering and absorption both dim the beam. The exponential cannot say which one did it. (In Section 8.1, $E_0$ was the amplitude of a field. Here it is power per square metre.)

<a id="theory-8.5.1-p4"></a>
Scattered light arrives from many directions, so it needs a different measure. Its radiance $L$ is power per square metre facing the light, per steradian of solid angle $\Omega$. Solid angle measures a patch of directions, as square metres measure a patch of ground, and the whole sphere of directions covers $4\pi$ steradians. The direct beam is in W m⁻² and diffuse radiance is in W m⁻² sr⁻¹, so you cannot add them yet [[1]](#m06 "Mishchenko, Travis & Lacis (2006) · §8.12, pp. 207–208 · Direct intensity and diffuse radiance have different units."). First turn the radiance into flux. Let $\mu$ be the cosine of the angle between a ray and the vertical, counted as positive both up and down. Light at a slant spreads out as the beam did, so each direction takes a factor $\mu$. Add up a hemisphere, which covers $2\pi$ steradians. The result is the diffuse flux, $F_{\mathrm{up}}$ or $F_{\mathrm{down}}$, with the direct beam left out,

<a id="theory-8.5.1-eq2"></a>
[Equation 8.5.1.2](#theory-8.5.1-eq2)

$$
F_{\mathrm{up}}=\int_{\mathrm{up}}L\,\mu\,d\Omega,\qquad
F_{\mathrm{down}}=\int_{\mathrm{down}}L\,\mu\,d\Omega .
$$

<a id="theory-8.5.1-p9"></a>
If $L$ is the same in every direction, the flux is $\pi L$. The hemisphere covers $2\pi$ steradians, but the factor $\mu$ averages one half over it, because light near the horizon spreads thinly over level ground. You can open *Flux from an evenly bright hemisphere* to see the integral.

<details class="theory-proof">
<summary>Show full derivation · Flux from an evenly bright hemisphere</summary>

<a id="theory-8.5.1-p5"></a>
Suppose $L$ depends only on the angle from vertical. A [ring of directions](phase-functions.md#theory-8.4.1-p5) then covers $2\pi\,d\mu$ steradians, with $\mu$ running from 0 at the horizon to 1 overhead. If $L$ is the same in every direction of the hemisphere, it comes out of the integral.

<a id="theory-8.5.1-eq3" tabindex="-1"></a>
[Equation 8.5.1.3](#theory-8.5.1-eq3) · A uniform hemisphere

$$
\begin{aligned}
F&=2\pi\int_0^1L(\mu)\,\mu\,d\mu\\
&=2\pi L\int_0^1\mu\,d\mu=\pi L .
\end{aligned}
$$

<a id="theory-8.5.1-p6"></a>
The factor is half of $2\pi$. If $L$ varies with angle, one reading times $\pi$ is only a guess.

</details>

<a id="theory-8.5.1-p7"></a>
Matter also emits light of its own. A flat black surface sends out $\pi$ times its Planck radiance, the brightness that its temperature alone gives it ([Equation 8.5.1.3](#theory-8.5.1-eq3)). At 300 K that is only about $7\times10^{-28}$ W m⁻² from 500 to 600 nm, so we leave emission out. In the thermal infrared it has to go in. There a particle emits, per steradian and per unit of wavelength, its absorption cross section times the Planck spectral radiance at its own temperature. That is an average for randomly oriented particles that have a plane of symmetry or come with equal numbers of their mirror images [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · §4.7, p. 98, Eq. 4.48 · Thermal emission from randomly oriented, mirror-symmetric particles.").

<a id="theory-8.5.1-p8"></a>
That leaves sunlight, direct and diffuse, with every stream in watts per horizontal square metre. A watt measures energy per second. A 500 nm photon carries 1.2 times the energy of a 600 nm photon, so chemistry driven by the number of photons needs a separate count. How do we find the energy that stayed?

<a id="theory-8.5.2"></a>
## 8.5.2 Layer flux balance and heating rates

<a id="theory-8.5.2-p1"></a>
Keep the depth at 0.5 and change what happens at each encounter. First let every encounter scatter. The beam still loses 46.5 W m⁻², and the layer gains no heat at all. Now let every encounter absorb. The beam loses the same 46.5, and all of it is heat.

| Power (W m⁻²) | Original layer | All scattering | All absorbing |
| --- | ---: | ---: | ---: |
| Direct light at the ground | 53.5 | 53.5 | 53.5 |
| Diffuse light at the ground | 15.4 | 22.4 | 0 |
| Light leaving the top | 16.7 | 24.1 | 0 |
| Absorbed in the layer | 14.4 | 0 | 46.5 |

<a id="theory-8.5.2-p2"></a>
The top row never changes. Loss from the beam is a poor guide to heat. Yet scattering can change the heat without absorbing anything itself. Keep the gas and particle absorption and take away only the scattering. The total depth drops to 0.10, and the heat falls from 14.4 to 11.8 W m⁻². In this layer, scattered light takes longer, slanted paths and meets the absorbers more often. In a deep layer the opposite can win, because scattering turns light back out before it is absorbed.

<a id="theory-8.5.2-p22"></a>
Even in this same layer, a low Sun can reverse the effect. Put the Sun about 78.5° from vertical, with $\mu_0=0.2$. To compare equal amounts of incoming light, raise the direct irradiance facing the beam to $100/0.2=500$ W m⁻². Each horizontal square metre at the top still receives 100 W. The beam now travels five times the thickness of the layer. With the absorbers alone, it crosses a slant depth of $0.10/0.2=0.5$ and deposits 39.35 W m⁻². Put the scattering back and the heat falls to 28.30. Scattering can send a ray along a steeper path, up or down, so it leaves the layer sooner than the slanting beam would. Now return to the higher Sun.

### Most of the scattered light gets out

<a id="theory-8.5.2-p3"></a>
The original layer has a [single-scattering albedo](cross-sections.md#theory-8.1.3-p20) of 0.8. Of the light that meets matter, 80% is scattered and 20% is absorbed. At the first encounter 9.3 W m⁻² becomes heat and 37.2 is scattered. Some of that leaves at once, and 16.5 meets matter again. Is it absorbed? Follow it and see.

| Encounter | Light that meets matter | Meets matter again |
| --- | ---: | ---: |
| First | 46.47 | 16.46 |
| Second | 16.46 | 5.88 |
| Third | 5.88 | 2.10 |

<a id="theory-8.5.2-p18"></a>
Each encounter hands on less light than the one before. The rest is absorbed or leaves.

| Encounter | Absorbed | Leaves the top | Reaches the ground |
| --- | ---: | ---: | ---: |
| First | 9.29 | 10.93 | 9.79 |
| Second | 3.29 | 3.72 | 3.57 |
| Third | 1.18 | 1.31 | 1.29 |
| All later | 0.66 | 0.73 | 0.72 |
| Total | 14.42 | 16.68 | 15.37 |

<a id="theory-8.5.2-p17"></a>
Both tables are in W m⁻², and rounding can shift a sum by 0.01. The derivation *Count every encounter* shows how to [calculate them](#theory-8.5.2-p11). Call the whole 16.5 absorbed and you would report 79% too much heat. Stop after the first encounter and you would report 36% too little.

### Net flux at both faces gives the heat

<a id="theory-8.5.2-p4"></a>
You can get the total without following any encounter. Take the net flux $F_{\mathrm{net}}$, all the downward light, direct and diffuse, minus the upward light, at the top and bottom faces of the layer. With no emission, whatever enters and fails to leave was absorbed. The power $A$ absorbed by the layer is

<a id="theory-8.5.2-eq1"></a>
[Equation 8.5.2.1](#theory-8.5.2-eq1)

$$
\begin{aligned}
F_{\mathrm{net}}&=F_{\mathrm{dir}}+F_{\mathrm{down}}-F_{\mathrm{up}},\\
A&=F_{\mathrm{net}}(\mathrm{top})-F_{\mathrm{net}}(\mathrm{bottom}).
\end{aligned}
$$

<a id="theory-8.5.2-p5"></a>
At the top this is $100-16.7=83.3$. The bottom of the original layer is the black ground, where it is $53.5+15.4=68.9$. The difference is 14.4 W m⁻². For a layer higher up, or a slice of this one, use its own two faces and count the light coming up through the lower one. Net flux is positive downward here and on our page about [real columns](spectral-transport.md#energy-absorbed-in-each-layer). Wallace and Hobbs count upward flux as positive [[9]](#wh "Wallace & Hobbs (2006) · p. 138, Eq. 4.52 · Heating follows the decrease of net upward flux with height."). With that convention subtract the top value from the bottom value. The layer still absorbs $(-68.9)-(-83.3)=14.4$ W m⁻². Mishchenko and colleagues derive the local version for particles, in which the net flux loses exactly what they absorb and stays constant if they absorb nothing [[1]](#m06 "Mishchenko, Travis & Lacis (2006) · §8.13, pp. 208–209, Eqs. 8.13.3–8.13.5 · Net flux, its loss by absorption, and no loss without absorption."). We add the gas, which removes light in the same way.

<a id="theory-8.5.2-p20"></a>
The balance is exact when the fluxes are. With measured fluxes, the heat is a small difference between large numbers. Suppose the errors in the four fluxes above are independent, each with a standard deviation of 2% of its flux. Adding the four variances and taking the square root gives a standard deviation of about 2.3 W m⁻² in the heat.

<a id="theory-8.5.2-p21"></a>
Why does scattering drop out? Radiative transfer keeps an account along every ray. The direct beam only loses light. Every other ray loses light to extinction and gains light scattered into its direction. Add up all directions, and what scattering takes from one ray it gives to another. Only absorption is left. The derivation *Scattering cancels and absorption stays* writes this account as [Equation 8.5.2.2](#theory-8.5.2-eq2).

<details class="theory-proof">
<summary>Show full derivation · Scattering cancels and absorption stays</summary>

<a id="theory-8.5.2-p6"></a>
Follow diffuse radiance $L(\tau,\mathbf{s})$ travelling in direction $\mathbf{s}$. Extinction takes some away. Scattering from every other direction $\mathbf{s}'$, and from the beam’s direction $\mathbf{s}_0$, puts some back. Let $\omega$ be the single-scattering albedo, the scattered share of the light that meets matter. In [Section 8.1](cross-sections.md) that letter was an angular frequency. Here $\omega=0.40/0.50=0.8$. Let $p$ be the [phase function of Section 8.4](phase-functions.md#theory-8.4.1-p3), in sr⁻¹, whose integral over all directions is 1. The light scattered into $\mathbf{s}$, per unit of optical depth, is $S$.

<a id="theory-8.5.2-eq2" tabindex="-1"></a>
[Equation 8.5.2.2](#theory-8.5.2-eq2) · Loss and gain of diffuse light

$$
\begin{aligned}
S(\tau,\mathbf{s})&=\omega\int_{4\pi}p(\mathbf{s},\mathbf{s}')\,L(\tau,\mathbf{s}')\,d\Omega'\\
&\quad+\omega\,p(\mathbf{s},\mathbf{s}_0)\,E_0e^{-\tau/\mu_0},\\
\mu\frac{dL}{d\tau}&=-L+S\quad\text{(going down)},\\
-\mu\frac{dL}{d\tau}&=-L+S\quad\text{(going up)}.
\end{aligned}
$$

<a id="theory-8.5.2-p7"></a>
The factor $\mu$ appears because a slanted ray crosses more matter for each step down. No diffuse light enters at the top, and black ground sends none up at the bottom. The integral lets light scatter again and again. Pages that use a phase function averaging 1, such as [spectral transport](spectral-transport.md#transport-of-scattered-light), write $\omega/(4\pi)$ in front.

<a id="theory-8.5.2-p8"></a>
Integrate the last two lines over their own hemispheres and add them. By [Equation 8.5.1.2](#theory-8.5.1-eq2) the left side becomes the change in $F_{\mathrm{down}}-F_{\mathrm{up}}$. On the right, $p$ integrates to 1. Let $\Phi$ be the light from every direction added with no cosine, $\Phi=E_0e^{-\tau/\mu_0}+\int_{4\pi}L\,d\Omega$.

<a id="theory-8.5.2-eq3" tabindex="-1"></a>
[Equation 8.5.2.3](#theory-8.5.2-eq3) · Add the diffuse light and the beam

$$
\begin{aligned}
\frac{d}{d\tau}\left(F_{\mathrm{down}}-F_{\mathrm{up}}\right)&=-\int_{4\pi}L\,d\Omega+\omega\Phi,\\
\frac{dF_{\mathrm{dir}}}{d\tau}&=-E_0e^{-\tau/\mu_0},\\
\frac{dF_{\mathrm{net}}}{d\tau}&=-(1-\omega)\,\Phi .
\end{aligned}
$$

<a id="theory-8.5.2-p9"></a>
The third line is the sum of the first two. Integrate it from the top to the bottom and you recover [Equation 8.5.2.1](#theory-8.5.2-eq1), with $A=(1-\omega)\int\Phi\,d\tau$. Set $\omega=1$ and nothing is absorbed, however often the light scatters. When $\omega<1$, scattering still matters because it changes $\Phi$. Under the higher Sun, scattering raised the heat in the original layer. Under that same Sun, with an absorption depth of 1, adding a scattering depth of 4 lowers the heat from 71.35 to 66.07 W m⁻².

<a id="theory-8.5.2-p10"></a>
At each depth the gas and particles see the same $\Phi$, so they share the heat in proportion to their absorption depths. Here the gas and the particles take 7.2 W m⁻² each. Remove the particles and the heat falls by 8.4, more than their 7.2, because the gas then meets less scattered light.

</details>

<details class="theory-proof">
<summary>Show full derivation · Count every encounter</summary>

<a id="theory-8.5.2-p11"></a>
Let $C_k$ be the power, per horizontal square metre, that meets matter for the $k$th time. A share $1-\omega$ is absorbed. The scattered share leaves the top as $U_k$, reaches the ground as $G_k$, or meets matter again.

<a id="theory-8.5.2-eq4" tabindex="-1"></a>
[Equation 8.5.2.4](#theory-8.5.2-eq4) · One encounter to the next

$$
\begin{aligned}
C_1&=\mu_0E_0\left(1-e^{-\tau_{\mathrm{base}}/\mu_0}\right),\\
C_{k+1}&=\omega C_k-U_k-G_k .
\end{aligned}
$$

<a id="theory-8.5.2-p12"></a>
Here $\tau_{\mathrm{base}}=0.5$ is the depth of the whole layer. To find $U_k$ and $G_k$, split $S$ in [Equation 8.5.2.2](#theory-8.5.2-eq2) by encounter. The beam term is $S_1$. Our scattering is isotropic, so $S_1=\omega E_0e^{-\tau/\mu_0}/(4\pi)$ and every later $S_k$ depends on depth alone. Add $S_k$ along each ray, dimmed on the way, to get the radiance $L_k$ that has scattered $k$ times. Its fluxes at the two edges are the exits.

<a id="theory-8.5.2-eq5" tabindex="-1"></a>
[Equation 8.5.2.5](#theory-8.5.2-eq5) · Exits after encounter $k$ and the source for the next

$$
\begin{aligned}
L_k^{\mathrm{up}}(\tau,\mu)&=\int_{\tau}^{\tau_{\mathrm{base}}}S_k(\tau')\,e^{-(\tau'-\tau)/\mu}\,\frac{d\tau'}{\mu},\\
L_k^{\mathrm{down}}(\tau,\mu)&=\int_0^{\tau}S_k(\tau')\,e^{-(\tau-\tau')/\mu}\,\frac{d\tau'}{\mu},\\
U_k&=2\pi\int_0^1L_k^{\mathrm{up}}(0,\mu)\,\mu\,d\mu,\\
G_k&=2\pi\int_0^1L_k^{\mathrm{down}}(\tau_{\mathrm{base}},\mu)\,\mu\,d\mu,\\
S_{k+1}(\tau)&=\frac{\omega}{2}\int_0^1\left(L_k^{\mathrm{up}}+L_k^{\mathrm{down}}\right)d\mu .
\end{aligned}
$$

<a id="theory-8.5.2-p19"></a>
Start with $S_1$ and evaluate the integrals on a grid of depths and angles. The first encounter gives $U_1=10.93$ and $G_1=9.79$ W m⁻². The last line supplies $S_2$, and the same steps give the later rows of [both tables](#theory-8.5.2-p3). Does the light run out? Half of all directions have a cosine of at least 1/2, up or down. Along any of them the way out crosses at most $2\tau_{\mathrm{base}}$. So wherever light scatters in this finite layer, at least a share $\tfrac12e^{-2\tau_{\mathrm{base}}}$ of it leaves without meeting matter again. Now add the balance over all $k$.

<a id="theory-8.5.2-eq6" tabindex="-1"></a>
[Equation 8.5.2.6](#theory-8.5.2-eq6) · Every watt that left the beam

$$
\begin{aligned}
C_{k+1}&\le\omega\left(1-\tfrac12e^{-2\tau_{\mathrm{base}}}\right)C_k\quad\Rightarrow\quad C_k\to0,\\
C_1&=(1-\omega)\sum_kC_k+\sum_kU_k+\sum_kG_k\\
&=A+F_{\mathrm{up}}(\mathrm{top})+F_{\mathrm{down}}(\mathrm{ground}).
\end{aligned}
$$

<a id="theory-8.5.2-p13"></a>
The leftover shrinks to nothing, even when $\omega=1$, so the sums are complete. They give $46.5=14.4+16.7+15.4$ to rounding. The first sum is heat. The other two are light that is still light.

</details>

### Turn watts into warming

<a id="theory-8.5.2-p14"></a>
How fast would 14.4 W m⁻² warm this air? Assume that the particles pass their heat to the air at once and that nothing else heats, cools or mixes it. Divide the absorbed power by the heat capacity of the air beneath each square metre [[3]](#cm19 "Črnivec & Mayer (2019) · §2.2, p. 8085, Eq. 2 and the next paragraph · Layer heating rate from absorbed flux, air density, heat capacity and thickness."),

<a id="theory-8.5.2-eq7"></a>
[Equation 8.5.2.7](#theory-8.5.2-eq7)

$$
\frac{\Delta T}{\Delta t}=\frac{A}{\rho\,c_p\,h}.
$$

<a id="theory-8.5.2-p16"></a>
Here $T$ is the layer’s mean temperature, $t$ is time and $h=1000$ m is the thickness. We take a uniform density $\rho=1.2$ kg m⁻³ and the [heat capacity of dry air at constant pressure](../thermodynamics/hydrostatic-balance.md#theory-1.4.2-p2), $c_p=1005$ J kg⁻¹ K⁻¹. The result is $1.195\times10^{-5}$ K s⁻¹. Multiply by 86,400 s and it is 1.03 K per day. Read that as 24 hours of this constant light. The real Sun sets, and real air mixes and radiates, so this is no forecast. At a single height $z$, measured upward, the rate is $(dF_{\mathrm{net}}/dz)/(\rho c_p)$. It is positive where the net downward flux grows with height, because more then enters a slice from above than leaves below.

<a id="theory-8.5.2-p15"></a>
To find the heat, we had to add up light in every direction at both faces. In a [two-layer spectral example](spectral-transport.md#locate-absorption-within-the-column), divide each layer’s share per unit area by its thickness to find the absorbed power per unit volume at that wavelength. A satellite sees one direction from one side. What does it miss?

<a id="theory-8.5.3"></a>
## 8.5.3 Directional radiance and remote sensing

<a id="theory-8.5.3-p1"></a>
Look straight down at the original layer and the radiance is 3.68 W m⁻² sr⁻¹. Tilt the view to 60° from vertical and it is 6.02. The slanted line of sight crosses more of the lit layer, so it gathers more scattered light. Multiply either reading by $\pi$ to guess the upward flux and you get 11.6 or 18.9 W m⁻². The true value is 16.7. The factor $\pi$ is right only when the light leaves [equally bright in every direction](surface-and-sensor.md#flux-and-directional-reflectance), and this light does not.

<a id="theory-8.5.3-p2"></a>
To predict a reading, follow a ray toward the sensor. As it crosses a little optical depth, it loses light by extinction and gains light scattered into its direction. We call the gain $S$. Add up the gain from every depth, weakened by the matter it crosses on its way out. For a view with cosine $\mu$ over black ground,

<a id="theory-8.5.3-eq1"></a>
[Equation 8.5.3.1](#theory-8.5.3-eq1)

$$
L_{\mathrm{top}}(\mu)=\int_0^{\tau_{\mathrm{base}}}S(\tau,\mathbf{s})\,e^{-\tau/\mu}\,\frac{d\tau}{\mu}.
$$

<a id="theory-8.5.3-p3"></a>
Here $S(\tau,\mathbf{s})$ is the light scattered into the view direction $\mathbf{s}$ per unit of optical depth, from every encounter, and $\tau_{\mathrm{base}}=0.5$ is the depth of the whole layer. Light scattered exactly once can be added by hand. It gives 2.39 straight down and 3.93 at 60°, about 65% of each reading. The rest has scattered at least twice.

<details class="theory-proof">
<summary>Show full derivation · Add the once-scattered light</summary>

<a id="theory-8.5.3-p4"></a>
Take the upward line of [Equation 8.5.2.2](#theory-8.5.2-eq2) and multiply it by $e^{-\tau/\mu}/\mu$. The two terms in $L$ become the derivative of a product. Integrate from the top to the ground, where no light comes up.

<a id="theory-8.5.3-eq2" tabindex="-1"></a>
[Equation 8.5.3.2](#theory-8.5.3-eq2) · From the source to the view

$$
\begin{aligned}
-\frac{d}{d\tau}\left(L\,e^{-\tau/\mu}\right)&=\frac{S}{\mu}\,e^{-\tau/\mu},\\
L(0)-L(\tau_{\mathrm{base}})\,e^{-\tau_{\mathrm{base}}/\mu}&=\int_0^{\tau_{\mathrm{base}}}S\,e^{-\tau/\mu}\,\frac{d\tau}{\mu}.
\end{aligned}
$$

<a id="theory-8.5.3-p5"></a>
The ground term vanishes and [Equation 8.5.3.1](#theory-8.5.3-eq1) remains. For the first scattering, keep only the beam term $S_1=\omega\,p\,E_0e^{-\tau/\mu_0}$. The light crosses an optical depth $\tau/\mu_0$ on the way in and $\tau/\mu$ on the way out. The two attenuation factors, $e^{-\tau/\mu_0}$ and $e^{-\tau/\mu}$, multiply.

<a id="theory-8.5.3-eq3" tabindex="-1"></a>
[Equation 8.5.3.3](#theory-8.5.3-eq3) · Exactly one scattering

$$
\begin{aligned}
L_1(\mu)&=\frac{\omega\,p\,E_0}{\mu}\int_0^{\tau_{\mathrm{base}}}e^{-\tau(1/\mu+1/\mu_0)}\,d\tau\\
&=\omega\,p\,E_0\,\frac{\mu_0}{\mu+\mu_0}\left[1-e^{-\tau_{\mathrm{base}}(1/\mu+1/\mu_0)}\right].
\end{aligned}
$$

<a id="theory-8.5.3-p6"></a>
Put in $\omega=0.8$, $p=1/(4\pi)$, $E_0=125$ and $\mu_0=0.8$. At $\mu=1$ the result is 2.389 and at $\mu=0.5$ it is 3.933 W m⁻² sr⁻¹. When the slant depths $\tau_{\mathrm{base}}/\mu$ and $\tau_{\mathrm{base}}/\mu_0$ are both far below 1, the bracket is close to $\tau_{\mathrm{base}}(1/\mu+1/\mu_0)$, and $L_1$ approaches $\omega\,p\,E_0\,\tau_{\mathrm{base}}/\mu$. Doubling a thin layer doubles its brightness. Ours is too deep for that shortcut.

</details>

### Same view, different heat

<a id="theory-8.5.3-p7"></a>
Now swap in a layer that absorbs nothing, over the same black ground. The all-scattering layer of [Section 8.5.2](#theory-8.5.2-p1) will not do. At a depth of 0.5 it reads 5.33 from overhead, which is too bright. Make it shallower. At a depth of about 0.3402 it reads 3.68, the same as the original. Predict what else will match.

| Over black ground | Original, depth 0.5 | Lossless, depth 0.3402 |
| --- | ---: | ---: |
| Radiance seen from overhead (W m⁻² sr⁻¹) | 3.68 | 3.68 |
| Radiance at 60° (W m⁻² sr⁻¹) | 6.02 | 6.35 |
| Light leaving the top (W m⁻²) | 16.7 | 17.7 |
| Light reaching the ground, direct and diffuse (W m⁻²) | 68.9 | 82.3 |
| Absorbed in the layer (W m⁻²) | 14.4 | 0 |

<a id="theory-8.5.3-p8"></a>
Every other row differs. In [Figure 8.5.3.1](#theory-8.5.3-fig1), start at the diamond on the left, where the curves meet. Follow them to 60° and the lossless layer is 5.5% brighter. The match holds for this Sun. Lower the Sun and you need another depth. Our scattering is isotropic, so only the tilt of the view matters. With real particles, the compass direction of the view relative to the Sun can matter too. A real sensor also has to be calibrated, and it [weights the wavelengths it receives](surface-and-sensor.md#what-an-instrument-records).

<a id="theory-8.5.3-fig1"></a>
![Two panels. Above, radiance leaving the top of two layers rises with view angle from vertical, from 0° to 75°. Looking straight down, both read 3.68 W m⁻² sr⁻¹. The curves then separate. At 60°, enlarged in an inset, the absorbing layer (solid line) reads 6.02 and the lossless layer (dashed line) reads 6.35. Below, a bar shows that the absorbing layer absorbs 14.4 W m⁻². The lossless layer absorbs none.](../../images/radiative-transfer/views.svg)

[Figure 8.5.3.1](#theory-8.5.3-fig1) · Calculated 500–600 nm radiance leaving the top of two uniform layers over black ground. In each case 100 W m⁻² of sunlight arrives on a horizontal surface, with the Sun 36.9° from vertical, and scattering is isotropic. The absorbing layer has vertical optical depth 0.5 and scatters 80% of the light it intercepts. The lossless layer’s depth, about 0.3402, was solved for so that the two overhead readings match. The outlined, shaded patch marks the region enlarged in the inset, whose vertical axis does not start at zero.

### A second view still needs a model

<a id="theory-8.5.3-p20"></a>
The second view picks between these two layers only because we know everything else about them. Suppose instead that the ground reflects 2% of the light, equally brightly in all directions. A layer of depth 0.316728 that scatters 96.0925% of the light it intercepts then reads 3.68 and 6.02, the same as the original to two decimal places at both angles. It absorbs only 1.95 W m⁻², not 14.4. A third view can test this rival. At 75° the original reads 8.37 and the rival 8.89. More views can rule out more layers, but each one still needs a model to turn brightness into heat. From the ground, [views close to the Sun](../measurements/sun-photometers.md#theory-10.26.2) can separate particle columns that dim the beam equally. Net flux at both faces gives the heat directly.

### Calculate the layers yourself

<a id="theory-8.5.3-p9"></a>
This program solves the first layer, with every order of scattering included. The gas and the particles are mixed evenly, so one depth and one scattered share describe them together. It uses the same optical properties across the whole band. Keep both wavelength endpoints so the integral covers all 100 nm. The solver leaves out thermal emission, so keep it to sunlight. Particula works per metre of wavelength, so 1.25 W m⁻² nm⁻¹ goes in as $1.25\times10^9$.

```python
import numpy as np
from particula.optics.column import SpectralColumn
from particula.optics.radiative_transfer import solve_shortwave
from particula.optics.solar import SolarInput
from particula.optics.surface import lambertian_surface

vertical_depth = 0.5
scattered_share = 0.8  # of the light that meets matter
layer_thickness = 1000.0  # m

band_edges = np.array([500e-9, 600e-9])  # m
sun = SolarInput(
    band_edges,
    0.8,  # cosine of the Sun's angle from vertical
    direct_normal=1.25e9,  # W/m² per metre of wavelength
    diffuse_horizontal=0.0,
)
layer = SpectralColumn(
    band_edges,
    [1000.0, 1000.0 - layer_thickness],  # top and bottom, m
    optical_depth=np.full((1, 2), vertical_depth),
    single_scattering_albedo=np.full((1, 2), scattered_share),
    phase_moments=np.ones((1, 2, 1)),  # equal light in every direction
)
black_ground = lambertian_surface(band_edges, 0.0)

radiance = {}
for view_angle in (0.0, 60.0):  # degrees from vertical
    light = solve_shortwave(
        layer,
        sun,
        black_ground,
        streams=32,
        view_zenith_deg=view_angle,
        fourier_order=0,  # enough for isotropic scattering
        delta_m=False,
    )
    radiance[view_angle] = light.integrate(light.radiance)

absorbed = light.integrate(light.absorption[0])  # W/m²
heat_capacity = 1.2 * 1005 * layer_thickness  # J/(m² K)
warming = absorbed / heat_capacity * 86400  # K per day of constant light

# The z prints a rounded -0.00 as 0.00. Larger negative values keep their sign.
print(f"up at top       {light.integrate(light.up[0]):z.2f} W/m²")
print(f"direct, ground  {light.integrate(light.direct_down[-1]):z.2f} W/m²")
print(f"diffuse, ground {light.integrate(light.diffuse_down[-1]):z.2f} W/m²")
print(f"absorbed        {absorbed:z.2f} W/m², {warming:z.2f} K/day")
print(f"radiance        {radiance[0.0]:z.2f} at 0°")
print(f"                {radiance[60.0]:z.2f} at 60°, W/(m² sr)")
```

<a id="theory-8.5.3-p10"></a>
It prints 16.68 up, 53.53 direct, 15.37 diffuse and 14.42 W m⁻² absorbed, a warming of 1.03 K per day, and radiances of 3.68 and 6.02. The fluxes do not depend on the view, so it does not matter that `absorbed` comes from the last angle. Now change the inputs. The ground is the second argument of `lambertian_surface`.

| Test | `vertical_depth` | `scattered_share` | Ground | Up at top (W m⁻²) | Absorbed (W m⁻²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.5 | 0.8 | 0.0 | 16.68 | 14.42 |
| All scattering | 0.5 | 1.0 | 0.0 | 24.09 | 0.00 |
| All absorbing | 0.5 | 0.0 | 0.0 | 0.00 | 46.47 |
| Scattering removed | 0.10 | 0.0 | 0.0 | 0.00 | 11.75 |
| Gas alone | 0.05 | 0.0 | 0.0 | 0.00 | 6.06 |
| Deep, absorption only | 1.0 | 0.0 | 0.0 | 0.00 | 71.35 |
| Deep, scattering added | 5.0 | 0.8 | 0.0 | 31.29 | 66.07 |
| Lossless match | 0.3401826713 | 1.0 | 0.0 | 17.67 | 0.00 |
| Match over 2% ground | 0.316728 | 0.960925 | 0.02 | 16.96 | 1.95 |
| Original, bright ground | 0.5 | 0.8 | 0.6 | 46.01 | 22.55 |
| Gas alone, bright ground | 0.05 | 0.0 | 0.6 | 51.28 | 11.14 |

<a id="theory-8.5.3-p23"></a>
To check the budget in any row, add the direct and diffuse light arriving at the ground and multiply by the share the ground keeps. Black ground keeps everything. Ground that reflects 60% keeps 40%. With the original layer above it, this bright surface takes $0.4(53.53+25.07)=31.44$ W m⁻². The reflected 47.16 goes back into the layer. Counting it again as an exit would count some light twice. The light leaving the top, the heat in the layer and the ground’s share add up to $46.01+22.55+31.44=100.00$ W m⁻².

<a id="theory-8.5.3-p24"></a>
To try the [low Sun](#theory-8.5.2-p22), return to black ground. Set the cosine in `SolarInput` to 0.2 and `direct_normal` to `5.0e9` for the same 100 W m⁻² of incoming light. Changing only the cosine would leave you with 25. Run the original row and the one with scattering removed. You should get 28.30 and 39.35 W m⁻² absorbed. Restore both solar inputs and rerun the original row with a depth of 0.5 and a scattered share of 0.8.

<a id="theory-8.5.3-p21"></a>
To find the matching layers yourself, first save the original `radiance[0.0]` and `radiance[60.0]` before rounding. For the lossless layer, set `scattered_share` to 1 and aim for the first reading. A depth of 0 reads too dark and 0.5 too bright, so keep halving that interval, keeping the half that brackets the target. For the 2% ground, solve for the depth and the scattered share together so that both readings match.

<a id="theory-8.5.3-p22"></a>
The solver finds absorption by subtracting net fluxes, so the budget closes by construction. The zeros for the lossless layers are a real test, because nothing in the subtraction forces them. With no scattering over black ground, you can check the heat by hand as $100(1-e^{-\tau_{\mathrm{base}}/0.8})$. These tests check the arithmetic. They say nothing about a real haze. The [solar flux guide](../../guide/optics/solar-flux.md) takes the solver to other surfaces and columns.

### Oxygen can hint at the height

<a id="theory-8.5.3-p11"></a>
More wavelengths can help. Oxygen is mixed through the whole atmosphere, unlike the gas in our invented layer, which stays with the haze. It absorbs strongly at some wavelengths near 760 nm and weakly at others, so some of the light comes from high in the air and some from near the ground [[4]](#col "Colosimo et al. (2016) · p. 1889 · Strong oxygen lines see high air and weak ones reach lower."). Colosimo and colleagues tested the idea with simulated spectra. In one example, with the Sun at 45° and the view 30° from straight down, the retrieval was most sensitive to aerosol extinction between 2 and 5 km [[4]](#col "Colosimo et al. (2016) · p. 1895, Fig. 3 and Eqs. 11–12 · Simulated averaging kernels, most sensitive to extinction at 2–5 km."). They used a one-step linear calculation with the other inputs taken as known, and they say that it does not apply to retrievals from real data [[4]](#col "Colosimo et al. (2016) · p. 1894, §3 on the one-step retrieval · Linear information study, stated as not applicable to real data."). It shows what such a spectrum could reveal, not an observed profile.

<a id="theory-8.5.3-p12"></a>
Our calculations of heating and brightness rely on the same balance along each ray. Extinction takes light out and scattering puts light in ([Equation 8.5.2.2](#theory-8.5.2-eq2)). When can we trust it?

<a id="theory-8.5.4"></a>
## 8.5.4 Independent scattering and limits of scalar transport

<a id="theory-8.5.4-p1"></a>
Two ideas are easy to mix up. Scattering is independent when the particles are far apart and randomly placed, so each one scatters as if alone. Scattering is single when light rarely meets a second particle. The original layer needs the first. The first encounter table in [Section 8.5.2](#theory-8.5.2-p3) shows that the second fails, because 16.5 of the 37.2 W m⁻² scattered at the first encounter meets matter again. A sparse haze can still be deep.

<a id="theory-8.5.4-p2"></a>
Mishchenko and colleagues derive the transfer equation from electromagnetic theory for many particles in each other’s far field, at independent random positions, with the signal averaged over time [[1]](#m06 "Mishchenko, Travis & Lacis (2006) · §8.11, pp. 200–201 · Assumptions behind the transfer equation."). Near exact backscatter, waves that follow the same path in opposite directions interfere, and the equation leaves that out [[1]](#m06 "Mishchenko, Travis & Lacis (2006) · pp. 202–203 · Exact backscatter as an exception to the transfer equation."). Their equation also carries polarization. Ours is scalar, so it follows brightness alone.

<a id="theory-8.5.4-p3"></a>
How much can that cost? Light polarized by one scattering meets the next particle already polarized, as the side light in [Section 8.4](phase-functions.md#theory-8.4.4-p3) would lead you to expect. For layers of very small scatterers over black ground, with no absorption and a depth near 1, ignoring polarization changed the calculated reflected radiance by up to about 12% for the worst combination of Sun and view [[1]](#m06 "Mishchenko, Travis & Lacis (2006) · §13.1, pp. 324–328, Fig. 13.1.1 · Largest scalar radiance errors for Rayleigh layers, read from the figure."). That is the error in one view. Those layers absorb nothing, so the comparison leaves the error in heating unknown. The original layer avoids the question, because we defined its scattering so that brightness never depends on polarization.

| We assumed | It fails when | Then |
| --- | --- | --- |
| Sparse, randomly placed particles | Particles crowd together | Solve for the waves of the whole group |
| No polarization | You need an accurate view through small scatterers | Use a transfer equation for all four Stokes parameters |
| Flat, uniform layers | Clouds are broken or the Sun is near the horizon | Use a model with horizontal structure or a curved Earth |
| Black ground | The surface reflects | Add a [reflecting surface](surface-and-sensor.md) |
| No emission | The band is in the thermal infrared | Add emission at the temperatures of the gas and the particles |

<a id="theory-8.5.4-p4"></a>
Return to the original layer and let the ground reflect 60% of the light with equal radiance in all upward directions. Light then crosses the layer again on its way up, and absorption rises from 14.42 to 22.55 W m⁻². Take the particles away and keep the gas, and 51.28 W m⁻² leaves the top. Put them back and it is 46.01. Over this bright ground, adding the haze sends less light back up. Work out the [ground budget](#theory-8.5.3-p23) for both cases. The ground keeps 37.58 W m⁻² without the haze and 31.44 with it. The ground keeps 6.14 less and the layer absorbs 11.41 more, so 5.27 less leaves the top.

<a id="theory-8.5.4-p5"></a>
Even a perfect equation leaves one gap. Warming depends on how much air shares the heat, and a steady view of this layer does not show how thick it is. What if we send our own light and time its return?

<a id="theory-8.5.5"></a>
## 8.5.5 Active profiling with lidar and radar

<a id="theory-8.5.5-p1"></a>
Put the black ground back. Fire a very short laser pulse, at a wavelength in our band, straight down into the layer. Follow only the light that scatters once, which a receiver with a narrow view favours. It has to go out and come back, so the distance is half the travel time multiplied by the speed of light. If both edges are detected, the echoes from the top and bottom of the original 1000 m layer arrive 6.7 µs apart. The lossless layer’s echo lasts just as long, because it is equally thick. Timing tells you where matter is. How strong is the echo?

<a id="theory-8.5.5-p2"></a>
Let $r$ be the range, the distance from the instrument, and $P$ the power that returns from it. The factor $K$ holds the laser energy, receiver area and other instrument factors. We take the receiver to see the whole beam. The backscatter coefficient $\beta_{\mathrm{back}}$, in m⁻¹ sr⁻¹, is the share of light scattered straight back per metre and per steradian. We count only light that scatters once. The return is then [[5]](#caliop "CALIOP Level 1 algorithm document, PC-SCI-201 · §3.1.1, pp. 15–16, Eqs. 3.1–3.2 · Lidar equation with backscatter, two-way loss and range squared."),

<a id="theory-8.5.5-eq1"></a>
[Equation 8.5.5.1](#theory-8.5.5-eq1)

$$
P(r)=\frac{K}{r^2}\,\beta_{\mathrm{back}}(r)\,e^{-2\tau(r)} .
$$

<a id="theory-8.5.5-p3"></a>
Now $\tau(r)$ is the optical depth between the instrument and range $r$, crossed twice. Across the whole original layer the two-way factor is $e^{-1}=0.37$. The echo fades with depth even though the layer is uniform. The traces in the [knowledge graph](#theory-8.5-fig2) show $r^2P$, so their fade comes from this loss alone. The original layer also returns light that has scattered more than once. It can arrive later and blur the far edge. This equation and our echo lengths leave it out. To read a lidar record, [compare the equations for returned power and photon counts](../measurements/elastic-lidar.md#theory-10.27.1-p5) and check how much of the beam the receiver sees.

<details class="theory-proof">
<summary>Show full derivation · Out, back and spread</summary>

<a id="theory-8.5.5-p4"></a>
A fraction $e^{-\tau(r)}$ of the pulse survives the outward trip. Each metre there removes a share $\beta_{\mathrm{ext}}$ of what arrives, and $\omega=0.8$ of that is scattered. The [phase function](phase-functions.md#theory-8.4.1-p3) $p$, here $1/(4\pi)$ sr⁻¹, gives the part that goes straight back per steradian. A receiver of area $a$ covers $a/r^2$ steradians as seen from there. The same fraction survives the trip home.

<a id="theory-8.5.5-eq2" tabindex="-1"></a>
[Equation 8.5.5.2](#theory-8.5.5-eq2) · Multiply the steps

$$
\begin{aligned}
P&\propto e^{-\tau(r)}\cdot\beta_{\mathrm{back}}\cdot\frac{1}{r^2}\cdot e^{-\tau(r)},\\
\beta_{\mathrm{back}}&=\omega\,\beta_{\mathrm{ext}}\,p(180^\circ).
\end{aligned}
$$

<a id="theory-8.5.5-p5"></a>
Here $\beta_{\mathrm{ext}}$ is the [extinction coefficient](population-extinction.md#theory-8.3.1-p2), $5\times10^{-4}$ m⁻¹ in the original layer, so $\beta_{\mathrm{back}}=3.2\times10^{-5}$ m⁻¹ sr⁻¹. With no loss, $r^2P$ would be the same at every depth.

</details>

<a id="theory-8.5.5-p6"></a>
One echo strength holds two unknowns. A weak return can mean little backscatter there, or heavy loss on the way. A simple lidar must assume a link between the two. A high-spectral-resolution lidar measures a second profile, from air molecules, whose backscatter can be worked out from the air’s density [[6]](#hsrl "Bambha et al. (2025) · §1.2, p. 2 and §4.0, pp. 6–7 · Two unknowns, two measured profiles and the molecular reference."). The Atmospheric Radiation Measurement (ARM) instrument observes photon counts in 7.5 m steps. Backscatter and extinction are then derived from the counts, and extinction is the noisier of the two [[6]](#hsrl "Bambha et al. (2025) · §§2.1–2.2, p. 3 · Photon counts per 50 ns bin, with derived backscatter and extinction."). Neither one is a measurement of heat.

### Radar favours the big drops

<a id="theory-8.5.5-p9"></a>
Radar times its echoes in the same way, with waves millimetres to centimetres long. Drops far smaller than the wavelength scatter as [very small spheres](sphere-limits.md) do, so the echo grows as the sixth power of diameter. Let each cubic metre hold $N_j$ drops of diameter $D_j$. For one radar, with liquid water drops at the same range and no loss on the way, the echo is proportional to the reflectivity factor $Z$ [[7]](#bh "Bohren & Huffman (1983) · §14.4, pp. 454–455 · Radar backscatter and the sixth power of drop diameter."),

<a id="theory-8.5.5-eq3"></a>
[Equation 8.5.5.3](#theory-8.5.5-eq3)

$$
Z=\sum_jN_jD_j^6 .
$$

<a id="theory-8.5.5-p7"></a>
Double the diameter and one drop echoes like 64. A silent radar does not mean clean air. Under the same conditions, a cloud with 100 drops of 20 µm per cubic centimetre and one with 1.5625 drops of 40 µm give the same $Z$, while the first holds eight times as much water. A haze of 1000 water droplets of 0.5 µm per cubic centimetre returns about two billionths of either echo. The ARM cloud radar handbook shows observed echoes over time and height, and its more sensitive pulse reveals clouds that the other pulse misses [[8]](#kazr "Widener, Bharadwaj & Johnson (2012) · §5.2, pp. 8–9, Figs. 5–6 · Observed reflectivity with burst and chirp pulses."). The plotted reflectivity is calculated from received power, with a stated uncertainty of 3 dBZ [[8]](#kazr "Widener, Bharadwaj & Johnson (2012) · Table 3, p. 8 and §5.4, p. 10 · Reflectivity uncertainty and the radar range equation."), about a factor of two in $Z$. Like the lidar, the radar locates matter. It does not measure heat.

### The same heat in a quarter of the air

<a id="theory-8.5.5-p8"></a>
Test everything at once. Keep the black ground and the depth of 0.5. Move all the particles and all the absorbing gas of the original layer into the top 250 m, still evenly mixed, and leave perfectly transparent air below. This is the packed path of [Section 8.3](population-extinction.md#theory-8.3.3-p6) turned on its end. Before reading on, predict the budget, the view from above and the warming. Then set `layer_thickness = 250.0` and run the program.

| Quantity | Spread over 1000 m | Packed into 250 m |
| --- | ---: | ---: |
| Absorbed (W m⁻²) | 14.4 | 14.4 |
| Radiance seen from overhead (W m⁻² sr⁻¹) | 3.68 | 3.68 |
| Mean warming of the air that absorbs (K per day) | 1.03 | 4.13 |
| Lidar echo, scattered once (µs) | 6.7 | 1.7 |

<a id="theory-8.5.5-p10"></a>
Along each ray, loss and gain depend on optical depth. The total is still 0.5 with the same even mix, so the light at each optical depth is unchanged. The fluxes through the top and the ground stay the same, and so does every steady view from above. At a fixed height the light can change. At 750 m above the ground, the direct beam falls from 85.5 to 53.5 W m⁻², because the whole layer now lies overhead. The same 14.4 W m⁻² goes into a quarter of the air. At the same air density, that air warms four times as fast on average. Averaged over the full kilometre, the rate is still 1.03. All this holds in our band, where the air below is transparent and the absorbing gas moves with the particles. There the satellite’s steady view cannot see the move. The pulse can.

### Heat needs both faces, warming needs the air

> Light missing from the beam can reach the ground, leave through the top or become heat. Without emission, the heat is the net flux entering the layer minus the net flux leaving it. One view gives neither flux. To turn heat into warming, you also need to know how much air shares it.

<a id="theory-8.5.5-p11"></a>
So the satellite’s 3.68 could not tell us how much heat stayed behind. A lossless layer gives the same reading. [Section 8.1](cross-sections.md#theory-8.1-p1) began with a sphere that dimmed a beam without absorbing anything, and a whole layer can do the same. Our numbers belong to one invented layer in one band under a steady Sun. Now take the particles out and leave the air and gas. Over black ground, the particles sent more sunlight back to space. Over ground that reflects 60%, they sent back less. What decides which way it goes? [Section 9.1](../climate/aerosol-radiative-effects.md#theory-9.1-p1) compares the column with and without haze.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="m06"></a>
[1] Michael I. Mishchenko, Larry D. Travis and Andrew A. Lacis (2006). *Multiple Scattering of Light by Particles*. Cambridge University Press. ISBN 9780521834902. [Authors’ electronic edition at NASA GISS](https://www.giss.nasa.gov/staff/mmishchenko/books/Book3.pdf). Checked with the [errata of 2008](https://www.giss.nasa.gov/staff/mmishchenko/books/book_3_errata.pdf). §8.11, pp. 200–203. §8.12, pp. 207–208. §8.13, pp. 208–209, Eqs. 8.13.3–8.13.5. §13.1, pp. 324–328, Fig. 13.1.1. Return to [the two measures](#theory-8.5.1-p4), [net flux](#theory-8.5.2-p5), [the assumptions](#theory-8.5.4-p2) or [polarization](#theory-8.5.4-p3).

<a id="mtl"></a>
[2] Michael I. Mishchenko, Larry D. Travis and Andrew A. Lacis (2002). *Scattering, Absorption, and Emission of Light by Small Particles*. Cambridge University Press. ISBN 9780521782524. [Authors’ electronic edition at NASA GISS](https://www.giss.nasa.gov/pubs/books/2002_Mishchenko_mi06300n/). Checked in the third electronic release, which keeps the printed page numbers. §4.7, p. 98, Eq. 4.48. [Return to thermal emission](#theory-8.5.1-p7).

<a id="cm19"></a>
[3] Nina Črnivec and Bernhard Mayer (2019). Quantifying the bias of radiative heating rates in numerical weather prediction models for shallow cumulus clouds. *Atmospheric Chemistry and Physics* 19, 8083–8100. [doi:10.5194/acp-19-8083-2019](https://doi.org/10.5194/acp-19-8083-2019). §2.2, p. 8085, Eq. 2. We use only the energy balance. [Return to the heating rate](#theory-8.5.2-p14).

<a id="col"></a>
[4] Santo Fedele Colosimo, Vijay Natraj, Stanley P. Sander and Jochen Stutz (2016). A sensitivity study on the retrieval of aerosol vertical profiles using the oxygen A-band. *Atmospheric Measurement Techniques* 9, 1889–1905. [doi:10.5194/amt-9-1889-2016](https://doi.org/10.5194/amt-9-1889-2016). P. 1889. §3, p. 1894. P. 1895, Fig. 3 and Eqs. 11–12. [Return to the simulated spectra](#theory-8.5.3-p11).

<a id="caliop"></a>
[5] Chris A. Hostetler, Zhaoyan Liu, John Reagan and coauthors (2006). CALIOP Algorithm Theoretical Basis Document, Level 1. NASA PC-SCI-201, Release 1.0, distributed again in 2025. [Copy at NASA](https://ntrs.nasa.gov/api/citations/20250006623/downloads/PC-SCI-201-Calibration_rev01a.pdf). §3.1.1, pp. 15–16, Eqs. 3.1–3.2. [Return to the lidar equation](#theory-8.5.5-p2).

<a id="hsrl"></a>
[6] R. Bambha, I. Razenkov, J. Garcia and E. Eloranta (2025). *High-Spectral-Resolution Lidar (HSRL) Instrument Handbook*. DOE/SC-ARM-TR-157. [Copy at ARM](https://www.arm.gov/publications/tech_reports/handbooks/hsrl_handbook.pdf). §1.2, p. 2. §§2.1–2.2, p. 3. §4.0, pp. 6–7. [Return to the two unknowns](#theory-8.5.5-p6).

<a id="bh"></a>
[7] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pages refer to the 1998 paperback edition, Wiley-VCH printing, ISBN 9780471293408. §14.4, pp. 454–455. [Return to the radar echo](#theory-8.5.5-p9).

<a id="kazr"></a>
[8] K. Widener, N. Bharadwaj and K. Johnson (2012). *Ka-Band ARM Zenith Radar (KAZR) Handbook*. DOE/SC-ARM/TR-106. [Copy at OSTI](https://www.osti.gov/servlets/purl/1035855). §§5.1–5.2, pp. 8–9, Table 3 and Figs. 5–6. §5.4, p. 10. [Return to the observed echoes](#theory-8.5.5-p7).

<a id="wh"></a>
[9] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). P. 138, Eq. 4.52. Return to [the flux convention](#theory-8.5.2-p5).
