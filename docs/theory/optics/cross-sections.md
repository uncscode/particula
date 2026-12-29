---
theorySection: true
theorySymbols:
  E: local-electric-field@theory-8.1.1-p2
  z: local-path-length@theory-8.1.1-p2
  t: local-time@theory-8.1.1-p2
  ω: local-angular-frequency@theory-8.1.1-p2
  c: local-light-speed@theory-8.1.1-p2
  i: local-imaginary-unit@theory-8.1.1-p2
  m: local-complex-index@theory-8.1.1-p2
  n: local-real-index@theory-8.1.1-p1
  k: local-imaginary-index@theory-8.1.1-p1
  λ: local-vacuum-wavelength@theory-8.1.1-p1
  π: local-circle-constant@theory-8.1.1-p3
  I: local-irradiance@theory-8.1.1-p3
  α: local-bulk-absorption@theory-8.1.1-p3
  C: local-cross-section@theory-8.1.2-p1
  W: local-optical-power@theory-8.1.2-p1
  D: diameter@theory-8.1.2-p2
  G: local-projected-area@theory-8.1.2-p2
  Q: local-efficiency@theory-8.1.2-p2
  A: local-enclosing-surface@theory-8.1.3-p4
  S: local-outward-energy-flux@theory-8.1.3-p4
description: See why a sphere that absorbs nothing still dims a beam, convert efficiencies to areas and find out how added absorption can reduce extinction.
---

# 8.1 Optical constants, efficiencies and cross sections

<a id="theory-8.1"></a>
<a id="theory-8.1-fig1"></a>
![Two identical light beams travel toward a direct-beam gauge. With no sphere, the gauge is full. With a lossless sphere in the beam, light scatters in other directions and the gauge reads lower. Absorption is zero.](../../images/optical-cross-sections/toc.svg)

<a id="theory-8.1-p1"></a>
How can a sphere that absorbs nothing dim a beam of light? It scatters some of the light into other directions, and a detector that accepts only the direct beam reads less. In our synthetic example, a plane wave with a vacuum wavelength of 550 nm meets one uniform, nonmagnetic sphere, 500 nm across. The sphere is lossless, meaning that it absorbs nothing. Its refractive index, which says how much a material slows the wave’s advancing phase, is 1.5 in surroundings of index 1. The sphere removes as much power as falls on 3.32 times its own projected area, and all of that power leaves as scattered light. Now let the material absorb a little. The sphere takes up some of the light, yet the beam dims slightly less than before. Many such spheres make a haze, and haze dims the sunlight that [heats the ground](../dynamics/surface-contrasts.md#theory-7.5.1-p1).

## Knowledge graph

<a id="theory-8.1-fig2"></a>
![Extinction is one region holding two parts, scattering plus absorption. Index contrast causes scattering. Material loss creates absorption and also changes scattering. Extinction lowers the reading of a detector in line with the beam. A wide opening catches some scattered light, which raises the reading. Bars compare one 500 nm sphere in 550 nm light. Without loss, scattering efficiency is 3.325 and absorption is zero. When the imaginary index k, which measures material loss, rises to 0.05, scattering is 2.546 and absorption is 0.548, so the total falls to 3.094.](../../images/optical-cross-sections/graph.svg)

<a id="theory-8.1-p2"></a>
Start at the detector and ask why it reads less. Extinction, the light removed from the beam, has two parts. A sphere scatters light when its refractive index differs from that of its surroundings, and it absorbs light when its material is lossy. The arrow from scattering back to the detector is a warning about the instrument. A wide opening catches some scattered light, which raises the reading and hides part of the extinction.

<a id="theory-8.1-p3"></a>
Now start at material loss, measured by the imaginary refractive index $k$. A lossless material has $k=0$. Raising $k$ creates absorption, but it changes scattering too. The bars compare two versions of our sphere, both with a real index of 1.5. At $k=0.05$ the scattered and absorbed parts are 2.546 and 0.548 times the sphere’s projected area. Together they make 3.094, down from 3.325 without loss. To see why both parts respond, we first need to say what loss does to a wave.

<a id="theory-8.1.1"></a>
## 8.1.1 What material loss does to a wave

<a id="theory-8.1.1-p1"></a>
Forget the sphere for a moment and follow a single wave travelling through a large, uniform block of the same material. Start just inside the front face and ignore reflections from both faces. Two dimensionless numbers describe this passive material at each wavelength. The real refractive index $n>0$ sets how quickly the phase advances. The imaginary index $k\geq0$ sets how quickly the wave fades [[1]](#bh "Bohren & Huffman (1983) · §2.6, p. 27, Eqs. 2.47–2.48 · Real and imaginary parts of the refractive index."). Both are parts of the absolute index, which compares the material with vacuum whatever surrounds it. They therefore go with $\lambda_0$, the wavelength in vacuum, in metres.

<a id="theory-8.1.1-p2"></a>
Let $z$ be the distance travelled in metres, with $z=0$ just inside the block, and let $t$ be the time in seconds. The physical electric field is the real part of a complex field $E$ in V m⁻¹, with peak value $E_0$ at $z=0$. It oscillates at angular frequency $\omega$ in rad s⁻¹. We write its time factor as $\exp(-i\omega t)$, where $i^2=-1$ [[1]](#bh "Bohren & Huffman (1983) · §2.2, p. 14, Eq. 2.11 · Choice of the time factor exp(−iωt)."). With that choice, a material that absorbs has the complex index $m=n+ik$ with positive $k$. If $c$ is the speed of light in vacuum in m s⁻¹, one expression holds both the oscillation and the fading,

<a id="theory-8.1.1-eq1"></a>
[Equation 8.1.1.1](#theory-8.1.1-eq1)

$$
E(z,t)=E_0\exp\!\left[i\left(\frac{m\omega z}{c}-\omega t\right)\right].
$$

<a id="theory-8.1.1-p3"></a>
The irradiance $I$ is the time-averaged power per unit area perpendicular to the wave’s direction, in W m⁻². It follows the square of the field amplitude, so its exponential decay rate is twice that of the field. If the irradiance is $I_0$ at $z=0$, what remains after a distance $z$ depends on the bulk absorption coefficient $\alpha$ in m⁻¹ [[1]](#bh "Bohren & Huffman (1983) · p. 29, Eq. 2.52 · Irradiance decay in an absorbing medium."). With the usual circle constant $\pi$,

<a id="theory-8.1.1-eq2"></a>
[Equation 8.1.1.2](#theory-8.1.1-eq2)

$$
I(z)=I_0e^{-\alpha z},\qquad
\alpha=\frac{4\pi k}{\lambda_0}.
$$

<details class="theory-proof">
<summary>Show full derivation · From the index to the fading beam</summary>

<a id="theory-8.1.1-p4"></a>
In vacuum the wave advances one wavelength per cycle, so $\omega/c=2\pi/\lambda_0$. Substitute this and $m=n+ik$ into [Equation 8.1.1.1](#theory-8.1.1-eq1). The product $i(ik)=-k$ turns a positive imaginary index into a real, negative exponent.

<a id="theory-8.1.1-eq3" tabindex="-1"></a>
[Equation 8.1.1.3](#theory-8.1.1-eq3) · Fading and phase separated

$$
E(z,t)=E_0
\underbrace{e^{-2\pi kz/\lambda_0}}_{\text{fading}}
\underbrace{e^{i(2\pi nz/\lambda_0-\omega t)}}_{\text{phase}}.
$$

<a id="theory-8.1.1-p5"></a>
The phase factor has size one. In a uniform nonmagnetic material a single travelling wave has time-averaged irradiance $n|E|^2/(2\mu_0c)$, where $\mu_0$ is the vacuum permeability. The factor of 2 comes from averaging the square of a sinusoid over one cycle. Everything in front of $|E|^2$ is the same at every depth and cancels in a ratio.

<a id="theory-8.1.1-eq4" tabindex="-1"></a>
[Equation 8.1.1.4](#theory-8.1.1-eq4) · Squaring the field

$$
\begin{aligned}
\frac{I(z)}{I_0}&=\frac{|E(z,t)|^2}{|E_0|^2}\\
&=\left(e^{-2\pi kz/\lambda_0}\right)^2\\
&=e^{-4\pi kz/\lambda_0}.
\end{aligned}
$$

<a id="theory-8.1.1-p6"></a>
Comparing the exponent with $-\alpha z$ gives [Equation 8.1.1.2](#theory-8.1.1-eq2). As a check, $k$ is dimensionless and $\lambda_0$ is a length, so $\alpha$ is an inverse length and $\alpha z$ has no units. Setting $k=0$ gives $I(z)=I_0$ at every depth.

</details>

<a id="theory-8.1.1-p7"></a>
In a lossless material, then, $k=0$ and the wave keeps its full irradiance. With $k=0.01$ at 550 nm, $\alpha$ is $2.285\times10^5$ m⁻¹, and 89.2% of the irradiance remains after 500 nm of travel. A real slab would also reflect light at its faces, which these figures leave out [[1]](#bh "Bohren & Huffman (1983) · pp. 29–30, Eq. 2.53 · Interface reflections must be negligible or matched.").

### When a table lists a negative imaginary part

<a id="theory-8.1.1-p8"></a>
Some sources write the time factor as $\exp(+i\omega t)$. The same absorbing material then has index $n-ik$ [[2]](#flp "Feynman, Leighton & Sands · Vol. II, §32–4, Eqs. 32.35–32.36 · Positive time phase with a negative imaginary index."). Taking the complex conjugate of the whole wave switches both signs and leaves its real part, the physical field, unchanged. To use such a table here, change the sign of the imaginary part and leave $n$ as it is. If the negative imaginary part were kept with our time factor, the wave would grow as it travelled. Particula rejects a negative $k$.

<a id="theory-8.1.1-p9"></a>
Check the reference medium too. Some sources give a relative index, which is the absolute index divided by the index of the surroundings. For a lossless host, multiply both parts of the relative index by the host’s real index before using [Equation 8.1.1.2](#theory-8.1.1-eq2). Our sphere sits in a lossless host with a real index of 1, so the two indices agree.

<a id="theory-8.1.1-p10"></a>
A wave inside a lossless block keeps all its irradiance. Shape the same material into a small sphere and the direct beam dims. Since $\alpha$ is zero in both cases, it cannot tell us by how much. What should we measure instead?

<a id="theory-8.1.2"></a>
## 8.1.2 Turn missing power into an area

<a id="theory-8.1.2-p1"></a>
Shine a wide, uniform beam of irradiance $I_{\mathrm{inc}}$ on the sphere. Let $W$ be the time-averaged power we want to count, in watts. It could be the power missing from the direct beam, the power scattered or the power absorbed. Watts divided by W m⁻² leave square metres. This area is the cross section $C$. It tells us how much of the incoming beam would carry the same power [[1]](#bh "Bohren & Huffman (1983) · p. 71, Eqs. 3.24–3.25 · Power divided by incident irradiance."). For the missing power it is the extinction cross section. Scattered and absorbed power have cross sections of their own. All three areas are nonnegative for a passive sphere in a lossless host. To infer the missing power from an instrument, first check [what its detector collects](#theory-8.1.3-p16).

<a id="theory-8.1.2-p2"></a>
An area in square metres is hard to judge for something this small, so compare it with the size of the sphere. Seen along the beam, a sphere of geometric diameter $D$ covers a disc of projected area $G$. The efficiency $Q$ is the dimensionless ratio of the two areas [[1]](#bh "Bohren & Huffman (1983) · p. 72, unnumbered display · Efficiency from the area projected perpendicular to the beam.") [[3]](#mtl "Mishchenko, Travis & Lacis (2002) · p. 59, Eqs. 2.164–2.165 · Efficiency from geometric projected area."). For each kind of power,

<a id="theory-8.1.2-eq1"></a>
[Equation 8.1.2.1](#theory-8.1.2-eq1)

$$
C=\frac{W}{I_{\mathrm{inc}}}=QG,\qquad
G=\frac{\pi D^2}{4}.
$$

<a id="theory-8.1.2-p3"></a>
Try it on the lossless sphere, with $D=500$ nm, $m=1.5$ and $\lambda_0=550$ nm. The projected area is $1.9635\times10^{-13}$ m². Matching the waves inside and outside the sphere at its surface gives a series for the efficiency [[1]](#bh "Bohren & Huffman (1983) · Ch. 4, pp. 100–103, Eqs. 4.56–4.57 and 4.61–4.62 · Sphere coefficients and the scattering and extinction series."), and its sum here is $Q_{\mathrm{ext}}=3.3246$. [Section 8.2](sphere-limits.md#theory-8.2.1) shows how the series depends on particle size. Multiplying by the area gives $C_{\mathrm{ext}}=6.528\times10^{-13}$ m². In a beam of 1 W m⁻², the sphere removes $6.528\times10^{-13}$ W.

### What if someone divides by a different area?

<a id="theory-8.1.2-p4"></a>
Suppose a colleague divides by the sphere’s full surface area, $\pi D^2$, which is $4G$. Their efficiency is 0.83115, a quarter of ours. It now falls below 1, but the beam has lost the same power. Efficiencies in this chapter always use the projected area $G$. Before using a published value, find its reference area and recover $C$.

<details class="theory-proof">
<summary>Show full derivation · Changing the reference area</summary>

<a id="theory-8.1.2-p5"></a>
Let $G'$ be any other reference area for the same sphere, and define $Q'=C/G'$. The power and irradiance are unchanged, so $C$ is too. Substitute $C=QG$ from [Equation 8.1.2.1](#theory-8.1.2-eq1).

<a id="theory-8.1.2-eq2" tabindex="-1"></a>
[Equation 8.1.2.2](#theory-8.1.2-eq2) · Rescaling the efficiency

$$
Q'=Q\,\frac{G}{G'},\qquad Q'G'=QG=C.
$$

<a id="theory-8.1.2-p6"></a>
For $G'=4G$, $Q'=Q/4\approx0.83115$. Multiplying by $4G=7.854\times10^{-13}$ m² returns $C=6.528\times10^{-13}$ m². Mixing the two conventions, by multiplying our $Q$ by $4G$, would make the removed power four times too large. So would using the diameter as the radius when converting a fixed $Q$ to an area. Give a sphere solver the diameter as the radius and it computes a different sphere, so $Q$ changes as well. For our lossless sphere the removed power then comes out 3.755 times too large.

</details>

<a id="theory-8.1.2-p7"></a>
With the projected area, the efficiency is well above 1. The sphere removes the power that falls on 3.32 discs of its own size. How can it affect light that would have passed beside it?

<a id="theory-8.1.3"></a>
## 8.1.3 Follow the power that leaves the beam

<a id="theory-8.1.3-p1"></a>
Light passing beside the sphere still meets the scattered wave farther along. In the forward direction the two waves overlap and interfere. For a simple illustration, consider two waves of the same polarization travelling in the same direction at one point in the far field. Set the incident amplitude to 1 and the scattered amplitude to 0.01, half a cycle out of phase. The relative irradiance there falls from 1 to $0.99^2=0.9801$, a drop of about 2%, while the scattered wave alone would carry just $0.01^2$, or 0.01%. Away from the forward direction the phase difference changes, so a distant screen shows alternating bright and dark rings, called fringes. Over a [detector](#theory-8.1.3-p16) spanning many fringes with an edge that samples different phases, their gains and losses leave a net loss [[1]](#bh "Bohren & Huffman (1983) · pp. 74–75, Eqs. 3.30–3.34 · Interference integrated over a detector that spans many maxima and minima."). The fringes there cover an area much larger than the sphere’s disc. Small changes at each point can therefore add up to more power than the disc intercepts. What the direct beam loses appears as light scattered in all directions, plus any power the sphere absorbs [[1]](#bh "Bohren & Huffman (1983) · pp. 75–76, Eqs. 3.33–3.35 · Interference with the forward-scattered wave and its energy balance.") [[3]](#mtl "Mishchenko, Travis & Lacis (2002) · pp. 47–49, Eqs. 2.88–2.97 and p. 58 · Interference term at a forward detector.").

<a id="theory-8.1.3-p2"></a>
Keep the light steady and the surroundings lossless. The power taken from the direct beam must then equal the power scattered plus the power absorbed. Dividing each by the same incident irradiance gives the extinction budget [[1]](#bh "Bohren & Huffman (1983) · pp. 70–71, Eqs. 3.19–3.20 and 3.25 · Power budget and cross sections in a nonabsorbing medium."),

<a id="theory-8.1.3-eq1"></a>
[Equation 8.1.3.1](#theory-8.1.3-eq1)

$$
C_{\mathrm{ext}}=C_{\mathrm{sca}}+C_{\mathrm{abs}}.
$$

<details class="theory-proof">
<summary>Show full derivation · Energy through a surface around the sphere</summary>

<a id="theory-8.1.3-p3"></a>
Outside the sphere the total electric field is the incident field plus the scattered field. The magnetic fields add in the same way. Energy flux is a product of the electric and magnetic fields, so expanding the product leaves an incident part, a scattered part and the cross terms, which we group as an interference part.

<a id="theory-8.1.3-p4"></a>
Draw a closed surface $A$ in the host, all the way around the sphere, with its normal pointing outward. Let $S$ be the time-averaged energy flux along that normal in W m⁻², so flow out of the surface is positive. The three parts add at every point.

<a id="theory-8.1.3-eq2" tabindex="-1"></a>
[Equation 8.1.3.2](#theory-8.1.3-eq2) · Three parts of the flux

$$
S=S_{\mathrm{inc}}+S_{\mathrm{sca}}+S_{\mathrm{int}}.
$$

<a id="theory-8.1.3-p5"></a>
In steady light the energy stored inside the surface stays constant when averaged over a cycle. The power absorbed inside therefore equals the net power flowing in, which brings a minus sign. The scattered power flows out. Extinction is the power that the interference part carries inward.

<a id="theory-8.1.3-eq3" tabindex="-1"></a>
[Equation 8.1.3.3](#theory-8.1.3-eq3) · Power from each part

$$
\begin{aligned}
W_{\mathrm{abs}}&=-\oint S\,dA,\\
W_{\mathrm{sca}}&=\oint S_{\mathrm{sca}}\,dA,\\
W_{\mathrm{ext}}&=-\oint S_{\mathrm{int}}\,dA .
\end{aligned}
$$

<a id="theory-8.1.3-p6"></a>
By itself, the incident beam enters one side of the surface and leaves the other with nothing lost, because the surroundings do not absorb. Its integral is zero. Integrate [Equation 8.1.3.2](#theory-8.1.3-eq2) over the surface and change the sign.

<a id="theory-8.1.3-eq4" tabindex="-1"></a>
[Equation 8.1.3.4](#theory-8.1.3-eq4) · Closing the power budget

$$
\begin{aligned}
W_{\mathrm{abs}}&=0-W_{\mathrm{sca}}+W_{\mathrm{ext}},\\
W_{\mathrm{ext}}&=W_{\mathrm{sca}}+W_{\mathrm{abs}}.
\end{aligned}
$$

<a id="theory-8.1.3-p7"></a>
Divide by $I_{\mathrm{inc}}$ to obtain [Equation 8.1.3.1](#theory-8.1.3-eq1). Dividing again by $G$ gives the same sum for the efficiencies. If the surroundings absorbed light, the incident integral would no longer vanish and this step would fail.

</details>

<a id="theory-8.1.3-p8"></a>
Back in our lossless surroundings, set the sphere’s $k$ to 0. It absorbs nothing, so $C_{\mathrm{ext}}=C_{\mathrm{sca}}$. All $6.528\times10^{-13}$ W missing from our 1 W m⁻² beam has gone into scattered light.

### Add a little absorption

<a id="theory-8.1.3-p9"></a>
Keep the size, wavelength and real index fixed and raise $k$ from 0 to 0.01, a fifth of the step in the [map](#theory-8.1-fig2). This synthetic comparison isolates the effect of $k$. Changing the material can change $n$ as well [[1]](#bh "Bohren & Huffman (1983) · §11.5.1, p. 306 · Varying only k as an illustration."). Will the beam dim more or less? It is tempting to leave scattering alone and add the new absorption on top. But $k$ also damps the wave inside the sphere. The components of the electric and magnetic fields parallel to the surface must match on both sides [[1]](#bh "Bohren & Huffman (1983) · §3.1.1, p. 59, Eq. 3.7 · Tangential electric and magnetic fields are continuous at the particle boundary."), so the scattered wave changes too. Both terms in the budget can move. Dividing all three areas by the same $G$ keeps the sum intact, so we can compare efficiencies.

| Efficiency, using $G$ | $k=0$ | $k=0.01$ | Change |
| --- | ---: | ---: | ---: |
| Scattering | 3.3246 | 3.1349 | −0.1897 |
| Absorption | 0 | 0.1355 | +0.1355 |
| Extinction | 3.3246 | 3.2703 | −0.0543 |

<a id="theory-8.1.3-p10"></a>
Scattering falls by more than absorption rises, so the beam dims less. Extinction drops by 1.6%. Each entry is rounded on its own, so the last digits of the changes need not add exactly.

<a id="theory-8.1.3-p20"></a>
How much of the removed light is still scattered? That fraction, $C_{\mathrm{sca}}/C_{\mathrm{ext}}$, is the single-scattering albedo [[3]](#mtl "Mishchenko, Travis & Lacis (2002) · p. 58, Eqs. 2.161–2.162 · Absorption cross section and single-scattering albedo."). It is exactly 1 for a lossless sphere whose index differs from its surroundings. Here it falls to 0.959, and the sphere absorbs the other 4.1%.

<a id="theory-8.1.3-p22"></a>
The bulk calculation cannot supply the sphere’s absorption. A wave loses 10.8% of its irradiance over 500 nm of this material, while the sphere absorbs the power that falls on 13.55% of its projected area. The field inside a sphere is not a single travelling wave, and the two percentages have different denominators.

<a id="theory-8.1.3-p23"></a>
To see the powers, run the two cases with Particula. It takes the radius, the vacuum wavelength and the absolute index of the sphere, written as $n+ik$. The surroundings enter separately as `medium_index`, so do not divide the sphere’s index by theirs first.

```python
from particula.optics import get_cross_sections, get_mie_efficiencies

particle_radius = 250e-9  # m, half of the 500 nm diameter
vacuum_wavelength = 550e-9  # m
incident_irradiance = 1.0  # W/m²

for refractive_index in (1.5 + 0j, 1.5 + 0.01j):
    efficiencies = get_mie_efficiencies(
        particle_radius,
        vacuum_wavelength,
        refractive_index,
        medium_index=1.0,
    )
    cross_sections = get_cross_sections(efficiencies, particle_radius)  # m²
    removed_power = incident_irradiance * cross_sections.extinction  # W
    scattered_power = incident_irradiance * cross_sections.scattering  # W
    absorbed_power = incident_irradiance * cross_sections.absorption  # W
    print(
        f"{refractive_index}: removed {removed_power:.3e} W, "
        f"scattered {scattered_power:.3e} W, absorbed {absorbed_power:.3e} W"
    )
```

<a id="theory-8.1.3-p11"></a>
The lossless sphere removes and scatters $6.528\times10^{-13}$ W. The absorbing sphere removes $6.421\times10^{-13}$ W, of which it scatters $6.155\times10^{-13}$ W and absorbs $2.660\times10^{-14}$ W. The [sphere-scattering guide](../../guide/optics/sphere-scattering.md) covers other hosts, arrays of wavelengths and angular results.

<a id="theory-8.1.3-p12"></a>
Is this drop peculiar to $k=0.01$? [Figure 8.1.3.1](#theory-8.1.3-fig1) follows the same sphere up to $k=0.05$, the value in the [map](#theory-8.1-fig2). Compare the falling scattering curve with the rising absorption curve in the lower panel. Scattering has lost more than absorption has gained at every calculated step, and extinction keeps falling over this range.

<a id="theory-8.1.3-fig1"></a>
![As the imaginary index rises from 0 to 0.05, scattering efficiency falls from 3.325 to 2.546, absorption rises from 0 to 0.548 and their sum, extinction, falls from 3.325 to 3.094.](../../images/optical-cross-sections/budget.svg)

[Figure 8.1.3.1](#theory-8.1.3-fig1) · Calculated efficiencies for one 500 nm sphere with $n=1.5$ at 550 nm. In the upper panel, scattering and absorption stack up to [extinction](#theory-8.1.3-eq1). The lower panel shows each change from $k=0$. Lines are Particula results at steps of 0.001 in $k$. Open markers show an independent sum of the sphere series at three values of $k$. Labels are rounded independently.

<a id="theory-8.1.3-p13"></a>
To check the curves, run this block on its own. It plots each efficiency separately so you can compare the three values at any point.

```python
import matplotlib.pyplot as plt
import numpy as np
from particula.optics import get_mie_efficiencies

imaginary_index = np.arange(51) * 0.001  # 0 to 0.05
efficiencies = get_mie_efficiencies(
    250e-9, 550e-9, 1.5 + 1j * imaginary_index, medium_index=1.0
)

figure, axes = plt.subplots()
axes.plot(imaginary_index, efficiencies.extinction, "-.", label="Extinction")
axes.plot(imaginary_index, efficiencies.scattering, "-", label="Scattering")
axes.plot(imaginary_index, efficiencies.absorption, "--", label="Absorption")
axes.set(xlabel="Imaginary refractive index, k", ylabel="Efficiency, Q")
axes.legend()
plt.show()
```

<a id="theory-8.1.3-p14"></a>
Does a smaller sphere behave the same way? The budget fixes the sum, but it does not say which change wins, so calculate it. Set the radius in the first block to 150 nm, for a diameter of 300 nm, and again raise $k$ from 0 to 0.01. Scattering efficiency falls by 0.0295 while absorption efficiency rises by 0.0724. Extinction efficiency therefore rises from 1.1445 to 1.1873, and the removed power climbs from $8.090\times10^{-14}$ to $8.393\times10^{-14}$ W.

<a id="theory-8.1.3-p24"></a>
Size matters because it changes how the wave inside builds up phase and how much it is damped. Matching at the surface passes both effects to the scattered wave, and so to its interference with the beam. Bohren and Huffman calculated extinction for spheres with $n=1.33$ and a narrow spread of radii. As $k$ grew, extinction rose at some mean sizes and fell at others, because damping the light inside weakens the interference [[1]](#bh "Bohren & Huffman (1983) · §§11.5.1–11.5.2, pp. 306–307, Fig. 11.12 · Calculated extinction for a narrow distribution of radii at several values of k."). This explains why the direction can change, but each sphere still needs its own calculation.

### How we checked the budget

<a id="theory-8.1.3-p15"></a>
The way Particula calculates the three efficiencies guarantees that the budget closes. For $k>0$ it obtains absorption by subtracting scattering from extinction. For $k=0$ it sets absorption to zero and extinction equal to scattering. We therefore needed absorption from a route that uses no subtraction. One separate code added up the power dissipated by the field inside the sphere. Another calculated the power flowing inward through its surface. Both also summed the scattering and extinction series on their own, and at $k=0$ the two sums agreed without being forced to.

<a id="theory-8.1.3-p21"></a>
For the original 500 nm sphere with $n=1.5$, we compared the three efficiencies from Particula 0.5.0 with both codes at $k=0$, 0.01, 0.025 and 0.05. Our tolerance was $10^{-12}$ plus $10^{-9}$ times the magnitude of the reference value, and the largest difference was $1.7\times10^{-14}$. The [sphere-optics record](../../studies/validation/material-properties/sphere-optics/index.md) compares Particula with reference calculations for a wider range of spheres. Every code here solves the same ideal-sphere model with an assumed index. Their agreement checks the arithmetic. Whether a real particle behaves this way is a question for measurements.

### What the detector actually collects

<a id="theory-8.1.3-p16"></a>
The example calculates power removed from the incident wave. A detector can also collect light scattered close to the forward direction. A wider acceptance angle can admit more of it, making the beam appear to dim less [[1]](#bh "Bohren & Huffman (1983) · p. 75, Eqs. 3.33–3.34 and following discussion · Forward-scattered light lowers the observed extinction.") [[3]](#mtl "Mishchenko, Travis & Lacis (2002) · p. 227 · Forward-scattered light collected by a finite aperture."). One far-field measurement uses a detector that subtends too small an angle to collect much scattered light. Its face must still span many of the bright and dark [fringes](#theory-8.1.3-p1) so that they average out. Moving a detector of fixed area farther away narrows the angle but can leave too few fringes on its face. The edge must average over the fringes as well. A sharp circular rim centred on the beam can follow a single fringe and spoil this estimate [[1]](#bh "Bohren & Huffman (1983) · p. 74, Eq. 3.32 and following discussion · Many fringes across the detector and no centred circular edge."). Report the detector’s geometry and acceptance half-angle with the reading.

<a id="theory-8.1.3-p17"></a>
Even a perfect direct-beam reading gives only the sum in [Equation 8.1.3.1](#theory-8.1.3-eq1). Bohren and Huffman describe milk and India ink that dim a transmitted beam equally [[1]](#bh "Bohren & Huffman (1983) · §11.1, p. 288, Fig. 11.1 · Equal transmission through milk and ink."). The milk mainly scatters and the ink mainly absorbs. Telling them apart takes a second measurement, of either the scattered or the absorbed power.

### When the sphere disappears

<a id="theory-8.1.3-p18"></a>
What if the detector sees no drop at all? Give the sphere exactly the same index as its lossless surroundings. The wave meets no optical boundary. Scattering, absorption and extinction all vanish [[1]](#bh "Bohren & Huffman (1983) · p. 101, text after Eq. 4.57 · Scattering coefficients vanish as the relative index approaches one."), and the albedo becomes 0/0, which has no value. Matching only the real part is not enough. With $k>0$ the sphere still absorbs, and the remaining difference in index still scatters.

> A lossless sphere can dim the beam by scattering light. Adding absorption also changes the scattering, so extinction can rise or fall. Extinction tells us only how much power leaves the direct beam. To find how much the particle absorbs, we also need to know how much it scatters.

<a id="theory-8.1.3-p19"></a>
That answer holds for one uniform sphere, alone in a lossless medium and lit by a plane wave. If many particles scatter independently, each size bin adds its number concentration times the number-weighted mean of $C_{\mathrm{ext}}$ within the bin to the extinction coefficient in m⁻¹, as in [Section 3.1](../properties/size-distributions.md#theory-3.1.3-p9). First we need to know where an extinction efficiency like 3.32 comes from. [Section 8.2](sphere-limits.md) asks how size, wavelength and shape set the efficiency of a single particle.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="bh"></a>
[1] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pages refer to the 1998 paperback edition, Wiley-VCH printing, ISBN 9780471293408. §2.2, p. 14, Eq. 2.11. §2.6, p. 27, Eqs. 2.47–2.48. Pp. 29–30, Eqs. 2.52–2.53. Chapter 3, p. 59, Eq. 3.7, and pp. 70–72 and 74–76, Eqs. 3.19–3.20, 3.24–3.25 and 3.30–3.35. Chapter 4, pp. 100–103, Eqs. 4.56–4.57 with the text after them and Eqs. 4.61–4.62. §11.1, p. 288, Fig. 11.1. §§11.5.1–11.5.2, pp. 306–307, Fig. 11.12. Return to [the two indices](#theory-8.1.1-p1), [the time factor](#theory-8.1.1-p2), [irradiance decay](#theory-8.1.1-p3), [slab reflections](#theory-8.1.1-p7), [cross section](#theory-8.1.2-p1), [efficiency](#theory-8.1.2-p2), [the sphere series](#theory-8.1.2-p3), [interference](#theory-8.1.3-p1), [the budget](#theory-8.1.3-p2), [surface matching](#theory-8.1.3-p9), [other sizes](#theory-8.1.3-p24), [detector opening](#theory-8.1.3-p16), [milk and ink](#theory-8.1.3-p17) or [matched index](#theory-8.1.3-p18).

<a id="flp"></a>
[2] Richard P. Feynman, Robert B. Leighton and Matthew Sands. *The Feynman Lectures on Physics*, Vol. II, online edition. [§32–4](https://www.feynmanlectures.caltech.edu/II_32.html#Ch32-S4), Eqs. 32.35–32.36. [Return to the opposite sign](#theory-8.1.1-p8).

<a id="mtl"></a>
[3] Michael I. Mishchenko, Larry D. Travis and Andrew A. Lacis (2002). *Scattering, Absorption, and Emission of Light by Small Particles*. Cambridge University Press. ISBN 9780521782524. [Authors’ electronic edition at NASA GISS](https://www.giss.nasa.gov/pubs/books/2002_Mishchenko_mi06300n/). Checked in the third electronic release, which keeps the printed page numbers. Pp. 47–49, Eqs. 2.88–2.97. Pp. 58–59, Eqs. 2.161–2.162 and 2.164–2.165. P. 227. Return to [efficiency](#theory-8.1.2-p2), [interference](#theory-8.1.3-p1), [albedo](#theory-8.1.3-p20) or [detector opening](#theory-8.1.3-p16).
