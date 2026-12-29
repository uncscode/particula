---
theorySection: true
theorySymbols:
  C: local-cross-section@theory-22.3.1-p2
  a: local-particle-radius@theory-22.3.1-p2
  π: local-circle-constant@theory-22.3.1-p2
  λ: local-wavelength@theory-22.3.1-p4
  α: local-acceptance-half-angle@theory-22.3.1-p6
  F: local-collected-diffracted-fraction@theory-22.3.1-p6
  u: local-diffraction-coordinate@theory-22.3.1-p6
  J: local-bessel-function@theory-22.3.1-p6
  θ: local-scattering-angle@theory-22.3.1-p4
  k: local-wavenumber@theory-22.3.1-p8
  r: local-distance-from-disk-center@theory-22.3.1-p8
  φ: local-azimuth@theory-22.3.1-p8
  Ω: local-solid-angle@theory-22.3.1-p8
  z: local-integration-coordinate@theory-22.3.1-p8
  T: local-received-fraction@theory-22.3.2-p2
  τ: local-ring-optical-depth@theory-22.3.2-p1
  μ: local-cosine-from-ring-normal@theory-22.3.2-p1
  D: local-ring-distance@theory-22.3.2-p5
  I: local-ring-radiance@theory-22.3.2-p18
  S: local-solar-irradiance@theory-22.3.2-p18
  Q: local-optical-efficiencies@theory-22.3.2-p18
  p: local-phase-function@theory-22.3.2-p18
description: Follow the starlight a ring diffracts, and see why two receivers can report different optical depths for the same particles.
---

# 22.3 Rings, scattered light and occultation

<a id="theory-22.3"></a>
<a id="theory-22.3-fig1"></a>
![One star shines through one planetary ring. Two sky views show the same direct starlight and diffracted halo. A narrow acceptance circle collects the star but misses most of the halo, giving more dimming. A wide circle also collects most of the halo, giving less dimming. Halo brightness is exaggerated and angles are schematic.](../../images/ring-occultation/toc.svg)

<a id="theory-22.3-p1"></a>
We left [§22.2](radiation-forces.md#theory-22.2.2-p29) asking how a grain’s brightness changes with viewing angle. Move almost into line with the beam, until a star shines at us straight through a planet’s ring. The ring dims the star, an event called an *occultation*. Light that a particle has barely turned now arrives beside light that missed every particle. A narrow receiver counts almost only the direct light and sees the star dim by 2.0%. A wider receiver also counts much of the turned light and sees only 1.0% dimming through the same ring. How can both be right?

<a id="theory-22.3-p2"></a>
We will hold one ring still and change only the range of angles that the receiver accepts. Our ring is invented. It is broad, uniform and sparse, and its particles, or grains, are black spheres of 1 mm radius, far larger than the wavelength of the light. We look through it at 30° above the ring plane. The example fits no particular planet.

## Knowledge graph

<a id="theory-22.3-p3"></a>
Start with the two white panels. The gold halo is starlight spread out by diffraction at the edges of the grains, and it is the same in both. The dashed circle is a narrow receiver and catches 0.4% of the halo. The solid circle is a wide one and catches 95%. Now follow the arrows down. The blocked light is the same in both bars, and only the missed light differs.

<a id="theory-22.3-fig2"></a>
<img src="../../images/ring-occultation/graph.svg" width="350" alt="Knowledge graph. Grain size sets the width of the diffracted halo around a star and acceptance angle sets how much of it the receiver counts. For the same ring and direct beam, narrow acceptance catches 0.4% of the halo and loses 2.0% of the starlight, while wide acceptance catches 95% and loses 1.0%. The apparent normal depths are 0.0100 and 0.0052, yet the physical column stays at 0.0050. Correcting for the missed halo recovers that column from either reading if the grain radius, wavelength and acceptance are known. A lower apparent depth alone could mean wider acceptance, larger grains or a thinner column." />

<a id="theory-22.3-p4"></a>
Follow the bars down to the apparent depths on the right. Our slanted view crosses twice the face-on column, so for small losses we halve the dimming to estimate what this receiver would measure face-on. The narrow view loses 2% of the starlight, giving an apparent normal depth of 0.0100. The wide view loses 1.049% before rounding, giving 0.0052.

<a id="theory-22.3-p5"></a>
Now follow the arrow left. The shadows of all the grains add up to 0.5% of the ring area seen face-on. That physical column is the geometric depth, 0.0050. To recover it we need the fraction of the halo missed, which depends on grain size, wavelength and receiver angle. A smaller reading alone could mean a wider cone, larger grains or a thinner ring.

<a id="theory-22.3.1"></a>
## 22.3.1 Forward scattering and beam width

### Where does the missing light go?

<a id="theory-22.3.1-p1"></a>
A black particle absorbs every ray that strikes it. It also disturbs the wave passing just outside its edge, and that light spreads by *diffraction*. The [large-sphere limit of §8.2](../optics/sphere-limits.md#theory-8.2.3-p2) gives each effect the same share.

<a id="theory-22.3.1-p2"></a>
Write each share as a [cross section](../optics/cross-sections.md#theory-8.1.2-p1), the area of the beam that carries the same power. The [outline in a microscope](cosmic-dust.md#theory-22.1.1-p8) gives us one such area. A sphere of radius $a$ has a shadow of area $\pi a^2$, where $\pi$ is the circle constant. The total removed from the direct beam is the extinction cross section $C_{\mathrm{ext}}$ [[1]](#bh "Bohren & Huffman (1983) · §4.4.3, p. 110, Eq. 4.72 and the following display · A large opaque obstacle absorbs the energy striking its area G and diffracts an equal amount, so extinction is 2G."):

<a id="theory-22.3.1-eq1"></a>
[Equation 22.3.1.1](#theory-22.3.1-eq1)

$$
C_{\mathrm{ext}}=\underbrace{\pi a^2}_{\text{absorbed}}+\underbrace{\pi a^2}_{\text{diffracted}}=2\pi a^2.
$$

<a id="theory-22.3.1-p3"></a>
The particle does not block twice its shadow. It blocks one shadow’s worth of light and turns aside another. The absorbed half is gone for good. The other half is still travelling, only slightly off course.

### How far does the diffracted light turn?

<a id="theory-22.3.1-p4"></a>
Let $\theta$ be the scattering angle, measured from the star’s original direction, and $\lambda$ the wavelength. Most of the diffracted light stays within an angle of order $\lambda/(2a)$. For $a=1$ mm and $\lambda=0.50$ µm that is 250 µrad, the angle covered by a quarter of a millimetre seen from one metre away. Larger particles turn light less.

<a id="theory-22.3.1-p5"></a>
The ideal absorber at the end of §22.2 left out diffraction. Include it and even a black grain has a bright halo whose intensity depends steeply on where we stand. Exactly in line with the beam, the diffracted light is about 160 million times as intense as the same power spread evenly in all directions. A few degrees off, almost none is left. The scale $\lambda/(2a)$ marks no edge, though. The first dark ring lies at 305 µrad, and 16% of the diffracted light falls beyond it.

### How much does the receiver accept?

<a id="theory-22.3.1-p6"></a>
Point an ideal receiver at the star. Assume its own image blur is negligible and all background light has been subtracted. It counts all light arriving within a half-angle $\alpha$ of the star’s direction and nothing outside. We call $\alpha$ the *acceptance half-angle*. It is neither the diameter of the telescope nor the width of the halo. Let $F$ be the fraction of the *diffracted* light that falls inside. Use radians in the calculation, so 100 µrad is 0.0001 rad. The share $F$ depends on a single number $u$, which compares the acceptance angle with the width of the halo [[2]](#wyant "Wyant & Creath (1992) · p. 6, Eq. 4 · Encircled energy in the diffraction pattern of a clear circular lens. An opaque disk has the same small-angle pattern outside the direct beam."):

<a id="theory-22.3.1-eq2"></a>
[Equation 22.3.1.2](#theory-22.3.1-eq2)

$$
F(u)=1-J_0^2(u)-J_1^2(u),\qquad
u=\frac{2\pi a\alpha}{\lambda}.
$$

<a id="theory-22.3.1-p7"></a>
$J_0$ and $J_1$ are Bessel functions, the waves of a circular pattern. A very narrow cone gives $F\approx u^2/4$, close to zero. A wide one approaches 1, but slowly. Particle size and acceptance angle enter only as the product $a\alpha$. That will matter when we try to measure the size.

<details class="theory-proof">
<summary>Show full derivation · The diffracted light inside a cone</summary>

<a id="theory-22.3.1-p8"></a>
**Find the pattern.** By Babinet’s principle an opaque disk diffracts like a hole of the same size, outside the direct beam. Far away, add the wavelets from every point of the disk, at distance $r$ from its center. With $k=2\pi/\lambda$, small $\theta$ and solid angle $\Omega$, the diffracted cross section per solid angle is the square of that sum [[1]](#bh "Bohren & Huffman (1983) · p. 108, Eq. 4.67 and p. 110, Eq. 4.73 and the unnumbered result below it · Scattering amplitude of a large circular disk. We take its small-angle form."). At azimuth $\phi$ around a circle of radius $r$, the phase relative to the center is $k\theta r\cos\phi$. Averaging the corresponding wave over the circle gives $J_0(k\theta r)$. Multiply by the annular area $2\pi r\,dr$ and the far-field amplitude factor $k/(2\pi)$, then integrate using $[zJ_1(z)]'=zJ_0(z)$ with $z=k\theta r$.

<a id="theory-22.3.1-eq3" tabindex="-1"></a>
[Equation 22.3.1.3](#theory-22.3.1-eq3) · Diffraction by one opaque disk

$$
\begin{aligned}
\frac{dC}{d\Omega}&=\left[k\int_0^a J_0(k\theta r)\,r\,dr\right]^2\\
&=\left[\frac{a\,J_1(ka\theta)}{\theta}\right]^2.
\end{aligned}
$$

<a id="theory-22.3.1-p9"></a>
**Add up the cone.** Let $C(<\alpha)$ be the diffracted cross section inside the cone. A thin ring of directions has $d\Omega=2\pi\theta\,d\theta$. Now let $z=ka\theta$ be the new integration variable, so the edge of the cone lies at $u=ka\alpha$. The Bessel functions obey $J_0'=-J_1$ and $J_1'=J_0-J_1/z$. The derivative of $J_0^2+J_1^2$ is therefore $-2J_1^2/z$, which makes the integral exact.

<a id="theory-22.3.1-eq4" tabindex="-1"></a>
[Equation 22.3.1.4](#theory-22.3.1-eq4) · Diffracted cross section inside the cone

$$
\begin{aligned}
C(<\alpha)&=2\pi a^2\int_0^u\frac{J_1^2(z)}{z}\,dz\\
&=\pi a^2\left[1-J_0^2(u)-J_1^2(u)\right]=\pi a^2F(u).
\end{aligned}
$$

<a id="theory-22.3.1-p10"></a>
**Check it.** At $u=0$, $J_0=1$ and $J_1=0$, so $F=0$. At large $u$ both functions fade and $F\to1$, which returns the second shadow area in [Equation 22.3.1.1](#theory-22.3.1-eq1). The integrand is never negative, so a wider cone never collects less. On average the missing part falls as $1-F\approx2/(\pi u)$. Reaching 99% takes $u\approx64$. To check the forward peak, use $J_1(z)\approx z/2$ near zero in [Equation 22.3.1.3](#theory-22.3.1-eq3). Divide the resulting $k^2a^4/4$ by the same diffracted cross section spread uniformly per steradian, $\pi a^2/(4\pi)$. The ratio is $(ka)^2\approx1.6\times10^8$.

<a id="theory-22.3.1-p11"></a>
**Where it stops.** We need $a\gg\lambda$, small angles and a distance much greater than $a^2/\lambda$. That length is 2 m for a radius of 1 mm. Real spheres also reflect some light and may transmit some, which a black disk leaves out. [Section 10.26](../measurements/sun-photometers.md#theory-10.26.2-eq6) uses the same integral for sunlight passing through cirrus. It starts from total extinction, so its factor is $1-F/2$. Ours will start from shadow area, which gives $2-F$.

</details>

### Is the star small enough to be a point?

<a id="theory-22.3.1-p12"></a>
We will use half-angles of 10, 100 and 1000 µrad, first for our 1 mm grains and later for radii of 0.1 and 10 mm. Can we treat the star as a single direction in all nine cases? A real star is a small disk on the sky, and each point of it carries its own halo. Take a star of angular radius 1 nrad centered in the cone. Even for a point on its rim, a circle of radius $\alpha-1\,\mathrm{nrad}$ around that point lies inside the cone. A circle of radius $\alpha+1\,\mathrm{nrad}$ encloses the cone. Evaluate $F$ at those two half-angles to bound the collected fraction for the whole star. In the nine examples below, treating the star as a point changes the collected fraction $F$ by less than $6\times10^{-5}$.

<a id="theory-22.3.1-p13"></a>
Many stars used by the Cassini spacecraft to probe Saturn’s rings were wider, typically 5 to 50 milliarcseconds across (0.024 to 0.24 µrad) [[3]](#nicholson "Nicholson et al. (2020) · arXiv:1907.06980v1, PDF p. 9, §3.1 · Typical angular diameters of bright near-infrared stars used in occultations."). Even the largest of these fits easily inside our narrowest cone. The Sun is another matter. Seen from Saturn it is about 1000 µrad across [[4]](#harbison "Harbison, Nicholson & Hedman (2013) · arXiv:1312.2927v1, PDF p. 14 · Solar diameter at Saturn, about 1 milliradian."), so a cone of 10 or 100 µrad half-angle cannot even hold the whole disk. Then we must add up the light from each part of the source.

<a id="theory-22.3.1-p14"></a>
To measure the full extinction, the receiver must admit the star but miss nearly all the halo [[1]](#bh "Bohren & Huffman (1983) · p. 111 · Receiver acceptance needed to measure extinction by a large particle."). Widen the cone and some of the halo counts as starlight again. How much light will the receiver still count as lost?

<a id="theory-22.3.2"></a>
## 22.3.2 Apparent and physical optical depth

### What loss does the receiver record?

<a id="theory-22.3.2-p1"></a>
Take one square metre of the ring, seen face-on, and add up the shadow areas of its particles. The total is the **geometric depth** $\tau_{\mathrm{geo}}$, a pure number. It measures projected area per unit ring area independently of the receiver. We set it to 0.005, which takes about 1600 particles per square metre. Our line of sight meets the ring plane at 30°. Let $\mu$ be the cosine of the angle from the ring’s *normal*, equivalently the sine of the opening angle above the plane. Here $\mu=\cos60°=\sin30°=0.5$. The slanted path crosses $1/\mu=2$ times as many particles, so the shadows cover 0.010 of the beam.

<a id="theory-22.3.2-p2"></a>
Let $T$ be the light received through the ring divided by the light received with no ring. Each particle removes two shadow areas from the direct beam. In a uniform ring, particles off the direct sight line send light into the cone that replaces a fraction $F$ of one shadow area per particle. The loss is therefore $2-F$ shadow areas per particle. This adds up powers, so it describes an average over many independent particle positions, with the interference fringes washed out. Clumping can invalidate this average even in a sparse ring. The **apparent normal depth** is $\tau_{\mathrm{app}}=-\mu\ln T$. For small losses, $-\ln T$ is approximately $1-T$. To first order we get

<a id="theory-22.3.2-eq1"></a>
[Equation 22.3.2.1](#theory-22.3.2-eq1)

$$
\begin{aligned}
1-T&\approx(2-F)\,\frac{\tau_{\mathrm{geo}}}{\mu},\\
\tau_{\mathrm{app}}&\approx\mu(1-T)\approx(2-F)\,\tau_{\mathrm{geo}}.
\end{aligned}
$$

<a id="theory-22.3.2-p3"></a>
Two separate factors of two meet here. The slant doubles the number of particles in the path, and $\mu$ takes that out again. Diffraction doubles the light each particle removes, and the receiver counts part of that light again. For the 100 µrad cone, $F\approx0.325$. The fractional loss is about $(2-0.325)\times0.010=0.01675$. Multiply by 0.5 to get an apparent normal depth of 0.0084. The table gives first-order losses and apparent normal depths.

| Half-angle $\alpha$ (µrad) | Cone coordinate $u$ | Halo share $F$ | Light lost | Apparent depth |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.126 | 0.004 | 1.996% | 0.0100 |
| 100 | 1.26 | 0.325 | 1.675% | 0.0084 |
| 1000 | 12.6 | 0.951 | 1.049% | 0.0052 |

<a id="theory-22.3.2-p4"></a>
The narrow reading is close to the *total extinction depth*, $2\tau_{\mathrm{geo}}=0.010$. The wide reading is just above the geometric depth of 0.005 because the receiver still misses some of the halo. For the middle row we recover the geometric depth from $0.0084/(2-0.325)\approx0.0050$. For the same measured $T$ in this range, $\mu(1-T)$ differs from $-\mu\ln T$ by at most about 1%.

<a id="theory-22.3.2-p11"></a>
The usual definition of normal extinction depth uses only directly transmitted light [[5]](#cuzzi "Cuzzi, Filacchione & Marouf (2018) · p. 51, §3.2 · Normal optical depth from directly transmitted light. Our receiver also accepts some diffracted light."). With the returned halo light included, $-\mu\ln T$ gives an apparent depth. The distinction matters whenever the ring fills the patch and the cone admits much of the halo. A denser ring needs multiple scattering, so do not simply put $2-F$ into an exponential.

### Where on the ring does the returned light come from?

<a id="theory-22.3.2-p5"></a>
We widened the cone and more light came back. It did not come from the particles directly in front of the star. Light turned through an angle $\theta$ reaches us only from particles that lie $\theta$ away from the star on our sky. Let $D$ be the distance to the ring, here 100,000 km. The cone then takes in a circular patch of radius $D\alpha$ on the sky, 1, 10 or 100 km for our three angles. On the tilted ring each patch is an ellipse, twice as long as it is wide.

<a id="theory-22.3.2-p6"></a>
Double the distance and the patch doubles in radius. Yet a wide, uniform ring gives the same reading. Each particle sends us a quarter of the light, and four times as many particles contribute. Near an edge the wider cone can take in empty sky. Compare a [station and a satellite pixel](../measurements/column-representativeness.md#theory-10.4.3-p6). Both comparisons turn on the area sampled, but the ring weights each direction by the light scattered into it. The derivation below shows [how this light adds to the direct beam](#theory-22.3.2-eq3).

<details class="theory-proof">
<summary>Show full derivation · One light budget for the whole patch</summary>

<a id="theory-22.3.2-p7"></a>
**Collect the diffracted light.** The beam crosses $\tau_{\mathrm{geo}}/(\mu\pi a^2)$ particles per unit area facing it. A particle at distance $D\theta$ from the line of sight sends us light scattered through $\theta$, weakened by $1/D^2$. Add thin circles of area $2\pi D^2\theta\,d\theta$ and divide by the starlight that arrives with no ring. This uses the single-scattering term of Cuzzi and colleagues [[5]](#cuzzi "Cuzzi, Filacchione & Marouf (2018) · p. 53, Eq. 3.2 · We take one particle size and set the attenuation factor to unity in the first-order scattered term.").

<a id="theory-22.3.2-eq2" tabindex="-1"></a>
[Equation 22.3.2.2](#theory-22.3.2-eq2) · Diffracted light received, as a fraction of the clear star

$$
\begin{aligned}
T_{\mathrm{diff}}&\approx\frac{\tau_{\mathrm{geo}}}{\mu\pi a^2}\int_0^\alpha\frac{1}{D^2}\,\frac{dC}{d\Omega}\,2\pi D^2\theta\,d\theta\\
&=\frac{\tau_{\mathrm{geo}}}{\mu\pi a^2}\,\pi a^2F=\frac{\tau_{\mathrm{geo}}}{\mu}\,F.
\end{aligned}
$$

<a id="theory-22.3.2-p8"></a>
The two factors of $D^2$ cancel geometrically. The reading stays independent of distance only while the larger patch samples the same uniform column. Near an edge, the fraction of each circle covered by the ring changes with distance.

<a id="theory-22.3.2-p9"></a>
**Close the budget.** The direct light loses two shadow areas per particle, by [Equation 22.3.1.1](#theory-22.3.1-eq1). Add back what the cone collects.

<a id="theory-22.3.2-eq3" tabindex="-1"></a>
[Equation 22.3.2.3](#theory-22.3.2-eq3) · Direct light plus diffracted light

$$
\begin{aligned}
T&\approx\left(1-\frac{2\tau_{\mathrm{geo}}}{\mu}\right)+\frac{\tau_{\mathrm{geo}}}{\mu}\,F\\
&=1-(2-F)\,\frac{\tau_{\mathrm{geo}}}{\mu}.
\end{aligned}
$$

<a id="theory-22.3.2-p10"></a>
**Two assumptions, tested separately.** *Independent* particles are far apart and randomly placed, so their diffracted powers add once the interference fringes are averaged out. Crowding or clumping breaks this even in a thin ring. *Thin* means that $\tau_{\mathrm{geo}}/\mu$ is small, so light rarely meets a second particle. We drop its square and higher powers. At our slant depth of 0.010 we expect corrections of order 1% of the loss. The exact correction depends on how the light scatters again. Both conditions apply for any cone. Collecting the whole halo, or none of it, does not make a thick ring thin. At our slant geometric depth of 0.010, the finite star changes the fractional loss by less than $6\times10^{-7}$.

</details>

### Can one reading give the particle size?

<a id="theory-22.3.2-p12"></a>
Now change the particles instead. Keep the geometric depth at 0.005 and try radii of 0.1, 1 and 10 mm. Equal shadow area takes 100 times as many particles at 0.1 mm as at 1 mm. Before you run the program, compare 1 mm particles seen through 100 µrad with 0.1 mm particles seen through 1000 µrad. Will the readings differ?

```python
"""First-order light loss through one sparse ring, for three detector cones."""

import numpy as np
from scipy.special import j0, j1

wavelength = 0.50e-6  # m
geometric_normal_depth = 0.005  # projected particle area per ring area
sine_opening_angle = np.sin(np.radians(30))  # line of sight from ring plane


def apparent_normal_depth(particle_radius, acceptance_half_angle):
    """Return first-order depth for a radius (m) and cone half-angle (rad)."""
    diffraction_coordinate = (
        2 * np.pi * particle_radius * acceptance_half_angle / wavelength)
    collected_fraction = (
        1 - j0(diffraction_coordinate)**2 - j1(diffraction_coordinate)**2)
    return (2 - collected_fraction) * geometric_normal_depth


if __name__ == "__main__":
    acceptance_half_angles = np.array([10, 100, 1000]) * 1e-6  # rad
    for particle_radius in (1e-3, 0.1e-3, 10e-3):  # m
        normal_depth = apparent_normal_depth(
            particle_radius, acceptance_half_angles)
        dimming = normal_depth / sine_opening_angle
        print(f"radius {particle_radius * 1e3:g} mm")
        print("  apparent normal depth:", np.round(normal_depth, 4))
        print("  fraction of starlight lost:", np.round(dimming, 4))
```

```text
radius 1 mm
  apparent normal depth: [0.01   0.0084 0.0052]
  fraction of starlight lost: [0.02   0.0168 0.0105]
radius 0.1 mm
  apparent normal depth: [0.01   0.01   0.0084]
  fraction of starlight lost: [0.02   0.02   0.0168]
radius 10 mm
  apparent normal depth: [0.0084 0.0052 0.005 ]
  fraction of starlight lost: [0.0168 0.0105 0.0101]
```

<a id="theory-22.3.2-p13"></a>
The readings match because the product $a\alpha$ is the same. That shows how a change of receiver can mimic a change of grain size. Now keep the half-angle at 100 µrad and read down the middle of the plot. Radii of 0.1, 1 and 10 mm give 0.0100, 0.0084 and 0.0052. With known wavelength and geometric depth, one exact reading distinguishes them. The collected fraction increases with radius, though on the nearly flat parts a small measurement error leaves the size uncertain.

<a id="theory-22.3.2-fig1"></a>
![Apparent normal depth, in thousandths, against acceptance half-angle from 10 to 1000 microradians on a logarithmic axis. All three rings have geometric depth 0.005. A solid curve for 1 mm particles falls from 10 at 10 microradians through 8.4 at 100 to 5.2 at 1000. A dashed curve for 0.1 mm particles stays near 10 and drops to 8.4 only at 1000. A dotted curve for 10 mm particles starts at 8.4 and falls to 5.0. Horizontal lines mark total extinction at 10 and geometric area at 5.](../../images/ring-occultation/plot.svg)

**Figure 22.3.2.1.** First-order apparent normal depth for three model rings of equal geometric depth, 0.005, at a wavelength of 0.50 µm. The markers are the three rows of the table. Move along one curve to change the receiver. Move between curves to change the particle size at fixed shadow area. Every curve has the same shape, shifted sideways by a factor of ten in angle for each factor of ten in radius. The ripples come from the bright and dark rings of the diffraction pattern.

<a id="theory-22.3.2-p25"></a>
**What if the column is unknown?** Keep the same 100 µrad cone but give the 0.1 mm grains a geometric depth of 0.004196 instead of 0.005. They now give the same 0.0084 as the 1 mm grains. Widen the cone to 1000 µrad and the two predictions separate, 0.0070 and 0.0052. That second reading distinguishes this pair. Other pairs can still agree at two angles, and a real ring can mix many sizes.

### When does the simple picture fail?

<a id="theory-22.3.2-p14"></a>
**A narrow ring runs out of particles.** Return to the 1 mm grains at geometric depth 0.005. Center the star behind a ringlet only 20 km wide on the sky. If its width lies along the direction of greatest foreshortening, that is 40 km in the ring plane at $\mu=0.5$. The two smaller patches fit inside, the second just touching both edges, so neither reading changes. The 1000 µrad patch now extends far into empty space, which returns no light. Divide the circular patch into thin bands centered on the star. Bands with projected radius up to 10 km count in full. Beyond that, the two arcs inside the strip cover a fraction $(2/\pi)\arcsin[10\,\mathrm{km}/(D\theta)]$ of the circumference. Weighting the light in each band by that fraction in [Equation 22.3.2.2](#theory-22.3.2-eq2) reduces the collected share from 0.951 to 0.592. **The apparent depth rises from 0.0052 to 0.0070** with no change in the particles. Move closer and the same cone takes in a smaller patch, so more of the patch lies inside the ringlet.

<a id="theory-22.3.2-p26"></a>
Voyager 2 saw a similar effect at Uranus. Its ultraviolet optical depths were about half those measured from Earth in the infrared. Both distance and wavelength changed, from a nearby view at 0.11 µm to an Earth-based view at 2.2 µm. The authors credit the spacecraft’s proximity, which let light diffracted in from neighbouring particles replace the light diffracted out [[6]](#holberg "Holberg et al. (1987) · abstract · Factor-of-two reduction in Uranian ring optical depths, attributed to Voyager’s proximity.").

<a id="theory-22.3.2-p15"></a>
**An edge can brighten a star.** Put the star in a clear gap beside the ring. Nothing dims the direct light, but the halo still arrives from the ring next door. Cassini recorded more light than the clear star near sharp ring edges and in narrow gaps [[3]](#nicholson "Nicholson et al. (2020) · arXiv:1907.06980v1, PDF p. 14, §4, and p. 28, §6.1 · Stellar signals above the unocculted level, attributed to forward scattering by nearby ring material.").

<a id="theory-22.3.2-p16"></a>
**One view can hold two cones.** While Cassini watched the Sun through Saturn’s rings, the pixels on the Sun showed a lower transmission than stray light gathered from a wider range of angles. The authors explain that the wider measurement includes both direct and scattered light. The difference was much less than a factor of two in optical depth, because the Sun is not a point and a pixel does not exclude all the scattered light [[4]](#harbison "Harbison, Nicholson & Hedman (2013) · arXiv:1312.2927v1, PDF p. 18 · On-Sun transmission compared with the wider-angle stray light, and why the difference is modest.").

<a id="theory-22.3.2-p17"></a>
**Radio is not always double.** A radio occultation sends a steady tone through the ring, and the direct signal can be separated from the scattered one by its spectrum. For Saturn’s main rings the radio depth is roughly twice the ultraviolet stellar depth [[5]](#cuzzi "Cuzzi, Filacchione & Marouf (2018) · p. 53, §3.3.1, radio signal separation and limitation 4 · Extinction efficiency from 2 to 1, depending on the forward-scattered signal captured by the aperture."). In our model that ratio requires a filled patch, particles much larger than both wavelengths, a stellar measurement that collects nearly the whole halo and a radio measurement that excludes it. A metre-sized grain can satisfy the size condition at a radio wavelength of 3.6 cm. Our 1 mm grains cannot.

### Does a ring that dims a star have to look bright?

<a id="theory-22.3.2-p18"></a>
No. Dimming counts starlight that fails to arrive. The brightness of a ring on the sky is usually *sunlight* that its particles send toward us, often through a large angle. Let $S$ be the Sun’s irradiance at the ring in W m⁻² and $Q_{\mathrm{sca}}$ the scattering efficiency. The [phase function](../optics/phase-functions.md#theory-8.4.1-eq1) $p(\theta)$ gives the share of that scattered light per unit solid angle in sr⁻¹. Here $\theta$ is measured from the incoming sunlight, while $\mu$ still describes our line of sight through the ring. Both the efficiency and the phase function include diffraction. The ring must be thin along both paths. At grazing incidence, one grain can shade another even when we see the ring face-on. If all grains receive essentially the same sunlight, the radiance $I$ in W m⁻² sr⁻¹ is [[7]](#burns "Burns, Hamilton & Showalter (2001) · author manuscript p. 5, Eq. 2 · Reflected intensity of a thin ring. Their phase function averages 1 over all directions, so it is 4π times ours, and their flux unit is S/π. Their optical depth times single-scattering albedo equals our τ_geo Q_sca. Their phase angle is 180° − θ."):

<a id="theory-22.3.2-eq4"></a>
[Equation 22.3.2.4](#theory-22.3.2-eq4)

$$
I\approx S\,\frac{\tau_{\mathrm{geo}}}{\mu}\,Q_{\mathrm{sca}}\,p(\theta).
$$

<a id="theory-22.3.2-p19"></a>
Use a single sunlight direction when the phase function varies little across the Sun’s disk. Near a sharp forward peak, average $p$ over the disk, weighting each direction by its contribution to the irradiance. Even our black particles scatter by diffraction. That alone gives $Q_{\mathrm{sca}}=1$, with most of the scattered light in the forward halo. Imagine a white twin of our ring. Its particles scatter evenly in all directions the light that ours absorb. With diffraction included, the twin has $Q_{\mathrm{sca}}=2$. Only about $2.5\times10^{-7}$ of the evenly scattered light would fall inside even the 1000 µrad cone, so the two rings dim the star equally to the precision used here. Lit by the Sun and viewed far from the forward direction, the twin shines while our black ring is almost dark. The dimming hardly depends on whether the light that strikes a particle is absorbed or scattered widely. The brightness depends on it strongly.

<a id="theory-22.3.2-p20"></a>
Compare the same patch at the same wavelength and viewing tilt $\mu$. Divide the radiance by the incident solar irradiance, then by the fractional dimming. If the dimming measures full extinction, the column cancels and $I/[S(1-T)]\approx(Q_{\mathrm{sca}}/Q_{\mathrm{ext}})p(\theta)$ [[8]](#lumme "Lumme (2000) · p. 571, Eq. 24 · Ratio of surface brightness to occultation dimming for an optically thin coma, with no correction for a finite aperture."). Here the extinction efficiency is $Q_{\mathrm{ext}}=C_{\mathrm{ext}}/(\pi a^2)=2$. Doubling the sunlight doubles $I$ but leaves this ratio unchanged. Our wide cone records 0.0105 instead of 0.020, so the ratio would come out 1.9 times too large.

### Try a changed case

<a id="theory-22.3.2-p21"></a>
Start each time from the broad, uniform 1 mm ring seen through 100 µrad, which reads 0.0084. Predict each reading and identify the case where the model fails.

1. The receiver moves twice as far from the ring and keeps its acceptance angle.
2. The wavelength halves to 0.25 µm.
3. The radius grows tenfold at fixed particle count per square metre. Scale the geometric depth by the square of the radius ratio and check the slant depth before using the formula.

<a id="theory-22.3.2-p22"></a>
*Answers.*

1. Still 0.0084, if the ring fills the larger patch. Its radius on the sky is now 20 km.
2. It falls to 0.0062. The halo is half as wide, so more of it enters the cone.
3. We cannot predict the new depth with this model. Substitution gives a formal normal depth of 0.524. Dividing by $\mu=0.5$ predicts about 105% loss, which is impossible. Each particle has 100 times the shadow area, so the geometric depth becomes 0.5 and the slant depth 1. The ring is no longer thin and the first-order formula fails. Keep the number *or* the shadow area fixed, and say which.

### What did the ring tell us?

<a id="theory-22.3.2-p23"></a>
Both receivers in the opening were right. The ring took the same light out of the direct beam each time. They disagreed about how much of the turned light to count.

| To find | We need |
| --- | --- |
| Light lost from this reading | The signal with and without the ring |
| Geometric depth | That loss, the slant, the wavelength, the acceptance angle, the particle sizes and a uniform ring across the whole patch |
| Particle size | For one size in a uniform ring, a known geometric depth or additional measurements to constrain it, with calibrated angles and wavelengths |
| Ring brightness | Nearly unattenuated sunlight of known irradiance, slant geometric depth, scattering efficiency and the phase function at the viewing angle |

> A dimming tells us how much light the receiver failed to count. For a thin, uniform ring that fills the cone, correcting for the missed halo and the tilt gives projected grain area per unit ring area. Converting that area to mass also requires particle sizes and densities. Report the acceptance half-angle with the optical depth.

<a id="theory-22.3.2-p24"></a>
Keep the half-angle at 100 µrad and the grain radius at 1 mm. At wavelengths of 0.25, 0.50 and 1 µm the apparent depths are 0.0062, 0.0084 and 0.0095. Longer wavelengths spread the halo wider, so the receiver misses more light. The transmitted star would look slightly bluer. If a star behind interstellar dust looks redder instead, what can that tell us about the grains? Compare [the light lost in two bands](interstellar-extinction.md#theory-22.4.1-p6).

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="bh"></a>
[1] C. F. Bohren and D. R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pp. 108–111, Eqs. 4.67, 4.72–4.73 and detector acceptance. Return to [the two shadow areas](#theory-22.3.1-p2), [the diffraction pattern](#theory-22.3.1-p8) or [the receiver](#theory-22.3.1-p14).

<a id="wyant"></a>
[2] J. C. Wyant and K. Creath (1992). Basic wavefront aberration theory for optical metrology. In *Applied Optics and Optical Engineering*, Vol. XI, Academic Press. [Authors’ PDF](https://wp.optics.arizona.edu/jcwyant/wp-content/uploads/sites/13/2016/08/03-BasicAberrations_and_Optical_Testing.pdf). P. 6, Eq. 4. The source treats light focused by a clear lens. [Return to the collected fraction](#theory-22.3.1-p6).

<a id="nicholson"></a>
[3] P. D. Nicholson and others (2020). Occultation observations of Saturn’s rings with Cassini VIMS. *Icarus* 344, 113356. [doi:10.1016/j.icarus.2019.06.017](https://doi.org/10.1016/j.icarus.2019.06.017). Page numbers refer to the version read, [arXiv:1907.06980v1](https://arxiv.org/abs/1907.06980v1). PDF p. 9, stellar diameters. PDF pp. 14 and 28, signals above the clear star. Return to [the size of a star](#theory-22.3.1-p13) or [ring edges](#theory-22.3.2-p15).

<a id="harbison"></a>
[4] R. A. Harbison, P. D. Nicholson and M. M. Hedman (2013). The smallest particles in Saturn’s A and C rings. *Icarus* 226, 1225–1240. [doi:10.1016/j.icarus.2013.08.015](https://doi.org/10.1016/j.icarus.2013.08.015). Page numbers refer to the version read, [arXiv:1312.2927v1](https://arxiv.org/abs/1312.2927v1). PDF p. 14, the Sun’s diameter. PDF p. 18, on-Sun and wider-angle transmission. Return to [the Sun as a source](#theory-22.3.1-p13) or [two cones in one view](#theory-22.3.2-p16).

<a id="cuzzi"></a>
[5] J. N. Cuzzi, G. Filacchione and E. A. Marouf (2018). The rings of Saturn. In *Planetary Ring Systems*, Cambridge University Press, pp. 51–92. [doi:10.1017/9781316286791.003](https://doi.org/10.1017/9781316286791.003). P. 51, normal optical depth. P. 53, Eq. 3.2, aperture and extinction efficiency. Return to [the diffracted light](#theory-22.3.2-p7), [the reported depth](#theory-22.3.2-p11) or [radio occultations](#theory-22.3.2-p17).

<a id="holberg"></a>
[6] J. B. Holberg, P. D. Nicholson, R. G. French and J. L. Elliot (1987). Stellar occultation probes of the Uranian rings at 0.1 and 2.2 µm: a comparison of Voyager UVS and Earth-based results. *The Astronomical Journal* 94, 178. [doi:10.1086/114462](https://doi.org/10.1086/114462). We read only the [abstract](https://ntrs.nasa.gov/citations/19870059400). The two data sets differ in wavelength as well as distance. [Return to the Uranus comparison](#theory-22.3.2-p26).

<a id="burns"></a>
[7] J. A. Burns, D. P. Hamilton and M. R. Showalter (2001). Dusty rings and circumplanetary dust: observations and simple physics. In *Interplanetary Dust*, Springer, pp. 641–725. [doi:10.1007/978-3-642-56428-4_13](https://doi.org/10.1007/978-3-642-56428-4_13). Page numbers refer to the [authors’ manuscript](https://www.astro.umd.edu/~hamilton/research/preprints/BurHamSho01.pdf). P. 5, Eq. 2. [Return to the ring’s brightness](#theory-22.3.2-p18).

<a id="lumme"></a>
[8] K. Lumme (2000). Scattering properties of interplanetary dust particles. In M. I. Mishchenko, J. W. Hovenier and L. D. Travis (eds.), *Light Scattering by Nonspherical Particles*, Academic Press, pp. 555–583. [doi:10.1016/B978-012498660-2/50046-X](https://doi.org/10.1016/B978-012498660-2/50046-X). P. 571, Eq. 24, for a comet’s coma. [Return to combining the measurements](#theory-22.3.2-p20).
