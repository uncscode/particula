---
theorySection: true
theorySymbols:
  D: diameter@theory-8.2.1-p1
  G: local-projected-area@theory-8.2.1-p1
  C: local-scattering-cross-section@theory-8.2.1-p1
  Q: local-scattering-efficiency@theory-8.2.1-p1
  λ: local-vacuum-wavelength@theory-8.2.1-p4
  π: local-circle-constant@theory-8.2.1-p4
  n: local-real-index@theory-8.2.1-p4
  x: local-size-parameter@theory-8.2.1-p4
  m: local-complex-index@theory-8.2.1-p4
  l: local-wave-order@theory-8.2.1-p6
  a: local-electric-coefficient@theory-8.2.1-p6
  b: local-magnetic-coefficient@theory-8.2.1-p6
  ψ: local-regular-wave@theory-8.2.1-p8
  ξ: local-outgoing-wave@theory-8.2.1-p8
  c: local-inside-magnetic-amplitude@theory-8.2.1-p9
  d: local-inside-electric-amplitude@theory-8.2.1-p9
  i: local-imaginary-unit@theory-8.2.1-p8
  f: local-form-factor@theory-8.2.2-p7
  u: local-phase-spread@theory-8.2.2-p7
  θ: local-scattering-angle@theory-8.2.2-p7
  μ: local-cosine-of-angle@theory-8.2.2-p7
  S: local-scattering-amplitude@theory-8.2.2-p8
  ρ: local-central-phase-delay@theory-8.2.3-p3
  L: local-shape-factor@theory-8.2.4-p3
  r: local-long-to-short-ratio@theory-8.2.4-p5
  e: local-eccentricity@theory-8.2.4-p5
  t: local-axial-fraction@theory-8.2.5-p7
  E: local-electric-field@theory-8.2.4-p6
  V: local-particle-volume@theory-8.2.4-p6
  α: local-polarizability-volume@theory-8.2.4-p6
description: Double the size of a sphere, test two shortcuts for its scattered power and find out when a sphere can stand in for a particle of another shape.
---

# 8.2 Sphere scattering, asymptotic limits and morphology

<a id="theory-8.2"></a>
<a id="theory-8.2-fig1"></a>
![The same light reaches two lossless spheres, one 500 nm wide and the other 1000 nm. Bars show total scattered power. The small sphere fills one block. The large sphere fills 3.75 blocks, just short of a dashed outline at four, the factor by which its projected area grows.](../../images/sphere-limits/toc.svg)

<a id="theory-8.2-p1"></a>
Take the lossless 500 nm sphere from [Section 8.1](cross-sections.md) and make it twice as wide. Seen along the beam, its disc now covers four times the area. Does it scatter four times the light? Keep everything else fixed. One uniform sphere of index 1.5 sits in surroundings of index 1, lit by a steady plane wave with a vacuum wavelength of 550 nm. Going from 500 to 1000 nm multiplies the total scattered power by 3.755. Going from 25 to 50 nm multiplies it by 64.23. Something besides area changes when a sphere grows. Its size relative to the wavelength sets how the light scattered from its different parts adds up. That same idea tells us when a short formula can replace the full calculation. It also leads to a harder question. If the particle is stretched, can a sphere still stand in for it?

## Knowledge graph

<a id="theory-8.2-fig2"></a>
![Two regions overlap in the same sphere, calculated with a different model on each side. On the left, the sphere’s full solution checks the Rayleigh formula for small spheres, giving the formula error. On the right, the sphere replaces a particle stretched 2\:1 at equal volume, giving the shape error. Both shapes there use the dipole approximation, at 10 nm only. Both errors are measured in total scattered power, and direction needs its own test. Index contrast shifts Rayleigh’s size limit, though weaker contrast does not make it work at 500 nm. Stronger contrast widens the shape gap in the 10 nm example. A Diameter column draws both spheres to the same scale as the light wave, so the 10 nm sphere is a barely visible dot. At 10 nm Rayleigh is 0.02% low. The sphere’s power is 26% low with the electric field along the particle’s long axis, 15% high across it and 3.2% low averaged over random orientations, which is not drawn. At 500 nm Rayleigh gives 4.6 times the full power, and the shape error is not calculated.](../../images/sphere-limits/graph.svg)

<a id="theory-8.2-p2"></a>
Start with the sphere in the middle. It enters two comparisons, with a different model in each. On the left, its full solution checks the Rayleigh formula, a shortcut for small spheres. On the right, the sphere stands in for a stretched particle of the same volume, and both shapes are treated as simple dipoles. At 10 nm the Rayleigh formula is only 0.02% low for a sphere. Yet the sphere can miss the stretched particle’s scattered power by 26%, depending on which way the electric field points. The double-headed arrows show that direction. Averaged over random orientations, the sphere is 3.2% low. A good formula for the wrong shape still gives the wrong answer.

<a id="theory-8.2-p3"></a>
Now follow index contrast, which measures how far the particle’s refractive index is from that of its surroundings. In our host of index 1 it is simply the particle’s index minus 1. Contrast shifts the size at which the Rayleigh formula loses accuracy, and a stronger contrast widens the shape error of our small stretched particle. Size matters on both sides too. At 500 nm the Rayleigh formula gives 4.6 times the full power, and weakening the contrast does not rescue it. The dipole model behind our shape comparison no longer applies there, so the map marks that error as not calculated. What does the full solution know about size that the Rayleigh formula leaves out?

<a id="theory-8.2.1"></a>
## 8.2.1 Size parameter and the sphere solution

<a id="theory-8.2.1-p1"></a>
Keep the light fixed and count the total power scattered in all directions. For a sphere of diameter $D$ in metres, dividing that power by the incident irradiance gives the scattering cross section $C_{\mathrm{sca}}$ in m². The efficiency $Q_{\mathrm{sca}}=C_{\mathrm{sca}}/G$ compares it with the projected area $G=\pi D^2/4$, [as in Section 8.1](cross-sections.md#theory-8.1.2-p2). Doubling the diameter always multiplies $G$ by four. Any other change in scattered power has to come from $Q_{\mathrm{sca}}$.

| Diameter doubles | $Q_{\mathrm{sca}}$ before | $Q_{\mathrm{sca}}$ after | Scattered power |
| --- | ---: | ---: | ---: |
| 25 to 50 nm | 0.0000961 | 0.001542 | 64.23× |
| 250 to 500 nm | 0.6544 | 3.325 | 20.32× |
| 500 to 1000 nm | 3.325 | 3.121 | 3.755× |

<a id="theory-8.2.1-p2"></a>
For the tiny sphere, the efficiency grows 16-fold on top of the fourfold area. From 500 to 1000 nm it falls by 6%, so the power rises by a little less than the area. Landing that close to four is a coincidence of this size. Start at 600 nm and doubling the diameter multiplies the power by only 2.10. You can reproduce the first and last rows with Particula, which takes the radius and the vacuum wavelength.

```python
from particula.optics import get_cross_sections, get_mie_efficiencies

vacuum_wavelength = 550e-9  # m
incident_irradiance = 1.0  # W/m²

for small_diameter in (25e-9, 500e-9):  # m
    particle_diameters = [small_diameter, 2 * small_diameter]  # m
    particle_radii = [diameter / 2 for diameter in particle_diameters]  # m
    efficiencies = get_mie_efficiencies(
        particle_radii, vacuum_wavelength, 1.5, medium_index=1.0
    )
    cross_sections = get_cross_sections(efficiencies, particle_radii)  # m²
    scattered_power = incident_irradiance * cross_sections.scattering  # W
    doubling_ratio = scattered_power[1] / scattered_power[0]
    small_efficiency, large_efficiency = efficiencies.scattering
    print(
        f"{particle_diameters[0] * 1e9:.0f} to "
        f"{particle_diameters[1] * 1e9:.0f} nm: "
        f"scattered power x {doubling_ratio:.3f}, "
        f"scattering efficiency {small_efficiency:.4g} to "
        f"{large_efficiency:.4g}"
    )
```

<a id="theory-8.2.1-p3"></a>
It prints ratios of 64.233 and 3.755. For the larger pair, the power in a 1 W m⁻² beam climbs from $6.528\times10^{-13}$ to $2.451\times10^{-12}$ W. The [sphere-scattering guide](../../guide/optics/sphere-scattering.md) covers other inputs and hosts.

### Measure the sphere with the wave

<a id="theory-8.2.1-p4"></a>
What changes for the wave when the diameter changes? A sphere is large or small only by comparison with the wavelength around it. Let $\lambda_0$ be the vacuum wavelength in metres and $n_{\mathrm{host}}$ the real index of the lossless surroundings. With the circle constant $\pi$, the size parameter $x$ is the sphere’s circumference divided by the wavelength in the host. The other input is the relative index $m_{\mathrm{rel}}$, the particle’s complex index $m$ divided by the host’s index [[1]](#bh "Bohren & Huffman (1983) · p. 100, unnumbered displays · Size parameter and relative refractive index."). Both are dimensionless,

<a id="theory-8.2.1-eq1"></a>
[Equation 8.2.1.1](#theory-8.2.1-eq1)

$$
x=\frac{\pi D n_{\mathrm{host}}}{\lambda_0},\qquad
m_{\mathrm{rel}}=\frac{m}{n_{\mathrm{host}}}.
$$

<a id="theory-8.2.1-p5"></a>
Our particle is lossless with a real index $n=1.5$ and the host index is 1, so $m_{\mathrm{rel}}=1.5$. The size parameter is 0.286 at 50 nm, 2.856 at 500 nm and 5.712 at 1000 nm. At 50 nm the whole sphere feels nearly the same field at any instant. At 500 nm different parts sit at different phases of the wave.

<a id="theory-8.2.1-p6"></a>
The full solution, often called Mie theory, handles those phases by splitting the scattered wave into orders, numbered $\ell=1$, 2, 3 and upward. Each order has its own angular patterns. The first holds the two simplest, an electric dipole, like two opposite charges oscillating back and forth, and its magnetic counterpart. Higher orders describe finer variation around the sphere. The complex numbers $a_\ell$ and $b_\ell$ say how strongly the sphere excites the electric and magnetic wave of each order. Over all directions the orders carry power separately, so their squared sizes add. The factor $2\ell+1$ is the weight of each order in that total [[1]](#bh "Bohren & Huffman (1983) · p. 103, Eq. 4.61, with p. 72 for the efficiency · Scattering cross section as a sum over orders."),

<a id="theory-8.2.1-eq2"></a>
[Equation 8.2.1.2](#theory-8.2.1-eq2)

$$
Q_{\mathrm{sca}}=\frac{2}{x^2}\sum_{\ell=1}^{\infty}(2\ell+1)
\left(|a_\ell|^2+|b_\ell|^2\right).
$$

<a id="theory-8.2.1-p7"></a>
The coefficients depend only on $x$ and $m_{\mathrm{rel}}$, which is why those two numbers settle the efficiency of a uniform, nonmagnetic sphere.

<details class="theory-proof">
<summary>Show full derivation · Match the fields and find the coefficients</summary>

<a id="theory-8.2.1-p8"></a>
Use the time factor $\exp(-i\omega t)$ with $i^2=-1$, [as in Section 8.1](cross-sections.md#theory-8.1.1-p2). Two functions describe how each order varies with distance from the centre. With the spherical Bessel functions $j_\ell$ and $y_\ell$, define $\psi_\ell(z)=z\,j_\ell(z)$, which stays finite at the centre, and $\xi_\ell(z)=z\,[j_\ell(z)+i\,y_\ell(z)]$, which describes a wave travelling outward. Here $z$ is a dimensionless argument, unlike the distance $z$ in Section 8.1. The plus sign goes with our time factor. A prime means a derivative with respect to the function’s own argument.

<a id="theory-8.2.1-p9"></a>
Just outside the surface, the incident wave contributes $\psi_\ell(x)$ and the scattered wave subtracts its coefficient times $\xi_\ell(x)$. Just inside, the wave has argument $m_{\mathrm{rel}}x$ and unknown amplitude $d_\ell$ for the electric type or $c_\ell$ for the magnetic type. The components of the electric and magnetic fields along the surface [must match](cross-sections.md#theory-8.1.3-p9), which gives two conditions for each type [[1]](#bh "Bohren & Huffman (1983) · p. 100, Eq. 4.51 · Surface conditions, here multiplied by the size parameter and written for equal permeabilities.").

<a id="theory-8.2.1-eq3" tabindex="-1"></a>
[Equation 8.2.1.3](#theory-8.2.1-eq3) · Matching at the surface

$$
\begin{aligned}
\psi_\ell(x)-a_\ell\xi_\ell(x)&=d_\ell\,\psi_\ell(m_{\mathrm{rel}}x),\\
m_{\mathrm{rel}}\left[\psi_\ell'(x)-a_\ell\xi_\ell'(x)\right]&=d_\ell\,\psi_\ell'(m_{\mathrm{rel}}x),\\
m_{\mathrm{rel}}\left[\psi_\ell(x)-b_\ell\xi_\ell(x)\right]&=c_\ell\,\psi_\ell(m_{\mathrm{rel}}x),\\
\psi_\ell'(x)-b_\ell\xi_\ell'(x)&=c_\ell\,\psi_\ell'(m_{\mathrm{rel}}x).
\end{aligned}
$$

<a id="theory-8.2.1-p10"></a>
Eliminate $d_\ell$ from the first pair and $c_\ell$ from the second. The scattering coefficients follow [[1]](#bh "Bohren & Huffman (1983) · p. 101, Eqs. 4.56–4.57 · Sphere coefficients for equal permeabilities.").

<a id="theory-8.2.1-eq4" tabindex="-1"></a>
[Equation 8.2.1.4](#theory-8.2.1-eq4) · Scattering coefficients

$$
\begin{aligned}
a_\ell&=\frac{m_{\mathrm{rel}}\psi_\ell(m_{\mathrm{rel}}x)\psi_\ell'(x)-\psi_\ell(x)\psi_\ell'(m_{\mathrm{rel}}x)}
{m_{\mathrm{rel}}\psi_\ell(m_{\mathrm{rel}}x)\xi_\ell'(x)-\xi_\ell(x)\psi_\ell'(m_{\mathrm{rel}}x)},\\[6pt]
b_\ell&=\frac{\psi_\ell(m_{\mathrm{rel}}x)\psi_\ell'(x)-m_{\mathrm{rel}}\psi_\ell(x)\psi_\ell'(m_{\mathrm{rel}}x)}
{\psi_\ell(m_{\mathrm{rel}}x)\xi_\ell'(x)-m_{\mathrm{rel}}\xi_\ell(x)\psi_\ell'(m_{\mathrm{rel}}x)}.
\end{aligned}
$$

<a id="theory-8.2.1-p11"></a>
Set $m_{\mathrm{rel}}=1$ and both numerators vanish. A sphere that matches its host scatters nothing at any size. For the efficiency, write the wavenumber in the host as $2x/D$. The published sum for the cross section then becomes the first line below, and dividing by $G=\pi D^2/4$ gives [Equation 8.2.1.2](#theory-8.2.1-eq2).

<a id="theory-8.2.1-eq5" tabindex="-1"></a>
[Equation 8.2.1.5](#theory-8.2.1-eq5) · From area to efficiency

$$
\begin{aligned}
C_{\mathrm{sca}}&=\frac{\pi D^2}{2x^2}\sum_{\ell=1}^{\infty}(2\ell+1)
\left(|a_\ell|^2+|b_\ell|^2\right),\\
Q_{\mathrm{sca}}&=\frac{4C_{\mathrm{sca}}}{\pi D^2}.
\end{aligned}
$$

<a id="theory-8.2.1-p12"></a>
The sum is infinite, but for our spheres the terms fall away quickly once $\ell$ passes $x$. Particula stops at $x+4.05x^{1/3}+2$, rounded up, which is 11 orders at 500 nm and 15 at 1000 nm. At 500 nm the running total is 1.371 after one order, 3.164 after two, 3.322 after three and 3.3246 after five. A separate high-precision sum with 20 more orders changed none of the digits shown here.

</details>

<a id="theory-8.2.1-p13"></a>
The orders explain the odd ratio. At 50 nm the electric dipole supplies practically all the scattered power. At 500 nm the first order supplies 41% and the second 54%. By 1000 nm the first order has shrunk below 2%, and orders four to six carry most of the power. As the sphere grows, each order rises and falls on its own schedule, so the total need not follow any single power of diameter.

<a id="theory-8.2.1-p14"></a>
A computer adds these orders in an instant. A simple law tells us more about why the answer changes, provided we know where it stops working. When can we keep only the leading part of the electric dipole?

<a id="theory-8.2.2"></a>
## 8.2.2 Small-particle and weak-contrast limits

<a id="theory-8.2.2-p1"></a>
Shrink the sphere until the field is nearly uniform across it, both outside and inside. Every bit of material then responds in step, and the whole sphere radiates as one dipole. The scattered amplitude grows with the volume, $D^3$, so the power grows as $D^6$. Doubling the diameter gives $2^6=64$. This is the Rayleigh limit. It requires $x\ll1$ and also $|m_{\mathrm{rel}}|x\ll1$, because the wavelength inside our higher-index sphere is shorter [[1]](#bh "Bohren & Huffman (1983) · p. 136, text above Eq. 5.12 · Two conditions for the small-sphere limit.") [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · §7.1, p. 206 · Rayleigh conditions on the outside and inside size parameters."). The efficiency holds four of the six powers of diameter, and the projected area supplies the other two [[1]](#bh "Bohren & Huffman (1983) · p. 135, Eq. 5.8 · Rayleigh scattering efficiency."),

<a id="theory-8.2.2-eq1"></a>
[Equation 8.2.2.1](#theory-8.2.2-eq1)

$$
Q_{\mathrm{sca}}\approx\frac{8}{3}x^4
\left|\frac{m_{\mathrm{rel}}^2-1}{m_{\mathrm{rel}}^2+2}\right|^2.
$$

<details class="theory-proof">
<summary>Show full derivation · From the first order to the sixth power</summary>

<a id="theory-8.2.2-p2"></a>
Keep only $\ell=1$ and take the leading term of each [radial function](#theory-8.2.1-p8) for a small argument $z$. They are $\psi_1\approx z^2/3$, $\psi_1'\approx2z/3$, $\xi_1\approx-i/z$ and $\xi_1'\approx i/z^2$. Put them into the numerator and denominator of $a_1$ in [Equation 8.2.1.4](#theory-8.2.1-eq4).

<a id="theory-8.2.2-eq2" tabindex="-1"></a>
[Equation 8.2.2.2](#theory-8.2.2-eq2) · The electric dipole coefficient

$$
\begin{aligned}
a_1&\approx\frac{\tfrac{2}{9}m_{\mathrm{rel}}x^3\left(m_{\mathrm{rel}}^2-1\right)}
{\tfrac{i}{3}m_{\mathrm{rel}}\left(m_{\mathrm{rel}}^2+2\right)}\\
&=-\frac{2i}{3}x^3\,\frac{m_{\mathrm{rel}}^2-1}{m_{\mathrm{rel}}^2+2}.
\end{aligned}
$$

<a id="theory-8.2.2-p3"></a>
In $b_1$ the leading terms cancel, leaving a coefficient of order $x^5$. Every higher order is at least as small. Put $a_1$ alone into [Equation 8.2.1.2](#theory-8.2.1-eq2), where $2\ell+1=3$, to obtain [Equation 8.2.2.1](#theory-8.2.2-eq1). Then multiply by $G$ and write out $x$.

<a id="theory-8.2.2-eq3" tabindex="-1"></a>
[Equation 8.2.2.3](#theory-8.2.2-eq3) · Power grows as the sixth power of diameter

$$
C_{\mathrm{sca}}\approx\frac{2\pi^5}{3}\,
\frac{n_{\mathrm{host}}^4D^6}{\lambda_0^4}
\left|\frac{m_{\mathrm{rel}}^2-1}{m_{\mathrm{rel}}^2+2}\right|^2.
$$

<a id="theory-8.2.2-p4"></a>
With the light and both indices fixed, replacing $D$ by $2D$ multiplies the cross section by $2^6=64$.

</details>

<a id="theory-8.2.2-p5"></a>
How small is small enough? That depends on the error you can live with. Suppose we accept an error of up to 5% in total scattered power. This is our illustrative choice. We measure the error as the shortcut minus the full sphere, divided by the full sphere. The Rayleigh formula is 0.5% low at 50 nm and 1% low at 100 nm. Its error then changes sign. At 250 nm it is 47% high, and at 500 nm it gives 4.6 times the full power. Its doubling ratio stays at 64 while the real one has dropped to 3.755.

### Let each part scatter on its own

<a id="theory-8.2.2-p6"></a>
Now suppose the sphere is too large for one dipole, but its index barely differs from the host. The incident wave passes through almost undisturbed. Each small piece of the sphere scatters that wave as if the others were absent, and we add the wavelets with their phases. This is the Rayleigh–Gans approximation. It has two conditions of its own, $|m_{\mathrm{rel}}-1|\ll1$ and $x|m_{\mathrm{rel}}-1|\ll1$ [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · §7.2, p. 209 · Rayleigh–Gans conditions on contrast and accumulated phase."). The first keeps the bending and reflection weak. The second keeps the wave inside from slipping far out of phase with the wave outside. The size parameter itself can be large if the contrast is small enough.

<a id="theory-8.2.2-p7"></a>
Let $\theta$ be the angle between the incident and scattered directions, and let $\mu=\cos\theta$. Wavelets from different parts of the sphere are in step straight ahead and drift apart to the side. The form factor $f$ is the amplitude that survives, as a signed ratio to the fully in-step amplitude. It depends on $u=2x\sin(\theta/2)$, the largest phase difference in radians between the centre and the edge, through $f=3(\sin u-u\cos u)/u^3$ [[1]](#bh "Bohren & Huffman (1983) · p. 163, unnumbered, between Eqs. 6.12 and 6.13 · Form factor of a uniform sphere."). As $u$ goes to zero, $f$ goes to 1. Each wavelet also has the angular pattern of a dipole, which for unpolarized light contributes the weight $1+\mu^2$. Adding the power over all angles gives

<a id="theory-8.2.2-eq4"></a>
[Equation 8.2.2.4](#theory-8.2.2-eq4)

$$
Q_{\mathrm{sca}}\approx\frac{4}{9}\,|m_{\mathrm{rel}}-1|^2x^4
\int_{-1}^{1}f^2\left(1+\mu^2\right)d\mu .
$$

<details class="theory-proof">
<summary>Show full derivation · Add the wavelets, then the angles</summary>

<a id="theory-8.2.2-p8"></a>
Let $S_1$ and $S_2$ be the dimensionless scattering amplitudes for light polarized perpendicular and parallel to the plane that holds the incident and scattered directions. Start from the published weak-contrast amplitudes [[1]](#bh "Bohren & Huffman (1983) · p. 161, Eq. 6.9 · Rayleigh–Gans amplitudes, linear in the relative index minus one."). For a sphere, the wavenumber cubed times the volume is $4\pi x^3/3$, which turns them into

<a id="theory-8.2.2-eq5" tabindex="-1"></a>
[Equation 8.2.2.5](#theory-8.2.2-eq5) · Weak-contrast amplitudes

$$
\begin{aligned}
|S_1|&=\frac{2}{3}x^3\,|m_{\mathrm{rel}}-1|\,|f|,\\
|S_2|&=|S_1|\,|\mu|.
\end{aligned}
$$

<a id="theory-8.2.2-p9"></a>
For unpolarized light, average the two squared amplitudes. Dividing by the square of the host wavenumber, $2x/D$, gives the scattering cross section per unit solid angle [[1]](#bh "Bohren & Huffman (1983) · p. 71, Eq. 3.26 · Scattering cross section as an integral over angle. The average over polarization is our step."). The integral around the beam contributes $2\pi$, and dividing by $G$ leaves a factor of $1/x^2$. For the total power from a sphere, polarized light gives the same result. The efficiency is

<a id="theory-8.2.2-eq6" tabindex="-1"></a>
[Equation 8.2.2.6](#theory-8.2.2-eq6) · Integrate over angle

$$
\begin{aligned}
Q_{\mathrm{sca}}&=\frac{1}{x^2}\int_{-1}^{1}\left(|S_1|^2+|S_2|^2\right)d\mu\\
&=\frac{4}{9}\,|m_{\mathrm{rel}}-1|^2x^4\int_{-1}^{1}f^2\left(1+\mu^2\right)d\mu .
\end{aligned}
$$

<a id="theory-8.2.2-p10"></a>
As a check, let $x$ go to zero. Then $f$ goes to 1, the integral goes to $8/3$ and $Q_{\mathrm{sca}}$ goes to $\tfrac{32}{27}|m_{\mathrm{rel}}-1|^2x^4$. The Rayleigh result in [Equation 8.2.2.1](#theory-8.2.2-eq1) becomes the same expression at weak contrast, because its index factor tends to $\tfrac{2}{3}(m_{\mathrm{rel}}-1)$. Replacing the linear factor $\tfrac{2}{3}(m_{\mathrm{rel}}-1)$ by the full Rayleigh factor gives a second version. The two agree at weak contrast, but at $m_{\mathrm{rel}}=1.5$ the linear version gives an efficiency 1.284 times as large. For our 500 nm sphere, using the full Rayleigh factor in place of the linear one moves the error from −3.3% to −24.7%, so say which one you used.

</details>

### A match that does not last

<a id="theory-8.2.2-p11"></a>
Return to index 1.5 and try it on our 500 nm sphere. [Equation 8.2.2.4](#theory-8.2.2-eq4), using the scattering amplitude linear in $m_{\mathrm{rel}}-1$, gives $Q_{\mathrm{sca}}=3.216$, just 3.3% below the full 3.325. It passes our 5% test. Should we trust it? The contrast is 0.5 and $x|m_{\mathrm{rel}}-1|$ is 1.43. Neither is much smaller than 1, so both conditions fail. Double the diameter and the shortcut gives 15.09 where the full solution gives 3.121. It is now 383% too high. The match at 500 nm was an accident of two curves crossing nearby.

<a id="theory-8.2.2-p12"></a>
[Figure 8.2.2.1](#theory-8.2.2-fig1) shows both shortcuts against the same full solution. In the upper panel, watch the Rayleigh curve leave the full curve near $x=1$. In the lower panel, find the 500 nm circle. It sits on a thin strip around the place where the Rayleigh–Gans error changes sign, and doubling the diameter carries it straight out to the square.

<a id="theory-8.2.2-fig1"></a>
![Upper panel, scattering efficiency against size parameter for index 1.5. The Rayleigh curve follows the full sphere at small size and then climbs far above it. The full curve passes 3.32 at 500 nm and 3.12 at 1000 nm, then swings mostly above a line at 2. Lower panel, the Rayleigh–Gans error against size parameter and index contrast. The error stays within 5% at weak contrast across the plotted sizes. At contrast 0.5 it is minus 3% at 500 nm, on a thin strip between too low and too high, and plus 383% at 1000 nm.](../../images/sphere-limits/limits.svg)

[Figure 8.2.2.1](#theory-8.2.2-fig1) · Total scattering by lossless spheres in a host of index 1. The upper panel fixes $n=1.5$ and labels the scattering efficiency $Q_{\mathrm{sca}}$ as $Q$. The solid curve gives the full sphere solution and the dashed curve gives the Rayleigh approximation. The lower panel shades the absolute percentage error of Rayleigh–Gans relative to the full sphere, using [Equation 8.2.2.4](#theory-8.2.2-eq4) on a grid of calculated points, with no smoothing between them. Circles mark 500 nm and squares mark 1000 nm at a vacuum wavelength of 550 nm, each calculated at its exact size.

<a id="theory-8.2.2-p13"></a>
There is a dependable way to bring the shortcut back. Keep both diameters and lower the particle’s index to 1.01, moving straight down in the lower panel. Now $x|m_{\mathrm{rel}}-1|$ is 0.029 at 500 nm and 0.057 at 1000 nm. The error is −1.1% at the first size and −1.0% at the second. Full theory multiplies the power by 18.76 on doubling, and the shortcut gives 18.77. This time the agreement survives the change because the conditions behind it hold. The Rayleigh formula gets no such help. At 500 nm it still gives six times the full power, since the sphere is no smaller.

<a id="theory-8.2.2-p14"></a>
One good number cannot vouch for a shortcut. Check its conditions, then change the size and see whether the agreement lasts. Our 1000 nm sphere at $n=1.5$ satisfies neither limit. Does life get simpler again if the sphere keeps growing?

<a id="theory-8.2.3"></a>
## 8.2.3 Large-particle behavior

<a id="theory-8.2.3-p1"></a>
Keep $n=1.5$ and let the sphere grow. The efficiency still swings, but the swings shrink overall. It goes from 3.121 at 1000 nm to 2.508 at 4000 nm and 2.036 at 20,000 nm. It is heading toward 2, the dotted line in [Figure 8.2.2.1](#theory-8.2.2-fig1) [[1]](#bh "Bohren & Huffman (1983) · §4.4.3, p. 107, unnumbered display, and p. 174, text above Eq. 7.8 · Extinction efficiency approaches 2, and equals scattering for a lossless sphere."). Why 2, when the rays that strike the sphere cover only one projected area?

<a id="theory-8.2.3-p2"></a>
The light is redirected in two ways. Rays that strike the sphere are reflected and bent out of the beam, which accounts for one projected area $G$. Light passing the edge spreads by diffraction, which accounts for a second $G$ [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · §7.4, pp. 211–212, Eqs. 7.9 and 7.12 · Ray tracing and diffraction each contribute one projected area."). The diffracted light leaves at small angles that shrink as the sphere grows. A detector facing the beam may collect most of it through a modest opening. The extinction cross section inferred from its reading then comes out closer to $G$. The sphere scatters the same light whether the opening is wide or narrow, and the reading depends on [what the detector counts](cross-sections.md#theory-8.1.3-p16).

<a id="theory-8.2.3-p3"></a>
Size alone does not guarantee this limit. Compare two paths of the same length, one through the centre of the sphere and one through the host. The wave inside falls behind. For our spheres the delay is twice the product $x|m_{\mathrm{rel}}-1|$ that limited Rayleigh–Gans. In radians, this phase delay $\rho$ is [[1]](#bh "Bohren & Huffman (1983) · p. 106, unnumbered · Phase difference between the central ray and the surrounding wave."),

<a id="theory-8.2.3-eq1"></a>
[Equation 8.2.3.1](#theory-8.2.3-eq1)

$$
\rho=2x\left(m_{\mathrm{rel}}-1\right).
$$

<a id="theory-8.2.3-p4"></a>
Hold the size parameter at 100, which is a diameter of about 17.5 µm in our light, and bring the particle’s index toward the host’s.

| Relative index | Phase delay (rad) | $Q_{\mathrm{sca}}$ |
| ---: | ---: | ---: |
| 1.5 | 100 | 2.094 |
| 1.01 | 2 | 1.613 |
| 1.0001 | 0.02 | 0.00020 |
| 1 | 0 | 0 |

<a id="theory-8.2.3-p5"></a>
All four spheres are equally large. The last one is optically absent, because nothing distinguishes it from its surroundings. Its scattered power is zero, so a percentage error has no value there. The limit of 2 belongs to a fixed, nonzero contrast, however small, with the size growing until the phase delay is large as well. Swap the order, matching the index first, and the answer is zero.

<a id="theory-8.2.3-p6"></a>
The second row falls between our two shortcuts. The sphere is far too large for the Rayleigh formula. Its contrast is weak, but $x|m_{\mathrm{rel}}-1|$ is 1, so the wave inside slips too far for Rayleigh–Gans. A third approximation, anomalous diffraction, covers spheres that are large but weakly contrasting. It needs $x\gg1$ and $|m_{\mathrm{rel}}-1|\ll1$, so that rays cross almost straight and interfere with the light passing outside [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · §7.3, p. 210 · Conditions for anomalous diffraction."). With a contrast of 0.5, our sphere does not meet the second condition at any size.

<a id="theory-8.2.3-p7"></a>
So far we have checked formulas for a sphere and never asked whether the particle is one. Now return to the other side of the [map](#theory-8.2-fig2). What if it isn’t?

<a id="theory-8.2.4"></a>
## 8.2.4 Shape, coatings and resonances

<a id="theory-8.2.4-p1"></a>
To test shape alone, reset the diameter to 10 nm. At this size we can treat the whole particle as one electric dipole, and we use that model for both shapes. For the sphere, it is within 0.023% of the full series. Keep the index at 1.5, the host at 1 and the wavelength at 550 nm. Now stretch the sphere like a grain of rice, into a prolate spheroid twice as long as it is wide, without changing its volume. It becomes 15.9 nm long and 7.9 nm wide. Does it scatter the same power?

<a id="theory-8.2.4-p2"></a>
That depends on how it lies in the electric field of the light, which we take to be linearly polarized. The field shifts charge toward opposite faces of the particle, and that charge weakens the field inside. Along the long axis the charged ends sit far apart and the weakening is small, so the particle responds strongly. Across the long axis the faces are close together and the response is weaker.

<a id="theory-8.2.4-p3"></a>
A single dimensionless number $L$ measures the weakening for a field along one axis. The values for the three axes add up to 1, so a sphere has $L=1/3$ in every direction [[1]](#bh "Bohren & Huffman (1983) · pp. 145–146, Eqs. 5.32–5.33 and the unnumbered sum rule · Ellipsoid response and its shape factors."). Our spheroid has $L=0.1736$ along its long axis and $0.4132$ across it. Let $C_{\mathrm{spheroid}}$ and $C_{\mathrm{sphere}}$ be the scattering cross sections of the two shapes, both in the dipole model. At equal volume the size and wavelength cancel, and a real relative index other than 1 leaves

<a id="theory-8.2.4-eq1"></a>
[Equation 8.2.4.1](#theory-8.2.4-eq1)

$$
\frac{C_{\mathrm{spheroid}}}{C_{\mathrm{sphere}}}
=\left[\frac{m_{\mathrm{rel}}^2+2}
{3\left[1+L\left(m_{\mathrm{rel}}^2-1\right)\right]}\right]^2 .
$$

<a id="theory-8.2.4-p4"></a>
For random orientations, average the scattered powers, giving the long axis one third of the weight and the two short axes the other two thirds [[1]](#bh "Bohren & Huffman (1983) · p. 152, Eq. 5.45 · Orientation average of the squared responses."). The last column gives the error made by using the sphere, relative to the spheroid. Along the long axis it is $1/1.355-1$, or −26.2%.

| Electric field on the spheroid | Spheroid / sphere | Error from using the sphere |
| --- | ---: | ---: |
| Along the long axis | 1.355 | −26.2% |
| Across the long axis | 0.873 | +14.6% |
| Mean over random orientations | 1.033 | −3.2% |

<details class="theory-proof">
<summary>Show full derivation · A stretched dipole at fixed volume</summary>

<a id="theory-8.2.4-p5"></a>
Let $r$ be the dimensionless ratio of the long axis to the short one. Fixed volume makes the full lengths $Dr^{2/3}$ and $Dr^{-1/3}$, where $D$ is the diameter of the original sphere. The shape factors depend on the eccentricity $e$, with $e^2=1-1/r^2$ [[1]](#bh "Bohren & Huffman (1983) · p. 146, Eq. 5.33 and the unnumbered sum rule · Shape factors of a prolate spheroid, here written with artanh.").

<a id="theory-8.2.4-eq2" tabindex="-1"></a>
[Equation 8.2.4.2](#theory-8.2.4-eq2) · Shape factors along and across the long axis

$$
\begin{aligned}
L_{\parallel}&=\frac{1-e^2}{e^2}\left(\frac{\operatorname{artanh}e}{e}-1\right),\\
L_{\perp}&=\frac{1-L_{\parallel}}{2}.
\end{aligned}
$$

<a id="theory-8.2.4-p6"></a>
Let $E$ be the applied field along one axis in V m⁻¹ and $V$ the particle’s volume in m³. The charge on the faces reduces the field inside by $L(m_{\mathrm{rel}}^2-1)$ times the inside field itself. Solve for the inside field. The excess dipole moment is proportional to the polarizability volume $\alpha$ in m³ [[1]](#bh "Bohren & Huffman (1983) · p. 145, Eq. 5.32 · Ellipsoid polarizability. The inside-field step is ours."). This $\alpha$ is unrelated to the absorption coefficient in Section 8.1.

<a id="theory-8.2.4-eq3" tabindex="-1"></a>
[Equation 8.2.4.3](#theory-8.2.4-eq3) · Inside field and response

$$
\begin{aligned}
E_{\mathrm{in}}&=E-L\left(m_{\mathrm{rel}}^2-1\right)E_{\mathrm{in}}\\
&=\frac{E}{1+L\left(m_{\mathrm{rel}}^2-1\right)},\\
\alpha&=\frac{V\left(m_{\mathrm{rel}}^2-1\right)}{1+L\left(m_{\mathrm{rel}}^2-1\right)}.
\end{aligned}
$$

<a id="theory-8.2.4-p7"></a>
A dipole radiates power in proportion to its squared moment, whichever way it points [[1]](#bh "Bohren & Huffman (1983) · p. 151, unnumbered · Scattering cross section of an ellipsoid at fixed orientation.").

<a id="theory-8.2.4-eq4" tabindex="-1"></a>
[Equation 8.2.4.4](#theory-8.2.4-eq4) · Scattering by the dipole

$$
C_{\mathrm{sca}}=\frac{1}{6\pi}
\left(\frac{2\pi n_{\mathrm{host}}}{\lambda_0}\right)^4\alpha^2 .
$$

<a id="theory-8.2.4-p8"></a>
Write this once for the spheroid and once with $L=1/3$ for the sphere. Their ratio is [Equation 8.2.4.1](#theory-8.2.4-eq1), since $V$, the wavelength and $m_{\mathrm{rel}}^2-1$ are common to both and cancel. At $m_{\mathrm{rel}}=1$ neither shape scatters, and the ratio becomes 0/0. As $r$ goes to 1, every $L$ goes to $1/3$ and the ratio returns to 1. Average the powers, as the table does. Squaring the average response instead gives 1.022 in place of 1.033.

</details>

<a id="theory-8.2.4-p9"></a>
The random mean passes our 5% test because the strong and weak directions partly cancel. A single particle held in one position can still miss by 26% or 15%. Stretch the particle to 3:1 at the same volume and even the random mean fails, at −6.6%. Weaker contrast has the opposite effect. Give the sphere and the 2:1 spheroid an index of 1.01 and the error along the long axis shrinks from −26.2% to −0.64%.

<a id="theory-8.2.4-p10"></a>
The 0.023% check of the dipole formula gave no warning of the shape error. It is a check for the sphere, and it places no bound on the terms left out for the spheroid. Keep these percentages at 10 nm. The dipole picture needs the whole particle, its long axis included, to be small in the host and in its own material. Our 500 nm sphere fails that, so stretching it calls for a full calculation for nonspherical particles. Particula’s sphere functions cannot supply one, and we have not calculated that case here.

### Which matters more here, shape or index?

<a id="theory-8.2.4-p11"></a>
How does the stretch compare with a change of material? Take mineral dust as a source of realistic numbers. In one chamber study of 19 dust samples, the real index averaged over wavelengths from 370 to 950 nm ranged from 1.48 to 1.55 [[3]](#dibiagio "Di Biagio et al. (2019) · p. 15518, Table 4 · Range of the wavelength-averaged real index across 19 dust samples."). Use those two values as inputs for our synthetic 10 nm sphere, and measure every change from the sphere at $n=1.5$. Moving to 1.48 lowers its scattering by 6.7%, and moving to 1.55 raises it by 17.3%. Stretching at $n=1.5$ raises the random mean by 3.3%, and the scattering by 35.5% with the field along the long axis. These are the table’s ratios, so the sphere is now the reference. In this example the index matters more for random orientations and the shape matters more for that aligned one.

<a id="theory-8.2.4-p12"></a>
The ranking belongs to this example alone. Real dust grains are usually far larger than 10 nm. The study also obtained its indices by assuming spheres [[3]](#dibiagio "Di Biagio et al. (2019) · §§3.2–3.3, pp. 15511–15512 · Index retrieval with Mie theory for homogeneous spheres."), so some shape error may already be folded into them.

### When the inside or the surface matters

<a id="theory-8.2.4-p13"></a>
Two particles can share an outer shape and still differ inside. One calculation of absorption placed a black-carbon inclusion in a larger sulfate sphere at 550 nm. Near the centre, the inclusion absorbed 2.81 times as much as it would without the sulfate. Moved off centre, it absorbed 1.89 times as much [[4]](#zhang "Zhang et al. (2022) · Supplementary Table 2, p. 19 · Modelled absorption enhancement for one inclusion at two positions."). The outer sphere and the ingredients were the same. A single averaged index, blind to position, could not tell those two apart. This model result for an absorbing particle puts no number on our lossless one.

<a id="theory-8.2.4-p14"></a>
Perfect spheres also have a feature that other shapes can lose. The fine spikes at the right of the upper panel in [Figure 8.2.2.1](#theory-8.2.2-fig1) are resonances, sizes at which one order of the wave builds up strongly inside the sphere. Published calculations tested much narrower ones in smooth, randomly oriented spheroids of index 1.4. A deformation of about a hundredth of a wavelength nearly removed the narrowest, while broader ones needed much more [[5]](#mishchenko-2010 "Mishchenko et al. (2010) · p. 47 · Small deformations nearly remove super-narrow resonances, and broader ones need larger deformations."). A narrow spike in a sphere calculation may not survive in a particle that is not a perfect sphere.

<a id="theory-8.2.4-p15"></a>
We kept the volume fixed when we stretched the sphere. That was a choice. What if we had matched something else?

<a id="theory-8.2.5"></a>
## 8.2.5 Equivalent spheres and aggregate structure

<a id="theory-8.2.5-p1"></a>
A stretched particle has more surface than the sphere of equal volume. To match the surface area of our 10 nm example, the replacement sphere must be 10.38 nm wide. That is only 3.8% wider, but small-particle scattering follows the sixth power of diameter. The error against the random mean flips from −3.2% to +20.8%. The particle never changed. Both spheres are fairly called equivalent, so the word means little until we say what was matched.

<details class="theory-proof">
<summary>Show full derivation · Match the surface area</summary>

<a id="theory-8.2.5-p7"></a>
Keep the axis ratio $r=2$ and the eccentricity $e$ from [the shape factors](#theory-8.2.4-p5), with $e^2=3/4$. Slice the spheroid into thin rings across its long axis. Let $t$ be the distance from the equator divided by the long semiaxis, so $t$ runs from 0 to 1 on either half. The radius of a ring is $\tfrac12 Dr^{-1/3}\sqrt{1-t^2}$ and its axial position is $\tfrac12 Dr^{2/3}t$. Multiply each circumference by the distance along the curved surface to the next ring. Sum over both halves and equate the result to the area of a sphere of diameter $D_{\mathrm{area}}$.

<a id="theory-8.2.5-eq1" tabindex="-1"></a>
[Equation 8.2.5.1](#theory-8.2.5-eq1) · Surface-equivalent diameter

$$
\begin{aligned}
\pi D_{\mathrm{area}}^2&=\pi D^2 r^{1/3}
\int_0^1\sqrt{1-e^2t^2}\,\mathrm{d}t\\
&=\frac{\pi D^2}{2}\,r^{-2/3}
\left(1+\frac{r\arcsin e}{e}\right),\\
D_{\mathrm{area}}&=1.03766\,D .
\end{aligned}
$$

<a id="theory-8.2.5-p8"></a>
The error is then $1.03766^6/1.03348-1$, or +20.8%.

</details>

<a id="theory-8.2.5-p2"></a>
Even a good match for one measurement can fail for another. Now change the size, the material and the measurement, and move from one particle to a population. A published calculation compared randomly oriented 2:1 prolate spheroids with spheres of the same surface area. For these shapes, that also matches the mean projected area [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · pp. 289–290 · Mean projected area of randomly oriented convex particles."). At a size parameter of 8, averaged over the population with projected area as the weight, we read the two extinction cross sections as agreeing to about 2%. Straight back toward the source, the spheroids scattered only about a fifth as much as the spheres [[2]](#mtl "Mishchenko, Travis & Lacis (2002) · p. 292, Fig. 10.12 and p. 294, Fig. 10.13, with pp. 286–287 for the inputs · Backscatter and extinction ratios for surface-equivalent spheroids."). Those values are read by eye from plots for a slightly absorbing material of index $1.53+0.008i$. They do not transfer to our single particle, but the lesson does. A lidar listens to backscatter, and a sphere that serves an extinction measurement well could mislead it badly.

<a id="theory-8.2.5-p3"></a>
Soot departs further from a sphere than our stretched grain. It is often a loose cluster of many small beads, and its total scattering and absorption can differ vastly from those of a sphere with the same volume [[5]](#mishchenko-2010 "Mishchenko et al. (2010) · p. 50 · Soot aggregates compared with volume-equivalent spheres."). The arrangement matters by itself. In a laboratory experiment, soot with a mobility diameter of 240 nm was coated, and the coating was then removed, leaving the clusters more compact. After a 30 nm coating had come and gone, scattering at 525 nm was 1.45 times its original value, while absorption was within about 5% of where it began [[6]](#demidov "Demidov et al. (2024) · §3.2.3, p. 12, and Fig. 6b,d, p. 13 · Scattering and absorption after coating and denuding soot."). Both numbers compare the soot with itself, so neither is the error of a sphere. They show one change of shape mattering much more for scattering than for absorption.

### Check the formula, then the shape

<a id="theory-8.2.5-p4"></a>
Begin with the quantity you need, such as total scattering, absorption or backscatter, and the error you can accept. Then keep two questions apart. Does the formula reproduce a sphere of this size and contrast? If you are unsure, run the full series. Does the sphere reproduce this particle? That needs a calculation or measurement for the actual shape. A pass on the first question says nothing about the second.

> A sphere is adequate when its error in the quantity you need is no larger than the error you can accept. Check that at your size, contrast and orientation, and say what the sphere was matched to.

<a id="theory-8.2.5-p5"></a>
Try a changed case before moving on. Keep the same light, host and index of 1.5. Someone has randomly oriented spheroids, twice as long as they are wide, each with the volume of a 100 nm sphere. They need the mean total scattered power to within 5%. For a 100 nm sphere the Rayleigh formula is within about 1%. Can they use it?

<a id="theory-8.2.5-p9"></a>
We cannot say yet. That 1% covers the formula for a sphere alone, close to a size where its error changes sign. Our 3.2% shape error came from a much smaller particle. At this volume the spheroid is about 159 nm long. Its half-length gives a size parameter of 0.91 in the host and 1.36 in its own material, and neither is small. The shape error needs its own calculation for nonspherical particles, averaged over orientation, and a backscatter measurement would need another.

<a id="theory-8.2.5-p6"></a>
Doubling the 500 nm sphere multiplied its scattered power by 3.755 because its size relative to the wavelength changed along with its area. That test followed one sphere at a time. Air holds many particles, with a range of sizes, and a beam loses a little light to each. If they scatter independently, their extinction cross sections add. [Section 8.3](population-extinction.md) takes that sum and follows the beam along its path.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="bh"></a>
[1] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pages refer to the 1998 paperback edition, Wiley-VCH printing, ISBN 9780471293408. Pp. 71–72, Eq. 3.26. Chapter 4, pp. 100–103, Eqs. 4.51, 4.56–4.57 and 4.61, and pp. 106–107. Chapter 5, pp. 135–136, Eq. 5.8, and pp. 145–146 and 151–152, Eqs. 5.32–5.33 and 5.45. Chapter 6, p. 161, Eq. 6.9, and p. 163. Chapter 7, p. 174. Return to [the size parameter](#theory-8.2.1-p4), [the sum over orders](#theory-8.2.1-p6), [surface matching](#theory-8.2.1-p9), [the coefficients](#theory-8.2.1-p10), [the small-sphere limit](#theory-8.2.2-p1), [the form factor](#theory-8.2.2-p7), [the weak-contrast amplitudes](#theory-8.2.2-p8), [the sum over angles](#theory-8.2.2-p9), [the limit of 2](#theory-8.2.3-p1), [the phase delay](#theory-8.2.3-p3), [the shape factors](#theory-8.2.4-p3), [the random mean](#theory-8.2.4-p4), [the prolate shape factors](#theory-8.2.4-p5), [the dipole response](#theory-8.2.4-p6) or [fixed orientation](#theory-8.2.4-p7).

<a id="mtl"></a>
[2] Michael I. Mishchenko, Larry D. Travis and Andrew A. Lacis (2002). *Scattering, Absorption, and Emission of Light by Small Particles*. Cambridge University Press. ISBN 9780521782524. [Authors’ electronic edition at NASA GISS](https://www.giss.nasa.gov/pubs/books/2002_Mishchenko_mi06300n/). Checked in the third electronic release, which keeps the printed page numbers. §§7.1–7.4, pp. 206 and 209–212, Eqs. 7.9 and 7.12. Pp. 286–287 and 289–290. P. 292, Fig. 10.12. P. 294, Fig. 10.13. Return to [the Rayleigh conditions](#theory-8.2.2-p1), [the Rayleigh–Gans conditions](#theory-8.2.2-p6), [the two projected areas](#theory-8.2.3-p2), [anomalous diffraction](#theory-8.2.3-p6) or [extinction and backscatter](#theory-8.2.5-p2).

<a id="dibiagio"></a>
[3] Claudia Di Biagio and others (2019). Complex refractive indices and single-scattering albedo of global dust aerosols in the shortwave spectrum and relationship to size and iron content. *Atmospheric Chemistry and Physics* 19, 15503–15531. [doi:10.5194/acp-19-15503-2019](https://doi.org/10.5194/acp-19-15503-2019). §§3.2–3.3, pp. 15511–15512, and Table 4, p. 15518. The 2023 [corrigendum](https://doi.org/10.5194/acp-19-15503-2019-corrigendum) leaves Table 4 unchanged. Return to [the index range](#theory-8.2.4-p11) or [the sphere assumption](#theory-8.2.4-p12).

<a id="zhang"></a>
[4] Jian Zhang and others (2022). Liquid-liquid phase separation reduces radiative absorption by aged black carbon aerosols. *Communications Earth & Environment* 3, 128. [doi:10.1038/s43247-022-00462-1](https://doi.org/10.1038/s43247-022-00462-1). Supplementary Table 2, p. 19, model with one inclusion and no organic phase. [Return to the moved inclusion](#theory-8.2.4-p13).

<a id="mishchenko-2010"></a>
[5] Michael I. Mishchenko and others (2010). *Polarimetric Remote Sensing of Solar System Objects*. Akademperiodyka. [arXiv:1010.1171](https://arxiv.org/abs/1010.1171). Pp. 47 and 50. The soot comparison summarizes earlier studies. Return to [narrow resonances](#theory-8.2.4-p14) or [soot aggregates](#theory-8.2.5-p3).

<a id="demidov"></a>
[6] Egor V. Demidov and others (2024). Differences and similarities in optical properties of coated fractal soot and its surrogates. *Journal of Aerosol Science* 180, 106392. [doi:10.1016/j.jaerosci.2024.106392](https://doi.org/10.1016/j.jaerosci.2024.106392). §3.2.3, p. 12, and Fig. 6b,d, p. 13. [Return to the coated and denuded soot](#theory-8.2.5-p3).
