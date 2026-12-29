---
description: Calculate the signed difference between parallel and perpendicular analyzer readings above one ideal Rayleigh layer.
---

# Polarized radiance above a Rayleigh layer

A polarimeter looks down through a molecular layer toward black ground.
How much brighter is the light through a horizontal analyzer than through
one aligned with the viewing plane? Repeated scattering changes both the
brightness and the polarization. The CPU function `solve_polarized_rayleigh`
transports them together for one plane-parallel, nonabsorbing layer with
zero molecular depolarization and an unpolarized beam directly overhead.

## Read the two analyzers

Use a development build of Particula that includes
`solve_polarized_rayleigh`. The function is unavailable in v0.5.0.

Pass the vertical optical depth and the **outgoing** angle from upward
vertical. Zero means the instrument looks straight down. The returned
Stokes vector is radiance divided by incident irradiance, in sr⁻¹.
For a 1 W m⁻² beam the same numbers give radiance in W m⁻² sr⁻¹.

```python
from particula.optics import solve_polarized_rayleigh

layer = solve_polarized_rayleigh(optical_depth=0.5, view_zenith_deg=45)
intensity, q, u, v = layer.stokes
parallel = (intensity + q) / 2
perpendicular = (intensity - q) / 2
print(parallel, perpendicular)
print(layer.reflectance, layer.transmittance)
```

The parallel analyzer reads about 0.02181 sr⁻¹ and the perpendicular one
0.03890 sr⁻¹. Their difference is negative because the electric field
perpendicular to the vertical plane containing the ray carries more power.
At nadir the two readings coincide by rotational symmetry.

About 20.21% of the incident power leaves through the top. The other 79.79%
reaches the ground, including the direct fraction $e^{-0.5}$. Each diffuse
flux integrates $2\pi\int_0^1 I(\mu)\mu\,d\mu$ over its hemisphere, where
$\mu$ is the absolute vertical direction cosine. For this conservative
layer, check that the two fractions sum to one within $10^{-9}$.

## Check the convention and angular resolution

For parallel and perpendicular field components $p,s$ in the local
meridian basis, Particula uses $Q=|p|^2-|s|^2$, $U=2\operatorname{Re}(ps^*)$
and $V=-2\operatorname{Im}(ps^*)$ with a common radiometric scale.
Mirror symmetry cancels $U$ and ideal Rayleigh scattering cannot generate
$V$ from this beam. In scattering-plane axes the phase matrix for
scattering angle $\Theta$, with $c=\cos\Theta$, is

$$
P(\Theta)=\frac34
\begin{pmatrix}
1+c^2 & c^2-1 & 0 & 0 \\
c^2-1 & 1+c^2 & 0 & 0 \\
0 & 0 & 2c & 0 \\
0 & 0 & 0 & 2c
\end{pmatrix}.
$$

The angular mean of $P_{11}$ is one. The scattering source uses
$P/(4\pi)$. Averaging the matrix in local meridian axes over azimuth gives
the coupled $I,Q$ kernel $A(\mu)A(\mu')^T$ for outgoing and incident
cosines, with

$$
A(\mu)=\begin{pmatrix}
1 & (3\mu^2-1)/\sqrt{8} \\
0 & 3(\mu^2-1)/\sqrt{8}
\end{pmatrix}.
$$

The solver uses Gauss–Legendre quadrature and doubles a thin slab to the
requested depth. Increasing `streams` from 16 (default) to 32 per hemisphere
changes both $I$ and $Q$ by less than $10^{-8}$ sr⁻¹ in the example.
Check convergence again after changing depth or angle, especially for
nearly horizontal rays where convergence can be slower. The numerical
range is 0–100 in optical depth, 0–89.99° in view angle and 2–32 streams.
The depth and angle limits bound the slant path used in doubling.

The [IPRT A1](https://www.libradtran.org/iprt/doku.php?id=intercomparisons:a1_rayleigh)
[IPOL table](https://www.libradtran.org/iprt/lib/exe/fetch.php?media=intercomparisons%3Aphase_a%3Aa1%3Aiprt_case_a1_ipol.dat)
gives $I=0.0607100$ and $Q=-0.0170911$ sr⁻¹ at altitude 1, zero
depolarization, solar angles (0°, 65°) and viewing angles (135°, 65°).
Reverse the instrument sightline to get $180°-135°=45°$. This preserves
the meridian plane and the sign of $Q$. For the same field axes
[Emde et al. (2015)](https://doi.org/10.1016/j.jqsrt.2015.05.007)
use the opposite sign for $U$, which is zero here. Compare radiance per
unit incident irradiance without a factor of $\pi$.

For other illumination, aerosols, multiple layers or reflecting surfaces,
see [scalar solar transport](solar-flux.md). Scalar phase moments alone
cannot determine the polarized signal.
