# Prescribed wind in the KiD-A cloud cases

The Kinematic Driver (KiD-A) prescribes air motion so that different
microphysical models can experience the same lift. Particula samples the
Hawaiian shower, warm-rain column, and marine stratocumulus forcing from
revision `dcaf19a5`. The horizontal coordinate $x$ is east in metres,
$z$ increases upward in metres, and $t$ is elapsed time in seconds.
[Workshop specifications](https://adehill.github.io/KiD-A/) ·
[Runnable cloud sections](../../studies/examples/thermodynamics/prescribed-clouds/kid_cloud_sections.py)

[Compare the two clouds in a steady updraft in §II.1.2](../clouds/droplet-spectra-warm-rain.md#theory-6.2.3-p13).

## From mass streamfunction to wind

In a two-dimensional section, air momentum satisfies
$\rho u=-\partial_z\psi$, $\rho w=\partial_x\psi$, with zero
northward wind. The streamfunction $\psi$ has units kg m⁻¹ s⁻¹.
Use the model's initialized reference density $\rho(z)$ including its
vertical smoothing. Grid transport integrates the streamfunction difference
between face endpoints over time and the slice thickness. Finite parcels
sample the spatial derivatives divided by local density.

For the Hawaiian shower, let $H(x)$ be a clipped half sine from −1 to +1
across the 1.8 km core centered at 4.5 km. The vertical factor
$V(z)=\sin(\pi z/3400)$ below 1.7 km joins a descending quarter sine
$\cos[\pi(z-1700)/2000]$ above that height, reaching zero at 2.7 km.
The source streamfunction is

$$
\psi = A(t)(1800/\pi) H(x)V(z) - \tfrac12 B(t)(z/2700)^2 .
$$

$A$ sets the central vertical mass flux, with stages of 1, 8 and
2 kg m⁻² s⁻¹. $B$ supplies evolving horizontal shear. KiD samples the
cosine-shaped controls every 100 s and linearly interpolates those stored
values. Between two source times every face flux is affine in time. Its
earliest zero crossing splits an accepted interval, so advection uses the
donor on the correct side of the face. The density and time controls come
from the pinned case routines.
[Hawaiian wind and thermodynamics](https://github.com/Adehill/KiD-A/blob/dcaf19a592942e7858c6f47fdba3591590e2c532/src/test_cases_2d.f90)

## Marine roll and warm-rain column

The periodic 1.5 km marine case uses
$\psi=-A(t)L/(2\pi)\cos(2\pi x/L)\sin(\pi z/L)$.
In the weak case the air is still for ten minutes. The forcing then
ramps up for ten minutes and holds steady. The nominal speeds of
0.25 and 1 m/s set the strength of the weak and strong cases.

To check the [marine wind curve](../../studies/examples/thermodynamics/prescribed-clouds/kid_cloud_sections.py),
evaluate the derivative at $x=L/4$ and $z=L/2$. Both sine factors in
$\partial_x\psi$ equal one there, so the vertical mass flux is $A(t)$.
After 20 minutes the weak case gives 0.25 kg m⁻² s⁻¹ at this point.
The reference density at 750 m is 1.1305 kg/m³, giving an upward
speed of $0.25/1.1305 \simeq 0.221$ m/s. Use the density for this
workshop case (650). The 2015 eddy uses different prefactors,
atmospheric initialization and forcing clock.

[Workshop marine case](https://github.com/Adehill/KiD-A/blob/dcaf19a592942e7858c6f47fdba3591590e2c532/namelists/kida_icmwSC_2d_bulk_template.nml) ·
[2015 eddy derivation](stratocumulus-eddy.md)

The warm-rain column prescribes a vertically uniform pulse
$w(t)=W\sin(\pi t/600)$ for $0\leq t\leq600$ and zero thereafter.
With $W=2$ m/s, the continuous pulse lifts air $1200W/\pi\simeq764$ m.
The native wind record samples the pulse every second. The column uses the
RICO initialization and sets the transport reference density to 1 kg/m³.
[Column profile and wind](https://github.com/Adehill/KiD-A/blob/dcaf19a592942e7858c6f47fdba3591590e2c532/src/test_cases.f90)
