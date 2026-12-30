# Linear mountain waves over a sinusoidal ridge

A steady wind $U>0$ directed east across a ridge can force a stationary
wave that lifts air well above the terrain. The horizontal wavelength sets
whether the wave propagates upward or decays with height. The following
two-dimensional solution assumes inviscid Boussinesq flow, constant buoyancy
frequency $N>0$, and small ridge amplitude $a$. It describes air motion;
cloud water requires additional thermodynamics. [Parcel crossing study](../../studies/examples/thermodynamics/parcel-experiments/mountain_wave.py)

[Compare the conditions for crossing a ridge in §II.2.4](air-mass-histories.md#theory-7.4.2-p7).

## Streamfunction and lower boundary

Let $x$ point east and $z$ upward in metres. The ridge is
$h(x)=a\cos(kx)$ with $k=2\pi/\lambda$. Linearizing the impermeability
condition about $z=0$ gives $w(x,0)=U h'(x)=-Uak\sin(kx)$.
Write $u=-\partial_z\psi$, $w=\partial_x\psi$, and
$\psi=-Uz+\psi'$. The horizontal and vertical velocity are then
divergence-free. The vertical structure of a Fourier component satisfies

$$
\partial_{zz}\widehat{\psi'}+m^2\widehat{\psi'}=0,\qquad
m^2=N^2/U^2-k^2 .
$$

When $m^2>0$, choose $m=+\sqrt{N^2/U^2-k^2}$ for upward energy
propagation in eastward mean wind. The solution is
$\psi'=Ua\cos(kx+mz)$. Its phase lines tilt upstream with height. The
vertical wavelength is $2\pi/m$.

When $m^2<0$, let $\mu=\sqrt{-m^2}$ and take
$\psi'=Ua e^{-\mu z}\cos(kx)$. The displacement decreases by a factor
of $e$ over $1/\mu$. At the cutoff $m^2=0$, the bounded solution has no
vertical variation. For $a=0$, both branches reduce to $(u,w)=(U,0)$.
The small parameter conditions are $ka\ll1$ and $a\sqrt{|m^2|}\ll1$.
The analytical wind is defined for $z\ge0$ above the mean ridge plane.
[Smith and Barstad, section 3, equations 11–12](https://training.weather.gov/wdtd/courses/woc/winter/physiogeographic/cool-season-orographic/story_content/external_files/Smith%20and%20Barstad%202004.pdf)

### Choose a ridge wavelength for a release at 1 km

Setting $m^2=0$ gives a cutoff wavelength $\lambda_c=2\pi U/N$.
For the [ridge comparison](../../studies/examples/thermodynamics/parcel-experiments/mountain_wave.py),
$U=10$ m/s and $N=0.01$ s⁻¹ put the cutoff at 6.28 km. The 12 km
wave propagates. For the 3 km wave, $1/\mu$ is about 543 m. At 1 km
the factor $e^{-\mu z}$ leaves about 16% of the surface amplitude.

That factor describes the wave at a fixed height. To find how far a
moving parcel rises from the trough, follow its streamline through
the crest. Its height changes along the way, so the attenuation
changes too.

## A parcel's time above water saturation

For the example's passive moist air with fixed vapor mixing ratio $r_v$,
pressure and temperature along the path depend on the signed lift
$\Delta z$. With the same constant heat capacity and gas constants as the
warm-parcel solver,

$$
T=T_0-(1+r_v)g\Delta z/c_p,\quad
p=p_0(T/T_0)^{c_p/(R_d+r_vR_v)},\quad
e=e_0 p/p_0.
$$

The entry and exit times solve $e(t)=e_s[T(t)]$ for liquid-water saturation
pressure $e_s$. Their difference estimates potential saturation exposure.
The calculation follows the linear wind with conserved vapor. Latent
heating, microphysical growth and precipitation would alter the humidity
during cloud formation. [Worked cooling and exposure calculation](../../studies/examples/thermodynamics/parcel-experiments/mountain_wave.py)
