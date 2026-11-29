# Air motion and tracer transport in a stratocumulus eddy

An air marker in a steady overturning circulation follows a curve of
constant streamfunction. In a stratified atmosphere, an equal volume of air
at two different heights contains different amounts of dry air. The same
streamfunction predicts the marker's vertical speed and the dry mass that a
fixed grid exchanges across each face. These offer independent tests of the
trajectory and transport. [Worked crossing and tracer-patch example](../../studies/examples/gas-transport/stratocumulus_eddy.py)

## The paper-era wind field

Let $x$ point east and $z$ upward, with domain width $L$ and depth $H$
in metres. The idealized drizzling stratocumulus of Arabas et al. uses a
periodic horizontal domain and impermeable floor and lid. For reference
dry-air density $\rho_d(z)$ in kg/m³, define the mass streamfunction and
velocities by

$$
\psi=-A\sin(\pi z/H)\cos(2\pi x/L),\qquad
\rho_d u=-\partial_z\psi,\qquad
\rho_d w=\partial_x\psi .
$$

Here $A$ has units kg/(m s), and northward velocity vanishes. The curl
construction gives $\partial_x(\rho_d u)+\partial_z(\rho_d w)=0$.
It also gives $u\partial_x\psi+w\partial_z\psi=0$, so a zero-slip
marker stays on its initial contour. Upward motion is strongest along
$x=L/4$ at the height maximizing $\sin(\pi z/H)/\rho_d(z)$.

The published run uses $L=H=1500$ m, prescribed potential temperature 289 K,
surface pressure 101500 Pa and a water-vapor mixing ratio of 0.0075 kg/kg
dry air. Its numerical SI coefficient is $A=0.6L/\pi$, with density
expressed in kg/m³. Differentiating the horizontal cosine introduces a
factor of two. Thus the quoted 0.6 wind parameter and the maximum of the
resulting $w$ have different numerical values. The 2015 paper code and
a later model revision differ by a factor of two in their prefactor.
The Particula case follows the paper-era source. [Arabas et al., equations 1–2](https://gmd.copernicus.org/articles/8/1677/2015/) · [Paper-era reference](https://github.com/igfuw/libcloudphxx/blob/37967bce978ae4543066afb35dc1684aae10711c/tests/paper_GMD_2015/src/icmw8_case1.hpp) · [Later reference](https://github.com/igfuw/libcloudphxx/blob/a10857c0346c63a1a93f77d8ecc99b20f43fb5ac/models/kinematic_2D/cases/icmw8_case1.hpp)

## Crossing time on a streamline

For a marker released in the rising branch at $(x_0,z_0)$, let
$b=\cos(2\pi x_0/L)\sin(\pi z_0/H)$. While vertical velocity remains
positive, integrating $dt=dz/w$ gives the elapsed time to level $z_1$:

$$
t(z_1)-t(z_0)=\frac{L}{2\pi A}
\int_{z_0}^{z_1}
\frac{\rho_d(z)\,dz}{\sqrt{\sin^2(\pi z/H)-b^2}} .
$$

The example evaluates this integral from 500 to 750 m and compares it to
the first passage found by refining the computed trajectory endpoint. A path
that reaches a turning point must be split into monotonic branches.

## Dry-air exchange through a shared face

For slice thickness $B$ in metres and duration $\Delta t$ in seconds,
the dry-air mass crossing a vertical face eastward is
$-B\Delta t[\psi(x,z_{top})-\psi(x,z_{bottom})]$. The corresponding
mass crossing a horizontal face upward is
$B\Delta t[\psi(x_{east},z)-\psi(x_{west},z)]$. Differences telescope
around a cell, so the summed outward dry mass is zero. For an extensive
tracer inventory $a_i$, the donor ratio on an outgoing face is
$a_i/M_{d,i}$ with $M_{d,i}=\int_{V_i}\rho_d\,dV$. Multiplying by the
signed dry-air transfer gives the tracer transfer. The neighbor receives
the same amount. An initially uniform ratio is stationary, while a compact
patch spreads as different parts follow different streamlines and upwind
advection introduces numerical diffusion.
[Conservative forcing and CFD replay](prescribed-transport.md#conservative-forcing-and-independent-cfd-replay)
