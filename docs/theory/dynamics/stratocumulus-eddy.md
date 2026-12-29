# Air motion and tracer transport in a stratocumulus eddy

An air marker in a steady overturning circulation follows a curve of
constant streamfunction. In a stratified atmosphere, an equal volume of air
at two different heights contains different amounts of dry air. The same
streamfunction predicts the marker's vertical speed and the dry mass that a
fixed grid exchanges across each face. These offer independent tests of the
trajectory and transport. [Worked crossing and tracer-patch example](../../studies/examples/gas-transport/stratocumulus_eddy.py)

[Return to the upward and downward branches of an eddy in §II.2.2](boundary-layer.md#theory-7.2.2-p1).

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

Check the direction of travel before using the integral. For the
[marker released at 250 m east and 500 m up](../../studies/examples/gas-transport/stratocumulus_eddy.py),
$b=\sqrt{3}/4$ and $\sin(2\pi x_0/L)>0$. The marker rises and the
integral gives 280.5223 s to reach 750 m. A release at $x_0=1250$ m
at the same height gives the same $b$ but reverses the sign of $w$.
That marker descends first. Using the positive square root from the
start would predict an ascent on the wrong side of the eddy.

Split the path at each turning point, where $\sin(\pi z/H)=|b|$.
On a descending segment use the negative vertical speed with decreasing
height so that elapsed time stays positive.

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

## Settling and prescribed mixing

A settling sphere samples the air velocity and adds a downward terminal
slip in m/s. The worked example holds the slip fixed at its reference
air properties. A depositing floor retains the count and material mass
of each collected record. [Compare two sizes with air markers](../../studies/examples/gas-transport/cloud_particle_settling.py).

### Check settling against a still-air reference

With upward velocity positive, a sphere moves vertically at $w-v_s$,
where $v_s$ is its positive settling speed relative to the air. Without
wind or diffusion, a sphere released at height $z_0$ reaches the floor
after $z_0/v_s$. For the example’s 50 µm radius spheres, $v_s$ is about
0.2493 m/s. A 150 m descent in still air would take about 602 s.

In the descending branch with mixing switched off, the saved population
is still aloft at 360 s and has landed by 390 s. The downdraft shortens
the descent even though the settling speed relative to the air stays
fixed. The 30 s output interval brackets first contact. It does not
locate the exact crossing within that interval.

### Compare mixing of gas and particles

For a cell with dry-air mass $M_i$ and tracer inventory $m_i$, the ratio
$q_i=m_i/M_i$ drives diffusive exchange. Across a shared face of area
$A$, center separation $d$, and dry-air density $\rho_f$, the exchange
from cell $i$ to $j$ is $K\rho_f A\Delta t(q_i-q_j)/d$ in tracer kg.
Use the layer-average density on vertical faces and the interface density
on horizontal faces. This stencil preserves uniform $q$ and the total
inventory. Advection and diffusion share the outgoing-fraction limit.

Resolved particles with prescribed constant Cartesian $K$ receive
independent increments with variance $2K\Delta t$ along each active
direction. Their zero-wind equilibrium in a reflecting box is uniform
per unit volume. A dry-air tracer's equilibrium inventory is proportional
to $M_i$. An absorbing floor counts first contacts at the particle substep
resolution. Open air inflow accepts gas or material kg and represented
counts per kg dry air via `inlet_mixing_ratio`.
