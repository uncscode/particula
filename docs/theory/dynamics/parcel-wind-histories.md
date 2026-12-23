# Parcel displacement, pressure work and transient activation

The timing of uplift changes how quickly a parcel cools while its aerosol
takes up water. Two parcels that reach the same height can briefly activate
different numbers of droplets. [Section 7.4](air-mass-histories.md#theory-7.4.2-p4) compares the pace of a front, a ridge
and a thunderstorm. A time-dependent wind enters the closed warm
parcel through both its height and its pressure work.
[Transient activation and cirrus cycling example](../../studies/examples/thermodynamics/parcel-experiments/transient_parcel.py)

## Vertical work in a closed parcel

Take upward $w$ in m/s, elapsed time $t$ in seconds, pressure $p$ in Pa and
temperature $T$ in K. The vapor and liquid mixing ratios $r_v,r_l$ use kg/kg
dry air. The specific volume $\alpha=(R_d+r_v R_v)T/p$ uses m³/kg dry air. The density of the
loaded parcel is $\rho=(1+r_v+r_l)/\alpha$. The dilute first law and
hydrostatic pressure gradient give

$$
\dot z=w(t),\qquad \dot p=-\rho g w(t),\qquad
c_p\dot T=\alpha\dot p+L_v\dot r_l,\qquad
r_v+r_l=\text{constant}.
$$

The model tracks growth separately for each dry radius. Water condensing
onto many droplets can reduce the supersaturation peak and release enough
latent heat to slow the cooling. A class activates when its wet radius exceeds the radius at the maximum
of its equilibrium κ-Köhler curve at the current temperature.
The example counts actual crossings by size class and weights them by
particle number. [Warm parcel equations](../../guide/processes/parcels.md)

## Piecewise-linear and periodic forcing

Between two prescribed times $t_i,t_{i+1}$, the linearly interpolated speed
integrates exactly. Over $\delta t$ inside one segment starting at $t_i$,

$$
z(t_i+\delta t)-z(t_i)=w_i\delta t+
\frac{w_{i+1}-w_i}{2(t_{i+1}-t_i)}\delta t^2 .
$$

CPU Radau evaluates the speed at its internal times and terminates each
segment at the next forcing knot. Forward fixed-step Warp splits a step at a
knot and applies the interval-mean wind to its thermodynamic integration.
Both methods use the associated displacement at the requested output times.
Resolving sharp supersaturation peaks may require a shorter thermodynamic
step even when the integrated displacement is exact.

### Match the lift of a sampled pulse

The [KiD-A column](kid-cloud-forcing.md) and the
[activation comparison](../../studies/examples/thermodynamics/parcel-experiments/transient_parcel.py)
both use a ten-minute half sine with a peak of 2 m/s. The continuous
curve gives 763.94 m of lift. Straight lines between samples lie below
the curved pulse, so a coarser wind record gives slightly less lift.

For each interval of length $\Delta t$, add
$(w_i+w_{i+1})\Delta t/2$ to the running displacement. The one-second
column record gives 763.94 m to two decimal places. The 31 wind samples
spaced 20 s apart in the activation study give 763.25 m. Divide that
second displacement by 600 s to set the steady control to about
1.2721 m/s. Using the continuous mean instead would give the steady
parcel an extra 0.70 m of lift.

The [cloud sections plot](../../studies/examples/thermodynamics/prescribed-clouds/kid_cloud_sections.py)
samples the column every 30 s for display. Integrating just those plotted
points gives 762.37 m. Use the original wind record when matching a
control to the simulation.

### Check a complete oscillation

For the wave in the cirrus parcel experiment, $w(t)=W\cos(\omega t+\phi)$,
$\omega=2\pi/P$, and

$$
z(t)-z_0=\frac{W}{\omega}\{\sin(\omega t+\phi)-\sin\phi\}.
$$

At $W=0.30$ m/s and $P=600$ s the excursion about the mean altitude has
amplitude 28.65 m. Dry, adiabatic air returns to its starting altitude,
temperature and pressure after each cycle. This is a kinematic control.
The original cirrus experiment also treats ice formation.
[Cirrus parcel experiment](https://journals.ametsoc.org/view/journals/atsc/55/11/1520-0469_1998_055_1940_dioccf_2.0.co_2.xml)
