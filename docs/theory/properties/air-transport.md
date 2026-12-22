# Air viscosity and molecular mean free path

## Air viscosity

The Sutherland relation connects dynamic viscosity to absolute temperature,

$$
\mu(T) = \mu_0 (T/T_0)^{3/2}(T_0+C)/(T+C).
$$

Here $\mu_0$ is the reference viscosity in Pa s, and $T$, $T_0$, and the Sutherland constant $C$ are in kelvin. The default air correlation uses $C=110.4$ K, $T_0=273.15$ K and $\mu_0=1.716\times10^{-5}$ Pa s. At $T=T_0$ the viscosity equals $\mu_0$. [Evaluate the viscosity at 298.15 K](../../studies/examples/gas-transport/dynamic-viscosity.py).

For a sphere in the Stokes settling regime, the [drag at a given relative speed](drag-inertia-settling.md#theory-3.3.2)
is proportional to air viscosity at fixed slip correction. At fixed radius and air conditions, a denser particle has a higher
terminal speed. Subtracting
terminal speed from the updraft gives vertical velocity relative to the ground.
For example, at the same 10 µm radius in a 0.022 m/s updraft, the assumed
density of sucrose gives upward motion, while sodium chloride settles toward
the ground. [Compare trajectories in the cluster lofting example](../../studies/examples/thermodynamics/parcel-experiments/cluster_lofting.py).

## Molecular mean free path

For an ideal gas, viscosity $\mu$ in Pa s, pressure $p$ in Pa, molar mass $M$ in kg/mol and temperature $T$ in kelvin give

$$
\lambda = \frac{2\mu}{p}\sqrt{\frac{\pi R T}{8M}}.
$$

The result is a length in meters. At a fixed temperature and composition the mean free path varies inversely with pressure. [Calculate it for air at one atmosphere](../../studies/examples/gas-transport/mean-free-path.py).


### Separate warming from a pressure change

For the same gas at two temperatures and absolute pressures, the molar
mass cancels. Taking the ratio makes the two temperature effects explicit.

$$
\frac{\lambda_2}{\lambda_1}
= \frac{\mu(T_2)}{\mu(T_1)}\frac{p_1}{p_2}\sqrt{\frac{T_2}{T_1}}.
$$

At 101,325 Pa, warming air from 273.15 to 298.15 K increases the mean
free path from 59.43 to 66.47 nm, about 11.9%. Holding viscosity at its
cold value would give only the 4.5% increase from the square root.
To recover these rounded values with `get_molecule_mean_free_path`, pass
`molar_mass=0.02897` in kg/mol as in the example. The default air molar
mass differs slightly. Omit `dynamic_viscosity` to let Particula recompute
it from each temperature.
If you supply your own viscosity, update it along with the temperature.

### Check the pressure and length scales

At 298.15 K the air correlation gives a dynamic viscosity of about
1.837 × 10⁻⁵ Pa s. With air molar mass 0.02897 kg/mol and pressure
101,325 Pa, the mean free path is 66.47 nm. Halving the pressure to
50,662.5 Pa at the same temperature leaves the viscosity in this
correlation unchanged and doubles the mean free path to 132.95 nm.

For a 100 nm **diameter** sphere the radius is 50 nm. Using the radius
convention, the Knudsen number at one atmosphere is therefore
66.47/50 ≈ 1.33. This is a transition-regime particle. The
[dry mobility sizing guide](../../guide/processes/psl-mobility.md)
uses the equivalent diameter form, twice the mean free path divided by
diameter, when interpreting a slip correction.
