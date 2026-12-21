# particula.dynamics.coagulation.brownian_kernel

*module*

Brownian pair kernels for spherical aerosol particles.

The flux matching follows Fuchs (1955), §49, pp. 263–265. Jacobson et al.
(1994), §3.3, Eqs. (17), (21)–(22), give the unequal-particle geometry
and unit-efficiency form (doi:10.1016/1352-2310(94)90280-1).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L1-L1)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_OPTIMIZED

*attribute* · *module attribute*

```python
_NATIVE_OPTIMIZED = brownian_kernel_optimized
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L421-L421)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_PAIR

*attribute* · *module attribute*

```python
_NATIVE_PAIR = get_brownian_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L419-L419)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_TRANSPORT

*attribute* · *module attribute*

```python
_NATIVE_TRANSPORT = _get_brownian_transport
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L418-L418)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_TRANSPORT_FUNCTIONS

*attribute* · *module attribute*

```python
_NATIVE_TRANSPORT_FUNCTIONS = (gas.get_dynamic_viscosity, gas.get_molecule_mean_free_path, particles.get_knudsen_number, particles.get_cunningham_slip_correction, particles.get_aerodynamic_mobility, _brownian_diffusivity, particles.get_mean_thermal_speed, _mean_free_path_l, _g_collection_term)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L422-L432)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_TRANSPORT_HOOKS

*attribute* · *module attribute*

```python
_NATIVE_TRANSPORT_HOOKS = ((globals(), '_system_state_kernel', _system_state_kernel), (globals(), '_get_brownian_transport', _get_brownian_transport), (globals(), 'get_brownian_kernel', get_brownian_kernel), (globals(), 'brownian_kernel_optimized', brownian_kernel_optimized), (globals(), '_brownian_diffusivity', _brownian_diffusivity), (globals(), '_mean_free_path_l', _mean_free_path_l), (globals(), '_g_collection_term', _g_collection_term), (vars(gas), 'get_dynamic_viscosity', gas.get_dynamic_viscosity), (vars(gas), 'get_molecule_mean_free_path', gas.get_molecule_mean_free_path), (vars(particles), 'get_knudsen_number', particles.get_knudsen_number), (vars(particles), 'get_cunningham_slip_correction', particles.get_cunningham_slip_correction), (vars(particles), 'get_aerodynamic_mobility', particles.get_aerodynamic_mobility), (vars(particles), 'get_mean_thermal_speed', particles.get_mean_thermal_speed))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L390-L416)

## particula.dynamics.coagulation.brownian_kernel._brownian_diffusivity

*function*

```python
def _brownian_diffusivity(temperature: Union[float, NDArray[np.float64]], aerodynamic_mobility: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the diffusivity of particles due to Brownian motion.

This function calculates the diffusivity of particles due to Brownian
motion, which is essentially the scaled aerodynamic mobility of the
particles. The equation used is:

- D = k × T × B
    - D is the diffusivity of the particles [m²/s].
    - k is the Boltzmann constant [J/K].
    - T is the temperature of the air [K].
    - B is the mechanical mobility of the particles [s/kg].

**Parameters**

- `temperature` (`Union[float, NDArray[np.float64]]`) — The temperature of the air [K].
- `aerodynamic_mobility` (`Union[float, NDArray[np.float64]]`) — The mechanical mobility of the particles [s/kg].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The diffusivity of the particles due to Brownian motion [m²/s].

> **References**
>
> - Fuchs (1955), §49, p. 262, following Eq. (49.12).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L358-L385)

## particula.dynamics.coagulation.brownian_kernel._g_collection_term

*function*

```python
def _g_collection_term(mean_free_path_particle: Union[float, NDArray[np.float64]], particle_radius: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the `g` collection term for Brownian coagulation.

For diameter d = 2r and particle jump length ℓ, the mean radial
overshoot is g = [(d + ℓ)³ − (d² + ℓ²)^(3/2)]/(3dℓ) − d.
Pairing equal overshoots gives √2 g at the matching sphere.

**Parameters**

- `mean_free_path_particle` (`Union[float, NDArray[np.float64]]`) — The mean free path of the particles [m].
- `particle_radius` (`Union[float, NDArray[np.float64]]`) — The radius of the particles [m].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The single-particle collection length [m].

> **References**
>
> - Fuchs (1955), §49, Eq. (49.13) and the following paragraph.
> - Jacobson et al. (1994), §3.3, Eq. (21).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L331-L355)

## particula.dynamics.coagulation.brownian_kernel._get_brownian_transport

*function*

```python
def _get_brownian_transport(particle_radius, particle_mass, temperature, pressure)
```

Calculate the Fuchs transport coefficients independently for each member.

**Parameters**

- `particle_radius` — Wet sphere-equivalent radii (m).
- `particle_mass` — Wet masses (kg/member) in the same order.
- `temperature` — Parcel air temperature (K).
- `pressure` — Parcel air pressure (Pa).

**Returns**

- Brownian diffusivity (m²/s), collection length (m) and mean thermal
- speed (m/s), each with the input member shape.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L228-L305)

## particula.dynamics.coagulation.brownian_kernel._mean_free_path_l

*function*

```python
def _mean_free_path_l(diffusivity_particle: Union[float, NDArray[np.float64]], mean_thermal_speed_particle: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the mean free path of particles for coagulation.

The effective jump length ℓ = 8D/(πc) uses particle diffusivity D
and mean thermal speed c. It differs from the gas molecular path.

**Parameters**

- `diffusivity_particle` (`Union[float, NDArray[np.float64]]`) — The diffusivity of the particles [m²/s].
- `mean_thermal_speed_particle` (`Union[float, NDArray[np.float64]]`) — The mean thermal speed of the particles [m/s].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The mean free path of the particles [m].

> **References**
>
> - Jacobson et al. (1994), §3.3, Eq. (22).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L308-L328)

## particula.dynamics.coagulation.brownian_kernel._system_state_kernel

*function*

```python
def _system_state_kernel(particle_radius, particle_mass, temperature, pressure, alpha_collision_efficiency=1.0, *, algorithm_mode='optimized')
```

Evaluate the pair kernel from the selected transport coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L196-L225)

## particula.dynamics.coagulation.brownian_kernel.get_brownian_kernel

*function*

```python
def get_brownian_kernel(particle_radius: Union[float, NDArray[np.float64]], diffusivity_particle: Union[float, NDArray[np.float64]], g_collection_term_particle: Union[float, NDArray[np.float64]], mean_thermal_speed_particle: Union[float, NDArray[np.float64]], alpha_collision_efficiency: Union[float, NDArray[np.float64]] = 1.0, *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Calculate the Brownian coagulation kernel for aerosol particles.

For contact distance R = rᵢ + rⱼ and D = Dᵢ + Dⱼ, the pair kernel
satisfies 1/K = 1/[4πD(R + Δ)] + 1/[πR²αv]. The matching distance
Δ = √(gᵢ² + gⱼ²) and relative speed v = √(vᵢ² + vⱼ²) combine
the supplied single-particle values separately. Use positive radii,
diffusivities, speeds and efficiencies.

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — The radius of the particles [m].
- `diffusivity_particle` (`Union[float, NDArray[np.float64]]`) — The diffusivity of the particles [m²/s].
- `g_collection_term_particle` (`Union[float, NDArray[np.float64]]`) — Single-particle overshoot g [m].
- `mean_thermal_speed_particle` (`Union[float, NDArray[np.float64]]`) — The mean thermal speed of the particles [m/s].
- `alpha_collision_efficiency` (`Union[float, NDArray[np.float64]]`) (default: `1.0`) — The collision efficiency of the particles [dimensionless].
- `algorithm_mode` (`str`) (default: `'optimized'`) — "optimized" broadcasts or tiles compatible inputs and otherwise falls back to "reference", the full matrix law.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Square matrix of Brownian coagulation kernel for aerosol particles [m³/s].

> **References**
>
> - Fuchs (1955), §49, Eqs. (49.15)–(49.19), (49.23).
> - Jacobson et al. (1994), §3.3, Eq. (17) for unit efficiency.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L22-L139)

## particula.dynamics.coagulation.brownian_kernel.get_brownian_kernel_via_system_state

*function*

```python
def get_brownian_kernel_via_system_state(particle_radius: Union[float, NDArray[np.float64]], particle_mass: Union[float, NDArray[np.float64]], temperature: float, pressure: float, alpha_collision_efficiency: Union[float, NDArray[np.float64]] = 1.0, *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Calculate the Brownian coagulation kernel using system state parameters.

Compute particle diffusivity D = kT B from mechanical mobility B,
mean thermal speed c and jump length ℓ = 8D/(πc). The single-particle
overshoot g [m] enters the pair law in ``get_brownian_kernel``.

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — The radius of the particles [m].
- `particle_mass` (`Union[float, NDArray[np.float64]]`) — The mass of the particles [kg].
- `temperature` (`float`) — The temperature of the air [K].
- `pressure` (`float`) — The pressure of the air [Pa].
- `alpha_collision_efficiency` (`Union[float, NDArray[np.float64]]`) (default: `1.0`) — The collision efficiency of the particles [dimensionless].
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default) or ``"reference"``.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Square matrix of Brownian coagulation kernel for aerosol particles [m³/s].

> **References**
>
> - Jacobson et al. (1994), §3.3, Eqs. (17), (20)–(22).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L142-L193)
