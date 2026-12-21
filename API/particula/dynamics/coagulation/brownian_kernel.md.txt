# particula.dynamics.coagulation.brownian_kernel

*module*

The basic Brownian coagulation kernel for aerosol particles.

This module provides functions to calculate the Brownian coagulation
kernel for aerosol particles, based on Fuchs' theory as described by
Seinfeld and Pandis (2016), Chapter 13, Table 13.1.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L1-L1)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_OPTIMIZED

*attribute* · *module attribute*

```python
_NATIVE_OPTIMIZED = brownian_kernel_optimized
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L440-L440)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_PAIR

*attribute* · *module attribute*

```python
_NATIVE_PAIR = get_brownian_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L438-L438)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_TRANSPORT

*attribute* · *module attribute*

```python
_NATIVE_TRANSPORT = _get_brownian_transport
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L437-L437)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_TRANSPORT_FUNCTIONS

*attribute* · *module attribute*

```python
_NATIVE_TRANSPORT_FUNCTIONS = (gas.get_dynamic_viscosity, gas.get_molecule_mean_free_path, particles.get_knudsen_number, particles.get_cunningham_slip_correction, particles.get_aerodynamic_mobility, _brownian_diffusivity, particles.get_mean_thermal_speed, _mean_free_path_l, _g_collection_term)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L441-L451)

## particula.dynamics.coagulation.brownian_kernel._NATIVE_TRANSPORT_HOOKS

*attribute* · *module attribute*

```python
_NATIVE_TRANSPORT_HOOKS = ((globals(), '_system_state_kernel', _system_state_kernel), (globals(), '_get_brownian_transport', _get_brownian_transport), (globals(), 'get_brownian_kernel', get_brownian_kernel), (globals(), 'brownian_kernel_optimized', brownian_kernel_optimized), (globals(), '_brownian_diffusivity', _brownian_diffusivity), (globals(), '_mean_free_path_l', _mean_free_path_l), (globals(), '_g_collection_term', _g_collection_term), (vars(gas), 'get_dynamic_viscosity', gas.get_dynamic_viscosity), (vars(gas), 'get_molecule_mean_free_path', gas.get_molecule_mean_free_path), (vars(particles), 'get_knudsen_number', particles.get_knudsen_number), (vars(particles), 'get_cunningham_slip_correction', particles.get_cunningham_slip_correction), (vars(particles), 'get_aerodynamic_mobility', particles.get_aerodynamic_mobility), (vars(particles), 'get_mean_thermal_speed', particles.get_mean_thermal_speed))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L409-L435)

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
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Section 13 TABLE 13.1 Fuchs Form of the Brownian Coagulation
>   Coefficient K12.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L375-L404)

## particula.dynamics.coagulation.brownian_kernel._g_collection_term

*function*

```python
def _g_collection_term(mean_free_path_particle: Union[float, NDArray[np.float64]], particle_radius: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the `g` collection term for Brownian coagulation.

This function calculates the `g` collection term for Brownian
coagulation, defined as the ratio of the mean free path of the particles
to the radius of the particles. The equation used is:

- g = ((2r + λ)³ - (4r² + λ²)^(3/2)) / (6rλ) - 2r
    - g is the collection term for Brownian coagulation [dimensionless].
    - λ is the mean free path of the particles [m].
    - r is the radius of the particles [m].

**Parameters**

- `mean_free_path_particle` (`Union[float, NDArray[np.float64]]`) — The mean free path of the particles [m].
- `particle_radius` (`Union[float, NDArray[np.float64]]`) — The radius of the particles [m].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The collection term for Brownian coagulation [dimensionless].

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Section 13 TABLE 13.1 Fuchs Form of the Brownian Coagulation
>   Coefficient K12.

> **Note**
>
> The np.sqrt(2) term appears to be an error in the text, as the term is
> not used in the second edition of the book. When it is used, the values
> are too small, by about 2x.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L337-L372)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L223-L300)

## particula.dynamics.coagulation.brownian_kernel._mean_free_path_l

*function*

```python
def _mean_free_path_l(diffusivity_particle: Union[float, NDArray[np.float64]], mean_thermal_speed_particle: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the mean free path of particles for coagulation.

Calculate the mean free path of particles for coagulation.

This function calculates the mean free path of particles, defined for
Brownian coagulation as the ratio of the diffusivity of the particles
to their mean thermal speed. This parameter is crucial for understanding
particle dynamics in a fluid. The equation used is:

- λ = (8 × D) / (π × v)
    - λ is the mean free path of the particles [m].
    - D is the diffusivity of the particles [m²/s].
    - v is the mean thermal speed of the particles [m/s].

**Parameters**

- `diffusivity_particle` (`Union[float, NDArray[np.float64]]`) — The diffusivity of the particles [m²/s].
- `mean_thermal_speed_particle` (`Union[float, NDArray[np.float64]]`) — The mean thermal speed of the particles [m/s].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The mean free path of the particles [m].

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Section 13 TABLE 13.1 Fuchs Form of the Brownian Coagulation
>   Coefficient K12.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L303-L334)

## particula.dynamics.coagulation.brownian_kernel._system_state_kernel

*function*

```python
def _system_state_kernel(particle_radius, particle_mass, temperature, pressure, alpha_collision_efficiency=1.0, *, algorithm_mode='optimized')
```

Evaluate the pair kernel from the selected transport coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L191-L220)

## particula.dynamics.coagulation.brownian_kernel.get_brownian_kernel

*function*

```python
def get_brownian_kernel(particle_radius: Union[float, NDArray[np.float64]], diffusivity_particle: Union[float, NDArray[np.float64]], g_collection_term_particle: Union[float, NDArray[np.float64]], mean_thermal_speed_particle: Union[float, NDArray[np.float64]], alpha_collision_efficiency: Union[float, NDArray[np.float64]] = 1.0, *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Calculate the Brownian coagulation kernel for aerosol particles.

This function computes the Brownian coagulation kernel, which is
defined as the product of the diffusivity of the particles, the
collection term `g`, and the radius of the particles. The equation
used is:

- K = (4π × D × r) / (r / (r + g) + 4D / (r × v × α))
    - K is the Brownian coagulation kernel [m³/s].
    - D is the diffusivity of the particles [m²/s].
    - r is the radius of the particles [m].
    - g is the collection term for Brownian coagulation [dimensionless].
    - v is the mean thermal speed of the particles [m/s].
    - α is the collision efficiency of the particles [dimensionless].

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — The radius of the particles [m].
- `diffusivity_particle` (`Union[float, NDArray[np.float64]]`) — The diffusivity of the particles [m²/s].
- `g_collection_term_particle` (`Union[float, NDArray[np.float64]]`) — The collection term for Brownian coagulation [dimensionless].
- `mean_thermal_speed_particle` (`Union[float, NDArray[np.float64]]`) — The mean thermal speed of the particles [m/s].
- `alpha_collision_efficiency` (`Union[float, NDArray[np.float64]]`) (default: `1.0`) — The collision efficiency of the particles [dimensionless].
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, tiled symmetric evaluation without ``np.tile`` copies) or ``"reference"`` (original textbook full-matrix formulation).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Square matrix of Brownian coagulation kernel for aerosol particles [m³/s].

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Section 13 TABLE 13.1 Fuchs Form of the Brownian Coagulation
>   Coefficient K12 (with alpha collision efficiency term 13.56).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L22-L124)

## particula.dynamics.coagulation.brownian_kernel.get_brownian_kernel_via_system_state

*function*

```python
def get_brownian_kernel_via_system_state(particle_radius: Union[float, NDArray[np.float64]], particle_mass: Union[float, NDArray[np.float64]], temperature: float, pressure: float, alpha_collision_efficiency: Union[float, NDArray[np.float64]] = 1.0, *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Calculate the Brownian coagulation kernel using system state parameters.

This function calculates the Brownian coagulation kernel for aerosol
particles by determining the necessary intermediate properties such as
particle diffusivity and mean thermal speed. The equation used is:

- K = (4π × D × r) / (r / (r + g) + 4D / (r × v × α))
    - K is the Brownian coagulation kernel [m³/s].
    - D is the diffusivity of the particles [m²/s].
    - r is the radius of the particles [m].
    - g is the collection term for Brownian coagulation [dimensionless].
    - v is the mean thermal speed of the particles [m/s].
    - α is the collision efficiency of the particles [dimensionless].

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
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Section 13 TABLE 13.1 Fuchs Form of the Brownian Coagulation
>   Coefficient K12.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/brownian_kernel.py#L127-L188)
