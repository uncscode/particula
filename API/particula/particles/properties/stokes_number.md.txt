# particula.particles.properties.stokes_number

*module*

Stokes number calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/stokes_number.py#L1-L1)

## particula.particles.properties.stokes_number.get_stokes_number

*function*

```python
def get_stokes_number(particle_inertia_time: Union[float, NDArray[np.float64]], kolmogorov_time: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Compute the Stokes number based on the Kolmogorov timescale.

St = τ_p / τ_k compares the particle response time τ_p with the
Kolmogorov time τ_k of the smallest turbulent eddies. For St ≪ 1,
the particle closely follows their motion. For St ≫ 1, the particle
responds slowly compared with the eddy turnover time.

**Parameters**

- `particle_inertia_time` (`Union[float, NDArray[np.float64]]`) — Particle inertia time in seconds (s).
- `kolmogorov_time` (`Union[float, NDArray[np.float64]]`) — Kolmogorov timescale in seconds (s).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Dimensionless Stokes number (float or NDArray[np.float64]).

**Examples**

``` py title="Example"
import particula as par
par.particles.get_stokes_number(1e-3, 2e-3)
# Output: 0.5
```

> **References**
>
> - [Ayala et al. (2008)](https://doi.org/10.1088/1367-2630/10/7/075015),
>   Part 1, New Journal of Physics 10, 075015. Equation (1) defines the
>   Kolmogorov time τ_k = √(ν/ε), where ν is the kinematic viscosity
>   and ε is the mean turbulent kinetic energy dissipation rate per
>   unit mass. Equation (5) defines St = τ_p / τ_k.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/stokes_number.py#L11-L49)
