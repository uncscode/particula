# particula.dynamics.coagulation.turbulent_dns_kernel.psi_ao2008

*module*

Psi function for the droplet collision kernel in the turbulent DNS model.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/turbulent_dns_kernel/psi_ao2008.py#L1-L1)

## particula.dynamics.coagulation.turbulent_dns_kernel.psi_ao2008.get_psi_ao2008

*function*

```python
def get_psi_ao2008(alpha: Union[complex, NDArray[np.float64]], phi: Union[complex, NDArray[np.float64]], particle_inertia_time: Union[float, NDArray[np.float64]], particle_velocity: Union[float, NDArray[np.float64]]) -> Union[complex, NDArray[np.float64], NDArray[np.complexfloating]]
```

Compute the function Ψ(α, φ) for the k-th droplet.

This function calculates Ψ(α, φ) for the droplet collision kernel in the
turbulent DNS model. The equation is:

- Ψ(α, φ) = 1 / ((1/τₚₖ) + (1/α) + (vₚₖ/φ))
            - (vₚₖ / (2φ ((1/τₚₖ) + (1/α) + (vₚₖ/φ))²))
    - τₚₖ is the inertia timescale of the droplet (s),
    - α is the temporal correlation scale (s),
    - φ is the spatial correlation scale (m),
    - vₚₖ is the droplet velocity (m/s).

**Parameters**

- `alpha` (`Union[complex, NDArray[np.float64]]`) — Temporal correlation scale (s).
- `phi` (`Union[complex, NDArray[np.float64]]`) — Spatial correlation scale (m). Complex scales represent damped oscillatory modes and must have positive real parts.
- `particle_inertia_time` (`Union[float, NDArray[np.float64]]`) — Inertia timescale of the droplet τₚₖ (s).
- `particle_velocity` (`Union[float, NDArray[np.float64]]`) — Velocity of the droplet vₚₖ (m/s).

**Returns**

- (`Union[complex, NDArray[np.float64], NDArray[np.complexfloating]]`) — The value of Ψ(α, φ) in s.

**Examples**

``` py
from particula.dynamics.coagulation.turbulent_dns_kernel import (
    get_psi_ao2008,
)

alpha = 0.5
phi = 0.2
particle_inertia_time = 0.05
particle_velocity = 0.3

psi_value = get_psi_ao2008(
    alpha, phi, particle_inertia_time, particle_velocity
)
print(f"{psi_value:.6f} s")
# Output: 0.041195 s
```

> **References**
>
> - Ayala, O., Rosa, B., & Wang, L. P. (2008). Effects of turbulence on
>   the geometric collision rate of sedimenting droplets. Part 2.
>   Theory and parameterization. New Journal of Physics, 10.
>   https://doi.org/10.1088/1367-2630/10/7/075016

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/turbulent_dns_kernel/psi_ao2008.py#L11-L74)
