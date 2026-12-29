# particula.dynamics.material_vapor

*module*

Reversible exchange of a vapor with a material in a well-mixed box.

For the linear exchange law in Alfarra et al. (2023), Eq. 2.4.2
(https://doi.org/10.1007/978-3-031-22277-1_2), expressed in kg and seconds,
the net flux to the material is F = v A C - b M (kg/s). With dC/dt = -F/V
and dM/dt = F, the total mass V C + M is constant during exchange. The gas
and material masses relax toward shares b/(k+b) and k/(k+b) of that total,
respectively, where k = v A / V.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/material_vapor.py#L1-L1)

## particula.dynamics.material_vapor._nonnegative

*function*

```python
def _nonnegative(value: float, name: str) -> float
```

Convert a finite, nonnegative real scalar to double precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/material_vapor.py#L18-L30)

## particula.dynamics.material_vapor.get_material_vapor_exchange_step

*function*

```python
def get_material_vapor_exchange_step(concentration: float, material_mass: float, *, volume: float, area: float, uptake_velocity: float, return_coefficient: float, time_step: float) -> tuple[float, float]
```

Exchange one vapor with a material at fixed volume and constant rates.

Pass one box's scalar value for the selected vapor and retain the returned
material mass separately between calls. This exact exchange step neither
mutates the aerosol nor applies ventilation. All inputs must be finite
nonnegative real scalars, with strictly positive volume.

**Parameters**

- `concentration` (`float`) — Vapor concentration C in kg/m³ of air.
- `material_mass` (`float`) — Stored vapor mass M in kg.
- `volume` (`float`) — Air volume V in m³.
- `area` (`float`) — Exposed material area A in m².
- `uptake_velocity` (`float`) — Uptake velocity v in m/s.
- `return_coefficient` (`float`) — First-order release coefficient b in s⁻¹.
- `time_step` (`float`) — Elapsed time in seconds.

**Returns**

- (`tuple[float, float]`) — Updated vapor concentration (kg/m³) and stored mass (kg).

**Raises**

- `TypeError` — An input is boolean, nonnumeric, complex or nonscalar.
- `ValueError` — An input is outside its domain, a rate or result exceeds
float range, or rounding the outputs would violate mass balance
by more than two double-precision epsilons relative to total mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/material_vapor.py#L33-L124)
