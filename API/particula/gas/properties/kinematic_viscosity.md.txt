# particula.gas.properties.kinematic_viscosity

*module*

Kinematic viscosity for fluids.

> **Long Description**
>
> The kinematic viscosity (ν) is the ratio of the dynamic viscosity (μ)
> to the density (ρ).

> **Equation**
>
> - ν = μ / ρ

> **Where**
>
> - ν : Kinematic viscosity [m²/s].
> - μ : Dynamic viscosity [Pa·s].
> - ρ : Fluid density [kg/m³].

> **References**
>
> - IUPAC, Gold Book, "kinematic viscosity" (2025).
>   https://doi.org/10.1351/goldbook.K03395

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L1-L1)

## particula.gas.properties.kinematic_viscosity._AIR_USES

*attribute* · *module attribute*

```python
_AIR_USES = viscosity._DEFAULT_USES | {_KINEMATIC}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L37-L37)

## particula.gas.properties.kinematic_viscosity._KINEMATIC

*attribute* · *module attribute*

```python
_KINEMATIC = 'gas.viscosity.kinematic'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L36-L36)

## particula.gas.properties.kinematic_viscosity._NATIVE_CONVERSION

*attribute* · *module attribute*

```python
_NATIVE_CONVERSION = get_kinematic_viscosity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L165-L165)

## particula.gas.properties.kinematic_viscosity._NATIVE_LAW

*attribute* · *module attribute*

```python
_NATIVE_LAW = _unobserved_viscosity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L38-L38)

## particula.gas.properties.kinematic_viscosity._NATIVE_RATIO

*attribute* · *module attribute*

```python
_NATIVE_RATIO = get_kinematic_viscosity.__wrapped__
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L166-L166)

## particula.gas.properties.kinematic_viscosity._air_dispatch

*attribute* · *module attribute*

```python
_air_dispatch: ContextVar[bool | None] = ContextVar('air_dispatch', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L39-L41)

## particula.gas.properties.kinematic_viscosity._unobserved_air

*attribute* · *module attribute*

```python
_unobserved_air = get_kinematic_viscosity_via_system_state.__wrapped__
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L168-L168)

## particula.gas.properties.kinematic_viscosity._unobserved_conversion

*attribute* · *module attribute*

```python
_unobserved_conversion = _NATIVE_RATIO
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L167-L167)

## particula.gas.properties.kinematic_viscosity._air_uses

*function*

```python
def _air_uses(supplied, result)
```

Distinguish explicit reference values from the air defaults.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L44-L55)

## particula.gas.properties.kinematic_viscosity.get_kinematic_viscosity

*function*

```python
def get_kinematic_viscosity(dynamic_viscosity: float, fluid_density: float) -> float
```

Calculate the kinematic viscosity of a fluid.

The function calculates ν by dividing the dynamic viscosity (μ)
by the fluid density (ρ).

- ν = μ / ρ
    - ν is Kinematic viscosity [m²/s].
    - μ is Dynamic viscosity [Pa·s].
    - ρ is Fluid density [kg/m³].

**Parameters**

- `dynamic_viscosity` (`float`) — Dynamic viscosity of the fluid [Pa·s].
- `fluid_density` (`float`) — Density of the fluid [kg/m³].

**Returns**

- (`float`) — The kinematic viscosity [m²/s].

**Examples**

```py title="Example usage"
import particula as par
par.gas.get_kinematic_viscosity(1.8e-5, 1.2)
# Output: ~1.5e-5
```

> **References**
>
> - IUPAC, Gold Book, entry K03395.
>   https://doi.org/10.1351/goldbook.K03395

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L58-L92)

## particula.gas.properties.kinematic_viscosity.get_kinematic_viscosity_via_system_state

*function*

```python
def get_kinematic_viscosity_via_system_state(temperature: float, fluid_density: float, reference_viscosity: float = REF_VISCOSITY_AIR_STP, reference_temperature: float = REF_TEMPERATURE_STP) -> float
```

Calculate the kinematic viscosity of air by first computing its dynamic
viscosity.

The calculation divides the Sutherland dynamic viscosity by the
supplied density. Only omitted reference values earn default credit.

- ν = μ / ρ
    - ν is Kinematic viscosity [m²/s].
    - μ is Dynamic viscosity [Pa·s].
    - ρ is Fluid density [kg/m³].

> **Where**
>
> - ν is Kinematic viscosity [m²/s].
> - μ is Dynamic viscosity [Pa·s].
> - ρ is Fluid density [kg/m³].

**Parameters**

- `temperature` (`float`) — Desired air temperature [K]. Must be > 0.
- `fluid_density` (`float`) — Density of the fluid [kg/m³].
- `reference_viscosity` (`float`) (default: `REF_VISCOSITY_AIR_STP`) — Reference dynamic viscosity [Pa·s].
- `reference_temperature` (`float`) (default: `REF_TEMPERATURE_STP`) — Reference temperature [K].

**Returns**

- (`float`) — The kinematic viscosity of air [m²/s].

**Examples**

```py title="Example usage"
import particula as par
par.gas.get_kinematic_viscosity_via_system_state(300, 1.2)
# Output: ~1.5e-5
```

> **References**
>
> - W. Sutherland (1893), p. 513, Eq. (3).
>   https://doi.org/10.1080/14786449308620508

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/kinematic_viscosity.py#L95-L162)
