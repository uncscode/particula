# particula.gas.properties.dynamic_viscosity

*module*

Dynamic viscosity of air from Sutherland's dilute-gas temperature law.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L1-L1)

## particula.gas.properties.dynamic_viscosity._CONSTANT

*attribute* · *module attribute*

```python
_CONSTANT = 'gas.viscosity.air_constant'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L21-L21)

## particula.gas.properties.dynamic_viscosity._DEFAULT_USES

*attribute* · *module attribute*

```python
_DEFAULT_USES = frozenset((_LAW, _CONSTANT, _VISCOSITY, _TEMPERATURE))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L24-L24)

## particula.gas.properties.dynamic_viscosity._LAW

*attribute* · *module attribute*

```python
_LAW = 'gas.viscosity.sutherland.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L20-L20)

## particula.gas.properties.dynamic_viscosity._TEMPERATURE

*attribute* · *module attribute*

```python
_TEMPERATURE = 'gas.viscosity.reference_temperature'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L23-L23)

## particula.gas.properties.dynamic_viscosity._VISCOSITY

*attribute* · *module attribute*

```python
_VISCOSITY = 'gas.viscosity.reference_viscosity'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L22-L22)

## particula.gas.properties.dynamic_viscosity._unobserved_viscosity

*attribute* · *module attribute*

```python
_unobserved_viscosity = get_dynamic_viscosity.__wrapped__
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L144-L144)

## particula.gas.properties.dynamic_viscosity._invoke

*function*

```python
def _invoke(checked, args, kwargs)
```

Bind caller arguments only at the original validated function.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L39-L41)

## particula.gas.properties.dynamic_viscosity._isolated_query

*function*

```python
def _isolated_query(checked, args, kwargs)
```

Keep conversions, overloaded arithmetic and warnings out of capture.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L44-L64)

## particula.gas.properties.dynamic_viscosity._positive_real

*function*

```python
def _positive_real(value)
```

Require positive finite native values without coercing user objects.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L27-L36)

## particula.gas.properties.dynamic_viscosity._unqualified_law

*function*

```python
def _unqualified_law(law)
```

Keep dynamic dispatch while withholding credit from unaudited paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L147-L149)

## particula.gas.properties.dynamic_viscosity._viscosity_query

*function*

```python
def _viscosity_query(checked)
```

Specialize the common single-float call and preserve general binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L67-L92)

## particula.gas.properties.dynamic_viscosity.get_dynamic_viscosity

*function*

```python
def get_dynamic_viscosity(temperature: float, reference_viscosity: float = REF_VISCOSITY_AIR_STP, reference_temperature: float = REF_TEMPERATURE_STP) -> float
```

Calculate the dynamic viscosity of air using Sutherland's formula.

- μ(T) = μ₀ × (T / T₀)^(3/2) × (T₀ + S) / (T + S)
    - μ(T) is the dynamic viscosity at temperature T (Pa·s).
    - μ₀ is the reference viscosity (Pa·s).
    - T is the temperature in Kelvin.
    - T₀ is the reference temperature in Kelvin.
    - S is fixed at 110.4 K, including with custom reference values.

**Parameters**

- `temperature` (`float`) — Desired air temperature in Kelvin. Must be > 0.
- `reference_viscosity` (`float`) (default: `REF_VISCOSITY_AIR_STP`) — Dynamic viscosity in Pa·s at the reference temperature (default 1.716e-5 Pa·s).
- `reference_temperature` (`float`) (default: `REF_TEMPERATURE_STP`) — Gas temperature in Kelvin for the reference viscosity (default 273.15 K).

**Returns**

- (`float`) — Dynamic viscosity of air at the given temperature in Pa·s.

**Examples**

``` py title="Example Float Usage"
import particula as par
par.gas.get_dynamic_viscosity(300.0)
# Output (approx.): 1.846e-05
```

> **References**
>
> - W. Sutherland (1893), p. 513, Eq. (3), temperature dependence.
>   https://doi.org/10.1080/14786449308620508
> - B. J. Cantwell (2024), Aircraft and Rocket Propulsion, AA283
>   course reader, Section 1.3.4, Eq. (1.40), air parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/dynamic_viscosity.py#L95-L139)
