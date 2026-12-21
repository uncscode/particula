# particula.particles.properties.slip_correction_module

*module*

Cunningham slip correction for a spherical particle in a gas.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/slip_correction_module.py#L1-L1)

## particula.particles.properties.slip_correction_module._SCOPE

*attribute* · *module attribute*

```python
_SCOPE = 'particle.transport.slip.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/slip_correction_module.py#L17-L17)

## particula.particles.properties.slip_correction_module._invoke_with_arguments

*function*

```python
def _invoke_with_arguments(checked, args, kwargs)
```

Unpack caller keywords only at the original validated function.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/slip_correction_module.py#L50-L52)

## particula.particles.properties.slip_correction_module._isolated_slip

*function*

```python
def _isolated_slip(calculate, kn, seen)
```

Keep conversions, ufunc error handlers and warnings inside this call.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/slip_correction_module.py#L37-L47)

## particula.particles.properties.slip_correction_module._opaque_call

*function*

```python
def _opaque_call(func, *args, **kwargs)
```

Mask conversions and arithmetic that can execute arbitrary Python.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/slip_correction_module.py#L29-L34)

## particula.particles.properties.slip_correction_module._record_slip

*function*

```python
def _record_slip(result)
```

Record a nonempty finite result from an ordinary numeric operand.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/slip_correction_module.py#L136-L144)

## particula.particles.properties.slip_correction_module._slip_query

*function*

```python
def _slip_query(calculate)
```

Place validation and the formula inside the same citation boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/slip_correction_module.py#L55-L88)

## particula.particles.properties.slip_correction_module._validate_and_calculate

*function*

```python
def _validate_and_calculate(calculate, kn)
```

Apply the same nonnegative and finite constraints as validate_inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/slip_correction_module.py#L20-L26)

## particula.particles.properties.slip_correction_module.get_cunningham_slip_correction

*function*

```python
def get_cunningham_slip_correction(knudsen_number: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the Cunningham slip correction factor for small particles in a
fluid.

The slip correction factor (C_c) accounts for non-continuum effects on
small particles, correcting for the no-slip assumption used in Stokes'
law. It is calculated using:

- C_c = 1 + Kn × (1.257 + 0.4 × exp(-1.1 / Kn))
    - Kn is the molecular mean free path divided by sphere radius
      (twice the mean free path divided by diameter). At zero, C_c = 1.

**Parameters**

- `knudsen_number` (`Union[float, NDArray[np.float64]]`) — Knudsen number (dimensionless).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Slip correction factor (dimensionless).

**Examples**

``` py title="Example"
import particula as par
par.particles.get_cunningham_slip_correction(0.1)
# Output: 1.1257006680680317
```

> **References**
>
> - C. N. Davies (1945), Definitive equations for the fluid resistance
>   of spheres, abstract, slip correction in gases.
>   https://doi.org/10.1088/0959-5309/57/4/301
> - Mailler et al. (2023), AerSett v1.0, Section 5, Eqs. (19), (22).
>   https://doi.org/10.5194/gmd-16-1119-2023

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/slip_correction_module.py#L91-L133)
