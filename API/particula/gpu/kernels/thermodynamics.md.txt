# particula.gpu.kernels.thermodynamics

*module*

Validate thermodynamic sidecars and refresh GPU vapor pressures in Pa.

This module owns the fixed, device-local thermodynamic sidecar schema and its
concrete-module-only refresh API. The refresh validates caller-owned Warp
buffers before one device launch, then overwrites vapor pressure in Pa from
temperatures in K. Constant models use their first parameter slot; Buck models
use the canonical water/ice equations and reserve all four parameter slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L1-L1)

## particula.gpu.kernels.thermodynamics.THERMODYNAMICS_MODE_BUCK

*attribute* · *module attribute*

```python
THERMODYNAMICS_MODE_BUCK = wp.int32(BUCK_MODES['auto'])
```

Buck over ice below 273.15 K and liquid at and above it.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L45-L45)

## particula.gpu.kernels.thermodynamics.THERMODYNAMICS_MODE_BUCK_ICE

*attribute* · *module attribute*

```python
THERMODYNAMICS_MODE_BUCK_ICE = wp.int32(BUCK_MODES['ice'])
```

Buck over ice, extrapolated above 273.15 K.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L51-L51)

## particula.gpu.kernels.thermodynamics.THERMODYNAMICS_MODE_BUCK_LIQUID

*attribute* · *module attribute*

```python
THERMODYNAMICS_MODE_BUCK_LIQUID = wp.int32(BUCK_MODES['liquid'])
```

Buck over liquid water, including supercooled water.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L48-L48)

## particula.gpu.kernels.thermodynamics.THERMODYNAMICS_MODE_CONSTANT

*attribute* · *module attribute*

```python
THERMODYNAMICS_MODE_CONSTANT = wp.int32(0)
```

Constant vapor-pressure mode; parameter zero is pressure in Pa.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L42-L42)

## particula.gpu.kernels.thermodynamics.ThermodynamicsConfig

*class* · *dataclass*

```python
class ThermodynamicsConfig
```

Store caller-owned, device-local thermodynamic model inputs.

The frozen dataclass preserves field bindings, but its caller-owned Warp
buffers remain mutable. This validation sidecar does not itself calculate
vapor pressure or update ``gas.vapor_pressure``. In constant mode,
``parameters[:, 0]`` is vapor pressure in Pa. In Buck mode, all four
parameter slots retain their fixed-schema reservation, but are ignored
because the evaluator uses canonical water/ice equations.

**Attributes**

- `modes` (`Any`) — Per-species ``wp.int32`` model codes with shape ``(n_species,)``.
- `parameters` (`Any`) — Per-species ``wp.float64`` parameters with shape ``(n_species, 4)``. Slot zero is constant-mode pressure in Pa; all four slots are reserved and unused for Buck mode.
- `molar_mass_reference` (`Any`) — Ordered ``wp.float64`` compatibility fingerprint with shape ``(n_species,)``.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L69-L92)

### particula.gpu.kernels.thermodynamics.ThermodynamicsConfig.allow_zero_pressure

*attribute* · *class attribute* · *instance attribute*

```python
allow_zero_pressure: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L92-L92)

### particula.gpu.kernels.thermodynamics.ThermodynamicsConfig.modes

*attribute* · *instance attribute*

```python
modes: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L89-L89)

### particula.gpu.kernels.thermodynamics.ThermodynamicsConfig.molar_mass_reference

*attribute* · *instance attribute*

```python
molar_mass_reference: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L91-L91)

### particula.gpu.kernels.thermodynamics.ThermodynamicsConfig.parameters

*attribute* · *instance attribute*

```python
parameters: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L90-L90)

### particula.gpu.kernels.thermodynamics.ThermodynamicsConfig.__init__

*method*

```python
def __init__(modes: Any, parameters: Any, molar_mass_reference: Any, allow_zero_pressure: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L0-L0)

## particula.gpu.kernels.thermodynamics.refresh_vapor_pressure_gpu

*function*

```python
def refresh_vapor_pressure_gpu(thermodynamics: ThermodynamicsConfig, gas: Any, temperature: Any) -> None
```

Refresh caller-owned GPU vapor pressure from thermodynamic models.

Import this concrete-module API from
``particula.gpu.kernels.thermodynamics``; it is intentionally not exported
from ``particula.gpu.kernels``. After validating every input, this function
makes one ``(n_boxes, n_species)`` device launch and overwrites every value
in ``gas.vapor_pressure`` in Pa. Invalid calls raise before mutating that
output buffer. Constant models read ``parameters[:, 0]`` in Pa; Buck models
ignore all four reserved parameter slots and use canonical water/ice
equations.

**Parameters**

- `thermodynamics` (`ThermodynamicsConfig`) — Device-local per-species model sidecar.
- `gas` (`Any`) — Caller-owned ``WarpGasData`` whose vapor pressure is overwritten in Pa.
- `temperature` (`Any`) — Device-local ``wp.float64`` temperatures in K with shape ``(n_boxes,)``.

**Returns**

- (`None`) — ``None``. The function mutates only ``gas.vapor_pressure``.

**Raises**

- `ValueError` — If an input violates the device-array contract or the
configuration is invalid. ``gas.vapor_pressure`` is unchanged.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L406-L465)

## particula.gpu.kernels.thermodynamics.validate_thermodynamics_config

*function*

```python
def validate_thermodynamics_config(thermodynamics: ThermodynamicsConfig | Any | None, n_species: int, device: Any, gas_molar_mass: Any, caller_name: str) -> ThermodynamicsConfig
```

Validate a thermodynamic sidecar and return its identical object.

Structural metadata is validated before any device-to-host readback. Valid
caller buffers are never allocated, replaced, or mutated. This
validation-only function does not launch kernels, evaluate thermodynamic
parameters, calculate vapor pressure, or refresh ``gas.vapor_pressure``.

**Parameters**

- `thermodynamics` (`ThermodynamicsConfig | Any | None`) — Candidate caller-owned configuration.
- `n_species` (`int`) — Expected species count.
- `device` (`Any`) — Active particle and gas Warp device.
- `gas_molar_mass` (`Any`) — Device-local gas molar masses used as the ordered compatibility fingerprint.
- `caller_name` (`str`) — Public entry point used in error messages.

**Returns**

- (`ThermodynamicsConfig`) — The exact ``ThermodynamicsConfig`` instance supplied by the caller.

**Raises**

- `ValueError` — If the configuration schema, device locality, values, or
ordered molar-mass fingerprint is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/thermodynamics.py#L150-L257)
