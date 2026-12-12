# particula.gpu.kernels._statistical_coagulation_rate

*module*

Native device encounter rates for two wet statistical quadrature members.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L1-L1)

## particula.gpu.kernels._statistical_coagulation_rate._AIR_MOLAR_MASS

*attribute* · *module attribute*

```python
_AIR_MOLAR_MASS = wp.constant(wp.float64(constants.MOLECULAR_WEIGHT_AIR))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L45-L45)

## particula.gpu.kernels._statistical_coagulation_rate._BOLTZMANN

*attribute* · *module attribute*

```python
_BOLTZMANN = wp.constant(wp.float64(constants.BOLTZMANN_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L44-L44)

## particula.gpu.kernels._statistical_coagulation_rate._CHARGE

*attribute* · *module attribute*

```python
_CHARGE = wp.constant(wp.float64(constants.ELEMENTARY_CHARGE_VALUE))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L49-L49)

## particula.gpu.kernels._statistical_coagulation_rate._GAS_CONSTANT

*attribute* · *module attribute*

```python
_GAS_CONSTANT = wp.constant(wp.float64(constants.GAS_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L43-L43)

## particula.gpu.kernels._statistical_coagulation_rate._PERMITTIVITY

*attribute* · *module attribute*

```python
_PERMITTIVITY = wp.constant(wp.float64(constants.ELECTRIC_PERMITTIVITY))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L50-L50)

## particula.gpu.kernels._statistical_coagulation_rate._REF_TEMPERATURE

*attribute* · *module attribute*

```python
_REF_TEMPERATURE = wp.constant(wp.float64(constants.REF_TEMPERATURE_STP))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L47-L47)

## particula.gpu.kernels._statistical_coagulation_rate._REF_VISCOSITY

*attribute* · *module attribute*

```python
_REF_VISCOSITY = wp.constant(wp.float64(constants.REF_VISCOSITY_AIR_STP))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L46-L46)

## particula.gpu.kernels._statistical_coagulation_rate._SPHERE_VOLUME

*attribute* · *module attribute*

```python
_SPHERE_VOLUME = wp.constant(wp.float64(4.1887902047863905))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L51-L51)

## particula.gpu.kernels._statistical_coagulation_rate._SUTHERLAND

*attribute* · *module attribute*

```python
_SUTHERLAND = wp.constant(wp.float64(constants.SUTHERLAND_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L48-L48)

## particula.gpu.kernels._statistical_coagulation_rate._member_transport

*function*

```python
def _member_transport(mechanism_mask: wp.int32, radius: wp.float64, mass: wp.float64, temperature: wp.float64, viscosity: wp.float64, mean_free_path: wp.float64, settling_density: wp.float64)
```

Return diffusivity, collection length, thermal and settling speeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L54-L91)

## particula.gpu.kernels._statistical_coagulation_rate.pair_statistical_rate

*function*

```python
def pair_statistical_rate(mechanism_mask: wp.int32, radius_first: wp.float64, radius_second: wp.float64, mass_first: wp.float64, mass_second: wp.float64, charge_first: wp.float64, charge_second: wp.float64, temperature: wp.float64, pressure: wp.float64, turbulent_dissipation: wp.float64, fluid_density: wp.float64, settling_density: wp.float64, capture: CaptureData)
```

Evaluate a native encounter rate (m³/s) for two occupied wet members.

Radii (m), masses (kg) and charges (elementary units) come from the same
jointly sampled states. The mask encodes the charged model above bit 7.
Temperature (K), pressure (Pa), dissipation (m²/s³) and air density
(kg/m³) belong to the parcel. Zero settling density selects each member's
effective density. A positive value supplies the box mean (kg/m³).
Dispersion uses the bound material table and returns a negative sentinel
outside its domain. The event owner must reject that trial. Pair counts
and air volume are applied by the event sampler.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L94-L194)

## particula.gpu.kernels._statistical_coagulation_rate.pair_statistical_rate_for_mode

*function*

```python
def pair_statistical_rate_for_mode(mechanism_mask: wp.int32, radius_first: wp.float64, radius_second: wp.float64, mass_first: wp.float64, mass_second: wp.float64, charge_first: wp.float64, charge_second: wp.float64, temperature: wp.float64, pressure: wp.float64, turbulent_dissipation: wp.float64, fluid_density: wp.float64, settling_density: wp.float64, capture: CaptureData, use_optimized: wp.int32)
```

Evaluate a statistical pair encounter rate for the requested mode.

When ``use_optimized == 0``, delegates verbatim to ``pair_statistical_rate``
(textbook reference path). When ``use_optimized != 0``, reuses the parcel's
dynamic viscosity and molecular mean free path inside
``charged_kernel_from_gas_wp`` with exact per-model zero-charge-product
limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_rate.py#L197-L366)
