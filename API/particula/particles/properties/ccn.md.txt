# particula.particles.properties.ccn

*module*

Equilibrium CCN spectra for discrete, resolved and statistical particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L1-L1)

## particula.particles.properties.ccn._KELVIN

*attribute* · *module attribute*

```python
_KELVIN = get_kelvin_radius
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L316-L316)

## particula.particles.properties.ccn._THRESHOLD

*attribute* · *module attribute*

```python
_THRESHOLD = get_kappa_kohler_critical_dry_diameter
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L315-L315)

## particula.particles.properties.ccn.CCNConfig

*class* · *dataclass*

```python
class CCNConfig
```

Define counter settings and the dry material model.

saturation_ratios are dimensionless and above one. Supply either kappa
(one value or one per box) or material_kappa in particle material order,
with zero in the water lane. Supply water_index explicitly, using None
for an all-dry material list. kelvin_diameter is A in metres, scalar or
per box. If omitted, use the live box temperature (K), surface tension
(N/m), water density (kg/m³) and water molar mass (kg/mol).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L39-L125)

### particula.particles.properties.ccn.CCNConfig.kappa

*attribute* · *class attribute* · *instance attribute*

```python
kappa: float | tuple[float, ...] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L53-L53)

### particula.particles.properties.ccn.CCNConfig.kelvin_diameter

*attribute* · *class attribute* · *instance attribute*

```python
kelvin_diameter: float | tuple[float, ...] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L55-L55)

### particula.particles.properties.ccn.CCNConfig.material_kappa

*attribute* · *class attribute* · *instance attribute*

```python
material_kappa: tuple[float, ...] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L54-L54)

### particula.particles.properties.ccn.CCNConfig.saturation_ratios

*attribute* · *instance attribute*

```python
saturation_ratios: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L51-L51)

### particula.particles.properties.ccn.CCNConfig.surface_tension

*attribute* · *class attribute* · *instance attribute*

```python
surface_tension: float = 0.072
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L56-L56)

### particula.particles.properties.ccn.CCNConfig.water_density

*attribute* · *class attribute* · *instance attribute*

```python
water_density: float = 997.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L57-L57)

### particula.particles.properties.ccn.CCNConfig.water_index

*attribute* · *instance attribute*

```python
water_index: int | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L52-L52)

### particula.particles.properties.ccn.CCNConfig.water_molar_mass

*attribute* · *class attribute* · *instance attribute*

```python
water_molar_mass: float = 0.01801528
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L58-L58)

### particula.particles.properties.ccn.CCNConfig.kelvin_temperature_product

*property*

```python
kelvin_temperature_product
```

Return A times T in m K for constant water properties.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L89-L93)

### particula.particles.properties.ccn.CCNConfig.__init__

*method*

```python
def __init__(saturation_ratios: tuple[float, ...], water_index: int | None, kappa: float | tuple[float, ...] | None = None, material_kappa: tuple[float, ...] | None = None, kelvin_diameter: float | tuple[float, ...] | None = None, surface_tension: float = 0.072, water_density: float = 997.0, water_molar_mass: float = 0.01801528) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L0-L0)

### particula.particles.properties.ccn.CCNConfig.__post_init__

*method*

```python
def __post_init__()
```

Freeze input coordinates and reject conflicting material models.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L60-L86)

### particula.particles.properties.ccn.CCNConfig.bind

*method*

```python
def bind(boxes, materials, distribution)
```

Validate population and material axes and expand per-box inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L95-L125)

## particula.particles.properties.ccn.CCNResult

*class* · *dataclass*

```python
class CCNResult
```

Number density (box, setting) and critical dry diameters [m].

Common κ yields diameters (box, setting). Mixed material yields individual
diameters (box, slot, setting), with NaN for slots without a dry seed.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L128-L137)

### particula.particles.properties.ccn.CCNResult.critical_dry_diameter

*attribute* · *instance attribute*

```python
critical_dry_diameter: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L137-L137)

### particula.particles.properties.ccn.CCNResult.equilibrium_ccn_number_concentration

*attribute* · *instance attribute*

```python
equilibrium_ccn_number_concentration: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L136-L136)

### particula.particles.properties.ccn.CCNResult.__init__

*method*

```python
def __init__(equilibrium_ccn_number_concentration: np.ndarray, critical_dry_diameter: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L0-L0)

## particula.particles.properties.ccn._evaluate

*function*

```python
def _evaluate(masses, population, volume, density, temperature, distribution, config, fixed=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L155-L223)

## particula.particles.properties.ccn._sample_state

*function*

```python
def _sample_state(state, config, fixed)
```

Evaluate an accepted snapshot with optional cached critical sizes.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L237-L260)

## particula.particles.properties.ccn._spectrum_uses

*function*

```python
def _spectrum_uses(seed, common, config, kappa)
```

Distinguish a returned common threshold from empty mixed padding.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L140-L152)

## particula.particles.properties.ccn._values

*function*

```python
def _values(value, name, lower=0.0, strict=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L28-L36)

## particula.particles.properties.ccn.evaluate_ccn

*function*

```python
def evaluate_ccn(state, config: CCNConfig) -> CCNResult
```

Evaluate CCN number [m⁻³] and dry thresholds [m] on a snapshot.

For statistical particles specify water_index equal to the dry species
count. Mixed critical diameters correspond to weighted chemistry nodes,
including inactive padding, with no individual particle identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L226-L234)

## particula.particles.properties.ccn.evaluate_ccn_history

*function*

```python
def evaluate_ccn_history(history, config: CCNConfig) -> CCNResult
```

Evaluate a saved native history on a new saturation grid.

Requires slot masses, populations, sampled volume and material densities.
Temperature is needed for a temperature-derived Kelvin length. Legacy
discrete concentration histories use their per-volume convention.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/ccn.py#L263-L312)
