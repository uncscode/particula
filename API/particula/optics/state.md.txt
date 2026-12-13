# particula.optics.state

*module*

Bulk and individual optics from native particle state.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L1-L1)

## particula.optics.state.OpticalConfig

*class* · *dataclass*

```python
class OpticalConfig
```

Prescribed sphere indices for homogeneous or layered population optics.

Wavelengths are ordered vacuum wavelengths [m]. Supply an absolute
particle index (scalar or per wavelength), or a species index table
(wavelength, material) in native particle-material order. Medium index
is real, positive and constant across the spectrum.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L51-L143)

### particula.optics.state.OpticalConfig.medium_index

*attribute* · *instance attribute*

```python
medium_index: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L62-L62)

### particula.optics.state.OpticalConfig.particle_index

*attribute* · *instance attribute*

```python
particle_index: tuple[complex, ...] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L63-L63)

### particula.optics.state.OpticalConfig.species_index

*attribute* · *instance attribute*

```python
species_index: tuple[tuple[complex, ...], ...] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L64-L64)

### particula.optics.state.OpticalConfig.wavelength

*attribute* · *instance attribute*

```python
wavelength: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L61-L61)

### particula.optics.state.OpticalConfig.__init__

*method*

```python
def __init__(wavelength, *, particle_index=None, species_index=None, medium_index=1.0)
```

Validate and freeze wavelengths and the chosen index model.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L66-L117)

### particula.optics.state.OpticalConfig.metadata

*method*

```python
def metadata()
```

Return JSON-compatible optical inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L127-L143)

### particula.optics.state.OpticalConfig.validate_materials

*method*

```python
def validate_materials(materials)
```

Check the species table against the native material axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L119-L125)

## particula.optics.state._get_homogeneous_optics

*function*

```python
def _get_homogeneous_optics(particles, config)
```

Reduce native homogeneous spheres over the weighted particle axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L229-L253)

## particula.optics.state._get_tiled_optics

*function*

```python
def _get_tiled_optics(particles, config, core_material)
```

Limit material mixing and multipole workspace for resolved nodes.

**Parameters**

- `particles` — Resolved slots or statistical quadrature nodes.
- `config` — Spectrum with vacuum wavelengths (m) and absolute indices.
- `core_material` — Core column, or None for homogeneous mixing.

**Returns**

- PopulationOptics with intensities normalized after tile reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L256-L322)

## particula.optics.state._index

*function*

```python
def _index(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L17-L25)

## particula.optics.state.lorentz_lorenz

*function*

```python
def lorentz_lorenz(index)
```

Convert absolute refractive index to Lorentz–Lorenz polarizability.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L28-L31)

## particula.optics.state.mix_refractive_index

*function*

```python
def mix_refractive_index(index, volume_fraction)
```

Mix absolute indices along the last axis on a volume basis.

The fractions are dimensionless, nonnegative and sum to one.
Both inputs broadcast with their common final material axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L34-L48)

## particula.optics.state.particle_optics

*function*

```python
def particle_optics(particles, config)
```

Return per-particle Mie efficiencies and cross sections.

Arrays have axes (box, wavelength, slot). Empty slots have zero radius
for the optical calculation. Discrete and resolved sizes come from
material mass and density. Continuous PDFs use their explicit nodes.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L146-L188)

## particula.optics.state.population_optics

*function*

```python
def population_optics(particles, config, *, core_material=None, statistical_quadrature='rank') -> PopulationOptics
```

Evaluate number-weighted wet optics on a CPU snapshot.

**Parameters**

- `particles` — Native population. Statistical observations integrate weighted nodes, with liquid water after dry species.
- `config` — OpticalConfig with absolute indices and wavelengths (m).
- `core_material` (default: `None`) — Optional material index for a concentric core. All remaining materials form a Lorentz–Lorenz mixed shell. Requires species indices and resolved or statistical particle masses.
- `statistical_quadrature` (default: `'rank'`) — Use rank to retain stored chemistry variation or subgroup to evaluate one mean per statistical subgroup.

**Returns**

- (`PopulationOptics`) — PopulationOptics with coefficients (m⁻¹) by box and wavelength.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L191-L226)
