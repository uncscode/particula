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

For a continuous PDF, `pdf_radius="grid"` uses the explicit radius
nodes as sphere sizes. Choose `"material"` to follow per-particle
mass changes on a fixed integration grid. Other distributions always
use material radii.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L52-L161)

### particula.optics.state.OpticalConfig.medium_index

*attribute* · *instance attribute*

```python
medium_index: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L68-L68)

### particula.optics.state.OpticalConfig.particle_index

*attribute* · *instance attribute*

```python
particle_index: tuple[complex, ...] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L69-L69)

### particula.optics.state.OpticalConfig.pdf_radius

*attribute* · *class attribute* · *instance attribute*

```python
pdf_radius: str = 'grid'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L71-L71)

### particula.optics.state.OpticalConfig.species_index

*attribute* · *instance attribute*

```python
species_index: tuple[tuple[complex, ...], ...] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L70-L70)

### particula.optics.state.OpticalConfig.wavelength

*attribute* · *instance attribute*

```python
wavelength: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L67-L67)

### particula.optics.state.OpticalConfig.__init__

*method*

```python
def __init__(wavelength, *, particle_index=None, species_index=None, medium_index=1.0, pdf_radius='grid')
```

Validate and freeze the optical spectrum and PDF size convention.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L73-L131)

### particula.optics.state.OpticalConfig.metadata

*method*

```python
def metadata()
```

Return JSON-compatible optical inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L141-L161)

### particula.optics.state.OpticalConfig.validate_materials

*method*

```python
def validate_materials(materials)
```

Check the species table against the native material axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L133-L139)

## particula.optics.state._get_homogeneous_optics

*function*

```python
def _get_homogeneous_optics(particles, config)
```

Reduce native homogeneous spheres over the weighted particle axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L283-L307)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L310-L376)

## particula.optics.state._index

*function*

```python
def _index(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L18-L26)

## particula.optics.state.lorentz_lorenz

*function*

```python
def lorentz_lorenz(index)
```

Convert absolute refractive index to Lorentz–Lorenz polarizability.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L29-L32)

## particula.optics.state.mix_refractive_index

*function*

```python
def mix_refractive_index(index, volume_fraction)
```

Mix absolute indices along the last axis on a volume basis.

The fractions are dimensionless, nonnegative and sum to one.
Both inputs broadcast with their common final material axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L35-L49)

## particula.optics.state.particle_optics

*function*

```python
def particle_optics(particles, config)
```

Return per-particle Mie efficiencies and cross sections.

Arrays have axes (box, wavelength, slot). Empty slots have zero radius
for the optical calculation. Discrete and resolved sizes come from
material mass and density. Continuous PDFs use their explicit nodes
unless config.pdf_radius is "material". In that mode a cohort with
zero representable volume has zero area even if its PDF ordinate
remains positive. Overflow in occupied material volumes raises
FloatingPointError.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L164-L236)

## particula.optics.state.population_optics

*function*

```python
def population_optics(particles, config, *, core_material=None, statistical_quadrature='rank') -> PopulationOptics
```

Evaluate number-weighted optics on a CPU snapshot.

A continuous PDF always integrates over its original radius grid.
By default these nodes also set the optical size, even after growth.
Set `pdf_radius="material"` in OpticalConfig for wet spheres whose
per-particle masses evolve at fixed nodes.

**Parameters**

- `particles` — Native population. Statistical observations integrate weighted nodes, with liquid water after dry species.
- `config` — OpticalConfig with absolute indices and wavelengths (m).
- `core_material` (default: `None`) — Optional material index for a concentric core. All remaining materials form a Lorentz–Lorenz mixed shell. Requires species indices and resolved or statistical particle masses.
- `statistical_quadrature` (default: `'rank'`) — Use rank to retain stored chemistry variation or subgroup to evaluate one mean per statistical subgroup.

**Returns**

- (`PopulationOptics`) — PopulationOptics with coefficients (m⁻¹) by box and wavelength.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/state.py#L239-L280)
