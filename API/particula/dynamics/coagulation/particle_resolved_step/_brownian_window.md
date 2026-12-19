# particula.dynamics.coagulation.particle_resolved_step._brownian_window

*module*

Private finite Brownian window for the measured G2 initial conditions.

Only the alternating neutral two-material box in studies/sd-g2/protocol.md
is admitted. Host matching follows Shima et al. (2009), with at most one
collection per pair. The same Fuchs transport and grouped admission are
used on both paths. No public runnable or resident checkpoint is implied.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L1-L1)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._Backend

*attribute* · *module attribute*

```python
_Backend = Literal['numpy', 'cuda:0']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L31-L31)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._DENSITY

*attribute* · *module attribute*

```python
_DENSITY = 1400.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L35-L35)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._INVENTORY

*attribute* · *module attribute*

```python
_INVENTORY = np.array([4096 * _MASS, 4096 * 8 * _MASS])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L37-L37)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._LAW

*attribute* · *module attribute*

```python
_LAW = 'G2-v1/293K/101325Pa/PCG64/permutation-random/numpy-2.3.4'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L38-L38)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._MASS

*attribute* · *module attribute*

```python
_MASS = 4 * pi / 3 * _DENSITY * 1e-08 ** 3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L36-L36)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._SUPPLIED

*attribute* · *module attribute*

```python
_SUPPLIED = 'supplied-v1/293K/101325Pa/adjacent-pairs/numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L39-L39)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._Sampler

*attribute* · *module attribute*

```python
_Sampler = Literal['pcg64', 'supplied']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L32-L32)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._Schedule

*attribute* · *module attribute*

```python
_Schedule = tuple[sd._Indices, sd._Values]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L33-L33)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._VOLUME

*attribute* · *module attribute*

```python
_VOLUME = 8192 / 10000000000000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L34-L34)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection

*class* · *dataclass*

```python
class _Inspection(ParticleData)
```

Bases: `particula.particles.particle_data.ParticleData`

Detached output, including when a pass made no collections.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L63-L68)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.charge

*attribute* · *instance attribute*

```python
charge: NDArray[np.float64] = charge
```

Inherited from: `particula.particles.particle_data.ParticleData`

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L116-L116)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.density

*attribute* · *instance attribute*

```python
density: NDArray[np.float64] = density
```

Inherited from: `particula.particles.particle_data.ParticleData`

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L117-L117)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.distribution_type

*attribute* · *class attribute* · *instance attribute*

```python
distribution_type: str | None = distribution_type
```

Inherited from: `particula.particles.particle_data.ParticleData`

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L119-L119)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.masses

*attribute* · *instance attribute*

```python
masses: NDArray[np.float64] = masses
```

Inherited from: `particula.particles.particle_data.ParticleData`

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L115-L115)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.population

*attribute* · *instance attribute*

```python
population: NDArray[np.float64] = population
```

Inherited from: `particula.particles.particle_data.ParticleData`

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L128-L128)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.radius_grid

*attribute* · *class attribute* · *instance attribute*

```python
radius_grid: NDArray[np.float64] | None = radius_grid
```

Inherited from: `particula.particles.particle_data.ParticleData`

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L120-L120)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.volume

*attribute* · *instance attribute*

```python
volume: NDArray[np.float64] = volume
```

Inherited from: `particula.particles.particle_data.ParticleData`

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L118-L118)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.concentration

*property* · *writable*

```python
concentration: NDArray[np.float64]
```

Inherited from: `particula.particles.particle_data.ParticleData`

Deprecated writable 0.3 alias for legacy-compatible volumes.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L149-L152)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.effective_density

*property*

```python
effective_density: NDArray[np.float64]
```

Inherited from: `particula.particles.particle_data.ParticleData`

Mixture density from total mass divided by additive material volume.

**Returns**

- (`NDArray[np.float64]`) — Effective density in kg/m^3 with shape (n_boxes, n_particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L479-L492)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.mass_fractions

*property*

```python
mass_fractions: NDArray[np.float64]
```

Inherited from: `particula.particles.particle_data.ParticleData`

Mass fractions per species for each particle.

**Returns**

- (`NDArray[np.float64]`) — Mass fractions with shape (n_boxes, n_particles, n_species).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L495-L507)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.n_boxes

*property*

```python
n_boxes: int
```

Inherited from: `particula.particles.particle_data.ParticleData`

Number of simulation boxes.

**Returns**

- (`int`) — The size of the batch dimension (n_boxes).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L223-L229)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.n_particles

*property*

```python
n_particles: int
```

Inherited from: `particula.particles.particle_data.ParticleData`

Number of particles per box.

**Returns**

- (`int`) — The number of particles (n_particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L232-L238)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.n_species

*property*

```python
n_species: int
```

Inherited from: `particula.particles.particle_data.ParticleData`

Number of chemical species.

**Returns**

- (`int`) — The number of species (n_species).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L241-L247)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.number_density

*property*

```python
number_density: NDArray[np.float64]
```

Inherited from: `particula.particles.particle_data.ParticleData`

Return fresh per-box number density in m^-3.

Sum discrete/resolved slot densities; integrate PDF node density
over the explicit radius grid using trapezoidal quadrature.

**Returns**

- (`NDArray[np.float64]`) — Number density with shape (n_boxes,).

**Raises**

- `ValueError` — If the representation fails read-only validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L415-L433)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.radii

*property*

```python
radii: NDArray[np.float64]
```

Inherited from: `particula.particles.particle_data.ParticleData`

Particle radii derived from mass and density.

**Returns**

- (`NDArray[np.float64]`) — Radii in meters with shape (n_boxes, n_particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L250-L259)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.slot_concentration_density

*property*

```python
slot_concentration_density: NDArray[np.float64]
```

Inherited from: `particula.particles.particle_data.ParticleData`

Return fresh per-slot number density or radius-PDF density.

Discrete and resolved slots have units m^-3; PDF nodes have units
m^-4. The result has shape (n_boxes, n_particles) and is detached
from the raw population array.

**Returns**

- (`NDArray[np.float64]`) — Per-slot density on the declared representation's grid.

**Raises**

- `ValueError` — If the kind, grid, volume, or raw data is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L338-L352)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.species_mass_density

*property*

```python
species_mass_density: NDArray[np.float64]
```

Inherited from: `particula.particles.particle_data.ParticleData`

Return fresh per-species particle mass density in kg/m^3.

Weight species masses by raw slot density. For PDFs, integrate
the product of mass and dN/dr on the explicit radius grid using
trapezoidal node weights, rather than summing PDF nodes.

**Returns**

- (`NDArray[np.float64]`) — Particle mass density with shape (n_boxes, n_species).

**Raises**

- `ValueError` — If the representation fails read-only validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L436-L458)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.species_mass_inventory

*property*

```python
species_mass_inventory: NDArray[np.float64]
```

Inherited from: `particula.particles.particle_data.ParticleData`

Return fresh extensive particle mass per species in kg.

**Returns**

- (`NDArray[np.float64]`) — Mass inventory with shape (n_boxes, n_species).

**Raises**

- `ValueError` — If the representation fails read-only validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L461-L476)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.total_mass

*property*

```python
total_mass: NDArray[np.float64]
```

Inherited from: `particula.particles.particle_data.ParticleData`

Total mass per particle.

**Returns**

- (`NDArray[np.float64]`) — Total mass in kilograms with shape (n_boxes, n_particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L262-L268)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.copy

*method*

```python
def copy() -> _Inspection
```

Keep the inspection marker when copying the arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L66-L68)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.__init__

*method*

```python
def __init__(masses: NDArray[np.float64], concentration: NDArray[np.float64] | None = None, charge: NDArray[np.float64] | None = None, density: NDArray[np.float64] | None = None, volume: NDArray[np.float64] | None = None, distribution_type: str | None = None, radius_grid: NDArray[np.float64] | None = None, *, population: NDArray[np.float64] | None = None) -> None
```

Inherited from: `particula.particles.particle_data.ParticleData`

Bind extensive storage or the compatible 0.3 concentration array.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L100-L135)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.__post_init__

*method*

```python
def __post_init__() -> None
```

Inherited from: `particula.particles.particle_data.ParticleData`

Validate raw array shapes without interpreting distribution kind.

**Raises**

- `ValueError` — If raw field shapes or species dimensions disagree.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L161-L220)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection._check_legacy_population

*method*

```python
def _check_legacy_population() -> None
```

Inherited from: `particula.particles.particle_data.ParticleData`

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L137-L145)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.set_slot_concentration_density

*method*

```python
def set_slot_concentration_density(density_by_slot: ArrayLike, *, volume: ArrayLike | None = None) -> None
```

Inherited from: `particula.particles.particle_data.ParticleData`

Replace particle population from per-slot density and air volume.

**Parameters**

- `density_by_slot` (`ArrayLike`) — Nonnegative number densities (m^-3) for bins or resolved slots, or radius-PDF ordinates (m^-4). Supply shape (n_boxes, n_particles), or (n_particles,) for one box.
- `volume` (`ArrayLike | None`) (default: `None`) — Represented air volume (m^3), as one positive scalar for all boxes or an array of shape (n_boxes,). Omit to use each box's current volume.

Writes density times the selected volume into the existing population
array. A supplied volume is committed in the same update.

**Raises**

- `TypeError` — If an input does not contain real numbers.
- `ValueError` — If the representation, shape, values or storage
prevent an in-place update. Both arrays retain their values.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L354-L412)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Inspection.validate_representation

*method*

```python
def validate_representation() -> None
```

Inherited from: `particula.particles.particle_data.ParticleData`

Validate storage for its declared distribution interpretation.

Call after directly changing writable arrays. This read-only check
never repairs state; derived population helpers call it on every read.
Each box requires positive represented volume. PDF nodes must form an
increasing, positive radius grid with at least two nodes.

**Raises**

- `ValueError` — If kind, grid, volume, shape, or values are invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/particle_data.py#L270-L335)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._Pass

*class* · *dataclass*

```python
class _Pass
```

Detached next checkpoint and per-pass diagnostics in matching order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L147-L156)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Pass.bound

*attribute* · *instance attribute*

```python
bound: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L156-L156)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Pass.data

*attribute* · *instance attribute*

```python
data: sd._Values
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L155-L155)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Pass.pairs

*attribute* · *instance attribute*

```python
pairs: sd._Indices
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L152-L152)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Pass.tickets

*attribute* · *instance attribute*

```python
tickets: sd._Values
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L153-L153)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Pass.window

*attribute* · *instance attribute*

```python
window: _Window
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L151-L151)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Pass.__init__

*method*

```python
def __init__(window: _Window, pairs: sd._Indices, tickets: sd._Values, data: sd._Values, bound: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L0-L0)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._Totals

*class*

```python
class _Totals(NamedTuple)
```

Bases: `NamedTuple`

Validated member count, species masses (kg) and material volume (m³).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L71-L88)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Totals.members

*attribute* · *instance attribute*

```python
members: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L74-L74)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Totals.species

*attribute* · *instance attribute*

```python
species: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L75-L75)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Totals.volume

*attribute* · *instance attribute*

```python
volume: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L76-L76)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Totals.freeze

*method* · *classmethod*

```python
def freeze(inventory: sd._Inventory) -> _Totals
```

Detach both lanes without retaining a mutable NumPy array.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L78-L82)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Totals.inventory

*method*

```python
def inventory() -> sd._Inventory
```

Recover the prior pass totals. Preflight requires neutral slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L84-L88)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window

*class* · *dataclass*

```python
class _Window
```

In-memory checkpoint. Only the private constructors create these.

Clock and stream identity are part of the saved state. The digest
catches accidental edits. This is not a reader for untrusted data.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L91-L144)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.backend

*attribute* · *instance attribute*

```python
backend: _Backend
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L102-L102)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.box_id

*attribute* · *instance attribute*

```python
box_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L99-L99)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.checksum

*attribute* · *class attribute* · *instance attribute*

```python
checksum: bytes = field(default=b'', repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L109-L109)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.completed

*attribute* · *instance attribute*

```python
completed: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L104-L104)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.counts

*attribute* · *class attribute* · *instance attribute*

```python
counts: bytes = field(repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L106-L106)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.identity

*attribute* · *instance attribute*

```python
identity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L103-L103)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.masses

*attribute* · *class attribute* · *instance attribute*

```python
masses: bytes = field(repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L107-L107)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.passes

*attribute* · *instance attribute*

```python
passes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L101-L101)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.stream

*attribute* · *class attribute* · *instance attribute*

```python
stream: bytes = field(repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L105-L105)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.totals

*attribute* · *instance attribute*

```python
totals: _Totals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L108-L108)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.weight

*attribute* · *instance attribute*

```python
weight: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L100-L100)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.time

*property*

```python
time: float
```

Return cumulative simulated seconds since initialization.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L112-L114)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.__init__

*method*

```python
def __init__(box_id: int, weight: int, passes: int, backend: _Backend, identity: str, completed: int, stream: bytes, counts: bytes, masses: bytes, totals: _Totals, checksum: bytes = b'') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L0-L0)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window._digest

*method*

```python
def _digest() -> bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L116-L130)

### particula.dynamics.coagulation.particle_resolved_step._brownian_window._Window.snapshot

*method*

```python
def snapshot() -> ParticleData
```

Detach arrays in SI units without advancing time or the stream.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L132-L144)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._advance

*function*

```python
def _advance(windows: tuple[_Window, ...]) -> tuple[_Pass, ...]
```

Stage one pass per distinct box and return only a complete batch.

The input checkpoints retain all stream, clock and particle data.
To resume, supply the returned windows in any order. An empty batch
is a no-op. Retry from the inputs only with a healthy device context.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L427-L443)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._check_resume

*function*

```python
def _check_resume(window: _Window, sampler: _Sampler) -> None
```

Reject a changed law, runtime, checkpoint or clock before any draw.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L320-L333)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._identity

*function*

```python
def _identity(sampler: _Sampler, backend: _Backend) -> str
```

Identify a local stream contract, including its numerical runtime.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L42-L60)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._initial_box

*function*

```python
def _initial_box(particle: ParticleData) -> tuple[ParticleData, int, _Totals]
```

Validate and detach the exact initial inventory and its weight.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L189-L235)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._numpy_pass

*function*

```python
def _numpy_pass(state: ParticleData, pairs: sd._Indices, tickets: sd._Values, props: sd._Values, factor: int, h: float, bound: float) -> sd._Values
```

Apply exactly the measured vector expression on staged arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L298-L317)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._runtime

*function*

```python
def _runtime(backend: _Backend) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L175-L186)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._save

*function*

```python
def _save(window: _Window, state: ParticleData, rng: np.random.Generator | None) -> _Window
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L159-L172)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._start

*function*

```python
def _start(particle: ParticleData, *, box_id: int, backend: _Backend, sampler: _Sampler, time_step: float, temperature: float, pressure: float) -> _Window
```

Copy a new G2 box and initialize its ID-specific stream.

**Parameters**

- `particle` (`ParticleData`) — One native resolved box of alternating 10 and 20 nm radii, with weights 1, 2 or 4 and per-member masses in kg.
- `box_id` (`int`) — Stable unsigned 32-bit stream index, independent of order. IDs 0 through 255 reuse the corresponding G2 scoring streams for this weight and step size. Reserve disjoint IDs for new work.
- `backend` (`_Backend`) — Explicit NumPy or synchronous host-fed CUDA path.
- `sampler` (`_Sampler`) — "pcg64" for pinned matching or "supplied" for local deterministic NumPy fixtures without a random stream.
- `time_step` (`float`) — Fixed duration in seconds, 1.25 or 0.625.
- `temperature` (`float`) — Air temperature, 293 K.
- `pressure` (`float`) — Air pressure, 101325 Pa.

**Returns**

- (`_Window`) — A detached checkpoint at time zero for this particular inventory.

**Raises**

- `ValueError` — Unsupported initial conditions or runtime.
- `TypeError` — Invalid particle storage or scalar type.
- `ImportError` — CUDA requested without the Warp dependency.
- `RuntimeError` — Warp failed to initialize the requested device.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L238-L295)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._step

*function*

```python
def _step(window: _Window, schedule: _Schedule | None = None) -> _Pass
```

Operate only on detached state and a private copy of the PCG64 stream.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L356-L424)

## particula.dynamics.coagulation.particle_resolved_step._brownian_window._supplied_draw

*function*

```python
def _supplied_draw(active: sd._Indices, schedule: _Schedule) -> _Schedule
```

Detach a full permutation of active slots and one ticket per pair.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py#L336-L353)
