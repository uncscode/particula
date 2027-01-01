# particula.dynamics.nucleation.statistical_source

*module*

Admit external emissions and gas-backed birth into fixed statistical rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L1-L1)

## particula.dynamics.nucleation.statistical_source.DEFAULT_MAXIMUM_SLOT_WEIGHT

*attribute* · *module attribute*

```python
DEFAULT_MAXIMUM_SLOT_WEIGHT = np.finfo(np.float64).max
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L30-L30)

## particula.dynamics.nucleation.statistical_source.SOURCE_GAS_DEBIT_RTOL

*attribute* · *module attribute*

```python
SOURCE_GAS_DEBIT_RTOL = 0.0001
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L31-L31)

## particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout

*class* · *dataclass*

```python
class StatisticalSourceLayout
```

Original shapes and a fixed workspace of occupied and free rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L132-L275)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout.charge

*attribute* · *instance attribute*

```python
charge: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L140-L140)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout.count

*attribute* · *instance attribute*

```python
count: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L138-L138)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout.mass

*attribute* · *instance attribute*

```python
mass: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L139-L139)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout.packets

*attribute* · *instance attribute*

```python
packets: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L137-L137)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout.point

*attribute* · *instance attribute*

```python
point: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L141-L141)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout.template

*attribute* · *instance attribute*

```python
template: StatisticalParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L136-L136)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout.__init__

*method*

```python
def __init__(template: StatisticalParticleData, packets: tuple, count: np.ndarray, mass: np.ndarray, charge: np.ndarray, point: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L0-L0)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout.from_particles

*method* · *classmethod*

```python
def from_particles(particles)
```

Bind preserved flanks and identify points eligible for extra members.

**Parameters**

- `particles` — Source statistical population, fitted or already evolved.

**Returns**

- Detached layout. Vacant rows have zero count and mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L143-L185)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLayout.restore

*method*

```python
def restore(count, mass, charge, elapsed)
```

Recombine source rows with untouched fitted flanks at an observation.

**Parameters**

- `count` — Current physical count in each slot.
- `mass` — Current wet kg/member for point slots.
- `charge` — Current signed elementary charge per point.
- `elapsed` — Accepted simulation duration since binding (s).

**Returns**

- Independent validated statistical population.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L187-L275)

## particula.dynamics.nucleation.statistical_source.StatisticalSourceLedger

*class* · *dataclass*

```python
class StatisticalSourceLedger
```

Admitted number, dry kg, liquid water kg and elementary charge by box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L34-L41)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLedger.charge

*attribute* · *instance attribute*

```python
charge: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L41-L41)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLedger.number

*attribute* · *instance attribute*

```python
number: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L38-L38)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLedger.species_mass

*attribute* · *instance attribute*

```python
species_mass: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L39-L39)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLedger.water_mass

*attribute* · *instance attribute*

```python
water_mass: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L40-L40)

### particula.dynamics.nucleation.statistical_source.StatisticalSourceLedger.__init__

*method*

```python
def __init__(number: np.ndarray, species_mass: np.ndarray, water_mass: np.ndarray, charge: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L0-L0)

## particula.dynamics.nucleation.statistical_source._admit_points

*function*

```python
def _admit_points(layout, number, member_mass, charge, limit)
```

Allocate exact source points on detached CPU slots in stable row order.

**Parameters**

- `layout` — Bound statistical source geometry.
- `number` — Requested physical counts, one per box.
- `member_mass` — Wet kg/member by box.
- `charge` — Elementary charge per member.
- `limit` — Maximum physical multiplicity per source row.

**Returns**

- Candidate count, mass and charge arrays; exhaustion raises atomically.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L278-L331)

## particula.dynamics.nucleation.statistical_source._get_formation_rates

*function*

```python
def _get_formation_rates(strategy, precursor, gas, environment, *, domain_only, defer_saturation, defer_precursor)
```

Check the formation-law domain and optionally evaluate its rates.

**Parameters**

- `strategy` — Native activation or kinetic formation law.
- `precursor` — Full gas column for the rate-limiting precursor.
- `gas` — Current gas inventory and molar masses.
- `environment` — Current box temperatures and saturation ratios.
- `domain_only` — Skip rate arithmetic when it will run on the device.
- `defer_saturation` — Check derived ratios only at the actual gate.
- `defer_precursor` — Defer the interval only for retained gas during CPU continuation checks.

**Returns**

- Potential rates in m⁻³ s⁻¹, or zeros for domain-only admission.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L483-L548)

## particula.dynamics.nucleation.statistical_source.emit_statistical_particles

*function*

```python
def emit_statistical_particles(particles, number, member_mass, *, charge=0, maximum_slot_weight=DEFAULT_MAXIMUM_SLOT_WEIGHT)
```

Inject external point particles without gas consumption or elapsed time.

**Parameters**

- `particles` — Statistical population modified only after all boxes succeed.
- `number` — Physical multiplicity, scalar or per box, including fractions.
- `member_mass` — Dry species and water kg/member (common or per-box vector).
- `charge` (default: `0`) — Elementary charge per member, scalar or per box.
- `maximum_slot_weight` (default: `DEFAULT_MAXIMUM_SLOT_WEIGHT`) — Maximum physical count per receiving point row.

**Returns**

- Per-box admitted number, dry material mass, water and charge ledger.
- A full parcel can still accept matching points with available weight.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L334-L366)

## particula.dynamics.nucleation.statistical_source.execute_statistical_nucleation

*function*

```python
def execute_statistical_nucleation(process, aerosol, time_step, sub_steps, context, time, *, defer_saturation=False)
```

Advance gas-limited formation and publish one atomic substep at a time.

**Parameters**

- `process` — Configured Nucleation runnable.
- `aerosol` — Native statistical particle, gas and environment state.
- `time_step` — Total duration in seconds.
- `sub_steps` — Number of equal time intervals.
- `context` — Optional CPU batch context, validated for box alignment.
- `time` — Absolute start time in seconds.
- `defer_saturation` (default: `False`) — Skip a sequence's derived gate only at zero duration.

**Returns**

- The aerosol with actual gas debit and source multiplicity committed.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L607-L701)

## particula.dynamics.nucleation.statistical_source.get_depleted_source_gas

*function*

```python
def get_depleted_source_gas(gas, removal)
```

Calculate remaining gas concentration before updating the inventory.

**Parameters**

- `gas` — Initial gas inventory (kg/m³).
- `removal` — Species concentrations consumed by admitted events (kg/m³).

**Returns**

- Finite, nonnegative candidate concentrations in full gas order.

**Raises**

- `ValueError` — A gas debit is unrepresentable to within 0.01% of the
admitted amount. Increasing the source interval can resolve a
small debit against a large gas inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L579-L604)

## particula.dynamics.nucleation.statistical_source.get_source_inputs

*function*

```python
def get_source_inputs(particles, number, member_mass, charge, maximum_slot_weight)
```

Validate and broadcast the external source without changing a parcel.

**Parameters**

- `particles` — Statistical material registry and physical boxes.
- `number` — Physical count per box, scalar or vector.
- `member_mass` — Dry species then water (kg/member), common or per box.
- `charge` — Integer elementary charge, common or per box.
- `maximum_slot_weight` — Maximum physical count per source row.

**Returns**

- Detached arrays of counts, wet member masses and int64 charges.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L65-L129)

## particula.dynamics.nucleation.statistical_source.get_source_ledger

*function*

```python
def get_source_ledger(number, mass, charge)
```

Compute extensive inventories for one admitted point source per box.

**Parameters**

- `number` — Admitted physical counts.
- `mass` — Member wet mass in kg, dry species followed by water.
- `charge` — Integer elementary charge per member.

**Returns**

- Detached extensive ledger with one entry per physical box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L44-L62)

## particula.dynamics.nucleation.statistical_source.get_statistical_nucleation_rate

*function*

```python
def get_statistical_nucleation_rate(process, aerosol, *, defer_saturation=False)
```

Read the precursor-dependent potential formation rate for every box.

**Parameters**

- `process` — Configured native Nucleation runnable.
- `aerosol` — Statistical particles, gas and physical forcing.
- `defer_saturation` (default: `False`) — Only validate inputs for a zero-duration sequence with a derived gate. No rate is needed in that case.

**Returns**

- Potential rates (m⁻³ s⁻¹), before inventory limitation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L551-L576)

## particula.dynamics.nucleation.statistical_source.validate_statistical_source

*function*

```python
def validate_statistical_source(process, particles, gas, environment, *, domain_only=False, defer_saturation=False, defer_precursor=False)
```

Check mappings, physical forcing and fixed-capacity source controls.

**Parameters**

- `process` — Configured native Nucleation runnable.
- `particles` — Statistical particles sharing the full box order.
- `gas` — Full mutable gas inventory (kg/m³).
- `environment` — Native air temperature, pressure and saturation ratios.
- `domain_only` (default: `False`) — Validate support without duplicating device rate work.
- `defer_saturation` (default: `False`) — In domain-only checks, leave the gate to the operation that reads the refreshed ratio after preceding writers.
- `defer_precursor` (default: `False`) — When retaining gas between CPU cycles, check the concentration interval at the source after earlier gas writers.

**Returns**

- Potential formation rates (m⁻³ s⁻¹) evaluated by the native strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/statistical_source.py#L369-L480)
