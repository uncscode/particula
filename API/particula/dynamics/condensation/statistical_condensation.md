# particula.dynamics.condensation.statistical_condensation

*module*

Bind fitted statistical shapes to native condensation solvers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L1-L1)

## particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout

*class* · *dataclass*

```python
class StatisticalCondensationLayout
```

Index of the positive shape-function nodes used by the physical solver.

The gas solver receives physical counts, air volume, elementary charges
and member masses in dry material order with a final liquid-water column.
Node count depends on occupied ranks and flanks, never resolved sample size.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L70-L309)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.flank_intervals

*attribute* · *instance attribute*

```python
flank_intervals: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L84-L84)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.indices

*attribute* · *instance attribute*

```python
indices: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L81-L81)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.node_index

*attribute* · *instance attribute*

```python
node_index: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L82-L82)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.packets

*attribute* · *instance attribute*

```python
packets: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L80-L80)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.template

*attribute* · *instance attribute*

```python
template: StatisticalParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L79-L79)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.water_index

*attribute* · *instance attribute*

```python
water_index: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L83-L83)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.__init__

*method*

```python
def __init__(template: StatisticalParticleData, packets: tuple, indices: tuple, node_index: tuple, water_index: int, flank_intervals: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L0-L0)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.from_bytes

*method* · *classmethod*

```python
def from_bytes(payload, current, *, require_initial=False)
```

Restore and cross-check shape ownership against resident node state.

**Parameters**

- `payload` — Immutable template archive bytes.
- `current` — Native solver nodes saved by the checkpoint.
- `require_initial` (default: `False`) — Require exact initial masses, charges and counts in every slot. Adaptive solvers store the bound initial nodes separately from their current integration coordinates.

**Returns**

- Verified shape mapping for continued integration.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L176-L229)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.from_particles

*method* · *classmethod*

```python
def from_particles(particles, *, water_index=None, flank_intervals=1)
```

Pack independent, positive-weight shape nodes in fixed box storage.

**Parameters**

- `particles` — Native statistical population (including buffer rows).
- `water_index` (default: `None`) — Solver material lane for liquid water, default last.
- `flank_intervals` (default: `1`) — Minimum integration intervals per fitted flank.

**Returns**

- Detached layout and a native weighted-node ParticleData. Idle slots
- pad unequal boxes; all physical node arrays have float64 precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L86-L157)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.get_row_rates

*method*

```python
def get_row_rates(rates)
```

Sum node contributions to kg m⁻³ s⁻¹ by box, row and material.

**Parameters**

- `rates` — Native node rates already weighted per air volume.

**Returns**

- Occupied row contributions, zero padded through buffer capacity.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L292-L309)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.restore

*method*

```python
def restore(nodes, elapsed)
```

Assemble an owned statistical snapshot from the advanced nodes.

**Parameters**

- `nodes` — Updated native node fields with retirement already applied.
- `elapsed` — Physical seconds advanced since the layout was bound.

**Returns**

- Native statistical particles with parcel-local deformed flanks.
- Empty flanks, subgroups and rows retire. Surviving row identities,
- roles and multiplicities retain their original meaning.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L231-L290)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.to_bytes

*method*

```python
def to_bytes()
```

Serialize the immutable statistical template for prepared restart.

**Returns**

- NPZ bytes with the original source layout and continuation state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L159-L174)

## particula.dynamics.condensation.statistical_condensation._check_fixed_strategy

*function*

```python
def _check_fixed_strategy(strategy)
```

Require a native fixed-step condensation law before binding its nodes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L404-L419)

## particula.dynamics.condensation.statistical_condensation._execute_statistical

*function*

```python
def _execute_statistical(process, aerosol, time_step, sub_steps, context, time)
```

Advance a batch transactionally with the existing native CPU box loop.

**Parameters**

- `process` — Configured native mass condensation runnable.
- `aerosol` — Caller-owned statistical particle, gas and environment state.
- `time_step` — Total physical duration (s).
- `sub_steps` — Number of equal CPU steps.
- `context` — Optional CPU box RNG context.
- `time` — Starting physical time (s).

**Returns**

- The original aerosol with accepted substeps committed.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L477-L532)

## particula.dynamics.condensation.statistical_condensation._get_distinct_nodes

*function*

```python
def _get_distinct_nodes(packet)
```

Map active endpoints to distinct physical states within a subgroup.

**Parameters**

- `packet` — Material masses (kg) and multiplicities of triangle endpoints.

**Returns**

- First endpoint of each distinct state in stable encounter order, and
- the corresponding physical-node index for every positive endpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L48-L67)

## particula.dynamics.condensation.statistical_condensation._get_initial_cloud_allocation

*function*

```python
def _get_initial_cloud_allocation(packet, row_weights)
```

Calculate the cloud allocation preceding the first physical change.

**Parameters**

- `packet` — Triangle shape before condensation.
- `row_weights` — Source multiplicity for each fitted row.

**Returns**

- Cloud allocation fraction using the transport controller's wet
- diameter and represented-number definition.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L23-L45)

## particula.dynamics.condensation.statistical_condensation._get_node_aerosol

*function*

```python
def _get_node_aerosol(process, aerosol)
```

Construct the solver's statistical-node view with detached gas forcing.

**Parameters**

- `process` — Fixed-step solver with material order and flank resolution.
- `aerosol` — Native aggregate containing fitted statistical particles.

**Returns**

- Shape layout and native aerosol for fixed-step condensation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L336-L371)

## particula.dynamics.condensation.statistical_condensation._staggered_nodes_coincide

*function*

```python
def _staggered_nodes_coincide(process, layout, particles)
```

Check for newly identical solver nodes before another staggered stage.

**Parameters**

- `process` — Native condensation runnable.
- `layout` — Subgroup identities of the initially distinct nodes.
- `particles` — Current native node masses in kg per member.

**Returns**

- Whether rebinding is needed to preserve batch order and RNG draws.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L446-L474)

## particula.dynamics.condensation.statistical_condensation._validate_gas_writer

*function*

```python
def _validate_gas_writer(aerosol)
```

Check original gas write ownership before detaching solver inputs.

**Parameters**

- `aerosol` — Caller-owned statistical boxes, gas and environment.

**Raises**

- `ValueError` — The gas writer overlaps itself or other state, or is
read-only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L422-L443)

## particula.dynamics.condensation.statistical_condensation._validate_statistical_water_index

*function*

```python
def _validate_statistical_water_index(activity, water_index)
```

Check the wet material order of an activity law with a fixed water lane.

**Parameters**

- `activity` — Particle activity strategy in solver material order.
- `water_index` — Material lane containing liquid water.

**Raises**

- `ValueError` — The strategy expects water in a different lane.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L312-L333)

## particula.dynamics.condensation.statistical_condensation.get_adaptive_node_aerosol

*function*

```python
def get_adaptive_node_aerosol(aerosol, strategy, *, water_index=None, flank_intervals=1)
```

Bind the initial statistical shape to weighted native ODE coordinates.

The fixed-step and adaptive solvers use the same material order, parcel
volumes and multiplicities. Binding only constructs their common inputs.
The adaptive owner evaluates its continuous rates on those nodes and
restores the statistical shape from accepted state when observed.

**Parameters**

- `aerosol` — Native aerosol with statistical particles and gas in kg/m³.
- `strategy` — Condensation law admitted by the calling adaptive solver.
- `water_index` (default: `None`) — Liquid-water material lane, defaulting to the last lane.
- `flank_intervals` (default: `1`) — Minimum number of integration intervals per flank.

**Returns**

- The immutable shape mapping and detached aerosol with physical node
- counts and member masses in kg in solver material order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L374-L401)
