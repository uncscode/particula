# particula.dynamics.condensation.statistical_condensation

*module*

Bind fitted statistical shapes to native condensation solvers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L1-L1)

## particula.dynamics.condensation.statistical_condensation._ENTRY_POINTS

*attribute* · *module attribute*

```python
_ENTRY_POINTS = {'_get_node_aerosol': _get_node_aerosol, '_execute_statistical': _execute_statistical}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L747-L750)

## particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout

*class* · *dataclass*

```python
class StatisticalCondensationLayout
```

Index of the positive shape-function nodes used by the physical solver.

The gas solver receives physical counts, air volume, elementary charges
and member masses in dry material order with a final liquid-water column.
Node count depends on occupied ranks and flanks, never resolved sample size.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L74-L454)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.flank_intervals

*attribute* · *instance attribute*

```python
flank_intervals: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L88-L88)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.indices

*attribute* · *instance attribute*

```python
indices: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L85-L85)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.node_index

*attribute* · *instance attribute*

```python
node_index: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L86-L86)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.packets

*attribute* · *instance attribute*

```python
packets: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L84-L84)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.quadrature

*attribute* · *class attribute* · *instance attribute*

```python
quadrature: str = 'flank'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L89-L89)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.template

*attribute* · *instance attribute*

```python
template: StatisticalParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L83-L83)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.water_index

*attribute* · *instance attribute*

```python
water_index: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L87-L87)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.__init__

*method*

```python
def __init__(template: StatisticalParticleData, packets: tuple, indices: tuple, node_index: tuple, water_index: int, flank_intervals: int, quadrature: str = 'flank') -> None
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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L233-L287)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.from_particles

*method* · *classmethod*

```python
def from_particles(particles, *, water_index=None, flank_intervals=1, quadrature='flank')
```

Pack independent, positive-weight shape nodes in fixed box storage.

**Parameters**

- `particles` — Native statistical population (including buffer rows).
- `water_index` (default: `None`) — Solver material lane for liquid water, default last.
- `flank_intervals` (default: `1`) — Minimum integration intervals per fitted flank.
- `quadrature` (default: `'flank'`) — Node-compression mode: ``"flank"`` (rank-coarsened subgroup flanks, default), ``"rank"`` (all distinct fitted chemistry ranks), ``"subgroup"`` (one node per subgroup), or ``"row"`` (one node per ``(row, charge)`` class).

**Returns**

- Detached layout and a native weighted-node ParticleData. Idle slots
- pad unequal boxes; all physical node arrays have float64 precision.

**Raises**

- `ValueError` — An input or quadrature setting is invalid, the
requested refinement leaves too little count for a live
endpoint, or a solver node's physical count overflows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L91-L213)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L437-L454)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.restore

*method*

```python
def restore(nodes, elapsed, *, allow_retirement=True)
```

Assemble an owned statistical snapshot from the advanced nodes.

**Parameters**

- `nodes` — Updated native node fields with retirement already applied.
- `elapsed` — Physical seconds advanced since the layout was bound.
- `allow_retirement` (default: `True`) — Whether completely evaporated endpoints (zero dry and water mass with zero count) may retire. Fixed-step condensation allows retirement; adaptive ODE solvers preserve their active coordinate domain and pass False.

**Returns**

- Native statistical particles with parcel-local deformed flanks.
- Empty flanks, subgroups and rows retire when allowed. Dry-free
- water-only survivors remain active with zero dry diameter.
- Surviving row identities, roles and multiplicities retain their
- original meaning.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L289-L435)

### particula.dynamics.condensation.statistical_condensation.StatisticalCondensationLayout.to_bytes

*method*

```python
def to_bytes()
```

Serialize the immutable statistical template for prepared restart.

**Returns**

- NPZ bytes with the original source layout and continuation state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L215-L231)

## particula.dynamics.condensation.statistical_condensation._check_fixed_strategy

*function*

```python
def _check_fixed_strategy(strategy)
```

Require a native fixed-step condensation law before binding its nodes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L557-L579)

## particula.dynamics.condensation.statistical_condensation._execute_statistical

*function*

```python
def _execute_statistical(process, aerosol, time_step, sub_steps, context, time)
```

Advance a batch transactionally with the existing native CPU box loop.

Latent heat (J per box) belongs to the last substep published with
the reconstructed particles. Failed reconstruction leaves both the
runnable and strategy diagnostics at their previous values.

**Parameters**

- `process` — Configured native mass condensation runnable.
- `aerosol` — Caller-owned statistical particle, gas and environment state.
- `time_step` — Total physical duration (s).
- `sub_steps` — Number of equal CPU steps.
- `context` — Optional CPU box RNG context.
- `time` — Starting physical time (s).

**Returns**

- The original aerosol with accepted substeps committed.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L681-L744)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L52-L71)

## particula.dynamics.condensation.statistical_condensation._get_growth_origins

*function*

```python
def _get_growth_origins(template, index, groups, quadrature)
```

Map surviving integration groups back to their exchange origins.

Row quadrature sorts by row and charge and can combine several source
subgroups. Only a genuinely combined class needs a new identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L31-L49)

## particula.dynamics.condensation.statistical_condensation._get_node_aerosol

*function*

```python
def _get_node_aerosol(process, aerosol, *, quadrature='flank')
```

Construct the solver's statistical-node view with detached gas forcing.

**Parameters**

- `process` — Fixed-step solver with material order and flank resolution.
- `aerosol` — Native aggregate containing fitted statistical particles.
- `quadrature` (default: `'flank'`) — Use "rank" to retain all chemistry ranks in coupled runs.

**Returns**

- Shape layout and native aerosol for fixed-step condensation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L502-L524)

## particula.dynamics.condensation.statistical_condensation._stage_latent_heat

*function*

```python
def _stage_latent_heat(process)
```

Return a native runner and a callback to publish its latest energy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L645-L678)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L614-L642)

## particula.dynamics.condensation.statistical_condensation._validate_gas_writer

*function*

```python
def _validate_gas_writer(aerosol)
```

Require independent statistical gas storage before detaching inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L582-L584)

## particula.dynamics.condensation.statistical_condensation._validate_node_aerosol

*function*

```python
def _validate_node_aerosol(process, aerosol)
```

Validate fixed growth inputs and return the liquid water lane.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L481-L499)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L457-L478)

## particula.dynamics.condensation.statistical_condensation._validate_statistical_writer

*function*

```python
def _validate_statistical_writer(aerosol, writer)
```

Check original write ownership before detaching solver inputs.

**Parameters**

- `aerosol` — Caller-owned statistical boxes, gas and environment.
- `writer` — Destination field in the gas or environment.

**Raises**

- `ValueError` — The writer overlaps itself or other state, or is
read-only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L587-L611)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/statistical_condensation.py#L527-L554)
