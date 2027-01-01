# particula.dynamics.coagulation.statistical_coagulation

*module*

Continuous-time coagulation of statistical-particle shape cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1-L1)

## particula.dynamics.coagulation.statistical_coagulation.DEBIT_RELATIVE_TOLERANCE

*attribute* · *module attribute*

```python
DEBIT_RELATIVE_TOLERANCE = 1e-10
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L44-L44)

## particula.dynamics.coagulation.statistical_coagulation.DEFAULT_MAX_EVENTS

*attribute* · *module attribute*

```python
DEFAULT_MAX_EVENTS = 4096
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L42-L42)

## particula.dynamics.coagulation.statistical_coagulation.DEFAULT_MAX_PAIR_EVALUATIONS

*attribute* · *module attribute*

```python
DEFAULT_MAX_PAIR_EVALUATIONS = 1048576
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L43-L43)

## particula.dynamics.coagulation.statistical_coagulation._UINT64_MAX

*attribute* · *module attribute*

```python
_UINT64_MAX = 1 << 64 - 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L45-L45)

## particula.dynamics.coagulation.statistical_coagulation.StatisticalCoagulationLayout

*class* · *dataclass*

```python
class StatisticalCoagulationLayout
```

Detached shape geometry for native and device collision samplers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L266-L546)

### particula.dynamics.coagulation.statistical_coagulation.StatisticalCoagulationLayout.packets

*attribute* · *instance attribute*

```python
packets: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L271-L271)

### particula.dynamics.coagulation.statistical_coagulation.StatisticalCoagulationLayout.template

*attribute* · *instance attribute*

```python
template: StatisticalParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L270-L270)

### particula.dynamics.coagulation.statistical_coagulation.StatisticalCoagulationLayout.__init__

*method*

```python
def __init__(template: StatisticalParticleData, packets: tuple) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L0-L0)

### particula.dynamics.coagulation.statistical_coagulation.StatisticalCoagulationLayout._restored_clock

*method*

```python
def _restored_clock(index, clock, elapsed)
```

Use the split endpoint or advance the native collision clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L340-L348)

### particula.dynamics.coagulation.statistical_coagulation.StatisticalCoagulationLayout.box_arrays

*method*

```python
def box_arrays(index)
```

Return a detached physical state for each shape cohort in one box.

**Parameters**

- `index` — Positional box index.

**Returns**

- Member masses (kg, dry species followed by water), physical
- multiplicities, signed elementary charges and subgroup indices.
- A cohort's member mass is the integral mean over its flank.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L315-L338)

### particula.dynamics.coagulation.statistical_coagulation.StatisticalCoagulationLayout.from_particles

*method* · *classmethod*

```python
def from_particles(particles, *, flank_intervals=1, pair_budget=DEFAULT_MAX_PAIR_EVALUATIONS, max_cohorts=None, max_ranks=1)
```

Bind one physical quadrature cohort per oriented mass flank.

**Parameters**

- `particles` — Native statistical population containing all live roles.
- `flank_intervals` (default: `1`) — Minimum equal-number subdivisions per fitted flank.
- `pair_budget` (default: `DEFAULT_MAX_PAIR_EVALUATIONS`) — Maximum unordered pairs admitted before refinement.
- `max_cohorts` (default: `None`) — Optional linear limit in place of the full-pair bound.
- `max_ranks` (default: `1`) — Maximum fitted chemistry ranks per subgroup. Use None to preserve all ranks during passive population loss.

**Returns**

- Independent packet geometry; each subgroup retains its joint
- composition, charge and finite represented count.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L273-L313)

### particula.dynamics.coagulation.statistical_coagulation.StatisticalCoagulationLayout.restore_box

*method*

```python
def restore_box(index, member_mass, count, charge, origin, *, elapsed)
```

Recover the surviving shapes and add positive-weight point daughters.

**Parameters**

- `index` — Positional box index.
- `member_mass` — Cohort masses (kg/member) with water last.
- `count` — Physical multiplicities after the accepted events.
- `charge` — Signed elementary charges per cohort member.
- `origin` — Original edge index, or minus one for a daughter.
- `elapsed` — Accepted elapsed seconds since binding.

**Returns**

- An owned statistical box. Parent flanks lose a proportional
- share of their count; their geometry is retained. A daughter
- occupies a distinct charge and composition subgroup. Row
- promotion changes its storage location without averaging species.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L350-L546)

## particula.dynamics.coagulation.statistical_coagulation._FullPairProposal

*class* · *dataclass*

```python
class _FullPairProposal
```

Upper-triangle event table for one fixed physical population.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1169-L1190)

### particula.dynamics.coagulation.statistical_coagulation._FullPairProposal.amount

*attribute* · *instance attribute*

```python
amount: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1175-L1175)

### particula.dynamics.coagulation.statistical_coagulation._FullPairProposal.first

*attribute* · *instance attribute*

```python
first: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1173-L1173)

### particula.dynamics.coagulation.statistical_coagulation._FullPairProposal.pair_prefix

*attribute* · *instance attribute*

```python
pair_prefix: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1176-L1176)

### particula.dynamics.coagulation.statistical_coagulation._FullPairProposal.second

*attribute* · *instance attribute*

```python
second: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1174-L1174)

### particula.dynamics.coagulation.statistical_coagulation._FullPairProposal.__init__

*method*

```python
def __init__(first: np.ndarray, second: np.ndarray, amount: np.ndarray, pair_prefix: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L0-L0)

### particula.dynamics.coagulation.statistical_coagulation._FullPairProposal.select

*method*

```python
def select(tickets)
```

Select an unordered physical pair by its cumulative event rate.

**Parameters**

- `tickets` — A single open-interval uniform pair ticket.

**Returns**

- Both cohort indices and physical daughter multiplicity.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1178-L1190)

## particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache

*class*

```python
class _IncrementalPairCache
```

Cache symmetric pairwise kernels across statistical box collisions.

Surviving cohort pairs reuse their exact kernel entries while each newly
formed daughter computes only one row/column against surviving cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L590-L876)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.charge

*attribute* · *instance attribute*

```python
charge = charge
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L621-L621)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.components

*attribute* · *instance attribute*

```python
components = components
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L614-L614)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.density

*attribute* · *instance attribute*

```python
density = density
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L615-L615)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.diffusivity

*attribute* · *instance attribute*

```python
diffusivity = diffusivity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L619-L619)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.g_sq

*attribute* · *instance attribute*

```python
g_sq = g_sq
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L622-L622)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.kernel

*attribute* · *instance attribute*

```python
kernel = kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L627-L627)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.kt

*attribute* · *instance attribute*

```python
kt = kt
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L626-L626)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.mfp

*attribute* · *instance attribute*

```python
mfp = mfp
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L625-L625)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.mu

*attribute* · *instance attribute*

```python
mu = mu
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L624-L624)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.pressure

*attribute* · *instance attribute*

```python
pressure = float(pressure)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L617-L617)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.radii

*attribute* · *instance attribute*

```python
radii = radii
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L618-L618)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.temperature

*attribute* · *instance attribute*

```python
temperature = float(temperature)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L616-L616)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.thermal_u

*attribute* · *instance attribute*

```python
thermal_u = thermal_u
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L620-L620)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.v_sq

*attribute* · *instance attribute*

```python
v_sq = v_sq
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L623-L623)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.__init__

*method*

```python
def __init__(components, density, temperature, pressure, radii, diffusivity, thermal_u, charge, g_sq, v_sq, mu, mfp, kt, kernel)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L597-L627)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.create

*method* · *classmethod*

```python
def create(components, mass, charge, density, temperature, pressure)
```

Build initial per-cohort transport and symmetric kernel matrix.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L629-L757)

### particula.dynamics.coagulation.statistical_coagulation._IncrementalPairCache.update

*method*

```python
def update(live, daughter_mass, daughter_charge)
```

Drop exhausted parents and append one daughter row/column in O(C).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L759-L876)

## particula.dynamics.coagulation.statistical_coagulation._advance_box

*function*

```python
def _advance_box(process, layout, index, duration, temperature, pressure)
```

Advance a detached physical box with ordered exponential waiting times.

**Parameters**

- `process` — Coagulation runnable with pair and event work limits.
- `layout` — Bound statistical shape and source box IDs.
- `index` — Physical box index.
- `duration` — Accepted substep interval (s).
- `temperature` — Box temperature (K).
- `pressure` — Box pressure (Pa).

**Returns**

- Updated statistical box and RNG continuation after a complete substep.
- A budget failure leaves the source population untouched.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1260-L1385)

## particula.dynamics.coagulation.statistical_coagulation._build_proposal

*function*

```python
def _build_proposal(process, state, density, temperature, pressure, volume, *, pair_cache=None, algorithm_mode='optimized')
```

Choose the exact full table or the Brownian size envelope for a race.

**Parameters**

- `process` — Native coagulation process and controls.
- `state` — Member masses, physical counts, charges and subgroup IDs.
- `density` — Wet material densities (kg/m³).
- `temperature` — Box air temperature (K).
- `pressure` — Box air pressure (Pa).
- `volume` — Physical box volume (m³).
- `pair_cache` (default: `None`) — Optional incremental pairwise kernel cache for optimized full-pair execution.
- `algorithm_mode` (default: `'optimized'`) — Implementation mode: ``"optimized"`` or ``"reference"``.

**Returns**

- A fixed-state proposal carrying cumulative rates in inverse seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1193-L1257)

## particula.dynamics.coagulation.statistical_coagulation._check_shape_arithmetic

*function*

```python
def _check_shape_arithmetic()
```

Reject unrepresentable counts or inventories before publishing a box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L256-L263)

## particula.dynamics.coagulation.statistical_coagulation._cohort_scale_limits

*function*

```python
def _cohort_scale_limits(masses, counts, density)
```

Bound row weights for cohort counts, materials and dry moments.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L135-L154)

## particula.dynamics.coagulation.statistical_coagulation._collide_cohorts

*function*

```python
def _collide_cohorts(mass, count, charge, subgroup, origin, left, right, transferred, size_first)
```

Replace selected parent measures with a conservative point daughter.

**Parameters**

- `mass` — Wet component masses (kg/member).
- `count` — Physical multiplicity per cohort.
- `charge` — Elementary charges per member.
- `subgroup` — Finite-population labels.
- `origin` — Source shape edge or minus one for an existing daughter.
- `left` — Index of the first parent.
- `right` — Index of the second parent (can equal left).
- `transferred` — Physical count of new daughters.
- `size_first` — Whether to guard the linear cohort workspace.

**Returns**

- Updated wet masses, counts, charges, subgroup labels and origins in
- stable order, with the new daughter appended after surviving parents.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1136-L1166)

## particula.dynamics.coagulation.statistical_coagulation._collide_cohorts_with_delta

*function*

```python
def _collide_cohorts_with_delta(mass, count, charge, subgroup, origin, left, right, transferred, size_first, *, balances=None)
```

Replace selected parent measures with a conservative point daughter.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1080-L1133)

## particula.dynamics.coagulation.statistical_coagulation._daughter_rows

*function*

```python
def _daughter_rows(box, old_rows, daughter_mass, capacity, buffer, wet_mean)
```

Place daughter subgroups in buffer rows and promote overflow.

**Parameters**

- `box` — Source box with row IDs, roles and source weights.
- `old_rows` — Occupied original row indices in increasing order.
- `daughter_mass` — Wet mass per daughter (kg) in stable cohort order.
- `capacity` — Core row capacity.
- `buffer` — Auxiliary row capacity.
- `wet_mean` — Mean wet mass per member for each surviving original row (kg).

**Returns**

- Destination row of each daughter, and the IDs, roles and source
- weights of all output rows. Overflow subgroups retain their mass and
- charge within the closest available core row in log wet mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L203-L253)

## particula.dynamics.coagulation.statistical_coagulation._debit_parents

*function*

```python
def _debit_parents(count, subgroup, origin, left, right, transferred, next_group, balances)
```

Carry inexact cohort balances across events in one detached box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1028-L1077)

## particula.dynamics.coagulation.statistical_coagulation._get_full_pair_kernel

*function*

```python
def _get_full_pair_kernel(strategy, state, density, temperature, pressure, pair_budget, *, algorithm_mode='optimized')
```

Evaluate the unordered kernel with finite-subgroup and diagonal factors.

**Parameters**

- `strategy` — Native particle-resolved coagulation kernel strategy.
- `state` — Wet member masses (kg), counts, integer charges and strata.
- `density` — Wet material densities (kg/m³).
- `temperature` — Air temperature (K).
- `pressure` — Air pressure (Pa).
- `pair_budget` — Maximum unordered pairs that can be evaluated per race.
- `algorithm_mode` (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default) or ``"reference"``.

**Returns**

- Upper-triangle pair indices and corrected kernels (m³/s). For a
- subgroup of count N the distinct-pair factor is max(1 − 1/N, 0).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L910-L963)

## particula.dynamics.coagulation.statistical_coagulation._get_pair_race

*function*

```python
def _get_pair_race(strategy, state, density, temperature, pressure, volume, pair_budget, *, algorithm_mode='optimized', max_batch_size=1)
```

Return unordered pair indices, packet sizes and event frequencies (s⁻¹).

The material kernel includes the finite-member and diagonal corrections.
Each jump groups up to max_batch_size binary collisions. The event
intensity includes the inverse of the packet size to preserve the
physical number loss when a parent carries fractional multiplicity.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L990-L1025)

## particula.dynamics.coagulation.statistical_coagulation._get_pair_race_from_kernel

*function*

```python
def _get_pair_race_from_kernel(first, second, pair_kernel, count, volume, *, max_batch_size=1)
```

Compute packet sizes and event frequencies from pair kernels.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L966-L987)

## particula.dynamics.coagulation.statistical_coagulation._get_size_first_cohort_limit

*function*

```python
def _get_size_first_cohort_limit(dry_species)
```

Bound refinement by linear scratch storage before creating new flanks.

**Parameters**

- `dry_species` — Number of dry material columns per cohort.

**Returns**

- Cohort limit based on a 256 MiB per-box allowance for geometry and
- transient arrays (12 wet component vectors and 32 scalars per cohort).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1450-L1460)

## particula.dynamics.coagulation.statistical_coagulation._pair_kernel_from_matrix

*function*

```python
def _pair_kernel_from_matrix(kernel, count, subgroup, pair_budget)
```

Extract upper-triangle finite-subgroup-corrected rates from a matrix.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L879-L907)

## particula.dynamics.coagulation.statistical_coagulation._pairwise_components

*function*

```python
def _pairwise_components(strategy)
```

Return pairwise kernel descriptors eligible for incremental caching.

Only un-patched built-in Brownian, charged, and additive combinations
thereof depend strictly on the two colliding cohorts' masses, radii, and
charges without parcel-average density coupling.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L549-L587)

## particula.dynamics.coagulation.statistical_coagulation._parent_wet_means

*function*

```python
def _parent_wet_means(rows, count, wet_mass)
```

Return count-weighted kg per member for occupied parent rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L108-L132)

## particula.dynamics.coagulation.statistical_coagulation._scale_receiving_rows

*function*

```python
def _scale_receiving_rows(weights, rows, daughter_rows, count, wet_mass, limits, diameter)
```

Adjust source weights in place before storing daughter counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L157-L200)

## particula.dynamics.coagulation.statistical_coagulation._validate_inputs

*function*

```python
def _validate_inputs(process, aerosol)
```

Check the statistical kernel, physical forcing and numerical work limits.

**Parameters**

- `process` — Configured native coagulation runnable.
- `aerosol` — Statistical aerosol supplying all box volumes and environments.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1388-L1447)

## particula.dynamics.coagulation.statistical_coagulation.execute_statistical_coagulation

*function*

```python
def execute_statistical_coagulation(process, aerosol, time_step, sub_steps, context, time)
```

Advance all statistical boxes atomically per completed CPU substep.

**Parameters**

- `process` — Configured coagulation runnable.
- `aerosol` — Native aerosol. Every box commits together.
- `time_step` — Full interval in seconds.
- `sub_steps` — Equal subdivisions of the full interval.
- `context` — Optional CPU batch context. Stable box IDs and checkpointed box RNG state own the coagulation tickets.
- `time` — Initial physical time in seconds.

**Returns**

- The original aerosol with updated statistical box state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1463-L1518)

## particula.dynamics.coagulation.statistical_coagulation.get_max_statistical_cohorts

*function*

```python
def get_max_statistical_cohorts(pair_budget)
```

Return the largest cohort count whose unordered pairs fit the budget.

**Parameters**

- `pair_budget` — Maximum inclusive upper-triangle entries (with diagonal).

**Returns**

- Largest integer S satisfying S(S + 1)/2 ≤ pair_budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L66-L75)

## particula.dynamics.coagulation.statistical_coagulation.get_statistical_coagulation_rate

*function*

```python
def get_statistical_coagulation_rate(process, aerosol)
```

Return expected net physical number change (m⁻³ s⁻¹), one value per box.

**Parameters**

- `process` — Configured coagulation runnable.
- `aerosol` — Native statistical aerosol. Rate evaluation draws no tickets and leaves its continuation and storage unmodified.

**Returns**

- Negative physical collision frequency per unit air volume for each box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L1521-L1579)

## particula.dynamics.coagulation.statistical_coagulation.get_statistical_ticket

*function*

```python
def get_statistical_ticket(key, counter)
```

Return a reproducible open-unit-interval ticket from a box RNG stream.

**Parameters**

- `key` — Unsigned 64-bit key derived from the root seed and box ID.
- `counter` — Number of previously consumed random tickets.

**Returns**

- Uniform midpoint of a 52-bit interval, using SplitMix64 arithmetic.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L48-L63)

## particula.dynamics.coagulation.statistical_coagulation.validate_statistical_cohorts

*function*

```python
def validate_statistical_cohorts(shape, intervals, pair_budget, *, max_cohorts=None)
```

Check the number of requested shape cohorts before refining any flanks.

**Parameters**

- `shape` — Decoded mass packet prior to subdivision.
- `intervals` — Requested minimum subdivisions per original flank.
- `pair_budget` — Maximum active unordered pairs in a full pair race.
- `max_cohorts` (default: `None`) — Optional linear workspace limit for size-first sampling.

**Raises**

- `OverflowError` — If the physical workspace would exceed the budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_coagulation.py#L78-L105)
