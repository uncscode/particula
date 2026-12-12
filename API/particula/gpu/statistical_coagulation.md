# particula.gpu.statistical_coagulation

*module*

Resident, finite-population coagulation of weighted statistical particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L1-L1)

## particula.gpu.statistical_coagulation.DEFAULT_MAX_WORKSPACE_BYTES

*attribute* · *module attribute*

```python
DEFAULT_MAX_WORKSPACE_BYTES = 256 * 1024 ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L37-L37)

## particula.gpu.statistical_coagulation._FIELDS

*attribute* · *module attribute*

```python
_FIELDS = {'mass': np.float64, 'count': np.float64, 'charge': np.int64, 'origin': np.int32, 'subgroup': np.int32}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L38-L44)

## particula.gpu.statistical_coagulation._MAX_INT

*attribute* · *module attribute*

```python
_MAX_INT = np.iinfo(np.int32).max
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L45-L45)

## particula.gpu.statistical_coagulation.StatisticalCoagulationEventBudgetError

*class*

```python
class StatisticalCoagulationEventBudgetError(OverflowError)
```

Bases: `OverflowError`

The sampled path required more events than the configured budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L48-L49)

## particula.gpu.statistical_coagulation.WarpStatisticalCoagulation

*class*

```python
class WarpStatisticalCoagulation
```

Retain statistical shape cohorts on one Warp device between collisions.

Rates use wet member radii, integer charges, physical multiplicities and
parcel volume. Races evaluate the occupied unordered pairs exactly without
allocating a square kernel matrix. The operation commits all boxes together.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L253-L1134)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._counter

*attribute* · *instance attribute*

```python
_counter = wp.array(np.asarray([box.rng[1] for box in particles.boxes], dtype=np.uint64), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L376-L381)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._density

*attribute* · *instance attribute*

```python
_density = wp.array(np.r_[particles.density, 1000.0], device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L348-L350)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._elapsed

*attribute* · *instance attribute*

```python
_elapsed = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L382-L382)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._key

*attribute* · *instance attribute*

```python
_key = wp.array(np.asarray(stream_keys, dtype=np.uint64), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L373-L375)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._layout

*attribute* · *instance attribute*

```python
_layout = StatisticalCoagulationLayout.from_particles(particles, flank_intervals=self.flank_intervals, **self._layout_options())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L323-L327)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._live_slots

*attribute* · *instance attribute*

```python
_live_slots = int(host['count'] > 0.sum(axis=1).max())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L384-L384)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._shape

*attribute* · *instance attribute*

```python
_shape = _dimensions(particles, self.flank_intervals, self.max_pair_evaluations, self.sampler)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L312-L317)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._state

*attribute* · *instance attribute*

```python
_state = self._upload(host)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L346-L346)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._volume

*attribute* · *instance attribute*

```python
_volume = wp.array(particles.volume, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L347-L347)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = algorithm_mode
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L304-L304)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.device

*attribute* · *instance attribute*

```python
device = str(wp.get_device(device))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L322-L322)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.last_events

*attribute* · *instance attribute*

```python
last_events = np.zeros(boxes, np.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L383-L383)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.sampler

*attribute* · *instance attribute*

```python
sampler = sampler
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L303-L303)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.n_boxes

*property*

```python
n_boxes
```

Number of independently sampled physical boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L412-L414)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.workspace_bytes

*property*

```python
workspace_bytes
```

Peak planned device array bytes for ordinary thermal mechanisms.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L417-L431)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.__init__

*method*

```python
def __init__(particles, *, device, stream_keys=None, sampler='full_pairs', algorithm_mode='optimized', flank_intervals=1, max_events=DEFAULT_MAX_EVENTS, max_pair_evaluations=DEFAULT_MAX_PAIR_EVALUATIONS, max_workspace_bytes=DEFAULT_MAX_WORKSPACE_BYTES)
```

Bind CPU shape cohorts and keyed streams to one device.

**Parameters**

- `particles` — Statistical particles, with independent physical box IDs.
- `device` — Warp device, such as "cuda:0".
- `sampler` (default: `'full_pairs'`) — "full_pairs" for an exact pair CDF or "size_first" for Brownian size-bin thinning. Both sample the same event law.
- `algorithm_mode` (default: `'optimized'`) — Kernel evaluation mode: ``"optimized"`` (default, reusing parcel gas properties and exact zero-charge-product limits) or ``"reference"`` (textbook per-pair evaluation).
- `stream_keys` (default: `None`) — Optional distinct unsigned 64-bit keys by logical box. Default keys combine the saved root seed and physical box ID.
- `flank_intervals` (default: `1`) — Minimum equal-number segments per fitted flank.
- `max_events` (default: `DEFAULT_MAX_EVENTS`) — Maximum accepted packet events per parcel per step.
- `max_pair_evaluations` (default: `DEFAULT_MAX_PAIR_EVALUATIONS`) — Maximum unordered pairs per full-pair race or in-interval proposals per size-first parcel and step.
- `max_workspace_bytes` (default: `DEFAULT_MAX_WORKSPACE_BYTES`) — Limit on planned device workspace bytes, including staging for an outer candidate and its atomic event step.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L261-L384)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._envelope

*method*

```python
def _envelope()
```

Allocate cohort labels and fixed size bins for one transaction.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L676-L699)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._field

*method*

```python
def _field(value, name)
```

Bind one fp64 scalar or per-box field on the bound device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L490-L511)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._layout_options

*method*

```python
def _layout_options()
```

Bind size-first shapes against linear cohort storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L386-L390)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._prepare

*method*

```python
def _prepare(temperature, pressure, mechanism_config, turbulent_dissipation, fluid_density, settling_density)
```

Bind forcing, scratch and a native kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L513-L588)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._proposal_rates

*method*

```python
def _proposal_rates(state, context, envelope)
```

Build a Brownian envelope from occupied cohorts in linear space.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L701-L731)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._rates

*method*

```python
def _rates(state, race, forcing, mask, capture, density_override, use_optimized)
```

Evaluate the occupied pair hazards with linear workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L590-L619)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._read_checkpoint

*method* · *classmethod*

```python
def _read_checkpoint(state, max_workspace_bytes)
```

Validate the complete host ledger before device allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L1001-L1081)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._resolve_mechanism

*method*

```python
def _resolve_mechanism(mechanism_config)
```

Validate mechanism_config and enforce carrier algorithm_mode.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L433-L447)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._set_options

*method*

```python
def _set_options(flank_intervals, max_events, max_pair_evaluations, max_workspace_bytes)
```

Bind work limits to device index ranges.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L392-L409)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._stage_cohorts

*method*

```python
def _stage_cohorts(shape)
```

Copy the current ledger to device staging with optional new slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L651-L674)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._stage_owner

*method*

```python
def _stage_owner()
```

Plan linear daughter storage up to the byte cap for this step.

One accepted event adds at most one live cohort. Retrying is unnecessary
because the staged ledger reserves as many of these potential slots as
the configured byte ceiling admits before drawing any ticket.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L621-L649)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation._upload

*method*

```python
def _upload(fields)
```

Copy cohort arrays from a validated host ledger.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L470-L475)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.checkpoint_state

*method*

```python
def checkpoint_state()
```

Export detached numeric arrays for bit-exact simulation continuation.

**Returns**

- Initial native geometry and current resident ledger, including RNG
- counters, exact cohort order, duration, options and diagnostic
- counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L958-L999)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.copy

*method*

```python
def copy()
```

Create an independent device-to-device fork for outer transactions.

**Returns**

- Carrier with independent mutable cohorts, RNG counters and
- diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L477-L488)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.from_checkpoint_state

*method* · *classmethod*

```python
def from_checkpoint_state(state, *, device, max_workspace_bytes=DEFAULT_MAX_WORKSPACE_BYTES)
```

Restore exact cohort positions, charges, RNG and shape provenance.

**Parameters**

- `state` — Flat numeric checkpoint returned by checkpoint_state.
- `device` — Destination Warp execution device.
- `max_workspace_bytes` (default: `DEFAULT_MAX_WORKSPACE_BYTES`) — Restore-time limit on planned device bytes.

**Returns**

- Device carrier that resumes at the next unused box-local RNG ticket.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L1100-L1134)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.get_workspace_bytes

*method*

```python
def get_workspace_bytes(mechanism_config=None)
```

Return peak bytes including the dispersion capture table.

**Parameters**

- `mechanism_config` (default: `None`) — Optional native additive mechanism selection.

**Returns**

- Conservative device array byte bound (excluding Warp runtime and
- JIT).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L449-L468)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.proposal_rate

*method*

```python
def proposal_rate(temperature, pressure, *, mechanism_config=None, turbulent_dissipation=0.0, fluid_density=1.2, settling_density=0.0)
```

Evaluate the current candidate rate for adaptive work estimation.

**Parameters**

- `temperature` — Scalar or per-parcel temperature (K).
- `pressure` — Scalar or per-parcel pressure (Pa).
- `mechanism_config` (default: `None`) — Optional native mechanism selection.
- `turbulent_dissipation` (default: `0.0`) — Dissipation (m²/s³), scalar or per parcel.
- `fluid_density` (default: `1.2`) — Gas density (kg/m³), scalar or per parcel.
- `settling_density` (default: `0.0`) — Member, mean or fixed settling density (kg/m³).

**Returns**

- Per-parcel rates (s⁻¹). Size-first includes rejected candidates.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L733-L770)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.step

*method*

```python
def step(temperature, pressure, time_step, *, mechanism_config=None, turbulent_dissipation=0.0, fluid_density=1.2, settling_density=0.0)
```

Advance all supplied boxes atomically through a physical interval.

**Parameters**

- `temperature` — Scalar or per-parcel temperature (K).
- `pressure` — Scalar or per-parcel pressure (Pa).
- `time_step` — Nonnegative physical duration (s).
- `mechanism_config` (default: `None`) — Optional native thermal, settling and shear selection.
- `turbulent_dissipation` (default: `0.0`) — Dissipation (m²/s³), scalar or per parcel.
- `fluid_density` (default: `1.2`) — Gas density (kg/m³), scalar or per parcel.
- `settling_density` (default: `0.0`) — Zero for member densities, "mean" for the current arithmetic mean of cohort densities, or fixed density (kg/m³).

**Returns**

- This carrier. Its last_events field gives accepted events per box.

**Raises**

- `OverflowError` — A work, cohort or RNG limit was exceeded.
- `ValueError` — A rate, forcing field or physical input is invalid.
- `FloatingPointError` — A physical decrement or time increment
underflows.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L812-L930)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.to_cpu

*method*

```python
def to_cpu()
```

Download the surviving shapes and daughters.

**Returns**

- Independent CPU statistical population with current inventories, box
- clocks and RNG counters.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L932-L956)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.total_propensity

*method*

```python
def total_propensity(temperature, pressure, *, mechanism_config=None, turbulent_dissipation=0.0, fluid_density=1.2, settling_density=0.0)
```

Evaluate event intensities without advancing RNG.

**Parameters**

- `temperature` — Temperature (K), scalar or one per parcel.
- `pressure` — Pressure (Pa), scalar or one per parcel.
- `mechanism_config` (default: `None`) — Optional native thermal, settling and shear selection.
- `turbulent_dissipation` (default: `0.0`) — Dissipation rate (m²/s³), scalar or per parcel.
- `fluid_density` (default: `1.2`) — Carrier gas density (kg/m³), scalar or per parcel.
- `settling_density` (default: `0.0`) — Member-specific (zero), parcel mean ("mean") or fixed settling reference density (kg/m³).

**Returns**

- Per-parcel event rates (s⁻¹) on the host.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L772-L810)

### particula.gpu.statistical_coagulation.WarpStatisticalCoagulation.validate_checkpoint_state

*method* · *classmethod*

```python
def validate_checkpoint_state(state, *, max_workspace_bytes=DEFAULT_MAX_WORKSPACE_BYTES)
```

Validate a host checkpoint without allocating on a Warp device.

**Parameters**

- `state` — Flat numeric ledger returned by checkpoint_state.
- `max_workspace_bytes` (default: `DEFAULT_MAX_WORKSPACE_BYTES`) — Restore-time upper bound on planned device bytes.

**Returns**

- Number of independent physical boxes in the validated checkpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L1083-L1098)

## particula.gpu.statistical_coagulation._check_status

*function*

```python
def _check_status(status)
```

Translate device failure codes while the caller still owns its inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L100-L131)

## particula.gpu.statistical_coagulation._clone_cohorts

*function*

```python
def _clone_cohorts(state)
```

Clone all mutable cohort arrays directly on their owning device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L92-L97)

## particula.gpu.statistical_coagulation._dimensions

*function*

```python
def _dimensions(particles, intervals, pair_budget, sampler)
```

Preflight refined cohort widths before subdividing shapes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L63-L81)

## particula.gpu.statistical_coagulation._positive_integer

*function*

```python
def _positive_integer(name, value, maximum)
```

Validate one positive work limit before allocating or launching.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L52-L60)

## particula.gpu.statistical_coagulation._validate_checkpoint_arrays

*function*

```python
def _validate_checkpoint_arrays(state, template, owner)
```

Check ledger array dimensions, units and finiteness before device upload.

**Parameters**

- `state` — Flat numeric checkpoint fields.
- `template` — Original CPU shape used to identify surviving parents.
- `owner` — Validated controls and planned device dimensions.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L134-L179)

## particula.gpu.statistical_coagulation._validate_checkpoint_box

*function*

```python
def _validate_checkpoint_box(state, layout, box, elapsed)
```

Verify one parcel's physical inventory and shape-cohort provenance.

**Parameters**

- `state` — Flat host checkpoint arrays.
- `layout` — Original statistical shape and physical parent cohorts.
- `box` — Positional parcel index.
- `elapsed` — Accumulated duration since binding (s).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L182-L250)

## particula.gpu.statistical_coagulation._workspace_bytes

*function*

```python
def _workspace_bytes(boxes, slots, materials)
```

Bound device array bytes including an outer transaction.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_coagulation.py#L84-L89)
