# particula.gpu.kernels.exhaustion

*module*

Provide fixed-capacity direct Warp exhaustion helpers.

This concrete-module-only boundary consumes already-resolved per-box release
counts. It has no policy resolution, CPU fallback, host particle transfer,
resizing, or runnable wrapper. Callers own every particle-scale planning and
diagnostic buffer. Read-only preflight precedes planning; planning can replace
documented buffer contents, and one commit launches only after every box passes
its diagnostics.

The planner uses a deterministic bitonic sorting network and a linear
equal-weight interval sweep. Sorting costs ``O(B * N * log2(N)**2)``
compare-exchanges; all other planning and commit work costs ``O(B * N * S)``.
The caller supplies its entire particle-scale scratch footprint through
:class:`ResamplingBuffers`.

The concrete-only volume scaling representative-volume helper validates all
caller-owned
State before writing its diagnostic or scaling selected rows. It writes the
resolved requested factor for selected rows and ``1.0`` otherwise. It has no
package export, policy, transfer, resizing, or runnable integration; callers
own device placement and explicitly synchronize before observing results.

Direct and prepared entry points require explicit particle-resolved metadata.
Untagged, discrete, and continuous-PDF populations reject before payload access.
Prepared records pin native validation and workspace allocation in setup.
Enqueue dispatches retained device work only, without repeated host
metadata validation, readback, allocation, transfer, synchronization, lookup,
rebinding, or recovery. Its established device-side dynamic validation runs
against retained references. Rejection is pre-writer; rollback is not promised
after a writer launches.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1-L1)

## particula.gpu.kernels.exhaustion.PLANNING_DIVERSITY_FAILURE

*attribute* · *module attribute*

```python
PLANNING_DIVERSITY_FAILURE = 5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L65-L65)

## particula.gpu.kernels.exhaustion.PLANNING_EXACT_INVENTORY_FAILURE

*attribute* · *module attribute*

```python
PLANNING_EXACT_INVENTORY_FAILURE = 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L61-L61)

## particula.gpu.kernels.exhaustion.PLANNING_MEAN_RADIUS_FAILURE

*attribute* · *module attribute*

```python
PLANNING_MEAN_RADIUS_FAILURE = 3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L63-L63)

## particula.gpu.kernels.exhaustion.PLANNING_NONFINITE_FAILURE

*attribute* · *module attribute*

```python
PLANNING_NONFINITE_FAILURE = 6
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L66-L66)

## particula.gpu.kernels.exhaustion.PLANNING_RADIUS_CUBED_FAILURE

*attribute* · *module attribute*

```python
PLANNING_RADIUS_CUBED_FAILURE = 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L62-L62)

## particula.gpu.kernels.exhaustion.PLANNING_SUCCESS

*attribute* · *module attribute*

```python
PLANNING_SUCCESS = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L60-L60)

## particula.gpu.kernels.exhaustion.PLANNING_SURFACE_FAILURE

*attribute* · *module attribute*

```python
PLANNING_SURFACE_FAILURE = 4
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L64-L64)

## particula.gpu.kernels.exhaustion._CHARGE_ATOL

*attribute* · *module attribute*

```python
_CHARGE_ATOL = wp.constant(wp.float64(1e-30))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L71-L71)

## particula.gpu.kernels.exhaustion._CHARGE_ROUNDOFF

*attribute* · *module attribute*

```python
_CHARGE_ROUNDOFF = wp.constant(wp.float64(4 * np.finfo(float).eps))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L72-L72)

## particula.gpu.kernels.exhaustion._CHARGE_RTOL

*attribute* · *module attribute*

```python
_CHARGE_RTOL = wp.constant(wp.float64(1e-12))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L70-L70)

## particula.gpu.kernels.exhaustion._HALF_MAX

*attribute* · *module attribute*

```python
_HALF_MAX = wp.constant(wp.float64(np.finfo(float).max / 2))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L73-L73)

## particula.gpu.kernels.exhaustion._PI

*attribute* · *module attribute*

```python
_PI = wp.constant(wp.float64(np.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L68-L68)

## particula.gpu.kernels.exhaustion.ResamplingBuffers

*class* · *dataclass*

```python
class ResamplingBuffers
```

Hold caller-owned fixed-shape Warp storage for resampling.

The record is concrete-module-only and does not bind a reusable CPU plan
to particle state. Every field must be a distinct, same-device Warp array
with the shape implied by particle boxes ``B``, capacity ``N``, and species
count ``S``. Successful nonzero-demand planning initializes every output
and scratch lane deterministically; zero-demand buffer lanes are unchanged.

**Attributes**

- `retained_counts` (`Any`) — ``int32`` array shaped ``(B,)`` of planned retained active slots.
- `released_counts` (`Any`) — ``int32`` array shaped ``(B,)`` of planned releases.
- `retained_indices` (`Any`) — ``int32`` array shaped ``(B, N)`` of retained original slot indices, with unused lanes set to ``-1``.
- `released_indices` (`Any`) — ``int32`` array shaped ``(B, N)`` of released original slot indices, with unused lanes set to ``-1``.
- `sorted_indices` (`Any`) — ``int32`` array shaped ``(B, N)`` used for the sorted source sequence, with unused lanes set to ``-1``.
- `replacement_masses` (`Any`) — ``float64`` array shaped ``(B, N, S)`` containing planned per-particle species masses; unused rows are zero.
- `replacement_concentration` (`Any`) — ``float64`` array shaped ``(B, N)`` of planned concentrations; unused lanes are zero.
- `replacement_charge` (`Any`) — ``float64`` array shaped ``(B, N)`` of planned charges; unused lanes are zero.
- `source_radii` (`Any`) — ``float64`` array shaped ``(B, N)`` for planning radii.
- `radius_cubed_relative_error` (`Any`) — ``float64`` array shaped ``(B,)`` of radius-cubed diagnostic errors.
- `mean_radius_relative_error` (`Any`) — ``float64`` array shaped ``(B,)`` of mean-radius diagnostic errors.
- `surface_relative_error` (`Any`) — ``float64`` array shaped ``(B,)`` of surface area diagnostic errors.
- `diversity_absolute_error` (`Any`) — ``float64`` array shaped ``(B,)`` of Riemer-diversity diagnostic errors.
- `planning_status` (`Any`) — ``int32`` array shaped ``(B,)`` with ``0`` for success, ``1`` for inventory failure, ``2`` through ``5`` for radius-cubed, mean-radius, surface, and diversity failures, and ``6`` for non-finite planning results.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L76-L130)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.diversity_absolute_error

*attribute* · *instance attribute*

```python
diversity_absolute_error: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L129-L129)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.mean_radius_relative_error

*attribute* · *instance attribute*

```python
mean_radius_relative_error: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L127-L127)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.planning_status

*attribute* · *instance attribute*

```python
planning_status: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L130-L130)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.radius_cubed_relative_error

*attribute* · *instance attribute*

```python
radius_cubed_relative_error: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L126-L126)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.released_counts

*attribute* · *instance attribute*

```python
released_counts: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L118-L118)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.released_indices

*attribute* · *instance attribute*

```python
released_indices: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L120-L120)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.replacement_charge

*attribute* · *instance attribute*

```python
replacement_charge: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L124-L124)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.replacement_concentration

*attribute* · *instance attribute*

```python
replacement_concentration: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L123-L123)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.replacement_masses

*attribute* · *instance attribute*

```python
replacement_masses: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L122-L122)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.retained_counts

*attribute* · *instance attribute*

```python
retained_counts: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L117-L117)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.retained_indices

*attribute* · *instance attribute*

```python
retained_indices: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L119-L119)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.sorted_indices

*attribute* · *instance attribute*

```python
sorted_indices: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L121-L121)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.source_radii

*attribute* · *instance attribute*

```python
source_radii: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L125-L125)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.surface_relative_error

*attribute* · *instance attribute*

```python
surface_relative_error: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L128-L128)

### particula.gpu.kernels.exhaustion.ResamplingBuffers.__init__

*method*

```python
def __init__(retained_counts: Any, released_counts: Any, retained_indices: Any, released_indices: Any, sorted_indices: Any, replacement_masses: Any, replacement_concentration: Any, replacement_charge: Any, source_radii: Any, radius_cubed_relative_error: Any, mean_radius_relative_error: Any, surface_relative_error: Any, diversity_absolute_error: Any, planning_status: Any) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L0-L0)

## particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall

*class* · *dataclass*

```python
class _PreparedRepresentativeVolumeScalingCall
```

Pin one allocation-complete representative-scaling sequence.

Setup freezes metadata, arrays, controls, and workspace allocation by
identity. Enqueue uses these retained references for device-side validation,
selection, and scaling only; it performs no host readback, allocation,
transfer, synchronization, lookup, rebinding, or recovery. This private
record is concrete-module-only. Rejection before scaling is pre-writer;
rollback is not promised after a scaling writer launches.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1396-L1424)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.charge

*attribute* · *instance attribute*

```python
charge: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1411-L1411)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.concentration

*attribute* · *instance attribute*

```python
concentration: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1410-L1410)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.density

*attribute* · *instance attribute*

```python
density: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1412-L1412)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.device

*attribute* · *instance attribute*

```python
device: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1421-L1421)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.dimensions

*attribute* · *instance attribute*

```python
dimensions: tuple[int, int, int]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1420-L1420)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.masses

*attribute* · *instance attribute*

```python
masses: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1409-L1409)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.minimum_scale

*attribute* · *instance attribute*

```python
minimum_scale: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1417-L1417)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.minimum_volume

*attribute* · *instance attribute*

```python
minimum_volume: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1418-L1418)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.provisional_source_demand

*attribute* · *instance attribute*

```python
provisional_source_demand: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1414-L1414)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.requested_scale

*attribute* · *instance attribute*

```python
requested_scale: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1416-L1416)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.resolved_scale

*attribute* · *instance attribute*

```python
resolved_scale: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1419-L1419)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.result

*attribute* · *instance attribute*

```python
result: tuple[Any, Any, Any]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1408-L1408)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.scaling_required

*attribute* · *instance attribute*

```python
scaling_required: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1415-L1415)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.selected

*attribute* · *instance attribute*

```python
selected: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1423-L1423)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.status

*attribute* · *instance attribute*

```python
status: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1422-L1422)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.upstream_invalid

*attribute* · *instance attribute*

```python
upstream_invalid: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1424-L1424)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.volume

*attribute* · *instance attribute*

```python
volume: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1413-L1413)

### particula.gpu.kernels.exhaustion._PreparedRepresentativeVolumeScalingCall.__init__

*method*

```python
def __init__(result: tuple[Any, Any, Any], masses: Any, concentration: Any, charge: Any, density: Any, volume: Any, provisional_source_demand: Any, scaling_required: Any, requested_scale: Any, minimum_scale: Any, minimum_volume: Any, resolved_scale: Any, dimensions: tuple[int, int, int], device: Any, status: Any, selected: Any, upstream_invalid: Any) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L0-L0)

## particula.gpu.kernels.exhaustion._PreparedResamplingCall

*class* · *dataclass*

```python
class _PreparedResamplingCall
```

Pin one allocation-complete resampling launch sequence.

Setup freezes metadata, arrays, controls, and workspace allocation by
identity. Enqueue uses these retained references for device-side validation,
planning, and commit only; it performs no host readback, allocation,
transfer, synchronization, lookup, rebinding, or recovery. This private
record is concrete-module-only. Rejection before commit is pre-writer;
rollback is not promised after a commit writer launches.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1365-L1393)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.bounds

*attribute* · *instance attribute*

```python
bounds: tuple[float, float, float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1385-L1385)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.buffer_arrays

*attribute* · *instance attribute*

```python
buffer_arrays: tuple[Any, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1384-L1384)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.charge

*attribute* · *instance attribute*

```python
charge: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1380-L1380)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.concentration

*attribute* · *instance attribute*

```python
concentration: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1379-L1379)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.density

*attribute* · *instance attribute*

```python
density: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1381-L1381)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.device

*attribute* · *instance attribute*

```python
device: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1387-L1387)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.dimensions

*attribute* · *instance attribute*

```python
dimensions: tuple[int, int, int]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1386-L1386)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.field_commits

*attribute* · *class attribute* · *instance attribute*

```python
field_commits: tuple[tuple[Any, tuple[int, ...], tuple[Any, ...]], ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1393-L1393)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.field_plans

*attribute* · *class attribute* · *instance attribute*

```python
field_plans: tuple[tuple[Any, tuple[int, ...], tuple[Any, ...]], ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1392-L1392)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.invalid

*attribute* · *instance attribute*

```python
invalid: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1388-L1388)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.masses

*attribute* · *instance attribute*

```python
masses: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1378-L1378)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.planning_failed

*attribute* · *instance attribute*

```python
planning_failed: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1389-L1389)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.required_release_counts

*attribute* · *instance attribute*

```python
required_release_counts: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1383-L1383)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.result

*attribute* · *instance attribute*

```python
result: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1377-L1377)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.transport

*attribute* · *class attribute* · *instance attribute*

```python
transport: tuple[Any, ...] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1391-L1391)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.upstream_invalid

*attribute* · *instance attribute*

```python
upstream_invalid: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1390-L1390)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.volume

*attribute* · *instance attribute*

```python
volume: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1382-L1382)

### particula.gpu.kernels.exhaustion._PreparedResamplingCall.__init__

*method*

```python
def __init__(result: Any, masses: Any, concentration: Any, charge: Any, density: Any, volume: Any, required_release_counts: Any, buffer_arrays: tuple[Any, ...], bounds: tuple[float, float, float, float], dimensions: tuple[int, int, int], device: Any, invalid: Any, planning_failed: Any, upstream_invalid: Any, transport: tuple[Any, ...] | None = None, field_plans: tuple[tuple[Any, tuple[int, ...], tuple[Any, ...]], ...] = (), field_commits: tuple[tuple[Any, tuple[int, ...], tuple[Any, ...]], ...] = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L0-L0)

## particula.gpu.kernels.exhaustion._accumulate_charge

*function*

```python
def _accumulate_charge(total: wp.float64, low: wp.float64, residual: wp.float64, uncertainty: wp.float64, count: wp.float64, charge: wp.float64)
```

Accumulate the signed charge, retaining unresolved rounding errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L499-L519)

## particula.gpu.kernels.exhaustion._accumulate_inventory

*function*

```python
def _accumulate_inventory(total: wp.float64, correction: wp.float64, term: wp.float64)
```

Use Neumaier summation for long source and replacement ledgers.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L387-L397)

## particula.gpu.kernels.exhaustion._accumulate_local_charge

*function*

```python
def _accumulate_local_charge(total: wp.float64, low: wp.float64, residual: wp.float64, count: wp.float64, charge: wp.float64)
```

Return three signed parts and a remainder, all in scaled units.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L467-L496)

## particula.gpu.kernels.exhaustion._aggregate_planning_status

*function*

```python
def _aggregate_planning_status(counts: wp.array(dtype=wp.int32), status: wp.array(dtype=wp.int32), result: wp.array(dtype=wp.int32), invalid: wp.array(dtype=wp.int32), upstream_invalid: wp.array(dtype=wp.int32)) -> None
```

Record whether any nonzero-demand box failed planning.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1079-L1095)

## particula.gpu.kernels.exhaustion._apply_representative_volume_scaling

*function*

```python
def _apply_representative_volume_scaling(concentration: wp.array2d(dtype=wp.float64), volume: wp.array(dtype=wp.float64), demand: wp.array(dtype=wp.float64), selected: wp.array(dtype=wp.int32), requested_scale: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32), upstream_invalid: wp.array(dtype=wp.int32)) -> None
```

Scale only selected volume, concentration, and demand storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1219-L1236)

## particula.gpu.kernels.exhaustion._charge_mean

*function*

```python
def _charge_mean(total: wp.float64, low: wp.float64, tail: wp.float64, scale: wp.float64, unscaled: wp.float64, count: wp.float64)
```

Round the local charge numerator without overflowing either fold.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L434-L464)

## particula.gpu.kernels.exhaustion._commit_resampling

*function*

```python
def _commit_resampling(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), charge: wp.array2d(dtype=wp.float64), counts: wp.array(dtype=wp.int32), retained_counts: wp.array(dtype=wp.int32), retained_indices: wp.array2d(dtype=wp.int32), released_indices: wp.array2d(dtype=wp.int32), replacement_masses: wp.array3d(dtype=wp.float64), replacement_concentration: wp.array2d(dtype=wp.float64), replacement_charge: wp.array2d(dtype=wp.float64), invalid: wp.array(dtype=wp.int32), planning_failed: wp.array(dtype=wp.int32), upstream_invalid: wp.array(dtype=wp.int32)) -> None
```

Commit all successful box plans in one fixed-shape launch.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1036-L1076)

## particula.gpu.kernels.exhaustion._enqueue_prepared_representative_volume_scaling_call

*function*

```python
def _enqueue_prepared_representative_volume_scaling_call(prepared: _PreparedRepresentativeVolumeScalingCall) -> tuple[Any, Any, Any]
```

Enqueue one fixed scaling sequence using only pinned arrays.

This phase performs no allocation, host readback, synchronization, or
container lookup. Rollback is not promised after a writer launch.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1887-L1937)

## particula.gpu.kernels.exhaustion._enqueue_prepared_resampling_call

*function*

```python
def _enqueue_prepared_resampling_call(prepared: _PreparedResamplingCall) -> Any
```

Enqueue one fixed resampling sequence using only pinned arrays.

This phase performs no allocation, host readback, synchronization, or
container lookup. A writer launch has the primitive's no-rollback boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1631-L1698)

## particula.gpu.kernels.exhaustion._enqueue_resampling_validation

*function*

```python
def _enqueue_resampling_validation(prepared: _PreparedResamplingCall) -> None
```

Reset and enqueue the complete read-only resampling validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1445-L1511)

## particula.gpu.kernels.exhaustion._enqueue_scaling_validation

*function*

```python
def _enqueue_scaling_validation(prepared: _PreparedRepresentativeVolumeScalingCall) -> None
```

Reset and enqueue complete read-only representative validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1834-L1884)

## particula.gpu.kernels.exhaustion._field

*function*

```python
def _field(container: Any, name: str) -> Any
```

Return a required particle field with a stable validation error.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1267-L1272)

## particula.gpu.kernels.exhaustion._finish_charge

*function*

```python
def _finish_charge(total: wp.float64, low: wp.float64, residual: wp.float64, uncertainty: wp.float64)
```

Fold signed parts together before testing for a zero net.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L522-L533)

## particula.gpu.kernels.exhaustion._fold_sum

*function*

```python
def _fold_sum(total: wp.float64, low: wp.float64, tail: wp.float64)
```

Combine overlapping parts while retaining both signed residuals.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L413-L424)

## particula.gpu.kernels.exhaustion._lane_read

*function*

```python
def _lane_read(primary: wp.array2d(dtype=wp.int32), secondary: wp.array2d(dtype=wp.int32), box: Any, lane: Any, primary_size: Any) -> int
```

Read one logical sort lane from the combined index workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L277-L288)

## particula.gpu.kernels.exhaustion._lane_write

*function*

```python
def _lane_write(primary: wp.array2d(dtype=wp.int32), secondary: wp.array2d(dtype=wp.int32), box: Any, lane: Any, primary_size: Any, value: Any) -> None
```

Write one logical sort lane into the combined index workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L291-L304)

## particula.gpu.kernels.exhaustion._less_source

*function*

```python
def _less_source(masses: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.float64), source_radii: wp.array2d(dtype=wp.float64), box: Any, left: Any, right: Any, species_count: Any) -> bool
```

Compare the CPU resampling key, including original index tie breaking.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L150-L181)

## particula.gpu.kernels.exhaustion._observe_prepared_representative_volume_scaling_call

*function*

```python
def _observe_prepared_representative_volume_scaling_call(prepared: _PreparedRepresentativeVolumeScalingCall) -> tuple[Any, Any, Any]
```

Observe scaling status and return the original caller identities.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1940-L1948)

## particula.gpu.kernels.exhaustion._observe_prepared_resampling_call

*function*

```python
def _observe_prepared_resampling_call(prepared: _PreparedResamplingCall) -> Any
```

Observe resampling status and return the original particle carrier.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1701-L1711)

## particula.gpu.kernels.exhaustion._plan_resampling

*function*

```python
def _plan_resampling(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), charge: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), counts: wp.array(dtype=wp.int32), retained_counts: wp.array(dtype=wp.int32), released_counts: wp.array(dtype=wp.int32), retained_indices: wp.array2d(dtype=wp.int32), released_indices: wp.array2d(dtype=wp.int32), sorted_indices: wp.array2d(dtype=wp.int32), replacement_masses: wp.array3d(dtype=wp.float64), replacement_concentration: wp.array2d(dtype=wp.float64), replacement_charge: wp.array2d(dtype=wp.float64), source_radii: wp.array2d(dtype=wp.float64), radius_error: wp.array(dtype=wp.float64), mean_error: wp.array(dtype=wp.float64), surface_error: wp.array(dtype=wp.float64), diversity_error: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32), invalid: wp.array(dtype=wp.int32), upstream_invalid: wp.array(dtype=wp.int32), radius_bound: wp.float64, mean_bound: wp.float64, surface_bound: wp.float64, diversity_bound: wp.float64, transport_counts: wp.array(dtype=wp.int32), transport_targets: wp.array2d(dtype=wp.int32), transport_donors: wp.array2d(dtype=wp.int32), transport_overlaps: wp.array2d(dtype=wp.float64)) -> None
```

Plan one box sequentially; output rows remain caller-owned storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L536-L1029)

## particula.gpu.kernels.exhaustion._prepare_representative_volume_scaling_step_gpu

*function*

```python
def _prepare_representative_volume_scaling_step_gpu(particles: Any, provisional_source_demand: Any, scaling_required: Any, requested_scale: Any, minimum_scale: Any, minimum_volume: Any, resolved_scale: Any, *, _upstream_invalid: Any | None = None) -> _PreparedRepresentativeVolumeScalingCall
```

Validate metadata, allocate, and pin one private scaling invocation.

This private setup phase validates fixed schemas but leaves mutable payload
validation to enqueue and bounded status observation to the observer.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1740-L1831)

## particula.gpu.kernels.exhaustion._prepare_resampling_step_gpu

*function*

```python
def _prepare_resampling_step_gpu(particles: Any, required_release_counts: Any, buffers: ResamplingBuffers, *, radius_cubed_relative_error: float = 1.0, mean_radius_relative_error: float = 1.0, surface_relative_error: float = 1.0, diversity_absolute_error: float = 1.0, _upstream_invalid: Any | None = None) -> _PreparedResamplingCall
```

Validate metadata, allocate, and pin one private resampling invocation.

This private setup phase validates fixed schemas and controls but does not
inspect mutable payload values. Enqueue owns device validation and all
writes; observation is the sole status readback.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1514-L1628)

## particula.gpu.kernels.exhaustion._radius

*function*

```python
def _radius(masses: wp.array3d(dtype=wp.float64), density: wp.array(dtype=wp.float64), box: Any, particle: Any, species_count: Any) -> wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L133-L147)

## particula.gpu.kernels.exhaustion._ranges_overlap

*function*

```python
def _ranges_overlap(left: Any, right: Any) -> bool
```

Return whether two caller allocations have overlapping byte ranges.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1312-L1323)

## particula.gpu.kernels.exhaustion._require_contiguous_array

*function*

```python
def _require_contiguous_array(value: Any, name: str) -> None
```

Reject strided Warp views before pointer-range ownership checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1297-L1309)

## particula.gpu.kernels.exhaustion._require_exact_bound

*function*

```python
def _require_exact_bound(name: str, value: Any) -> float
```

Return a finite nonnegative exact Python-float diagnostic bound.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1258-L1264)

## particula.gpu.kernels.exhaustion._reset_prepared_scaling_status

*function*

```python
def _reset_prepared_scaling_status(status: wp.array(dtype=wp.int32)) -> None
```

Reset the invalid and selected scaling status lanes on device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1249-L1255)

## particula.gpu.kernels.exhaustion._reset_prepared_status

*function*

```python
def _reset_prepared_status(first: wp.array(dtype=wp.int32), second: wp.array(dtype=wp.int32)) -> None
```

Reset two preparation-owned scalar status arrays on device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1239-L1246)

## particula.gpu.kernels.exhaustion._resolve_midpoint

*function*

```python
def _resolve_midpoint(total: wp.float64, low: wp.float64, tail: wp.float64)
```

Break a rounded tie using only the sign of the remaining tail.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L400-L410)

## particula.gpu.kernels.exhaustion._resolve_representative_volume_selection

*function*

```python
def _resolve_representative_volume_selection(demand: wp.array(dtype=wp.float64), scaling_required: wp.array(dtype=wp.int32), selected: wp.array(dtype=wp.int32), status: wp.array(dtype=wp.int32), upstream_invalid: wp.array(dtype=wp.int32)) -> None
```

Capture the immutable selected-row predicate before any writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1180-L1198)

## particula.gpu.kernels.exhaustion._riemer_diversity_dense

*function*

```python
def _riemer_diversity_dense(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), box: Any, count: Any, species_count: Any) -> wp.float64
```

Compute Riemer diversity over a dense replacement prefix.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L232-L274)

## particula.gpu.kernels.exhaustion._riemer_diversity_scattered

*function*

```python
def _riemer_diversity_scattered(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), indices: wp.array2d(dtype=wp.int32), box: Any, count: Any, species_count: Any) -> wp.float64
```

Compute Riemer diversity over an indexed active source sequence.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L184-L229)

## particula.gpu.kernels.exhaustion._rounded_sum

*function*

```python
def _rounded_sum(total: wp.float64, low: wp.float64, tail: wp.float64)
```

Round a three-part sum once, including either side of a tie.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L427-L431)

## particula.gpu.kernels.exhaustion._scan_density

*function*

```python
def _scan_density(density: wp.array(dtype=wp.float64), invalid: wp.array(dtype=wp.int32)) -> None
```

Validate global density when a batch has no particle rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L338-L346)

## particula.gpu.kernels.exhaustion._scan_density_p4

*function*

```python
def _scan_density_p4(density: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32)) -> None
```

Validate global density state, including empty particle-box inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1169-L1177)

## particula.gpu.kernels.exhaustion._scan_particle_values

*function*

```python
def _scan_particle_values(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), charge: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), volume: wp.array(dtype=wp.float64), invalid: wp.array(dtype=wp.int32)) -> None
```

Perform one read-only physical-state validation scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L307-L335)

## particula.gpu.kernels.exhaustion._scan_representative_volume_scaling

*function*

```python
def _scan_representative_volume_scaling(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), charge: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), volume: wp.array(dtype=wp.float64), demand: wp.array(dtype=wp.float64), scaling_required: wp.array(dtype=wp.int32), requested_scale: wp.array(dtype=wp.float64), minimum_scale: wp.array(dtype=wp.float64), minimum_volume: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32)) -> None
```

Check physical and volume scaling sidecars in one read-only scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1098-L1166)

## particula.gpu.kernels.exhaustion._scan_slot_state

*function*

```python
def _scan_slot_state(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), invalid: wp.array(dtype=wp.int32)) -> None
```

Validate inactive literal-zero state and active material volume.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L349-L368)

## particula.gpu.kernels.exhaustion._validate_array

*function*

```python
def _validate_array(value: Any, name: str, rank: int, shape: tuple[int, ...], dtype: Any, device: Any) -> None
```

Validate caller-owned Warp metadata without reading array values.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1275-L1294)

## particula.gpu.kernels.exhaustion._validate_buffers

*function*

```python
def _validate_buffers(buffers: ResamplingBuffers, b: int, n: int, s: int, device: Any, protected: list[Any]) -> None
```

Validate buffer metadata and enforce distinct non-aliasing storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1326-L1362)

## particula.gpu.kernels.exhaustion._validate_counts

*function*

```python
def _validate_counts(concentration: wp.array2d(dtype=wp.float64), counts: wp.array(dtype=wp.int32), invalid: wp.array(dtype=wp.int32)) -> None
```

Validate each resolved nonzero release demand against active capacity.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L371-L384)

## particula.gpu.kernels.exhaustion._validate_prepared_upstream

*function*

```python
def _validate_prepared_upstream(upstream_invalid: Any | None, device: Any) -> Any
```

Return a same-device scalar gate, allocating the standalone gate.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1427-L1442)

## particula.gpu.kernels.exhaustion._write_resolved_representative_scale

*function*

```python
def _write_resolved_representative_scale(selected: wp.array(dtype=wp.int32), requested_scale: wp.array(dtype=wp.float64), resolved_scale: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32), upstream_invalid: wp.array(dtype=wp.int32)) -> None
```

Write the volume scaling diagnostic after read-only preflight.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1201-L1216)

## particula.gpu.kernels.exhaustion.representative_volume_scaling_step_gpu

*function*

```python
def representative_volume_scaling_step_gpu(particles: Any, provisional_source_demand: Any, scaling_required: Any, requested_scale: Any, minimum_scale: Any, minimum_volume: Any, resolved_scale: Any) -> tuple[Any, Any, Any]
```

Scale selected Warp particle-container volumes in place.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1951-L1971)

## particula.gpu.kernels.exhaustion.resampling_step_gpu

*function*

```python
def resampling_step_gpu(particles: Any, required_release_counts: Any, buffers: ResamplingBuffers, *, radius_cubed_relative_error: float = 1.0, mean_radius_relative_error: float = 1.0, surface_relative_error: float = 1.0, diversity_absolute_error: float = 1.0) -> Any
```

Apply deterministic fixed-capacity resampling equal-weight remapping in
place.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/exhaustion.py#L1714-L1737)
