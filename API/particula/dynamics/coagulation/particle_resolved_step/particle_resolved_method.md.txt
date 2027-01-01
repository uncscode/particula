# particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method

*module*

Particle-resolved coagulation helpers with bounded kernel interpolation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L1-L1)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._IndexKernel

*attribute* · *module attribute*

```python
_IndexKernel = Callable[[NDArray[np.int64], NDArray[np.int64]], NDArray[np.float64]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L136-L138)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._Interpolator

*attribute* · *module attribute*

```python
_Interpolator = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L241-L243)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._BinnedBudget

*class* · *dataclass*

```python
class _BinnedBudget
```

Initial pair bounds and occupied extrema retained during sampling.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L432-L469)

### particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._BinnedBudget.extrema

*attribute* · *instance attribute*

```python
extrema: dict[int, NDArray[np.float64]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L437-L437)

### particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._BinnedBudget.grid

*attribute* · *instance attribute*

```python
grid: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L438-L438)

### particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._BinnedBudget.kernel

*attribute* · *instance attribute*

```python
kernel: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L439-L439)

### particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._BinnedBudget.rates

*attribute* · *instance attribute*

```python
rates: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L436-L436)

### particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._BinnedBudget.time_step

*attribute* · *instance attribute*

```python
time_step: float | Fraction
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L440-L440)

### particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._BinnedBudget.volume

*attribute* · *instance attribute*

```python
volume: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L441-L441)

### particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._BinnedBudget.__init__

*method*

```python
def __init__(rates: NDArray[np.float64], extrema: dict[int, NDArray[np.float64]], grid: NDArray[np.float64], kernel: NDArray[np.float64], time_step: float | Fraction, volume: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L0-L0)

### particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._BinnedBudget.trials

*method*

```python
def trials(index: int, lo: int, hi: int, events: int, *, recheck: bool = True) -> int
```

Ceil K dt N / V exactly for the current donor count.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L443-L469)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._binned_bounds

*function*

```python
def _binned_bounds(members: dict[int, NDArray[np.int64]], bin_pairs: list[tuple[int, int]], radii: NDArray[np.float64], grid: NDArray[np.float64], kernel: NDArray[np.float64], interpolate: _Interpolator, time_step: float | Fraction, volume: float) -> _BinnedBudget
```

Bound interpolated rates (m³/s) in bin-pair order before any draws.

Each bin spans one grid cell. In exact arithmetic the rate is affine
in either radius with the other fixed, so a maximum occurs at occupied
extrema. For a self-pair use the next slot at that end instead.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L472-L518)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._binned_float64

*function*

```python
def _binned_float64(values: NDArray[np.float64]) -> NDArray[np.float64]
```

Convert completed lookup inputs without losing finite values.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L280-L283)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._binned_pair_count

*function*

```python
def _binned_pair_count(small: int, large: int, same_bin: bool) -> int
```

Keep the exact pair count through preflight and trial scheduling.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L413-L415)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._bound_batch

*function*

```python
def _bound_batch(bounds: NDArray[np.float64], batch: tuple[tuple[int, int], ...], members: dict[int, NDArray[np.int64]], extrema: dict[int, NDArray[np.float64]], grid: NDArray[np.float64], kernel: NDArray[np.float64], interpolate: _Interpolator) -> None
```

Fill one batch, testing both orders within a single bin.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L521-L549)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._calculate_probabilities

*function*

```python
def _calculate_probabilities(kernel_values: Union[float, NDArray[np.float64]], time_step: float, events: int, tests: int, volume: float, *, direct: bool = False, binned: bool = False, time_shift: int = 0) -> Union[float, NDArray[np.float64]]
```

Calculate coagulation probabilities for sampled particle pairs.

**Parameters**

- `kernel_values` (`Union[float, NDArray[np.float64]]`) — Interpolated kernel values for particle pairs.
- `time_step` (`float`) — Duration of the coagulation step in seconds.
- `events` (`int`) — Number of possible collisions for the pair set.
- `tests` (`int`) — Number of collision trials drawn for this pair set.
- `volume` (`float`) — System volume in cubic meters.
- `direct` (`bool`) (default: `False`) — Enforce the index callback's precomputed trial bound.
- `binned` (`bool`) (default: `False`) — Enforce the interpolated trial bound.
- `time_shift` (`int`) (default: `0`) — Power of two applied to the binned sampling duration.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Probability (or array of probabilities) that collisions occur during
- (`Union[float, NDArray[np.float64]]`) — the step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L1214-L1263)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._direct_bounds

*function*

```python
def _direct_bounds(members: dict[int, NDArray[np.int64]], bin_pairs: list[tuple[int, int]], evaluate: _IndexKernel, time_step: float, volume: float) -> dict[tuple[int, int], float]
```

Bound every selectable index pair before drawing, in bounded tiles.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L209-L238)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._direct_tile

*function*

```python
def _direct_tile(evaluate: _IndexKernel, left: NDArray[np.int64], right: NDArray[np.int64]) -> NDArray[np.float64]
```

Evaluate a rectangular tile in scan order, leaving self-rates zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L141-L163)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._extreme_pairs

*function*

```python
def _extreme_pairs(extrema: dict[int, NDArray[np.float64]], lo: int, hi: int) -> list[tuple[float, float]]
```

Return occupied corners, excluding self-pairs in both orders.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L330-L345)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._final_coagulation_state

*function*

```python
def _final_coagulation_state(small_indices: NDArray[np.int64], large_indices: NDArray[np.int64], particle_radius: NDArray[np.float64]) -> Tuple[NDArray[np.int64], NDArray[np.int64]]
```

Resolve chained coagulation events to consistent merge pairs.

When a particle appears as both a small and large partner, this function
remaps merges so each small particle maps to one final large particle.

**Parameters**

- `small_indices` (`NDArray[np.int64]`) — Indices of smaller particles in candidate merges.
- `large_indices` (`NDArray[np.int64]`) — Indices of larger particles in candidate merges.
- `particle_radius` (`NDArray[np.float64]`) — Current particle radii used to order remapping.

**Returns**

- (`Tuple[NDArray[np.int64], NDArray[np.int64]]`) — Tuple of ``(small_indices, large_indices)`` with conflicts resolved.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L1266-L1314)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._flat_cell

*function*

```python
def _flat_cell(kernel: NDArray[np.float64], lo: int, hi: int) -> bool
```

Identify exact plateaus before multiplying by rounded weights.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L286-L298)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._interpolate_kernel

*function*

```python
def _interpolate_kernel(kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64]) -> RegularGridInterpolator
```

Create a kernel interpolator that zeros out-of-bounds radii.

Non-finite kernel entries are replaced with zeros. Interpolate linearly
within the grid or use the sole node at its exact radius. A zero
``fill_value`` prevents extrapolation outside the tabulated radius range.

**Parameters**

- `kernel` (`NDArray[np.float64]`) — Two-dimensional coagulation kernel values.
- `kernel_radius` (`NDArray[np.float64]`) — Radii that define the kernel grid.

**Returns**

- (`RegularGridInterpolator`) — RegularGridInterpolator that maps ``[r_small, r_large]`` pairs to
- (`RegularGridInterpolator`) — kernel values with safe bounds handling.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L1183-L1211)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._interpolated_rates

*function*

```python
def _interpolated_rates(interpolate: _Interpolator, grid: NDArray[np.float64], kernel: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]
```

Use the same rounded convex sum for extreme bounds and draws.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L375-L410)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._make_bilinear_interpolator

*function*

```python
def _make_bilinear_interpolator(kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64]) -> tuple[Callable[[float, float], float], Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]]
```

Build exact NumPy scalar and vectorized 2D bilinear interpolators.

Matches ``RegularGridInterpolator(method="linear", bounds_error=False,
fill_value=0.0)`` on non-finite-cleaned ``kernel`` without per-call SciPy
validation overhead.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L65-L133)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._occupied_extrema

*function*

```python
def _occupied_extrema(values: NDArray[np.float64], grid: NDArray[np.float64]) -> NDArray[np.float64]
```

Keep at most two in-range slots per end, including tied radii.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L319-L327)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._particle_resolved_step_optimized

*function*

```python
def _particle_resolved_step_optimized(particle_radius: NDArray[np.float64], kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64], volume: float, time_step: float | Fraction, random_generator: np.random.Generator, kernel_func: Optional[Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]] = None, kernel_index_func: Optional[_IndexKernel] = None, *, exact_pair_rates: Optional[NDArray[np.float64]] = None) -> NDArray[np.int64]
```

Optimized stochastic coagulation step with identical sampling law.

Pre-groups active particles by bin, tracks consumed donor slots in an
O(1)-lookup boolean array instead of scanning all particles and calling
``np.setdiff1d`` on every bin pair, and uses a NumPy bilinear
interpolator. Preserves the exact bin-pair order, sorted candidate
arrays, and RNG draw sequence of the reference.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L552-L833)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._rounded_rate

*function*

```python
def _rounded_rate(x: float, y: float, lo: int, hi: int, grid: NDArray[np.float64], kernel: NDArray[np.float64]) -> float
```

Round a bilinear sum once at a trial or floating-point boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L348-L372)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._sample_binned_rates

*function*

```python
def _sample_binned_rates(interpolate: _Interpolator, kernel: NDArray[np.float64], grid: NDArray[np.float64], lo: int, hi: int, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]
```

Keep constant cells exact at the work limit, with zero outside.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L301-L316)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._sample_direct_rates

*function*

```python
def _sample_direct_rates(evaluate: _IndexKernel, small: NDArray[np.int64], large: NDArray[np.int64], first: NDArray[np.int64], second: NDArray[np.int64]) -> NDArray[np.float64]
```

Replay each selected tile once, preserving the scan's fallback path.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L166-L190)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._sampling_time

*function*

```python
def _sampling_time(duration: float | Fraction, *, binned: bool) -> tuple[float, int]
```

Return the sampling duration and the binary shift to undo.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L418-L429)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._tiled_maximum

*function*

```python
def _tiled_maximum(small: NDArray[np.int64], large: NDArray[np.int64], evaluate: _IndexKernel) -> float
```

Scan distinct ordered pairs with bounded temporary storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L193-L206)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._valid_binned_control

*function*

```python
def _valid_binned_control(value: float | Fraction, *, zero_allowed: bool = False) -> bool
```

Check a real scalar and its float64 range before narrowing.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L246-L258)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._validate_binned_range

*function*

```python
def _validate_binned_range(values: ArrayLike) -> None
```

Check float64 range without rounding terms of a combined rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L261-L277)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method.get_particle_resolved_coagulation_step

*function*

```python
def get_particle_resolved_coagulation_step(particle_radius: NDArray[np.float64], kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64], volume: float, time_step: float | Fraction, random_generator: np.random.Generator, kernel_func: Optional[Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]] = None, kernel_index_func: Optional[_IndexKernel] = None, *, exact_pair_rates: Optional[NDArray[np.float64]] = None, algorithm_mode: str = 'optimized') -> NDArray[np.int64]
```

Perform one stochastic coagulation step for a particle population.

Particles are binned by radius, kernel values are interpolated for each
bin pair, and random trials determine which collisions occur. Returned
indices describe which small particles merged into which large particles.
Interpolated rates are bounded over distinct active pairs before sampling.
A bin pair requiring more than ten trials per slot in its larger bin
rejects the interpolated step before any random draws.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Radii of particles that may coagulate.
- `kernel` (`NDArray[np.float64]`) — Pair rates in m³/s aligned to both ``kernel_radius`` axes.
- `kernel_radius` (`NDArray[np.float64]`) — Radii that define kernel grid points.
- `volume` (`float`) — System volume in cubic meters.
- `time_step` (`float | Fraction`) — Duration in seconds. Binned sampling accepts a Fraction in float64 range and keeps it exact for trial counts.
- `random_generator` (`np.random.Generator`) — NumPy random generator used for sampling.
- `kernel_func` (`Optional[Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]]`) (default: `None`) — Optional callable for direct kernel evaluation. When provided, it is called with ``(r_small, r_large)`` inputs and should return a 1D array of kernel values.
- `exact_pair_rates` (`Optional[NDArray[np.float64]]`) (default: `None`) — Optional actual slot-pair matrix for both trial bounds and acceptance, with zero diagonal and units m³/s.
- `kernel_index_func` (`Optional[_IndexKernel]`) (default: `None`) — Optional callable for direct kernel evaluation using particle indices. When provided, it is called with ``(small_index, large_index)`` arrays and should return a 1D array of finite nonnegative rates in m³/s. Rates must represent the same physical law across batches, allowing for floating-point roundoff. The callback must reproduce its rates for the same ordered tile of pairs. The selector scans all distinct pairs in tiles before sampling and replays selected tiles for acceptance. Takes precedence over ``kernel_func``.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, pre-indexed bin members and NumPy bilinear interpolation with identical RNG sequence) or ``"reference"`` (original textbook per-bin scan and SciPy ``RegularGridInterpolator``).

**Returns**

- (`NDArray[np.int64]`) — Array of shape ``(n, 2)`` with ``[small_index, large_index]`` pairs
- (`NDArray[np.int64]`) — describing coagulation events.

**Raises**

- `ValueError` — If the binned volume or time step is invalid, a finite
lookup value is outside float64 range, a finite tabulated rate
is negative, direct index rates are invalid or the trial budget
requires a smaller timestep.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L838-L1180)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method.get_particle_resolved_update_step

*function*

```python
def get_particle_resolved_update_step(particle_radius: NDArray[np.float64], loss: NDArray[np.float64], gain: NDArray[np.float64], small_index: NDArray[np.int64], large_index: NDArray[np.int64]) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
```

Update particle radii and track losses and gains from coagulation.

Smaller particles indexed by ``small_index`` are removed and their radii
recorded in ``loss``. The corresponding larger particles indexed by
``large_index`` grow to conserve volume, and their original radii are
stored in ``gain``.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Radii of all particles. Modified in place.
- `loss` (`NDArray[np.float64]`) — Array that records radii of particles removed by coagulation.
- `gain` (`NDArray[np.float64]`) — Array that records radii of particles that absorbed others.
- `small_index` (`NDArray[np.int64]`) — Indices of smaller particles in each coagulation pair.
- `large_index` (`NDArray[np.int64]`) — Indices of larger particles in each coagulation pair.

**Returns**

- (`Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]`) — Updated particle radii, loss, and gain arrays after coagulation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L25-L62)
