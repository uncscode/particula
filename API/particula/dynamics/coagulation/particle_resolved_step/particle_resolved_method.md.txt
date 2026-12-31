# particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method

*module*

Particle-resolved coagulation helpers with bounded kernel interpolation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L1-L1)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._IndexKernel

*attribute* · *module attribute*

```python
_IndexKernel = Callable[[NDArray[np.int64], NDArray[np.int64]], NDArray[np.float64]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L131-L133)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._calculate_probabilities

*function*

```python
def _calculate_probabilities(kernel_values: Union[float, NDArray[np.float64]], time_step: float, events: int, tests: int, volume: float, *, direct: bool = False) -> Union[float, NDArray[np.float64]]
```

Calculate coagulation probabilities for sampled particle pairs.

**Parameters**

- `kernel_values` (`Union[float, NDArray[np.float64]]`) — Interpolated kernel values for particle pairs.
- `time_step` (`float`) — Duration of the coagulation step in seconds.
- `events` (`int`) — Number of possible collisions for the pair set.
- `tests` (`int`) — Number of collision trials drawn for this pair set.
- `volume` (`float`) — System volume in cubic meters.
- `direct` (`bool`) (default: `False`) — Enforce the index callback's precomputed trial bound.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Probability (or array of probabilities) that collisions occur during
- (`Union[float, NDArray[np.float64]]`) — the step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L832-L862)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._direct_bounds

*function*

```python
def _direct_bounds(members: dict[int, NDArray[np.int64]], bin_pairs: list[tuple[int, int]], evaluate: _IndexKernel, time_step: float, volume: float) -> dict[tuple[int, int], float]
```

Bound every selectable index pair before drawing, in bounded tiles.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L188-L223)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._direct_tile

*function*

```python
def _direct_tile(evaluate: _IndexKernel, left: NDArray[np.int64], right: NDArray[np.int64]) -> NDArray[np.float64]
```

Evaluate a rectangular tile in scan order, leaving self-rates zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L136-L158)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L865-L913)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._interpolate_kernel

*function*

```python
def _interpolate_kernel(kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64]) -> RegularGridInterpolator
```

Create a kernel interpolator that zeros out-of-bounds radii.

Non-finite kernel entries are replaced with zeros, linear interpolation is
used within the grid, and a zero ``fill_value`` prevents charge-blind
extrapolation outside the tabulated radius range.

**Parameters**

- `kernel` (`NDArray[np.float64]`) — Two-dimensional coagulation kernel values.
- `kernel_radius` (`NDArray[np.float64]`) — Radii that define the kernel grid.

**Returns**

- (`RegularGridInterpolator`) — RegularGridInterpolator that maps ``[r_small, r_large]`` pairs to
- (`RegularGridInterpolator`) — kernel values with safe bounds handling.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L801-L829)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._make_bilinear_interpolator

*function*

```python
def _make_bilinear_interpolator(kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64]) -> tuple[Callable[[float, float], float], Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]]
```

Build exact NumPy scalar and vectorized 2D bilinear interpolators.

Matches ``RegularGridInterpolator(method="linear", bounds_error=False,
fill_value=0.0)`` on non-finite-cleaned ``kernel`` without per-call SciPy
validation overhead.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L60-L128)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._particle_resolved_step_optimized

*function*

```python
def _particle_resolved_step_optimized(particle_radius: NDArray[np.float64], kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64], volume: float, time_step: float, random_generator: np.random.Generator, kernel_func: Optional[Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]] = None, kernel_index_func: Optional[_IndexKernel] = None, *, exact_pair_rates: Optional[NDArray[np.float64]] = None) -> NDArray[np.int64]
```

Optimized stochastic coagulation step with identical sampling law.

Pre-groups active particles by bin, tracks consumed donor slots in an
O(1)-lookup boolean array instead of scanning all particles and calling
``np.setdiff1d`` on every bin pair, caches clean-bin extrema, and uses a
zero-overhead NumPy bilinear interpolator. Preserves the exact bin-pair
order, sorted candidate arrays, and RNG draw sequence of the reference.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L226-L497)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method._sample_direct_rates

*function*

```python
def _sample_direct_rates(evaluate: _IndexKernel, small: NDArray[np.int64], large: NDArray[np.int64], first: NDArray[np.int64], second: NDArray[np.int64]) -> NDArray[np.float64]
```

Replay each selected tile once, preserving the scan's fallback path.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L161-L185)

## particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method.get_particle_resolved_coagulation_step

*function*

```python
def get_particle_resolved_coagulation_step(particle_radius: NDArray[np.float64], kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64], volume: float, time_step: float, random_generator: np.random.Generator, kernel_func: Optional[Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]] = None, kernel_index_func: Optional[_IndexKernel] = None, *, exact_pair_rates: Optional[NDArray[np.float64]] = None, algorithm_mode: str = 'optimized') -> NDArray[np.int64]
```

Perform one stochastic coagulation step for a particle population.

Particles are binned by radius, kernel values are interpolated for each
bin pair, and random trials determine which collisions occur. Returned
indices describe which small particles merged into which large particles.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Radii of particles that may coagulate.
- `kernel` (`NDArray[np.float64]`) — Two-dimensional coagulation kernel aligned to ``kernel_radius``.
- `kernel_radius` (`NDArray[np.float64]`) — Radii that define kernel grid points.
- `volume` (`float`) — System volume in cubic meters.
- `time_step` (`float`) — Duration of the coagulation step in seconds.
- `random_generator` (`np.random.Generator`) — NumPy random generator used for sampling.
- `kernel_func` (`Optional[Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]]`) (default: `None`) — Optional callable for direct kernel evaluation. When provided, it is called with ``(r_small, r_large)`` inputs and should return a 1D array of kernel values.
- `exact_pair_rates` (`Optional[NDArray[np.float64]]`) (default: `None`) — Optional actual slot-pair matrix for both trial bounds and acceptance, with zero diagonal and units m³/s.
- `kernel_index_func` (`Optional[_IndexKernel]`) (default: `None`) — Optional callable for direct kernel evaluation using particle indices. When provided, it is called with ``(small_index, large_index)`` arrays and should return a 1D array of finite nonnegative rates in m³/s. Rates must represent the same physical law across batches, allowing for floating-point roundoff. The callback must reproduce its rates for the same ordered tile of pairs. The selector scans all distinct pairs in tiles before sampling and replays selected tiles for acceptance. Takes precedence over ``kernel_func``.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, pre-indexed bin members and NumPy bilinear interpolation with identical RNG sequence) or ``"reference"`` (original textbook per-bin scan and SciPy ``RegularGridInterpolator``).

**Returns**

- (`NDArray[np.int64]`) — Array of shape ``(n, 2)`` with ``[small_index, large_index]`` pairs
- (`NDArray[np.int64]`) — describing coagulation events.

**Raises**

- `ValueError` — If direct index rates are invalid or the trial budget
requires a smaller timestep.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L502-L798)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/particle_resolved_method.py#L20-L57)
