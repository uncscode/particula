# particula.dynamics.coagulation.particle_resolved_step.super_droplet_method

*module*

Super droplet method for coagulation dynamics.

This module implements a Super Droplet Method for coagulation
dynamics, used to simulate how particles grow through collisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L1-L1)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._active_slots

*function*

```python
def _active_slots(radius: NDArray[np.float64], count: NDArray[np.float64]) -> NDArray[np.int64]
```

Exclude inactive slots before counting possible pairs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L479-L488)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._bin_particles

*function*

```python
def _bin_particles(particle_radius: NDArray[np.float64], radius_bins: NDArray[np.float64]) -> Tuple[NDArray[np.int64], NDArray[np.int64]]
```

Divide the sorted particle radii into bins and count how many fall into
each bin.

Interior edges belong to the lower bin. Assign radii outside the grid
to the nearest end bin for grouping.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Array of sorted particle radii.
- `radius_bins` (`NDArray[np.float64]`) — Edges used to define the bins.

**Returns**

- (`NDArray[np.int64]`) — `number_in_bins`: Counts of how many radii lie in each bin.
- (`NDArray[np.int64]`) — `bin_indices`: The bin index assigned to each particle.

**Examples**

```py
import numpy as np
rad = np.array([1e-9, 1.5e-9, 2e-9, 5e-9])
bin_edges = np.array([1e-9, 2e-9, 3e-9, 1e-8])
n_in_bins, bin_idx = _bin_particles(rad, bin_edges)
# n_in_bins -> [3, 0, 1]
# bin_idx -> [0, 0, 0, 2]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L412-L447)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._bin_to_particle_indices

*function*

```python
def _bin_to_particle_indices(lower_indices: NDArray[np.int64], upper_indices: NDArray[np.int64], lower_bin: int, upper_bin: int, bin_indices: NDArray[np.int64]) -> Tuple[NDArray[np.int64], NDArray[np.int64]]
```

Map bin-relative indices back to absolute positions in the particle
array.

Add the position of each bin's first particle to its local indices.

**Parameters**

- `lower_indices` (`NDArray[np.int64]`) — Relative indices (local to the bin) of smaller particles.
- `upper_indices` (`NDArray[np.int64]`) — Relative indices (local to the bin) of larger particles.
- `lower_bin` (`int`) — The bin representing the smaller particles.
- `upper_bin` (`int`) — The bin representing the larger particles.
- `bin_indices` (`NDArray[np.int64]`) — One bin label per particle in sorted radius order.

**Returns**

- (`NDArray[np.int64]`) — `small_index`: Absolute positions of smaller particles in the sorted particle array.
- (`NDArray[np.int64]`) — `large_index`: Absolute positions of the larger particles in the sorted array.

**Examples**

```py
import numpy as np
bins = np.repeat([0, 1, 2], 10)
lw_rel = np.array([0, 1])
up_rel = np.array([2, 3])
# Convert these local indices for bin 1 (start=10) and bin 2 (start=20)
s_idx, l_idx = _bin_to_particle_indices(lw_rel, up_rel, 1, 2, bins)
# s_idx -> [10, 11]
# l_idx -> [22, 23]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L256-L304)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._coagulation_events

*function*

```python
def _coagulation_events(small_index: NDArray[np.int64], large_index: NDArray[np.int64], coagulation_probabilities: NDArray[np.float64], generator: np.random.Generator) -> Tuple[NDArray[np.int64], NDArray[np.int64]]
```

Keep both indices of each accepted Bernoulli trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L365-L379)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._collection_counts

*function*

```python
def _collection_counts(intensity: NDArray[np.float64], first: NDArray[np.float64], second: NDArray[np.float64], generator: np.random.Generator) -> NDArray[np.float64]
```

Round each expected collection count using one uniform ticket.

Require enough donors for either outcome before drawing. Clipping at
exhaustion would bias the expected number loss (Shima et al., §5.1.3).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L382-L409)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._event_pairs

*function*

```python
def _event_pairs(lower_bin: int, upper_bin: int, number_in_bins: NDArray[np.int64]) -> int
```

Count distinct unordered slot pairs before random matching.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L109-L118)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._filter_valid_indices

*function*

```python
def _filter_valid_indices(small_index: NDArray[np.int64], large_index: NDArray[np.int64], particle_radius: NDArray[np.float64], single_event_counter: Optional[NDArray[np.int64]] = None) -> Tuple[NDArray[np.int64], NDArray[np.int64]]
```

Remove invalid pairs of particles based on radius and optional event
limit.

This function checks each pair of `(small_index, large_index)` to ensure
both have radius > 0. If `single_event_counter` is provided, it further
enforces that each particle has had < 1 event so far (or you can
define your own threshold). The pairs failing these checks are removed.

**Parameters**

- `small_index` (`NDArray[np.int64]`) — Indices for the smaller particles in each pair.
- `large_index` (`NDArray[np.int64]`) — Indices for the larger particles in each pair.
- `particle_radius` (`NDArray[np.float64]`) — Array of radii for each particle.
- `single_event_counter` (`Optional[NDArray[np.int64]]`) (default: `None`) — Optional array counting how many events each particle has undergone. If provided, only particles with counter < 1 pass the filter.

**Returns**

- (`NDArray[np.int64]`) — Filtered `small_index` with only valid pairs.
- (`NDArray[np.int64]`) — Filtered `large_index` that corresponds to valid pairs.

**Examples**

```py
r = np.array([0.1, 0.0, 0.08, 0.02])
c = np.array([0, 0, 0, 0])
small_i = np.array([0, 1, 2])
large_i = np.array([3, 0, 1])
# Filter out pairs with radius <= 0 or event_counter >= 1
s_valid, l_valid = _filter_valid_indices(
    small_i, large_i, r, single_event_counter=c
)
# Indices with r>0 remain in s_valid, l_valid
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L307-L362)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._get_bin_pairs

*function*

```python
def _get_bin_pairs(bin_indices: NDArray[np.int64]) -> list[Tuple[int, int]]
```

Produce the list of all unique (binA, binB) pairs using combinations
with replacement.

This function is useful when we want to iterate over all bin pairs
(including binA == binB) for collision computations. The combination
ensures each pair is returned only once.

**Parameters**

- `bin_indices` (`NDArray[np.int64]`) — Array of bin indices for each particle (though only the unique values matter).

**Returns**

- (`list[Tuple[int, int]]`) — A list of (lower_bin, upper_bin) pairs covering all unique bins in `bin_indices`.

**Examples**

```py
bins = np.array([0, 0, 1, 2, 2])
pairs = _get_bin_pairs(bins)
# pairs -> [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L450-L476)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._kernel_interpolator

*function*

```python
def _kernel_interpolator(kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64]) -> RectBivariateSpline
```

Validate the supplied kernel grid and build a bilinear lookup.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L491-L506)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._pair_probabilities

*function*

```python
def _pair_probabilities(weighted_kernel: NDArray[np.float64], pairs: int, trials: int, time_step: float, volume: float, *, multiple_collection: bool = False) -> NDArray[np.float64]
```

Scale pair probabilities by the inverse chance of being sampled.

Each of the disjoint trials stands for pairs/trials possible pairs.
The kernel includes the larger multiplicity (m³/s). Use the original
trial count even if some slots already collided in another bin pair.
See Shima et al. (2009), Eq. 20 and §5.1.3, https://doi.org/10.1002/qj.441.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L121-L145)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._select_random_indices

*function*

```python
def _select_random_indices(lower_bin: int, upper_bin: int, events: int, number_in_bins: NDArray[np.int64], generator: np.random.Generator) -> Tuple[NDArray[np.int64], NDArray[np.int64]]
```

Randomly choose indices within each bin to represent collision partners.

Draw without replacement so no slot can collide twice in one batch.
Within one bin, at most half its slots can supply pairs.

**Parameters**

- `lower_bin` (`int`) — Index for the "smaller" bin.
- `upper_bin` (`int`) — Index for the "larger" bin.
- `events` (`int`) — How many pairs to select.
- `number_in_bins` (`NDArray[np.int64]`) — Array with the count of particles in each bin.
- `generator` (`np.random.Generator`) — Random number generator to draw the indices.

**Returns**

- (`NDArray[np.int64]`) — An array of size `events` with random picks from `lower_bin`.
- (`NDArray[np.int64]`) — An array of size `events` with random picks from `upper_bin`.

**Examples**

```py
import numpy as np
rng = np.random.default_rng(42)
n_in_bins = np.array([5, 10, 7])
i_lw, i_up = _select_random_indices(
    lower_bin=0,
    upper_bin=2,
    events=3,
    number_in_bins=n_in_bins,
    generator=rng
)
# i_lw -> random indices in [0..4]
# i_up -> random indices in [0..6]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L206-L253)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method._super_droplet_update_step

*function*

```python
def _super_droplet_update_step(particle_radius: NDArray[np.float64], concentration: NDArray[np.float64], single_event_counter: NDArray[np.int64], small_index: NDArray[np.int64], large_index: NDArray[np.int64], collections: NDArray[np.float64] | None = None) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]
```

Update particle radii and concentrations when two particles coagulate.

This function merges smaller and larger particles by combining their
volumes and redistributing particle concentrations. The resulting
radii are computed via volume conservation, and an event counter
tracks how many coagulation events each particle has undergone.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Array of particle radii (m).
- `concentration` (`NDArray[np.float64]`) — Represented droplet counts per slot.
- `single_event_counter` (`NDArray[np.int64]`) — Tracks the number of coagulation events each particle has experienced in the current iteration.
- `small_index` (`NDArray[np.int64]`) — Indices for smaller particles in a coagulation event.
- `large_index` (`NDArray[np.int64]`) — Indices for larger particles in a coagulation event.
- `collections` (`NDArray[np.float64] | None`) (default: `None`) — Positive integer collections per product for each accepted pair. Defaults to one. Counters track used slots.

**Returns**

- (`NDArray[np.float64]`) — An updated array of particle radii (m) following coagulation.
- (`NDArray[np.float64]`) — An updated array representing the concentration of particles.
- (`NDArray[np.int64]`) — An updated array tracking the index-wise number of events.

**Examples**

```py
import numpy as np
r = np.array([1e-9, 2e-9, 3e-9])
conc = np.array([100., 50., 75.])
events = np.zeros_like(r, dtype=int)
s_idx = np.array([0])
l_idx = np.array([2])
out_r, out_c, out_ev = _super_droplet_update_step(
    r, conc, events, s_idx, l_idx)
# Slot 0 retains 25 parents. Slot 2 holds 75 products.
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L15-L106)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method.get_super_droplet_coagulation_step

*function*

```python
def get_super_droplet_coagulation_step(particle_radius: NDArray[np.float64], particle_concentration: NDArray[np.float64], kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64], volume: float, time_step: float, random_generator: np.random.Generator, *, multiple_collection: bool = False) -> Tuple[NDArray[np.float64], NDArray[np.float64]]
```

Carry out one time-step of super-droplet-based coagulation.

Randomly match disjoint slots within each pair of radius bins. Scale
each probability by the larger represented count and by the ratio of
all possible pairs to sampled pairs. Process bin pairs in random order.
Each slot can participate in only one accepted pair per step, so
choose short steps where competing encounters are rare.

Only slots with positive radius and count participate. Whole equal
counts split into integer product counts, with an empty slot for a
unit pair. Fractional equal weights split evenly. Kernel interpolation
is bilinear with radii clamped to the grid for lookup only.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Array of particle radii (m).
- `particle_concentration` (`NDArray[np.float64]`) — Nonnegative represented counts per slot.
- `kernel` (`NDArray[np.float64]`) — Symmetric pair kernels (m³/s) on the square radius grid.
- `kernel_radius` (`NDArray[np.float64]`) — At least two increasing radius nodes (m).
- `volume` (`float`) — System volume or domain size in m³.
- `time_step` (`float`) — The length of this coagulation iteration in seconds.
- `random_generator` (`np.random.Generator`) — Random number generator for sampling collisions.
- `multiple_collection` (`bool`) (default: `False`) — By default reject probabilities above one. If true, stochastically round the expected collections per member of the less numerous group. The other group must supply even the rounded-up batch without clipping.

**Returns**

- (`NDArray[np.float64]`) — Updated radii and represented counts in the original slot order.
- (`NDArray[np.float64]`) — Both input arrays are left unchanged.

**Raises**

- `ValueError` — For invalid inputs, unrepresentable updates or a trial
exceeding the selected mode capacity.
Reduce the step in the latter case. Random draws are not undone.

**Examples**

```py
import numpy as np
from numpy.random import default_rng
radius = np.array([1e-9, 2e-9, 5e-9])
conc = np.array([100., 50., 10.])
ker_vals = np.full((4, 4), 1e-15)
ker_r = np.array([1e-9, 2e-9, 3e-9, 5e-9])
rng = default_rng(42)
r_new, c_new = get_super_droplet_coagulation_step(
    radius, conc, ker_vals, ker_r, 1e-3, 1.0, rng)
# r_new, c_new have updated values after one super droplet
# coagulation step.
```

> **References**
>
> Shima et al. (2009), Eqs. (12)–(20) and §5.1.3,
> https://doi.org/10.1002/qj.441.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L510-L657)

## particula.dynamics.coagulation.particle_resolved_step.super_droplet_method.random_choice_indices

*function*

```python
def random_choice_indices(lower_bin: int, upper_bin: int, events: int, particle_radius: NDArray[np.float64], bin_indices: NDArray[np.int64], generator: np.random.Generator) -> Tuple[NDArray[np.int64], NDArray[np.int64]]
```

Select valid particle indices in two bins for coagulation events.

This function tries to choose `events` valid indices from
`lower_bin` and `upper_bin`, discarding any particles with radius ≤ 0.
It uses the provided random generator to perform the sampling
with replacement if needed.

**Parameters**

- `lower_bin` (`int`) — Index of the lower bin to filter particles from.
- `upper_bin` (`int`) — Index of the upper bin to filter particles from.
- `events` (`int`) — Number of events (indices) to sample for each bin.
- `particle_radius` (`NDArray[np.float64]`) — Array of particle radii; only those > 0 are considered valid.
- `bin_indices` (`NDArray[np.int64]`) — Array of bin labels corresponding to each particle.
- `generator` (`np.random.Generator`) — Random number generator used for index selection.

**Returns**

- (`NDArray[np.int64]`) — Indices of particles from the lower bin.
- (`NDArray[np.int64]`) — Indices of particles from the upper bin.

**Examples**

```py
import numpy as np
rng = np.random.default_rng(123)
radius = np.array([0.3, 0.1, 0.0, 0.5])
bins = np.array([0, 0, 1, 1])
lw_bin, up_bin = random_choice_indices(0, 1, 2, radius, bins, rng)
# lw_bin -> array of valid picks from bin 0
# up_bin -> array of valid picks from bin 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/super_droplet_method.py#L149-L203)
