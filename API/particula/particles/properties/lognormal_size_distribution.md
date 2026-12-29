# particula.particles.properties.lognormal_size_distribution

*module*

Lognormal size distribution properties.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L1-L1)

## particula.particles.properties.lognormal_size_distribution._check_modal_inventory

*function*

```python
def _check_modal_inventory(realized: np.float64 | NDArray[np.float64], requested: NDArray[np.float64], quantity: str) -> None
```

Reject a lost mode before summing could hide its contribution.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L137-L148)

## particula.particles.properties.lognormal_size_distribution._log_ratio

*function*

```python
def _log_ratio(value: float, scale: float) -> float
```

Avoid both cancellation near the scale and overflow far from it.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L397-L403)

## particula.particles.properties.lognormal_size_distribution._lognormal_grid_distribution

*function*

```python
def _lognormal_grid_distribution(x_values: NDArray[np.float64], mode: NDArray[np.float64], geometric_standard_deviation: NDArray[np.float64], number_of_particles: NDArray[np.float64], *, discrete: bool, volume: float | None = None) -> NDArray[np.float64]
```

Normalize each column before mixing modes.

When the factory supplies represented counts and an air volume in m³,
also check each mode after conversion back to number density.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L151-L245)

## particula.particles.properties.lognormal_size_distribution._sample_bounded_mode

*function*

```python
def _sample_bounded_mode(scale: float, width: float, lower_bound: float, upper_bound: float, count: int) -> NDArray[np.float64]
```

Draw offsets from the median or the nearest end of a distant tail.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L406-L437)

## particula.particles.properties.lognormal_size_distribution._sample_normal_offsets

*function*

```python
def _sample_normal_offsets(tail: float, span: float, count: int) -> NDArray[np.float64]
```

Draw inward distances from the endpoint nearest the normal mean.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L440-L467)

## particula.particles.properties.lognormal_size_distribution._sample_unbounded_modes

*function*

```python
def _sample_unbounded_modes(mode: NDArray[np.float64], geometric_standard_deviation: NDArray[np.float64], number_of_samples: int, sample_counts: NDArray[np.int_]) -> NDArray[np.float64]
```

Preserve the seeded draw matrix used for resolved initialization.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L470-L495)

## particula.particles.properties.lognormal_size_distribution.get_lognormal_pdf_distribution

*function*

```python
def get_lognormal_pdf_distribution(x_values: NDArray[np.float64], mode: NDArray[np.float64], geometric_standard_deviation: NDArray[np.float64], number_of_particles: NDArray[np.float64]) -> NDArray[np.float64]
```

Compute a lognormal probability density function (PDF) for given modes.

This function superimposes multiple lognormal PDFs, each with its own mode,
geometric standard deviation, and particle count. It then returns their sum
across the provided x_values. Mathematically, for each mode i:

- PDFᵢ(x) = (1 / [x · ln(gsdᵢ) · √(2π)]) ×
             exp(- [ln(x) - ln(modeᵢ)]² / [2 · (ln(gsdᵢ))² ])

**Parameters**

- `x_values` (`NDArray[np.float64]`) — At least two strictly increasing size points (1D).
- `mode` (`NDArray[np.float64]`) — Array of lognormal mode (scale) values for each mode.
- `geometric_standard_deviation` (`NDArray[np.float64]`) — Array of GSD values for each mode.
- `number_of_particles` (`NDArray[np.float64]`) — Number of particles in each mode.

**Returns**

- (`NDArray[np.float64]`) — 1D array of the total PDF values summed across all modes.

**Raises**

- `ValueError` — If a mode has zero or nonfinite area on the supplied
grid, or the population cannot be represented.

**Examples**

```py title="Example"
import numpy as np
import particula as par
x_vals = np.linspace(1e-9, 1e-6, 100)
par.particles.get_lognormal_pdf_distribution(
    x_values=x_vals,
    mode=np.array([5e-8, 1e-7]),
    geometric_standard_deviation=np.array([1.5, 2.0]),
    number_of_particles=np.array([1e9, 5e9])
)
# Output: [...]
```

> **References**
>
> - [Log-normal Distribution Wikipedia](https://en.wikipedia.org/wiki/Log-normal_distribution)
> - [Probability Density Function Wikipedia](https://en.wikipedia.org/wiki/Probability_density_function)
> - [Scipy Lognorm Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lognorm.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L12-L73)

## particula.particles.properties.lognormal_size_distribution.get_lognormal_pmf_distribution

*function*

```python
def get_lognormal_pmf_distribution(x_values: NDArray[np.float64], mode: NDArray[np.float64], geometric_standard_deviation: NDArray[np.float64], number_of_particles: NDArray[np.float64]) -> NDArray[np.float64]
```

Compute a lognormal probability mass function (PMF) for given modes.

Each mode contributes bin counts in proportion to its density times
the bin widths. The modes are summed after weighting each to its
requested particle count.

**Parameters**

- `x_values` (`NDArray[np.float64]`) — At least three strictly increasing size points (1D).
- `mode` (`NDArray[np.float64]`) — Array of lognormal mode (scale) values for each mode.
- `geometric_standard_deviation` (`NDArray[np.float64]`) — Array of GSD values for each mode.
- `number_of_particles` (`NDArray[np.float64]`) — Number of particles in each mode.

**Returns**

- (`NDArray[np.float64]`) — 1D array of the total PMF values summed across all modes.

**Raises**

- `ValueError` — If a mode has zero or nonfinite area on the supplied
grid, or the population cannot be represented.

**Examples**

```py title="Example"
import numpy as np
import particula as par
x_vals = np.linspace(1e-9, 1e-6, 100)
par.particles.get_lognormal_pmf_distribution(
    x_values=x_vals,
    mode=np.array([5e-8, 1e-7]),
    geometric_standard_deviation=np.array([1.5, 2.0]),
    number_of_particles=np.array([1e9, 5e9])
)
# Output: [...]
```

> **References**
>
> - [Log-normal Distribution Wikipedia](https://en.wikipedia.org/wiki/Log-normal_distribution)
> - [Probability Mass Function Wikipedia](https://en.wikipedia.org/wiki/Probability_mass_function)
> - [Scipy Lognorm Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lognorm.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L76-L134)

## particula.particles.properties.lognormal_size_distribution.get_lognormal_sample_distribution

*function*

```python
def get_lognormal_sample_distribution(mode: NDArray[np.float64], geometric_standard_deviation: NDArray[np.float64], number_of_particles: NDArray[np.float64], number_of_samples: int, upper_bound: float = np.inf, lower_bound: float = 0) -> NDArray[np.float64]
```

Generate random samples from a lognormal distribution for given modes.

Each mode keeps its share of the sample even when bounds exclude most
of that mode. Draws within a mode follow its lognormal law conditioned
on `lower_bound < size <= upper_bound`. All sizes use the same units.

After assigning the whole part of each mode's sample quota, the largest
fractional remainders receive the remaining slots. Ties follow input
order.

**Parameters**

- `mode` (`NDArray[np.float64]`) — Positive lognormal scales (medians), one per mode.
- `geometric_standard_deviation` (`NDArray[np.float64]`) — Dimensionless GSD above one per mode.
- `number_of_particles` (`NDArray[np.float64]`) — Positive relative particle counts per mode.
- `number_of_samples` (`int`) — Total number of random samples to generate.
- `upper_bound` (`float`) (default: `np.inf`) — Inclusive upper size limit, positive or infinity.
- `lower_bound` (`float`) (default: `0`) — Exclusive lower size limit. Nonpositive values leave the lower tail unrestricted.

**Returns**

- (`NDArray[np.float64]`) — Array of shape `(number_of_samples,)` in input mode order.

**Raises**

- `ValueError` — If the bounds admit no positive finite size, the interval
cannot be resolved in log space, a GSD is at most one, or the
modal counts have no finite positive total. Also raised if a
mode has no positive draws or a bounded draw overflows.

**Examples**

```py title="Example"
import numpy as np
import particula as par
par.particles.get_lognormal_sample_distribution(
    mode=np.array([5e-8, 1e-7]),
    geometric_standard_deviation=np.array([1.5, 2.0]),
    number_of_particles=np.array([1e9, 5e9]),
    number_of_samples=10_000
)
# Output: [...]
```

> **References**
>
> - [Log-normal Distribution Wikipedia](https://en.wikipedia.org/wiki/Log-normal_distribution)
> - [Probability Density Function Wikipedia](https://en.wikipedia.org/wiki/Probability_density_function)
> - [Scipy Lognorm Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lognorm.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L248-L394)
