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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L182-L193)

## particula.particles.properties.lognormal_size_distribution._log_ratio

*function*

```python
def _log_ratio(value: float, scale: float) -> float
```

Avoid both cancellation near the scale and overflow far from it.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L445-L451)

## particula.particles.properties.lognormal_size_distribution._lognormal_grid_distribution

*function*

```python
def _lognormal_grid_distribution(x_values: NDArray[np.float64], mode: NDArray[np.float64], geometric_standard_deviation: NDArray[np.float64], number_of_particles: NDArray[np.float64], *, discrete: bool, volume: float | None = None) -> NDArray[np.float64]
```

Normalize each column before mixing modes.

When the factory supplies represented counts and an air volume in m³,
also check each mode after conversion back to number density.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L196-L290)

## particula.particles.properties.lognormal_size_distribution._sample_bounded_mode

*function*

```python
def _sample_bounded_mode(scale: float, width: float, lower_bound: float, upper_bound: float, count: int) -> NDArray[np.float64]
```

Draw offsets from the median or the nearest end of a distant tail.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L454-L487)

## particula.particles.properties.lognormal_size_distribution._sample_normal_offsets

*function*

```python
def _sample_normal_offsets(tail: float, span: float, count: int) -> NDArray[np.float64]
```

Draw inward distances from the endpoint nearest the normal mean.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L490-L517)

## particula.particles.properties.lognormal_size_distribution._sample_unbounded_modes

*function*

```python
def _sample_unbounded_modes(mode: NDArray[np.float64], geometric_standard_deviation: NDArray[np.float64], number_of_samples: int, sample_counts: NDArray[np.int_]) -> NDArray[np.float64]
```

Preserve the seeded draw matrix used for resolved initialization.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L520-L545)

## particula.particles.properties.lognormal_size_distribution.get_lognormal_pdf_distribution

*function*

```python
def get_lognormal_pdf_distribution(x_values: NDArray[np.float64], mode: NDArray[np.float64], geometric_standard_deviation: NDArray[np.float64], number_of_particles: NDArray[np.float64]) -> NDArray[np.float64]
```

Compute the lognormal particle number per unit size (PDF).

Each mode integrates to its full `number_of_particles` entry on
`x_values`, even if the grid captures only a tail. To estimate the
number below a size cut, use a grid that spans and resolves every
mode and includes the cut as a grid point. Then integrate the
returned density up to and including that point.

For mode $i$, let $N_i$ be its requested number, $m_i$ its median
and $s_i$ the natural log of its geometric standard deviation (GSD).
The lognormal density for $x>0$ is

$$
f_i(x) = \frac{\exp[-\ln^2(x/m_i)/(2s_i^2)]}{x s_i \sqrt{2\pi}}.
$$

With $f_i(0)=0$ and $T_x$ the trapezoidal integral over `x_values`,
the returned density at grid point $x_j$ is

$$
\mathrm{PDF}(x_j) = \sum_i N_i \frac{f_i(x_j)}{T_x(f_i)}.
$$

The density $f_i$ peaks below the median at $m_i\exp(-s_i^2)$.
For a median of 1 µm and a GSD of 2, the peak is at 0.62 µm.

**Parameters**

- `x_values` (`NDArray[np.float64]`) — At least two strictly increasing nonnegative sizes (1D).
- `mode` (`NDArray[np.float64]`) — Positive median sizes (SciPy's `scale`) in the units of `x_values`.
- `geometric_standard_deviation` (`NDArray[np.float64]`) — GSD greater than one for each mode.
- `number_of_particles` (`NDArray[np.float64]`) — Positive number of particles per mode.

**Returns**

- (`NDArray[np.float64]`) — Particles per unit size at each point in `x_values` (1D).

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L18-L98)

## particula.particles.properties.lognormal_size_distribution.get_lognormal_pmf_distribution

*function*

```python
def get_lognormal_pmf_distribution(x_values: NDArray[np.float64], mode: NDArray[np.float64], geometric_standard_deviation: NDArray[np.float64], number_of_particles: NDArray[np.float64]) -> NDArray[np.float64]
```

Compute lognormal particle counts per size bin (PMF).

Each mode's bin counts sum to its full `number_of_particles` entry
on `x_values`, even if the grid captures only a tail. To estimate
the number below a size cut, use a grid that spans and resolves every
mode and includes the cut as a grid point. Then sum the bin counts
where `x_values` is strictly below the cut.

For mode $i$, let $N_i$ be its requested number and $f_i$ its
lognormal density with median $m_i$ and SciPy shape parameter
$s_i=\ln(\mathrm{GSD}_i)$, where GSD is the geometric standard
deviation. For grid points $x_1,\ldots,x_n$, use forward
widths $w_j=x_{j+1}-x_j$ for $j<n$ and extrapolate the last width
as $w_n=w_{n-1}^2/w_{n-2}$. Each mode is normalized by the sum of
its width-weighted densities over all bins.

$$
\mathrm{PMF}_j = \sum_i N_i
\frac{f_i(x_j) w_j}{\sum_{k=1}^n f_i(x_k) w_k}.
$$

The density $f_i$ peaks below the median at $m_i\exp(-s_i^2)$.
For a median of 1 µm and a GSD of 2, the peak is at 0.62 µm.

**Parameters**

- `x_values` (`NDArray[np.float64]`) — At least three strictly increasing nonnegative sizes (1D).
- `mode` (`NDArray[np.float64]`) — Positive median sizes (SciPy's `scale`) in the units of `x_values`.
- `geometric_standard_deviation` (`NDArray[np.float64]`) — GSD greater than one for each mode.
- `number_of_particles` (`NDArray[np.float64]`) — Positive number of particles per mode.

**Returns**

- (`NDArray[np.float64]`) — Particle counts for the bins at each point in `x_values` (1D).

**Raises**

- `ValueError` — If a mode's density has zero or nonfinite trapezoidal
area on the grid, or the population cannot be represented.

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L101-L179)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/lognormal_size_distribution.py#L293-L442)
