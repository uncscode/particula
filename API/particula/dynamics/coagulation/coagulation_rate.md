# particula.dynamics.coagulation.coagulation_rate

*module*

Coagulation rate calculations for particle populations.

This module defines discrete and continuous ways (via summation or
integration) to compute the gain and loss terms in coagulation
processes. Each function isolates specific calculation details,
allowing for easier testing and flexibility in usage.

The discrete functions use a supplied kernel. See Norris (1999), Sections
1–2, for the pair balance and Shima et al. (2009), Appendix B, for the
continuous collision term.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L1-L1)

## particula.dynamics.coagulation.coagulation_rate._CONTRACTION

*attribute* · *module attribute*

```python
_CONTRACTION = 'coagulation.discrete.loss.contraction'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L26-L26)

## particula.dynamics.coagulation.coagulation_rate._GAIN

*attribute* · *module attribute*

```python
_GAIN = 'coagulation.discrete.gain.spline'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L25-L25)

## particula.dynamics.coagulation.coagulation_rate._OUTER

*attribute* · *module attribute*

```python
_OUTER = 'coagulation.discrete.loss.outer'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L27-L27)

## particula.dynamics.coagulation.coagulation_rate._PAIR_BATCH_SIZE

*attribute* · *module attribute*

```python
_PAIR_BATCH_SIZE = 32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L28-L28)

## particula.dynamics.coagulation.coagulation_rate._native_gain

*attribute* · *module attribute*

```python
_native_gain = get_coagulation_gain_rate_discrete
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L389-L389)

## particula.dynamics.coagulation.coagulation_rate._native_loss

*attribute* · *module attribute*

```python
_native_loss = get_coagulation_loss_rate_discrete
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L390-L390)

## particula.dynamics.coagulation.coagulation_rate._check_number_balance

*function*

```python
def _check_number_balance(gain: NDArray[np.float64], concentration: NDArray[np.float64], kernel: NDArray[np.float64], distribution: str) -> None
```

Compare integrated births and ordered pair losses in m⁻³ s⁻¹.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L276-L314)

## particula.dynamics.coagulation.coagulation_rate._gain_per_radius

*function*

```python
def _gain_per_radius(radius: NDArray[np.float64], concentration: NDArray[np.float64], kernel: NDArray[np.float64]) -> NDArray[np.float64]
```

Integrate over represented parent pairs once, returning m⁻⁴ s⁻¹.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L317-L384)

## particula.dynamics.coagulation.coagulation_rate._record_rate

*function*

```python
def _record_rate(scope, concentration, kernel, result)
```

Admit only a nonempty finite result with one rate per bin.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L31-L47)

## particula.dynamics.coagulation.coagulation_rate._scaled_pair_rates

*function*

```python
def _scaled_pair_rates(left, right, weight)
```

Round exceptional pair rates at the float64 range limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L158-L189)

## particula.dynamics.coagulation.coagulation_rate._weighted_pairs

*function*

```python
def _weighted_pairs(left, right, kernel)
```

Return ordered collision rates Kᵢⱼ Nᵢ Nⱼ [m⁻³ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L122-L155)

## particula.dynamics.coagulation.coagulation_rate.get_coagulation_gain_rate_continuous

*function*

```python
def get_coagulation_gain_rate_continuous(radius: Union[float, NDArray[np.float64]], concentration: Union[float, NDArray[np.float64]], kernel: NDArray[np.float64]) -> Union[float, NDArray[np.float64]]
```

Calculate the coagulation gain rate via continuous integration.

For product radius r, integrate K(x, y) n(x) n(y) r²/y² over the
smaller parent radius r_min ≤ x ≤ r/∛2, where y = (r³ − x³)^(1/3).
Use input nodes where one uniform panel can skip both intervals
adjacent to a parent node. The gain is zero when the integration
interval is empty or has zero length. At the largest product radius
the partner lies below the upper cutoff, so gain can be positive.

A sharp change across a short radius interval can make the cubic
spline overestimate births. With trapezoidal widths w and number
densities N = w n, integrated births must not exceed the removal
rate Nᵀ K N. This global check rules out a net number source. It
does not enforce one birth per collision or mass conservation.
Check both number and material under grid refinement.

**Parameters**

- `radius` (`Union[float, NDArray[np.float64]]`) — Increasing positive radius nodes [m], shape (n,), n ≥ 4.
- `concentration` (`Union[float, NDArray[np.float64]]`) — Number density per radius [m⁻⁴], shape (n,).
- `kernel` (`NDArray[np.float64]`) — Symmetric pair kernel [m³/s], shape (n, n).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Approximate births per unit radius [m⁻⁴ s⁻¹], shape (n,).

**Raises**

- `ValueError` — If the number balance overflows or integrated births
exceed total parent loss. A CPU coagulation substep rejects
this proposal before updating any box.

**Examples**

```py
import numpy as np
import particula as par

r = np.array([1e-7, 2e-7, 3e-7, 4e-7])
conc = np.array([1.0, 0.5, 0.2, 0.1])
kern = np.ones((4, 4)) * 1e-9

gain_cont = par.dynamics.get_coagulation_gain_rate_continuous(
    r, conc, kern
)
print(gain_cont)
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Chapter 13, Equation 13.61.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L463-L527)

## particula.dynamics.coagulation.coagulation_rate.get_coagulation_gain_rate_discrete

*function*

```python
def get_coagulation_gain_rate_discrete(radius: Union[float, NDArray[np.float64]], concentration: Union[float, NDArray[np.float64]], kernel: NDArray[np.float64]) -> Union[float, NDArray[np.float64]]
```

Calculate the coagulation gain rate (using a quasi-continuous approach).

Convert per-bin number to density per radius using arithmetic midpoint
edges bounded by the first and last nodes (trapezoidal weights).
For product radius r and smaller parent x, the other
radius is y = (r³ − x³)^(1/3). Integrate the nonnegative part of the
cubic pair-density spline times r²/y² over r_min ≤ x ≤ r/∛2 using
trapezoids refined on the input grid. Products at or below ∛2 times
the first radius have zero gain. Restore the bin width afterward.
The last bin samples births from the reconstructed density just
inside the cutoff. Its parents are not point masses at the nodes.

**Parameters**

- `radius` (`Union[float, NDArray[np.float64]]`) — Increasing positive radius nodes [m], shape (n,), n ≥ 4.
- `concentration` (`Union[float, NDArray[np.float64]]`) — Number concentrations per bin [m⁻³], shape (n,).
- `kernel` (`NDArray[np.float64]`) — Symmetric pair kernel [m³/s], shape (n, n).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Approximate births per bin [m⁻³ s⁻¹], shape (n,).

**Raises**

- `ValueError` — If fewer than four radius nodes are supplied, the
number balance overflows, or integrated births exceed the
total discrete parent loss.

**Examples**

```py
import numpy as np
import particula as par

r = np.array([1e-7, 2e-7, 3e-7, 4e-7])
conc = np.array([1.0, 0.5, 0.2, 0.1])
kern = np.ones((4, 4)) * 1e-9

gain_val = par.dynamics.get_coagulation_gain_rate_discrete(
    r, conc, kern
)
print(gain_val)
```

> **References**
>
> - Norris (1999), Section 2, operator preceding Eq. (2.1).
>   https://doi.org/10.1214/aoap/1029962598
> - Shima et al. (2009), Appendix B, collision term following
>   Eq. (26). https://arxiv.org/pdf/physics/0701103

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L192-L273)

## particula.dynamics.coagulation.coagulation_rate.get_coagulation_loss_rate_continuous

*function*

```python
def get_coagulation_loss_rate_continuous(radius: Union[float, NDArray[np.float64]], concentration: Union[float, NDArray[np.float64]], kernel: NDArray[np.float64], *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Calculate the coagulation loss rate via continuous integration.

This method integrates the product of kernel and concentration over
the radius grid. The equation is:

- loss_rate(r) = concentration(r) × ∫ kernel(r, r') × concentration(r') dr'

**Parameters**

- `radius` (`Union[float, NDArray[np.float64]]`) — The particle radius array [m].
- `concentration` (`Union[float, NDArray[np.float64]]`) — The particle distribution.
- `kernel` (`NDArray[np.float64]`) — Coagulation kernel matrix (NDArray[np.float64]).
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, uses trapezoidal quadrature weights with matrix-vector contraction) or ``"reference"`` (original 2D trapezoid array evaluation).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The coagulation loss rate.

**Examples**

```py
import numpy as np
import particula as par

r = np.array([1e-7, 2e-7, 3e-7])
conc = np.array([1.0, 0.5, 0.2])
kern = np.ones((3, 3)) * 1e-9

loss_cont = par.dynamics.get_coagulation_loss_rate_continuous(
    r, conc, kern
)
print(loss_cont)
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Chapter 13, Equation 13.61.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L393-L460)

## particula.dynamics.coagulation.coagulation_rate.get_coagulation_loss_rate_discrete

*function*

```python
def get_coagulation_loss_rate_discrete(concentration: Union[float, NDArray[np.float64]], kernel: NDArray[np.float64], *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Calculate the coagulation loss rate via a discrete summation approach.

For bin j return Lⱼ = Nⱼ Σᵢ Kᵢⱼ Nᵢ. Each self-collision removes two
parents, so the removal rate has no factor of one half.
If the reference product Nᵢ Nⱼ underflows or overflows, combine the
binary exponents of all three factors before restoring the scale.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Number concentrations N per bin [m⁻³], shape (n,).
- `kernel` (`NDArray[np.float64]`) — Symmetric pair kernel K [m³/s], shape (n, n).
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, uses matrix-vector contraction without allocating an outer-product matrix) or ``"reference"`` (original outer-product summation).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Loss magnitudes per bin [m⁻³ s⁻¹], shape (n,).

**Examples**

```py
import numpy as np
import particula as par

conc = np.array([1.0, 2.0, 3.0])
kern = np.ones((3, 3))
loss = par.dynamics.get_coagulation_loss_rate_discrete(conc, kern)
print(loss)
# [ 6. 12. 18.]
```

> **References**
>
> - Norris (1999), Section 1, discrete loss term, manuscript p. 2.
>   https://arxiv.org/pdf/math/9801145#page=2

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L50-L119)
