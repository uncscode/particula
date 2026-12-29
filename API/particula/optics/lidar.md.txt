# particula.optics.lidar

*module*

Single-scattering elastic lidar returns along a layered path.

The range-corrected atmospheric term is β(r) T²(r), with one-way
transmission T from the instrument to range r. See Burton et al. (2025),
Eqs. 1–2, https://doi.org/10.5194/amt-18-6527-2025.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/lidar.py#L1-L1)

## particula.optics.lidar._has_mask

*function*

```python
def _has_mask(values: ArrayLike) -> bool
```

Check nested gate pairs before NumPy can discard masked entries.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/lidar.py#L15-L19)

## particula.optics.lidar._profile_array

*function*

```python
def _profile_array(values: ArrayLike, name: str) -> NDArray[np.float64]
```

Validate observed fields before converting to double precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/lidar.py#L22-L30)

## particula.optics.lidar._sum_gate_returns

*function*

```python
def _sum_gate_returns(backscatter: NDArray[np.float64], path: NDArray[np.float64], half_transmission: NDArray[np.float64]) -> float
```

Sum β × effective path × T² before rounding faint layer returns.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/lidar.py#L33-L54)

## particula.optics.lidar.get_lidar_gate_integral

*function*

```python
def get_lidar_gate_integral(extinction: ArrayLike, backscatter: ArrayLike, layer_edges_m: ArrayLike, gate_bounds_m: ArrayLike) -> NDArray[np.float64]
```

Integrate attenuated differential backscatter over each range gate.

At one wavelength, take both coefficients as constant within each
layer, nearest layer first. At range r the integrand is backscatter
times exp(-2 τ(r)), where τ integrates extinction from zero to r.
Material before and within the gate attenuates the return.

**Parameters**

- `extinction` (`ArrayLike`) — Nonnegative extinction [m⁻¹], shape (layers,).
- `backscatter` (`ArrayLike`) — Nonnegative 180° differential backscatter [m⁻¹ sr⁻¹], shape (layers,). Divide radar-convention PopulationOptics.backscatter by 4π before use.
- `layer_edges_m` (`ArrayLike`) — Strictly increasing ranges [m] from the instrument, starting at zero, shape (layers + 1,) with at least one layer.
- `gate_bounds_m` (`ArrayLike`) — Pairs of near and far ranges [m], shape (gates, 2). Gates must have positive width and lie within the profile. They may overlap and appear in any order.

**Returns**

- (`NDArray[np.float64]`) — Integrals [sr⁻¹], shape (gates,), in input order. Divide each by
- (`NDArray[np.float64]`) — its width [m] for the gate mean [m⁻¹ sr⁻¹]. No geometric spreading,
- (`NDArray[np.float64]`) — instrument response or multiple scattering is included.

**Raises**

- `ValueError` — Inputs are masked, nonfinite, nonreal, outside the
stated domains or shapes, or the calculation overflows.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/lidar.py#L57-L133)
