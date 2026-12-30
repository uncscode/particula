# particula.particles.properties.kappa_kohler_peak

*module*

Critical saturation ratio and wet diameter for a constant-κ seed.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/kappa_kohler_peak.py#L1-L1)

## particula.particles.properties.kappa_kohler_peak._forward_maximum

*function*

```python
def _forward_maximum(kappa, kelvin_ratio)
```

Compare both possible maxima of the constant-κ curve.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/kappa_kohler_peak.py#L73-L107)

## particula.particles.properties.kappa_kohler_peak._forward_peak

*function*

```python
def _forward_peak(left, right, log_kappa, kelvin_ratio)
```

Return log saturation and wet/dry diameter at a candidate maximum.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/kappa_kohler_peak.py#L14-L35)

## particula.particles.properties.kappa_kohler_peak._precise_maximum

*function*

```python
def _precise_maximum(kappa, dry, length)
```

Resolve ambiguous peak ordering and float64 representation limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/kappa_kohler_peak.py#L38-L70)

## particula.particles.properties.kappa_kohler_peak.get_kappa_kohler_critical_saturation_ratio

*function*

```python
def get_kappa_kohler_critical_saturation_ratio(kappa: ArrayLike, dry_diameter: ArrayLike, kelvin_diameter: ArrayLike) -> tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]
```

Find the global maximum of the equilibrium κ-Köhler curve.

**Parameters**

- `kappa` (`ArrayLike`) — Dimensionless nonnegative hygroscopicity, constant during growth.
- `dry_diameter` (`ArrayLike`) — Positive volume-equivalent dry particle diameter in m.
- `kelvin_diameter` (`ArrayLike`) — Positive diameter-basis Kelvin length in m, twice the Kelvin radius. Surface tension stays constant during growth.

**Returns**

- (`tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]`) — Critical saturation ratio over flat water and critical wet diameter
- (`tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]`) — in m, as two floats or two float64 arrays with the NumPy broadcast
- (`tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]`) — shape. For zero κ the ratio is exp(A / dry_diameter) at the dry
- (`tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]`) — diameter, where A is the Kelvin diameter. Near unity, rounding the
- (`tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]`) — ratio to float64 limits the precision of the inferred supersaturation.
- (`tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]`) — For large κ, the wet diameter can jump when two peaks exchange order.

**Raises**

- `ValueError` — For nonfinite, incompatible or out-of-domain inputs.
- `FloatingPointError` — If the peak ratio cannot be represented as a
finite float64 above one or the wet diameter overflows.

**Examples**

Convert the ratio to percent supersaturation for a 100 nm seed.

```pycon
>>> from particula.particles import get_kelvin_radius
>>> length = 2 * get_kelvin_radius(0.072, 997, 0.01801528, 298.15)
>>> ratio, wet = get_kappa_kohler_critical_saturation_ratio(
...     0.61, 100e-9, length
... )
>>> print(f"{100 * (ratio - 1):.5f}% at {wet * 1e9:.2f} nm")
0.14994% at 934.46 nm
```

> **References**
>
> Petters and Kreidenweis (2007), Eq. 6, doi:10.5194/acp-7-1961-2007.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/kappa_kohler_peak.py#L110-L196)
