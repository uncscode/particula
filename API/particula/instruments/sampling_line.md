# particula.instruments.sampling_line

*module*

Concentration ratios for a head-on inlet and a straight sampling tube.

Multiply the applicable factors at each particle size before summing over
sizes. This approximation ignores interactions between loss mechanisms.
The tube models assume a uniform entering concentration, a fully developed
parabolic velocity profile and absorbing walls. Check Reynolds number < 2000
separately with the fluid properties and tube geometry. Fit bounds are
inclusive float64 values. Wider inputs are checked before narrowing.

See von der Weiden et al. (2009), doi:10.5194/amt-2-479-2009, pp. 481–484,
Eqs. 2–5, 12, 20 and 24. Diffusion follows Gormley and Kennedy as given
in Fuks (1968 translation), DTIC AD0682062, pp. 81–82, Eqs. 5.2–5.3 and
Table 3.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_line.py#L1-L1)

## particula.instruments.sampling_line._inlet_inputs

*function*

```python
def _inlet_inputs(stokes_number: ArrayLike, wind_speed: ArrayLike, tube_speed: ArrayLike, fit: str, stokes_range: tuple[float, float], speed_range: tuple[float, float]) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Reject extrapolation of either independent variable of a fit.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_line.py#L48-L70)

## particula.instruments.sampling_line._input

*function*

```python
def _input(value: ArrayLike, name: str, *, allow_zero: bool = False) -> NDArray[np.floating]
```

Check each input before broadcasting, including for empty results.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_line.py#L32-L45)

## particula.instruments.sampling_line._masked

*function*

```python
def _masked(value: ArrayLike) -> bool
```

Detect missing data before conversion can expose the backing values.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_line.py#L23-L29)

## particula.instruments.sampling_line._transport_number

*function*

```python
def _transport_number(rate: NDArray[np.floating], length: NDArray[np.floating], scale: NDArray[np.floating], speed: float | NDArray[np.floating], coefficient: float) -> NDArray[np.float64]
```

Form coefficient * rate * length / (scale * speed) without overflow.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_line.py#L142-L158)

## particula.instruments.sampling_line.get_inlet_aspiration_ratio

*function*

```python
def get_inlet_aspiration_ratio(stokes_number: ArrayLike, wind_speed: ArrayLike, tube_speed: ArrayLike) -> float | NDArray[np.float64]
```

Compute the concentration at a thin-walled opening relative to ambient.

Use a head-on inlet with outer/inner diameter < 1.1. The Belyaev–Levin
fit (von der Weiden et al., Eq. 5) allows enrichment when the wind
outruns the suction. The wind/tube speed ratio must be in [0.17, 5.6].

**Parameters**

- `stokes_number` (`ArrayLike`) — Slip-corrected relaxation time (s) times wind speed divided by inner diameter (m), dimensionless, in [0.05, 2.03].
- `wind_speed` (`ArrayLike`) — Positive free-stream speed (m/s).
- `tube_speed` (`ArrayLike`) — Positive mean air speed in the tube (m/s).

**Returns**

- (`float | NDArray[np.float64]`) — Dimensionless ratio as a float or NumPy broadcast array.

**Raises**

- `ValueError` — Nonfinite, nonreal, masked, incompatible or out-of-range
inputs, including any element outside either fit interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_line.py#L73-L105)

## particula.instruments.sampling_line.get_inlet_entry_ratio

*function*

```python
def get_inlet_entry_ratio(stokes_number: ArrayLike, wind_speed: ArrayLike, tube_speed: ArrayLike) -> float | NDArray[np.float64]
```

Compute the fraction surviving inertia just inside a head-on inlet.

Use a thin wall (outer/inner diameter < 1.1) and a wind/tube speed
ratio in [1, 10]. This Liu et al. fit (von der Weiden et al., Eq. 12)
excludes aspiration. Below its Stokes range it can exceed unity.
The lower speed bound is exact. For isokinetic sampling, pass the same
speed twice to avoid roundoff from a separate flow conversion.

**Parameters**

- `stokes_number` (`ArrayLike`) — Slip-corrected relaxation time (s) times wind speed divided by inner diameter (m), dimensionless, in [0.01, 100].
- `wind_speed` (`ArrayLike`) — Positive free-stream speed (m/s).
- `tube_speed` (`ArrayLike`) — Positive mean air speed in the tube (m/s).

**Returns**

- (`float | NDArray[np.float64]`) — Dimensionless ratio as a float or NumPy broadcast array.

**Raises**

- `ValueError` — Nonfinite, nonreal, masked, incompatible or out-of-range
inputs, including any element outside either fit interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_line.py#L108-L139)

## particula.instruments.sampling_line.get_tube_diffusion_ratio

*function*

```python
def get_tube_diffusion_ratio(diffusivity: ArrayLike, tube_length: ArrayLike, volumetric_flow: ArrayLike) -> float | NDArray[np.float64]
```

Compute diffusion penetration in a round laminar tube (Re < 2000).

Use the full undisturbed length once. Splitting it would reset the
radial distribution. At fixed actual flow the diameter cancels.
The two Gormley–Kennedy approximations switch at ξ = πDL/Q = 0.02,
with a downward step of about 0.0028.

**Parameters**

- `diffusivity` (`ArrayLike`) — Nonnegative particle diffusion coefficient D (m²/s).
- `tube_length` (`ArrayLike`) — Nonnegative length L (m).
- `volumetric_flow` (`ArrayLike`) — Positive actual volume flow Q (m³/s).

**Returns**

- (`float | NDArray[np.float64]`) — Dimensionless outlet/inlet ratio as a float or NumPy broadcast array.

**Raises**

- `ValueError` — Nonfinite, nonreal, masked, incompatible or out-of-range
inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_line.py#L198-L241)

## particula.instruments.sampling_line.get_tube_settling_ratio

*function*

```python
def get_tube_settling_ratio(settling_speed: ArrayLike, tube_length: ArrayLike, tube_diameter: ArrayLike, tube_speed: ArrayLike) -> float | NDArray[np.float64]
```

Compute settling penetration in a horizontal round laminar tube.

Check Re < 2000 before use. For fall number ε = 3wL/(4dU) at or
above one, no particles survive (von der Weiden et al., Eq. 24).

**Parameters**

- `settling_speed` (`ArrayLike`) — Nonnegative downward terminal speed w (m/s).
- `tube_length` (`ArrayLike`) — Nonnegative horizontal length L (m).
- `tube_diameter` (`ArrayLike`) — Positive inner diameter d (m).
- `tube_speed` (`ArrayLike`) — Positive mean air speed U (m/s).

**Returns**

- (`float | NDArray[np.float64]`) — Dimensionless outlet/inlet ratio as a float or NumPy broadcast array.

**Raises**

- `ValueError` — Nonfinite, nonreal, masked, incompatible or out-of-range
inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_line.py#L161-L195)
