# particula.instruments.coincidence

*module*

Coincidence of independent arrivals at an extending particle counter.

Each arrival restarts the dead time, even if the counter misses it. For the
Poisson model and Lambert W inversion see Collins, Dick and Romay (2013),
Aerosol Science and Technology 47, 177–182, doi:10.1080/02786826.2012.737049.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/coincidence.py#L1-L1)

## particula.instruments.coincidence._counter_inputs

*function*

```python
def _counter_inputs(rate: ArrayLike, pulse_time: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Validate each input before broadcasting, even for empty outputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/coincidence.py#L17-L29)

## particula.instruments.coincidence._peak_rate

*function*

```python
def _peak_rate(duration: NDArray[np.float64], recorded: NDArray[np.float64]) -> NDArray[np.float64]
```

Round exp(−1)/t only once where rounding can change the branch.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/coincidence.py#L32-L49)

## particula.instruments.coincidence.get_coincidence_corrected_rate

*function*

```python
def get_coincidence_corrected_rate(recorded_rate: ArrayLike, pulse_time: ArrayLike) -> float | NDArray[np.float64]
```

Recover the lower true rate for an extending (paralyzable) counter.

Assume independent Poisson arrivals at a steady rate λ with λt ≤ 1.
For a positive recorded rate m below 1/(et), two true rates are possible.
The principal Lambert W solution −W₀(−mt)/t selects the smaller one.
At the peak the unique solution is 1/t. Above it no solution exists.
Use raw pulses only. Never apply this correction to a concentration
that the instrument has already corrected for live time.

**Parameters**

- `recorded_rate` (`ArrayLike`) — Finite nonnegative raw pulse rate m (s⁻¹).
- `pulse_time` (`ArrayLike`) — Finite positive effective dead time t (s) for the chosen pulse threshold. Must broadcast with recorded_rate.

**Returns**

- (`float | NDArray[np.float64]`) — True rate (s⁻¹) on the rising branch as a scalar or broadcast array.

**Raises**

- `ValueError` — Inputs are complex, outside their domains or incompatible
for broadcasting, a rate exceeds the peak, or the corrected
rate exceeds the floating-point range.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/coincidence.py#L93-L136)

## particula.instruments.coincidence.get_coincidence_recorded_rate

*function*

```python
def get_coincidence_recorded_rate(true_rate: ArrayLike, pulse_time: ArrayLike) -> float | NDArray[np.float64]
```

Predict the raw pulse rate of an extending (paralyzable) counter.

For independent Poisson arrivals at a steady rate λ, a pulse is recorded
only after a gap of at least t seconds. The mean rate λ exp(−λt) falls
again above λ = 1/t. Keep raw pulses separate from a live-time-corrected
concentration reported by the same instrument. Never correct it twice.

**Parameters**

- `true_rate` (`ArrayLike`) — Finite nonnegative arrival rate (s⁻¹) before coincidence, e.g. one detector's expected rate from get_counter_response.
- `pulse_time` (`ArrayLike`) — Finite positive effective dead time t (s) for the chosen pulse threshold. Must broadcast with true_rate.

**Returns**

- (`float | NDArray[np.float64]`) — Expected recorded rate (s⁻¹) as a scalar or broadcast array.

**Raises**

- `ValueError` — Inputs are complex, outside their domains or incompatible
for broadcasting.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/coincidence.py#L52-L90)
