# particula.dynamics.condensation._native_step

*module*

Staged native condensation inventories and storage preflight.

Particle changes are per-particle kg. Weights are already representation-aware
number densities, including radius quadrature for PDFs. Gas stays in its full
ordered kg/m3 storage. No helper here mutates caller-owned arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L1-L1)

## particula.dynamics.condensation._native_step._finalize_species

*function*

```python
def _finalize_species(masses: NDArray[np.float64], weights: NDArray[np.float64], proposal: NDArray[np.float64], gas_concentration: float) -> tuple[NDArray[np.float64], float]
```

Limit evaporation first, then uptake against gas plus actual release.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L219-L256)

## particula.dynamics.condensation._native_step._weighted_sum

*function*

```python
def _weighted_sum(values: NDArray[np.float64], weights: NDArray[np.float64]) -> float
```

Sum species inventory independently of cancellation/reduction order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L163-L179)

## particula.dynamics.condensation._native_step.debit_gas

*function*

```python
def debit_gas(gas, transferred, residual, index)
```

Apply realized uptake (kg/m³) and carry gas roundoff within one call.

Debit the stored gas, not the conservative bound used for limiting.
Recover its rounding error by reconstructing both operands (TwoSum),
including when evaporation exceeds the initial gas. Fold in the prior
residual and retain only what the corrected concentration cannot store.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L196-L216)

## particula.dynamics.condensation._native_step.finalize_native_transfer

*function*

```python
def finalize_native_transfer(masses: NDArray[np.float64], weights: NDArray[np.float64], gas_concentration: NDArray[np.float64], proposal: NDArray[np.float64], sources: NDArray[np.intp], targets: NDArray[np.intp], *, residual: NDArray[np.float64] | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Return staged particle/gas states for a validated explicit lane map.

Each proposal is per-particle mass change in kg, already multiplied by
its local timestep. Zero-weight nodes, unmapped particle material, and all
unmapped gas remain unchanged. Actual per-particle evaporation is clipped
before its release is made available to uptake. This avoids crediting a
request to evaporate more mass than a particle owns.

**Parameters**

- `masses` (`NDArray[np.float64]`) — Validated nonnegative particle masses, shape (nodes, species).
- `weights` (`NDArray[np.float64]`) — Validated inventory density per node, shape (nodes,).
- `gas_concentration` (`NDArray[np.float64]`) — Validated full ordered gas concentration, kg/m3.
- `proposal` (`NDArray[np.float64]`) — Finite per-particle changes with exactly the mass-array shape.
- `sources` (`NDArray[np.intp]`) — Participating full-gas indices from native state admission.
- `targets` (`NDArray[np.intp]`) — Matching unique particle indices from native state admission.
- `residual` (`NDArray[np.float64] | None`) (default: `None`) — Optional private gas roundoff scratch (kg/m³), updated in place in full gas order across batches and substeps.

**Returns**

- (`NDArray[np.float64]`) — Fresh particle masses and full gas concentration. The caller decides
- (`NDArray[np.float64]`) — whether to commit gas changes or retain its prescribed reservoir.

**Raises**

- `ValueError` — If proposals have invalid shape/values or a transfer cannot
be represented conservatively with finite floating-point storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L259-L314)

## particula.dynamics.condensation._native_step.gas_limit

*function*

```python
def gas_limit(gas, residual, index)
```

Bound uptake by the available gas rounded toward zero (kg/m³).

Rates use the nearest stored concentration. A negative residual means
that concentration rounded up, so its predecessor is the largest
representable debit the reservoir can supply.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L182-L193)

## particula.dynamics.condensation._native_step.move_empty_pdf_pivots

*function*

```python
def move_empty_pdf_pivots(particle: ParticleData, staged: NDArray[np.float64], box: int = 0) -> None
```

Extend the occupied volume map across gaps in one staged PDF box.

For one material, mass (kg) is proportional to material volume. Preserve
each interior empty node's fractional distance between occupied pivots.
This affine map preserves order for ordered endpoints and assigns no
inventory. Never extrapolate beyond them or repair invalid input.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L97-L147)

## particula.dynamics.condensation._native_step.retire_evaporated_slots

*function*

```python
def retire_evaporated_slots(particle: ParticleData) -> None
```

Release fully evaporated resolved slots after inventory accounting.

The particle no longer exists: clear its count and charge, preserving
fixed storage and every surviving particle. No gas-phase charge model is
implied. Density-grid populations retain their prescribed bin semantics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L150-L160)

## particula.dynamics.condensation._native_step.validate_bin_mass

*function*

```python
def validate_bin_mass(masses: NDArray[np.float64], population: NDArray[np.float64]) -> None
```

Require material in every occupied bin before evaluating or committing.

Prescribed counts and PDF ordinates cannot retire with the last material.
Check all materials together so even a small unmapped core survives.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L82-L94)

## particula.dynamics.condensation._native_step.validate_native_step_storage

*function*

```python
def validate_native_step_storage(particle: ParticleData, gas: GasData, update_gases: bool) -> None
```

Check the storage touched by a native condensation step.

**Parameters**

- `particle` (`ParticleData`) — CPU particle state whose mass array will be updated.
- `gas` (`GasData`) — CPU gas state providing concentration and protected material fields.
- `update_gases` (`bool`) — Whether gas concentration is also a write destination.

**Raises**

- `ValueError` — A write destination is read-only or aliases another field.
- `NotImplementedError` — Condensation on statistical storage is
unsupported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L30-L79)

## particula.dynamics.condensation._native_step.validate_native_time_step

*function*

```python
def validate_native_time_step(time_step: float) -> None
```

Require a finite scalar duration, excluding Boolean control values.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L19-L27)
