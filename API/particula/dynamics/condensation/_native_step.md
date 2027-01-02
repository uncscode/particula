# particula.dynamics.condensation._native_step

*module*

Staged native condensation inventories and storage preflight.

Particle changes are per-particle kg. Weights are already representation-aware
number densities, including radius quadrature for PDFs. Gas stays in its full
ordered kg/m3 storage. No helper here mutates caller-owned arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L1-L1)

## particula.dynamics.condensation._native_step.UnderflowCarry

*attribute* · *module attribute*

```python
UnderflowCarry = dict[int, tuple[float, Fraction, Fraction, Fraction]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L238-L238)

## particula.dynamics.condensation._native_step.UnderflowTransfer

*class*

```python
class UnderflowTransfer
```

Check staged transfers when a positive population has zero density.

Keep exact kg totals only for affected boxes. Batches and substeps
share one call's gas balance. Heat belongs to the current step alone.
Gas arrays and heat values follow the mapped target order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L241-L374)

### particula.dynamics.condensation._native_step.UnderflowTransfer.carry

*attribute* · *instance attribute*

```python
carry = {} if carry is None else carry
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L272-L272)

### particula.dynamics.condensation._native_step.UnderflowTransfer.counts

*attribute* · *instance attribute*

```python
counts = particle.population[box]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L266-L266)

### particula.dynamics.condensation._native_step.UnderflowTransfer.gas

*attribute* · *instance attribute*

```python
gas = gas
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L262-L262)

### particula.dynamics.condensation._native_step.UnderflowTransfer.limit

*attribute* · *instance attribute*

```python
limit = self.volume * Fraction(float(np.spacing(0.0))) / 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L260-L260)

### particula.dynamics.condensation._native_step.UnderflowTransfer.missing

*attribute* · *instance attribute*

```python
missing = weights == 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L264-L264)

### particula.dynamics.condensation._native_step.UnderflowTransfer.occupied

*attribute* · *instance attribute*

```python
occupied = np.flatnonzero(particle.population[box] > 0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L265-L265)

### particula.dynamics.condensation._native_step.UnderflowTransfer.previous

*attribute* · *instance attribute*

```python
previous = particle.masses[box].copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L263-L263)

### particula.dynamics.condensation._native_step.UnderflowTransfer.targets

*attribute* · *instance attribute*

```python
targets = targets
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L261-L261)

### particula.dynamics.condensation._native_step.UnderflowTransfer.volume

*attribute* · *instance attribute*

```python
volume = Fraction(float(particle.volume[box]))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L259-L259)

### particula.dynamics.condensation._native_step.UnderflowTransfer.widths

*attribute* · *instance attribute*

```python
widths = None if particle.radius_grid is None else radius_node_widths(particle.radius_grid)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L267-L271)

### particula.dynamics.condensation._native_step.UnderflowTransfer.__init__

*method*

```python
def __init__(particle: ParticleData, box: int, weights: NDArray[np.float64], targets: NDArray[np.intp], gas: NDArray[np.float64] | None, carry: UnderflowCarry | None = None) -> None
```

Capture pre-step counts, including members about to retire.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L249-L272)

### particula.dynamics.condensation._native_step.UnderflowTransfer._change

*method*

```python
def _change(staged: NDArray[np.float64], target: int, indices: NDArray[np.intp]) -> Fraction
```

Sum one group of realized kg changes before rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L310-L342)

### particula.dynamics.condensation._native_step.UnderflowTransfer._check_gas

*method*

```python
def _check_gas(lane: int, staged: float, gain: Fraction, loss: Fraction, ordinary: Fraction) -> None
```

Check the cumulative gas store before publishing this batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L274-L308)

### particula.dynamics.condensation._native_step.UnderflowTransfer.check

*method*

```python
def check(staged: NDArray[np.float64], gas: NDArray[np.float64], heat: NDArray[np.float64] | None = None, *, batch: NDArray[np.intp] | None = None) -> float
```

Check each staged batch and round only the final signed heat in J.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L344-L374)

## particula.dynamics.condensation._native_step._finalize_species

*function*

```python
def _finalize_species(masses: NDArray[np.float64], weights: NDArray[np.float64], proposal: NDArray[np.float64], gas_concentration: float, occupied: NDArray[np.bool_]) -> tuple[NDArray[np.float64], float]
```

Limit evaporation first, then uptake against gas plus actual release.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L377-L415)

## particula.dynamics.condensation._native_step._integer_units

*function*

```python
def _integer_units(values: NDArray[np.float64]) -> tuple[NDArray[np.object_], int]
```

Express finite float64 values as integers times a common power of two.

Each binary mantissa fits in 53 bits. Convert to Python integers before
alignment so shifts, products and reductions retain every bit, including
for subnormal counts. Only the reduced totals need Fraction arithmetic.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L221-L233)

## particula.dynamics.condensation._native_step._weighted_sum

*function*

```python
def _weighted_sum(values: NDArray[np.float64], weights: NDArray[np.float64]) -> float
```

Sum species inventory independently of cancellation/reduction order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L165-L181)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L198-L218)

## particula.dynamics.condensation._native_step.finalize_native_transfer

*function*

```python
def finalize_native_transfer(masses: NDArray[np.float64], weights: NDArray[np.float64], gas_concentration: NDArray[np.float64], proposal: NDArray[np.float64], sources: NDArray[np.intp], targets: NDArray[np.intp], *, occupied: NDArray[np.bool_] | None = None, residual: NDArray[np.float64] | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Return staged particle/gas states for a validated explicit lane map.

Each proposal is per-particle mass change in kg, already multiplied by
its local timestep. Unoccupied nodes, unmapped particle material, and all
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
- `occupied` (`NDArray[np.bool_] | None`) (default: `None`) — Nodes with positive population before volume normalization. Defaults to positive weights for standalone inventory calculations.
- `residual` (`NDArray[np.float64] | None`) (default: `None`) — Optional private gas roundoff scratch (kg/m³), updated in place in full gas order across batches and substeps.

**Returns**

- (`NDArray[np.float64]`) — Fresh particle masses and full gas concentration. The caller decides
- (`NDArray[np.float64]`) — whether to commit gas changes or retain its prescribed reservoir.

**Raises**

- `ValueError` — If proposals have invalid shape/values or a transfer cannot
be represented conservatively with finite floating-point storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L418-L479)

## particula.dynamics.condensation._native_step.gas_limit

*function*

```python
def gas_limit(gas, residual, index)
```

Bound uptake by the available gas rounded toward zero (kg/m³).

Rates use the nearest stored concentration. A negative residual means
that concentration rounded up, so its predecessor is the largest
representable debit the reservoir can supply.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L184-L195)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L99-L149)

## particula.dynamics.condensation._native_step.retire_evaporated_slots

*function*

```python
def retire_evaporated_slots(particle: ParticleData) -> None
```

Release fully evaporated resolved slots after inventory accounting.

The particle no longer exists: clear its count and charge, preserving
fixed storage and every surviving particle. No gas-phase charge model is
implied. Density-grid populations retain their prescribed bin semantics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L152-L162)

## particula.dynamics.condensation._native_step.validate_bin_mass

*function*

```python
def validate_bin_mass(masses: NDArray[np.float64], population: NDArray[np.float64]) -> None
```

Require material in every occupied bin before evaluating or committing.

Prescribed counts and PDF ordinates cannot retire with the last material.
Check all materials together so even a small unmapped core survives.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L84-L96)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L32-L81)

## particula.dynamics.condensation._native_step.validate_native_time_step

*function*

```python
def validate_native_time_step(time_step: float) -> None
```

Require a finite scalar duration, excluding Boolean control values.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_native_step.py#L21-L29)
