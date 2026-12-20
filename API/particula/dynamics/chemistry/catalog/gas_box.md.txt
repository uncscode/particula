# particula.dynamics.chemistry.catalog.gas_box

*module*

Prescribed gas inventories and signed external exchange in one CPU box.

For a maintained species i, the chemical replacement is -sum_r S_ir xi_r,
where S is the intact products-minus-reactants matrix and xi the integrated
molar reaction extent per air volume. Only explicitly named gases exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L1-L1)

## particula.dynamics.chemistry.catalog.gas_box._amount

*function*

```python
def _amount(molar, mass, volume, *, density=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L71-L89)

## particula.dynamics.chemistry.catalog.gas_box._budget

*function*

```python
def _budget(rows, unit, weights)
```

Sum each scale independently so rounded densities cannot hide flux.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L153-L158)

## particula.dynamics.chemistry.catalog.gas_box._forced_interval

*function*

```python
def _forced_interval(box, schedule, volume, fixed, solver, initial, until_s, checkpoint)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L285-L345)

## particula.dynamics.chemistry.catalog.gas_box._initial_inventory

*function*

```python
def _initial_inventory(box, initial, volume)
```

Require representable starting species and totals before any trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L92-L122)

## particula.dynamics.chemistry.catalog.gas_box._ledger

*function*

```python
def _ledger(box, report, fixed, volume, initial, final, extents, targets)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L173-L237)

## particula.dynamics.chemistry.catalog.gas_box._ownership

*function*

```python
def _ownership(names, prescribed, report, targets)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L32-L54)

## particula.dynamics.chemistry.catalog.gas_box._restore

*function*

```python
def _restore(checkpoint, identity, forcing, initial, fixed, count)
```

Check the complete continuation before creating any solver state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L240-L282)

## particula.dynamics.chemistry.catalog.gas_box._role

*function*

```python
def _role(coefficients, fixed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L161-L170)

## particula.dynamics.chemistry.catalog.gas_box._scaled

*function*

```python
def _scaled(value, factor)
```

Round derived outputs in binary64, including subnormals and zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L57-L68)

## particula.dynamics.chemistry.catalog.gas_box._signed_sum

*function*

```python
def _signed_sum(terms)
```

Allow cancellation across a partial sum beyond binary64 range.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L125-L131)

## particula.dynamics.chemistry.catalog.gas_box._totals

*function*

```python
def _totals(rows, unit, weights)
```

Use the published inventories, retaining the signed residual.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L134-L150)

## particula.dynamics.chemistry.catalog.gas_box.run_gas_box

*function*

```python
def run_gas_box(lock_path: str | Path, inputs: dict | str | Path, volume_m3: float, prescribed: tuple[str, ...] | list[str] = (), solver: ChemistrySolver = _DEFAULT_SOLVER, backend: str = 'cpu', forcing: dict | str | Path | None = None, until_s: float | None = None, checkpoint: dict | None = None) -> dict
```

Run a gas-only interval, optionally prescribing gas concentrations.

**Parameters**

- `lock_path` (`str | Path`) — Catalog selection lock with balanced native chemistry.
- `inputs` (`dict | str | Path`) — Mapping or file accepted by bind_closed_box, including the initial concentrations, provenance and positive duration in s.
- `volume_m3` (`float`) — Positive constant represented air volume in m³.
- `prescribed` (`tuple[str, ...] | list[str]`) (default: `()`) — Exact gas column names held at their initial values. Unassigned gases evolve. The default is closed.
- `solver` (`ChemistrySolver`) (default: `_DEFAULT_SOLVER`) — RK23 with scalar absolute tolerance in mol/m³ for both species concentrations and accumulated reaction extents.
- `backend` (`str`) (default: `'cpu'`) — Only "cpu" is supported.
- `forcing` (`dict | str | Path | None`) (default: `None`) — Optional particula.gas-targets/1 mapping or JSON path. Targets use the initial absolute units and cover the entire duration. Values are linear or held until the next sample.
- `until_s` (`float | None`) (default: `None`) — Forced run endpoint in seconds since the series origin. Defaults to the full duration. At knots return the new value.
- `checkpoint` (`dict | None`) (default: `None`) — Previous forced report's checkpoint mapping. Resume the same scenario from its saved elapsed time in seconds.

**Returns**

- (`dict`) — Detached JSON-compatible report. Species amounts use mol and kg
- (`dict`) — per m³ air and per box. Replacement is positive into the gas.
- (`dict`) — Target change is final minus original prescribed concentration.
- (`dict`) — Forced reports include cumulative exposure (mol s/m³), extents,
- (`dict`) — exchange and checkpoint, with work counts for this call only.
- (`dict`) — Mass and atom budgets cover bound gases only. The full final kg/m³
- (`dict`) — row retains unrelated columns. Derived amounts may round to zero
- (`dict`) — at the binary64 underflow limit.

**Raises**

- `BoxInputError` — Invalid preflight, ownership, volume or controls.
- `OSError` — A lock, inputs or forcing file cannot be read.
- `RuntimeError` — Integration failed. No partial result is published.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L348-L459)
