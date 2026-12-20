# particula.dynamics.chemistry.catalog.gas_box

*module*

Constant gas inventories and signed external exchange in one CPU box.

For a maintained species i, the external supply is -sum_r S_ir xi_r,
where S is the intact products-minus-reactants matrix and xi the integrated
molar reaction extent per air volume. Only explicitly named gases exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L1-L1)

## particula.dynamics.chemistry.catalog.gas_box._amount

*function*

```python
def _amount(molar, mass, volume, *, density=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L65-L83)

## particula.dynamics.chemistry.catalog.gas_box._budget

*function*

```python
def _budget(rows, unit, weights)
```

Sum each scale independently so rounded densities cannot hide flux.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L146-L151)

## particula.dynamics.chemistry.catalog.gas_box._initial_inventory

*function*

```python
def _initial_inventory(box, initial, volume)
```

Require representable starting species and totals before any trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L86-L116)

## particula.dynamics.chemistry.catalog.gas_box._ledger

*function*

```python
def _ledger(box, report, fixed, volume, initial, final, extents)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L166-L224)

## particula.dynamics.chemistry.catalog.gas_box._ownership

*function*

```python
def _ownership(names, prescribed, report)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L30-L52)

## particula.dynamics.chemistry.catalog.gas_box._role

*function*

```python
def _role(coefficients, fixed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L154-L163)

## particula.dynamics.chemistry.catalog.gas_box._scaled

*function*

```python
def _scaled(value, factor)
```

Round derived outputs in binary64, including subnormals and zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L55-L62)

## particula.dynamics.chemistry.catalog.gas_box._signed_sum

*function*

```python
def _signed_sum(terms)
```

Allow cancellation across a partial sum beyond binary64 range.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L119-L125)

## particula.dynamics.chemistry.catalog.gas_box._totals

*function*

```python
def _totals(rows, unit, weights)
```

Use the published inventories, retaining the signed residual.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L128-L143)

## particula.dynamics.chemistry.catalog.gas_box.run_gas_box

*function*

```python
def run_gas_box(lock_path: str | Path, inputs: dict | str | Path, volume_m3: float, prescribed: tuple[str, ...] | list[str] = (), solver: ChemistrySolver = _DEFAULT_SOLVER, backend: str = 'cpu') -> dict
```

Run a gas-only interval, optionally holding named gases constant.

**Parameters**

- `lock_path` (`str | Path`) — Catalog selection lock with balanced native chemistry.
- `inputs` (`dict | str | Path`) — Mapping or file accepted by bind_closed_box, including the initial concentrations, provenance and positive duration in s.
- `volume_m3` (`float`) — Positive constant represented air volume in m³.
- `prescribed` (`tuple[str, ...] | list[str]`) (default: `()`) — Exact gas column names held at their initial values. Other participating gases evolve. The default is closed.
- `solver` (`ChemistrySolver`) (default: `_DEFAULT_SOLVER`) — RK23 with scalar absolute tolerance in mol/m³ for both species concentrations and accumulated reaction extents.
- `backend` (`str`) (default: `'cpu'`) — Only "cpu" is supported.

**Returns**

- (`dict`) — Detached JSON-compatible report. Species amounts use mol and kg
- (`dict`) — per m³ air and per box. Replacement is positive into the gas.
- (`dict`) — Target change is zero. Mass and atom budgets cover bound gases
- (`dict`) — only. The full final kg/m³ row retains unrelated columns. Derived
- (`dict`) — amounts may round to zero at the binary64 underflow limit.

**Raises**

- `BoxInputError` — Invalid preflight, ownership, volume or controls.
- `RuntimeError` — Integration failed. No partial result is published.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L227-L297)
