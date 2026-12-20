# particula.dynamics.chemistry.catalog.gas_box

*module*

Detached gas inventories and signed exchange for native CPU chemistry.

For a maintained species i, the chemical replacement is -sum_r S_ir xi_r,
where S is the intact products-minus-reactants matrix and xi the integrated
molar reaction extent per air volume. Only explicitly named gases exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L1-L1)

## particula.dynamics.chemistry.catalog.gas_box._amount

*function*

```python
def _amount(molar, mass, volume, *, density=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L31-L49)

## particula.dynamics.chemistry.catalog.gas_box._budget

*function*

```python
def _budget(rows, unit, weights)
```

Sum each scale independently so rounded densities cannot hide flux.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L120-L125)

## particula.dynamics.chemistry.catalog.gas_box._initial_inventory

*function*

```python
def _initial_inventory(bound, density, volume)
```

Require representable starting species and totals before any trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L52-L82)

## particula.dynamics.chemistry.catalog.gas_box._ledger

*function*

```python
def _ledger(bound, fixed, volume, initial, final, extents, targets, gas, other)
```

Sum intact stoichiometry, counting nonchemical changes separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L140-L212)

## particula.dynamics.chemistry.catalog.gas_box._role

*function*

```python
def _role(coefficients, fixed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L128-L137)

## particula.dynamics.chemistry.catalog.gas_box._scaled

*function*

```python
def _scaled(value, factor)
```

Round derived outputs in binary64, including subnormals and zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L17-L28)

## particula.dynamics.chemistry.catalog.gas_box._signed_sum

*function*

```python
def _signed_sum(terms)
```

Allow cancellation across a partial sum beyond binary64 range.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L85-L91)

## particula.dynamics.chemistry.catalog.gas_box._totals

*function*

```python
def _totals(rows, unit, weights)
```

Use the published inventories, retaining the signed residual.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_box.py#L94-L117)
