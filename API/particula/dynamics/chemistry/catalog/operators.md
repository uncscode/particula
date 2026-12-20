# particula.dynamics.chemistry.catalog.operators

*module*

Trace operator dependencies for exact decks without reading other rows.

A saved lock can contain just one reaction. References below describe the
pinned source, whether or not the referenced rows are in the selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/operators.py#L1-L1)

## particula.dynamics.chemistry.catalog.operators._CAMX

*attribute* · *module attribute*

```python
_CAMX = {'url': 'https://raw.githubusercontent.com/wcd940816/camx7.2modified/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CAMx/exptbl.f', 'sha256': '8b90d20492b9ec10393025eb55c9962178aa4d2133a1889a9d589c426624cecc', 'lines': '10-19, 88-152', 'pressure_unit': 'mb'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/operators.py#L23-L33)

## particula.dynamics.chemistry.catalog.operators._CMAQ

*attribute* · *module attribute*

```python
_CMAQ = {'url': 'https://raw.githubusercontent.com/USEPA/CMAQ/5.5/CCTM/src/MECHS/cracmm2/RXNS_FUNC_MODULE.F90', 'sha256': 'bb5ba01136466e5f235a7be5ed95a8b29e8f26a521ea915a96a2766736344778', 'pressure_unit': 'atm'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/operators.py#L13-L22)

## particula.dynamics.chemistry.catalog.operators._CRACMM2

*attribute* · *module attribute*

```python
_CRACMM2 = 'bc25a5641e2bf741dbc7cb75ec5fbef74324c894fe91be104a0531711ffbc300'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/operators.py#L12-L12)

## particula.dynamics.chemistry.catalog.operators._PMCAMX

*attribute* · *module attribute*

```python
_PMCAMX = {'url': 'https://zenodo.org/records/4071362', 'member': 'PMCAMx-SR_v1.0/PMCAMx-SR-CB05/exptbl.f', 'sha256': '246ce91ea4d09ceeb3faef66a38a4d08bac1647087cde0425e5757979c56fa9e', 'lines': '10-18, 50-53, 74-126', 'pressure_unit': 'mb'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/operators.py#L34-L42)

## particula.dynamics.chemistry.catalog.operators._cmaq

*function*

```python
def _cmaq(row)
```

Trace CRACMM2 pressure, wet air and equilibrium references.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/operators.py#L45-L74)

## particula.dynamics.chemistry.catalog.operators._deck

*function*

```python
def _deck(row)
```

Separate source temperature terms from host table density scaling.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/operators.py#L77-L112)

## particula.dynamics.chemistry.catalog.operators.pinned_operator

*function*

```python
def pinned_operator(row, digest)
```

Attach only evidence that belongs to the selected primary file.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/operators.py#L115-L122)
