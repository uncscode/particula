# particula.dynamics.chemistry.catalog.native

*module*

Compile selected closed gas channels to Particula's native schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L1-L1)

## particula.dynamics.chemistry.catalog.native.ALIASES

*attribute* · *module attribute*

```python
ALIASES = {'HO': 'OH', 'O3P': 'O', 'O1D_CB4': 'O1D', 'HCHO': 'CH2O'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L54-L54)

## particula.dynamics.chemistry.catalog.native.FORMULAS

*attribute* · *module attribute*

```python
FORMULAS = {name: name for name in ('O', 'O1D', 'O2', 'O3', 'H', 'H2', 'OH', 'HO2', 'H2O', 'H2O2', 'N', 'N2', 'NO', 'NO2', 'NO3', 'N2O', 'N2O5', 'HONO', 'HNO3', 'CO', 'CO2', 'CH4', 'SO', 'SO2', 'SO3', 'H2SO4', 'H2S', 'CH3O2', 'CH3OOH', 'CH2O', 'HCHO', 'C2H6', 'C2H4')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L15-L52)

## particula.dynamics.chemistry.catalog.native._elements

*function*

```python
def _elements(name)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L57-L61)

## particula.dynamics.chemistry.catalog.native._falloff_mechanism

*function*

```python
def _falloff_mechanism()
```

Isolate reaction 54 using the generated tendencies and species masses.

EAM chem_mech.in:217, mo_prod_loss.F90:164,194,211 and
mo_sim_dat.F90:34-53. Only fixed M cancels. The preprocessor applies
com_mass to unaliased species (mozpp.main.f:561-565).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L204-L231)

## particula.dynamics.chemistry.catalog.native._fixed_columns

*function*

```python
def _fixed_columns(record)
```

Resolve fixed declarations using the same aliases as gas columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L107-L112)

## particula.dynamics.chemistry.catalog.native._is_titration

*function*

```python
def _is_titration(lhs, rhs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L100-L104)

## particula.dynamics.chemistry.catalog.native._local_identity_conflicts

*function*

```python
def _local_identity_conflicts(rows)
```

Local declarations identify species within their snapshot only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L289-L310)

## particula.dynamics.chemistry.catalog.native._native_rate

*function*

```python
def _native_rate(kinetics, order)
```

Convert the molecular source law to the native molar basis.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L146-L160)

## particula.dynamics.chemistry.catalog.native._normalize

*function*

```python
def _normalize(side, declared)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L79-L97)

## particula.dynamics.chemistry.catalog.native._photolysis_mechanism

*function*

```python
def _photolysis_mechanism(lock)
```

Resolve only the reviewed primary branch from an inspected lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L234-L248)

## particula.dynamics.chemistry.catalog.native._reservoirs

*function*

```python
def _reservoirs(record, lhs, rhs, close_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L115-L132)

## particula.dynamics.chemistry.catalog.native._stoichiometry

*function*

```python
def _stoichiometry(record, close_oxygen)
```

Check the material budget independently of how the rate is supplied.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L163-L201)

## particula.dynamics.chemistry.catalog.native._valid_elements

*function*

```python
def _valid_elements(atoms)
```

A catalog declaration needs at least one positive integer atom count.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L64-L76)

## particula.dynamics.chemistry.catalog.native.channel_diagnostic

*function*

```python
def channel_diagnostic(record, *, close_oxygen=False)
```

Inspect the selected conversion, validating a local singleton.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L277-L286)

## particula.dynamics.chemistry.catalog.native.compile_channel

*function*

```python
def compile_channel(record, *, close_oxygen=False)
```

Return a native reaction and reviewed atomic compositions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L135-L143)

## particula.dynamics.chemistry.catalog.native.native_mechanism

*function*

```python
def native_mechanism(records, *, close_oxygen=False)
```

Build one validated closed mechanism from a pinned selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L313-L362)

## particula.dynamics.chemistry.catalog.native.selected_channel

*function*

```python
def selected_channel(record, *, close_oxygen=False)
```

Read a released native reaction or convert a locally imported record.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L251-L274)
