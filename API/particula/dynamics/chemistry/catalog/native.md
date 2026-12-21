# particula.dynamics.chemistry.catalog.native

*module*

Compile selected closed gas channels to Particula's native schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L1-L1)

## particula.dynamics.chemistry.catalog.native.ALIASES

*attribute* · *module attribute*

```python
ALIASES = {'HO': 'OH', 'O3P': 'O', 'O1D_CB4': 'O1D', 'HCHO': 'CH2O'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L51-L51)

## particula.dynamics.chemistry.catalog.native.FORMULAS

*attribute* · *module attribute*

```python
FORMULAS = {name: name for name in ('O', 'O1D', 'O2', 'O3', 'H', 'H2', 'OH', 'HO2', 'H2O', 'H2O2', 'N', 'N2', 'NO', 'NO2', 'NO3', 'N2O', 'N2O5', 'HONO', 'HNO3', 'CO', 'CO2', 'CH4', 'SO', 'SO2', 'SO3', 'H2SO4', 'H2S', 'CH3O2', 'CH3OOH', 'CH2O', 'HCHO', 'C2H6', 'C2H4')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L12-L49)

## particula.dynamics.chemistry.catalog.native._elements

*function*

```python
def _elements(name)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L54-L58)

## particula.dynamics.chemistry.catalog.native._falloff_mechanism

*function*

```python
def _falloff_mechanism()
```

Isolate reaction 54 using the generated tendencies and species masses.

EAM chem_mech.in:217, mo_prod_loss.F90:164,194,211 and
mo_sim_dat.F90:34-53. Only fixed M cancels. The preprocessor applies
com_mass to unaliased species (mozpp.main.f:561-565).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L154-L181)

## particula.dynamics.chemistry.catalog.native._is_titration

*function*

```python
def _is_titration(lhs, rhs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L72-L76)

## particula.dynamics.chemistry.catalog.native._normalize

*function*

```python
def _normalize(side, declared)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L61-L69)

## particula.dynamics.chemistry.catalog.native._photolysis_mechanism

*function*

```python
def _photolysis_mechanism(lock)
```

Resolve only the reviewed primary branch from an inspected lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L184-L198)

## particula.dynamics.chemistry.catalog.native._reservoirs

*function*

```python
def _reservoirs(record, lhs, rhs, close_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L79-L96)

## particula.dynamics.chemistry.catalog.native._stoichiometry

*function*

```python
def _stoichiometry(record, close_oxygen)
```

Check the material budget independently of how the rate is supplied.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L120-L151)

## particula.dynamics.chemistry.catalog.native.channel_diagnostic

*function*

```python
def channel_diagnostic(record, *, close_oxygen=False)
```

Inspect the selected conversion, validating a local singleton.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L217-L226)

## particula.dynamics.chemistry.catalog.native.compile_channel

*function*

```python
def compile_channel(record, *, close_oxygen=False)
```

Return a native reaction and reviewed atomic compositions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L99-L117)

## particula.dynamics.chemistry.catalog.native.native_mechanism

*function*

```python
def native_mechanism(records, *, close_oxygen=False)
```

Build one validated closed mechanism from a pinned selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L229-L260)

## particula.dynamics.chemistry.catalog.native.selected_channel

*function*

```python
def selected_channel(record, *, close_oxygen=False)
```

Read a released native reaction or convert a locally imported record.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L201-L214)
