# particula.dynamics.chemistry.catalog.native

*module*

Compile selected closed gas channels to Particula's native schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L1-L1)

## particula.dynamics.chemistry.catalog.native.ALIASES

*attribute* · *module attribute*

```python
ALIASES = {'HO': 'OH', 'O3P': 'O', 'O1D_CB4': 'O1D', 'HCHO': 'CH2O'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L59-L59)

## particula.dynamics.chemistry.catalog.native.FORMULAS

*attribute* · *module attribute*

```python
FORMULAS = {name: name for name in ('O', 'O1D', 'O2', 'O3', 'H', 'H2', 'OH', 'HO2', 'H2O', 'H2O2', 'N', 'N2', 'NO', 'NO2', 'NO3', 'N2O', 'N2O5', 'HONO', 'HNO3', 'CO', 'CO2', 'CH4', 'SO', 'SO2', 'SO3', 'H2SO4', 'H2S', 'CH3O2', 'CH3OOH', 'CH2O', 'HCHO', 'C2H6', 'C2H4')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L20-L57)

## particula.dynamics.chemistry.catalog.native._add_term

*function*

```python
def _add_term(term, lhs, rhs, declared)
```

Add a material-only term to normalized sides, preserving source data.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L168-L188)

## particula.dynamics.chemistry.catalog.native._assemble

*function*

```python
def _assemble(species, reactions)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L447-L454)

## particula.dynamics.chemistry.catalog.native._balanced_sides

*function*

```python
def _balanced_sides(identifier, lhs, rhs, declared)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L224-L240)

## particula.dynamics.chemistry.catalog.native._elements

*function*

```python
def _elements(name)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L62-L66)

## particula.dynamics.chemistry.catalog.native._falloff_mechanism

*function*

```python
def _falloff_mechanism()
```

Isolate reaction 54 using the generated tendencies and species masses.

EAM chem_mech.in:217, mo_prod_loss.F90:164,194,211 and
mo_sim_dat.F90:34-53. Only fixed M cancels. The preprocessor applies
com_mass to unaliased species (mozpp.main.f:561-565).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L290-L317)

## particula.dynamics.chemistry.catalog.native._fixed_columns

*function*

```python
def _fixed_columns(record)
```

Resolve fixed declarations using the same aliases as gas columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L112-L117)

## particula.dynamics.chemistry.catalog.native._ho2_self_mechanism

*function*

```python
def _ho2_self_mechanism(labels)
```

Cancel fixed M and explicitly account for evolving oxygen.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L269-L287)

## particula.dynamics.chemistry.catalog.native._is_titration

*function*

```python
def _is_titration(lhs, rhs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L105-L109)

## particula.dynamics.chemistry.catalog.native._local_identity_conflicts

*function*

```python
def _local_identity_conflicts(rows)
```

Local declarations identify species within their snapshot only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L377-L398)

## particula.dynamics.chemistry.catalog.native._native_rate

*function*

```python
def _native_rate(kinetics, order)
```

Convert the molecular source law to the native molar basis.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L151-L165)

## particula.dynamics.chemistry.catalog.native._normalize

*function*

```python
def _normalize(side, declared)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L84-L102)

## particula.dynamics.chemistry.catalog.native._photolysis_mechanism

*function*

```python
def _photolysis_mechanism(lock)
```

Resolve only the reviewed primary branch from an inspected lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L320-L334)

## particula.dynamics.chemistry.catalog.native._reservoir_mechanism

*function*

```python
def _reservoir_mechanism(record, term)
```

Check the completed reaction and its original rate together.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L261-L266)

## particula.dynamics.chemistry.catalog.native._reservoirs

*function*

```python
def _reservoirs(record, lhs, rhs, close_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L120-L137)

## particula.dynamics.chemistry.catalog.native._stoichiometry

*function*

```python
def _stoichiometry(record, close_oxygen, term: GasTerm | None = None)
```

Check the material budget independently of how the rate is supplied.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L191-L221)

## particula.dynamics.chemistry.catalog.native._valid_elements

*function*

```python
def _valid_elements(atoms)
```

A catalog declaration needs at least one positive integer atom count.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L69-L81)

## particula.dynamics.chemistry.catalog.native.channel_diagnostic

*function*

```python
def channel_diagnostic(record, *, close_oxygen=False)
```

Inspect the selected conversion, validating a local singleton.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L365-L374)

## particula.dynamics.chemistry.catalog.native.compile_channel

*function*

```python
def compile_channel(record, *, close_oxygen=False)
```

Return a native reaction and reviewed atomic compositions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L140-L148)

## particula.dynamics.chemistry.catalog.native.locked_mechanism

*function*

```python
def locked_mechanism(lock)
```

Compile a selection without rewriting the released reaction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L243-L258)

## particula.dynamics.chemistry.catalog.native.native_mechanism

*function*

```python
def native_mechanism(records, *, close_oxygen=False)
```

Build one validated closed mechanism from a pinned selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L401-L444)

## particula.dynamics.chemistry.catalog.native.selected_channel

*function*

```python
def selected_channel(record, *, close_oxygen=False)
```

Read a released native reaction or convert a locally imported record.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/native.py#L337-L362)
