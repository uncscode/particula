# particula.dynamics.chemistry.catalog.ro2

*module*

Inspect MCM v3.3.1 peroxy pools and diagnose one permutation branch.

York complete KPP export, lines 5893–6241 and 7245, also FACSIMILE
line 2284 and Fortran reaction 11215 in the same archive.
See https://mcm.york.ac.uk/MCM/about/archive and Saunders et al. (2003),
section 4.6.5, https://doi.org/10.5194/acp-3-161-2003.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L1-L1)

## particula.dynamics.chemistry.catalog.ro2.C66O2_LOCK

*attribute* · *module attribute*

```python
C66O2_LOCK = '6063e55fa12531372bd8f7bd8320206ba05f13a628b5848b8d1e3dc325697887'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L22-L22)

## particula.dynamics.chemistry.catalog.ro2._BRANCH

*attribute* · *module attribute*

```python
_BRANCH = 8.4e-13 * 0.6
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L28-L28)

## particula.dynamics.chemistry.catalog.ro2._COMPLETE

*attribute* · *module attribute*

```python
_COMPLETE = 'eb061258424ad5c175586212e27c16df1fbde21be25389c181079450b50f2b44'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L25-L25)

## particula.dynamics.chemistry.catalog.ro2._Concentrations

*attribute* · *module attribute*

```python
_Concentrations = list[tuple[str, int]] | list[tuple[str, float]] | tuple[tuple[str, float], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L106-L110)

## particula.dynamics.chemistry.catalog.ro2._POOL_LINES

*attribute* · *module attribute*

```python
_POOL_LINES = {_SUBSET: '374–391', _COMPLETE: '5893–6241'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L26-L26)

## particula.dynamics.chemistry.catalog.ro2._SUBSET

*attribute* · *module attribute*

```python
_SUBSET = '5c40c597edfd7be4b09b738205f1101f40bc1d60829c709cec136df30f4aeb93'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L24-L24)

## particula.dynamics.chemistry.catalog.ro2.RO2Diagnostic

*class* · *dataclass*

```python
class RO2Diagnostic
```

Instantaneous source quantities for one box, without a state update.

Pool in molecule/cm³, coefficient in s⁻¹ and progress in molecule/cm³/s.
Derivatives are keyed by independent concentration input, in cm³/molecule/s
and s⁻¹ respectively. In prescribed mode the RO2 column is sensitivity
to the external total. Only C66O2 is a state variable in that mode.
The atom residual counts products minus reactants per listed extent.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L80-L97)

### particula.dynamics.chemistry.catalog.ro2.RO2Diagnostic.coefficient

*attribute* · *instance attribute*

```python
coefficient: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L92-L92)

### particula.dynamics.chemistry.catalog.ro2.RO2Diagnostic.d_coefficient

*attribute* · *instance attribute*

```python
d_coefficient: dict[str, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L94-L94)

### particula.dynamics.chemistry.catalog.ro2.RO2Diagnostic.d_progress

*attribute* · *instance attribute*

```python
d_progress: dict[str, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L95-L95)

### particula.dynamics.chemistry.catalog.ro2.RO2Diagnostic.material_blockers

*attribute* · *instance attribute*

```python
material_blockers: dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L97-L97)

### particula.dynamics.chemistry.catalog.ro2.RO2Diagnostic.pool

*attribute* · *instance attribute*

```python
pool: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L91-L91)

### particula.dynamics.chemistry.catalog.ro2.RO2Diagnostic.progress

*attribute* · *instance attribute*

```python
progress: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L93-L93)

### particula.dynamics.chemistry.catalog.ro2.RO2Diagnostic.source_atom_delta

*attribute* · *instance attribute*

```python
source_atom_delta: dict[str, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L96-L96)

### particula.dynamics.chemistry.catalog.ro2.RO2Diagnostic.__init__

*method*

```python
def __init__(pool: float, coefficient: float, progress: float, d_coefficient: dict[str, float], d_progress: dict[str, float], source_atom_delta: dict[str, float], material_blockers: dict[str, str]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L0-L0)

## particula.dynamics.chemistry.catalog.ro2._branch

*function*

```python
def _branch(state: dict[str, int | float], prescribed: float | None) -> tuple[float, float, float, dict[str, float], dict[str, float]]
```

Apply the product rule at the current stage, including at zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L141-L163)

## particula.dynamics.chemistry.catalog.ro2._density

*function*

```python
def _density(value: int | float) -> int | float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L100-L103)

## particula.dynamics.chemistry.catalog.ro2._product

*function*

```python
def _product(a: float, b: float) -> float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L134-L138)

## particula.dynamics.chemistry.catalog.ro2._state

*function*

```python
def _state(concentrations: _Concentrations, expected: set[str]) -> dict[str, int | float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L113-L131)

## particula.dynamics.chemistry.catalog.ro2.describe_pools

*function*

```python
def describe_pools(lock, channels)
```

Link each pool input to its snapshot, including in mixed selections.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L31-L77)

## particula.dynamics.chemistry.catalog.ro2.diagnose_c66o2

*function*

```python
def diagnose_c66o2(lock_path: str | Path, *, concentrations: _Concentrations, units: str, prescribed_ro2: float | None = None) -> RO2Diagnostic
```

Check complete MCM 1000 at a single stage without executing source text.

**Parameters**

- `lock_path` (`str | Path`) — Default singleton selection lock from catalog 1.0.0.
- `concentrations` (`_Concentrations`) — List or tuple of unique (source name, number density) pairs at this stage. Supply exactly the snapshot RO2 members for a dynamic sum, or just C66O2 with a prescribed total.
- `units` (`str`) — "molecule/cm^3" for all densities per air volume.
- `prescribed_ro2` (`float | None`) (default: `None`) — Optional contemporaneous total including C66O2. All densities must be finite nonnegative Python ints or floats.

**Returns**

- (`RO2Diagnostic`) — Branch coefficient, progress, derivatives and unresolved material
- (`RO2Diagnostic`) — budget. No integration or validation of the physical mechanism.

**Raises**

- `ValueError` — Wrong selection, ownership, units, state or numeric range.
- `FileNotFoundError` — Missing lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/ro2.py#L166-L210)
