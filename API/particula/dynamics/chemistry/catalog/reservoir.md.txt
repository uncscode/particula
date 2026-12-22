# particula.dynamics.chemistry.catalog.reservoir

*module*

Bind reviewed omitted gas terms to immutable catalog source evidence.

A declaration specifies molecules per reaction event and kinetic order.
The study separately owns concentrations and external exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L1-L1)

## particula.dynamics.chemistry.catalog.reservoir.CH4_OH_ID

*attribute* · *module attribute*

```python
CH4_OH_ID = CH4_OH_SOURCE.removesuffix('/CH4_OH') + ':catalog@c1b2d4dc00cb0cce22bda86b5be72a890f7afaffabcf08141c16ad2c5f519557/CH4_OH'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L41-L44)

## particula.dynamics.chemistry.catalog.reservoir.MATERIAL_ISSUE

*attribute* · *module attribute*

```python
MATERIAL_ISSUE = 'source equation requires an external material budget'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L12-L12)

## particula.dynamics.chemistry.catalog.reservoir.RESERVOIR_LOCK_FORMAT

*attribute* · *module attribute*

```python
RESERVOIR_LOCK_FORMAT = 'particula.gas-reservoir-selection/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L11-L11)

## particula.dynamics.chemistry.catalog.reservoir._REVIEWED

*attribute* · *module attribute*

```python
_REVIEWED = {CH4_OH_ID: ('c79ea457902c942164d68c885c49dbc9e9672fe525647d549f650555e76f0c06', '0647aea4d90b667c957d80061284a5d7d9849c4a1236ad08bd2e7c8e70f4572d', GasTerm(species='O2', elements=(('O', 2)), stoichiometry=-1, kinetic_order=0, evidence=('WACCM CH4_OH https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in#L900', 'Jacob, Introduction to Atmospheric Chemistry, 11.3.3 R5 and R16 https://projects.iq.harvard.edu/files/acmg/files/intro_atmo_chem_bookchap11.pdf#page=11'), applicability='Excess O2 throughout. Rapid CH3 + O2 addition to CH3O2 is lumped into CH4 + OH. No oxygen-limited kinetics.')), 'mcm:complete@84058353bc3a520f2b3ab1be8e6e3ea8a67218fffa20a2a7cff8f5f53c9ab278:catalog@49b25aa46ff7029740a29653afae77d84171bad6e9a48ef78784e8af5cad57ec/14': ('fcef69bad8e827608eb0f091165fbc2111dbbc16806f5e9347f72027c9ecc0a0', '3efb19dd668507c86f9879b14c3cff7a2693b45ec22cf2c0cfb8082d30a54ebb', GasTerm(species='O2', elements=(('O', 2)), stoichiometry=1, kinetic_order=0, evidence=('https://iupac-aeris.ipsl.fr/datasheets/pdf/HOx13.pdf', 'WACCM OH_O3 https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in#L761')))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L45-L88)

## particula.dynamics.chemistry.catalog.reservoir.GasTerm

*class* · *dataclass*

```python
class GasTerm
```

An omitted material term. Positive coefficients denote production.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L15-L37)

### particula.dynamics.chemistry.catalog.reservoir.GasTerm.applicability

*attribute* · *class attribute* · *instance attribute*

```python
applicability: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L24-L24)

### particula.dynamics.chemistry.catalog.reservoir.GasTerm.elements

*attribute* · *instance attribute*

```python
elements: tuple[tuple[str, int], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L20-L20)

### particula.dynamics.chemistry.catalog.reservoir.GasTerm.evidence

*attribute* · *instance attribute*

```python
evidence: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L23-L23)

### particula.dynamics.chemistry.catalog.reservoir.GasTerm.kinetic_order

*attribute* · *instance attribute*

```python
kinetic_order: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L22-L22)

### particula.dynamics.chemistry.catalog.reservoir.GasTerm.species

*attribute* · *instance attribute*

```python
species: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L19-L19)

### particula.dynamics.chemistry.catalog.reservoir.GasTerm.stoichiometry

*attribute* · *instance attribute*

```python
stoichiometry: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L21-L21)

### particula.dynamics.chemistry.catalog.reservoir.GasTerm.__init__

*method*

```python
def __init__(species: str, elements: tuple[tuple[str, int], ...], stoichiometry: int, kinetic_order: int, evidence: tuple[str, ...], applicability: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L0-L0)

### particula.dynamics.chemistry.catalog.reservoir.GasTerm.declaration

*method*

```python
def declaration()
```

Return detached, JSON-compatible science for a selection lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L26-L37)

## particula.dynamics.chemistry.catalog.reservoir.discovery

*function*

```python
def discovery(record, manifest)
```

Describe opt-in and required inputs without choosing an owner.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L132-L153)

## particula.dynamics.chemistry.catalog.reservoir.locked_term

*function*

```python
def locked_term(lock)
```

Recompute the scientific declaration even for a rechecksummed lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L169-L201)

## particula.dynamics.chemistry.catalog.reservoir.reviewed_term

*function*

```python
def reviewed_term(record, manifest)
```

Match exact released evidence, never a formula or an atom deficit.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L91-L129)

## particula.dynamics.chemistry.catalog.reservoir.select_term

*function*

```python
def select_term(lock, name)
```

Require one eligible channel and one unambiguous material policy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/reservoir.py#L156-L166)
