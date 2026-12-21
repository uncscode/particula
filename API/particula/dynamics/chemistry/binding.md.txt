# particula.dynamics.chemistry.binding

*module*

Resolve native gas identities and compile molar kinetic coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L1-L1)

## particula.dynamics.chemistry.binding.BoundMechanism

*class* · *dataclass*

```python
class BoundMechanism
```

Immutable layout and mechanism shared by CPU and device preparation.

Matrix rows are reactions and columns follow the mechanism species order.
Concentrations supplied to rate and Jacobian evaluation are mol/m³ of air.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L83-L192)

### particula.dynamics.chemistry.binding.BoundMechanism.catalog_channels

*attribute* · *class attribute* · *instance attribute*

```python
catalog_channels: tuple[str, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L101-L101)

### particula.dynamics.chemistry.binding.BoundMechanism.catalog_record

*attribute* · *class attribute* · *instance attribute*

```python
catalog_record: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L100-L100)

### particula.dynamics.chemistry.binding.BoundMechanism.evolving_oxygen

*attribute* · *class attribute* · *instance attribute*

```python
evolving_oxygen: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L102-L102)

### particula.dynamics.chemistry.binding.BoundMechanism.gas_names

*attribute* · *instance attribute*

```python
gas_names: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L92-L92)

### particula.dynamics.chemistry.binding.BoundMechanism.indices

*attribute* · *instance attribute*

```python
indices: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L93-L93)

### particula.dynamics.chemistry.binding.BoundMechanism.mechanism

*attribute* · *instance attribute*

```python
mechanism: ReactionMechanism
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L91-L91)

### particula.dynamics.chemistry.binding.BoundMechanism.molar_masses

*attribute* · *instance attribute*

```python
molar_masses: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L94-L94)

### particula.dynamics.chemistry.binding.BoundMechanism.orders

*attribute* · *instance attribute*

```python
orders: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L96-L96)

### particula.dynamics.chemistry.binding.BoundMechanism.parameters

*attribute* · *instance attribute*

```python
parameters: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L97-L97)

### particula.dynamics.chemistry.binding.BoundMechanism.stoichiometry

*attribute* · *instance attribute*

```python
stoichiometry: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L95-L95)

### particula.dynamics.chemistry.binding.BoundMechanism.requires_falloff

*property*

```python
requires_falloff
```

Whether this binding needs total air pressure as well as kelvin.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L110-L112)

### particula.dynamics.chemistry.binding.BoundMechanism.requires_photolysis

*property*

```python
requires_photolysis
```

Whether this isolated channel needs the locked study history.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L105-L107)

### particula.dynamics.chemistry.binding.BoundMechanism.__init__

*method*

```python
def __init__(mechanism: ReactionMechanism, gas_names: tuple[str, ...], indices: tuple[int, ...], molar_masses: tuple[float, ...], stoichiometry: tuple, orders: tuple, parameters: tuple, catalog_record: str | None = None, catalog_channels: tuple[str, ...] = (), evolving_oxygen: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L0-L0)

### particula.dynamics.chemistry.binding.BoundMechanism._check_catalog_binding

*method*

```python
def _check_catalog_binding()
```

Validate the immutable source binding at public entry points.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L144-L160)

### particula.dynamics.chemistry.binding.BoundMechanism._kinetics

*method*

```python
def _kinetics(temperature, *, pressure=None)
```

Use current conditions after checking the binding at setup.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L167-L192)

### particula.dynamics.chemistry.binding.BoundMechanism.from_gas

*method* · *classmethod*

```python
def from_gas(mechanism, gas, overrides)
```

Compile layout indices, balance checks and rate parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L114-L131)

### particula.dynamics.chemistry.binding.BoundMechanism.kinetics

*method*

```python
def kinetics(temperature, *, pressure=None)
```

Evaluate at fixed K and, for E3SM falloff, total pressure in Pa.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L162-L165)

### particula.dynamics.chemistry.binding.BoundMechanism.validate

*method*

```python
def validate(gas)
```

Reject a stale ordered layout or mass before evaluating chemistry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L133-L142)

## particula.dynamics.chemistry.binding.MolarKinetics

*class* · *dataclass*

```python
class MolarKinetics
```

Rate of concentration change in mol/m³/s and its state derivative.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L222-L249)

### particula.dynamics.chemistry.binding.MolarKinetics.coefficients

*attribute* · *instance attribute*

```python
coefficients: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L228-L228)

### particula.dynamics.chemistry.binding.MolarKinetics.net

*attribute* · *instance attribute*

```python
net: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L226-L226)

### particula.dynamics.chemistry.binding.MolarKinetics.orders

*attribute* · *instance attribute*

```python
orders: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L227-L227)

### particula.dynamics.chemistry.binding.MolarKinetics.__init__

*method*

```python
def __init__(net: np.ndarray, orders: np.ndarray, coefficients: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L0-L0)

### particula.dynamics.chemistry.binding.MolarKinetics.extent_rates

*method*

```python
def extent_rates(state)
```

Return mol/m³/s per reaction for concentrations in mol/m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L230-L232)

### particula.dynamics.chemistry.binding.MolarKinetics.jacobian

*method*

```python
def jacobian(time, state)
```

Evaluate the rate derivative even at zero concentration.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L238-L249)

### particula.dynamics.chemistry.binding.MolarKinetics.rate

*method*

```python
def rate(time, state)
```

Evaluate all reaction extents before summing species tendencies.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L234-L236)

## particula.dynamics.chemistry.binding._PhotolysisKinetics

*class* · *dataclass*

```python
class _PhotolysisKinetics
```

First-order flux for the single reviewed channel in mol/m³/s.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L195-L219)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.duration

*attribute* · *instance attribute*

```python
duration: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L202-L202)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.net

*attribute* · *instance attribute*

```python
net: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L199-L199)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.reactant

*attribute* · *instance attribute*

```python
reactant: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L200-L200)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.tolerance

*attribute* · *instance attribute*

```python
tolerance: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L201-L201)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.__init__

*method*

```python
def __init__(net: np.ndarray, reactant: int, tolerance: float, duration: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L0-L0)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.extent_rates

*method*

```python
def extent_rates(state, frequency)
```

Apply a branch frequency in 1/s exactly once to mol/m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L204-L219)

## particula.dynamics.chemistry.binding._compile_network

*function*

```python
def _compile_network(mechanism, species, masses)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L64-L80)

## particula.dynamics.chemistry.binding._gas_indices

*function*

```python
def _gas_indices(species, names, overrides)
```

Report every ambiguous or missing gas target before reading state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L36-L53)

## particula.dynamics.chemistry.binding._resolve_species

*function*

```python
def _resolve_species(mechanism, gas, overrides)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L13-L33)

## particula.dynamics.chemistry.binding._sparse_stoichiometry

*function*

```python
def _sparse_stoichiometry(rows)
```

Compile reaction offsets, affected columns and signed coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L56-L61)
