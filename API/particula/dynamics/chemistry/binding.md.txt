# particula.dynamics.chemistry.binding

*module*

Resolve native gas identities and compile molar kinetic coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L1-L1)

## particula.dynamics.chemistry.binding.CH4_OH_SOURCE

*attribute* · *module attribute*

```python
CH4_OH_SOURCE = 'waccm:TSMLT1@7da64ddd0dc06f4a6be51c3bd5b26eca3f56d5bf9aab21f3022b1fe6228cef3d/CH4_OH'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L17-L20)

## particula.dynamics.chemistry.binding._NATIVE_JACOBIAN

*attribute* · *module attribute*

```python
_NATIVE_JACOBIAN = MolarKinetics.jacobian
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L385-L385)

## particula.dynamics.chemistry.binding._NATIVE_MOLAR

*attribute* · *module attribute*

```python
_NATIVE_MOLAR = MolarKinetics.extent_rates
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L378-L378)

## particula.dynamics.chemistry.binding._NATIVE_MOLAR_HOOKS

*attribute* · *module attribute*

```python
_NATIVE_MOLAR_HOOKS = {'_kinetics': BoundMechanism._kinetics}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L375-L375)

## particula.dynamics.chemistry.binding._NATIVE_MOLAR_TYPE

*attribute* · *module attribute*

```python
_NATIVE_MOLAR_TYPE = MolarKinetics
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L382-L382)

## particula.dynamics.chemistry.binding._NATIVE_NETWORK

*attribute* · *module attribute*

```python
_NATIVE_NETWORK = _NetworkKinetics.extent_rates
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L380-L380)

## particula.dynamics.chemistry.binding._NATIVE_NETWORK_HOOKS

*attribute* · *module attribute*

```python
_NATIVE_NETWORK_HOOKS = {'_network_kinetics': BoundMechanism._network_kinetics}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L376-L376)

## particula.dynamics.chemistry.binding._NATIVE_NETWORK_TYPE

*attribute* · *module attribute*

```python
_NATIVE_NETWORK_TYPE = _NetworkKinetics
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L383-L383)

## particula.dynamics.chemistry.binding._NATIVE_PHOTOLYSIS

*attribute* · *module attribute*

```python
_NATIVE_PHOTOLYSIS = _PhotolysisKinetics.extent_rates
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L381-L381)

## particula.dynamics.chemistry.binding._NATIVE_PHOTOLYSIS_TYPE

*attribute* · *module attribute*

```python
_NATIVE_PHOTOLYSIS_TYPE = _PhotolysisKinetics
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L384-L384)

## particula.dynamics.chemistry.binding._NATIVE_TENDENCY

*attribute* · *module attribute*

```python
_NATIVE_TENDENCY = MolarKinetics.rate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L379-L379)

## particula.dynamics.chemistry.binding._NATIVE_THERMAL

*attribute* · *module attribute*

```python
_NATIVE_THERMAL = _thermal_rates
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L377-L377)

## particula.dynamics.chemistry.binding.BoundMechanism

*class* · *dataclass*

```python
class BoundMechanism
```

Immutable layout and mechanism shared by CPU and device preparation.

Matrix rows are reactions and columns follow the mechanism species order.
Concentrations supplied to rate and Jacobian evaluation are mol/m³ of air.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L93-L283)

### particula.dynamics.chemistry.binding.BoundMechanism._catalog_fingerprint

*attribute* · *class attribute* · *instance attribute*

```python
_catalog_fingerprint: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L115-L115)

### particula.dynamics.chemistry.binding.BoundMechanism.catalog_channels

*attribute* · *class attribute* · *instance attribute*

```python
catalog_channels: tuple[str, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L111-L111)

### particula.dynamics.chemistry.binding.BoundMechanism.catalog_record

*attribute* · *class attribute* · *instance attribute*

```python
catalog_record: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L110-L110)

### particula.dynamics.chemistry.binding.BoundMechanism.evolving_oxygen

*attribute* · *class attribute* · *instance attribute*

```python
evolving_oxygen: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L112-L112)

### particula.dynamics.chemistry.binding.BoundMechanism.gas_names

*attribute* · *instance attribute*

```python
gas_names: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L102-L102)

### particula.dynamics.chemistry.binding.BoundMechanism.indices

*attribute* · *instance attribute*

```python
indices: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L103-L103)

### particula.dynamics.chemistry.binding.BoundMechanism.mechanism

*attribute* · *instance attribute*

```python
mechanism: ReactionMechanism
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L101-L101)

### particula.dynamics.chemistry.binding.BoundMechanism.molar_masses

*attribute* · *instance attribute*

```python
molar_masses: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L104-L104)

### particula.dynamics.chemistry.binding.BoundMechanism.orders

*attribute* · *instance attribute*

```python
orders: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L106-L106)

### particula.dynamics.chemistry.binding.BoundMechanism.parameters

*attribute* · *instance attribute*

```python
parameters: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L107-L107)

### particula.dynamics.chemistry.binding.BoundMechanism.stoichiometry

*attribute* · *instance attribute*

```python
stoichiometry: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L105-L105)

### particula.dynamics.chemistry.binding.BoundMechanism.requires_excess_oxygen

*property*

```python
requires_excess_oxygen
```

Whether this channel needs the locked oxygen-rich approximation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L118-L126)

### particula.dynamics.chemistry.binding.BoundMechanism.requires_falloff

*property*

```python
requires_falloff
```

Whether this binding uses EAM HO2NO2 falloff.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L139-L141)

### particula.dynamics.chemistry.binding.BoundMechanism.requires_photolysis

*property*

```python
requires_photolysis
```

Whether a reaction needs a supplied branch frequency.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L134-L136)

### particula.dynamics.chemistry.binding.BoundMechanism.requires_pressure

*property*

```python
requires_pressure
```

Whether an EAM rate needs the current total air bath.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L144-L149)

### particula.dynamics.chemistry.binding.BoundMechanism.requires_species_lock

*property*

```python
requires_species_lock
```

Whether the gas identity is local to one proposed MCM correction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L129-L131)

### particula.dynamics.chemistry.binding.BoundMechanism.__init__

*method*

```python
def __init__(mechanism: ReactionMechanism, gas_names: tuple[str, ...], indices: tuple[int, ...], molar_masses: tuple[float, ...], stoichiometry: tuple, orders: tuple, parameters: tuple, catalog_record: str | None = None, catalog_channels: tuple[str, ...] = (), evolving_oxygen: bool = False, _catalog_fingerprint: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L0-L0)

### particula.dynamics.chemistry.binding.BoundMechanism._check_catalog_binding

*method*

```python
def _check_catalog_binding()
```

Validate the immutable source binding at public entry points.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L195-L227)

### particula.dynamics.chemistry.binding.BoundMechanism._from_gas

*method* · *classmethod*

```python
def _from_gas(mechanism, gas, overrides)
```

Compile before attaching the catalog record for restricted laws.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L165-L182)

### particula.dynamics.chemistry.binding.BoundMechanism._kinetics

*method*

```python
def _kinetics(temperature, *, pressure=None)
```

Use current conditions after checking the binding at setup.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L234-L272)

### particula.dynamics.chemistry.binding.BoundMechanism._network_kinetics

*method*

```python
def _network_kinetics(temperature, index, branch)
```

Keep the time-dependent channel out of the thermal rate table.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L274-L283)

### particula.dynamics.chemistry.binding.BoundMechanism.from_gas

*method* · *classmethod*

```python
def from_gas(mechanism, gas, overrides)
```

Compile layout indices, balance checks and rate parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L151-L163)

### particula.dynamics.chemistry.binding.BoundMechanism.kinetics

*method*

```python
def kinetics(temperature, *, pressure=None)
```

Evaluate at fixed K and, for E3SM, total pressure in Pa.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L229-L232)

### particula.dynamics.chemistry.binding.BoundMechanism.validate

*method*

```python
def validate(gas)
```

Reject a stale ordered layout or mass before evaluating chemistry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L184-L193)

## particula.dynamics.chemistry.binding.MolarKinetics

*class* · *dataclass*

```python
class MolarKinetics
```

Rate of concentration change in mol/m³/s and its state derivative.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L344-L371)

### particula.dynamics.chemistry.binding.MolarKinetics.coefficients

*attribute* · *instance attribute*

```python
coefficients: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L350-L350)

### particula.dynamics.chemistry.binding.MolarKinetics.net

*attribute* · *instance attribute*

```python
net: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L348-L348)

### particula.dynamics.chemistry.binding.MolarKinetics.orders

*attribute* · *instance attribute*

```python
orders: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L349-L349)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L352-L354)

### particula.dynamics.chemistry.binding.MolarKinetics.jacobian

*method*

```python
def jacobian(time, state)
```

Evaluate the rate derivative even at zero concentration.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L360-L371)

### particula.dynamics.chemistry.binding.MolarKinetics.rate

*method*

```python
def rate(time, state)
```

Evaluate all reaction extents before summing species tendencies.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L356-L358)

## particula.dynamics.chemistry.binding._NetworkKinetics

*class* · *dataclass*

```python
class _NetworkKinetics
```

Couple a supplied branch to thermal channels at each CPU stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L300-L314)

### particula.dynamics.chemistry.binding._NetworkKinetics.branch

*attribute* · *instance attribute*

```python
branch: _PhotolysisKinetics
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L308-L308)

### particula.dynamics.chemistry.binding._NetworkKinetics.index

*attribute* · *instance attribute*

```python
index: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L307-L307)

### particula.dynamics.chemistry.binding._NetworkKinetics.net

*attribute* · *instance attribute*

```python
net: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L304-L304)

### particula.dynamics.chemistry.binding._NetworkKinetics.orders

*attribute* · *instance attribute*

```python
orders: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L305-L305)

### particula.dynamics.chemistry.binding._NetworkKinetics.thermal

*attribute* · *instance attribute*

```python
thermal: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L306-L306)

### particula.dynamics.chemistry.binding._NetworkKinetics.__init__

*method*

```python
def __init__(net: np.ndarray, orders: np.ndarray, thermal: np.ndarray, index: int, branch: _PhotolysisKinetics) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L0-L0)

### particula.dynamics.chemistry.binding._NetworkKinetics.extent_rates

*method*

```python
def extent_rates(state, frequency)
```

Use the same trial inventory for all channels in mol/m³/s.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L310-L314)

## particula.dynamics.chemistry.binding._PhotolysisKinetics

*class* · *dataclass*

```python
class _PhotolysisKinetics
```

First-order flux for one supplied branch in mol/m³/s.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L317-L341)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.duration

*attribute* · *instance attribute*

```python
duration: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L324-L324)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.net

*attribute* · *instance attribute*

```python
net: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L321-L321)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.reactant

*attribute* · *instance attribute*

```python
reactant: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L322-L322)

### particula.dynamics.chemistry.binding._PhotolysisKinetics.tolerance

*attribute* · *instance attribute*

```python
tolerance: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L323-L323)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L326-L341)

## particula.dynamics.chemistry.binding._compile_network

*function*

```python
def _compile_network(mechanism, species, masses)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L74-L90)

## particula.dynamics.chemistry.binding._gas_indices

*function*

```python
def _gas_indices(species, names, overrides)
```

Report every ambiguous or missing gas target before reading state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L46-L63)

## particula.dynamics.chemistry.binding._resolve_species

*function*

```python
def _resolve_species(mechanism, gas, overrides)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L23-L43)

## particula.dynamics.chemistry.binding._sparse_stoichiometry

*function*

```python
def _sparse_stoichiometry(rows)
```

Compile reaction offsets, affected columns and signed coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L66-L71)

## particula.dynamics.chemistry.binding._thermal_rates

*function*

```python
def _thermal_rates(parameters, temperature)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/binding.py#L286-L297)
