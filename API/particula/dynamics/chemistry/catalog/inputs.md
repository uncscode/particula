# particula.dynamics.chemistry.catalog.inputs

*module*

Describe quantities at the catalog, host and native box boundaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L1-L1)

## particula.dynamics.chemistry.catalog.inputs.HISTORY

*attribute* · *module attribute*

```python
HISTORY = 'throughout interval'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L20-L20)

## particula.dynamics.chemistry.catalog.inputs.INITIAL

*attribute* · *module attribute*

```python
INITIAL = 'initial'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L21-L21)

## particula.dynamics.chemistry.catalog.inputs.NATIVE

*attribute* · *module attribute*

```python
NATIVE = 'native gas contract'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L23-L23)

## particula.dynamics.chemistry.catalog.inputs.NONNEGATIVE

*attribute* · *module attribute*

```python
NONNEGATIVE = 'finite >= 0'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L18-L18)

## particula.dynamics.chemistry.catalog.inputs.POSITIVE

*attribute* · *module attribute*

```python
POSITIVE = 'finite > 0'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L19-L19)

## particula.dynamics.chemistry.catalog.inputs.PROVISIONAL

*attribute* · *module attribute*

```python
PROVISIONAL = 'provisional, verify with host'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L25-L25)

## particula.dynamics.chemistry.catalog.inputs.SOURCE

*attribute* · *module attribute*

```python
SOURCE = 'source fields, verify host interpretation'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L24-L24)

## particula.dynamics.chemistry.catalog.inputs.STATIC

*attribute* · *module attribute*

```python
STATIC = 'constant'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L22-L22)

## particula.dynamics.chemistry.catalog.inputs.Input

*class* · *dataclass*

```python
class Input
```

One specification. Only identical requirements share a channel list.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L28-L42)

### particula.dynamics.chemistry.catalog.inputs.Input.basis

*attribute* · *instance attribute*

```python
basis: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L34-L34)

### particula.dynamics.chemistry.catalog.inputs.Input.dimensions

*attribute* · *class attribute* · *instance attribute*

```python
dimensions: str = 'box'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L37-L37)

### particula.dynamics.chemistry.catalog.inputs.Input.evidence

*attribute* · *class attribute* · *instance attribute*

```python
evidence: str = SOURCE
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L41-L41)

### particula.dynamics.chemistry.catalog.inputs.Input.provider

*attribute* · *instance attribute*

```python
provider: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L35-L35)

### particula.dynamics.chemistry.catalog.inputs.Input.quantity

*attribute* · *instance attribute*

```python
quantity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L32-L32)

### particula.dynamics.chemistry.catalog.inputs.Input.range

*attribute* · *class attribute* · *instance attribute*

```python
range: str | None = NONNEGATIVE
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L38-L38)

### particula.dynamics.chemistry.catalog.inputs.Input.role

*attribute* · *instance attribute*

```python
role: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L36-L36)

### particula.dynamics.chemistry.catalog.inputs.Input.species

*attribute* · *class attribute* · *instance attribute*

```python
species: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L42-L42)

### particula.dynamics.chemistry.catalog.inputs.Input.status

*attribute* · *class attribute* · *instance attribute*

```python
status: str = 'required'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L40-L40)

### particula.dynamics.chemistry.catalog.inputs.Input.time_support

*attribute* · *class attribute* · *instance attribute*

```python
time_support: str = HISTORY
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L39-L39)

### particula.dynamics.chemistry.catalog.inputs.Input.units

*attribute* · *instance attribute*

```python
units: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L33-L33)

### particula.dynamics.chemistry.catalog.inputs.Input.__init__

*method*

```python
def __init__(quantity: str, units: str | None, basis: str, provider: str, role: str, dimensions: str = 'box', range: str | None = NONNEGATIVE, time_support: str = HISTORY, status: str = 'required', evidence: str = SOURCE, species: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L0-L0)

## particula.dynamics.chemistry.catalog.inputs._cmaq_temperature

*function*

```python
def _cmaq_temperature(expr)
```

Check standard thermal terms, without assigning a host rate law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L355-L373)

## particula.dynamics.chemistry.catalog.inputs._eam_conditions

*function*

```python
def _eam_conditions(evidence)
```

Share the domain of the two EAM box comparisons.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L775-L792)

## particula.dynamics.chemistry.catalog.inputs._environment

*function*

```python
def _environment(row, tokens)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L446-L540)

## particula.dynamics.chemistry.catalog.inputs._forcing

*function*

```python
def _forcing(row, tokens)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L543-L644)

## particula.dynamics.chemistry.catalog.inputs._inventory

*function*

```python
def _inventory(row, consumed)
```

Separate actual native columns from provisional source candidates.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L45-L127)

## particula.dynamics.chemistry.catalog.inputs._operator_inputs

*function*

```python
def _operator_inputs(operator)
```

Trace conditional conversions separately from intrinsic rate terms.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L386-L443)

## particula.dynamics.chemistry.catalog.inputs._operator_temperature

*function*

```python
def _operator_temperature(row)
```

Recognize temperature terms in supported source dialects.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L376-L383)

## particula.dynamics.chemistry.catalog.inputs._prefactor

*function*

```python
def _prefactor(row)
```

Resolve the raw source convention only for a supported order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L130-L151)

## particula.dynamics.chemistry.catalog.inputs._rates

*function*

```python
def _rates(row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L177-L239)

## particula.dynamics.chemistry.catalog.inputs._reservoirs

*function*

```python
def _reservoirs(row, tokens)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L242-L325)

## particula.dynamics.chemistry.catalog.inputs._ro2_inputs

*function*

```python
def _ro2_inputs()
```

Separate diagnostic source quantities from native gas inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L841-L889)

## particula.dynamics.chemistry.catalog.inputs._soap

*function*

```python
def _soap(row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L647-L733)

## particula.dynamics.chemistry.catalog.inputs._source_parameters

*function*

```python
def _source_parameters(row)
```

Keep the imported convention separate from any effective host law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L154-L174)

## particula.dynamics.chemistry.catalog.inputs._temperature_evidence

*function*

```python
def _temperature_evidence(row, tokens)
```

Identify a required temperature without treating a denial as a law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L328-L352)

## particula.dynamics.chemistry.catalog.inputs.channel_inputs

*function*

```python
def channel_inputs(row, consumed)
```

Yield input and derived quantity contracts without supplying values.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L892-L920)

## particula.dynamics.chemistry.catalog.inputs.falloff_inputs

*function*

```python
def falloff_inputs(reaction)
```

Describe the opt-in isolated EAM box separately from generic export.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L822-L838)

## particula.dynamics.chemistry.catalog.inputs.ho2_self_inputs

*function*

```python
def ho2_self_inputs(reaction)
```

Describe the isolated water-enhanced channel, including O2.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L795-L819)

## particula.dynamics.chemistry.catalog.inputs.photolysis_inputs

*function*

```python
def photolysis_inputs(reaction)
```

Describe the isolated box with supplied J, apart from raw deck facts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/inputs.py#L736-L772)
