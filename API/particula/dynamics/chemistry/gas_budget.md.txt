# particula.dynamics.chemistry.gas_budget

*module*

Native CPU gas accounting on transactional aerosol extension fields.

The gas row owns concentrations. Only the rounding error of the kg/m³
conversion supplements it. Comparing with the last publication distinguishes
an intervening writer from a continuation of the same compensated sum.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L1-L1)

## particula.dynamics.chemistry.gas_budget._PREFIX

*attribute* · *module attribute*

```python
_PREFIX = 'gas_chemistry.'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L32-L32)

## particula.dynamics.chemistry.gas_budget._STATS

*attribute* · *module attribute*

```python
_STATS = tuple(asdict(StepStatistics()))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L33-L33)

## particula.dynamics.chemistry.gas_budget._GasBudget

*class*

```python
class _GasBudget
```

Describe one CPU ledger. All evolving values live on the aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L145-L466)

### particula.dynamics.chemistry.gas_budget._GasBudget.channels

*attribute* · *instance attribute*

```python
channels = range(len(bound.mechanism.reactions))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L173-L173)

### particula.dynamics.chemistry.gas_budget._GasBudget.columns

*attribute* · *instance attribute*

```python
columns = [i for (i, fixed) in zip(self.indices, self.fixed, strict=True) if fixed]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L168-L172)

### particula.dynamics.chemistry.gas_budget._GasBudget.fixed

*attribute* · *instance attribute*

```python
fixed = _ownership(bound, names, prescribed, self.schedule)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L166-L166)

### particula.dynamics.chemistry.gas_budget._GasBudget.identity

*attribute* · *instance attribute*

```python
identity = ('gas-budget/2', self.fixed, self.schedule.record if self.schedule else None, bound.catalog_record, bound.catalog_channels, bound.evolving_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L174-L181)

### particula.dynamics.chemistry.gas_budget._GasBudget.indices

*attribute* · *instance attribute*

```python
indices = list(bound.indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L167-L167)

### particula.dynamics.chemistry.gas_budget._GasBudget.schedule

*attribute* · *instance attribute*

```python
schedule = None if forcing is None else _read_forcing(forcing, bound, names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L157-L161)

### particula.dynamics.chemistry.gas_budget._GasBudget.specs

*attribute* · *instance attribute*

```python
specs = tuple(_specs((name, process.configuration(), self.identity), len(self.channels)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L182-L187)

### particula.dynamics.chemistry.gas_budget._GasBudget.__init__

*method*

```python
def __init__(process, name, prescribed, forcing)
```

Freeze input identity and define native field schemas.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L148-L187)

### particula.dynamics.chemistry.gas_budget._GasBudget._exposure

*method*

```python
def _exposure(bound, concentrations, origin, stop)
```

Recover the integral from the original knots, independent of cuts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L404-L421)

### particula.dynamics.chemistry.gas_budget._GasBudget._ledger

*method*

```python
def _ledger(bound, aerosol, box)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L376-L402)

### particula.dynamics.chemistry.gas_budget._GasBudget._register

*method*

```python
def _register(aerosol, time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L222-L230)

### particula.dynamics.chemistry.gas_budget._GasBudget.advance

*method*

```python
def advance(process, aerosol, start, stop)
```

Stage one box, its accepted roundoff and its complete budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L318-L374)

### particula.dynamics.chemistry.gas_budget._GasBudget.check

*method*

```python
def check(aerosol, time=None)
```

Reject resets, changed sample volume and competing gas writers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L255-L271)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_interval

*method*

```python
def check_interval(start, stop, dt, count)
```

Reject collapsed substeps before even the first writer runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L241-L253)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_neighbor

*method*

```python
def check_neighbor(process, aerosol)
```

Reject known conflicting writers before starting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L273-L288)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_time

*method*

```python
def check_time(time)
```

Require a supported elapsed time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L232-L239)

### particula.dynamics.chemistry.gas_budget._GasBudget.extents

*method*

```python
def extents(fields, box)
```

Return cumulative mol/m³ in bound reaction order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L314-L316)

### particula.dynamics.chemistry.gas_budget._GasBudget.initialize

*method*

```python
def initialize(aerosol, bound, time)
```

Validate all boxes before registering any fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L189-L220)

### particula.dynamics.chemistry.gas_budget._GasBudget.inventory

*method*

```python
def inventory(aerosol, box, masses)
```

Rebase only columns written since the previous chemistry step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L290-L312)

### particula.dynamics.chemistry.gas_budget._GasBudget.report

*method*

```python
def report(process, aerosol, box)
```

Reconstruct detached diagnostics from accepted native arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L438-L466)

### particula.dynamics.chemistry.gas_budget._GasBudget.validate_boundary

*method*

```python
def validate_boundary(process, aerosol, time)
```

Verify every detached report before committing an entire cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L423-L436)

## particula.dynamics.chemistry.gas_budget._gas_writers

*function*

```python
def _gas_writers(process, aerosol)
```

Resolve native writer columns against the current full gas order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L58-L113)

## particula.dynamics.chemistry.gas_budget._ownership

*function*

```python
def _ownership(bound, names, prescribed, schedule)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L36-L55)

## particula.dynamics.chemistry.gas_budget._specs

*function*

```python
def _specs(identity, count)
```

Use one scalar per channel, independent of the native gas width.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L116-L142)
