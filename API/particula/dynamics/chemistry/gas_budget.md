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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L34-L34)

## particula.dynamics.chemistry.gas_budget._STATS

*attribute* · *module attribute*

```python
_STATS = tuple(asdict(StepStatistics()))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L35-L35)

## particula.dynamics.chemistry.gas_budget._GasBudget

*class*

```python
class _GasBudget
```

Describe one CPU ledger. All evolving values live on the aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L167-L528)

### particula.dynamics.chemistry.gas_budget._GasBudget.channels

*attribute* · *instance attribute*

```python
channels = range(len(bound.mechanism.reactions))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L200-L200)

### particula.dynamics.chemistry.gas_budget._GasBudget.columns

*attribute* · *instance attribute*

```python
columns = [i for (i, fixed) in zip(self.indices, self.fixed, strict=True) if fixed]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L195-L199)

### particula.dynamics.chemistry.gas_budget._GasBudget.fixed

*attribute* · *instance attribute*

```python
fixed = _ownership(bound, names, prescribed, self.schedule)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L193-L193)

### particula.dynamics.chemistry.gas_budget._GasBudget.identity

*attribute* · *instance attribute*

```python
identity = ('gas-budget/2', self.fixed, self.schedule.record if self.schedule else None, bound.catalog_record, bound.catalog_channels, bound.evolving_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L201-L208)

### particula.dynamics.chemistry.gas_budget._GasBudget.indices

*attribute* · *instance attribute*

```python
indices = list(bound.indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L194-L194)

### particula.dynamics.chemistry.gas_budget._GasBudget.photolysis

*attribute* · *instance attribute*

```python
photolysis = _Photolysis.from_binding(bound) if bound.requires_photolysis else None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L177-L181)

### particula.dynamics.chemistry.gas_budget._GasBudget.schedule

*attribute* · *instance attribute*

```python
schedule = None if forcing is None else _read_forcing(forcing, bound, names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L184-L188)

### particula.dynamics.chemistry.gas_budget._GasBudget.specs

*attribute* · *instance attribute*

```python
specs = tuple(_specs((name, process.configuration(), self.identity), len(self.channels)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L209-L214)

### particula.dynamics.chemistry.gas_budget._GasBudget.__init__

*method*

```python
def __init__(process, name, prescribed, forcing)
```

Freeze input identity and define native field schemas.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L170-L214)

### particula.dynamics.chemistry.gas_budget._GasBudget._exposure

*method*

```python
def _exposure(bound, concentrations, origin, stop)
```

Recover the integral from the original knots, independent of cuts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L462-L479)

### particula.dynamics.chemistry.gas_budget._GasBudget._ledger

*method*

```python
def _ledger(bound, aerosol, box)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L434-L460)

### particula.dynamics.chemistry.gas_budget._GasBudget._register

*method*

```python
def _register(aerosol, time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L249-L257)

### particula.dynamics.chemistry.gas_budget._GasBudget.advance

*method*

```python
def advance(process, aerosol, start, stop)
```

Stage one box, its accepted roundoff and its complete budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L349-L432)

### particula.dynamics.chemistry.gas_budget._GasBudget.check

*method*

```python
def check(aerosol, time=None)
```

Reject resets, changed sample volume and competing gas writers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L286-L302)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_interval

*method*

```python
def check_interval(start, stop, dt, count)
```

Reject collapsed substeps before even the first writer runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L272-L284)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_neighbor

*method*

```python
def check_neighbor(process, aerosol)
```

Reject known conflicting writers before starting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L304-L319)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_time

*method*

```python
def check_time(time)
```

Require a supported elapsed time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L259-L270)

### particula.dynamics.chemistry.gas_budget._GasBudget.extents

*method*

```python
def extents(fields, box)
```

Return cumulative mol/m³ in bound reaction order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L345-L347)

### particula.dynamics.chemistry.gas_budget._GasBudget.initialize

*method*

```python
def initialize(aerosol, bound, time)
```

Validate all boxes before registering any fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L216-L247)

### particula.dynamics.chemistry.gas_budget._GasBudget.inventory

*method*

```python
def inventory(aerosol, box, masses)
```

Rebase only columns written since the previous chemistry step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L321-L343)

### particula.dynamics.chemistry.gas_budget._GasBudget.report

*method*

```python
def report(process, aerosol, box)
```

Reconstruct detached diagnostics from accepted native arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L496-L528)

### particula.dynamics.chemistry.gas_budget._GasBudget.validate_boundary

*method*

```python
def validate_boundary(process, aerosol, time)
```

Verify every detached report before committing an entire cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L481-L494)

## particula.dynamics.chemistry.gas_budget._affected_channels

*function*

```python
def _affected_channels(bound, index)
```

Identify both net transfers and kinetic uses of a gas column.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L38-L49)

## particula.dynamics.chemistry.gas_budget._gas_writers

*function*

```python
def _gas_writers(process, aerosol)
```

Resolve native writer columns against the current full gas order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L80-L135)

## particula.dynamics.chemistry.gas_budget._ownership

*function*

```python
def _ownership(bound, names, prescribed, schedule)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L52-L77)

## particula.dynamics.chemistry.gas_budget._specs

*function*

```python
def _specs(identity, count)
```

Use one scalar per channel, independent of the native gas width.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L138-L164)
