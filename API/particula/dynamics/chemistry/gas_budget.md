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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L38-L38)

## particula.dynamics.chemistry.gas_budget._STATS

*attribute* · *module attribute*

```python
_STATS = tuple(asdict(StepStatistics()))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L39-L39)

## particula.dynamics.chemistry.gas_budget._GasBudget

*class*

```python
class _GasBudget
```

Describe one CPU ledger. All evolving values live on the aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L197-L778)

### particula.dynamics.chemistry.gas_budget._GasBudget.channels

*attribute* · *instance attribute*

```python
channels = range(len(bound.mechanism.reactions))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L251-L251)

### particula.dynamics.chemistry.gas_budget._GasBudget.columns

*attribute* · *instance attribute*

```python
columns = [i for (i, fixed) in zip(self.indices, self.fixed, strict=True) if fixed]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L223-L227)

### particula.dynamics.chemistry.gas_budget._GasBudget.excess_oxygen

*attribute* · *instance attribute*

```python
excess_oxygen = bound.requires_excess_oxygen
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L228-L228)

### particula.dynamics.chemistry.gas_budget._GasBudget.fixed

*attribute* · *instance attribute*

```python
fixed = _ownership(bound, names, prescribed, self.schedule)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L221-L221)

### particula.dynamics.chemistry.gas_budget._GasBudget.identity

*attribute* · *instance attribute*

```python
identity = ('gas-budget/2', self.fixed, self.schedule.record if self.schedule else None, bound.catalog_record, bound.catalog_channels, bound.evolving_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L252-L259)

### particula.dynamics.chemistry.gas_budget._GasBudget.indices

*attribute* · *instance attribute*

```python
indices = list(bound.indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L222-L222)

### particula.dynamics.chemistry.gas_budget._GasBudget.inert

*attribute* · *instance attribute*

```python
inert = [i for i in range(len(bound.gas_names)) if i not in self.indices]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L238-L240)

### particula.dynamics.chemistry.gas_budget._GasBudget.inventory_field

*attribute* · *instance attribute*

```python
inventory_field = 'O2' if self.excess_oxygen else 'species'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L232-L232)

### particula.dynamics.chemistry.gas_budget._GasBudget.isolated

*attribute* · *instance attribute*

```python
isolated = self.excess_oxygen or self.species_lock
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L230-L230)

### particula.dynamics.chemistry.gas_budget._GasBudget.isolated_binding

*attribute* · *instance attribute*

```python
isolated_binding = bound
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L236-L236)

### particula.dynamics.chemistry.gas_budget._GasBudget.locked_initial

*attribute* · *instance attribute*

```python
locked_initial = tuple(json.loads(bound.catalog_record)['initial_kg_m3'])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L233-L235)

### particula.dynamics.chemistry.gas_budget._GasBudget.masses

*attribute* · *instance attribute*

```python
masses = bound.molar_masses
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L237-L237)

### particula.dynamics.chemistry.gas_budget._GasBudget.schedule

*attribute* · *instance attribute*

```python
schedule = None if forcing is None else _read_forcing(forcing, bound, names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L212-L216)

### particula.dynamics.chemistry.gas_budget._GasBudget.species_lock

*attribute* · *instance attribute*

```python
species_lock = bound.requires_species_lock
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L229-L229)

### particula.dynamics.chemistry.gas_budget._GasBudget.specs

*attribute* · *instance attribute*

```python
specs = tuple(_specs((name, process.configuration(), self.identity), len(self.channels)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L262-L267)

### particula.dynamics.chemistry.gas_budget._GasBudget.__init__

*method*

```python
def __init__(process, name, prescribed, forcing, photolysis)
```

Freeze input identity and define native field schemas.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L200-L267)

### particula.dynamics.chemistry.gas_budget._GasBudget._check_isolated_history

*method*

```python
def _check_isolated_history(aerosol)
```

Check clock, initial inventory and exclusive ownership.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L361-L402)

### particula.dynamics.chemistry.gas_budget._GasBudget._check_isolated_inventory

*method*

```python
def _check_isolated_inventory(fields, molar)
```

Check evolving gas amounts against the accepted extent in mol/m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L339-L359)

### particula.dynamics.chemistry.gas_budget._GasBudget._check_isolated_targets

*method*

```python
def _check_isolated_targets(aerosol)
```

Match every maintained gas to its fixed or scheduled density.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L455-L479)

### particula.dynamics.chemistry.gas_budget._GasBudget._check_oxygen_step

*method*

```python
def _check_oxygen_step(final, errors, density, masses)
```

Require adequate O2 in solver and storage units before staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L555-L560)

### particula.dynamics.chemistry.gas_budget._GasBudget._exposure

*method*

```python
def _exposure(bound, concentrations, origin, stop)
```

Recover the integral from the original knots, independent of cuts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L710-L727)

### particula.dynamics.chemistry.gas_budget._GasBudget._ledger

*method*

```python
def _ledger(bound, aerosol, box)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L682-L708)

### particula.dynamics.chemistry.gas_budget._GasBudget._oxygen_decay

*method*

```python
def _oxygen_decay(bound, kinetics)
```

Identify isolated first-order losses independent of O2 supply.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L562-L573)

### particula.dynamics.chemistry.gas_budget._GasBudget._register

*method*

```python
def _register(aerosol, time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L302-L310)

### particula.dynamics.chemistry.gas_budget._GasBudget._stage_kinetics

*method*

```python
def _stage_kinetics(process, aerosol, initial, extents)
```

Select coupled rates or the isolated first-order decay model.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L575-L612)

### particula.dynamics.chemistry.gas_budget._GasBudget.advance

*method*

```python
def advance(process, aerosol, start, stop)
```

Stage one box, its accepted roundoff and its complete budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L614-L680)

### particula.dynamics.chemistry.gas_budget._GasBudget.check

*method*

```python
def check(aerosol, time=None)
```

Reject resets, changed sample volume and competing gas writers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L481-L499)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_interval

*method*

```python
def check_interval(start, stop, dt, count)
```

Reject collapsed substeps before even the first writer runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L325-L337)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_isolated

*method*

```python
def check_isolated(aerosol, *, initial=False)
```

Validate isolated gas inventories and any required oxygen supply.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L404-L453)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_neighbor

*method*

```python
def check_neighbor(process, aerosol)
```

Reject known conflicting writers before starting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L501-L525)

### particula.dynamics.chemistry.gas_budget._GasBudget.check_time

*method*

```python
def check_time(time)
```

Require a supported elapsed time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L312-L323)

### particula.dynamics.chemistry.gas_budget._GasBudget.extents

*method*

```python
def extents(fields, box)
```

Return cumulative mol/m³ in bound reaction order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L551-L553)

### particula.dynamics.chemistry.gas_budget._GasBudget.initialize

*method*

```python
def initialize(aerosol, bound, time)
```

Validate all boxes before registering any fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L269-L300)

### particula.dynamics.chemistry.gas_budget._GasBudget.inventory

*method*

```python
def inventory(aerosol, box, masses)
```

Rebase only columns written since the previous chemistry step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L527-L549)

### particula.dynamics.chemistry.gas_budget._GasBudget.report

*method*

```python
def report(process, aerosol, box)
```

Reconstruct detached diagnostics from accepted native arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L744-L778)

### particula.dynamics.chemistry.gas_budget._GasBudget.validate_boundary

*method*

```python
def validate_boundary(process, aerosol, time)
```

Verify every detached report before committing an entire cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L729-L742)

## particula.dynamics.chemistry.gas_budget._affected_channels

*function*

```python
def _affected_channels(bound, index)
```

Identify both net transfers and kinetic uses of a gas column.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L42-L53)

## particula.dynamics.chemistry.gas_budget._compile_photolysis

*function*

```python
def _compile_photolysis(bound, data)
```

Keep catalog histories inside their verified, isolated binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L171-L194)

## particula.dynamics.chemistry.gas_budget._gas_writers

*function*

```python
def _gas_writers(process, aerosol)
```

Resolve native writer columns against the current full gas order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L84-L139)

## particula.dynamics.chemistry.gas_budget._ownership

*function*

```python
def _ownership(bound, names, prescribed, schedule)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L56-L81)

## particula.dynamics.chemistry.gas_budget._specs

*function*

```python
def _specs(identity, count)
```

Use one scalar per channel, independent of the native gas width.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/gas_budget.py#L142-L168)
