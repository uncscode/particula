# particula.execution.condensation_ode

*module*

Native CPU condensation as explicitly declared continuous mass rates.

The owner detaches initial state and process configuration. Trial coordinates
are scaled per-particle kg and gas kg/m3, with independent absolute tolerances.
Full species maps, resolved counts/volume and PDF quadrature remain native.
This path integrates isothermal rates, not inventory-limited finite-step maps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L1-L1)

## particula.execution.condensation_ode.CondensationODE

*class*

```python
class CondensationODE
```

Own detached native state and one shared deterministic CPU controller.

particle_atol is per-particle kg; gas_atol is kg/m3. Both accept scalars or
their full native array shape. rtol is dimensionless. All boxes share one
accepted clock and a maximum component error, so no small box/species can
be hidden in an average. Forcing, if supplied, is a pure function of time
returning (temperature[K], pressure[Pa]), each scalar or one value per box.
EnvironmentForcing tables impose knot boundaries; opaque discontinuous
callbacks require explicit run boundaries. Full evaporation of an
active slot is a domain boundary; unsupported crossings fail at min_step.

Statistical particles use physical number-weighted nodes on each mass
flank. The controller measures mass error at each mapped node; snapshots
reconstruct the deformed distribution from accepted node coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L28-L382)

### particula.execution.condensation_ode.CondensationODE._base

*attribute* · *instance attribute*

```python
_base = _cpu_batch.detached(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L106-L106)

### particula.execution.condensation_ode.CondensationODE._forcing

*attribute* · *instance attribute*

```python
_forcing = forcing
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L122-L122)

### particula.execution.condensation_ode.CondensationODE._gas_indices

*attribute* · *instance attribute*

```python
_gas_indices = tuple(gas_indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L162-L162)

### particula.execution.condensation_ode.CondensationODE._initial_physical

*attribute* · *instance attribute*

```python
_initial_physical = values.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L175-L175)

### particula.execution.condensation_ode.CondensationODE._initial_scaled

*attribute* · *instance attribute*

```python
_initial_scaled = values / self._scale
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L176-L176)

### particula.execution.condensation_ode.CondensationODE._layout_time

*attribute* · *instance attribute*

```python
_layout_time = self.solver.time
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L210-L210)

### particula.execution.condensation_ode.CondensationODE._linear_strategy

*attribute* · *instance attribute*

```python
_linear_strategy = self._strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L109-L109)

### particula.execution.condensation_ode.CondensationODE._maps

*attribute* · *instance attribute*

```python
_maps = []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L135-L135)

### particula.execution.condensation_ode.CondensationODE._mass_count

*attribute* · *instance attribute*

```python
_mass_count = len(self._mass_indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L163-L163)

### particula.execution.condensation_ode.CondensationODE._mass_indices

*attribute* · *instance attribute*

```python
_mass_indices = tuple(mass_indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L161-L161)

### particula.execution.condensation_ode.CondensationODE._scale

*attribute* · *instance attribute*

```python
_scale = np.array(mass_scale + gas_scale)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L174-L174)

### particula.execution.condensation_ode.CondensationODE._shape

*attribute* · *instance attribute*

```python
_shape = aerosol.particles.masses.shape
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L132-L132)

### particula.execution.condensation_ode.CondensationODE._statistical_layout

*attribute* · *instance attribute*

```python
_statistical_layout = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L89-L89)

### particula.execution.condensation_ode.CondensationODE._strategy

*attribute* · *instance attribute*

```python
_strategy = deepcopy(strategy)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L107-L107)

### particula.execution.condensation_ode.CondensationODE._viscosity

*attribute* · *instance attribute*

```python
_viscosity = None if dynamic_viscosity is None else self._tolerances(dynamic_viscosity, (aerosol.particles.n_boxes), 'dynamic_viscosity').copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L123-L131)

### particula.execution.condensation_ode.CondensationODE._weights

*attribute* · *instance attribute*

```python
_weights = []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L136-L136)

### particula.execution.condensation_ode.CondensationODE.problem

*attribute* · *instance attribute*

```python
problem = ODEProblem(self._rate, self._admissible, self._jacobian, self._partial_time, validate_candidate=self._rate if getattr(self._strategy.activity_strategy, 'prepared_provider_version', None) == 1 else None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L185-L200)

### particula.execution.condensation_ode.CondensationODE.solver

*attribute* · *instance attribute*

```python
solver = AdaptiveSolver(self.problem, self._initial_scaled, time=time, method=method, atol=tolerance / self._scale, rtol=rtol, **controls)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L201-L209)

### particula.execution.condensation_ode.CondensationODE.time

*property*

```python
time
```

Return accepted absolute time [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L365-L367)

### particula.execution.condensation_ode.CondensationODE.__init__

*method*

```python
def __init__(aerosol, strategy, *, particle_atol=1e-24, gas_atol=1e-12, rtol=1e-05, time=0.0, method='rk23', forcing=None, dynamic_viscosity=None, statistical_water_index=None, statistical_flank_intervals=1, **controls)
```

Validate physics and construct scaled continuous coordinates.

**Parameters**

- `aerosol` — Native aerosol with resolved, sectional or statistical particle storage.
- `strategy` — Isothermal native condensation strategy. Staggered strategies provide their continuous transfer rate.
- `particle_atol` (default: `1e-24`) — Absolute error tolerance per member (kg), scalar or the physical node mass array shape.
- `gas_atol` (default: `1e-12`) — Absolute gas tolerance (kg/m³), scalar or gas array shape.
- `rtol` (default: `1e-05`) — Dimensionless relative error tolerance.
- `time` (default: `0.0`) — Initial absolute integration time (s).
- `method` (default: `'rk23'`) — Adaptive RK23, ROS2 or ROS3 method, specified in lowercase.
- `forcing` (default: `None`) — Optional absolute-time temperature and pressure forcing.
- `dynamic_viscosity` (default: `None`) — Optional gas viscosity (Pa s), scalar or per box.
- `statistical_water_index` (default: `None`) — Material lane of liquid water in the statistical solver. The default puts water after dry materials.
- `statistical_flank_intervals` (default: `1`) — Minimum number of integration intervals per statistical mass-triangle flank.
- `**controls` (default: `{}`) — AdaptiveSolver step sizes (s) and trial budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L45-L212)

### particula.execution.condensation_ode.CondensationODE._admissible

*method*

```python
def _admissible(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L267-L278)

### particula.execution.condensation_ode.CondensationODE._jacobian

*method*

```python
def _jacobian(time, values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L322-L349)

### particula.execution.condensation_ode.CondensationODE._pack

*method*

```python
def _pack(state)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L227-L231)

### particula.execution.condensation_ode.CondensationODE._partial_time

*method*

```python
def _partial_time(time, values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L351-L362)

### particula.execution.condensation_ode.CondensationODE._rate

*method*

```python
def _rate(time, values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L280-L281)

### particula.execution.condensation_ode.CondensationODE._strategy_rate

*method*

```python
def _strategy_rate(time, values, strategy)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L283-L320)

### particula.execution.condensation_ode.CondensationODE._tolerances

*method* · *staticmethod*

```python
def _tolerances(value, shape, name)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L214-L225)

### particula.execution.condensation_ode.CondensationODE._unpack

*method*

```python
def _unpack(time, values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L233-L265)

### particula.execution.condensation_ode.CondensationODE.snapshot

*method*

```python
def snapshot()
```

Return detached accepted native state, including forcing.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L375-L382)

### particula.execution.condensation_ode.CondensationODE.step

*method*

```python
def step(bound)
```

Accept one physical step no later than bound [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L369-L373)
