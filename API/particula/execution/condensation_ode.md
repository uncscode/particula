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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L86-L752)

### particula.execution.condensation_ode.CondensationODE._active_mask

*attribute* · *instance attribute*

```python
_active_mask = self._base.particles.population > 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L251-L251)

### particula.execution.condensation_ode.CondensationODE._base

*attribute* · *instance attribute*

```python
_base = _cpu_batch.detached(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L182-L182)

### particula.execution.condensation_ode.CondensationODE._fast_linear_plan

*attribute* · *instance attribute*

```python
_fast_linear_plan = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L257-L257)

### particula.execution.condensation_ode.CondensationODE._fast_plan

*attribute* · *instance attribute*

```python
_fast_plan = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L256-L256)

### particula.execution.condensation_ode.CondensationODE._forcing

*attribute* · *instance attribute*

```python
_forcing = forcing
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L198-L198)

### particula.execution.condensation_ode.CondensationODE._gas_b

*attribute* · *instance attribute*

```python
_gas_b = np.array([b for (b, _) in self._gas_indices], dtype=np.intp)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L249-L249)

### particula.execution.condensation_ode.CondensationODE._gas_indices

*attribute* · *instance attribute*

```python
_gas_indices = tuple(gas_indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L238-L238)

### particula.execution.condensation_ode.CondensationODE._gas_s

*attribute* · *instance attribute*

```python
_gas_s = np.array([s for (_, s) in self._gas_indices], dtype=np.intp)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L250-L250)

### particula.execution.condensation_ode.CondensationODE._initial_physical

*attribute* · *instance attribute*

```python
_initial_physical = values.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L309-L309)

### particula.execution.condensation_ode.CondensationODE._initial_scaled

*attribute* · *instance attribute*

```python
_initial_scaled = values / self._scale
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L310-L310)

### particula.execution.condensation_ode.CondensationODE._layout_time

*attribute* · *instance attribute*

```python
_layout_time = self.solver.time
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L352-L352)

### particula.execution.condensation_ode.CondensationODE._linear_strategy

*attribute* · *instance attribute*

```python
_linear_strategy = self._strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L185-L185)

### particula.execution.condensation_ode.CondensationODE._maps

*attribute* · *instance attribute*

```python
_maps = []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L211-L211)

### particula.execution.condensation_ode.CondensationODE._mass_b

*attribute* · *instance attribute*

```python
_mass_b = np.array([b for (b, _, _) in self._mass_indices], dtype=np.intp)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L240-L242)

### particula.execution.condensation_ode.CondensationODE._mass_count

*attribute* · *instance attribute*

```python
_mass_count = len(self._mass_indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L239-L239)

### particula.execution.condensation_ode.CondensationODE._mass_indices

*attribute* · *instance attribute*

```python
_mass_indices = tuple(mass_indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L237-L237)

### particula.execution.condensation_ode.CondensationODE._mass_n

*attribute* · *instance attribute*

```python
_mass_n = np.array([n for (_, n, _) in self._mass_indices], dtype=np.intp)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L243-L245)

### particula.execution.condensation_ode.CondensationODE._mass_t

*attribute* · *instance attribute*

```python
_mass_t = np.array([t for (_, _, t) in self._mass_indices], dtype=np.intp)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L246-L248)

### particula.execution.condensation_ode.CondensationODE._ode_batched_meta

*attribute* · *instance attribute*

```python
_ode_batched_meta = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L258-L258)

### particula.execution.condensation_ode.CondensationODE._scale

*attribute* · *instance attribute*

```python
_scale = np.array(mass_scale + gas_scale)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L308-L308)

### particula.execution.condensation_ode.CondensationODE._shape

*attribute* · *instance attribute*

```python
_shape = aerosol.particles.masses.shape
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L208-L208)

### particula.execution.condensation_ode.CondensationODE._statistical_layout

*attribute* · *instance attribute*

```python
_statistical_layout = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L164-L164)

### particula.execution.condensation_ode.CondensationODE._strategy

*attribute* · *instance attribute*

```python
_strategy = deepcopy(strategy)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L183-L183)

### particula.execution.condensation_ode.CondensationODE._viscosity

*attribute* · *instance attribute*

```python
_viscosity = None if dynamic_viscosity is None else self._tolerances(dynamic_viscosity, (aerosol.particles.n_boxes), 'dynamic_viscosity').copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L199-L207)

### particula.execution.condensation_ode.CondensationODE._weights

*attribute* · *instance attribute*

```python
_weights = []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L212-L212)

### particula.execution.condensation_ode.CondensationODE._work_gas

*attribute* · *instance attribute*

```python
_work_gas = self._base.gas.concentration.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L253-L253)

### particula.execution.condensation_ode.CondensationODE._work_gas_rate

*attribute* · *instance attribute*

```python
_work_gas_rate = np.zeros_like(self._work_gas)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L255-L255)

### particula.execution.condensation_ode.CondensationODE._work_mass_rate

*attribute* · *instance attribute*

```python
_work_mass_rate = np.zeros_like(self._work_masses)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L254-L254)

### particula.execution.condensation_ode.CondensationODE._work_masses

*attribute* · *instance attribute*

```python
_work_masses = self._base.particles.masses.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L252-L252)

### particula.execution.condensation_ode.CondensationODE.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = algorithm_mode
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L156-L156)

### particula.execution.condensation_ode.CondensationODE.problem

*attribute* · *instance attribute*

```python
problem = ODEProblem(self._rate, self._admissible, self._jacobian, self._partial_time, validate_candidate=validate_candidate, linear_solver=linear_solver)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L334-L341)

### particula.execution.condensation_ode.CondensationODE.solver

*attribute* · *instance attribute*

```python
solver = AdaptiveSolver(self.problem, self._initial_scaled, time=time, method=method, atol=tolerance / self._scale, rtol=rtol, fsal=self.algorithm_mode == 'optimized' and self._forcing is None, **controls)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L342-L351)

### particula.execution.condensation_ode.CondensationODE.time

*property*

```python
time
```

Return accepted absolute time [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L724-L726)

### particula.execution.condensation_ode.CondensationODE.__init__

*method*

```python
def __init__(aerosol, strategy, *, particle_atol=1e-24, gas_atol=1e-12, rtol=1e-05, time=0.0, method='rk23', forcing=None, dynamic_viscosity=None, statistical_water_index=None, statistical_flank_intervals=1, algorithm_mode='optimized', **controls)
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
- `dynamic_viscosity` (default: `None`) — Optional viscosity (Pa s), scalar or per box. Selects the legacy viscosity path, which can exceed the collision limit. Omit for each vapor’s diffusion path.
- `statistical_water_index` (default: `None`) — Material lane of liquid water in the statistical solver. The default puts water after dry materials.
- `statistical_flank_intervals` (default: `1`) — Minimum number of integration intervals per statistical mass-triangle flank.
- `algorithm_mode` (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, vectorized NumPy gather/scatter, workspace reuse, fast validated rate evaluation, and vectorized sparse Jacobian) or ``"reference"`` (literal implementation for auditing and A/B verification).
- `**controls` (default: `{}`) — AdaptiveSolver step sizes (s) and trial budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L103-L354)

### particula.execution.condensation_ode.CondensationODE._admissible

*method*

```python
def _admissible(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L437-L456)

### particula.execution.condensation_ode.CondensationODE._eval_forcing

*method*

```python
def _eval_forcing(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L383-L401)

### particula.execution.condensation_ode.CondensationODE._jacobian

*method*

```python
def _jacobian(time, values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L678-L708)

### particula.execution.condensation_ode.CondensationODE._load_fast_gas

*method*

```python
def _load_fast_gas(physical, temperatures)
```

Restore all stage concentrations and check ambient pressures (Pa).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L458-L478)

### particula.execution.condensation_ode.CondensationODE._pack

*method*

```python
def _pack(state)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L369-L381)

### particula.execution.condensation_ode.CondensationODE._partial_time

*method*

```python
def _partial_time(time, values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L710-L721)

### particula.execution.condensation_ode.CondensationODE._physical_values

*method*

```python
def _physical_values(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L403-L409)

### particula.execution.condensation_ode.CondensationODE._rate

*method*

```python
def _rate(time, values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L505-L506)

### particula.execution.condensation_ode.CondensationODE._strategy_rate

*method*

```python
def _strategy_rate(time, values, strategy)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L508-L676)

### particula.execution.condensation_ode.CondensationODE._tolerances

*method* · *staticmethod*

```python
def _tolerances(value, shape, name)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L356-L367)

### particula.execution.condensation_ode.CondensationODE._unpack

*method*

```python
def _unpack(time, values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L411-L435)

### particula.execution.condensation_ode.CondensationODE._validate_forced_pressures

*method*

```python
def _validate_forced_pressures(time, values)
```

Check endpoint pressures on the current forcing segment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L480-L503)

### particula.execution.condensation_ode.CondensationODE.snapshot

*method*

```python
def snapshot()
```

Return detached accepted native state, including forcing.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L742-L752)

### particula.execution.condensation_ode.CondensationODE.step

*method*

```python
def step(bound)
```

Accept one physical step no later than bound [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L728-L740)

## particula.execution.condensation_ode._AdaptivePressureLaw

*class*

```python
class _AdaptivePressureLaw
```

Let native validation check the final partial pressure of a trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L38-L74)

### particula.execution.condensation_ode._AdaptivePressureLaw._law

*attribute* · *instance attribute*

```python
_law = law
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L42-L42)

### particula.execution.condensation_ode._AdaptivePressureLaw._retry_types

*attribute* · *instance attribute*

```python
_retry_types = retry_types
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L43-L43)

### particula.execution.condensation_ode._AdaptivePressureLaw.__init__

*method*

```python
def __init__(law, retry_types)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L41-L43)

### particula.execution.condensation_ode._AdaptivePressureLaw._evaluate

*method*

```python
def _evaluate(kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L55-L74)

### particula.execution.condensation_ode._AdaptivePressureLaw.partial_pressure

*method*

```python
def partial_pressure(**kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L48-L53)

### particula.execution.condensation_ode._AdaptivePressureLaw.pure_vapor_pressure

*method*

```python
def pure_vapor_pressure(temperature)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L45-L46)

## particula.execution.condensation_ode._PartialPressureError

*class*

```python
class _PartialPressureError(Exception)
```

Bases: `Exception`

Carry the original failure past the activity retry handler.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L34-L35)

## particula.execution.condensation_ode._adaptive_vapor

*function*

```python
def _adaptive_vapor(vapor, retry_types=())
```

Preserve scalar per-gas dispatch and full-vector pressure laws.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/condensation_ode.py#L77-L83)
