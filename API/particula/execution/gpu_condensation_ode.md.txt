# particula.execution.gpu_condensation_ode

*module*

Native Warp condensation with resident RK3(2) or ROS3 trial state.

Construction explicitly uploads detached native state/configuration. Each
step uses a host-controlled shared maximum-error clock and downloads only
scalar validation/error reductions; snapshots explicitly download accepted
state. This is not CUDA-capturable or a CPU fallback for requested CUDA.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L1-L1)

## particula.execution.gpu_condensation_ode.GPUCondensationODE

*class*

```python
class GPUCondensationODE
```

Own native condensation on an explicitly requested Warp device.

particle_atol is kg per particle; gas_atol is kg/m3. Scalar or full native
shapes are accepted. rtol is a dimensionless scalar. All boxes share one
accepted time and a maximum error, including small species. The physical
profile supports mapped constant/Buck vapor pressures, ideal/kappa activity
for all materials and mass/molar/volume surface phases. Zero constant vapor
pressure also represents involatile uptake.
Statistical particles advance at weighted mass-triangle nodes using the
same material rates and finite gas reservoirs as resolved particles.
``statistical_water_index`` selects the water lane (last by default).
``statistical_flank_intervals`` sets the minimum integration intervals
per flank (default one). For full-shaped ``particle_atol`` values the
particle axis indexes the packed nodes. The statistical shape is
reconstructed when taking a snapshot. Discrete measures are also
supported. Full active-slot evaporation remains a domain boundary.
ROS3 retains cross-material Jacobian blocks and conservative gas coupling
in storage linear in particle count and quadratic in exchanging materials.

Optional forcing is a pure time -> (temperature[K], pressure[Pa]) callback.
Every stage explicitly uploads those box values. EnvironmentForcing tables
impose knot boundaries. Discontinuous callbacks require explicit step
boundaries. RK23 evaluates its last stage at the exact boundary when
the trial spans the remaining interval, or at the shorter trial's end.
No arbitrary/stochastic runnable is adapted.
Capture is unsupported because each trial reads control reductions on host.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L40-L932)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._atol

*attribute* · *instance attribute*

```python
_atol = self._array(absolute)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L214-L214)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._base

*attribute* · *instance attribute*

```python
_base = _cpu_batch.detached(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L144-L144)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._candidate

*attribute* · *instance attribute*

```python
_candidate = self._array(np.zeros(self._size))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L216-L216)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._faulted

*attribute* · *instance attribute*

```python
_faulted = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L168-L168)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._forcing

*attribute* · *instance attribute*

```python
_forcing = forcing
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L147-L147)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._fsal_valid

*attribute* · *instance attribute*

```python
_fsal_valid = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L238-L238)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._gas_shape

*attribute* · *instance attribute*

```python
_gas_shape = aerosol.gas.concentration.shape
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L172-L172)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._host_initial_physical

*attribute* · *instance attribute*

```python
_host_initial_physical = physical.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L208-L208)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._host_initial_scaled

*attribute* · *instance attribute*

```python
_host_initial_scaled = physical / self._host_scale
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L209-L209)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._host_scale

*attribute* · *instance attribute*

```python
_host_scale = np.concatenate((np.broadcast_to(np.maximum(aerosol.particles.masses.sum(axis=2, keepdims=True), 1e-30), self._shape).ravel(), np.maximum(aerosol.gas.concentration, 1e-12).ravel()))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L175-L186)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._initial_physical

*attribute* · *instance attribute*

```python
_initial_physical = self._array(self._host_initial_physical)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L210-L210)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._initial_scaled

*attribute* · *instance attribute*

```python
_initial_scaled = self._array(self._host_initial_scaled)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L211-L211)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._invalid

*attribute* · *instance attribute*

```python
_invalid = self._array(np.zeros(1, dtype=np.int32), wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L219-L219)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._layout_time

*attribute* · *instance attribute*

```python
_layout_time = self._time
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L155-L155)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._mass_size

*attribute* · *instance attribute*

```python
_mass_size = aerosol.particles.masses.size
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L173-L173)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._norm

*attribute* · *instance attribute*

```python
_norm = self._array(np.zeros(1))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L220-L220)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._plan

*attribute* · *instance attribute*

```python
_plan = plan_adaptive_condensation(self._strategy, self._base)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L148-L148)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._rates

*attribute* · *instance attribute*

```python
_rates = tuple((self._array(np.zeros(self._size)) for _ in range(4)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L218-L218)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._ros3

*attribute* · *instance attribute*

```python
_ros3: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L224-L224)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._rtol

*attribute* · *instance attribute*

```python
_rtol = self._array(np.full(self._size, relative))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L215-L215)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._scale

*attribute* · *instance attribute*

```python
_scale = self._array(self._host_scale)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L213-L213)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._shape

*attribute* · *instance attribute*

```python
_shape = aerosol.particles.masses.shape
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L171-L171)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._size

*attribute* · *instance attribute*

```python
_size = self._mass_size + aerosol.gas.concentration.size
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L174-L174)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._stage

*attribute* · *instance attribute*

```python
_stage = self._array(np.zeros(self._size))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L217-L217)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._state

*attribute* · *instance attribute*

```python
_state = self._array(self._host_initial_scaled)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L212-L212)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._statistical_layout

*attribute* · *instance attribute*

```python
_statistical_layout = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L125-L125)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._strategy

*attribute* · *instance attribute*

```python
_strategy = deepcopy(strategy)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L145-L145)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._time

*attribute* · *instance attribute*

```python
_time = AdaptiveSolver._scalar(time, 'time', positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L154-L154)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = algorithm_mode
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L120-L120)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.control_readbacks

*attribute* · *instance attribute*

```python
control_readbacks = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L237-L237)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.device

*attribute* · *instance attribute*

```python
device = wp.get_device(device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L169-L169)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.device_storage_bytes

*attribute* · *instance attribute*

```python
device_storage_bytes = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L207-L207)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.last_error

*attribute* · *instance attribute*

```python
last_error = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L166-L166)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.max_step

*attribute* · *instance attribute*

```python
max_step = AdaptiveSolver._scalar(max_step, 'max_step')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L157-L157)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.max_trials

*attribute* · *instance attribute*

```python
max_trials = max_trials
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L163-L163)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.method

*attribute* · *instance attribute*

```python
method = method
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L164-L164)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.min_step

*attribute* · *instance attribute*

```python
min_step = AdaptiveSolver._scalar(min_step, 'min_step')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L156-L156)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.next_step

*attribute* · *instance attribute*

```python
next_step = AdaptiveSolver._scalar(first_step, 'first_step')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L158-L158)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.statistics

*attribute* · *instance attribute*

```python
statistics = StepStatistics()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L236-L236)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.time

*property*

```python
time
```

Return the accepted shared physical time [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L818-L820)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.__init__

*method*

```python
def __init__(aerosol, strategy, *, device, method='rk23', time=0.0, particle_atol=1e-24, gas_atol=1e-12, rtol=1e-05, first_step=0.001, min_step=1e-14, max_step=1.0, max_trials=100, forcing=None, statistical_water_index=None, statistical_flank_intervals=1, algorithm_mode='optimized')
```

Validate the initial condition and upload fixed transport buffers.

**Parameters**

- `aerosol` — Initial discrete, resolved or statistical aerosol.
- `strategy` — Native isothermal condensation law with coupled gas.
- `device` — Explicit Warp device.
- `method` (default: `'rk23'`) — Adaptive RK23 or ROS3 integration method.
- `time` (default: `0.0`) — Initial accepted time in seconds.
- `particle_atol` (default: `1e-24`) — Absolute error tolerance in kg per particle or statistical node, scalar or full packed particle array.
- `gas_atol` (default: `1e-12`) — Absolute gas tolerance in kg/m³, scalar or full gas array.
- `rtol` (default: `1e-05`) — Dimensionless relative error tolerance.
- `first_step` (default: `0.001`) — Initial trial duration in seconds.
- `min_step` (default: `1e-14`) — Smallest allowed trial duration in seconds.
- `max_step` (default: `1.0`) — Largest allowed trial duration in seconds.
- `max_trials` (default: `100`) — Trial budget before failing an unaccepted step.
- `forcing` (default: `None`) — Optional temperature and pressure function of time.
- `statistical_water_index` (default: `None`) — Liquid-water material lane in solver order, defaulting to the last lane.
- `statistical_flank_intervals` (default: `1`) — Minimum number of integration intervals on each fitted mass flank.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L69-L238)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._activity_failure

*method*

```python
def _activity_failure()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L459-L462)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._allocate_physics

*method*

```python
def _allocate_physics()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L260-L357)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._array

*method*

```python
def _array(values, dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L253-L258)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._begin_activity_trial

*method*

```python
def _begin_activity_trial()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L750-L753)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._check_ready

*method*

```python
def _check_ready()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L382-L390)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._combine

*method*

```python
def _combine(h, coefficients, output)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L737-L748)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._environment

*method*

```python
def _environment(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L464-L476)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._launch

*method*

```python
def _launch(kernel, dim, inputs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L392-L393)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._launch_pack_gas_rate

*method*

```python
def _launch_pack_gas_rate(result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L395-L440)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._launch_tiled

*method*

```python
def _launch_tiled(kernel, dim, inputs, block_dim)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L442-L449)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._material_rates

*method*

```python
def _material_rates(activities, dest)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L533-L561)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._rate

*method*

```python
def _rate(time, state, result, *, linearize=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L563-L735)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._refresh_environment_cache

*method*

```python
def _refresh_environment_cache()
```

Refresh vapor pressure and each diffusion path at current T.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L359-L380)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._restore_snapshot

*method*

```python
def _restore_snapshot(result)
```

Restore a statistical packet using only accepted physical state.

**Parameters**

- `result` — Detached aerosol containing the weighted nodes at the observation time, with gas and environment in native units.

**Returns**

- Detached aerosol in the input representation. Each statistical
- parcel clock advances by the accepted elapsed time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L915-L932)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._status

*method*

```python
def _status()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L451-L457)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._step

*method*

```python
def _step(bound)
```

Advance within one smooth forcing interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L829-L894)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._tolerance

*method* · *staticmethod*

```python
def _tolerance(value, shape, name)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L240-L251)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._trial

*method*

```python
def _trial(h, end)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L755-L815)

### particula.execution.gpu_condensation_ode.GPUCondensationODE._unpack_trial

*method*

```python
def _unpack_trial(state)
```

Validate and unpack device coordinates without a physical rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L478-L531)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.snapshot

*method*

```python
def snapshot()
```

Download detached accepted native state, never trial buffers.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L896-L913)

### particula.execution.gpu_condensation_ode.GPUCondensationODE.step

*method*

```python
def step(bound)
```

Accept one bounded device trial with scalar control readbacks.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_condensation_ode.py#L822-L827)
