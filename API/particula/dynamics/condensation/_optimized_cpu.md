# particula.dynamics.condensation._optimized_cpu

*module*

Vectorized CPU fast path for fixed-step and adaptive native condensation.

Implements ``algorithm_mode="optimized"`` (algebraically equivalent FP64) and
``algorithm_mode="mixed_precision"`` (FP32 geometry, transition correction,
and Kelvin exponential with exact FP64 composition, pressure difference, and
conservative inventory updates) for standard isothermal and latent-heat
condensation strategies on native NumPy containers.

Staggered sweeps reuse frozen geometry while advancing gas sequentially.
Optimized calls fall back to the reference path for unsupported material
laws, surface tables and custom pressure calculations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1-L1)

## particula.dynamics.condensation._optimized_cpu._FOUR_PI

*attribute* · *module attribute*

```python
_FOUR_PI = 4.0 * math.pi
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L80-L80)

## particula.dynamics.condensation._optimized_cpu._FS_DEN

*attribute* · *module attribute*

```python
_FS_DEN = 0.283
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L84-L84)

## particula.dynamics.condensation._optimized_cpu._FS_DEN_F32

*attribute* · *module attribute*

```python
_FS_DEN_F32 = np.float32(0.283)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L86-L86)

## particula.dynamics.condensation._optimized_cpu._FS_NUM

*attribute* · *module attribute*

```python
_FS_NUM = 0.75
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L83-L83)

## particula.dynamics.condensation._optimized_cpu._FS_NUM_F32

*attribute* · *module attribute*

```python
_FS_NUM_F32 = np.float32(0.75)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L85-L85)

## particula.dynamics.condensation._optimized_cpu._INV_SPHERE

*attribute* · *module attribute*

```python
_INV_SPHERE = 3.0 / 4.0 * math.pi
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L79-L79)

## particula.dynamics.condensation._optimized_cpu._KELVIN_F32_LIMIT

*attribute* · *module attribute*

```python
_KELVIN_F32_LIMIT = np.float32(80.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L82-L82)

## particula.dynamics.condensation._optimized_cpu._MASS_SCALE_UP

*attribute* · *module attribute*

```python
_MASS_SCALE_UP = 1e+18
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L87-L87)

## particula.dynamics.condensation._optimized_cpu._MAX_KELVIN

*attribute* · *module attribute*

```python
_MAX_KELVIN = 100.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L81-L81)

## particula.dynamics.condensation._optimized_cpu._MIN_RADIUS_F32

*attribute* · *module attribute*

```python
_MIN_RADIUS_F32 = np.float32(MIN_PARTICLE_RADIUS_M)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L89-L89)

## particula.dynamics.condensation._optimized_cpu._RADIUS_SCALE_DOWN_F32

*attribute* · *module attribute*

```python
_RADIUS_SCALE_DOWN_F32 = np.float32(1e-06)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L88-L88)

## particula.dynamics.condensation._optimized_cpu._RATE_BINDINGS

*attribute* · *module attribute*

```python
_RATE_BINDINGS = {name: globals()[name] for name in ('rate_mass_condensation_cpu', 'execute_mass_condensation_cpu', 'execute_staggered_box_cpu', 'UnderflowTransfer', 'move_empty_pdf_pivots', '_finalize_species_fast', 'debit_gas', 'gas_limit', '_independent_heat_rate', 'evaluate_fast_box_rates', '_evaluate_batched_3d_rates', '_evaluate_box_rates_blocked', '_compute_frozen_transport_and_equilibrium', '_compute_activities', '_compute_surface_tension', '_vapor_path', '_batched_vapor_paths', '_mapped_partial_pressure', '_validate_ambient_pressures', 'get_partial_pressure', 'get_thermal_conductivity', '_native_gas_pressures', '_native_pure_pressures', 'build_fast_cpu_plan')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L2074-L2102)

## particula.dynamics.condensation._optimized_cpu.FastCPUPlan

*class* · *dataclass*

```python
class FastCPUPlan
```

Immutable validated plan shared across substeps or ODE RHS calls.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L114-L141)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.activity_inv_ref

*attribute* · *instance attribute*

```python
activity_inv_ref: NDArray[np.float64] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L126-L126)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.activity_kind

*attribute* · *instance attribute*

```python
activity_kind: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L125-L125)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.bat_inv_molar

*attribute* · *class attribute* · *instance attribute*

```python
bat_inv_molar: tuple[float, float] = (0.0, 0.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L141-L141)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.bat_regions

*attribute* · *class attribute* · *instance attribute*

```python
bat_regions: tuple[tuple[float, float, float, float], ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L140-L140)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.boxes

*attribute* · *instance attribute*

```python
boxes: tuple[_BoxFastPlan, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L135-L135)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.inv_density

*attribute* · *instance attribute*

```python
inv_density: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L123-L123)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.is_latent_strategy

*attribute* · *instance attribute*

```python
is_latent_strategy: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L138-L138)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.is_resolved

*attribute* · *instance attribute*

```python
is_resolved: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L137-L137)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.kappa_inv_density

*attribute* · *instance attribute*

```python
kappa_inv_density: NDArray[np.float64] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L127-L127)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.kappa_values

*attribute* · *instance attribute*

```python
kappa_values: NDArray[np.float64] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L128-L128)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.kappa_water_index

*attribute* · *instance attribute*

```python
kappa_water_index: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L129-L129)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.n_boxes

*attribute* · *instance attribute*

```python
n_boxes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L119-L119)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.n_gas

*attribute* · *instance attribute*

```python
n_gas: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L122-L122)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.n_particles

*attribute* · *instance attribute*

```python
n_particles: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L120-L120)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.n_species

*attribute* · *instance attribute*

```python
n_species: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L121-L121)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.strategy

*attribute* · *instance attribute*

```python
strategy: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L118-L118)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.surface_density

*attribute* · *instance attribute*

```python
surface_density: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L132-L132)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.surface_phase_index

*attribute* · *instance attribute*

```python
surface_phase_index: NDArray[np.intp] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L133-L133)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.surface_tension

*attribute* · *instance attribute*

```python
surface_tension: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L131-L131)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.surface_weight_inv_ref

*attribute* · *instance attribute*

```python
surface_weight_inv_ref: NDArray[np.float64] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L134-L134)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.update_gases

*attribute* · *instance attribute*

```python
update_gases: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L136-L136)

### particula.dynamics.condensation._optimized_cpu.FastCPUPlan.__init__

*method*

```python
def __init__(strategy: Any, n_boxes: int, n_particles: int, n_species: int, n_gas: int, inv_density: NDArray[np.float64], activity_kind: str, activity_inv_ref: NDArray[np.float64] | None, kappa_inv_density: NDArray[np.float64] | None, kappa_values: NDArray[np.float64] | None, kappa_water_index: int, surface_tension: NDArray[np.float64], surface_density: NDArray[np.float64], surface_phase_index: NDArray[np.intp] | None, surface_weight_inv_ref: NDArray[np.float64] | None, boxes: tuple[_BoxFastPlan, ...], update_gases: bool, is_resolved: bool, is_latent_strategy: bool, bat_regions: tuple[tuple[float, float, float, float], ...] = (), bat_inv_molar: tuple[float, float] = (0.0, 0.0)) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L0-L0)

## particula.dynamics.condensation._optimized_cpu._BoxFastPlan

*class* · *dataclass*

```python
class _BoxFastPlan
```

Validated per-box transport, thermodynamic, and material constants.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L92-L111)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.a_lin

*attribute* · *instance attribute*

```python
a_lin: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L102-L102)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.a_num

*attribute* · *instance attribute*

```python
a_num: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L101-L101)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.heat_transition_factor

*attribute* · *instance attribute*

```python
heat_transition_factor: NDArray[np.float64] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L105-L105)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.latent_heat

*attribute* · *instance attribute*

```python
latent_heat: NDArray[np.float64] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L104-L104)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.pressure

*attribute* · *instance attribute*

```python
pressure: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L108-L108)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.pure_vp

*attribute* · *instance attribute*

```python
pure_vp: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L103-L103)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.sources

*attribute* · *instance attribute*

```python
sources: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L96-L96)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.targets

*attribute* · *instance attribute*

```python
targets: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L97-L97)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.temperature

*attribute* · *instance attribute*

```python
temperature: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L107-L107)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.thermal_conductivity

*attribute* · *instance attribute*

```python
thermal_conductivity: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L106-L106)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.vapor_paths

*attribute* · *instance attribute*

```python
vapor_paths: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L109-L109)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.vol_acc

*attribute* · *instance attribute*

```python
vol_acc: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L100-L100)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.vol_diff

*attribute* · *instance attribute*

```python
vol_diff: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L99-L99)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.vol_molar

*attribute* · *instance attribute*

```python
vol_molar: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L98-L98)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.volume

*attribute* · *instance attribute*

```python
volume: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L111-L111)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.weights

*attribute* · *instance attribute*

```python
weights: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L110-L110)

### particula.dynamics.condensation._optimized_cpu._BoxFastPlan.__init__

*method*

```python
def __init__(sources: NDArray[np.intp], targets: NDArray[np.intp], vol_molar: NDArray[np.float64], vol_diff: NDArray[np.float64], vol_acc: NDArray[np.float64], a_num: NDArray[np.float64], a_lin: NDArray[np.float64], pure_vp: NDArray[np.float64], latent_heat: NDArray[np.float64] | None, heat_transition_factor: NDArray[np.float64] | None, thermal_conductivity: float, temperature: float, pressure: float, vapor_paths: NDArray[np.float64], weights: NDArray[np.float64], volume: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L0-L0)

## particula.dynamics.condensation._optimized_cpu._batched_box_thermo

*function*

```python
def _batched_box_thermo(plan: FastCPUPlan, temps: NDArray[np.float64] | None, press: NDArray[np.float64] | None, viscosity: NDArray[np.float64] | None, base_temps: NDArray[np.float64], base_press: NDArray[np.float64], base_mfps: NDArray[np.float64], base_vp: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
```

Compute per-box (temps, mfps, pure_vp) arrays for 3D batched ODE RHS.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1470-L1499)

## particula.dynamics.condensation._optimized_cpu._batched_pure_pressures

*function*

```python
def _batched_pure_pressures(vapor, n_gas, temperatures)
```

Return validated pure pressures (Pa) in box by full gas order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1446-L1467)

## particula.dynamics.condensation._optimized_cpu._batched_vapor_paths

*function*

```python
def _batched_vapor_paths(molar, diffusion, temps, press, viscosity)
```

Compute a (box, vapor) path matrix [m] from current forcing.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L409-L419)

## particula.dynamics.condensation._optimized_cpu._broadcast_species

*function*

```python
def _broadcast_species(value: Any, width: int, name: str, *, positive: bool = True) -> NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L392-L406)

## particula.dynamics.condensation._optimized_cpu._can_batch_multibox_cpu

*function*

```python
def _can_batch_multibox_cpu(plan: FastCPUPlan) -> bool
```

Return True when all boxes share layout for 3D (B, N, V) evaluation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1385-L1407)

## particula.dynamics.condensation._optimized_cpu._can_batch_pressure_law

*function*

```python
def _can_batch_pressure_law(law)
```

Require native laws whose coefficients preserve scalar arithmetic.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1410-L1443)

## particula.dynamics.condensation._optimized_cpu._compute_activities

*function*

```python
def _compute_activities(plan: FastCPUPlan, masses: NDArray[np.float64], targets: NDArray[np.intp], temperature: float, particle_view: Any | None = None) -> NDArray[np.float64]
```

Compute neutral activities for mapped target lanes, shape (N, n_vol).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L778-L893)

## particula.dynamics.condensation._optimized_cpu._compute_frozen_transport_and_equilibrium

*function*

```python
def _compute_frozen_transport_and_equilibrium(plan: FastCPUPlan, box: int, masses: NDArray[np.float64], *, mixed_precision: bool = False) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Precompute (k_coeff, equilibrium_vp) once for staggered sweeps.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L193-L259)

## particula.dynamics.condensation._optimized_cpu._compute_surface_tension

*function*

```python
def _compute_surface_tension(plan: FastCPUPlan, masses: NDArray[np.float64], targets: NDArray[np.intp]) -> NDArray[np.float64]
```

Return surface tension for target lanes: (1, n_vol) or (N, n_vol).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L896-L921)

## particula.dynamics.condensation._optimized_cpu._evaluate_batched_3d_rates

*function*

```python
def _evaluate_batched_3d_rates(plan: FastCPUPlan, masses: NDArray[np.float64], population: NDArray[np.float64], gas_conc: NDArray[np.float64], temps: NDArray[np.float64], mfps: NDArray[np.float64], pure_vp: NDArray[np.float64], latent_heat: NDArray[np.float64] | None, thermal_k: NDArray[np.float64] | None, *, mixed_precision: bool) -> NDArray[np.float64]
```

Evaluate per-particle mass rates [kg/s] with shape (B, N, V).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1502-L1653)

## particula.dynamics.condensation._optimized_cpu._evaluate_box_rates_blocked

*function*

```python
def _evaluate_box_rates_blocked(plan: FastCPUPlan, bp: _BoxFastPlan, masses: NDArray[np.float64], population: NDArray[np.float64], gas_conc: NDArray[np.float64], temp: float, vapor_paths: NDArray[np.float64], pure_vp: NDArray[np.float64], *, mixed_precision: bool = False, latent_heat: NDArray[np.float64] | None = None, thermal_k: float = 0.0, chunk: int = 2048) -> NDArray[np.float64]
```

L2-cache-blocked in-place ufunc rate kernel for large (N, V) boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L924-L1097)

## particula.dynamics.condensation._optimized_cpu._fast_weighted_sum

*function*

```python
def _fast_weighted_sum(values: NDArray[np.float64], weights: NDArray[np.float64]) -> float
```

Weighted sum with exact fsum for small arrays and BLAS dot for large.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1266-L1280)

## particula.dynamics.condensation._optimized_cpu._finalize_species_fast

*function*

```python
def _finalize_species_fast(masses_s: NDArray[np.float64], weights: NDArray[np.float64], proposal_s: NDArray[np.float64], gas_c: float, *, all_positive_weights: bool = False) -> tuple[NDArray[np.float64], float, bool]
```

Limit evaporation then uptake with conservative ULP reconciliation.

Returns ``(updated_masses, realized_uptake_kg_m3, any_evaporation)``.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1283-L1354)

## particula.dynamics.condensation._optimized_cpu._mapped_partial_pressure

*function*

```python
def _mapped_partial_pressure(gas_conc, bp, temperature)
```

Return ideal pressures (Pa) in mapped order for one or more boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L422-L427)

## particula.dynamics.condensation._optimized_cpu._supports_fast_physics

*function*

```python
def _supports_fast_physics(strategy: Any) -> bool
```

Admit only material and pressure laws implemented by the fused rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L144-L183)

## particula.dynamics.condensation._optimized_cpu._validate_ambient_pressures

*function*

```python
def _validate_ambient_pressures(concentrations, molar_mass, temperatures)
```

Check ideal partial pressures (Pa) in full gas order for each box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L430-L441)

## particula.dynamics.condensation._optimized_cpu.build_fast_cpu_plan

*function*

```python
def build_fast_cpu_plan(strategy: Any, aerosol: Aerosol, dynamic_viscosity: NDArray[np.float64] | None = None, *, fixed_step: bool = False) -> FastCPUPlan
```

Prepare transport for fixed steps or the adaptive solver.

With fixed_step=True, validate ambient pressures for a rate query or
first fixed step here. Adaptive rates check the full gas at each stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L444-L775)

## particula.dynamics.condensation._optimized_cpu.evaluate_fast_box_rates

*function*

```python
def evaluate_fast_box_rates(plan: FastCPUPlan, box: int, masses: NDArray[np.float64], population: NDArray[np.float64], gas_conc: NDArray[np.float64], *, mixed_precision: bool = False, temperature: float | None = None, pressure: float | None = None, dynamic_viscosity: float | None = None, particle_view: Any | None = None) -> NDArray[np.float64]
```

Compute per-particle mass transfer rates [kg/s], shape (N, n_vol).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1100-L1263)

## particula.dynamics.condensation._optimized_cpu.execute_mass_condensation_cpu

*function*

```python
def execute_mass_condensation_cpu(process: Any, aerosol: Aerosol, time_step: float, sub_steps: int = 1, *, context: Any = None, time: float = 0.0) -> Aerosol
```

Execute fixed-step CPU condensation with hoisted validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1656-L2071)

## particula.dynamics.condensation._optimized_cpu.execute_staggered_box_cpu

*function*

```python
def execute_staggered_box_cpu(strategy: Any, aerosol: Aerosol, time_step: float, *, mixed_precision: bool = False) -> Aerosol
```

Execute one staggered box step by reusing frozen geometry/transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L262-L375)

## particula.dynamics.condensation._optimized_cpu.rate_mass_condensation_cpu

*function*

```python
def rate_mass_condensation_cpu(process: Any, aerosol: Aerosol) -> NDArray[np.float64]
```

Evaluate vectorized per-box condensation mass-density rates [kg/m³/s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L1357-L1382)

## particula.dynamics.condensation._optimized_cpu.supports_fast_cpu_condensation

*function*

```python
def supports_fast_cpu_condensation(strategy: Any, aerosol: Aerosol) -> bool
```

Return whether the standard vectorized CPU fast path applies.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L378-L389)

## particula.dynamics.condensation._optimized_cpu.supports_fast_cpu_staggered

*function*

```python
def supports_fast_cpu_staggered(strategy: Any) -> bool
```

Return whether both sweeps can share frozen transport and equilibrium.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_optimized_cpu.py#L186-L190)
