# particula.execution._condensation_ode_opt

*module*

Optimized fused and tiled device kernels for adaptive GPU condensation.

Implements ``algorithm_mode="optimized"`` for ``GPUCondensationODE`` and
``GPUResidentCondensation`` (both RK23 and Block ROS3), preserving the exact
adaptive error control, material-coupled rates, and CUDA conditional graph
capture compatibility.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1-L1)

## particula.execution._condensation_ode_opt.BLOCK_DIM

*attribute* · *module attribute*

```python
BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L38-L38)

## particula.execution._condensation_ode_opt._AIR

*attribute* · *module attribute*

```python
_AIR = wp.constant(wp.float64(MOLECULAR_WEIGHT_AIR))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L40-L40)

## particula.execution._condensation_ode_opt._FD_EPS

*attribute* · *module attribute*

```python
_FD_EPS = wp.constant(wp.float64(1.4901161193847656e-08))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L47-L47)

## particula.execution._condensation_ode_opt._FOUR_PI

*attribute* · *module attribute*

```python
_FOUR_PI = wp.constant(wp.float64(4.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L42-L42)

## particula.execution._condensation_ode_opt._FS_DEN

*attribute* · *module attribute*

```python
_FS_DEN = wp.constant(wp.float64(0.283))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L44-L44)

## particula.execution._condensation_ode_opt._FS_NUM

*attribute* · *module attribute*

```python
_FS_NUM = wp.constant(wp.float64(0.75))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L43-L43)

## particula.execution._condensation_ode_opt._INV_SPHERE

*attribute* · *module attribute*

```python
_INV_SPHERE = wp.constant(wp.float64(3.0 / 4.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L41-L41)

## particula.execution._condensation_ode_opt._MIN_REJECTED_STEP_FACTOR

*attribute* · *module attribute*

```python
_MIN_REJECTED_STEP_FACTOR = wp.constant(wp.float64(0.1))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L46-L46)

## particula.execution._condensation_ode_opt._R

*attribute* · *module attribute*

```python
_R = wp.constant(wp.float64(GAS_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L39-L39)

## particula.execution._condensation_ode_opt._RK_C2

*attribute* · *module attribute*

```python
_RK_C2 = wp.constant(wp.float64(2.0 / 9.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L48-L48)

## particula.execution._condensation_ode_opt._RK_C3

*attribute* · *module attribute*

```python
_RK_C3 = wp.constant(wp.float64(1.0 / 3.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L49-L49)

## particula.execution._condensation_ode_opt._RK_C4

*attribute* · *module attribute*

```python
_RK_C4 = wp.constant(wp.float64(4.0 / 9.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L50-L50)

## particula.execution._condensation_ode_opt._STEP_SAFETY

*attribute* · *module attribute*

```python
_STEP_SAFETY = wp.constant(wp.float64(0.9))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L45-L45)

## particula.execution._condensation_ode_opt._slot_single_material_flux

*function*

```python
def _slot_single_material_flux(box: int, slot: int, material: int, override_m: int, override_val: wp.float64, masses: FloatTensor, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, accommodation: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector) -> wp.float64
```

Evaluate one material mass flux [kg/s] with an optional mass override.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L791-L912)

## particula.execution._condensation_ode_opt._unpack_one

*function*

```python
def _unpack_one(state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, flat: int) -> wp.float64
```

Unpack one scaled ODE coordinate with exact initial-value recovery.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L53-L66)

## particula.execution._condensation_ode_opt.assemble_and_solve_schur_1d_tiled

*function*

```python
def assemble_and_solve_schur_1d_tiled(local: FloatTensor, response: FloatTensor, particular: FloatMatrix, counts: FloatMatrix, volume: FloatVector, scale: FloatVector, rhs: FloatVector, target_mat: int, source_gas: int, materials: int, gases: int, h: FloatVector, stage: int, schur: FloatTensor, result: FloatVector, invalid: IntVector)
```

Fused 1-species Schur solve caching S00 from stage 1 for stages 2-3.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L535-L594)

## particula.execution._condensation_ode_opt.assemble_schur_tiled

*function*

```python
def assemble_schur_tiled(local: FloatTensor, response: FloatTensor, particular: FloatMatrix, counts: FloatMatrix, volume: FloatVector, scale: FloatVector, rhs: FloatVector, targets: IntVector, sources: IntVector, materials: int, gases: int, h: FloatVector, schur: FloatTensor)
```

Block-cooperative Schur complement assembly with hoisted scaling.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L597-L645)

## particula.execution._condensation_ode_opt.commit_and_prepare_trial

*function*

```python
def commit_and_prepare_trial(state: FloatVector, candidate: FloatVector, accepted: IntVector, control: FloatVector, invalid: IntVector, norm: FloatVector)
```

Commit accepted candidate and prepare the next trial in one pass.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1804-L1823)

## particula.execution._condensation_ode_opt.commit_candidate_fsal

*function*

```python
def commit_candidate_fsal(state: FloatVector, candidate: FloatVector, k1: FloatVector, k4: FloatVector, accepted: IntVector, control: FloatVector, invalid: IntVector, norm: FloatVector)
```

Commit accepted candidate + FSAL k1 <- k4 and prepare next trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1826-L1848)

## particula.execution._condensation_ode_opt.decide_opt

*function*

```python
def decide_opt(control: FloatVector, norm: FloatVector, invalid: IntVector, accepted: IntVector, condition: IntVector, counters: IntVector, max_trials: int)
```

Adaptive step accept/reject explicitly setting accepted[0] to 0 or 1.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1742-L1801)

## particula.execution._condensation_ode_opt.error_norm_tiled

*function*

```python
def error_norm_tiled(old: FloatVector, candidate: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, k4: FloatVector, atol: FloatVector, rtol: FloatVector, h: wp.float64, norm: FloatVector)
```

Block-reduced host-controlled RK23 error norm.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L697-L740)

## particula.execution._condensation_ode_opt.fused_block_jacobian

*function*

```python
def fused_block_jacobian(state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, accommodation: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, targets: IntVector, sources: IntVector, local: FloatTensor, gas_column: FloatTensor, invalid: IntVector)
```

Compute local FD Jacobian and exact analytic gas Jacobian in 1 launch.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L915-L1239)

## particula.execution._condensation_ode_opt.material_rates_and_pack

*function*

```python
def material_rates_and_pack(masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, accommodation: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, scale: FloatVector, rate: FloatTensor, derivative: FloatVector, invalid: IntVector)
```

Evaluate material rates and scaled derivatives (1 thread per slot).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L300-L441)

## particula.execution._condensation_ode_opt.pack_gas_rate_and_err_tiled

*function*

```python
def pack_gas_rate_and_err_tiled(rate: FloatTensor, counts: FloatMatrix, volume: FloatVector, mapping: IntVector, mass_size: int, n_gas: int, scale: FloatVector, state: FloatVector, candidate: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, atol: FloatVector, rtol: FloatVector, control: FloatVector, k4: FloatVector, norm: FloatVector, invalid: IntVector)
```

Block-cooperative gas k4 reduction fused with gas RK23 error norm.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1689-L1739)

## particula.execution._condensation_ode_opt.pack_gas_rate_tiled

*function*

```python
def pack_gas_rate_tiled(rate: FloatTensor, counts: FloatMatrix, volume: FloatVector, mapping: IntVector, mass_size: int, n_gas: int, scale: FloatVector, derivative: FloatVector, invalid: IntVector)
```

Block-cooperative gas reservoir rate reduction with hoisted inv_vol.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L444-L475)

## particula.execution._condensation_ode_opt.rk_error_tiled

*function*

```python
def rk_error_tiled(state: FloatVector, candidate: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, k4: FloatVector, atol: FloatVector, rtol: FloatVector, control: FloatVector, norm: FloatVector)
```

Block-reduced Bogacki-Shampine error norm with low atomic contention.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L648-L694)

## particula.execution._condensation_ode_opt.rk_stage_and_rates

*function*

```python
def rk_stage_and_rates(state: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, control: FloatVector, a: wp.float64, b: wp.float64, c: wp.float64, output: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, accommodation: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, resolved: wp.int32, rate: FloatTensor, derivative: FloatVector, invalid: IntVector)
```

Fused RK23 stage combine + unpack + domain check + material rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1242-L1456)

## particula.execution._condensation_ode_opt.rk_stage_and_rates_stage3_err_tiled

*function*

```python
def rk_stage_and_rates_stage3_err_tiled(state: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, control: FloatVector, candidate: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, atol: FloatVector, rtol: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, accommodation: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, resolved: wp.int32, rate: FloatTensor, k4: FloatVector, norm: FloatVector, invalid: IntVector)
```

Fused RK23 stage-3 candidate, k4 particle rates, and error norm.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1459-L1686)

## particula.execution._condensation_ode_opt.ros_finish_and_check_tiled

*function*

```python
def ros_finish_and_check_tiled(state: FloatVector, first: FloatVector, second: FloatVector, third: FloatVector, atol: FloatVector, rtol: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, counts: FloatMatrix, masses: FloatTensor, gas: FloatMatrix, resolved: wp.int32, candidate: FloatVector, norm: FloatVector, invalid: IntVector)
```

Fused ROS3 candidate update, embedded error norm, and domain check.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2191-L2280)

## particula.execution._condensation_ode_opt.ros_finish_tiled

*function*

```python
def ros_finish_tiled(state: FloatVector, first: FloatVector, second: FloatVector, third: FloatVector, atol: FloatVector, rtol: FloatVector, candidate: FloatVector, norm: FloatVector)
```

Block-reduced ROS3 candidate update and embedded error norm.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L743-L788)

## particula.execution._condensation_ode_opt.ros_rhs_and_eliminate

*function*

```python
def ros_rhs_and_eliminate(rate: FloatVector, first: FloatVector, second: FloatVector, control: FloatVector, stage: int, rhs: FloatVector, inverse: FloatTensor, gas_columns: FloatTensor, targets: IntVector, materials: int, gases: int, n_slots: int, compute_response: int, response: FloatTensor, particular: FloatMatrix)
```

Fused ROS3 stage RHS + local elimination (computes response once).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2129-L2188)

## particula.execution._condensation_ode_opt.solve_gas_tiled

*function*

```python
def solve_gas_tiled(local: FloatMatrix, gas_column: FloatMatrix, counts: FloatMatrix, volume: FloatVector, scale: FloatVector, rhs: FloatVector, materials: wp.int32, gases: wp.int32, target: wp.int32, source: wp.int32, inverse_step_gamma: wp.float64, solution: FloatVector, invalid: IntVector)
```

Block-cooperative ROS3 single-species gas elimination (256x faster).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L478-L532)

## particula.execution._condensation_ode_opt.unpack_and_check_slots

*function*

```python
def unpack_and_check_slots(state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, counts: FloatMatrix, masses: FloatTensor, gas: FloatMatrix, invalid: IntVector, resolved: wp.int32)
```

Unpack particle masses and gas while validating domain bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L69-L111)

## particula.execution._condensation_ode_opt.unpack_rates_and_analytic_jacobian

*function*

```python
def unpack_rates_and_analytic_jacobian(state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, accommodation: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, targets: IntVector, reverse_target: IntVector, resolved: wp.int32, invert_1d: wp.int32, h_arr: FloatVector, rate: FloatTensor, derivative: FloatVector, local: FloatTensor, gas_column: FloatTensor, inverse: FloatTensor, response: FloatTensor, particular: FloatMatrix, invalid: IntVector)
```

Fused unpack + material rates + exact analytic Jacobian (+ 1D elim).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1851-L2126)

## particula.execution._condensation_ode_opt.unpack_rates_and_pack

*function*

```python
def unpack_rates_and_pack(state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, accommodation: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, resolved: wp.int32, rate: FloatTensor, derivative: FloatVector, invalid: IntVector)
```

Fused 1-thread-per-slot unpack, domain check, rates, and pack.

Computes particle volume, ``wp.cbrt`` radius, and kappa water activity
once per particle (instead of once per material) and reads gas values
directly from ``state`` so no separate unpack kernel launch is needed.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L114-L297)
