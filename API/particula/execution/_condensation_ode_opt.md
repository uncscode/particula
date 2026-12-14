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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1211-L1336)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L706-L765)

## particula.execution._condensation_ode_opt.assemble_schur_1d_multiblock

*function*

```python
def assemble_schur_1d_multiblock(local: FloatTensor, response: FloatTensor, particular: FloatMatrix, counts: FloatMatrix, volume: FloatVector, scale: FloatVector, target_mat: int, source_gas: int, materials: int, gases: int, stage: int, parts: FloatTensor)
```

Multi-block Pass-1 reduction for 1-species ROS3 Schur complement.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L878-L922)

## particula.execution._condensation_ode_opt.assemble_schur_multiblock

*function*

```python
def assemble_schur_multiblock(local: FloatTensor, response: FloatTensor, particular: FloatMatrix, counts: FloatMatrix, volume: FloatVector, scale: FloatVector, targets: IntVector, sources: IntVector, materials: int, gases: int, stage: int, parts: FloatTensor)
```

Multi-block Pass-1 Schur reduction; skips matrix on stages 2-3.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L975-L1025)

## particula.execution._condensation_ode_opt.assemble_schur_stage_tiled

*function*

```python
def assemble_schur_stage_tiled(local: FloatTensor, response: FloatTensor, particular: FloatMatrix, counts: FloatMatrix, volume: FloatVector, scale: FloatVector, rhs: FloatVector, targets: IntVector, sources: IntVector, materials: int, gases: int, h: FloatVector, stage: int, schur_saved: FloatTensor, schur: FloatTensor)
```

Block-cooperative Schur assembly reusing saved matrix on stages 2-3.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L819-L875)

## particula.execution._condensation_ode_opt.assemble_schur_tiled

*function*

```python
def assemble_schur_tiled(local: FloatTensor, response: FloatTensor, particular: FloatMatrix, counts: FloatMatrix, volume: FloatVector, scale: FloatVector, rhs: FloatVector, targets: IntVector, sources: IntVector, materials: int, gases: int, h: FloatVector, schur: FloatTensor)
```

Block-cooperative Schur complement assembly with hoisted scaling.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L768-L816)

## particula.execution._condensation_ode_opt.commit_and_prepare_trial

*function*

```python
def commit_and_prepare_trial(state: FloatVector, candidate: FloatVector, accepted: IntVector, control: FloatVector, invalid: IntVector, norm: FloatVector)
```

Commit accepted candidate and prepare the next trial in one pass.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2258-L2277)

## particula.execution._condensation_ode_opt.commit_candidate_fsal

*function*

```python
def commit_candidate_fsal(state: FloatVector, candidate: FloatVector, k1: FloatVector, k4: FloatVector, accepted: IntVector, control: FloatVector, invalid: IntVector, norm: FloatVector)
```

Commit accepted candidate + FSAL k1 <- k4 and prepare next trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2280-L2302)

## particula.execution._condensation_ode_opt.decide_opt

*function*

```python
def decide_opt(control: FloatVector, norm: FloatVector, invalid: IntVector, accepted: IntVector, condition: IntVector, counters: IntVector, max_trials: int)
```

Adaptive step accept/reject explicitly setting accepted[0] to 0 or 1.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2196-L2255)

## particula.execution._condensation_ode_opt.eliminate_particular_only

*function*

```python
def eliminate_particular_only(inverse: FloatTensor, rhs: FloatVector, targets: IntVector, materials: int, particular: FloatMatrix)
```

Apply already-inverted local particle block to stage 2/3 RHS only.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2743-L2759)

## particula.execution._condensation_ode_opt.error_norm_tiled

*function*

```python
def error_norm_tiled(old: FloatVector, candidate: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, k4: FloatVector, atol: FloatVector, rtol: FloatVector, h: wp.float64, norm: FloatVector)
```

Block-reduced host-controlled RK23 error norm.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1117-L1160)

## particula.execution._condensation_ode_opt.finish_schur_1d_multiblock

*function*

```python
def finish_schur_1d_multiblock(parts: FloatTensor, rhs: FloatVector, source_gas: int, mass_size: int, gases: int, h: FloatVector, stage: int, schur: FloatTensor, result: FloatVector, invalid: IntVector)
```

Finish multi-block 1-species Schur solve, caching S00 for stages 2-3.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L925-L972)

## particula.execution._condensation_ode_opt.finish_schur_multiblock

*function*

```python
def finish_schur_multiblock(parts: FloatTensor, rhs: FloatVector, sources: IntVector, mass_size: int, gases: int, h: FloatVector, stage: int, schur_saved: FloatTensor, schur: FloatTensor)
```

Finish multi-block Schur sums and restore saved matrix on stages 2-3.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1028-L1065)

## particula.execution._condensation_ode_opt.finish_solve_gas_multiblock

*function*

```python
def finish_solve_gas_multiblock(parts_num: FloatMatrix, parts_cor: FloatMatrix, rhs: FloatVector, mass_size: int, gases: int, source: int, inverse_step_gamma: wp.float64, solution: FloatVector, invalid: IntVector)
```

Finish multi-block gas elimination for host-driven 1-vapor ROS3.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L667-L703)

## particula.execution._condensation_ode_opt.fused_block_jacobian

*function*

```python
def fused_block_jacobian(state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, accommodation: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, targets: IntVector, sources: IntVector, local: FloatTensor, gas_column: FloatTensor, invalid: IntVector)
```

Compute local FD Jacobian and exact analytic gas Jacobian in 1 launch.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1339-L1673)

## particula.execution._condensation_ode_opt.material_rates_and_pack

*function*

```python
def material_rates_and_pack(masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, inv_molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, fs_a_num: FloatVector, fs_a_lin: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, scale: FloatVector, rate: FloatTensor, derivative: FloatVector, invalid: IntVector)
```

Evaluate material rates and scaled derivatives (1 thread per slot).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L310-L461)

## particula.execution._condensation_ode_opt.pack_gas_rate_and_err_tiled

*function*

```python
def pack_gas_rate_and_err_tiled(rate: FloatTensor, counts: FloatMatrix, volume: FloatVector, mapping: IntVector, mass_size: int, n_gas: int, scale: FloatVector, state: FloatVector, candidate: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, atol: FloatVector, rtol: FloatVector, control: FloatVector, k4: FloatVector, norm: FloatVector, invalid: IntVector)
```

Block-cooperative gas k4 reduction fused with gas RK23 error norm.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2143-L2193)

## particula.execution._condensation_ode_opt.pack_gas_rate_finish

*function*

```python
def pack_gas_rate_finish(parts: FloatTensor, mass_size: int, n_gas: int, scale: FloatVector, derivative: FloatVector, invalid: IntVector)
```

Finish deterministic multi-block gas reservoir rate sums.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L528-L553)

## particula.execution._condensation_ode_opt.pack_gas_rate_multiblock

*function*

```python
def pack_gas_rate_multiblock(rate: FloatTensor, counts: FloatMatrix, volume: FloatVector, mapping: IntVector, parts: FloatTensor)
```

Multi-block deterministic Pass-1 gas reservoir rate reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L498-L525)

## particula.execution._condensation_ode_opt.pack_gas_rate_tiled

*function*

```python
def pack_gas_rate_tiled(rate: FloatTensor, counts: FloatMatrix, volume: FloatVector, mapping: IntVector, mass_size: int, n_gas: int, scale: FloatVector, derivative: FloatVector, invalid: IntVector)
```

Block-cooperative gas reservoir rate reduction with hoisted inv_vol.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L464-L495)

## particula.execution._condensation_ode_opt.rk_error_tiled

*function*

```python
def rk_error_tiled(state: FloatVector, candidate: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, k4: FloatVector, atol: FloatVector, rtol: FloatVector, control: FloatVector, norm: FloatVector)
```

Block-reduced Bogacki-Shampine error norm with low atomic contention.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1068-L1114)

## particula.execution._condensation_ode_opt.rk_stage_and_rates

*function*

```python
def rk_stage_and_rates(state: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, control: FloatVector, a: wp.float64, b: wp.float64, c: wp.float64, output: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, inv_molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, fs_a_num: FloatVector, fs_a_lin: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, resolved: wp.int32, rate: FloatTensor, derivative: FloatVector, invalid: IntVector)
```

Fused RK23 stage combine + unpack + domain check + material rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1676-L1900)

## particula.execution._condensation_ode_opt.rk_stage_and_rates_stage3_err_tiled

*function*

```python
def rk_stage_and_rates_stage3_err_tiled(state: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, control: FloatVector, candidate: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, atol: FloatVector, rtol: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, inv_molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, fs_a_num: FloatVector, fs_a_lin: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, resolved: wp.int32, rate: FloatTensor, k4: FloatVector, norm: FloatVector, invalid: IntVector)
```

Fused RK23 stage-3 candidate, k4 particle rates, and error norm.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1903-L2140)

## particula.execution._condensation_ode_opt.ros_finish_and_check_tiled

*function*

```python
def ros_finish_and_check_tiled(state: FloatVector, first: FloatVector, second: FloatVector, third: FloatVector, atol: FloatVector, rtol: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, counts: FloatMatrix, masses: FloatTensor, gas: FloatMatrix, resolved: wp.int32, candidate: FloatVector, norm: FloatVector, invalid: IntVector)
```

Fused ROS3 candidate update, embedded error norm, and domain check.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2651-L2740)

## particula.execution._condensation_ode_opt.ros_finish_tiled

*function*

```python
def ros_finish_tiled(state: FloatVector, first: FloatVector, second: FloatVector, third: FloatVector, atol: FloatVector, rtol: FloatVector, candidate: FloatVector, norm: FloatVector)
```

Block-reduced ROS3 candidate update and embedded error norm.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L1163-L1208)

## particula.execution._condensation_ode_opt.ros_rhs_and_eliminate

*function*

```python
def ros_rhs_and_eliminate(rate: FloatVector, first: FloatVector, second: FloatVector, control: FloatVector, stage: int, rhs: FloatVector, inverse: FloatTensor, gas_columns: FloatTensor, targets: IntVector, materials: int, gases: int, n_slots: int, compute_response: int, response: FloatTensor, particular: FloatMatrix)
```

Fused ROS3 stage RHS + local elimination (computes response once).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2589-L2648)

## particula.execution._condensation_ode_opt.solve_gas_multiblock

*function*

```python
def solve_gas_multiblock(local: FloatMatrix, gas_column: FloatMatrix, counts: FloatMatrix, volume: FloatVector, scale: FloatVector, rhs: FloatVector, materials: int, gases: int, target: int, source: int, inverse_step_gamma: wp.float64, parts_num: FloatMatrix, parts_cor: FloatMatrix, invalid: IntVector)
```

Multi-block Pass-1 gas elimination for host-driven 1-vapor ROS3.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L613-L664)

## particula.execution._condensation_ode_opt.solve_gas_tiled

*function*

```python
def solve_gas_tiled(local: FloatMatrix, gas_column: FloatMatrix, counts: FloatMatrix, volume: FloatVector, scale: FloatVector, rhs: FloatVector, materials: wp.int32, gases: wp.int32, target: wp.int32, source: wp.int32, inverse_step_gamma: wp.float64, solution: FloatVector, invalid: IntVector)
```

Block-cooperative ROS3 single-species gas elimination (256x faster).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L556-L610)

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
def unpack_rates_and_analytic_jacobian(state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, inv_molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, fs_a_num: FloatVector, fs_a_lin: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, targets: IntVector, reverse_target: IntVector, resolved: wp.int32, invert_1d: wp.int32, h_arr: FloatVector, rate: FloatTensor, derivative: FloatVector, local: FloatTensor, gas_column: FloatTensor, inverse: FloatTensor, response: FloatTensor, particular: FloatMatrix, invalid: IntVector)
```

Fused unpack + material rates + exact analytic Jacobian (+ 1D elim).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L2305-L2586)

## particula.execution._condensation_ode_opt.unpack_rates_and_pack

*function*

```python
def unpack_rates_and_pack(state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, masses: FloatTensor, counts: FloatMatrix, density: FloatVector, gas: FloatMatrix, vapor: FloatMatrix, molar: FloatVector, inv_molar: FloatVector, sqrt_air_molar: FloatVector, tension: FloatVector, surface_density: FloatVector, surface_reference: FloatVector, phases: IntVector, references: FloatVector, activity_density: FloatVector, kappas: FloatVector, activity_parameters: FloatVector, activity_mode: wp.int32, water: wp.int32, fs_a_num: FloatVector, fs_a_lin: FloatVector, diffusion: FloatVector, mean_free_path: FloatVector, temperature: FloatVector, forward: IntVector, resolved: wp.int32, rate: FloatTensor, derivative: FloatVector, invalid: IntVector)
```

Fused 1-thread-per-slot unpack, domain check, rates, and pack.

Computes particle volume, ``wp.cbrt`` radius, and kappa water activity
once per particle (instead of once per material) and reads gas values
directly from ``state`` so no separate unpack kernel launch is needed.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_opt.py#L114-L307)
