# particula.gpu.kernels._condensation_opt

*module*

Optimized fused and tiled kernels for fixed-step GPU condensation.

Implements ``algorithm_mode="optimized"`` (algebraically equivalent FP64) and
opt-in ``algorithm_mode="mixed_precision"`` (FP32 geometry/transport/Kelvin
with exact FP64 composition, pressure difference, and conservative inventory
updates) for discrete, particle-resolved, and statistical-node condensation
while preserving the four-substep physical model, inventory conservation,
rounded-transfer reconciliation, and CUDA graph capture compatibility.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1-L1)

## particula.gpu.kernels._condensation_opt.BLOCK_DIM

*attribute* · *module attribute*

```python
BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L44-L44)

## particula.gpu.kernels._condensation_opt._FOUR_PI

*attribute* · *module attribute*

```python
_FOUR_PI = wp.constant(wp.float64(4.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L49-L49)

## particula.gpu.kernels._condensation_opt._FS_DEN

*attribute* · *module attribute*

```python
_FS_DEN = wp.constant(wp.float64(0.283))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L51-L51)

## particula.gpu.kernels._condensation_opt._FS_DEN_F32

*attribute* · *module attribute*

```python
_FS_DEN_F32 = wp.constant(wp.float32(0.283))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L53-L53)

## particula.gpu.kernels._condensation_opt._FS_NUM

*attribute* · *module attribute*

```python
_FS_NUM = wp.constant(wp.float64(0.75))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L50-L50)

## particula.gpu.kernels._condensation_opt._FS_NUM_F32

*attribute* · *module attribute*

```python
_FS_NUM_F32 = wp.constant(wp.float32(0.75))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L52-L52)

## particula.gpu.kernels._condensation_opt._GAS_R

*attribute* · *module attribute*

```python
_GAS_R = wp.constant(wp.float64(constants.GAS_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L45-L45)

## particula.gpu.kernels._condensation_opt._INV_SPHERE

*attribute* · *module attribute*

```python
_INV_SPHERE = wp.constant(wp.float64(3.0 / 4.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L47-L47)

## particula.gpu.kernels._condensation_opt._INV_SPHERE_F32

*attribute* · *module attribute*

```python
_INV_SPHERE_F32 = wp.constant(wp.float32(3.0 / 4.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L48-L48)

## particula.gpu.kernels._condensation_opt._KB

*attribute* · *module attribute*

```python
_KB = wp.constant(wp.float64(constants.BOLTZMANN_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L46-L46)

## particula.gpu.kernels._condensation_opt._KELVIN_CAP

*attribute* · *module attribute*

```python
_KELVIN_CAP = wp.constant(wp.float64(100.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L54-L54)

## particula.gpu.kernels._condensation_opt._KELVIN_F32_LIMIT

*attribute* · *module attribute*

```python
_KELVIN_F32_LIMIT = wp.constant(wp.float32(80.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L55-L55)

## particula.gpu.kernels._condensation_opt._MASS_SCALE_UP

*attribute* · *module attribute*

```python
_MASS_SCALE_UP = wp.constant(wp.float64(1e+18))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L57-L57)

## particula.gpu.kernels._condensation_opt._MIN_RADIUS_F32

*attribute* · *module attribute*

```python
_MIN_RADIUS_F32 = wp.constant(wp.float32(1e-10))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L56-L56)

## particula.gpu.kernels._condensation_opt._RADIUS_SCALE_DOWN

*attribute* · *module attribute*

```python
_RADIUS_SCALE_DOWN = wp.constant(wp.float32(1e-06))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L58-L58)

## particula.gpu.kernels._condensation_opt._OptFixedScratch

*class* · *dataclass*

```python
class _OptFixedScratch
```

Compact O(S + G + B*G) scratch retained by prepared optimized calls.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L61-L91)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.all_positive_vapor_diff

*attribute* · *class attribute* · *instance attribute*

```python
all_positive_vapor_diff: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L91-L91)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.fs_a_lin

*attribute* · *instance attribute*

```python
fs_a_lin: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L71-L71)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.fs_a_lin_f32

*attribute* · *class attribute* · *instance attribute*

```python
fs_a_lin_f32: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L78-L78)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.fs_a_num

*attribute* · *instance attribute*

```python
fs_a_num: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L70-L70)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.fs_a_num_f32

*attribute* · *class attribute* · *instance attribute*

```python
fs_a_num_f32: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L77-L77)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.inv_density

*attribute* · *instance attribute*

```python
inv_density: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L66-L66)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.inv_density_f32

*attribute* · *class attribute* · *instance attribute*

```python
inv_density_f32: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L74-L74)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.inv_molar_mass_reference

*attribute* · *instance attribute*

```python
inv_molar_mass_reference: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L67-L67)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.inv_rt_f32

*attribute* · *class attribute* · *instance attribute*

```python
inv_rt_f32: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L81-L81)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.mb_blocks

*attribute* · *class attribute* · *instance attribute*

```python
mb_blocks: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L85-L85)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.mb_delta

*attribute* · *class attribute* · *instance attribute*

```python
mb_delta: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L89-L89)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.mb_fast_ok

*attribute* · *class attribute* · *instance attribute*

```python
mb_fast_ok: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L90-L90)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.mb_neg

*attribute* · *class attribute* · *instance attribute*

```python
mb_neg: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L87-L87)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.mb_pos

*attribute* · *class attribute* · *instance attribute*

```python
mb_pos: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L86-L86)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.mb_unscaled

*attribute* · *class attribute* · *instance attribute*

```python
mb_unscaled: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L88-L88)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.mean_free_path_f32

*attribute* · *class attribute* · *instance attribute*

```python
mean_free_path_f32: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L80-L80)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.molar_mass_f32

*attribute* · *class attribute* · *instance attribute*

```python
molar_mass_f32: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L75-L75)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.partial_pressure

*attribute* · *instance attribute*

```python
partial_pressure: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L68-L68)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.rate_prefactor

*attribute* · *instance attribute*

```python
rate_prefactor: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L69-L69)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.rate_prefactor_f32

*attribute* · *class attribute* · *instance attribute*

```python
rate_prefactor_f32: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L82-L82)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.sigma_molar

*attribute* · *instance attribute*

```python
sigma_molar: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L72-L72)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.sigma_molar_f32

*attribute* · *class attribute* · *instance attribute*

```python
sigma_molar_f32: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L79-L79)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.sqrt_air_molar_f32

*attribute* · *class attribute* · *instance attribute*

```python
sqrt_air_molar_f32: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L76-L76)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.sqrt_air_over_molar_mass

*attribute* · *instance attribute*

```python
sqrt_air_over_molar_mass: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L65-L65)

### particula.gpu.kernels._condensation_opt._OptFixedScratch.__init__

*method*

```python
def __init__(sqrt_air_over_molar_mass: Any, inv_density: Any, inv_molar_mass_reference: Any, partial_pressure: Any, rate_prefactor: Any, fs_a_num: Any, fs_a_lin: Any, sigma_molar: Any, inv_density_f32: Any = None, molar_mass_f32: Any = None, sqrt_air_molar_f32: Any = None, fs_a_num_f32: Any = None, fs_a_lin_f32: Any = None, sigma_molar_f32: Any = None, mean_free_path_f32: Any = None, inv_rt_f32: Any = None, rate_prefactor_f32: Any = None, mb_blocks: int = 0, mb_pos: Any = None, mb_neg: Any = None, mb_unscaled: Any = None, mb_delta: Any = None, mb_fast_ok: Any = None, all_positive_vapor_diff: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L0-L0)

## particula.gpu.kernels._condensation_opt._cast_vector_f64_to_f32_kernel

*function*

```python
def _cast_vector_f64_to_f32_kernel(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float32))
```

Cast a 1D float64 parameter vector to float32 on device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L124-L132)

## particula.gpu.kernels._condensation_opt._fused_proposal_gate_bound_kernel

*function*

```python
def _fused_proposal_gate_bound_kernel(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), inv_density: wp.array(dtype=wp.float64), inv_molar_mass_reference: wp.array(dtype=wp.float64), partial_pressure: wp.array2d(dtype=wp.float64), rate_prefactor: wp.array2d(dtype=wp.float64), vapor_pressure: wp.array2d(dtype=wp.float64), molar_mass: wp.array(dtype=wp.float64), sqrt_air_over_molar_mass: wp.array(dtype=wp.float64), sigma_molar: wp.array(dtype=wp.float64), activity_parameters: wp.array(dtype=wp.float64), effective_surface_tension: wp.array2d(dtype=wp.float64), activity_enabled: wp.int32, activity_mode: wp.int32, surface_tension_mode: wp.int32, water_species_index: wp.int32, fs_a_num: wp.array(dtype=wp.float64), fs_a_lin: wp.array(dtype=wp.float64), diffusion_coefficient_vapor: wp.array(dtype=wp.float64), latent_heat: wp.array(dtype=wp.float64), latent_heat_enabled: wp.int32, dynamic_viscosity: wp.array(dtype=wp.float64), mean_free_path: wp.array(dtype=wp.float64), temperature: wp.array(dtype=wp.float64), time_step: wp.float64, work_mass_transfer: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), gas_partitioning: wp.array2d(dtype=wp.int32), particle_to_gas: wp.array(dtype=wp.int32), kelvin_density: wp.float64, write_work: wp.int32)
```

Evaluate exact FP64 latent-heat/BAT proposal, gate, and evap bound.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L530-L747)

## particula.gpu.kernels._condensation_opt._fused_proposal_isothermal_kernel

*function*

```python
def _fused_proposal_isothermal_kernel(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), inv_density: wp.array(dtype=wp.float64), inv_molar_mass_reference: wp.array(dtype=wp.float64), partial_pressure: wp.array2d(dtype=wp.float64), rate_prefactor: wp.array2d(dtype=wp.float64), vapor_pressure: wp.array2d(dtype=wp.float64), molar_mass: wp.array(dtype=wp.float64), sqrt_air_over_molar_mass: wp.array(dtype=wp.float64), sigma_molar: wp.array(dtype=wp.float64), activity_parameters: wp.array(dtype=wp.float64), effective_surface_tension: wp.array2d(dtype=wp.float64), activity_enabled: wp.int32, activity_mode: wp.int32, surface_tension_mode: wp.int32, water_species_index: wp.int32, fs_a_num: wp.array(dtype=wp.float64), fs_a_lin: wp.array(dtype=wp.float64), diffusion_coefficient_vapor: wp.array(dtype=wp.float64), dynamic_viscosity: wp.array(dtype=wp.float64), mean_free_path: wp.array(dtype=wp.float64), temperature: wp.array(dtype=wp.float64), time_step: wp.float64, work_mass_transfer: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), gas_partitioning: wp.array2d(dtype=wp.int32), particle_to_gas: wp.array(dtype=wp.int32), kelvin_density: wp.float64, write_work: wp.int32)
```

Evaluate exact FP64 isothermal proposal, gate, and evaporation bound.

Reuses precomputed reciprocals, per-box-gas transport prefactors, particle
inverse radius, and hoisted total moles or kappa volumes across species.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L350-L527)

## particula.gpu.kernels._condensation_opt._fused_proposal_mixed_precision_kernel

*function*

```python
def _fused_proposal_mixed_precision_kernel(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), inv_density: wp.array(dtype=wp.float64), inv_density_f32: wp.array(dtype=wp.float32), inv_molar_mass_reference: wp.array(dtype=wp.float64), partial_pressure: wp.array2d(dtype=wp.float64), rate_prefactor_f32: wp.array2d(dtype=wp.float32), vapor_pressure: wp.array2d(dtype=wp.float64), molar_mass: wp.array(dtype=wp.float64), molar_mass_f32: wp.array(dtype=wp.float32), sqrt_air_molar_f32: wp.array(dtype=wp.float32), sigma_molar_f32: wp.array(dtype=wp.float32), activity_parameters: wp.array(dtype=wp.float64), effective_surface_tension: wp.array2d(dtype=wp.float64), activity_enabled: wp.int32, activity_mode: wp.int32, surface_tension_mode: wp.int32, water_species_index: wp.int32, fs_a_num_f32: wp.array(dtype=wp.float32), fs_a_lin_f32: wp.array(dtype=wp.float32), diffusion_coefficient_vapor: wp.array(dtype=wp.float64), latent_heat: wp.array(dtype=wp.float64), latent_heat_enabled: wp.int32, dynamic_viscosity: wp.array(dtype=wp.float64), mean_free_path_f32: wp.array(dtype=wp.float32), inv_rt_f32: wp.array(dtype=wp.float32), temperature: wp.array(dtype=wp.float64), time_step: wp.float64, work_mass_transfer: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), gas_partitioning: wp.array2d(dtype=wp.int32), particle_to_gas: wp.array(dtype=wp.int32), kelvin_density: wp.float64, write_work: wp.int32)
```

Evaluate mixed-precision proposal: FP32 geometry/transport/Kelvin,
FP64 activity, pressure difference, latent heat, and evaporation bound.

Rescales particle masses by 1e18 before FP32 volume summation to prevent
subnormal underflow on sub-micron aerosol masses (~1e-18 kg). Falls back
to FP64 exp when the Kelvin ratio exceeds 80 to avoid FP32 overflow.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L750-L1001)

## particula.gpu.kernels._condensation_opt._multiblock_apply_fast_or_finalize

*function*

```python
def _multiblock_apply_fast_or_finalize(masses: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64), finalized: wp.array3d(dtype=wp.float64), total_mass_transfer: wp.array3d(dtype=wp.float64), part_delta: wp.array3d(dtype=wp.float64), fast_ok: wp.array2d(dtype=wp.int32), failure: wp.array(dtype=wp.int32), substep: wp.int32)
```

Apply unscaled updates in parallel, or stage scaled transfer path.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1449-L1511)

## particula.gpu.kernels._condensation_opt._multiblock_finish_scale

*function*

```python
def _multiblock_finish_scale(gas_concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), part_pos: wp.array3d(dtype=wp.float64), part_neg: wp.array3d(dtype=wp.float64), part_unscaled: wp.array3d(dtype=wp.float64), demand: wp.array2d(dtype=wp.float64), release: wp.array2d(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64), gas_delta: wp.array2d(dtype=wp.float64), fast_ok: wp.array2d(dtype=wp.int32), failure: wp.array(dtype=wp.int32))
```

Finish block sums, compute uptake scale, and latch fast-path flag.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1380-L1446)

## particula.gpu.kernels._condensation_opt._multiblock_reconcile_fallback

*function*

```python
def _multiblock_reconcile_fallback(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64), finalized: wp.array3d(dtype=wp.float64), total_mass_transfer: wp.array3d(dtype=wp.float64), gas_delta: wp.array2d(dtype=wp.float64), part_delta: wp.array3d(dtype=wp.float64), fast_ok: wp.array2d(dtype=wp.int32), failure: wp.array(dtype=wp.int32), substep: wp.int32)
```

Scaled/reconciliation fallback; instant no-op when fast_ok == 1.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1514-L1599)

## particula.gpu.kernels._condensation_opt._multiblock_reduce_candidates

*function*

```python
def _multiblock_reduce_candidates(masses: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64), part_pos: wp.array3d(dtype=wp.float64), part_neg: wp.array3d(dtype=wp.float64), part_unscaled: wp.array3d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Multi-block deterministic Pass-1 reduction across all SMs.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1325-L1377)

## particula.gpu.kernels._condensation_opt._prepare_box_gas_factors_kernel

*function*

```python
def _prepare_box_gas_factors_kernel(gas_concentration: wp.array2d(dtype=wp.float64), molar_mass: wp.array(dtype=wp.float64), diffusion_coefficient_vapor: wp.array(dtype=wp.float64), mass_accommodation: wp.array(dtype=wp.float64), surface_tension: wp.array(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), temperature: wp.array(dtype=wp.float64), substep_time_step: wp.float64, partial_pressure: wp.array2d(dtype=wp.float64), rate_prefactor: wp.array2d(dtype=wp.float64), fs_a_num: wp.array(dtype=wp.float64), fs_a_lin: wp.array(dtype=wp.float64), sigma_molar: wp.array(dtype=wp.float64))
```

Precompute per-(box, gas) partial pressure, prefactors, and FS/Kelvin.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L135-L170)

## particula.gpu.kernels._condensation_opt._prepare_box_gas_factors_mp_kernel

*function*

```python
def _prepare_box_gas_factors_mp_kernel(gas_concentration: wp.array2d(dtype=wp.float64), molar_mass: wp.array(dtype=wp.float64), diffusion_coefficient_vapor: wp.array(dtype=wp.float64), mass_accommodation: wp.array(dtype=wp.float64), surface_tension: wp.array(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), temperature: wp.array(dtype=wp.float64), mean_free_path: wp.array(dtype=wp.float64), substep_time_step: wp.float64, partial_pressure: wp.array2d(dtype=wp.float64), rate_prefactor: wp.array2d(dtype=wp.float64), rate_prefactor_f32: wp.array2d(dtype=wp.float32), fs_a_num_f32: wp.array(dtype=wp.float32), fs_a_lin_f32: wp.array(dtype=wp.float32), sigma_molar_f32: wp.array(dtype=wp.float32), mean_free_path_f32: wp.array(dtype=wp.float32), inv_rt_f32: wp.array(dtype=wp.float32))
```

Refresh FP64 partial pressures and compact FP32 box/gas factors.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L173-L216)

## particula.gpu.kernels._condensation_opt._prepare_reciprocals_kernel

*function*

```python
def _prepare_reciprocals_kernel(values: wp.array(dtype=wp.float64), reciprocals: wp.array(dtype=wp.float64))
```

Precompute 1 / values[i] once per material at setup.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L110-L121)

## particula.gpu.kernels._condensation_opt._prepare_sqrt_air_molar_kernel

*function*

```python
def _prepare_sqrt_air_molar_kernel(molar_mass: wp.array(dtype=wp.float64), sqrt_air_over_molar_mass: wp.array(dtype=wp.float64))
```

Precompute sqrt(M_air / M_g) once per gas species at setup.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L94-L107)

## particula.gpu.kernels._condensation_opt._serial_scale_finalize_apply_couple

*function*

```python
def _serial_scale_finalize_apply_couple(masses: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64), demand: wp.array2d(dtype=wp.float64), release: wp.array2d(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64), finalized: wp.array3d(dtype=wp.float64), total_mass_transfer: wp.array3d(dtype=wp.float64), gas_delta: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32), substep: wp.int32)
```

Single-launch Kahan-order serial reduction, scaling, reconciliation,
mass update, accumulation, and gas coupling.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1166-L1322)

## particula.gpu.kernels._condensation_opt._single_launch_4substep_isothermal_coop

*function*

```python
def _single_launch_4substep_isothermal_coop(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), charge: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), inv_density: wp.array(dtype=wp.float64), inv_molar_ref: wp.array(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), vapor_pressure: wp.array2d(dtype=wp.float64), molar_mass: wp.array(dtype=wp.float64), sqrt_air_molar: wp.array(dtype=wp.float64), surface_tension: wp.array(dtype=wp.float64), activity_parameters: wp.array(dtype=wp.float64), mass_accommodation: wp.array(dtype=wp.float64), diffusion_vapor: wp.array(dtype=wp.float64), latent_heat_values: wp.array(dtype=wp.float64), latent_heat_enabled: wp.int32, mean_free_path: wp.array(dtype=wp.float64), temperature: wp.array(dtype=wp.float64), volume: wp.array(dtype=wp.float64), substep_dt: wp.float64, candidate: wp.array3d(dtype=wp.float64), finalized: wp.array3d(dtype=wp.float64), total_mass_transfer: wp.array3d(dtype=wp.float64), demand: wp.array2d(dtype=wp.float64), release: wp.array2d(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64), gas_delta: wp.array2d(dtype=wp.float64), energy_transfer: wp.array2d(dtype=wp.float64), gas_partitioning: wp.array2d(dtype=wp.int32), particle_to_gas: wp.array(dtype=wp.int32), gas_to_particle: wp.array(dtype=wp.int32), activity_enabled: wp.int32, activity_mode: wp.int32, water_species_index: wp.int32, kelvin_density: wp.float64, retire_resolved: wp.int32, has_energy: wp.int32, use_mixed: wp.int32, failure: wp.array(dtype=wp.int32))
```

Execute all 4 single-vapor substeps in one cooperative block launch.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1602-L1983)

## particula.gpu.kernels._condensation_opt._tiled_energy_transfer

*function*

```python
def _tiled_energy_transfer(total: wp.array3d(dtype=wp.float64), latent_heat: wp.array(dtype=wp.float64), energy: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), concentration: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Block-cooperative extensive latent energy transfer (J) in gas order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1986-L2013)

## particula.gpu.kernels._condensation_opt._tiled_scale_finalize_apply_couple

*function*

```python
def _tiled_scale_finalize_apply_couple(masses: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64), demand: wp.array2d(dtype=wp.float64), release: wp.array2d(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64), finalized: wp.array3d(dtype=wp.float64), total_mass_transfer: wp.array3d(dtype=wp.float64), gas_delta: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32), substep: wp.int32)
```

Single-launch block-cooperative reduction, scaling, reconciliation,
mass update, accumulation, and gas coupling.

Skips dead ``finalized`` writes on the common unscaled fast path and
overwrites ``total_mass_transfer`` on substep 0 to avoid read-modify-write.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1004-L1163)

## particula.gpu.kernels._condensation_opt.advance_fixed_substeps_optimized

*function*

```python
def advance_fixed_substeps_optimized(prepared: Any) -> tuple[Any, Any]
```

Execute the four-substep condensation sequence with fused kernels.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L2016-L2534)

## particula.gpu.kernels._condensation_opt.prepare_opt_scratch

*function*

```python
def prepare_opt_scratch(n_boxes: int, n_particles: int, n_species: int, n_gas: int, density: Any, molar_mass_reference: Any, gas_molar_mass: Any, surface_tension: Any, mass_accommodation: Any, diffusion_coefficient_vapor: Any, algorithm_mode: str, device: Any) -> _OptFixedScratch
```

Allocate compact per-species and per-(box, gas) device constants.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L219-L347)
