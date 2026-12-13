# particula.gpu.kernels._condensation_opt

*module*

Optimized fused and tiled kernels for fixed-step GPU condensation.

Implements ``algorithm_mode="optimized"`` for discrete, particle-resolved,
and statistical-node condensation while preserving the four-substep physical
model, inventory conservation, rounded-transfer reconciliation, and CUDA graph
capture compatibility.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L1-L1)

## particula.gpu.kernels._condensation_opt.BLOCK_DIM

*attribute* · *module attribute*

```python
BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L45-L45)

## particula.gpu.kernels._condensation_opt._GAS_R

*attribute* · *module attribute*

```python
_GAS_R = wp.constant(wp.float64(constants.GAS_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L46-L46)

## particula.gpu.kernels._condensation_opt._INV_SPHERE

*attribute* · *module attribute*

```python
_INV_SPHERE = wp.constant(wp.float64(3.0 / 4.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L48-L48)

## particula.gpu.kernels._condensation_opt._KB

*attribute* · *module attribute*

```python
_KB = wp.constant(wp.float64(constants.BOLTZMANN_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L47-L47)

## particula.gpu.kernels._condensation_opt._fused_apply_accumulate_kernel

*function*

```python
def _fused_apply_accumulate_kernel(masses: wp.array3d(dtype=wp.float64), finalized: wp.array3d(dtype=wp.float64), total_mass_transfer: wp.array3d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Apply finalized transfer to particle masses and accumulate step total.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L774-L792)

## particula.gpu.kernels._condensation_opt._fused_proposal_gate_bound_kernel

*function*

```python
def _fused_proposal_gate_bound_kernel(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), vapor_pressure: wp.array2d(dtype=wp.float64), molar_mass: wp.array(dtype=wp.float64), sqrt_air_over_molar_mass: wp.array(dtype=wp.float64), surface_tension: wp.array(dtype=wp.float64), activity_parameters: wp.array(dtype=wp.float64), molar_mass_reference: wp.array(dtype=wp.float64), effective_surface_tension: wp.array2d(dtype=wp.float64), activity_enabled: wp.int32, activity_mode: wp.int32, surface_tension_mode: wp.int32, water_species_index: wp.int32, mass_accommodation: wp.array(dtype=wp.float64), diffusion_coefficient_vapor: wp.array(dtype=wp.float64), latent_heat: wp.array(dtype=wp.float64), latent_heat_enabled: wp.int32, dynamic_viscosity: wp.array(dtype=wp.float64), mean_free_path: wp.array(dtype=wp.float64), temperature: wp.array(dtype=wp.float64), time_step: wp.float64, work_mass_transfer: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), gas_partitioning: wp.array2d(dtype=wp.int32), particle_to_gas: wp.array(dtype=wp.int32), kelvin_density: wp.float64)
```

Evaluate raw proposal, gate disabled lanes, and bound evaporation.

Skips particle slip/mobility/diffusivity when vapor diffusivity is positive,
skips unmapped or non-partitioning species before transcendental Kelvin and
activity evaluations, and hoists ``1 / (R * T)`` per particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L223-L404)

## particula.gpu.kernels._condensation_opt._fused_proposal_isothermal_kernel

*function*

```python
def _fused_proposal_isothermal_kernel(masses: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), density: wp.array(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), vapor_pressure: wp.array2d(dtype=wp.float64), molar_mass: wp.array(dtype=wp.float64), sqrt_air_over_molar_mass: wp.array(dtype=wp.float64), surface_tension: wp.array(dtype=wp.float64), activity_parameters: wp.array(dtype=wp.float64), molar_mass_reference: wp.array(dtype=wp.float64), effective_surface_tension: wp.array2d(dtype=wp.float64), activity_enabled: wp.int32, activity_mode: wp.int32, surface_tension_mode: wp.int32, water_species_index: wp.int32, mass_accommodation: wp.array(dtype=wp.float64), diffusion_coefficient_vapor: wp.array(dtype=wp.float64), dynamic_viscosity: wp.array(dtype=wp.float64), mean_free_path: wp.array(dtype=wp.float64), temperature: wp.array(dtype=wp.float64), time_step: wp.float64, work_mass_transfer: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), gas_partitioning: wp.array2d(dtype=wp.int32), particle_to_gas: wp.array(dtype=wp.int32), kelvin_density: wp.float64)
```

Register-lean isothermal proposal with wp.cbrt and single-pass kappa.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L67-L220)

## particula.gpu.kernels._condensation_opt._prepare_sqrt_air_molar_kernel

*function*

```python
def _prepare_sqrt_air_molar_kernel(molar_mass: wp.array(dtype=wp.float64), sqrt_air_over_molar_mass: wp.array(dtype=wp.float64))
```

Precompute sqrt(M_air / M_g) once per gas species at setup.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L51-L64)

## particula.gpu.kernels._condensation_opt._serial_reduce_candidates_and_scale

*function*

```python
def _serial_reduce_candidates_and_scale(candidate: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), masses: wp.array3d(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64), demand: wp.array2d(dtype=wp.float64), release: wp.array2d(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64))
```

Fused Kahan-order serial reduction and uptake scaling.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L722-L771)

## particula.gpu.kernels._condensation_opt._tiled_energy_transfer

*function*

```python
def _tiled_energy_transfer(total: wp.array3d(dtype=wp.float64), latent_heat: wp.array(dtype=wp.float64), energy: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), concentration: wp.array2d(dtype=wp.float64))
```

Block-cooperative extensive latent energy transfer (J) in gas order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L697-L719)

## particula.gpu.kernels._condensation_opt._tiled_finalize_apply_couple

*function*

```python
def _tiled_finalize_apply_couple(masses: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64), finalized: wp.array3d(dtype=wp.float64), total_mass_transfer: wp.array3d(dtype=wp.float64), gas_delta: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Fused finalize, reconciliation, mass update, and gas coupling.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L609-L694)

## particula.gpu.kernels._condensation_opt._tiled_reduce_candidates_and_scale

*function*

```python
def _tiled_reduce_candidates_and_scale(candidate: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), masses: wp.array3d(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64), demand: wp.array2d(dtype=wp.float64), release: wp.array2d(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64))
```

Block-cooperative demand/release reduction and uptake scaling.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L560-L606)

## particula.gpu.kernels._condensation_opt._tiled_scale_finalize_apply_couple

*function*

```python
def _tiled_scale_finalize_apply_couple(masses: wp.array3d(dtype=wp.float64), candidate: wp.array3d(dtype=wp.float64), concentration: wp.array2d(dtype=wp.float64), gas_concentration: wp.array2d(dtype=wp.float64), gas_to_particle: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64), demand: wp.array2d(dtype=wp.float64), release: wp.array2d(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64), finalized: wp.array3d(dtype=wp.float64), total_mass_transfer: wp.array3d(dtype=wp.float64), gas_delta: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Fused reduce, scale, finalize, reconcile, apply, and gas coupling.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L407-L557)

## particula.gpu.kernels._condensation_opt.advance_fixed_substeps_optimized

*function*

```python
def advance_fixed_substeps_optimized(prepared: Any) -> tuple[Any, Any]
```

Execute the four-substep condensation sequence with fused kernels.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_opt.py#L795-L1094)
