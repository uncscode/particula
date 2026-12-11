# particula.gpu.kernels._statistical_rate_interpolation

*module*

Guarded interpolation of native proposals at statistical shape nodes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_rate_interpolation.py#L1-L1)

## particula.gpu.kernels._statistical_rate_interpolation._evaluate_proposals

*function*

```python
def _evaluate_proposals(anchors: wp.array2d(dtype=wp.int32), left: wp.array2d(dtype=wp.int32), right: wp.array2d(dtype=wp.int32), weight: wp.array2d(dtype=wp.float64), anchor_pass: int, masses: Any, concentration: Any, density: Any, gas_concentration: Any, vapor_pressure: Any, molar_mass: Any, surface_tension: Any, kappas: Any, molar_mass_reference: Any, effective_surface_tension: Any, activity_enabled: wp.int32, activity_mode: wp.int32, surface_tension_mode: wp.int32, water_species_index: wp.int32, mass_accommodation: Any, diffusion_coefficient_vapor: Any, latent_heat: Any, latent_heat_enabled: wp.int32, dynamic_viscosity: Any, mean_free_path: Any, gas_constant: Any, boltzmann_constant: Any, temperature: Any, time_step: Any, mass_transfer: Any, particle_to_gas: Any, kelvin_density: wp.float64) -> None
```

Evaluate anchors first, then interpolate or reevaluate guarded nodes.

The index arrays and weights are fixed at binding. Native arguments use
the current gas and particle state. The output is kg per member per stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_rate_interpolation.py#L119-L242)

## particula.gpu.kernels._statistical_rate_interpolation._requires_exact_proposal

*function*

```python
def _requires_exact_proposal(box: int, slot: int, lower: int, upper: int, fraction: wp.float64, material: int, gas_lane: int, change: wp.float64, masses: Any, density: Any, gas_concentration: Any, vapor_pressure: Any, molar_mass: Any, references: Any, surface_tension: Any, temperature: Any, activity_enabled: wp.int32, water_index: wp.int32, gas_constant: wp.float64, kelvin_density: wp.float64)
```

Check live chord geometry and the native local condensation direction.

Reevaluate at a displaced node, a changed chord, or within one percent
of its local equilibrium vapor pressure. This also protects interiors
near a maximum in the Köhler curve when both anchors grow.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_rate_interpolation.py#L28-L116)

## particula.gpu.kernels._statistical_rate_interpolation.bind_interpolated_proposal

*function*

```python
def bind_interpolated_proposal(prepared, layout, pairs)
```

Bind a guarded single-vapor proposal to one validated device call.

**Parameters**

- `prepared` — Native four-stage call with material and gas bindings.
- `layout` — Immutable statistical shape mapping for these device nodes.
- `pairs` — Active map entries in (gas, solver material) order.

**Returns**

- A call retaining its private interpolation indices on the same device.
- When every point requires an exact evaluation the full call suffices.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_rate_interpolation.py#L245-L308)
