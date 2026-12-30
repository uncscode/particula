# particula.gpu.kernels.condensation

*module*

GPU kernels for fixed-step gas–particle mass transfer.

``condensation_step_gpu`` advances four equal substeps. Each uses the current
particle masses and gas concentrations, excludes inactive slots and disabled
species, limits evaporation to particle mass and uptake to available vapor,
then applies the same transfer to both reservoirs. Optimized kernels reuse
pure vapor pressures and carrier-gas properties across the four substeps.

An explicit ``CondensationSpeciesBinding`` maps particle materials to gases.
Transfer arrays use material order. Gas properties, reductions and energy
outputs use full gas order. For resolved particles, gas concentrations use
counts divided by box volume and extensive energy uses counts. Discrete PMF
requires unit volume. PDF and untagged populations are unsupported.

Preparation validates the inputs and binds caller-owned arrays and fallback
storage. Device validation may read back status flags. Enqueue reuses the
bound arrays. A failed preflight leaves caller state unchanged. Once device
writes begin, callers needing rollback must retain a snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1-L1)

## particula.gpu.kernels.condensation.ACTIVITY_MODE_BAT

*attribute* · *module attribute*

```python
ACTIVITY_MODE_BAT = wp.int32(2)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L104-L104)

## particula.gpu.kernels.condensation.ACTIVITY_MODE_IDEAL

*attribute* · *module attribute*

```python
ACTIVITY_MODE_IDEAL = wp.int32(0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L102-L102)

## particula.gpu.kernels.condensation.ACTIVITY_MODE_KAPPA

*attribute* · *module attribute*

```python
ACTIVITY_MODE_KAPPA = wp.int32(1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L103-L103)

## particula.gpu.kernels.condensation.SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED

*attribute* · *module attribute*

```python
SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED = wp.int32(1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L106-L106)

## particula.gpu.kernels.condensation.SURFACE_TENSION_MODE_STATIC

*attribute* · *module attribute*

```python
SURFACE_TENSION_MODE_STATIC = wp.int32(0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L105-L105)

## particula.gpu.kernels.condensation._DEFAULT_DIFFUSION_COEFFICIENT

*attribute* · *module attribute*

```python
_DEFAULT_DIFFUSION_COEFFICIENT = 2e-05
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L91-L91)

## particula.gpu.kernels.condensation._DEFAULT_MASS_ACCOMMODATION

*attribute* · *module attribute*

```python
_DEFAULT_MASS_ACCOMMODATION = 1.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L90-L90)

## particula.gpu.kernels.condensation._DEFAULT_SURFACE_TENSION

*attribute* · *module attribute*

```python
_DEFAULT_SURFACE_TENSION = 0.072
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L89-L89)

## particula.gpu.kernels.condensation._GAS_CONSTANT

*attribute* · *module attribute*

```python
_GAS_CONSTANT = wp.constant(wp.float64(constants.GAS_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L92-L92)

## particula.gpu.kernels.condensation._MIN_NATIVE_RADIUS

*attribute* · *module attribute*

```python
_MIN_NATIVE_RADIUS = wp.constant(wp.float64(1e-10))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L95-L95)

## particula.gpu.kernels.condensation._MOLECULAR_WEIGHT_AIR

*attribute* · *module attribute*

```python
_MOLECULAR_WEIGHT_AIR = wp.constant(wp.float64(constants.MOLECULAR_WEIGHT_AIR))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L94-L94)

## particula.gpu.kernels.condensation._PI

*attribute* · *module attribute*

```python
_PI = wp.constant(wp.float64(3.141592653589793))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L93-L93)

## particula.gpu.kernels.condensation._REF_TEMPERATURE_STP

*attribute* · *module attribute*

```python
_REF_TEMPERATURE_STP = wp.constant(wp.float64(constants.REF_TEMPERATURE_STP))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L99-L99)

## particula.gpu.kernels.condensation._REF_VISCOSITY_AIR_STP

*attribute* · *module attribute*

```python
_REF_VISCOSITY_AIR_STP = wp.constant(wp.float64(constants.REF_VISCOSITY_AIR_STP))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L96-L98)

## particula.gpu.kernels.condensation._SUTHERLAND_CONSTANT

*attribute* · *module attribute*

```python
_SUTHERLAND_CONSTANT = wp.constant(wp.float64(constants.SUTHERLAND_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L100-L100)

## particula.gpu.kernels.condensation.CondensationActivitySurfaceConfig

*class* · *dataclass*

```python
class CondensationActivitySurfaceConfig
```

Configure caller-owned activity and surface-tension sidecar inputs.

The frozen dataclass prevents rebinding fields, but does not make its Warp
arrays immutable. ``kappas`` and ``molar_mass_reference`` therefore remain
caller-owned mutable ``wp.float64`` arrays with shape ``(n_species,)``;
native species order is particle material order. Callers must retain
their lifetime and must not modify them concurrently
with a launch. Binary BAT evaluates both material activities.
Ideal and kappa modes evaluate activity only for ``water_species_index``;
every non-water vapor uses unit activity. Static tension uses the current
condensing-species index, while composition-weighted tension computes one
particle-wide value for every condensing species.

**Attributes**

- `activity_mode` (`Any`) — Ideal (0), kappa (1), BAT (2), or prepared (3).
- `provider` (`Any`) — A retained, shape-matched device binding for mode 3.
- `surface_tension_mode` (`Any`) — Integer selector: ``0`` for static or ``1`` for composition-weighted surface tension.
- `water_species_index` (`Any`) — Water material index. BAT requires zero.
- `bat_table` (`Any`) — Interleaved water and organic activities on a uniform organic mole-fraction grid from zero to one (BAT only).
- `kappas` (`Any`) — Caller-owned finite, non-negative ``wp.float64`` array of per-species kappa parameters with shape ``(n_species,)``.
- `molar_mass_reference` (`Any`) — Caller-owned positive ``wp.float64`` array of per-species molar masses [kg/mol], shaped ``(n_species,)`` and equal to mapped gas values for native ideal and kappa calls. BAT uses the molar masses of its binary fit. Unmapped material molar masses are independent. Legacy calls require gas order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L109-L147)

### particula.gpu.kernels.condensation.CondensationActivitySurfaceConfig.activity_mode

*attribute* · *instance attribute*

```python
activity_mode: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L141-L141)

### particula.gpu.kernels.condensation.CondensationActivitySurfaceConfig.bat_table

*attribute* · *class attribute* · *instance attribute*

```python
bat_table: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L146-L146)

### particula.gpu.kernels.condensation.CondensationActivitySurfaceConfig.kappas

*attribute* · *instance attribute*

```python
kappas: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L144-L144)

### particula.gpu.kernels.condensation.CondensationActivitySurfaceConfig.molar_mass_reference

*attribute* · *instance attribute*

```python
molar_mass_reference: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L145-L145)

### particula.gpu.kernels.condensation.CondensationActivitySurfaceConfig.provider

*attribute* · *class attribute* · *instance attribute*

```python
provider: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L147-L147)

### particula.gpu.kernels.condensation.CondensationActivitySurfaceConfig.surface_tension_mode

*attribute* · *instance attribute*

```python
surface_tension_mode: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L142-L142)

### particula.gpu.kernels.condensation.CondensationActivitySurfaceConfig.water_species_index

*attribute* · *instance attribute*

```python
water_species_index: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L143-L143)

### particula.gpu.kernels.condensation.CondensationActivitySurfaceConfig.__init__

*method*

```python
def __init__(activity_mode: Any, surface_tension_mode: Any, water_species_index: Any, kappas: Any, molar_mass_reference: Any, bat_table: Any = None, provider: Any = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L0-L0)

## particula.gpu.kernels.condensation.CondensationScratchBuffers

*class* · *dataclass*

```python
class CondensationScratchBuffers
```

Own reusable stable-shape buffers for a condensation-step update.

Each supplied array must be an active-device ``wp.float64`` array.
Transfer buffers use particle-material order with shape
``(n_boxes, n_particles, n_species)``. Box properties have shape
``(n_boxes,)``. Demand, release and scale use gas order with shape
``(n_boxes, n_gas)``. The gas and material widths may differ.

Preparation validates supplied storage and allocates missing fields.
Keep supplied arrays alive and unmodified until execution completes.
After a successful call, work holds the last gated proposal and total
holds the sum of applied transfers across the four substeps. A supplied
total buffer is returned by identity.

**Attributes**

- `work_mass_transfer` (`Any | None`) — Optional caller-owned work-transfer array with shape ``(n_boxes, n_particles, n_species)``.
- `total_mass_transfer` (`Any | None`) — Optional caller-owned applied-transfer accumulator with shape ``(n_boxes, n_particles, n_species)``.
- `dynamic_viscosity` (`Any | None`) — Optional caller-owned per-box dynamic-viscosity array with shape ``(n_boxes,)`` [Pa·s].
- `mean_free_path` (`Any | None`) — Optional caller-owned per-box mean-free-path array with shape ``(n_boxes,)`` [m].
- `positive_mass_transfer_demand` (`Any | None`) — Total proposed uptake per gas [kg/m³].
- `negative_mass_transfer_release` (`Any | None`) — Vapor released by evaporation [kg/m³].
- `positive_mass_transfer_scale` (`Any | None`) — Fraction of proposed uptake allowed by the gas inventory, dimensionless.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L150-L187)

### particula.gpu.kernels.condensation.CondensationScratchBuffers.dynamic_viscosity

*attribute* · *class attribute* · *instance attribute*

```python
dynamic_viscosity: Any | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L183-L183)

### particula.gpu.kernels.condensation.CondensationScratchBuffers.mean_free_path

*attribute* · *class attribute* · *instance attribute*

```python
mean_free_path: Any | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L184-L184)

### particula.gpu.kernels.condensation.CondensationScratchBuffers.negative_mass_transfer_release

*attribute* · *class attribute* · *instance attribute*

```python
negative_mass_transfer_release: Any | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L186-L186)

### particula.gpu.kernels.condensation.CondensationScratchBuffers.positive_mass_transfer_demand

*attribute* · *class attribute* · *instance attribute*

```python
positive_mass_transfer_demand: Any | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L185-L185)

### particula.gpu.kernels.condensation.CondensationScratchBuffers.positive_mass_transfer_scale

*attribute* · *class attribute* · *instance attribute*

```python
positive_mass_transfer_scale: Any | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L187-L187)

### particula.gpu.kernels.condensation.CondensationScratchBuffers.total_mass_transfer

*attribute* · *class attribute* · *instance attribute*

```python
total_mass_transfer: Any | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L182-L182)

### particula.gpu.kernels.condensation.CondensationScratchBuffers.work_mass_transfer

*attribute* · *class attribute* · *instance attribute*

```python
work_mass_transfer: Any | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L181-L181)

### particula.gpu.kernels.condensation.CondensationScratchBuffers.__init__

*method*

```python
def __init__(work_mass_transfer: Any | None = None, total_mass_transfer: Any | None = None, dynamic_viscosity: Any | None = None, mean_free_path: Any | None = None, positive_mass_transfer_demand: Any | None = None, negative_mass_transfer_release: Any | None = None, positive_mass_transfer_scale: Any | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L0-L0)

## particula.gpu.kernels.condensation._PreparedCondensationCall

*class* · *dataclass*

```python
class _PreparedCondensationCall
```

Retain validated state and device operations for one enqueue.

Setup validates inputs, normalizes the environment and allocates missing
buffers. Enqueue uses the retained device arrays for all four substeps.
Rebinding a container attribute after setup leaves these references intact.

**Attributes**

- `particles` (`Any`) — Validated resident Warp particle container returned by enqueue.
- `gas` (`Any`) — Validated resident Warp gas container retained for call identity.
- `thermodynamics` (`Any`) — Validated thermodynamic refresh configuration retained for call identity.
- `total_mass_transfer` (`Any`) — Whole-call finalized-transfer accumulator.
- `work_mass_transfer` (`Any`) — Raw-proposal workspace reused by each substep.
- `dimensions` (`tuple[int, int, int]`) — Fixed ``(n_boxes, n_particles, n_species)`` shape.
- `device` (`Any`) — Active Warp device for all retained arrays.
- `substep_time_step` (`Any`) — Equal duration of each of four substeps [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L190-L273)

### particula.gpu.kernels.condensation._PreparedCondensationCall.activity_enabled

*attribute* · *instance attribute*

```python
activity_enabled: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L229-L229)

### particula.gpu.kernels.condensation._PreparedCondensationCall.activity_mode

*attribute* · *instance attribute*

```python
activity_mode: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L230-L230)

### particula.gpu.kernels.condensation._PreparedCondensationCall.after_substep

*attribute* · *class attribute* · *instance attribute*

```python
after_substep: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L269-L269)

### particula.gpu.kernels.condensation._PreparedCondensationCall.algorithm_mode

*attribute* · *class attribute* · *instance attribute*

```python
algorithm_mode: str = 'optimized'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L270-L270)

### particula.gpu.kernels.condensation._PreparedCondensationCall.candidate

*attribute* · *instance attribute*

```python
candidate: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L222-L222)

### particula.gpu.kernels.condensation._PreparedCondensationCall.committed_transfer

*attribute* · *class attribute* · *instance attribute*

```python
committed_transfer: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L268-L268)

### particula.gpu.kernels.condensation._PreparedCondensationCall.demand

*attribute* · *instance attribute*

```python
demand: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L219-L219)

### particula.gpu.kernels.condensation._PreparedCondensationCall.device

*attribute* · *instance attribute*

```python
device: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L243-L243)

### particula.gpu.kernels.condensation._PreparedCondensationCall.diffusion_coefficient_vapor

*attribute* · *instance attribute*

```python
diffusion_coefficient_vapor: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L216-L216)

### particula.gpu.kernels.condensation._PreparedCondensationCall.dimensions

*attribute* · *instance attribute*

```python
dimensions: tuple[int, int, int]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L242-L242)

### particula.gpu.kernels.condensation._PreparedCondensationCall.distribution_kind

*attribute* · *instance attribute*

```python
distribution_kind: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L259-L259)

### particula.gpu.kernels.condensation._PreparedCondensationCall.dynamic_viscosity

*attribute* · *instance attribute*

```python
dynamic_viscosity: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L225-L225)

### particula.gpu.kernels.condensation._PreparedCondensationCall.effective_surface_tension

*attribute* · *instance attribute*

```python
effective_surface_tension: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L233-L233)

### particula.gpu.kernels.condensation._PreparedCondensationCall.energy_transfer

*attribute* · *instance attribute*

```python
energy_transfer: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L241-L241)

### particula.gpu.kernels.condensation._PreparedCondensationCall.failure

*attribute* · *class attribute* · *instance attribute*

```python
failure: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L261-L261)

### particula.gpu.kernels.condensation._PreparedCondensationCall.finalized

*attribute* · *instance attribute*

```python
finalized: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L223-L223)

### particula.gpu.kernels.condensation._PreparedCondensationCall.flux_guard

*attribute* · *class attribute* · *instance attribute*

```python
flux_guard: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L266-L266)

### particula.gpu.kernels.condensation._PreparedCondensationCall.gas

*attribute* · *instance attribute*

```python
gas: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L212-L212)

### particula.gpu.kernels.condensation._PreparedCondensationCall.gas_concentration

*attribute* · *instance attribute*

```python
gas_concentration: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L248-L248)

### particula.gpu.kernels.condensation._PreparedCondensationCall.gas_delta

*attribute* · *instance attribute*

```python
gas_delta: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L224-L224)

### particula.gpu.kernels.condensation._PreparedCondensationCall.gas_molar_mass

*attribute* · *instance attribute*

```python
gas_molar_mass: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L250-L250)

### particula.gpu.kernels.condensation._PreparedCondensationCall.gas_partitioning

*attribute* · *instance attribute*

```python
gas_partitioning: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L251-L251)

### particula.gpu.kernels.condensation._PreparedCondensationCall.gas_species_count

*attribute* · *instance attribute*

```python
gas_species_count: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L260-L260)

### particula.gpu.kernels.condensation._PreparedCondensationCall.gas_to_particle

*attribute* · *instance attribute*

```python
gas_to_particle: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L256-L256)

### particula.gpu.kernels.condensation._PreparedCondensationCall.gas_vapor_pressure

*attribute* · *instance attribute*

```python
gas_vapor_pressure: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L249-L249)

### particula.gpu.kernels.condensation._PreparedCondensationCall.has_unmapped_species

*attribute* · *class attribute* · *instance attribute*

```python
has_unmapped_species: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L272-L272)

### particula.gpu.kernels.condensation._PreparedCondensationCall.heat_transition_factor

*attribute* · *instance attribute*

```python
heat_transition_factor: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L239-L239)

### particula.gpu.kernels.condensation._PreparedCondensationCall.independent_heat

*attribute* · *instance attribute*

```python
independent_heat: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L240-L240)

### particula.gpu.kernels.condensation._PreparedCondensationCall.ion_material_indices

*attribute* · *class attribute* · *instance attribute*

```python
ion_material_indices: tuple[int, int] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L263-L263)

### particula.gpu.kernels.condensation._PreparedCondensationCall.kappas

*attribute* · *instance attribute*

```python
kappas: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L227-L227)

### particula.gpu.kernels.condensation._PreparedCondensationCall.kelvin_density

*attribute* · *class attribute* · *instance attribute*

```python
kelvin_density: float = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L264-L264)

### particula.gpu.kernels.condensation._PreparedCondensationCall.kernel_pressure

*attribute* · *instance attribute*

```python
kernel_pressure: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L235-L235)

### particula.gpu.kernels.condensation._PreparedCondensationCall.latent_heat

*attribute* · *instance attribute*

```python
latent_heat: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L236-L236)

### particula.gpu.kernels.condensation._PreparedCondensationCall.latent_heat_enabled

*attribute* · *instance attribute*

```python
latent_heat_enabled: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L238-L238)

### particula.gpu.kernels.condensation._PreparedCondensationCall.latent_heat_values

*attribute* · *instance attribute*

```python
latent_heat_values: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L237-L237)

### particula.gpu.kernels.condensation._PreparedCondensationCall.mass_accommodation

*attribute* · *instance attribute*

```python
mass_accommodation: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L215-L215)

### particula.gpu.kernels.condensation._PreparedCondensationCall.mean_free_path

*attribute* · *instance attribute*

```python
mean_free_path: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L226-L226)

### particula.gpu.kernels.condensation._PreparedCondensationCall.molar_mass_reference

*attribute* · *instance attribute*

```python
molar_mass_reference: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L228-L228)

### particula.gpu.kernels.condensation._PreparedCondensationCall.opt_scratch

*attribute* · *class attribute* · *instance attribute*

```python
opt_scratch: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L271-L271)

### particula.gpu.kernels.condensation._PreparedCondensationCall.parallel_reductions

*attribute* · *class attribute* · *instance attribute*

```python
parallel_reductions: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L262-L262)

### particula.gpu.kernels.condensation._PreparedCondensationCall.particle_charge

*attribute* · *instance attribute*

```python
particle_charge: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L258-L258)

### particula.gpu.kernels.condensation._PreparedCondensationCall.particle_concentration

*attribute* · *instance attribute*

```python
particle_concentration: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L246-L246)

### particula.gpu.kernels.condensation._PreparedCondensationCall.particle_density

*attribute* · *instance attribute*

```python
particle_density: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L247-L247)

### particula.gpu.kernels.condensation._PreparedCondensationCall.particle_masses

*attribute* · *instance attribute*

```python
particle_masses: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L245-L245)

### particula.gpu.kernels.condensation._PreparedCondensationCall.particle_to_gas

*attribute* · *instance attribute*

```python
particle_to_gas: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L255-L255)

### particula.gpu.kernels.condensation._PreparedCondensationCall.particle_volume

*attribute* · *instance attribute*

```python
particle_volume: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L257-L257)

### particula.gpu.kernels.condensation._PreparedCondensationCall.particles

*attribute* · *instance attribute*

```python
particles: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L211-L211)

### particula.gpu.kernels.condensation._PreparedCondensationCall.provider

*attribute* · *class attribute* · *instance attribute*

```python
provider: Any = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L265-L265)

### particula.gpu.kernels.condensation._PreparedCondensationCall.refresh_temperature

*attribute* · *instance attribute*

```python
refresh_temperature: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L234-L234)

### particula.gpu.kernels.condensation._PreparedCondensationCall.release

*attribute* · *instance attribute*

```python
release: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L220-L220)

### particula.gpu.kernels.condensation._PreparedCondensationCall.scale

*attribute* · *instance attribute*

```python
scale: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L221-L221)

### particula.gpu.kernels.condensation._PreparedCondensationCall.species_binding

*attribute* · *instance attribute*

```python
species_binding: CondensationSpeciesBinding
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L254-L254)

### particula.gpu.kernels.condensation._PreparedCondensationCall.staged_arrays

*attribute* · *class attribute* · *instance attribute*

```python
staged_arrays: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L267-L267)

### particula.gpu.kernels.condensation._PreparedCondensationCall.substep_time_step

*attribute* · *instance attribute*

```python
substep_time_step: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L244-L244)

### particula.gpu.kernels.condensation._PreparedCondensationCall.surface_tension

*attribute* · *instance attribute*

```python
surface_tension: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L214-L214)

### particula.gpu.kernels.condensation._PreparedCondensationCall.surface_tension_mode

*attribute* · *instance attribute*

```python
surface_tension_mode: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L231-L231)

### particula.gpu.kernels.condensation._PreparedCondensationCall.thermodynamics

*attribute* · *instance attribute*

```python
thermodynamics: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L213-L213)

### particula.gpu.kernels.condensation._PreparedCondensationCall.thermodynamics_modes

*attribute* · *instance attribute*

```python
thermodynamics_modes: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L252-L252)

### particula.gpu.kernels.condensation._PreparedCondensationCall.thermodynamics_parameters

*attribute* · *instance attribute*

```python
thermodynamics_parameters: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L253-L253)

### particula.gpu.kernels.condensation._PreparedCondensationCall.total_mass_transfer

*attribute* · *instance attribute*

```python
total_mass_transfer: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L217-L217)

### particula.gpu.kernels.condensation._PreparedCondensationCall.water_species_index

*attribute* · *instance attribute*

```python
water_species_index: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L232-L232)

### particula.gpu.kernels.condensation._PreparedCondensationCall.work_mass_transfer

*attribute* · *instance attribute*

```python
work_mass_transfer: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L218-L218)

### particula.gpu.kernels.condensation._PreparedCondensationCall.write_work_proposal

*attribute* · *class attribute* · *instance attribute*

```python
write_work_proposal: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L273-L273)

### particula.gpu.kernels.condensation._PreparedCondensationCall.__init__

*method*

```python
def __init__(particles: Any, gas: Any, thermodynamics: Any, surface_tension: Any, mass_accommodation: Any, diffusion_coefficient_vapor: Any, total_mass_transfer: Any, work_mass_transfer: Any, demand: Any, release: Any, scale: Any, candidate: Any, finalized: Any, gas_delta: Any, dynamic_viscosity: Any, mean_free_path: Any, kappas: Any, molar_mass_reference: Any, activity_enabled: Any, activity_mode: Any, surface_tension_mode: Any, water_species_index: Any, effective_surface_tension: Any, refresh_temperature: Any, kernel_pressure: Any, latent_heat: Any, latent_heat_values: Any, latent_heat_enabled: Any, heat_transition_factor: Any, independent_heat: Any, energy_transfer: Any, dimensions: tuple[int, int, int], device: Any, substep_time_step: Any, particle_masses: Any, particle_concentration: Any, particle_density: Any, gas_concentration: Any, gas_vapor_pressure: Any, gas_molar_mass: Any, gas_partitioning: Any, thermodynamics_modes: Any, thermodynamics_parameters: Any, species_binding: CondensationSpeciesBinding, particle_to_gas: Any, gas_to_particle: Any, particle_volume: Any, particle_charge: Any, distribution_kind: int, gas_species_count: int, failure: Any = None, parallel_reductions: Any = None, ion_material_indices: tuple[int, int] | None = None, kelvin_density: float = 0.0, provider: Any = None, flux_guard: Any = None, staged_arrays: tuple = (), committed_transfer: Any = None, after_substep: Any = None, algorithm_mode: str = 'optimized', opt_scratch: Any = None, has_unmapped_species: bool = False, write_work_proposal: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L0-L0)

## particula.gpu.kernels.condensation._accumulate_finalized_mass_transfer_kernel

*function*

```python
def _accumulate_finalized_mass_transfer_kernel(finalized: Any, total_mass_transfer: Any) -> None
```

Add one inventory-limited transfer to the whole-call total.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1242-L1253)

## particula.gpu.kernels.condensation._advance_fixed_substeps

*function*

```python
def _advance_fixed_substeps(prepared: _PreparedCondensationCall) -> tuple[Any, Any]
```

Enqueue the bound four-substep device sequence without setup work.

The reference path refreshes thermodynamic properties and computes
requested energy after each substep. Optimized kernels refresh fixed
properties once and compute energy from the accumulated transfer at the
end. With every material mapped, the first optimized substep overwrites
the total directly. Otherwise the buffer is cleared before accumulation.

**Parameters**

- `prepared` (`_PreparedCondensationCall`) — Fully validated call record returned by ``_prepare_condensation_step_gpu``.

**Returns**

- (`Any`) — A tuple containing the resident particle container and the accumulated
- (`Any`) — finalized mass-transfer buffer, both retained by the prepared record.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L3231-L3481)

## particula.gpu.kernels.condensation._bound_evaporation_candidate_kernel

*function*

```python
def _bound_evaporation_candidate_kernel(masses: Any, gated_transfer: Any, candidate: Any) -> None
```

Copy a gated proposal while bounding evaporation by owned mass.

**Parameters**

- `masses` (`Any`) — Particle masses ``(n_boxes, n_particles, n_species)`` [kg].
- `gated_transfer` (`Any`) — Already partitioning-gated transfer proposal matching ``masses`` [kg].
- `candidate` (`Any`) — Output bounded proposal matching ``masses`` [kg].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1309-L1331)

## particula.gpu.kernels.condensation._check_condensation_failure

*function*

```python
def _check_condensation_failure(call)
```

Read the direct step status only at a synchronous API boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L3136-L3146)

## particula.gpu.kernels.condensation._clear_energy_transfer_kernel

*function*

```python
def _clear_energy_transfer_kernel(energy_transfer: Any) -> None
```

Clear caller-owned whole-call energy diagnostic storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1231-L1239)

## particula.gpu.kernels.condensation._clear_mass_transfer_kernel

*function*

```python
def _clear_mass_transfer_kernel(total_mass_transfer: Any) -> None
```

Clear the fixed-shape accumulator before the four-substep update.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1218-L1228)

## particula.gpu.kernels.condensation._commit_provider_step

*function*

```python
def _commit_provider_step(staged: wp.array(dtype=Any), live: wp.array(dtype=Any), failure: wp.array(dtype=int))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L3124-L3133)

## particula.gpu.kernels.condensation._condensation_mass_transfer_impl

*function*

```python
def _condensation_mass_transfer_impl(masses: Any, concentration: Any, density: Any, gas_concentration: Any, vapor_pressure: Any, molar_mass: Any, surface_tension: Any, activity_parameters: Any, molar_mass_reference: Any, effective_surface_tension: Any, activity_enabled: wp.int32, activity_mode: wp.int32, surface_tension_mode: wp.int32, water_species_index: wp.int32, mass_accommodation: Any, diffusion_coefficient_vapor: Any, latent_heat: Any, latent_heat_enabled: wp.int32, heat_transition_factor: Any, independent_heat: wp.int32, dynamic_viscosity: Any, mean_free_path: Any, gas_constant: Any, boltzmann_constant: Any, temperature: Any, time_step: Any, mass_transfer: Any, particle_to_gas: Any, partitioning: Any, native: wp.int32, kelvin_density: Any, box_idx: int, particle_idx: int) -> int
```

Write each proposal once and report invalid active heat balances.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L532-L888)

## particula.gpu.kernels.condensation._copy_pressure_to_float64_kernel

*function*

```python
def _copy_pressure_to_float64_kernel(pressure: Any, output: Any) -> None
```

Copy normalized pressures into a float64 device buffer.

**Parameters**

- `pressure` (`Any`) — Normalized per-box pressure array ``(n_boxes,)`` [Pa].
- `output` (`Any`) — Float64 per-box output array ``(n_boxes,)`` [Pa].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1111-L1124)

## particula.gpu.kernels.condensation._copy_temperature_to_float64_kernel

*function*

```python
def _copy_temperature_to_float64_kernel(temperature: Any, output: Any) -> None
```

Copy normalized temperatures to a float64 device buffer.

This device-only helper prepares non-float64 normalized temperatures for
thermodynamic vapor-pressure refresh without changing the input buffer.

**Parameters**

- `temperature` (`Any`) — Normalized per-box temperature array ``(n_boxes,)`` [K].
- `output` (`Any`) — Float64 per-box output array ``(n_boxes,)`` [K].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1092-L1108)

## particula.gpu.kernels.condensation._couple_finalized_transfer_to_gas_kernel

*function*

```python
def _couple_finalized_transfer_to_gas_kernel(gas_delta: Any, gas_concentration: Any) -> None
```

Run the shared device operation through the direct kernel API.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1280-L1290)

## particula.gpu.kernels.condensation._couple_finalized_transfer_to_gas_kernel_body

*function*

```python
def _couple_finalized_transfer_to_gas_kernel_body(gas_delta: Any, gas_concentration: Any, box_idx: wp.int32, species_idx: wp.int32) -> None
```

Couple a prevalidated finalized-transfer reduction to gas.

Each box-species lane subtracts a finite, concentration-weighted particle
transfer delta from gas. Negative finalized transfer therefore adds
evaporated inventory to gas.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1256-L1277)

## particula.gpu.kernels.condensation._couple_finalized_transfer_to_gas_kernel_guarded

*function*

```python
def _couple_finalized_transfer_to_gas_kernel_guarded(gas_delta: Any, gas_concentration: Any, failure: wp.array(dtype=wp.int32)) -> None
```

Skip this resident writer after a latched simulation failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1293-L1306)

## particula.gpu.kernels.condensation._effective_surface_tension_kernel

*function*

```python
def _effective_surface_tension_kernel(masses: Any, density: Any, surface_tension: Any, output: Any) -> None
```

Compute one composition-weighted surface tension per particle.

The output is recalculated from the current mass in each substep and reused
for every condensing species of that particle, avoiding a full composition
reduction per species.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1073-L1089)

## particula.gpu.kernels.condensation._enqueue_prepared_condensation_call

*function*

```python
def _enqueue_prepared_condensation_call(p)
```

Commit a provider step once every refreshed composition passes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L3149-L3170)

## particula.gpu.kernels.condensation._finalize_and_apply_inventory_transfer_kernel

*function*

```python
def _finalize_and_apply_inventory_transfer_kernel(masses: Any, candidate: Any, scale: Any, finalized: Any) -> None
```

Finalize bounded evaporation and inventory-scaled uptake.

Negative candidates are retained and positive candidates are multiplied by
their box-species scale. This kernel has no gas-concentration argument and
therefore does not perform gas coupling.

**Parameters**

- `masses` (`Any`) — Particle masses used to determine the species count [kg].
- `candidate` (`Any`) — Bounded, already gated transfer proposal [kg].
- `scale` (`Any`) — Positive-transfer fractions by box and species.
- `finalized` (`Any`) — Output applied transfer matching ``masses`` [kg].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1409-L1434)

## particula.gpu.kernels.condensation._finalize_inventory_limited_mass_transfer

*function*

```python
def _finalize_inventory_limited_mass_transfer(particles: Any, gas: Any, gated_mass_transfer: Any, scratch_buffers: CondensationScratchBuffers | Any | None = None, *, energy_transfer: Any | None = None) -> Any
```

Finalize a pre-gated proposal under particle and gas inventory limits.

This test helper accepts discrete counts and matching particle and gas
lanes. It caps evaporation at the available particle mass, then limits
uptake to the initial gas inventory plus released vapor. It updates
particle masses and reduction scratch while leaving gas unchanged.
The public step also couples gas and handles resolved particle counts.

**Parameters**

- `particles` (`Any`) — GPU particle data with float64 masses and concentrations.
- `gas` (`Any`) — GPU gas data whose concentration supplies read-only inventory.
- `gated_mass_transfer` (`Any`) — Float64 ``(n_boxes, n_particles, n_species)`` proposal [kg] with disabled species and inactive slots zeroed.
- `scratch_buffers` (`CondensationScratchBuffers | Any | None`) (default: `None`) — Optional storage for demand, release and scale.
- `energy_transfer` (`Any | None`) (default: `None`) — Optional energy output protected from aliasing with scratch buffers. The helper leaves this output untouched.

**Returns**

- (`Any`) — Applied transfer [kg] in a new float64 array shaped like the masses.

**Raises**

- `ValueError` — If physical inputs are invalid, buffers have incompatible
metadata, or inventory finalization sidecars overlap protected or
peer storage.

> **Notes**
>
> Preflight validation finishes before this helper resolves fallback
> state, allocates output, or launches a mutating kernel. Validation
> failures leave caller-owned state unchanged; this does not promise
> rollback after a post-launch device-runtime failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L2106-L2245)

## particula.gpu.kernels.condensation._get_mapped_proposal_inputs

*function*

```python
def _get_mapped_proposal_inputs(p: _PreparedCondensationCall, activities: Any, dest: Any) -> list[Any]
```

Collect native material inputs and the output buffer for a proposal.

**Parameters**

- `p` (`_PreparedCondensationCall`) — Prepared condensation call with current device arrays.
- `activities` (`Any`) — Material activity configuration or evaluated activity.
- `dest` (`Any`) — Raw per-node mass-transfer output (kg per member).

**Returns**

- (`list[Any]`) — Kernel arguments in the order expected by the mapped proposal kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L3173-L3218)

## particula.gpu.kernels.condensation._mapped_condensation_mass_transfer_kernel

*function*

```python
def _mapped_condensation_mass_transfer_kernel(masses: Any, concentration: Any, density: Any, gas_concentration: Any, vapor_pressure: Any, molar_mass: Any, surface_tension: Any, kappas: Any, molar_mass_reference: Any, effective_surface_tension: Any, activity_enabled: wp.int32, activity_mode: wp.int32, surface_tension_mode: wp.int32, water_species_index: wp.int32, mass_accommodation: Any, diffusion_coefficient_vapor: Any, latent_heat: Any, latent_heat_enabled: wp.int32, dynamic_viscosity: Any, mean_free_path: Any, gas_constant: Any, boltzmann_constant: Any, temperature: Any, time_step: Any, mass_transfer: Any, particle_to_gas: Any, kelvin_density: wp.float64, heat_transition_factor: Any, independent_heat: wp.int32, partitioning: Any, failure: wp.array(dtype=wp.int32)) -> None
```

Compute particle-ordered proposals from full-gas mapped sources.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L998-L1070)

## particula.gpu.kernels.condensation._mapped_proposal

*function*

```python
def _mapped_proposal(p, activities, dest)
```

Evaluate the native proposal at every physical node.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L3221-L3228)

## particula.gpu.kernels.condensation._prepare_condensation_step_gpu

*function*

```python
def _prepare_condensation_step_gpu(particles: Any, gas: Any, temperature: float | Any | None, pressure: float | Any | None, time_step: float, surface_tension: Any | None = None, mass_accommodation: Any | None = None, diffusion_coefficient_vapor: Any | None = None, mass_transfer: Any | None = None, *, environment: Any | None = None, thermodynamics: ThermodynamicsConfig | Any | None = None, activity_surface: CondensationActivitySurfaceConfig | Any | None = None, scratch_buffers: CondensationScratchBuffers | Any | None = None, latent_heat: Any | None = None, heat_transition_factor: Any | None = None, energy_transfer: Any | None = None, thermal_work: Any | None = None, species_binding: CondensationSpeciesBinding | None = None, reduction: str = 'auto', algorithm_mode: str = 'optimized') -> _PreparedCondensationCall
```

Validate and bind a fixed four-substep condensation device call.

**Parameters**

- `particles` (`Any`) — GPU-resident particle data.
- `gas` (`Any`) — GPU-resident gas data. ``gas.partitioning`` must be an active-device binary ``wp.int32`` mask shaped ``(n_boxes, n_gas)``.
- `temperature` (`float | Any | None`) — Direct gas temperature as either a scalar or a Warp array with shape ``(n_boxes,)``. Use ``None`` only with ``environment=...``.
- `pressure` (`float | Any | None`) — Direct gas pressure as either a scalar or a Warp array with shape ``(n_boxes,)``. Use ``None`` only with ``environment=...``.
- `time_step` (`float`) — Total condensation time step [s], divided into four equal substeps.
- `surface_tension` (`Any | None`) (default: `None`) — Optional per-species surface tension [N/m].
- `mass_accommodation` (`Any | None`) (default: `None`) — Optional per-species accommodation coefficient.
- `diffusion_coefficient_vapor` (`Any | None`) (default: `None`) — Optional per-species vapor diffusion coefficient [m^2/s].
- `mass_transfer` (`Any | None`) (default: `None`) — Optional preallocated whole-call accumulator for the inventory-limited applied transfer [kg], with shape ``(n_boxes, n_particles, n_species)``. It is not raw proposal workspace.
- `environment` (`Any | None`) (default: `None`) — Optional ``WarpEnvironmentData`` with ``(n_boxes,)`` temperature and pressure arrays on the same device as ``particles`` and ``gas``. This mode is supported when both direct inputs are ``None``.
- `thermodynamics` (`ThermodynamicsConfig | Any | None`) (default: `None`) — Required caller-owned, device-local thermodynamic sidecar with model arrays matching the ordered gas species.
- `activity_surface` (`CondensationActivitySurfaceConfig | Any | None`) (default: `None`) — Optional device-local activity and surface-tension configuration. Omission selects unit activity and static tension.
- `scratch_buffers` (`CondensationScratchBuffers | Any | None`) (default: `None`) — Optional ``CondensationScratchBuffers`` retained by identity. Keep supplied arrays alive and unmodified until the launch completes.
- `heat_transition_factor` (`Any | None`) (default: `None`) — Optional gas-ordered float64 heat conductance factors in (0, 1]. Omit to share each vapor transition factor.
- `latent_heat` (`Any | None`) (default: `None`) — Optional gas-ordered latent heat [J/kg], shape ``(n_gas,)``. A zero entry uses the isothermal rate for that gas.
- `energy_transfer` (`Any | None`) (default: `None`) — Optional write-only energy output [J] with shape ``(n_boxes, n_gas)``. Requires ``latent_heat``. The previous contents are ignored, including nonfinite values.
- `thermal_work` (`Any | None`) (default: `None`) — Optional gas-ordered workspace [J/kg] with shape ``(n_gas,)``. Validated and reserved for future use.
- `species_binding` (`CondensationSpeciesBinding | None`) (default: `None`) — Explicit native gas/material map pinned to these exact carriers. Native transport/thermal arrays and reductions use full gas width; activity/surface arrays and transfers use material width. Native energy weights applied transfers by counts (density times unit volume for PMF). Untagged calls reject; this binding is required.
- `reduction` (`str`) (default: `'auto'`) — Sum slots using ``"auto"``, ``"serial"`` or ``"chunked"``.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Select ``"optimized"``, ``"reference"`` or ``"mixed_precision"``.

**Returns**

- (`_PreparedCondensationCall`) — Private prepared call retaining validated inputs, resolved device
- (`_PreparedCondensationCall`) — buffers, and the fixed substep duration. It does not enqueue the
- (`_PreparedCondensationCall`) — condensation sequence.

**Raises**

- `ValueError` — If species counts, array lengths, or devices mismatch.
- `ValueError` — If ``gas.partitioning`` is not an active-device binary
 ``wp.int32`` array shaped ``(n_boxes, n_gas)``.
- `ValueError` — If direct ``temperature`` or ``pressure`` inputs are mixed
with ``environment``.
- `ValueError` — If direct inputs are missing when ``environment`` is
omitted.
- `ValueError` — If environment arrays do not match ``(n_boxes,)`` or the
caller device.
- `ValueError` — If direct non-scalar, non-Warp-array temperature or
pressure inputs are provided.
- `ValueError` — If ``thermodynamics`` is absent or does not match the gas
species, active device, or required fixed schema.
- `ValueError` — If ``activity_surface`` violates its frozen-sidecar,
selector, device-array, domain, or molar-mass ordering contract.
- `ValueError` — If ``scratch_buffers`` is not the exact frozen sidecar type,
a supplied field lacks its stable active-device ``wp.float64``
metadata, or ``mass_transfer`` overlaps a supplied scratch transfer
field.
- `ValueError` — If ``latent_heat`` or ``thermal_work`` is not a finite,
non-negative active-device ``wp.float64`` array shaped
``(n_gas,)``. Latent heat above ``1e9`` J/kg is also rejected
before launch to prevent non-isothermal arithmetic overflow.
- `ValueError` — If ``energy_transfer`` is supplied without valid
``latent_heat`` or lacks active-device ``wp.float64``
``(n_boxes, n_gas)`` metadata.

> **Notes**
>
> Accepted environment sources are scalar direct inputs, direct
> ``(n_boxes,)`` Warp arrays, hybrid scalar-plus-Warp-array direct
> inputs, or keyword-only ``environment=...`` execution. NumPy arrays,
> Python lists, and other non-Warp direct array-likes are rejected.
> 
> Particle masses and gas concentration are updated in-place on the GPU.
> Callers requiring rollback must retain or restore pre-call snapshots of
> both fields and of caller-owned output buffers.
> 
> Temperature and pressure are fixed during the four equal substeps.
> Float32 temperature inputs are converted to float64 on the device.
> Setup checks buffer ownership before mutation. A supplied
> ``mass_transfer`` excludes both scratch transfer fields, but can
> coexist with property-only scratch.
> 
> Transfer outputs describe successful calls only. Work holds the final
> gated proposal and total accumulates inventory-limited transfers.
> Energy is the signed whole-call transfer weighted by particle counts
> and the latent heat of each mapped gas.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L2342-L3121)

## particula.gpu.kernels.condensation._prepare_environment_properties_kernel

*function*

```python
def _prepare_environment_properties_kernel(temperature: Any, pressure: Any, dynamic_viscosity: Any, mean_free_path: Any) -> None
```

Precompute box-level gas properties for one condensation substep.

**Parameters**

- `temperature` (`Any`) — Per-box gas temperatures ``(n_boxes,)`` [K].
- `pressure` (`Any`) — Per-box gas pressures ``(n_boxes,)`` [Pa].
- `dynamic_viscosity` (`Any`) — Output dynamic viscosity array ``(n_boxes,)`` [Pa·s].
- `mean_free_path` (`Any`) — Output mean free path array ``(n_boxes,)`` [m].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1127-L1160)

## particula.gpu.kernels.condensation._read_float64_array

*function*

```python
def _read_float64_array(array: Any) -> np.ndarray
```

Return a Warp array's values as a float64 NumPy array for validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L276-L278)

## particula.gpu.kernels.condensation._reduce_inventory_candidates_kernel

*function*

```python
def _reduce_inventory_candidates_kernel(candidate: Any, population: Any, volume: Any, demand: Any, release: Any) -> None
```

Reduce concentration-weighted demand and release in index order.

Each ``(box, species)`` lane traverses particles in ascending index order,
avoiding atomic accumulation. Positive candidates contribute to demand;
negative candidates contribute their magnitude to release.

**Parameters**

- `candidate` (`Any`) — Bounded, already gated transfer proposal [kg].
- `population` (`Any`) — Particle counts with shape ``(n_boxes, n_particles)``.
- `volume` (`Any`) — Represented volume per box [m³], shape ``(n_boxes,)``.
- `demand` (`Any`) — Output positive transfer demand ``(n_boxes, n_species)`` [kg/m^3].
- `release` (`Any`) — Output evaporation release ``(n_boxes, n_species)`` [kg/m^3].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1334-L1370)

## particula.gpu.kernels.condensation._scale_inventory_uptake_kernel

*function*

```python
def _scale_inventory_uptake_kernel(gas_concentration: Any, demand: Any, release: Any, scale: Any) -> None
```

Compute each box-species uptake fraction from available inventory.

Available inventory is gas concentration plus the bounded evaporation
release. The output is one when demand is covered (including zero demand)
and otherwise the available-to-demand ratio clamped to ``[0, 1]``.

**Parameters**

- `gas_concentration` (`Any`) — Gas concentrations ``(n_boxes, n_species)`` [kg/m^3], read without mutation.
- `demand` (`Any`) — Positive transfer demand ``(n_boxes, n_species)`` [kg/m^3].
- `release` (`Any`) — Evaporation release ``(n_boxes, n_species)`` [kg/m^3].
- `scale` (`Any`) — Output positive-transfer fractions ``(n_boxes, n_species)``.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1373-L1406)

## particula.gpu.kernels.condensation._validate_binary_activity_table

*function*

```python
def _validate_binary_activity_table(table, n_species, water_index, device, caller_name)
```

Check both columns before any state update or device launch.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L359-L381)

## particula.gpu.kernels.condensation._validate_device_arrays

*function*

```python
def _validate_device_arrays(particles: Any, gas: Any, device: Any) -> None
```

Validate particle and gas arrays share the same Warp device.

**Parameters**

- `particles` (`Any`) — Particle data with GPU-backed arrays.
- `gas` (`Any`) — Gas data with GPU-backed arrays.
- `device` (`Any`) — Expected Warp device.

**Raises**

- `ValueError` — If any particle or gas array is on a different device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L2085-L2103)

## particula.gpu.kernels.condensation._validate_device_match

*function*

```python
def _validate_device_match(name: str, array: Any, expected_device: Any) -> None
```

Validate that a Warp array is on the expected device.

**Parameters**

- `name` (`str`) — Array label for error messages.
- `array` (`Any`) — Warp array to validate.
- `expected_device` (`Any`) — Expected Warp device.

**Raises**

- `ValueError` — If the array is not on the expected device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L2069-L2082)

## particula.gpu.kernels.condensation._validate_energy_transfer_buffer

*function*

```python
def _validate_energy_transfer_buffer(energy_transfer: Any, expected_shape: tuple[int, int], expected_device: Any) -> None
```

Validate metadata for caller-owned write-only energy output storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1572-L1592)

## particula.gpu.kernels.condensation._validate_energy_transfer_ownership

*function*

```python
def _validate_energy_transfer_ownership(energy_transfer: Any, mutable_arrays: tuple[Any, ...]) -> None
```

Reject energy output storage overlapping condensation state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1648-L1667)

## particula.gpu.kernels.condensation._validate_finite_gas_delta

*function*

```python
def _validate_finite_gas_delta(gas_delta: Any, device: Any) -> None
```

Reject non-finite finalized-transfer reductions before gas mutation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1834-L1848)

## particula.gpu.kernels.condensation._validate_float64_species_array

*function*

```python
def _validate_float64_species_array(name: str, array: Any, n_species: int, expected_device: Any, *, nonnegative: bool = False, positive: bool = False, maximum: float | None = None) -> None
```

Validate metadata for a caller-owned float64 per-species Warp array.

Numeric-domain validation runs before the step can clear or mutate any
caller-owned output. CUDA values are checked by a device-side preflight
kernel; only its one-element validation result is read back.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1466-L1517)

## particula.gpu.kernels.condensation._validate_gas_arrays

*function*

```python
def _validate_gas_arrays(gas: Any, n_boxes: int, n_species: int) -> None
```

Validate gas array shapes and lengths.

**Parameters**

- `gas` (`Any`) — Gas data containing molar mass, concentration, and vapor pressure.
- `n_boxes` (`int`) — Expected number of spatial boxes.
- `n_species` (`int`) — Expected number of gas species.

**Raises**

- `ValueError` — If gas array shapes do not match expectations.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1986-L2012)

## particula.gpu.kernels.condensation._validate_gas_delta_values_kernel

*function*

```python
def _validate_gas_delta_values_kernel(gas_delta: Any, invalid: Any) -> None
```

Record a non-finite finalized-transfer gas reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1726-L1732)

## particula.gpu.kernels.condensation._validate_int32_selector

*function*

```python
def _validate_int32_selector(name: str, value: Any, allowed: tuple[int, ...]) -> int
```

Validate a non-boolean integer selector before Warp int32 conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L341-L356)

## particula.gpu.kernels.condensation._validate_mass_transfer_buffer

*function*

```python
def _validate_mass_transfer_buffer(mass_transfer: Any, expected_shape: tuple[int, int, int], expected_device: str) -> None
```

Validate mass transfer buffer shape and device.

**Parameters**

- `mass_transfer` (`Any`) — Mass transfer array allocated on the GPU.
- `expected_shape` (`tuple[int, int, int]`) — Expected ``(n_boxes, n_particles, n_species)`` shape.
- `expected_device` (`str`) — Expected Warp device name.

**Raises**

- `ValueError` — If the shape or device does not match expectations.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1541-L1569)

## particula.gpu.kernels.condensation._validate_mass_transfer_ownership

*function*

```python
def _validate_mass_transfer_ownership(mass_transfer: Any, state_arrays: tuple[Any, ...]) -> None
```

Reject a total-transfer output that aliases condensation state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1670-L1691)

## particula.gpu.kernels.condensation._validate_native_ownership

*function*

```python
def _validate_native_ownership(particles: Any, gas: Any, binding: CondensationSpeciesBinding, thermodynamics: Any, activity_surface: Any, surface_tension: Any, mass_accommodation: Any, diffusion: Any, latent_heat: Any, heat_transition_factor: Any, thermal_work: Any, mass_transfer: Any, energy_transfer: Any, scratch: Any, temperature: Any, pressure: Any, environment: Any) -> None
```

Reject overlaps involving any native writer before normalization.

Primary arrays, outputs and supplied scratch must not overwrite any peer
or configuration array. Read-only configuration may share storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L2248-L2339)

## particula.gpu.kernels.condensation._validate_no_overlap

*function*

```python
def _validate_no_overlap(read_only_arrays: tuple[Any | None, ...], writable_arrays: tuple[Any | None, ...]) -> None
```

Reject thermal sidecars that alias writable scratch property storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1626-L1645)

## particula.gpu.kernels.condensation._validate_p2_commit_values

*function*

```python
def _validate_p2_commit_values(particles: Any, finalized: Any, total_mass_transfer: Any, gas: Any, gas_delta: Any, device: Any) -> None
```

Validate the proposed particle, transfer and gas updates.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1851-L1893)

## particula.gpu.kernels.condensation._validate_p2_commit_values_kernel

*function*

```python
def _validate_p2_commit_values_kernel(masses: Any, finalized: Any, total_mass_transfer: Any, gas_concentration: Any, gas_delta: Any, invalid: Any) -> None
```

Flag invalid mass, transfer or gas values before committing them.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1735-L1768)

## particula.gpu.kernels.condensation._validate_p2_primary_state

*function*

```python
def _validate_p2_primary_state(particles: Any, gas: Any, dimensions: tuple[int, int, int], device: Any) -> None
```

Require finite, nonnegative particle and gas inventories.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1771-L1812)

## particula.gpu.kernels.condensation._validate_p2_primary_values_kernel

*function*

```python
def _validate_p2_primary_values_kernel(masses: Any, concentration: Any, gas_concentration: Any, invalid: Any) -> None
```

Flag invalid particle masses, counts or gas concentrations.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1694-L1713)

## particula.gpu.kernels.condensation._validate_p2_proposal_finiteness

*function*

```python
def _validate_p2_proposal_finiteness(proposal: Any, dimensions: tuple[int, int, int], device: Any) -> None
```

Reject nonfinite gated proposals before applying inventory limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1815-L1831)

## particula.gpu.kernels.condensation._validate_p2_proposal_values_kernel

*function*

```python
def _validate_p2_proposal_values_kernel(proposal: Any, invalid: Any) -> None
```

Flag nonfinite values in the gated transfer proposal.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1716-L1723)

## particula.gpu.kernels.condensation._validate_p2_sidecar_ownership

*function*

```python
def _validate_p2_sidecar_ownership(demand: Any | None, release: Any | None, scale: Any | None, protected_arrays: tuple[tuple[str, Any | None], ...]) -> None
```

Reject reduction buffers that overlap each other or protected arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1896-L1921)

## particula.gpu.kernels.condensation._validate_particle_arrays

*function*

```python
def _validate_particle_arrays(particles: Any, n_boxes: int, n_particles: int, n_species: int) -> None
```

Validate particle array shapes and lengths.

**Parameters**

- `particles` (`Any`) — Particle data containing density and concentration arrays.
- `n_boxes` (`int`) — Expected number of spatial boxes.
- `n_particles` (`int`) — Expected number of particles per box.
- `n_species` (`int`) — Expected number of particle species.

**Raises**

- `ValueError` — If particle array shapes do not match expectations.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1961-L1983)

## particula.gpu.kernels.condensation._validate_partitioning_metadata

*function*

```python
def _validate_partitioning_metadata(partitioning: Any, n_boxes: int, n_species: int, device: Any, caller_name: str) -> None
```

Validate an active-device per-box partitioning mask's metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L2027-L2043)

## particula.gpu.kernels.condensation._validate_partitioning_values

*function*

```python
def _validate_partitioning_values(partitioning: Any, n_boxes: int, n_species: int, device: Any) -> None
```

Validate the binary values after all caller sidecars validate.

The one-element status buffer is private disposable preflight state. Its
readback is necessary to make arbitrary device-resident non-binary values
observable before any caller-owned state is changed.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L2046-L2066)

## particula.gpu.kernels.condensation._validate_partitioning_values_kernel

*function*

```python
def _validate_partitioning_values_kernel(partitioning: Any, invalid: Any) -> None
```

Record non-binary entries in a per-box partitioning mask.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L2015-L2024)

## particula.gpu.kernels.condensation._validate_scratch_ownership

*function*

```python
def _validate_scratch_ownership(scratch_buffers: CondensationScratchBuffers, protected_arrays: tuple[tuple[str, Any | None], ...]) -> None
```

Reject all supplied scratch buffers overlapping peers or public state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1924-L1958)

## particula.gpu.kernels.condensation._validate_species_array

*function*

```python
def _validate_species_array(name: str, array: Any, n_species: int, expected_device: Any) -> None
```

Validate per-species array length and device.

**Parameters**

- `name` (`str`) — Array name for error messages.
- `array` (`Any`) — Array-like object with ``shape`` attribute.
- `n_species` (`int`) — Expected length.
- `expected_device` (`Any`) — Expected Warp device.

**Raises**

- `ValueError` — If the array length or device mismatches expectations.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1437-L1463)

## particula.gpu.kernels.condensation._validate_species_values_kernel

*function*

```python
def _validate_species_values_kernel(values: Any, require_nonnegative: wp.int32, require_positive: wp.int32, maximum: wp.float64, invalid: Any) -> None
```

Record whether a species sidecar has an invalid numeric value.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1520-L1538)

## particula.gpu.kernels.condensation._vapor_path_factor_wp

*function*

```python
def _vapor_path_factor_wp(molar_mass: wp.float64, rt: wp.float64) -> wp.float64
```

Return 3 / mean thermal speed [s/m] for Kn = 3 D / (c̄ r).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L512-L515)

## particula.gpu.kernels.condensation._warp_array_memory_range

*function*

```python
def _warp_array_memory_range(array: Any) -> tuple[int, int]
```

Return a contiguous Warp array's byte range.

Ownership checks reject strided views because a single address range cannot
distinguish their gaps from overlapping storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1595-L1623)

## particula.gpu.kernels.condensation.apply_mass_transfer_kernel

*function*

```python
def apply_mass_transfer_kernel(masses: Any, mass_transfer: Any) -> None
```

Run the shared device operation through the direct kernel API.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1189-L1199)

## particula.gpu.kernels.condensation.apply_mass_transfer_kernel_body

*function*

```python
def apply_mass_transfer_kernel_body(masses: Any, mass_transfer: Any, box_idx: wp.int32, particle_idx: wp.int32) -> None
```

Apply condensation mass transfer and clamp masses to non-negative.

**Parameters**

- `masses` (`Any`) — Particle masses array ``(n_boxes, n_particles, n_species)``.
- `mass_transfer` (`Any`) — Mass transfer array matching ``masses`` shape.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1163-L1186)

## particula.gpu.kernels.condensation.apply_mass_transfer_kernel_guarded

*function*

```python
def apply_mass_transfer_kernel_guarded(masses: Any, mass_transfer: Any, failure: wp.array(dtype=wp.int32)) -> None
```

Skip this resident writer after a latched simulation failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L1202-L1215)

## particula.gpu.kernels.condensation.binary_activity_wp

*function*

```python
def binary_activity_wp(table: Any, organic_fraction: wp.float64, material: int)
```

Interpolate one material on the uniform binary mole-fraction grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L518-L529)

## particula.gpu.kernels.condensation.condensation_mass_transfer_kernel

*function*

```python
def condensation_mass_transfer_kernel(masses: Any, concentration: Any, density: Any, gas_concentration: Any, vapor_pressure: Any, molar_mass: Any, surface_tension: Any, kappas: Any, molar_mass_reference: Any, effective_surface_tension: Any, activity_enabled: wp.int32, activity_mode: wp.int32, surface_tension_mode: wp.int32, water_species_index: wp.int32, mass_accommodation: Any, diffusion_coefficient_vapor: Any, latent_heat: Any, latent_heat_enabled: wp.int32, dynamic_viscosity: Any, mean_free_path: Any, gas_constant: Any, boltzmann_constant: Any, temperature: Any, time_step: Any, mass_transfer: Any) -> None
```

Compute a raw condensation mass-transfer proposal per particle species.

A single path cannot recover each vapor’s kinetic limit when their
diffusion paths differ. Use condensation_step_gpu for native per-vapor
paths.

Water activity is applied only when enabled and the current species equals
``water_species_index``. In configured weighted-tension mode, the supplied
per-particle tension is shared by all condensing species. For each species,
the activity- and Kelvin-adjusted surface vapor pressure is used both for
the gas-to-surface pressure difference and, when enabled, the latent-heat
correction. Omitted latent heat and exactly zero per-species entries use
the original isothermal rate path.

**Parameters**

- `masses` (`Any`) — Particle masses array ``(n_boxes, n_particles, n_species)``.
- `concentration` (`Any`) — Particle number concentration array.
- `density` (`Any`) — Per-species particle density array.
- `gas_concentration` (`Any`) — Gas concentrations array.
- `vapor_pressure` (`Any`) — Gas-phase vapor pressure array.
- `molar_mass` (`Any`) — Gas-phase molar mass array.
- `surface_tension` (`Any`) — Per-species surface tension array.
- `kappas` (`Any`) — Per-species kappa parameters or the flat BAT activity table.
- `molar_mass_reference` (`Any`) — Per-species activity reference molar masses.
- `effective_surface_tension` (`Any`) — Per-particle weighted tension buffer.
- `activity_enabled` (`wp.int32`) — Flag enabling configured water activity.
- `activity_mode` (`wp.int32`) — Selector for ideal, kappa or binary BAT activity.
- `surface_tension_mode` (`wp.int32`) — Selector for static or weighted tension.
- `water_species_index` (`wp.int32`) — Index of the sole activity-adjusted species.
- `mass_accommodation` (`Any`) — Per-species mass accommodation coefficients.
- `diffusion_coefficient_vapor` (`Any`) — Per-species vapor diffusion coefficients.
- `latent_heat` (`Any`) — Per-species latent heat [J/kg], unread when disabled.
- `latent_heat_enabled` (`wp.int32`) — Flag selecting latent-heat rate correction.
- `dynamic_viscosity` (`Any`) — Per-box gas dynamic viscosity [Pa·s].
- `mean_free_path` (`Any`) — Explicit path [m] shared by all vapors in each box.
- `gas_constant` (`Any`) — Universal gas constant [J/(mol·K)].
- `boltzmann_constant` (`Any`) — Boltzmann constant [J/K].
- `temperature` (`Any`) — Per-box gas temperature [K].
- `time_step` (`Any`) — Condensation substep duration [s].
- `mass_transfer` (`Any`) — Output raw mass-transfer proposal array.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L891-L995)

## particula.gpu.kernels.condensation.condensation_step_gpu

*function*

```python
def condensation_step_gpu(particles: Any, gas: Any, temperature: float | Any | None, pressure: float | Any | None, time_step: float, surface_tension: Any | None = None, mass_accommodation: Any | None = None, diffusion_coefficient_vapor: Any | None = None, mass_transfer: Any | None = None, *, environment: Any | None = None, thermodynamics: ThermodynamicsConfig | Any | None = None, activity_surface: CondensationActivitySurfaceConfig | Any | None = None, scratch_buffers: CondensationScratchBuffers | Any | None = None, latent_heat: Any | None = None, heat_transition_factor: Any | None = None, energy_transfer: Any | None = None, thermal_work: Any | None = None, species_binding: CondensationSpeciesBinding | None = None, reduction: str = 'auto', algorithm_mode: str = 'optimized') -> tuple[Any, Any]
```

Validate a direct call, then enqueue its prepared device sequence.

Each of four equal substeps updates particles and gas together, so later
proposals use the remaining vapor. Preparation validates caller-owned
buffers before mutation. With independent heat factors, the direct call
reads a device status after execution. A nonpositive or nonfinite
resistance raises ValueError. There is no rollback on failure.
Use the state and diagnostic outputs only after successful completion.

**Parameters**

- `particles` (`Any`) — GPU-resident particle data container.
- `gas` (`Any`) — GPU-resident gas data container.
- `temperature` (`float | Any | None`) — Direct scalar or per-box Warp temperature [K], or ``None`` when ``environment`` supplies it.
- `pressure` (`float | Any | None`) — Direct scalar or per-box Warp pressure [Pa], or ``None`` when ``environment`` supplies it.
- `time_step` (`float`) — Total condensation duration [s].
- `surface_tension` (`Any | None`) (default: `None`) — Optional per-species surface tension [N/m].
- `mass_accommodation` (`Any | None`) (default: `None`) — Optional per-species accommodation coefficients.
- `diffusion_coefficient_vapor` (`Any | None`) (default: `None`) — Optional vapor diffusion coefficients [m²/s].
- `mass_transfer` (`Any | None`) (default: `None`) — Optional caller-owned total-transfer output buffer.
- `environment` (`Any | None`) (default: `None`) — Optional device-resident environment container.
- `thermodynamics` (`ThermodynamicsConfig | Any | None`) (default: `None`) — Required thermodynamic vapor-pressure configuration.
- `activity_surface` (`CondensationActivitySurfaceConfig | Any | None`) (default: `None`) — Optional activity and surface-tension sidecar.
- `scratch_buffers` (`CondensationScratchBuffers | Any | None`) (default: `None`) — Optional reusable condensation scratch sidecar.
- `latent_heat` (`Any | None`) (default: `None`) — Optional per-species latent heat [J/kg].
- `heat_transition_factor` (`Any | None`) (default: `None`) — Optional device wp.float64 vector of length n_gas in gas order. Fixed heat conductance factors in (0, 1], with 1 for continuum heat transfer. Omission shares the local vapor transition factor at every substep.
- `energy_transfer` (`Any | None`) (default: `None`) — Optional caller-owned energy output [J].
- `thermal_work` (`Any | None`) (default: `None`) — Optional validated but unused full-gas thermal sidecar.
- `species_binding` (`CondensationSpeciesBinding | None`) (default: `None`) — Required explicit binding for discrete/resolved state; prepare with ``prepare_condensation_species_map`` from ``particula.gpu.species_mapping``. Material surface/activity arrays use particle order. Thermodynamics, accommodation, diffusion, heat and energy use full gas order. Transfer outputs remain particle ordered in kg per particle. Energy is extensive J per gas lane.
- `reduction` (`str`) (default: `'auto'`) — Sum particle slots in serial order (``"serial"``) or in groups (``"chunked"``). The default ``"auto"`` selects by workload.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Default ``"optimized"`` uses FP64 and fuses supported operations. ``"reference"`` uses separate stages. The optional ``"mixed_precision"`` mode uses FP32 for geometry and transport while retaining FP64 activity and inventory accounting. Hybrid flux guards require FP64.

**Returns**

- (`Any`) — A tuple ``(particles, total_mass_transfer)``. The particle container is
- (`Any`) — returned by identity, and supplied total-transfer storage is also
- (`tuple[Any, Any]`) — returned by identity.

**Raises**

- `ValueError` — If preflight rejects the containers, inputs, sidecars, or
output ownership, or if a post-launch runtime validation fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L3484-L3587)

## particula.gpu.kernels.condensation.validate_condensation_activity_surface_config

*function*

```python
def validate_condensation_activity_surface_config(activity_surface: CondensationActivitySurfaceConfig | Any, n_species: int, device: Any, gas_molar_mass: Any, caller_name: str, *, species_binding: CondensationSpeciesBinding | None = None) -> CondensationActivitySurfaceConfig
```

Validate and return the identical activity/surface sidecar.

**Parameters**

- `activity_surface` (`CondensationActivitySurfaceConfig | Any`) — Candidate frozen sidecar to validate.
- `n_species` (`int`) — Number of particle material species.
- `device` (`Any`) — Active Warp device for all sidecar arrays.
- `gas_molar_mass` (`Any`) — Ordered caller-owned gas molar-mass array.
- `caller_name` (`str`) — Entry-point name used in validation errors.
- `species_binding` (`CondensationSpeciesBinding | None`) (default: `None`) — Native full-gas mapping; declared pairs, including skipped pairs, must match their material reference molar masses.

**Returns**

- (`CondensationActivitySurfaceConfig`) — The original validated ``CondensationActivitySurfaceConfig`` object.

**Raises**

- `ValueError` — If the sidecar identity, selectors, arrays, domains, or
ordered molar-mass reference violates the contract.

> **Notes**
>
> This read-only preflight runs before allocation and launch. A malformed
> sidecar therefore leaves particle, gas, environment, and supplied
> output buffers unchanged; it never falls back to legacy physics.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L384-L509)

## particula.gpu.kernels.condensation.validate_condensation_scratch_buffers

*function*

```python
def validate_condensation_scratch_buffers(candidate: CondensationScratchBuffers | Any, dimensions: tuple[int, int, int], device: Any, caller_name: str, gas_species_count: int | None = None) -> CondensationScratchBuffers
```

Validate scratch metadata without allocation, reads, or mutation.

This atomic metadata-only gate requires the exact
``CondensationScratchBuffers`` type and validates every supplied field's
stable shape, ``wp.float64`` dtype, and active device. It neither reads nor
writes supplied arrays, allocates fallback buffers, launches Warp work, or
synchronizes.

**Parameters**

- `candidate` (`CondensationScratchBuffers | Any`) — Scratch-buffer sidecar to validate.
- `dimensions` (`tuple[int, int, int]`) — Expected ``(n_boxes, n_particles, n_species)`` dimensions.
- `device` (`Any`) — Active Warp device required for supplied fields.
- `caller_name` (`str`) — Entry-point name included in validation errors.
- `gas_species_count` (`int | None`) (default: `None`) — Full gas width for reduction buffers. Omitting it validates an explicitly equal-width scratch layout.

**Returns**

- (`CondensationScratchBuffers`) — The original validated ``CondensationScratchBuffers`` object.

**Raises**

- `ValueError` — If ``candidate`` is not the exact sidecar type or a
supplied field has incompatible shape, dtype, or device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/condensation.py#L281-L338)
