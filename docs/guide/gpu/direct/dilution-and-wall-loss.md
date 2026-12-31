# Dilution And Wall Loss

### Direct GPU dilution

Import the direct dilution operation from the low-level kernel namespace:

```python
from particula.gpu.kernels import dilution_step_gpu
```

This is distinct from the CPU↔Warp transfer helpers in `particula.gpu`.
Callers own conversion, device placement, synchronization and checkpoint
transfer, and the `WarpParticleData` and `WarpGasData` instances. The kernel
does not provide hidden transfer or CPU fallback.

`dilution_step_gpu` is a fixed-shape, caller-owned in-place operation. It
returns the same particle and gas objects and scales particle `population`
and gas `concentration`. When a resolved count falls from positive to zero,
it also clears that slot's individual masses and charge. Keep those arrays
independent of other storage. Surviving particles and fixed-grid pivots
retain their individual properties. The step applies `alpha = Q / V` in `s^-1` and
`c_new = c * exp(-alpha * time_step)`. The coefficient is either a finite,
nonnegative scalar or a caller-owned, same-device `wp.float64` Warp array with
shape `(n_boxes,)`.

Entry preflight is ordered and read-only. Rejected calls are atomic before
kernel launch. A zero scalar coefficient or zero time step completes full
preflight and is a write-free, no-update-kernel no-op; preflight validation
scans may still allocate or launch. The contract does not promise rollback
after a launched-kernel failure.

The [complete direct-process example](../../../studies/tutorials/working-with-gpu/direct-kernels/gpu_complete_process_sequence.py) shows how to combine dilution with other steps on the same device. The CPU dilution implementation provides a finite-step reference. Independent NumPy comparisons of particle and
gas concentrations run on Warp CPU with float64 `rtol=1e-12, atol=0`; CUDA is
optional and skips cleanly when unavailable. This tolerance-based evidence is
not bitwise parity.

### Direct GPU wall loss

The bounded direct wall-loss path is particle-resolved. It supports neutral,
charged and coupled execution. Import the step and its concrete-module-only configuration
separately. This example makes a one-box population with two resolved slots
and transfers it to Warp's CPU device. Use the same device for the population
and the random-number state.

```python
import warp as wp
from particula.gpu import to_warp_particle_data
from particula.particles import create_resolved_particle_data
from particula.gpu.kernels import wall_loss_step_gpu
from particula.gpu.kernels.wall_loss import NeutralWallLossConfig

particle_data = create_resolved_particle_data(
    masses=[1e-18, 8e-18], density=1000.0, population=[1.0, 1.0], volume=1e-8,
)
particles = to_warp_particle_data(particle_data, device="cpu")
rng_states = wp.zeros(1, dtype=wp.uint32, device="cpu")
config = NeutralWallLossConfig(
    geometry="spherical",
    wall_eddy_diffusivity=1.0e-4,  # s^-1
    chamber_radius=0.5,  # m
)
wall_loss_step_gpu(
    particles,
    temperature=298.15,  # K
    pressure=101325.0,  # Pa
    time_step=1.0,  # s
    config=config,
    rng_states=rng_states,
    initialize_rng=True,
)
```

Later calls reuse `rng_states` and omit
`initialize_rng=True`. Direct `temperature` and `pressure` each accept a scalar
or same-device `(n_boxes,)` Warp array. Alternatively, pass
`environment=...` and set both `temperature=None` and `pressure=None`; direct
values and `environment=` are mutually exclusive.

The near-wall eddy diffusion parameter is in s⁻¹, chamber dimensions are in m, temperature is in K,
pressure is in Pa, and time is in s. Spherical configurations require a
positive radius and no dimensions; rectangular configurations require no radius
and exactly three positive dimensions. The neutral coefficients use the
Crump--Seinfeld spherical and rectangular chamber relations, including turbulent
deposition and gravitational settling:

- Crump, J. G., & Seinfeld, J. H. (1981), *Journal of Aerosol Science*, 12(5).
  https://doi.org/10.1016/0021-8502(81)90036-7
- Crump, J. G., Flagan, R. C., & Seinfeld, J. H. (1982), *Aerosol Science and
   Technology*, 2(3), 303--309.
   https://doi.org/10.1080/02786828308958636

Use `mode="coupled"` for slip-corrected drift in a uniform horizontal field
in any of the three geometries. This model couples drift and diffusion in
perfectly absorbing wall films and excludes image forces and wall potential.
The field is a signed scalar in V/m. Set `field_axis` to
`"x"` or `"y"` and leave `wall_potential` at zero. Particle charges are
signed numbers of elementary charges. The kernel applies the
[absorbing film law](../../processes/wall-loss.md#electric-drift-through-a-vertical-wall-pair)
on each surface. Only the original `"charged"` option uses a device
field vector in rectangular chambers.

For a CUDA example, place charged resolved particles and their random
stream on the same device. Set the cylinder radius and height in metres.
Reuse the stream without resetting it for subsequent calls.

```python
import warp as wp
from particula.gpu import to_warp_particle_data
from particula.gpu.kernels import wall_loss_step_gpu
from particula.gpu.kernels.wall_loss import NeutralWallLossConfig
from particula.particles import create_resolved_particle_data

device = "cuda:0"
seed = create_resolved_particle_data(
    masses=[1e-18, 8e-18], density=1000.0, population=[1.0, 1.0],
    charge=[-1.0, 1.0], volume=1e-8,
)
slots = to_warp_particle_data(seed, device=device)
stream = wp.zeros(1, dtype=wp.uint32, device=device)
films = NeutralWallLossConfig(
    geometry="cylindrical", chamber_radius=0.4, chamber_height=1.2,
    wall_eddy_diffusivity=0.05, mode="coupled",
    field_axis="y", wall_electric_field=-3000.0,
)
wall_loss_step_gpu(
    slots, 298.15, 101325.0, 60.0, config=films,
    rng_states=stream, rng_seed=17, initialize_rng=True,
)
wp.synchronize_device(device)
```

The default `NeutralWallLossConfig` mode is `"neutral"`. The original
`"charged"` mode validates a finite,
signed scalar `wall_potential` in V. For spherical geometry,
`wall_electric_field` is a finite, signed scalar in V/m. For rectangular
geometry, it is a caller-owned, same-device `wp.float64` Warp array of shape
`(3,)`, with finite signed components in V/m. The boundary does not replace or
mutate that rectangular field array.

Like the [original CPU strategy](../../processes/wall-loss.md#charged-wall-loss-support),
`mode="charged"` adds signed no-slip Stokes drift to the image-enhanced
neutral coefficient. At fixed temperature the drift is independent of
pressure. Omitting the Cunningham factor underestimates drift speed for a
100 nm diameter particle in air at 298.15 K by a factor of 2.90 at 101325 Pa
and 22.6 at 10132.5 Pa. These factors apply only to drift speed. Diffusion
and settling can still change the total loss with pressure.

Image-charge enhancement is active even when `wall_potential` is zero.
The [image multiplier](../../processes/wall-loss.md#check-the-image-multiplier-before-using-a-loss-rate)
can give unrealistic losses for small or highly charged particles. Warp
uses the same expression without the CPU thermal flux warning. Check the
range of sizes and charges reached during the run.
Zero-charge slots retain the exact neutral coefficient and RNG path even
when the charged configuration supplies nonzero potential or electric field.

After read-only preflight, eligible finite positive-rate fixed slots survive with
`exp(-k * time_step)`. A selected slot has every mass lane, concentration, and
charge cleared. Density, volume, dtype, device, capacity, and unselected
storage are preserved; inactive or unusable slots are neither sampled nor
reactivated. The asynchronous call mutates caller-owned state in place. Callers
own CPU↔Warp transfer, device placement, synchronization, and any checkpoint.
There is no hidden CPU checkpoint transfer or fallback. Rejected pre-launch
calls do not mutate caller-owned state, while rollback is not promised after a
mutation kernel launches. Zero time completes preflight but is write-free.

Omitted RNG state is private to each successful nonzero call. Supplied
same-device `(n_boxes,)` `wp.uint32` state mutates in place;
`initialize_rng=True` is the only reset, so repeating `rng_seed` alone does not
reset persistent state. Consumption is sequential per box over eligible finite
positive-rate slots; positive infinite-rate removal is deterministic and
consumes no draw. Exact CPU/Warp or per-seed RNG replay is not promised.

| Scope | Status |
| --- | --- |
| Neutral and charged particle-resolved spherical/rectangular direct execution | Supported |
| Neutral cylindrical and coupled spherical, cylindrical and rectangular walls | Supported |
| Charged nonzero-charge image/electric-field composition; zero-charge neutral fallback | Supported |
| Charged configuration and rectangular field ownership semantics | Supported |
| Geometry-specific deterministic coefficient tolerances and validation eight-stratum exact-binomial survival evidence (4,096 observations per stratum; inclusive bounds with per-stratum alpha 1.25e-7) | Supported bounded evidence |
| CUDA validation | Optional additive evidence; guarded skips are expected when unavailable |
| Prepared runnable integration | Available separately through [prepared simulations](../prepared.md); direct callers still own their resources. |
| Dynamic slots, compaction/activation, graph capture, differentiability, performance guarantees, or exact RNG replay | Deferred |

Warp CPU is the baseline when Warp is installed; CUDA is optional and skips
cleanly when unavailable. The evidence is not CPU-strategy parity or per-seed
trajectory replay.

These direct wall-loss checks do not by themselves establish orchestration,
capture, autodiff or performance evidence. Native resident integration has its
own [walkthrough](https://github.com/uncscode/particula/blob/main/docs/studies/tutorials/working-with-gpu/resident/gpu_resident_multi_timestep.py), and direct GPU
nucleation has its own [source contract](../../processes/nucleation.md#direct-warp-low-level-step).
The native `Nucleation` runnable supports batched CPU execution and bounded
[prepared CUDA execution](../prepared.md), separate from direct calls.

