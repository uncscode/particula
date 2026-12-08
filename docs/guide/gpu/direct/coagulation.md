# Coagulation

### GPU direct-kernel foundations and limitations

This direct-kernel-only path is separate from CPU strategies, builders,
factories, and `Runnable` APIs. Import its direct step and immutable host
configuration with:

```python
from particula.gpu.kernels import coagulation_step_gpu
from particula.gpu.kernels.coagulation import CoagulationMechanismConfig
```

Transfer a particle-resolved population to Warp before stepping it. Each
active slot in a box must represent the same number of physical particles.
Choose the collision mechanisms by name. Brownian motion, charged Brownian
motion, differential settling and turbulent shear support all 15 nonempty
combinations, including each three-mechanism combination. For example,
select `("brownian", "sedimentation_sp2016", "turbulent_shear_st1956")` to
include thermal motion, differential fall speeds and turbulent shear in one
sampling pass. The charged model already includes a Brownian encounter rate,
so combining it with ordinary Brownian adds both rates.

For dielectric and dispersion forces, `van_der_waals` supplies its own Brownian
encounter model. Use it alone or with settling, shear or both. The
[configuration walkthrough](coagulation-configuration.md) shows how to build
the particle state and check whether a proposed timestep fits the work budget.

Every turbulent mask requires keyword-only positive finite
`turbulent_dissipation` and `fluid_density`: either scalars or same-device
`wp.float64` arrays with shape `(n_boxes,)`. Non-turbulent masks ignore these
inputs. Particle data, including same-device fp64 `charge`, supplied collision
pair/count outputs, and persistent RNG state are caller-owned Warp resources.
Accepted collisions mutate particle mass, concentration, and charge in place;
supplied outputs retain identity, persistent RNG advances in place and resets
only with `initialize_rng=True`, and omitted outputs/state are call-local. The
exact return tuple is `(particles, collision_pairs, n_collisions)`; RNG state is
not returned.

For native `ParticleData` transferred to Warp, every supported mechanism
requires **equal positive active counts within each box**.
Counts may be fractional and may differ between boxes; zero-count slots are
inactive. Every native schedule includes the common count: its trial budget
scales as `K_majorant * pair_count * count * dt / volume`. The original
per-particle species masses and raw counts remain in their original storage.
Accepted merges conserve count-weighted species mass and charge; donor fields
are cleared and recipient counts remain unchanged.

### Interpret a collision count

A reported collision counts one merged slot pair. For example, if each active
slot represents five physical particles, one accepted pair reduces the box's
represented population by five. The surviving slot still represents five
particles, each carrying the sum of the two original per-particle masses.
For a coagulation-only pass, multiply `n_collisions` for each box by its
common slot weight to check the decrease in represented number. Divide that
decrease by the physical box volume to express it as a number concentration.

Native admission rejects PMF/PDF populations, unequal active counts, malformed
fp64 primary storage, invalid physical state, and overlapping writable and
protected arrays. A supplied volume must match the physical volume on the
particle container. CPU-to-Warp and reverse transfers retain raw counts and
representation metadata. The former 256- and 16,384-slot
cutoffs have been removed. Admission now depends on available storage and the
trial demand of each box at the proposed timestep.

The private prepared call freezes the native scheduling mode and device
references. Enqueue uses current counts from the pinned device arrays and
performs no allocation, readback, synchronization, reset or host configuration
resolution. Callers keep arrays alive and state compatible between enqueues;
new bindings or semantics require preparation again. This is direct/prepared
science evidence. Native resident continuation is illustrated in the
[resident walkthrough](../../../studies/tutorials/working-with-gpu/resident/gpu_resident_multi_timestep.py); it requires
fresh exact-device containers and bindings after explicit restart.

The native regression suite checks represented mass and charge. The scalable
suite exercises all 15 additive combinations and prepares populations up to
32,768 slots. To run the Warp CPU checks for those combinations and sizes:

```bash
python -m pytest -q particula/gpu/kernels/tests/scalable_coagulation_test.py \
    -k 'cpu and (all_additive_masks or no_physical_population_cap)'
```

Malformed configuration and unsupported distributions fail before particle
access. Same-device preflight validates caller state, but a later runtime
failure has no rollback guarantee. Transfers are explicit: there is no automatic
transfer, CPU fallback, or high-level `Runnable` integration. Warp CPU is the
installed-Warp baseline. CUDA is optional/additive, never mandatory, and guarded
suites skip cleanly when it is unavailable. This path provides no performance,
broad CPU/GPU parity, graph-capture, broad autodiff, DNS/general-turbulence
support, unsupported-mechanism, or unsupported-distribution claim. See the
[canonical ownership contract](../../data-model/index.md)
and [evidence/command record](../../../studies/validation/coagulation/direct-coagulation/qualification.md).

Focused baseline commands:

```bash
pytest particula/gpu/kernels/tests/coagulation_validation_test.py -q -m "warp and gpu_parity" -Werror
pytest particula/gpu/kernels/tests/coagulation_stochastic_validation_test.py -q -m "warp and stochastic and not cuda" -Werror
```

**Optional/local CUDA evidence:**

```bash
pytest particula/gpu/kernels/tests/coagulation_stochastic_validation_test.py -q -m "warp and cuda" -Werror
```

This optional/local command is additive and skips cleanly when CUDA is
unavailable.

### Concrete selected-Brownian adapter

The concrete selected Brownian coagulation adapter is a separate selected route beside the
multi-mechanism direct-kernel contract above. It accepts an exact
`BrownianCoagulationConfig` marker only. The CPU reference route retains a
caller-owned `Aerosol` and exact `Coagulation` runnable. The resident-Warp
route retains caller-owned `WarpParticleData`. It supports Brownian
`particle_resolved` dispatch only. CPU and Warp stochastic trajectories have
no seed-by-seed parity claim.

Import the concrete-only marker, state carriers, and adapters from their
concrete module:

```python
from particula.execution.adapters.coagulation import (
    BrownianCoagulationConfig,
    CPUCoagulationExecutionAdapter,
    CPUCoagulationExecutionState,
    CPUCoagulationState,
    WarpBrownianCoagulationExecutionAdapter,
    WarpBrownianCoagulationExecutionState,
    WarpBrownianCoagulationState,
)
```

Neither `particula.execution` nor the top-level `particula` package exports
these concrete names. The exact marker fails closed before selected dispatch
for charged, sedimentation, turbulent shear, combined, or unknown mechanisms,
non-`particle_resolved` requests, and marker subclasses. These are
selection-owned capability errors; native direct-kernel physical, device, and
schema errors retain their native behavior.

The Warp state accepts exactly one thermo form: provide both `temperature` and
`pressure` with `environment=None`, or provide `temperature=None` and
`pressure=None` with a `WarpEnvironmentData`. Optional `volume` is valid in
either form. Mixing an environment with either direct thermo input fails
adapter-owned form validation.

The caller retains the aerosol or resident particles, environment or direct
thermo/volume values, optional collision outputs, and required persistent
`(n_boxes,)` `wp.uint32` RNG sidecar by identity. Supplied diagnostic outputs
have an adapter identity guarantee; omitted direct-kernel diagnostics remain
native call-local convenience results. Diagnostics do not imply a host
readback. Seed the sidecar on the first selected Warp dispatch with
`initialize_rng=True`; ordinary later dispatches reuse that identical sidecar
with `initialize_rng=False`. Only `initialize_rng=True` resets it, even when
`rng_seed` repeats.

Callers control conversion, restoration, device placement, and
`wp.synchronize()` before observing or resolving device state. The adapter
does not upload, restore, synchronize, select a fallback, reseed per step,
retry, create a session or scheduler, or roll back state after launch. For a multistep run with checkpoints, see the
[resident checkpoint guide](../resident/checkpoints.md).

For a runnable selected-Brownian introduction, see the
[GPU coagulation example](../../../studies/validation/coagulation/direct-coagulation/gpu_coagulation_direct.py). It
keeps explicit conversion, synchronization, restoration, and caller-owned
collision/RNG sidecars; it is not a CPU fallback or a high-level `Runnable`
workflow. The direct-kernel evidence/command record above remains the complete
approved-mask evidence boundary.

