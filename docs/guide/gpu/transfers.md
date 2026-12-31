# Transfers

## Explicit CPU↔GPU transfer helpers

Particula uses explicit helper calls for CPU↔GPU container movement. Kernels
and runnables do not perform hidden container transfers. Read-only device
validation may synchronize and read back status to surface invalid values.

For a complete aerosol and supported runnables, [prepared simulations](prepared.md)
own these transfers through `prepare()` and `snapshot()`. The examples below
show direct transfers using a CUDA device. Use `device="cpu"` only when deliberately testing
the separate Warp CPU path.

Available public helpers:

- `to_warp_particle_data()`
- `from_warp_particle_data()`
- `to_warp_gas_data()`
- `from_warp_gas_data()`
- `to_warp_environment_data()`
- `from_warp_environment_data()`

Runtime import availability can be checked with `WARP_AVAILABLE`; it does not
establish that CUDA hardware is available.

For the direct-kernel example path, keep the import split explicit:

- Import direct step functions from `particula.gpu.kernels`.
- Import `WARP_AVAILABLE`, `to_warp_*`, and `from_warp_*` helpers from
  `particula.gpu`.
- Do not expect top-level `particula.gpu` to re-export
  `condensation_step_gpu` or `coagulation_step_gpu`.

### Particle transfer boundary

`WarpParticleData` is the explicit Warp mirror for `ParticleData`. Use the
helper boundary to move a tagged population and its represented air volume
together. The example below creates two resolved slots in a 10⁻⁶ m³ sample.
The first holds one particle with two materials. The second is available
for a later source. Select `device="cpu"` to run the same round trip with
Warp's CPU backend.

```python
import numpy as np
from particula.gpu import from_warp_particle_data, to_warp_particle_data
from particula.particles import create_resolved_particle_data

particle_data = create_resolved_particle_data(
    masses=[[1e-18, 2e-18], [0.0, 0.0]], density=[1000.0, 1200.0],
    population=[1.0, 0.0], volume=1e-6,
)
gpu_particle = to_warp_particle_data(particle_data, device="cuda:0")
restored_particle = from_warp_particle_data(gpu_particle)
np.testing.assert_array_equal(restored_particle.population, [[1.0, 0.0]])
np.testing.assert_allclose(restored_particle.number_density, [1e6])
np.testing.assert_array_equal(restored_particle.species_mass_inventory, [[1e-18, 2e-18]])
```

The restored number density is one million particles per cubic metre. Uploading that density as
the slot population would divide by the air volume a second time. To inspect
the remaining storage, [count the active and free slots](slots.md#cpu-slot-diagnostics).

Across this boundary, the shipped particle schema stays aligned:

| Field | CPU `ParticleData` | GPU `WarpParticleData` | Contract |
| --- | --- | --- | --- |
| `masses` | `(n_boxes, n_particles, n_species)` | `(n_boxes, n_particles, n_species)` | Authoritative per-particle, per-species masses round-trip without shape drift. |
| `population` | `(n_boxes, n_particles)` | `(n_boxes, n_particles)` | Represented counts per discrete bin or resolved slot, including fractional values. |
| `charge` | `(n_boxes, n_particles)` | `(n_boxes, n_particles)` | Preserves dimensionless elementary-charge counts without hidden conversion. |
| `density` | `(n_species,)` | `(n_species,)` | Shared species density remains shared; it does not gain a box axis. |
| `volume` | `(n_boxes,)` | `(n_boxes,)` | Per-box simulation volume stays particle-owned across the helper boundary. |

Transfer the per-box air volume with the population. A kernel that needs
number density divides counts by that box's volume. The density replacement
method is CPU-only. To import a measured sample, call
`set_slot_concentration_density` before uploading it. Continuous radius PDFs
require their CPU radius grid and quadrature. [Population migration](../migration/v0.4.0/index.md)

For direct GPU coagulation, `WarpParticleData.charge` is caller-owned,
device-resident particle state, not a sidecar or hidden transfer result. It
must be a same-device `wp.float64` array matching shape
`(n_boxes, n_particles)`. Charged-containing execution scans charge for finite
values before caller-output validation/allocation, RNG setup, or selector/apply
work. Brownian-only execution scans it only with `validate_charge_finite=True`.

When a collision is accepted, the recipient receives the donor charge and the
donor charge is cleared together with donor mass and concentration. Supported
evidence conserves charge independently in each box. This merge bookkeeping
skips a collision whose finite charge sum cannot be represented as finite
`float64`, leaving both particles unchanged rather than producing infinity.
Before recording a selected collision or removing its candidates from the
active set, selection also verifies that every merged species-mass component
and the merged charge remain finite and nonnegative where applicable. The
apply pass repeats those checks defensively; rejected entries are compacted
using only the populated collision count, so unused capacity in an oversized
caller buffer is never interpreted as a collision.

### Statistical particle transfers

Use `to_warp_statistical_particles` and `from_warp_statistical_particles`
for fitted populations. Activating a buffer slot changes the particles
used to compute the next [cloud allocation target](../data-model/construction.md#regroup-a-fitted-parcel-or-exchange-particles-between-parcels).
After download, `StatisticalParticleTransport.from_populations` resumes
each initialized box from its saved allocation. A fresh fit starts at
the current target on its first transport session.

### Environment transfer boundary

Run this example on its own to check the box and species axes before
adding a process. One box has a single temperature in kelvin and a
single pressure in pascals. Its two dimensionless saturation ratios
share a row, with one column per species. Keep the leading box axis
even for a single measurement.

```python
import numpy as np
from particula.gas import EnvironmentData
from particula.gpu import (
    from_warp_environment_data,
    to_warp_environment_data,
)

environment = EnvironmentData(
    temperature=np.array([298.15]),
    pressure=np.array([101325.0]),
    saturation_ratio=np.array([[0.5, 0.2]]),
)
gpu_environment = to_warp_environment_data(environment, device="cuda:0")
restored_environment = from_warp_environment_data(gpu_environment)
np.testing.assert_array_equal(restored_environment.temperature, [298.15])
np.testing.assert_array_equal(restored_environment.pressure, [101325.0])
np.testing.assert_array_equal(restored_environment.saturation_ratio, [[0.5, 0.2]])
```

The restored saturation ratios have shape `(1, 2)`. A column with shape
`(2, 1)` would describe two boxes and require two temperatures and two
pressures. Compare the [two-box Warp CPU example](../../contribute/architecture/warp/datastructures.md#environmentdata-round-trip-example)
before adding a second sample.

### Gas transfer boundary and intentional lossiness

`WarpGasData` is a numeric GPU mirror, not a complete semantic copy of
`GasData`.

| Field | CPU `GasData` | GPU `WarpGasData` | Restore contract |
| --- | --- | --- | --- |
| `name` | Ordered species names | Not stored | Restore requires caller-supplied ordered names, or placeholder names such as `species_0`. |
| `molar_mass` | `(n_species,)` | `(n_species,)` | Round-trips without shape drift. |
| `concentration` | Mass concentration in `kg/m^3`, `(n_boxes, n_species)` | Authoritative active-device `wp.float64` mass concentration in `kg/m^3`, `(n_boxes, n_species)` | Round-trips without shape drift. Direct condensation mutates the GPU field in place. |
| `partitioning` | `bool`, shape `(n_species,)` | Active-device binary `wp.int32`, shape `(n_boxes, n_species)` | CPU masks expand per box as `bool → int32`; kernels index `[box, species]`. CPU restore converts back to `bool` and requires every box to agree. |
| `vapor_pressure` | Not owned by `GasData` | `(n_boxes, n_species)` | GPU-only helper state. Pass it explicitly when needed; CPU restore always drops it. |

This makes GPU→CPU gas restore intentionally lossy unless the caller preserves
ordered names and any vapor-pressure sidecar state outside `WarpGasData`.
`concentration` remains the authoritative gas inventory while a direct kernel
is running. In contrast, `vapor_pressure` is derived GPU-only helper state and
is intentionally dropped by CPU restore; it is not an alternate concentration
field or a source of hidden CPU↔Warp synchronization.

### Verify gas species identity after a round trip

This standalone CUDA example gives the tracer and water different concentrations
so that interchanging their labels would change an observable. Keep their order
at upload and use that same sequence when labeling the downloaded columns.

```python
import numpy as np
from particula.gas import GasData
from particula.gpu import from_warp_gas_data, to_warp_gas_data

gas_data = GasData(
    name=["tracer", "water"],
    molar_mass=np.array([0.10, 0.018]),
    concentration=np.array([[2e-8, 3e-6]]),  # kg/m³, box by gas species
    partitioning=np.array([False, True]),
)
gas_names = list(gas_data.name)
gpu_gas = to_warp_gas_data(
    gas_data, device="cuda:0", vapor_pressure=np.array([[100.0, 2330.0]]),
)
restored_gas = from_warp_gas_data(gpu_gas, name=gas_names)
assert list(restored_gas.name) == ["tracer", "water"]
by_name = dict(zip(restored_gas.name, restored_gas.concentration[0], strict=True))
np.testing.assert_array_equal([by_name["tracer"], by_name["water"]], [2e-8, 3e-6])
```

The named concentrations match their respective inputs before any process step.
Repeat this check when changing the column order in an input file. A list with
the right length can still label the water concentration as tracer.
