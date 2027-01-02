---
title: Data model
---

# Data model

An aerosol holds one particle population, ordered gas species and
concentrations in `GasData`, and temperature, pressure and saturation ratios
in `EnvironmentData`. The slot and bin examples below use `ParticleData`.

- [Construct a single-box aerosol](construction.md#assemble-three-containers)
  from particle, gas and environment inputs. The example also shows how to
  give the same containers to an `AerosolBuilder`.
- [Inspect an existing aerosol](ownership.md#raw-fields-and-derived-quantities)
  to find each field's shape and units. For example, use
  `aerosol.particles.total_mass` for kg per particle or
  `aerosol.particles.species_mass_inventory` for kg per species in each box.

Particula uses NVIDIA Warp for its GPU kernels. The
[Data Containers example](../../studies/tutorials/building-an-aerosol/containers/data-containers.md)
constructs single-box containers and can optionally use Warp’s CPU backend
to transfer their data to Warp and back. Run it from the repository root:

```bash
python docs/studies/tutorials/building-an-aerosol/containers/data_containers.py
```

For the low-level direct-kernel path, use the canonical quick-start at
[`docs/studies/tutorials/working-with-gpu/direct-kernels/gpu_direct_kernels_quick_start.py`](https://github.com/uncscode/particula/blob/main/docs/studies/tutorials/working-with-gpu/direct-kernels/gpu_direct_kernels_quick_start.py).
That example keeps direct step imports explicit through `particula.gpu.kernels`
while top-level `particula.gpu` stays focused on `WARP_AVAILABLE` and the
`to_warp_*` / `from_warp_*` transfer helpers.

For particle counts, measured density and archived runs, see the
[0.3.6 to 0.4.0 upgrade guide](../migration/v0.4.0/index.md).
For the earlier move to native aerosol containers, see
[Particle & Gas Data Migration](../migration/v0.3.0/index.md).

The Python snippets in each walkthrough share imports and state in page order.
Slot examples continue the container construction shown here; follow the
[slot guide](../gpu/slots.md) after creating that state. Warp examples
require Warp installed and select its CPU device explicitly; no CUDA evidence
is implied. Native transfers and caller-owned scratch remain visible.

## Use instrument measurements with a simulation

Choose the conversion from the quantity recorded by the instrument. A UTC timestamp lets you align two measurements. For a concentration comparison, also match the particle size range, sampling interval and volume basis.

| What you have | What to do next |
| --- | --- |
| A raw counter log or mobility-sizer export | [Choose an import profile](measurements.md#choose-an-import-profile) that declares the clock, units and channel coordinates. Keep the diagnostics with the imported scans. |
| A counter rate in counts/s and a calibrated flow from the same inlet | [Pair the rate and flow](measurement-processing.md#pair-the-count-rate-with-the-calibrated-sample-flow) to obtain a number concentration. At 100 counts/s and 10 cm³/s, the inferred concentration is 10 cm⁻³ for one detected particle per count. |
| Concentrations or rates from instruments with different sampling schedules | [Compare on a common UTC grid](measurement-collections.md#assign-observations-to-minutes). Check each field’s units and number of valid observations before interpreting the difference between two series. |
| A simulated bin or resolved population | [Inspect the represented counts and box volume](ownership.md#raw-fields-and-derived-quantities) and read `aerosol.particles.number_density` for the box total in m⁻³. An observed 10 cm⁻³ corresponds to 10⁷ m⁻³. |

For original terrain, atmospheric observations and reanalysis files, compare
the [data sources and access requirements](../data-sources/index.md).

## Public imports

### Concrete CPU structural alignment (API validation)

Import `validate_aerosol_structure` directly from
`particula.aerosol_validation`, not from the top-level package. It checks
current raw array shapes, a positive shared box count, nonempty unique
nonblank ordered gas names, and a saturation-ratio lane for **every** gas
species. It reads only metadata: no copies, value or representation checks,
mutation, mask filtering, or process admission. Particle and gas species
widths may differ; empty particle axes and all-false partitioning masks are
allowed. Caller-managed full gas and ratio lane order remains unchanged.

This structural check cannot certify a same-width permutation of ratio lanes.
Expected ordered names and ratio-producer provenance, particle/gas mapping,
mask eligibility, physical validity, and distribution/process admission belong
to process bindings, not to this structural helper.

### Warm-cloud moments on the CPU

Import `BulkLayout` and `BulkParticleData` from
`particula.particles.bulk_particle_data`. Pass one bulk population as
`particles` to `Aerosol` or to `AerosolBuilder.set_particles`. Both keep
the supplied containers by identity. Use the same box order for the moments,
gas and environment. Register only box or full gas-species extension fields.
An existing gas-species field requires the same gas order on replacement.

`BulkLayout.for_profile("kessler1969")` stores cloud and rain water in
kg per kg of dry air. The `"sb2001"` layout also stores drop counts per kg
of dry air. Multiply `particles.values["mass", "cloud"]` by
`particles.dry_air_mass` (kg) to get cloud water in kg per box.
`particles.volume` (m³) describes the same air sample. Each array has
shape `(B,)`. A missing number field in Kessler means the count is unknown.
In SB2001, zero mass requires zero drops and vice versa for each category.

The `bulk_moment` tag identifies this container. Only direct CPU hooks
that explicitly accept its layout can advance it. A process substep
publishes all boxes together. An error leaves earlier successful substeps
in place. No bulk physics, simulation owner, restart or prepared
device execution is available through this interface.

#### Record warm-cloud moments in memory

Import `Recorder` from `particula.execution.recording`. For example, create
`history = Recorder(("values.mass.cloud", "values.mass.rain"))` and call
`history.record(time_s, aerosol)` at each accepted state. Choose fields
explicitly because the default recorder asks for particle densities. SB2001
also supports `values.number.cloud` and `values.number.rain`. Kessler rejects
both number keys.

Each moment in `history.arrays()` has axes `(time, box)`. Multiply
`arrays["values.mass.rain"]` by `arrays["dry_air_mass"]` to recover rain
water in kg per box. Even if you select only `gas_concentration`, the
recorder keeps `dry_air_mass` and `volume` at every time. Gas concentrations
have axes `(time, box, gas)` in `history.metadata["gas_names"]` order.
Metadata includes the full ordered field keys and version in `bulk_layout`,
the `per_kg_dry_air` storage basis and units for each selected variable.
Start a new recorder if the layout or gas order changes. Analysis file
export does not support bulk moments.

### CPU particle population interpretation

For new builder-created `ParticleData`, explicitly call
`set_distribution_type("discrete" | "continuous_pdf" | "particle_resolved")`
before `build()`. Each box has a finite positive represented air volume in m³.
The writable `population` array stores represented counts for bins and resolved
slots, and represented number per metre of radius for continuous PDFs.
`slot_concentration_density` returns a detached per-slot density. PDF
integration uses the supplied increasing radius grid, with at least two nodes.
An empty PDF has zero ordinates on its original grid.

Call `validate_representation()` after directly constructing or mutating
writable particle arrays; new population helpers call it on each read and
reject invalid interpretation without repairing input. The caller owns
representation-consistent changes. Transferring particle data to Warp and back preserves the declared
`discrete` or `particle_resolved` kind and its volume interpretation. Continuous
PDF upload is unsupported. Missing or untagged population metadata rejects
before transfer setup or readback; clearing a tag cannot bypass admission.
The former `from_representation()` and `to_representation()` bridges have
been removed. Construct native data with an explicit distribution kind;
use `copy()` to retain that provenance in detached storage.

Prefer the currently exported package-level imports. The low-level
`particula.gpu` container, conversion-helper, explicit-transfer, and
direct-kernel workflow is experimental, but these import paths and its
caller-owned transfer model are supported:

```python
from particula.gas import EnvironmentData, GasData
from particula.gpu import (
    from_warp_particle_data,
    from_warp_environment_data,
    from_warp_gas_data,
    to_warp_particle_data,
    to_warp_environment_data,
    to_warp_gas_data,
)
from particula.particles import ParticleData
```

## Native data contract

Native `Aerosol` holds `ParticleData`, `GasData` and `EnvironmentData` by
identity. Scientific strategies own their physics and validate single-box inputs.
CPU runnables stage and iterate every box through these strategies, publishing
each process substep only after all boxes succeed. Incomplete CPU material scratch storage may omit a tag,
but it is not an executable or transferable population.

### Stored units and physical inventories

Let P be the stored population, m the species mass of one particle in kg,
and V the represented air volume in m³. Each sum or integral is per box.

| Kind | Stored P | Number density (m⁻³) | Species mass density (kg/m³) |
| --- | --- | --- | --- |
| Discrete | Count per bin | Σ P/V | Σ P m/V |
| Continuous PDF | dN/dr, m⁻¹ | ∫ (P/V) dr | ∫ (P m/V) dr |
| Resolved | Multiplicity per slot | Σ P/V | Σ P m/V |

PDF quadrature uses the explicitly supplied positive, finite, strictly
increasing float64 radius grid in metres, with at least two nodes and one
node per slot. Integrate the product of varying species mass and PDF on that
interval, without extrapolation; summing PDF nodes or multiplying separate
integrals is incorrect. Zero PDF and mass on a valid grid are allowed.
When supplying measured densities, multiply by V once for every kind to
recover its stored population. For a PDF the result is still per metre of
radius. Reading a density property leaves the stored population unchanged.

`species_mass_inventory` is species mass density times V, in kg per box.
`total_mass` is instead mass per particle, summed over species. Gas
`concentration` is always kg/m³, so extensive gas inventory is concentration
multiplied by the same physical box volume. Gas molar mass is kg/mol,
particle material density is kg/m³, and saturation ratio is dimensionless.

### Combine samples of unequal volume

When two boxes represent disjoint samples of the same air mass you want to
summarize, pool their represented numbers and their air volumes. For example,
a 0.25 m³ sample at 400 m⁻³ contributes 100 particles, and a 0.75 m³ sample
at 200 m⁻³ contributes 150. The combined sample therefore contains
250 particles in 1 m³. An arithmetic mean of the two densities would give
300 m⁻³ and would give the smaller sample the same weight as the larger one.

For native particle data, compute the pooled concentration as
`(p.number_density * p.volume).sum() / p.volume.sum()`. The per-box
`number_density` has already integrated any radius PDF. Apply this pooling
only when the volumes describe the physical sampling weights of interest.
Repeated observations of one evolving box are a time series.

### Delivered helper inventory

These are existing signatures/properties, not additional aggregate APIs:

| Owner and access | Result and contract |
| --- | --- |
| `ParticleData.validate_representation()` | Returns `None`; read-only kind, float64 schema, physical-value, volume and grid admission; rejects without repair. |
| `ParticleData.slot_concentration_density` | Fresh `(B,N)` array; m⁻³ for PMF/resolved, m⁻⁴ for PDF. |
| `ParticleData.set_slot_concentration_density(density_by_slot, *, volume=None)` | Replaces population in place from per-slot density and the current or supplied volume. |
| `ParticleData.number_density` | Fresh `(B,)` array, m⁻³. |
| `ParticleData.species_mass_density` | Fresh `(B,Sp)` array, kg/m³. |
| `ParticleData.species_mass_inventory` | Fresh `(B,Sp)` array, kg. |
| `ParticleData.copy()` | Detached arrays and PDF grid, preserved kind. |
| `GasData.copy()` | Detached names list, molar masses, concentrations and partitioning flags. |
| `EnvironmentData.copy()` | Detached temperature, pressure and saturation-ratio arrays. |
| `validate_aerosol_structure(particles, gas, environment)` | Concrete import from `particula.aerosol_validation`; returns `None`, checks raw dimensions and ordered-name metadata without mutation. |

The four population properties call representation validation on every read.
Builder creation enforces explicit kind and its volume/grid/units rules;
direct `ParticleData(...)` construction checks raw shapes but does not invoke
representation validation. After raw edits, callers must explicitly validate
before interpreting data. The structural checker does not call representation
validation, inspect physical values, certify chemistry, or admit a process.

Raw fields are writable. `ParticleData` retains supplied arrays except for
constructor density broadcasting/empty-density normalization;
`GasData` retains its supplied name list and may share already-compatible
NumPy arrays after dtype normalization. `EnvironmentData` copies constructor
arrays. None of these mutable objects is a frozen snapshot: use `copy()` for
isolation. Derived population results are detached values, not writable views
into the source, and a subsequent read reflects current source arrays.

### Ordered lanes and process-owned mapping

For `Sp` particle species and `Sg` gas species, `Sp` need not equal `Sg`.
Gas names, molar masses, partitioning flags and concentration columns retain
one full order. Environment saturation ratios use all `Sg` lanes in that same
order, including nonpartitioning species; a mask never compresses storage.
The structural checker requires nonblank unique names and matching dimensions,
but matching widths cannot prove the ratio producer used the right chemistry.

A process binding must compare expected full ordered gas names and
ratio-producer provenance and supply explicit unique, in-range, one-to-one
`(gas_index, particle_index)` pairs. It must check mapped mask eligibility,
classify unmatched species, and admit physical values and distribution
capabilities before mutation. See the [native scientific process contract](../processes/index.md).
An all-false mask preserves all gas/ratio lanes and admits no partitioning
transfer; it is not an empty gas container.

The data-only integration regression uses particle order `[solute_a, solute_b]`
and gas order `[solute_b, inert, solute_a]`, with explicit pairs `(0,1)` and
`(2,0)` for the mixed mask. At V=0.25 m³, particle inventories are
`[5, 13.5] * 1e-18` kg and gas inventories are
`[0.5, 1.75, 0.75] * 1e-18` kg: mapped totals are therefore
`[14, 5.75] * 1e-18` kg in map order, with inert gas accounted for separately.
It also checks V=4 m³, all-false masks, current reads and detached copies.
This is inventory accounting evidence, not a physics execution example.

### Explicit transfer and ownership boundary

The supported raw transfer calls remain
`to_warp_particle_data(data, device="cuda", copy=True)`,
`to_warp_gas_data(data, device="cuda", copy=True, vapor_pressure=None)`, and
`to_warp_environment_data(data, device="cuda", copy=True)`.
They do not convert count storage to density. `copy=False` requests the
compatible zero-copy path and must not be treated as an isolation guarantee.
Callers own device placement and synchronization.

Downloads are `from_warp_particle_data(gpu_data, sync=True)`,
`from_warp_gas_data(gpu_data, name=None, sync=True)`, and
`from_warp_environment_data(gpu_data, sync=True)`; `sync=False` requires
caller synchronization before host access. Native particle restore preserves
its population kind and volume but must not be assumed detached from Warp CPU
storage; explicitly copy when
independent CPU ownership is needed. Preserve gas names externally and pass
`name=` to restore their meaning; otherwise names are placeholders. GPU vapor
pressure is omitted on CPU restore. Restored gas numeric storage can also
share Warp CPU arrays; use `copy()` when isolation is required. Environment
construction detaches its
restored arrays. The detailed raw transfer tables below remain authoritative.

Native direct condensation and nucleation require explicit species bindings
prepared against the transferred containers. Resident restart needs fresh
bindings for the fresh containers; CPU object replacement does not rebind GPU
state. See the [migration dynamics guide](../migration/v0.3.0/dynamics.md)
and the runnable direct and resident examples. GPU PDF execution and
cross-device continuation are unsupported; no performance evidence follows
from successful transfers.

### Aggregate access and validated replacement

The native interface is keyword-only
`Aerosol(particles=..., gas=..., environment=...)`, identity-returning properties
with validated setters, and keyword-only
`replace_data(particles=..., gas=..., environment=...)` requiring all three.

The aggregate validates the complete proposed triple before publishing any
reference. Same-object assignment preserves identity; a compatible distinct
candidate is retained by identity. An incompatible single setter rejects
without changing held or candidate state. A compatible all-three layout change
publishes the three supplied identities together; one invalid candidate rejects
the entire operation. Representation validation and structural alignment are
separate checks; process mapping and physics admission remain process gates.
Acceptance implies no hidden copy, transfer, GPU/resident rebinding, inventory
conservation or automatic interception of subsequent raw edits. See
[access and replacement](ownership.md) for executable
examples and rejection checks.

## Canonical container schemas

### `ParticleData`

`ParticleData` owns particle-side stored state. Per-box arrays always keep a
leading `n_boxes` axis.

| Field | Shape | Meaning |
| --- | --- | --- |
| `masses` | `(n_boxes, n_particles, n_species)` | Authoritative per-particle, per-species masses. |
| `population` | `(n_boxes, n_particles)` | Extensive counts or radius PDF ordinates in m⁻¹. |
| `charge` | `(n_boxes, n_particles)` | Per-box particle charge state as dimensionless elementary-charge counts. |
| `density` | `(n_species,)` | Shared-across-box species density. |
| `volume` | `(n_boxes,)` | Authoritative per-box simulation volume in m³. |
| `distribution_type` | Scalar string or `None` | Explicit CPU interpretation; `None` is incomplete material scratch storage, rejected by native execution and Warp transfer. |
| `radius_grid` | `(n_particles,)` or `None` | CPU-only PDF radius nodes in metres; required only for `continuous_pdf`. |

Derived properties such as `radii`, `total_mass`, and `effective_density` are
computed from stored fields rather than stored separately.

### `GasData`

`GasData` owns CPU-side gas species data and ordered species metadata.

| Field | Shape | Meaning |
| --- | --- | --- |
| `name` | `len == n_species` | Authoritative ordered CPU species metadata. |
| `molar_mass` | `(n_species,)` | Shared-across-box molar masses. |
| `concentration` | `(n_boxes, n_species)` | Authoritative per-box gas concentration. |
| `partitioning` | `(n_species,)` | Authoritative CPU boolean partitioning mask. |

`GasData` does not own per-box thermodynamic state. Temperature, pressure, and
saturation ratio belong to `EnvironmentData`.

To convert species partial pressures (Pa) to mass concentrations (kg/m³),
use `particula.gas.get_concentration_from_pressure`. For a pressure array
of shape `(n_boxes, n_species)`, pass molar masses in kg/mol by species and
`temperature[:, None]` in K by box. Zero pressure gives zero concentration.
The function raises `ValueError` for the whole call if any value is nonfinite,
any pressure is negative, or any molar mass or temperature is nonpositive.

### `EnvironmentData` and `WarpEnvironmentData`

`EnvironmentData` is the shipped CPU-side owner of per-box thermodynamic state.
`WarpEnvironmentData` mirrors that schema across the explicit helper boundary.

| Field | CPU owner | CPU shape | GPU shape | Meaning |
| --- | --- | --- | --- | --- |
| `temperature` | `EnvironmentData` | `(n_boxes,)` | `(n_boxes,)` | Per-box temperature in kelvin. |
| `pressure` | `EnvironmentData` | `(n_boxes,)` | `(n_boxes,)` | Per-box pressure in pascals. |
| `saturation_ratio` | `EnvironmentData` | `(n_boxes, n_species)` | `(n_boxes, n_species)` | Per-box, per-species thermodynamic helper state. |

`EnvironmentData` is available from `particula.gas`, while
`WarpEnvironmentData` is available from `particula.gpu` when Warp is installed.

## Shape conventions

Per-box arrays always keep a leading `n_boxes` dimension, even when
`n_boxes == 1`.

- Single-box particle masses: `(1, n_particles, n_species)`
- Single-box particle population: `(1, n_particles)`
- Single-box gas concentration: `(1, n_species)`
- Single-box environment temperature: `(1,)`
- Single-box environment saturation ratio: `(1, n_species)`

Shared arrays keep their shared rank and do not gain a box axis:

- `ParticleData.density -> (n_species,)`
- `GasData.molar_mass -> (n_species,)`
- `GasData.partitioning -> (n_species,)`

Example single-box container construction:

```python
import numpy as np

from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData

particle_data = ParticleData(
    masses=np.array([[[1e-18, 2e-18]]]),
    population=np.array([[1.0]]),
    charge=np.array([[0.0]]),
    density=np.array([1000.0, 1200.0]),
    volume=np.array([1e-6]),
    distribution_type="particle_resolved",  # raw population stores counts
)

gas_data = GasData(
    name=["Water", "H2SO4"],
    molar_mass=np.array([0.018, 0.098]),
    concentration=np.array([[1e-6, 2e-10]]),
    partitioning=np.array([True, True]),
)

environment = EnvironmentData(
    temperature=np.array([298.15]),
    pressure=np.array([101325.0]),
    saturation_ratio=np.array([[0.5, 0.2]]),
)
```

### Diameter spectra

To compare discrete or resolved populations on a measurement grid, pass
diameter edges in metres to `particula.particles.get_particle_number_spectrum`.
The result holds the integrated density in each bin and the densities below
and above the range, all in m⁻³. Sum all three contributions per box to recover
`particles.number_density`. Each interior boundary belongs to the bin on its
right. The final bin includes its upper boundary.

```python
from particula.particles import get_number_per_decade, get_particle_number_spectrum

edges = [0.1e-6, 0.2e-6, 0.5e-6, 1e-6]
spectrum = get_particle_number_spectrum(particle_data, edges)
per_decade = get_number_per_decade(spectrum.bin_number_density, edges)
```

The native adapter uses volume-equivalent diameters. For measured sizes or a
different diameter definition, supply diameters and number-density weights to
`get_binned_number_spectrum`. Leading axes are preserved and the last axis
holds particles. For pre-binned data, `get_bin_number_density` converts from
number per decade on the same edges. `get_rebinned_number_spectrum` maps
integrated densities to a new grid under the assumption of constant dN/dlog₁₀D
inside each source interval. Continuous radius PDFs require radius quadrature.

If you have only diameter centers, check the instrument's bin convention.
`get_distribution_in_dn` centers each forward spacing arithmetically on its
diameter and extrapolates the last width. It raises `ValueError` if any
inferred edge is nonpositive. For contiguous geometric bins with centers
that double, pass the explicit edges to `get_bin_number_density` to integrate
over log₁₀(2) decades per bin. The arithmetic convention gives log₁₀(3).

For individual particles the inclusive final edge above retains a particle
exactly on the upper limit. For continuous densities a single endpoint
contributes zero. On a fixed grid the per-decade values are bin averages.
To see why a
midpoint sample can give a different total, see
[Equation 3.1.3.1 on bin weighting](../../theory/properties/size-distributions.md#theory-3.1.3-eq1).

## Guidance for current users

- Use package-level imports for public containers and helpers.
- Preserve the leading box axis in all per-box arrays, even for single-box
  workflows.
- Preserve ordered gas names outside GPU containers if you need a semantic
  gas round trip.
- Preserve or recompute vapor pressure separately on the CPU side after GPU
  restore.
- Use the current low-level GPU coagulation path only within its documented
  direct-kernel workflow on a Warp-supported device.
- The current low-level GPU coagulation path remains bounded direct-kernel
  implementation scope; it does not establish a general production-support
  claim beyond its documented helper boundary and supported inputs.
- Do not expect kernels or runnables to perform hidden CPU↔GPU transfers for
  particle, gas, or environment state; use the explicit helper calls when state
  must cross the device boundary. Read-only device validation may synchronize
  and read back status to surface invalid values.
- Treat Warp and CUDA as optional runtime capabilities: without Warp, this
  low-level GPU path is unavailable. Warp `device="cpu"` is the baseline;
  CUDA support is optional and tests skip cleanly when CUDA is unavailable.

## Related references

The fixed-four-substep low-level direct-kernel walkthrough can be run with
`python docs/studies/validation/condensation/direct-kernel/gpu_condensation_parity_walkthrough.py`. Its focused
runtime regression command is
`pytest examples_tests/gpu_condensation_parity_walkthrough_test.py -q -Werror`.

- [Data Containers example](../../studies/tutorials/building-an-aerosol/containers/data-containers.md)
- [Particle & Gas Data Migration](../migration/v0.3.0/index.md)
- [Mass Precision Recommendation Report](../../studies/validation/material-properties/mass-precision/decisions.md)

## Related execution guides

- [Transfers](../gpu/transfers.md)
- [Slots](../gpu/slots.md)
- [Execution and resident scheduling](../gpu/execution.md)
- [Support boundaries](../gpu/support.md)
- [Troubleshooting](../gpu/troubleshooting.md)

- [Field ownership and transfer policy](field-ownership.md)

### Builder box counts and ownership

`set_n_boxes()` accepts positive Python or NumPy integers, excluding booleans
and fractional values. Gas builders broadcast singleton concentration rows,
accept exact box-count matches, and reject other mismatches. Particle builders
materialize writable independent arrays when broadcasting concentration,
charge, or volume. Already matching arrays retain their existing ownership
behavior. A successful build does not imply an independent copy of every
input; use `copy()` when isolation is required.

## Registered extension fields

`Aerosol.fields` owns an `ExtensionFields` store. Import `FieldSpec` and
`ExtensionFields` from `particula`; use `aerosol.fields.add(spec, values)` to
register data and `aerosol.fields[spec.name]` to access its array. Names must be
namespaced, such as `lab.exposure` or `lab.tracer`. Native container names are
reserved. Register fields before preparing a GPU simulation.

A `FieldSpec` declares `name`, `axes`, `units`, `dtype`, `initial_value`, optional
`minimum`/`maximum`, and `particle_policy`. Units are metadata, not automatic
conversion. Supported dtypes are `float64`, `int32` and `int64`. Layouts are:

| Axes | Meaning |
| --- | --- |
| `("box",)` | One value per independent box |
| `("box", "gas_species")` | Full ordered gas-species values per box |
| `("box", "particle_species")` | Particle-material values per box |
| `("box", "particle")` | One value per fixed particle slot |
| `("box", "particle", "particle_species")` | Particle-material values per slot |

`add` copies supplied values and validates their shape and dtype. Omitting
values fills the allocation with `initial_value`; for particle fields with
free slots, supply values that are zero in those slots. Native container
replacement must remain compatible with the registered schema. A new field
adds storage, not a species or automatic participation in physical formulas.
Declare its name in a custom process's `reads` and/or `writes`.

Particle fields currently require `particle_resolved` state. Their policies
are explicit:

- `passive` preserves an identity-associated value, initializes births from
  `initial_value` and clears retired slots. It rejects coagulation and enabled
  resampling because no merge/redistribution rule is defined.
- `additive` requires `float64`. A value is an extensive quantity per physical
  particle; its represented inventory is `sum(count * value)`. Native mergers
  sum the actual colliding values. Native resampling uses the same count-overlap
  weights as particle mass. Each replacement value stays within its contributing
  donors' range, so a constant at a declared bound stays exact. If rounding
  equal slot counts puts a mean outside that range, resampling recomputes
  the mean using the sum of its donor overlaps. The slot counts stay equal.
  Before births, native CPU and prepared Warp use those equal counts to
  check each component's represented inventory
  independently (relative tolerance `1e-12`, zero absolute tolerance because
  units are user-defined). For signed tracers the tolerance applies to the net
  inventory. Opposite errors in individual replacement means can cancel in
  that net. Resampling also checks for loss within each replacement and can
  reject a mean if cancellation or underflow makes it unreliable. A nonzero
  count–value product that rounds to zero or a subnormal value can also
  cause rejection. A failed check rejects the remap before it changes
  particles, gas, fields or ledgers. Births then receive their declared default.
  Dilution preserves per-particle values and records removed inventory.

`inventory_changes(name)` returns detached per-box `source` and `removal`
arrays for additive fields; vector fields retain the particle-species axis.
For dilution, wall loss and condensation, each removal update adds the
sum of `(count_before - count_after) * value` to the previous removal.
Use represented counts directly, even when the box volume differs from
1 m³. Removing negative labels can decrease the cumulative ledger. If one
particle leaves each of three slots labeled `2**54`, `1` and `-2**54`,
the net removal is one regardless of slot order.

When every occupied slot has the same initial count, final count and absolute
label, the calculation can cancel opposite signs before weighting the
remaining labels. This works even for an exact zero net. If each of two
slots loses half the smallest positive float64 unit of inventory, their
combined loss can exactly cancel a previous removal of minus one unit.
Warp checks the grouped change for rounding errors before allowing it
to cancel a previous removal.

For general mixed signs, native CPU and prepared Warp check the fast sum
against an error bound of `5e-14` relative to the net. Strong cancellation
can make the update slower. CPU then combines the rounded products with
their residuals, using exact fractions outside the safe range for splitting
products. Warp keeps up to 64 partial sums per component and checks tiny
product residuals by scaling them up. It can fault if the sum needs more
storage, an intermediate overflows or product underflow leaves the net
uncertain at relative tolerance `1e-12`.

General same-sign sums use ordinary float64 arithmetic. Both paths recheck
zero and subnormal totals when there are new contributions. For a tiny
sum of absolute losses and prior removal, Warp can scale the products
and prior together so fractions of a subnormal unit add up before the
final rounding. If the scaled sum lands halfway between two float64
values, Warp uses the remaining partial sums to choose the nearer value.
Exact ties round to even. Warp faults if product underflow has already
lost bits at that midpoint. Subnormal values still have limited relative
precision.
Each weighted loss and the final ledger must be finite. A failed CPU
substep leaves the box state unchanged.
A [prepared failure](../gpu/prepared.md#evolving-compatibility-and-failure)
can leave earlier device writes in place. Both paths store each completed
update in float64, so later cancellations cannot recover precision lost
in previous steps.

These ledgers account for supported native events. Custom processes own their
scientific source/sink accounting. Inventory preservation during resampling
does not guarantee preservation of the joint tracer/particle distribution.
Fields must be finite, inactive slots must be zero, and bounds apply to active
slots. Custom value updates must preserve slot activity. Representative-volume
scaling with particle fields is rejected; changing slot capacity or species
structure requires a separate explicit contract.

CPU staging, box views and successful transactional publication include fields.
Prepared GPU execution uploads them once; snapshots detach their values,
checkpoints retain their schema and exact bytes, and capture retains fixed
array identities. Outside native runnables, check each method's field support.
The single-box CPU [`DilutionStrategy.step`](../processes/dilution.md#execution-validation-and-recovery)
records additive removal and clears retired slots even when called directly.
See the
[prepared GPU contract](../gpu/prepared.md#registered-particle-fields) for its
admission boundaries.

Run the [particle tracer example](../../studies/examples/custom-processes/particle_tracers.py)
for merger/removal budgets and a hand-checked resampling/source case. The
[timed chemistry example](../../studies/examples/custom-processes/timed_box_chemistry.py)
uses a per-box field for custom source accounting, and the
[CPU/CUDA extension example](../../studies/examples/custom-processes/custom_process_backends.py)
shows field continuation through explicit transfer, capture and restart.

### Migrating particle inputs and writers from 0.3.6

In 0.4 all particle representations store an extensive population. Pass
`population=` to the constructor or use `set_population()` for counts or
radius-PDF ordinates. The former second positional argument and
`concentration=` retain their 0.3 interpretation. The deprecated writable
`.concentration` alias returns the actual buffer for resolved particles and
unit-volume bins/PDFs throughout 0.4.x. Type checkers can flag this alias. A non-unit binned box rejects the legacy spelling,
including when just one box in a batch has non-unit volume. A retained raw
array reference always refers to the stored amounts. Use the density accessor
after changing volume.

```python
import numpy as np
from particula.particles import create_particle_data_from_radii

sample = create_particle_data_from_radii(
    radii=[50e-9], distribution_type="discrete", concentration=[2e6],
    concentration_units="1/m^3", volume=0.25,
)
np.testing.assert_allclose(sample.population, [[500_000]])
np.testing.assert_allclose(sample.number_density, [2e6])
sample.population[:] *= 0.5
np.testing.assert_allclose(sample.number_density, [1e6])
```

The example uses SI units and works with the base installation. With the
optional Pint unit converter installed, the same measurement can be supplied
as `concentration=[2.0], concentration_units="1/cm^3"`.

To replace the sample with a new measurement, supply a density for each
slot. At 400 particles/m³, the current 0.25 m³ represents 100 particles.
If the new sample represents 0.5 m³, pass its volume in the same call.

```python
sample.set_slot_concentration_density([400.0])
np.testing.assert_allclose(sample.population, [[100.0]])
sample.set_slot_concentration_density([400.0], volume=0.5)
np.testing.assert_allclose(sample.population, [[200.0]])
np.testing.assert_allclose(sample.number_density, [400.0])
```

For multiple boxes, pass a density row per box and optionally a volume per
box. For a radius PDF, pass the measured ordinates in m⁻⁴. The setter
multiplies each ordinate by volume and preserves the radius grid. This
operation replaces the particle sample. Gas concentrations remain independent.

For a density tendency in m⁻³ s⁻¹ (m⁻⁴ s⁻¹ for a PDF), multiply the
increment by the row's volume before adding it to population. For a measured
`dn/dr`, multiply by volume once on import. Integrate over radius only when
forming an inventory or density summed across nodes. Gas stays in kg/m³.
At fixed volume a clean-air flush removes particle and gas inventory. Under
the resolved prescribed-volume operation, count and gas kg are conserved
while concentration changes inversely with volume.

Record `particle_population` and `volume` for new raw observations.
`load_analysis` maps valid 0.3 analysis files to the new schema and records
their source schema version. Start a new simulation from an explicitly
converted physical state when crossing versions. Exact restart uses a
matching checkpoint schema, package and runtime.
