---
title: Native container access and ownership
---

# Native container access and ownership

The native `Aerosol(particles=..., gas=..., environment=...)` aggregate
retains three supplied containers by identity.
The [construction guide](construction.md) covers initializers and builders;
[the executable access example](https://github.com/uncscode/particula/blob/main/docs/studies/tutorials/building-an-aerosol/native_state_access.py)
covers access, replacement and a subsequent mapped process.

## Raw fields and derived quantities

Let `B` be boxes, `N` slots, `P` particle materials and `G` full gas species.
Particle and gas widths may differ. Gas order includes inert species; matching
array widths alone never establishes chemical correspondence.

| Native field or property | Shape | Meaning and ownership |
|---|---|---|
| `aerosol.particles` / `.gas` / `.environment` | Container | Actual held object, not a copy |
| `particles.masses` | `(B,N,P)` | Writable kg per represented particle/material |
| `particles.population` | `(B,N)` | Writable represented number per bin or slot, or dN/dr in m⁻¹ for a radius PDF |
| `particles.charge` | `(B,N)` | Writable elementary-charge units |
| `particles.density` | `(P,)` | Material density, kg/m³ |
| `particles.volume` | `(B,)` | Authoritative represented volume, m³ |
| `particles.radii` | `(B,N)` | Fresh radii in m, derived from mass/material density |
| `particles.total_mass` | `(B,N)` | Fresh total kg per particle; not bulk inventory |
| `particles.effective_density` | `(B,N)` | Fresh total mass divided by additive material volume, kg/m³ |
| `particles.mass_fractions` | `(B,N,P)` | Fresh per-particle mass fractions |
| `particles.slot_concentration_density` | `(B,N)` | Fresh m⁻³ for discrete/resolved, m⁻⁴ for radius PDFs |
| `particles.number_density` | `(B,)` | Fresh integrated/summed number density, m⁻³ |
| `particles.species_mass_density` | `(B,P)` | Fresh particle mass density, kg/m³ |
| `particles.species_mass_inventory` | `(B,P)` | Fresh extensive particle mass, kg |
| `gas.name` | `G` names | Full ordered CPU-owned provenance |
| `gas.concentration` | `(B,G)` | Writable gas mass density, kg/m³ |
| `gas.molar_mass` / `.partitioning` | `(G,)` | kg/mol and Boolean gas flags |
| `environment.temperature` / `.pressure` | `(B,)` | Writable K and Pa |
| `environment.saturation_ratio` | `(B,G)` | Full gas-order dimensionless state |

Raw array access aliases storage. Derived particle properties compute detached
arrays; modifying a derived radius or number-density result does not update
masses or counts. `copy()` explicitly detaches a container. Population-derived
properties validate the current representation on each read; raw mutation
itself does not enforce process-specific physics.

For every kind, `population / volume[:, None]` gives the per-slot density.
Sum bin and resolved densities across slots. For a radius PDF, integrate the
density over the explicit radius grid. For species mass density, integrate
the product of per-particle mass and PDF density over that same grid. See
[distribution rules](construction.md#distribution-and-volume-rules) and the
[0.4.0 guide to updating raw writers](../migration/v0.4.0/index.md).

### Keep a baseline before updating a sample

To compare a replacement measurement with the original one, retain a copy of
the particle container before changing it. A reference to the writable
population tracks subsequent in-place updates. A saved density reading
captures the earlier observable but cannot by itself recover its represented
number without the sample volume.

```python
import numpy as np
from particula.particles import create_resolved_particle_data

sample = create_resolved_particle_data(
    masses=[1e-18], density=1000., population=[100.], volume=0.25,
)
baseline = sample.copy()
live_counts = sample.population
sample.set_slot_concentration_density([400.], volume=0.5)
np.testing.assert_equal(live_counts, [[200.]])
np.testing.assert_equal(baseline.population, [[100.]])
np.testing.assert_equal(baseline.number_density, sample.number_density)
```

Both samples describe 400 particles per m³. Keeping the original volume and
count together explains why the represented number doubled at the same
concentration.

## Executable access and replacement walkthrough

Run the example from the repository root.

```bash
python docs/studies/tutorials/building-an-aerosol/native_state_access.py
pytest examples_tests/native_state_access_example_test.py -q --no-cov
```

The following excerpt uses that maintained example's native constructors:

```python
from runpy import run_path

example = run_path("docs/studies/tutorials/building-an-aerosol/native_state_access.py")
build_aerosol = example["build_aerosol"]
replacement_layout = example["replacement_layout"]

aerosol = build_aerosol()
held = aerosol.particles
assert held is aerosol.particles
counts = held.population
assert counts is held.population

# Compatible individual replacement retains the supplied identity.
candidate = held.copy()
aerosol.particles = candidate
assert aerosol.particles is candidate

# Adding a gas requires a matching environment width. Publish both together.
particles, gas, environment = replacement_layout(aerosol)
aerosol.replace_data(particles=particles, gas=gas, environment=environment)
assert aerosol.gas is gas and aerosol.environment is environment
```

All three arguments to `replace_data` are required. Each setter and coordinated
replacement validates the whole candidate triple before publishing references.
A rejection preserves old and candidate state. Same-object assignments also
revalidate. This is validation atomicity, not thread safety or rollback of an
already launched process.

Replacement selects new state; it does not conserve, rescale or merge the old
inventory. Shape compatibility does not validate an unchanged process's gas
order. Rebuild process-owned mappings when the intended chemistry/order changes.
Direct mutation can invalidate physical values even when shapes stay unchanged;
the next process call must reject invalid current inputs before its documented
write boundary. Prepared GPU/resident resources still refer to their original
carriers and require explicit new preparation after replacement or restart.

## Explicit Warp boundary

Native discrete and resolved particle transfers retain population metadata and
extensive particle population. Radius-PDF upload is unsupported. Preserve the full
ordered gas names externally; `WarpGasData` has no names. A gas restore without
names produces placeholders, and always drops GPU-only vapor-pressure storage.
Native condensation/nucleation require explicit process species bindings for the
exact transferred carriers. See [dynamics migration](../migration/v0.3.0/dynamics.md) and
[container foundations](index.md).
