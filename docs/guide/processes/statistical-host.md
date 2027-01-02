---
title: Grow statistical particles after transport
---

# Grow statistical particles after transport

A host can split one population between two cells, expose the fractions
to different humidities and bring them back together. Use
`advance_statistical_host_interval` to propose the water exchange between
transport steps. The proposal keeps both water histories even when the
fractions later share one statistical subgroup.

Pass an `Aerosol` containing `StatisticalParticleData` and the **post-transport**
gas and environment. Match the forcing's `cell_id` to the physical
`box_ids` in order, using nonnegative int64 IDs. Supply the host epoch
and opening time independently. Each local particle clock advances by the
elapsed seconds, including in empty cells.

This NumPy CPU call uses the [host interval](parcels.md#advance-growth-after-transport)
with the default statistical flank quadrature. It supports neutral particles
with one dry species, a positive core on every live node and separate
liquid water. Bind the dry density and κ for that material. The warm law
requires 273.15–308.15 K and wet radii up to 30 µm. The host controls
transport, keeps cell volume and dry density fixed during growth, and
decides whether to accept the result. There is no activation history.

## Split a parent across two cells

Start with one wet size class representing 2.5 particles in a small sample.
Use the [closed transport convention](../data-model/construction.md#regroup-a-fitted-parcel-or-exchange-particles-between-parcels)
so that the two fractions retain their common origin. The two boxes below
use the same material, registry, capacity and physical order throughout.

```python
from dataclasses import replace

import numpy as np
from particula import Aerosol
from particula.dynamics.forced_parcel import (
    IntervalControls, IntervalForcing, WaterParcel,
)
from particula.dynamics.statistical_host import advance_statistical_host_interval
from particula.gas import EnvironmentData, GasData
from particula.particles import (
    ParticleData, StatisticalParticleData, StatisticalParticleTransport,
)
from particula.util.constants import GAS_CONSTANT

resolved = ParticleData(
    masses=np.array([[[5e-17, 4e-15]], [[0.0, 0.0]]]),
    population=np.array([[2.5], [0.0]]), charge=np.zeros((2, 1)),
    density=np.array([1500.0, 1000.0]), volume=np.array([2.5e-8, 5e-8]),
    distribution_type="particle_resolved",
)
initial = StatisticalParticleData.from_resolved(
    resolved, species=("salt",), water_index=1, capacity=2, buffer_capacity=1,
)
initial = replace(initial, box_ids=(17, 3))

def exchange(particles, donor, fraction):
    pair = StatisticalParticleTransport.from_populations(
        particles, particles, boxes=(0, 1)
    )
    pair.exchange(donor=donor, fraction=fraction)
    boxes = tuple(pair.to_statistical_particles(i).boxes[0] for i in (0, 1))
    return replace(particles, boxes=boxes)

split = exchange(initial, donor=0, fraction=0.25)
np.testing.assert_array_equal(split.population.sum(axis=1), [1.875, 0.625])
```

## Propose and accept the water exchange

Keep both cells at a blank temperature of 289 K and a dry density of
1 kg/m³. The second cell has more vapor per kg of dry air. Repeating the
opening air at the endpoint leaves only droplet exchange to change the
air. For a varying blank, supply all original forcing knots.

```python
water = WaterParcel(
    kappa=0.5, dry_density=1500.0, dry_lane=0, liquid_lane=1,
    gas_names=("water",), vapor_lane=0, rd=287.0, rv=461.505, cp=1004.5,
)
temp = np.full((2, 2), 289.0)
q = np.array([[0.010, 0.014], [0.010, 0.014]])
rho = np.ones_like(q)
pressure = rho * (water.rd + water.rv * q) * temp
blank = IntervalForcing(
    epoch=1, cell_id=np.array([17, 3], dtype=np.int64), volume=split.volume,
    dry_mass=rho[0] * split.volume, time_s=np.array([0.0, 0.002]),
    temperature=temp, q=q, density=rho, pressure=pressure,
)
vapor = rho[0] * q[0]
gas = GasData(
    name=["water"], molar_mass=np.array([0.01801528]),
    concentration=vapor[:, None], partitioning=np.array([True]),
)
es = 611.2 * np.exp(
    2.5e6 * 0.01801528 / GAS_CONSTANT * (1 / 273.15 - 1 / temp[0])
)
rh = vapor * water.rv * temp[0] / es
air = EnvironmentData(temp[0], pressure[0], rh[:, None])
trial = advance_statistical_host_interval(
    Aerosol(particles=split, gas=gas, environment=air), blank,
    epoch=1, time_s=0.0, process=water,
    controls=IntervalControls(end_s=0.002, max_step_s=0.0002, method="rk23"),
)
assert trial.vapor_kg[0] > 0 > trial.vapor_kg[1]
assert trial.heat_net_J[0] < 0 < trial.heat_net_J[1]
```

Evaporation cools cell 17 and condensation warms cell 3. The transfers
are signed totals over the **whole interval** in `trial.cell_id` order.
The node counts already include statistical row weights. On veto, discard
the trial and keep the opening state. On acceptance, adopt the proposed
particles and apply both air changes once.

```python
accepted = trial.particles
next_q = q[-1] + trial.vapor_kg / blank.dry_mass
next_temp = temp[-1] + trial.heat_net_J / (water.cp * blank.dry_mass)
next_time = trial.end_s
```

## Rejoin and check the histories

Return the second fraction to the first cell. Inspect the positive
quadrature nodes in the reunited population. One fraction should carry
less than the initial 4 × 10⁻¹⁵ kg of liquid per member and one more.
Their extensive counts should still sum to 2.5.

```python
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)

joined = exchange(accepted, donor=1, fraction=1.0)
_, nodes = StatisticalCondensationLayout.from_particles(joined)
liquid = nodes.masses[0, nodes.population[0] > 0, water.liquid_lane]
assert liquid.size == 2 and liquid.min() < 4e-15 < liquid.max()
np.testing.assert_array_equal(joined.population.sum(axis=1), [2.5, 0.0])
np.testing.assert_allclose(
    joined.water_mass_inventory.sum(),
    initial.water_mass_inventory.sum() - trial.vapor_kg.sum(),
    rtol=2e-15, atol=0,
)
```

Transport can change row order. Keep the returned physical box IDs and
origins together. For the next call supply the newly transported air at
`next_time` and the matching epoch.

Each time you detach, grow and mix the fractions again, their separate
histories can add more flanks to the same subgroup. The row capacity
does not bound flank storage or the cost of the next interval. For
repeated exchanges without intervening growth, keep using the same
[transport session](../data-model/construction.md#regroup-a-fitted-parcel-or-exchange-particles-between-parcels).

Near equilibrium, a change in a member's water mass can be smaller than
one spacing of the cell inventory. Use the signed transfers returned by
the solver for air feedback. Subtracting two rounded cell inventories
can lose that change.

The call checks each row's dry mass and water mass against the physical
nodes both before growth and after restoring the statistical particles.
It rejects the whole batch if either inventory disagrees beyond rounding
error, if a node count or clock increment cannot be represented consistently,
or if a count times a member mass underflows and loses precision. The
opening state stays unchanged on failure.
