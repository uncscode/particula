"""Finite resolved populations for private super-droplet tests.

Each row describes identical members (count, dry mass, water mass, charge).
Masses are integer multiples of 2⁻⁴⁰ kg per member, charges are passive
elementary charges per member. Dry material and water have densities 2000
and 1000 kg/m³ respectively. The two small groups have equal material
volume but different composition. Only the five large members exceed
40 µm radius. Changing resolution never resamples the physical population.
"""

import numpy as np
from particula.particles.particle_data import ParticleData
from particula.particles.particle_data_initialization import (
    create_resolved_particle_data,
)

_GROUPS = ((101, 4, 1, 1), (37, 2, 2, -2), (5, 128, 384, 3))
UNIFORM = (3, 3, 3)
TAIL_RESOLVED = (2, 2, 5)


def streams(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Return independent layout and collision streams in that order."""
    layout, collision = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(layout), np.random.default_rng(collision)


def finite_box(
    slots: tuple[int, int, int] | None,
    *,
    rng: np.random.Generator,
    volume: float = 1.0,
    from_density: bool = False,
) -> ParticleData:
    """Shuffle records, leaving an interior hole and a trailing free slot.

    Supply slots per group, or None for the explicit unit-count twin.
    Volume is air volume [m³]. Use powers of two for exact SI density
    round trips. Only layout uses randomness, never member attributes.
    """
    records = []
    for i, (members, dry, water, charge) in enumerate(_GROUPS):
        if slots is None:
            records.extend([(1, dry, water, charge)] * members)
            continue
        k = slots[i]
        if not 1 <= k <= members:
            raise ValueError("each group needs 1 to W occupied slots")
        count, extra = divmod(members, k)
        records.extend(
            (count + (j < extra), dry, water, charge) for j in range(k)
        )

    rows = np.insert(rng.permutation(records), [1, len(records)], 0, axis=0)
    counts = rows[:, 0]
    return create_resolved_particle_data(
        masses=rows[:, 1:3] * 2.0**-40,
        density=[2000.0, 1000.0],
        charge=rows[:, 3],
        volume=volume,
        population=None if from_density else counts,
        concentration=counts / volume if from_density else None,
        concentration_units="1/m^3" if from_density else "count",
    )
