"""Compare repeated collection and grouped jumps in a closed synthetic box."""

import csv
import gzip
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from particula import AerosolBuilder, __version__
from particula.dynamics import BrownianCoagulationStrategy, Coagulation
from particula.dynamics.coagulation.particle_resolved_step import (
    super_droplet_method,
)
from particula.dynamics.coagulation.statistical_coagulation import (
    StatisticalCoagulationLayout,
)
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData, StatisticalParticleData

OUTPUT = Path("studies/collection-ensemble")
R = 1e-5
MASS = 4 * np.pi * R**3 * 1000 / 3
SPEED = 0.012  # m/s at R
GRID = R * np.cbrt(np.arange(1, 49))
VOLUME = np.pi * (R + GRID[3]) ** 2 * SPEED * (4 ** (2 / 3) - 1) / 0.08
SETTINGS = [(n, s) for n in (2, 4, 16) for s in (2, 8, 32)]


def kernel(radius, settling):
    """Return pair coefficients in m³/s for the material law under test."""
    if not settling:
        return np.full((radius.size, radius.size), 0.08 * VOLUME)
    speeds = SPEED * (radius / R) ** 2
    return (
        np.pi
        * np.add.outer(radius, radius) ** 2
        * abs(np.subtract.outer(speeds, speeds))
    )


def reference(seed, settling):
    """Race all unordered physical pairs with exponential holding times."""
    rng = np.random.default_rng(seed)
    sizes = np.array([1] * 16 + [4] * 8)
    # Dimensionless cross section times relative speed, normalized at (1,4).
    a = np.arange(1, 49) ** (1 / 3)
    weight = (a[:, None] + a) ** 3 * abs(a[:, None] - a)
    rates = (
        0.08 * weight / weight[0, 3] if settling else np.full_like(weight, 0.08)
    )
    elapsed = 0.0
    for stop in (0.5, 1.0):
        while sizes.size > 1:
            i, j = np.triu_indices(sizes.size, 1)
            cumulative = rates[sizes[i] - 1, sizes[j] - 1].cumsum()
            if not cumulative[-1]:
                break
            elapsed += rng.exponential(1 / cumulative[-1])
            if elapsed > stop:
                break
            k = cumulative.searchsorted(
                rng.random() * cumulative[-1], side="right"
            )
            sizes[i[k]] += sizes[j[k]]
            sizes = np.delete(sizes, j[k])
        elapsed = stop
        yield sizes.copy(), np.ones_like(sizes), 24 - sizes.size


def standalone(seed, settling, small, steps):
    """Split the same two modes into weighted records and advance to 1 s."""
    rng = np.random.default_rng(seed)
    large = 4 if small == 2 else 8
    radius = np.repeat(GRID[[0, 3]], [small, large])
    count = np.repeat([16.0 / small, 8.0 / large], [small, large])
    matrix = kernel(GRID, settling)
    for _ in range(2):
        for _ in range(steps // 2):
            radius, count = (
                super_droplet_method.get_super_droplet_coagulation_step(
                    radius,
                    count,
                    matrix,
                    GRID,
                    VOLUME,
                    1 / steps,
                    rng,
                    multiple_collection=True,
                )
            )
        yield (radius / R) ** 3, count.copy(), None


class Synthetic(BrownianCoagulationStrategy):
    """Supply only the prescribed material law to the native sampler."""

    def __init__(self, settling):
        """Choose the constant or differential-settling law."""
        super().__init__("particle_resolved")
        self.settling = settling

    def kernel(self, particle, temperature, pressure):
        """Evaluate the prescribed law at the current member radii."""
        return kernel(particle.radii[0], self.settling)


def native(seed, settling, cap):
    """Keep exact singleton rows with space for all binary products."""
    source = ParticleData(
        masses=MASS * np.array([[[1.0], [4.0]]]),
        population=np.array([[16.0, 8.0]]),
        charge=np.zeros((1, 2)),
        density=np.array([1000.0]),
        volume=np.array([VOLUME]),
        distribution_type="particle_resolved",
    )
    data = StatisticalParticleData.from_resolved(
        source, species=("solute",), capacity=2, buffer_capacity=24
    )
    data.boxes[0].rng[0] = seed
    gas = GasData(
        name=["vapor"],
        molar_mass=np.array([0.1]),
        concentration=np.zeros((1, 1)),
        partitioning=np.ones(1, dtype=bool),
    )
    env = EnvironmentData(
        temperature=np.array([290.0]),
        pressure=np.array([1e5]),
        saturation_ratio=np.ones((1, 1)),
    )
    aerosol = (
        AerosolBuilder()
        .set_particles(data)
        .set_gas(gas)
        .set_environment(env)
        .build()
    )
    process = Coagulation(
        Synthetic(settling),
        statistical_sampler="full_pairs",
        statistical_max_batch_size=cap,
    )
    jumps = 0
    for _ in range(2):
        before = int(data.boxes[0].rng[1])
        process.execute(aerosol, 0.5)
        # Two tickets per accepted jump and at most one unused waiting time.
        jumps += (int(data.boxes[0].rng[1]) - before) // 2
        mass, count, _, _ = StatisticalCoagulationLayout.from_particles(
            data
        ).box_arrays(0)
        yield mass.sum(axis=1) / MASS, count, jumps


def observe(history):
    """Check each inventory and reduce one trajectory to physical counts."""
    onset = 0
    result = {}
    for tick, (size, count, jumps) in enumerate(history, 1):
        if (
            not np.isfinite(size).all()
            or not np.isfinite(count).all()
            or np.any(count < 0)
            or np.any(size < 0)
            or np.any((count > 0) & (size <= 0))
            or abs(size @ count / 48 - 1) > 1e-10
            or np.any(abs(size - size.round()) > 1e-8)
            or np.any(count != count.round())
        ):
            raise ValueError("invalid discrete inventory")
        size = size.round()
        spectrum = np.histogram(size, [1, 2, 4, 8, np.inf], weights=count)[0]
        onset = onset or int(spectrum[-1] > 0)
        result[f"cdf{tick}"] = onset
        result.update(
            number=int(count.sum()),
            tail=float((size * (size >= 8)) @ count / 48),
            mergers=int(24 - count.sum()),
            jumps=jumps,
        )
        result.update(
            zip(
                ("one", "two", "four", "eight"), map(int, spectrum), strict=True
            )
        )
    return result


def run():
    """Save independent seed records including end-to-end wall seconds."""
    arms = (
        [("reference", reference, ())]
        + [(f"sd-{n}-{s}", standalone, (n, s)) for n, s in SETTINGS]
        + [(f"cap-{c}", native, (c,)) for c in (8, 4, 2, 1)]
    )
    versions = dict(
        python=platform.python_version(),
        particula=__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        host=platform.machine(),
    )
    (OUTPUT / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    with gzip.open(OUTPUT / "runs.csv.gz", "wt", newline="") as stream:
        writer = None
        for index, law in enumerate(("constant", "settling")):
            for arm, (name, fn, args) in enumerate(arms):
                print(law, name, flush=True)
                for repeat in range(2048 if arm == 0 else 256):
                    seed = 28540000 + 10000 * (index * len(arms) + arm) + repeat
                    start = time.perf_counter()
                    result = observe(fn(seed, bool(index), *args))
                    row = dict(
                        law=law,
                        arm=name,
                        seed=seed,
                        **result,
                        seconds=time.perf_counter() - start,
                    )
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == "__main__":
    run()
