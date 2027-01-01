"""Recreate the 32 CUDA ascents in the RF14 crossed activation experiment."""

import argparse
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import particula.dynamics.parcel as parcel
import polars as pl
import warp as wp
from particula.gpu.kernels.parcel_rk23 import run_adaptive_parcel
from particula.particles import (
    StatisticalParticleData,
    create_resolved_particle_data,
)

FORCING = (
    Path(__file__).resolve().parents[3]
    / "website/public/study-data/camp2ex-scavenging/forcing.zip"
)
WIDTH = np.log10(60) / 29
BANDS = (slice(0, 12), slice(12, 17), slice(17, 28))
SLOTS = 160
DENSITY = 1500.0  # kg/m³


def inputs():
    """Load FIMS spectra per log10 diameter and Figure 6 air fractions."""
    with ZipFile(FORCING) as archive:
        with archive.open("spectra.csv") as stream:
            spectra = pl.read_csv(stream).sort("channel")
        with archive.open("layers.csv") as stream:
            layers = pl.read_csv(stream).sort("layer")
    np.testing.assert_array_equal(spectra["channel"], np.arange(1, 29))
    np.testing.assert_array_equal(layers["layer"], np.arange(8))
    weights = layers["uniform"].to_numpy()
    np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-14, rtol=0)
    profiles = spectra.select([f"layer_{i}" for i in range(8)]).to_numpy().T
    # Use successive lower edges for classification. Sampling instead uses
    # the stated width around each rounded center.
    cuts = spectra["lower_nm"].to_numpy()[[12, 17]]
    return spectra["diameter_nm"].to_numpy(), profiles, weights, cuts


def draw_band(centers, spectrum, seed):
    """Sample equal-number pairs preserving their integrated dry volume."""
    occupied = spectrum > 0
    q = spectrum[occupied]
    middle = np.log10(centers[occupied])
    low, high = middle - WIDTH / 2, middle + WIDTH / 2
    cumulative = np.r_[0.0, np.cumsum(q * (high - low))]
    grid = np.linspace(0, cumulative[-1], SLOTS + 1)
    number = grid[1]  # per slot per standard cm³
    overlap = np.clip(
        grid - cumulative[:-1, None], 0, np.diff(cumulative)[:, None]
    )
    log_edges = low[:, None] + overlap / q[:, None]
    cubes = (q @ np.diff(10 ** (3 * log_edges), axis=1)) / (
        3 * np.log(10) * number
    )
    # Mirror each random quantile across the shared edge of two slots.
    u = np.random.default_rng(seed).random(SLOTS // 2)
    paired = np.arange(0, SLOTS, 2)[:, None] + np.column_stack([u, 2 - u])
    points = paired * number
    idx = np.clip(np.searchsorted(cumulative, points) - 1, 0, len(q) - 1)
    raw = 10 ** (3 * (low[idx] + (points - cumulative[idx]) / q[idx]))
    scale = cubes.reshape(-1, 2).sum(1) / raw.sum(1)
    sampled = (raw * scale[:, None]).ravel()

    resolved = create_resolved_particle_data(
        masses=(sampled * DENSITY * np.pi / 6e27)[:, None],
        density=[DENSITY],
        volume=1 / (number * 1e6),
    )
    fitted = StatisticalParticleData.from_resolved(
        resolved, species=("dry",), capacity=SLOTS // 3, attempts=5
    )
    particles = fitted.materialize(0, seed=seed + 1)
    diameter = np.cbrt(particles.masses[0, :, 0] * 6e27 / (DENSITY * np.pi))
    counts = particles.population[0] * number
    np.testing.assert_allclose(
        [counts.sum(), counts @ diameter**3],
        [WIDTH * q.sum(), number * cubes.sum()],
        rtol=1e-10,
    )
    return diameter, counts


def initial(diameter, counts, kappa):
    """Partition the water budget of a 1 kg dry-air parcel at 277 K."""
    temp, pressure = 277.0, 59400.0
    saturation = parcel._saturation_pressure(temp)
    partial = 0.99 * saturation
    total = parcel.RD / parcel.RV * partial / (pressure - partial)
    # FIMS counts refer to 273 K and 1013 hPa.
    number = counts * 1e6 * parcel.RD * 273 / 101300
    dry = diameter * 5e-10
    vapor = total
    for _ in range(4):
        rh = pressure * vapor / (vapor + parcel.RD / parcel.RV) / saturation
        low = dry.copy()
        high = dry * np.cbrt(1 + kappa * rh / (1 - rh))
        for _ in range(50):
            wet = (low + high) / 2
            above = parcel._equilibrium(wet, dry, temp, kappa) > rh
            high = np.where(above, wet, high)
            low = np.where(above, low, wet)
        vapor = total - parcel.WATER_FACTOR * ((wet**3 - dry**3) @ number)
    np.testing.assert_allclose(
        parcel._equilibrium(wet, dry, temp, kappa), rh, atol=1e-10, rtol=0
    )
    state = parcel.ParcelInitialState(dry, number, kappa, pressure, temp, vapor)
    return state, wet, total


def ascend(diameter, counts, soluble, speed):
    """Return final wet radii in metres after 300 m of closed ascent."""
    # In these four cases every slot has the same κ and both added film
    # resistances vanish. The native scalar CUDA solver applies directly.
    state, wet, total = initial(diameter, counts, 0.10 + 0.43 * soluble)
    trajectory = run_adaptive_parcel(
        state,
        wet,
        np.linspace(0, 300 / speed, 601),
        speed,
        "cuda:0",
        gradient=False,
        phase_exchange=True,
        controls=parcel.ParcelROS3(rtol=5e-7),
    )
    wp.synchronize_device("cuda:0")
    liquid = (trajectory.wet_radius**3 - state.dry_radius**3) @ state.number
    np.testing.assert_allclose(
        trajectory.vapor + parcel.WATER_FACTOR * liquid,
        total,
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_allclose(trajectory.height[-1], 300.0)
    if (
        trajectory.vapor.min() <= 0
        or (trajectory.wet_radius / state.dry_radius).min() <= 0.999999
    ):
        raise ValueError("Nonphysical parcel state")
    return trajectory.wet_radius[-1]


def summarize(inventories, weights, cuts):
    """Pool layer counts before dividing by the source number in each band."""
    source, activated = np.zeros((2, 3))
    for (diameter, counts, wet), weight in zip(
        inventories, weights, strict=True
    ):
        bands = np.searchsorted(cuts, diameter)
        source += weight * np.bincount(bands, weights=counts, minlength=3)
        active = counts * (wet >= 1.5e-6)
        activated += weight * np.bincount(bands, weights=active, minlength=3)
    fine, small, large = activated / source
    return dict(
        N=source.sum(),
        act=activated.sum(),
        fraction=activated.sum() / source.sum(),
        fine=fine,
        small=small,
        large=large,
        small_large_gap=0.70 * (large - small),
    )


def run(particles):
    """Print activation fractions and optionally export final inventories."""
    centers, profiles, weights, cuts = inputs()
    summaries, tables = [], []
    for block, (soluble, speed) in enumerate(product([0.25, 0.75], [0.4, 1.5])):
        inventories = []
        for layer, spectrum in enumerate(profiles):
            seed = 91200 + 1000 * (block // 2) + 100 * layer
            draws = [
                draw_band(centers[band], spectrum[band], seed + 10 * i)
                for i, band in enumerate(BANDS)
            ]
            diameter, counts = np.concatenate(draws, axis=1)
            wet = ascend(diameter, counts, soluble, speed)
            inventories.append((diameter, counts, wet))
            if particles:
                tables.append(
                    pl.DataFrame(
                        dict(
                            block=block,
                            layer=layer,
                            dry_diameter_nm=diameter,
                            number_cm3=counts,
                            wet_radius_m=wet,
                        )
                    )
                )
        summaries.append(dict(z=block, **summarize(inventories, weights, cuts)))
    results = pl.DataFrame(summaries)
    print(results.write_csv(), end="")
    if particles:
        pl.concat(tables).write_csv(particles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--particles", type=Path, help="Output CSV for all slots"
    )
    run(parser.parse_args().particles)
