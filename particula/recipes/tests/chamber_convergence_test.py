"""Six-hour dry chamber qualification. Run explicitly with -m slow -s."""

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

import particula as par
from particula.recipes import resolve_simulation, run_simulation, save_aerosol

SOURCE = (Path(__file__).parents[1] / "fixtures" / "chamber.json").read_bytes()


def initial(bins=150, extra=0):
    """Initialize a neutral dry mode with 100 nm number median diameter."""
    grid = np.logspace(np.log10(5e-9), np.log10(5e-6), bins)
    if extra:
        factor = (grid[1] / grid[0]) ** np.arange(1, extra + 1)
        grid = np.r_[grid[0] / factor[::-1], grid, grid[-1] * factor]
    return par.Aerosol(
        particles=par.particles.create_lognormal_binned_particle_data(
            distribution_type="discrete",
            radius_bins=grid,
            mode=[50e-9],
            geometric_standard_deviation=[1.5],
            number_concentration=[1e10],
            density=1770.0,
            volume=0.25,
            charge=0,
        ),
        gas=par.gas.GasData(
            name=["carrier"],
            molar_mass=np.array([0.02897]),
            partitioning=np.array([False]),
            concentration=np.zeros((1, 1)),
        ),
        environment=par.gas.EnvironmentData([298.15], [101325.0], [[0.0]]),
    )


def _case(path, binding, source):
    plan = resolve_simulation(source, aerosol=binding)
    start = perf_counter()
    result = run_simulation(
        source, aerosol=binding, output=path, expected_sha256=plan.sha256
    )
    data = result.arrays
    print(
        path.name,
        perf_counter() - start,
        plan.sha256,
        plan.output_bytes,
        path.stat().st_size,
        flush=True,
    )
    assert sum(v.nbytes for v in data.values()) == plan.output_bytes
    np.testing.assert_array_equal(data["time"], np.arange(361) * 60)
    counts = data["particle_population"][:, 0]
    masses = data["particle_masses"][:, 0, :, 0]
    np.testing.assert_array_equal(data["volume"], 0.25)
    number = counts.sum(axis=1) / 0.25
    mass = (counts * masses).sum(axis=1) / 0.25
    np.testing.assert_allclose(
        number, data["number_density"][:, 0], rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        mass, data["particle_mass_density"][:, 0, 0], rtol=1e-14, atol=0
    )
    assert np.all(np.diff(number) < 0)
    return number, mass, result


def _pair(root, name, bins=150, extra=0, refine=1):
    binding = root / (name + ".aerosol")
    save_aerosol(initial(bins, extra), binding)
    config = json.loads(SOURCE)
    config["integration"].update(steps=2160 * refine, time_step_s=10 / refine)
    config["observations"]["every_steps"] = 6 * refine
    source = SOURCE if refine == 1 else json.dumps(config).encode()
    config["schema_version"] = "1"
    config["processes"].pop()
    n, m, control = _case(
        root / (name + "-control"), binding, json.dumps(config).encode()
    )
    nw, mw, chamber = _case(root / (name + "-wall"), binding, source)
    for field in ("particle_population", "particle_masses"):
        np.testing.assert_array_equal(
            control.arrays[field][0], chamber.arrays[field][0]
        )
    assert (
        control.metadata["source_identity"]["aerosol_sha256"]
        == chamber.metadata["source_identity"]["aerosol_sha256"]
    )
    dn = chamber.arrays["deposited_number_density"][:, 0]
    dm = chamber.arrays["deposited_mass_density"][:, 0, 0]
    analytic = (
        1e10
        * 1770
        * 4
        * math.pi
        / 3
        * (50e-9) ** 3
        * math.exp(4.5 * math.log(1.5) ** 2)
    )
    np.testing.assert_allclose(m[0], analytic, rtol=1e-6, atol=0)
    np.testing.assert_allclose(n[0], 1e10, rtol=1e-14, atol=0)
    np.testing.assert_allclose(
        chamber.arrays["mass_closure_residual"][:, 0, 0],
        mw + dm - m[0],
        atol=1e-14 * m[0],
        rtol=0,
    )
    print(
        name,
        "initial, control, airborne, deposited (m^-3, kg m^-3)",
        (n[0], m[0]),
        (n[-1], m[-1]),
        (nw[-1], mw[-1]),
        (dn[-1], dm[-1]),
        flush=True,
    )
    return np.array(
        [n / n[0], m / m[0], nw / n[0], mw / m[0], dn / n[0], dm / m[0]]
    )


def _reverse(base):
    """Reverse the native split for sensitivity only, keeping the control."""
    state = initial()
    particles = state.particles
    brownian = par.dynamics.Coagulation(
        par.dynamics.BrownianCoagulationBuilder()
        .set_distribution_type("discrete")
        .build()
    )
    wall = par.dynamics.WallLoss(
        par.dynamics.SphericalWallLossStrategy(
            wall_eddy_diffusivity=0.001,
            chamber_radius=0.5,
            distribution_type="discrete",
        )
    )
    lost = np.zeros_like(particles.population)
    rows = []
    for step in range(2161):
        if step:
            before = particles.population.copy()
            wall.execute(state, time_step=10.0)
            lost += before - particles.population
            brownian.execute(state, time_step=10.0)
        if step % 6 == 0:
            rows.append(
                [
                    particles.number_density[0],
                    particles.species_mass_density[0, 0],
                    lost.sum() / 0.25,
                    (lost * particles.masses[..., 0]).sum() / 0.25,
                ]
            )
    n, m, dn, dm = np.array(rows).T
    return np.array([*base[:2], n / n[0], m / m[0], dn / n[0], dm / m[0]])


def _check(data):
    """Bound both budgets and the precision reported in the recipe guide."""
    n, m, nw, mw, dn, dm = data
    drift = np.array([abs(m - 1).max(), abs(mw + dm - 1).max()])
    assert np.all(drift < 1.3e-4)
    effects = np.array([n - nw, m - mw, dn, dm])
    np.testing.assert_array_equal(
        np.round(100 * effects[:, -1], 1), [7.4, 12.3, 8.7, 12.3]
    )
    np.testing.assert_array_equal(
        np.round(100 * (1 - data[[0, 2], -1]), 1), [15.4, 22.8]
    )
    return effects, drift


@pytest.mark.slow
def test_six_hour_chamber(tmp_path):
    """Vary one numerical choice per pair and compare at matched minutes."""
    base = _pair(tmp_path, "base")
    effects, error = _check(base)
    print(
        "base effects and maximum relative residuals",
        effects[:, -1],
        error,
        flush=True,
    )
    for key, kwargs, bound in [
        ("step", {"refine": 2}, 3e-6),
        ("grid", {"bins": 299}, 2e-5),
        ("tails", {"extra": 10}, 1e-7),
        ("order", {}, 3e-5),
    ]:
        data = (
            _reverse(base) if key == "order" else _pair(tmp_path, key, **kwargs)
        )
        trial, drift = _check(data)
        change = abs(trial - effects).max(axis=1)
        print(
            key,
            "maximum effect changes and residuals",
            change,
            drift,
            flush=True,
        )
        if key == "tails":
            # The airborne mass difference contains both deposition and
            # differential grid drift. Resolve both contributions below
            # 1e-7 and retain the larger measured difference explicitly.
            def differential_drift(series):
                return series[1] - (series[3] + series[5])

            drift_change = differential_drift(data) - differential_drift(base)
            assert np.all(abs(drift_change) < bound)
            assert np.all(change[[0, 2, 3]] < bound)
            np.testing.assert_allclose(
                [change[1], drift_change[-1], trial[3, -1] - effects[3, -1]],
                [1.46719e-7, 7.9e-8, 6.772e-8],
                rtol=0,
                atol=1e-10,
            )
        else:
            assert np.all(change < bound)
        if key == "grid":
            assert np.all(drift < error / 3.9)
