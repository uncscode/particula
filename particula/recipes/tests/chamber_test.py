"""Offline chamber binding, independent neutral deposition and replay."""

import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.constants import R, g, k
from scipy.integrate import quad

import particula as par
from particula.dynamics import CoagulationFactory, WallLossFactory
from particula.execution.analysis_io import load_analysis
from particula.execution.archive import _json_bytes, read_archive, write_archive
from particula.recipes import (
    expand_sweep,
    resolve_simulation,
    run_analysis,
    run_simulation,
    save_aerosol,
)
from particula.recipes.tests.analysis_test import request_for
from particula.recipes.tests.chamber_convergence_test import SOURCE, initial
from particula.recipes.tests.sweep_test import brownian
from particula.remote import _plan
from particula.remote._records import ComputeError


@pytest.fixture
def chamber(tmp_path):
    """Use the same native initialization for short and six-hour checks."""
    binding = tmp_path / "initial.aerosol"
    save_aerosol(initial(), binding)
    return binding


def _spherical_rate(radius):
    """Integrate the opposing-face flux over a sphere at fixed air conditions.

    Crump and Seinfeld (1981), doi:10.1016/0021-8502(81)90036-7.
    Integrate over the absolute vertical direction cosine instead of using
    the production Debye function. Use Stokes settling without buoyancy.
    """
    temperature = 298.15
    viscosity = (
        1.716e-5
        * (temperature / 273.15) ** 1.5
        * (273.15 + 110.4)
        / (temperature + 110.4)
    )
    path = (
        viscosity / 101325 * np.sqrt(np.pi * R * temperature / (2 * 0.0289644))
    )
    kn = path / radius
    slip = 1 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))
    mobility = slip / (6 * np.pi * viscosity * radius)
    diffusion = k * temperature * mobility
    speed = (4 * np.pi / 3) * radius**3 * 1770 * g * mobility
    mixing = 2 * np.sqrt(0.001 * diffusion) / np.pi

    def flux(u):
        half = speed * u / 2
        return half / np.tanh(half / mixing)

    return 3 / 0.5 * quad(flux, 0, 1, epsabs=0, epsrel=1e-12)[0]


def _standalone():
    wall = json.loads(SOURCE)["processes"][1]
    return WallLossFactory().from_json(
        json.dumps(
            {
                "type": "spherical",
                "version": "1",
                "parameters": wall["parameters"],
            }
        )
    )


def test_wall_only_decay():
    """Separate rate error from Euler truncation at 10 nm and 1 µm radii."""
    radii = np.array([10e-9, 1e-6])
    rates = np.array([_spherical_rate(r) for r in radii])
    wall = _standalone()
    counts = np.array([2e8, 3e7])
    errors = []
    for dt in (60, 30, 15):
        particles = par.particles.create_particle_data_from_radii(
            radii=radii,
            population=counts.copy(),
            distribution_type="discrete",
            density=1770.0,
            volume=0.25,
        )
        assert_allclose(
            wall.loss_coefficient(particles, 298.15, 101325.0),
            rates,
            rtol=2e-14,
            atol=0,
        )
        with pytest.raises(
            ValueError, match="wall-loss step requires a smaller"
        ):
            wall.step(particles, 298.15, 101325.0, time_step=1e6)
        assert_array_equal(particles.population[0], counts)
        for step in range(1, 600 // dt + 1):
            wall.step(particles, 298.15, 101325.0, time_step=dt)
            assert_allclose(
                particles.population[0],
                counts * (1 - rates * dt) ** step,
                rtol=1e-14,
                atol=0,
            )
        errors.append(np.exp(-rates * 600) - particles.population[0] / counts)
    assert np.all(np.array(errors) > 0)
    assert_allclose(np.array(errors[1:]) / errors[:-1], 0.5, rtol=0.01, atol=0)


def test_offline_plan_and_single_operation_guards(chamber, tmp_path):
    """Reject ordered input before binding to a single-operation consumer."""
    missing = tmp_path / "absent"
    with (
        patch.object(WallLossFactory, "get_builders") as wall,
        patch.object(CoagulationFactory, "get_builders") as brown,
    ):
        plan = resolve_simulation(SOURCE, aerosol=chamber)
        assert plan.total_substeps == 4320
        assert plan.slot_pair_steps == 2160 * 150**2
        assert plan.wall_slot_steps == 2160 * 150
        assert plan.output_bytes == 361 * 307 * 8
        assert plan.state_bytes == 3657
        config = json.loads(SOURCE)
        config["observations"] = {"every_steps": 9999, "fields": ["volume"]}
        sparse = resolve_simulation(json.dumps(config), aerosol=chamber)
        assert sparse.slot_pair_steps == plan.slot_pair_steps
        assert sparse.wall_slot_steps == plan.wall_slot_steps
        assert sparse.output_bytes == 2 * 7 * 8
        config["integration"]["steps"] = 100000
        config["observations"]["every_steps"] = 1
        with pytest.raises(ValueError, match="100000"):
            resolve_simulation(json.dumps(config), aerosol=missing)
        config["integration"]["steps"] = 30000
        config["observations"]["fields"] = [
            "particle_population",
            "particle_masses",
        ]
        with pytest.raises(ValueError, match="64 MiB"):
            resolve_simulation(json.dumps(config), aerosol=chamber)
        for operation in ("coagulation.brownian", "wall_loss.spherical"):
            with pytest.raises(ValueError, match="operation"):
                resolve_simulation(
                    SOURCE, aerosol=missing, required_operation=operation
                )
        matrix = dict(brownian(), base=json.loads(SOURCE))
        with pytest.raises(ValueError, match="schema_version"):
            expand_sweep(json.dumps(matrix), aerosol=missing)
        source = tmp_path / "simulation.json"
        source.write_bytes(SOURCE)
        job = {
            "outputs": ["history.analysis"],
            "recipe": {"file": source.name},
            "inputs": {"aerosol": {"file": missing.name}},
        }
        for restriction in (None, "coagulation.brownian"):
            with pytest.raises(ComputeError, match="schema_version"):
                _plan._recipe(job, tmp_path, operation=restriction)
        output = tmp_path / "history"
        with (
            par.citations.collect(),
            pytest.raises(ValueError, match="citation"),
        ):
            run_simulation(SOURCE, aerosol=chamber, output=output)
        with pytest.raises(ValueError, match="citation"):
            run_simulation(
                SOURCE,
                aerosol=chamber,
                output=output,
                citations_path=tmp_path / "report",
            )
        assert not output.exists()
        wall.assert_not_called()
        brown.assert_not_called()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c: c.update(schema_version="3"),
        lambda c: c.update(schema_version="1"),
        lambda c: c.update(execution_mode="warp_prepared"),
        lambda c: c["processes"].reverse(),
        lambda c: c["processes"].pop(),
        lambda c: c["processes"].append(c["processes"][1]),
        lambda c: c["processes"][0].update(operation="condensation.isothermal"),
        lambda c: c["processes"][1].update(operation="wall_loss.charged"),
        lambda c: c["processes"][1].update(version=1),
        lambda c: c["processes"][1].update(sub_steps=2),
        lambda c: c["processes"][1].update(algorithm_mode="reference"),
        lambda c: c["processes"][1]["parameters"].update(
            distribution_type="continuous_pdf"
        ),
        lambda c: c["processes"][1]["parameters"].update(chamber_radius=0.5),
        lambda c: c["processes"][1]["parameters"].update(chamber_radius="0 m"),
        lambda c: c["processes"][1]["parameters"].update(
            wall_eddy_diffusivity="1 m"
        ),
        lambda c: c["processes"][1]["parameters"].update(
            wall_eddy_diffusivity="1e-400 1/s"
        ),
        lambda c: c["processes"][1]["parameters"].update(
            chamber_radius_units="m"
        ),
    ],
)
def test_reject_invalid_ordered_documents(mutation, tmp_path):
    """Reject unsupported operation lists, versions, units and settings."""
    config = json.loads(SOURCE)
    mutation(config)
    with pytest.raises(ValueError):
        resolve_simulation(json.dumps(config), aerosol=tmp_path / "absent")


def test_pins_and_rejections(chamber, binding, tmp_path):
    """Never replace an existing result with a stale or failed simulation."""
    output = tmp_path / "history"
    output.write_bytes(b"prior")
    with pytest.raises(ValueError, match="charge"):
        resolve_simulation(SOURCE, aerosol=binding)
    plan = resolve_simulation(SOURCE, aerosol=chamber)
    other = SOURCE.replace(b"0.5 m", b"1 m")
    assert resolve_simulation(other, aerosol=chamber).sha256 != plan.sha256
    with pytest.raises(ValueError, match="expected_sha256"):
        run_simulation(
            other, aerosol=chamber, output=output, expected_sha256=plan.sha256
        )
    alternative = initial()
    alternative.particles.volume[0] = 0.5
    save_aerosol(alternative, chamber)
    with pytest.raises(ValueError, match="expected_sha256"):
        run_simulation(
            SOURCE, aerosol=chamber, output=output, expected_sha256=plan.sha256
        )
    with pytest.raises(ValueError, match="wall-loss step requires a smaller"):
        run_simulation(
            SOURCE.replace(b"0.5 m", b"0.0001 m"),
            aerosol=chamber,
            output=output,
        )
    assert output.read_bytes() == b"prior"


def test_native_parity_and_verified_budget(chamber, tmp_path):
    """Rebuild every sampled row from direct native states, including a partial interval."""
    config = json.loads(SOURCE)
    config["integration"]["steps"] = 7
    config["processes"][0].update(algorithm_mode="reference", sub_steps=2)
    source = json.dumps(config).encode()
    plan = resolve_simulation(source, aerosol=chamber)
    assert (plan.slot_pair_steps, plan.wall_slot_steps) == (
        14 * 150**2,
        7 * 150,
    )
    original = chamber.read_bytes()
    output = tmp_path / "history"
    factory = WallLossFactory()
    with patch.object(
        WallLossFactory, "get_strategy", wraps=factory.get_strategy
    ) as build:
        wall = par.dynamics.WallLoss(_standalone())
        run_simulation(
            source, aerosol=chamber, output=output, expected_sha256=plan.sha256
        )
    assert build.call_count == 2
    assert build.call_args_list[0] == build.call_args_list[1]
    result = load_analysis(output)
    metadata = result.metadata
    assert metadata["configuration"] == json.loads(plan.canonical_json)
    assert metadata["source_identity"]["simulation_sha256"] == plan.sha256
    settings = metadata["numerical_settings"]
    assert settings["processes"] == metadata["configuration"]["processes"]
    assert settings["wall_integration"] == "forward_euler"
    fields = metadata["science"]["observables"]
    assert fields["deposited_number_density"] == fields["number_density"]
    assert (
        fields["mass_closure_residual"]
        == fields["deposited_mass_density"]
        == fields["particle_mass_density"]
    )
    assert chamber.read_bytes() == original
    arrays = result.arrays
    assert_array_equal(arrays["time"], [0.0, 60.0, 70.0])
    assert sum(a.nbytes for a in arrays.values()) == plan.output_bytes
    state = initial()
    p = state.particles
    coag = par.dynamics.Coagulation(
        par.dynamics.BrownianCoagulationBuilder()
        .set_distribution_type("discrete")
        .build(),
        algorithm_mode="reference",
    )
    dn = dm = 0.0
    for step in range(8):
        if step:
            coag.execute(state, time_step=10.0, sub_steps=2)
            before = p.number_density[0], p.species_mass_density[0, 0]
            wall.execute(state, time_step=10.0)
            dn += before[0] - p.number_density[0]
            dm += before[1] - p.species_mass_density[0, 0]
        if step in (0, 6, 7):
            row = [0, 6, 7].index(step)
            assert_array_equal(arrays["particle_population"][row], p.population)
            assert_array_equal(arrays["particle_masses"][row], p.masses)
            assert_array_equal(arrays["number_density"][row], p.number_density)
            assert_array_equal(
                arrays["particle_mass_density"][row], p.species_mass_density
            )
            # Differencing two large totals loses precision for small sinks.
            assert_allclose(
                arrays["deposited_number_density"][row, 0],
                dn,
                rtol=1e-11,
                atol=0,
            )
            assert_allclose(
                arrays["deposited_mass_density"][row, 0, 0],
                dm,
                rtol=1e-11,
                atol=0,
            )
    with pytest.raises(ValueError, match="schema_version"):
        run_analysis(request_for(output), parent=output)
    metadata, values, _ = read_archive(output, kind="analysis")
    metadata["numerical_settings"]["processes"].reverse()
    write_archive(output, kind="analysis", metadata=metadata, arrays=values)
    with pytest.raises(ValueError, match="provenance"):
        load_analysis(output)
    metadata["numerical_settings"]["processes"].reverse()
    values["deposited_mass_density"][-1] *= 2
    write_archive(output, kind="analysis", metadata=metadata, arrays=values)
    with pytest.raises(ValueError, match="residual"):
        load_analysis(output)


@pytest.fixture
def short_history(chamber, tmp_path):
    """Record one full stride and one shorter final interval."""
    return _record_short(chamber, tmp_path)


def _record_short(chamber, tmp_path, fields=None):
    recipe = json.loads(SOURCE)
    recipe["integration"]["steps"] = 7
    if fields is not None:
        recipe["observations"]["fields"] = fields
    output = tmp_path / "history"
    run_simulation(json.dumps(recipe), aerosol=chamber, output=output)
    return output


def test_chamber_history_byte_limit(short_history, chamber):
    """Exercise both sides of the shared limit on a small real archive."""
    case = json.loads(SOURCE)
    case["integration"]["steps"] = 7
    source = json.dumps(case)
    arrays = load_analysis(short_history).arrays
    size = sum(array.nbytes for array in arrays.values())
    limit = "particula.recipes.simulation._MAX_HISTORY_BYTES"
    with patch(limit, size):
        assert resolve_simulation(source, aerosol=chamber).output_bytes == size
        load_analysis(short_history)
    with patch(limit, size - 1):
        with pytest.raises(ValueError, match="numeric history limit"):
            load_analysis(short_history)
        with pytest.raises(ValueError, match="numeric history limit"):
            resolve_simulation(source, aerosol=chamber)


@pytest.mark.parametrize(
    "change,match",
    [
        ("wrong_digest", "invalid chamber identity"),
        ("missing_digest", "invalid chamber identity"),
        ("time", "inconsistent chamber provenance"),
        ("initial_deposit", "invalid cumulative wall deposition"),
        ("decreasing_deposit", "invalid cumulative wall deposition"),
        ("volume", "invalid chamber history"),
        ("float32", "invalid chamber history"),
    ],
)
def test_single_history_change(short_history, change, match):
    """Verify each archive guard independently of the other checks."""
    metadata, arrays, _ = read_archive(short_history, kind="analysis")
    source = metadata["source_identity"]
    if change == "wrong_digest":
        source["simulation_sha256"] = "0" * 64
    elif change == "missing_digest":
        del source["simulation_sha256"]
    elif change == "time":
        arrays["time"][1] = 30.0
    elif change == "initial_deposit":
        arrays["deposited_number_density"][0, 0] = 1.0
    elif change == "decreasing_deposit":
        arrays["deposited_number_density"][-1, 0] = 0.0
    elif change == "volume":
        arrays["volume"][-1, 0] = 0.5
    elif change == "float32":
        arrays["time"] = arrays["time"].astype(np.float32)
    write_archive(
        short_history, kind="analysis", metadata=metadata, arrays=arrays
    )
    with pytest.raises(ValueError, match=match):
        load_analysis(short_history)


def test_missing_digest_and_budget(short_history):
    """A v2 declaration alone requires the complete verified wall history."""
    metadata, arrays, _ = read_archive(short_history, kind="analysis")
    del metadata["source_identity"]["simulation_sha256"]
    for name in (
        "deposited_number_density",
        "deposited_mass_density",
        "mass_closure_residual",
    ):
        del arrays[name], metadata["science"]["observables"][name]
    write_archive(
        short_history, kind="analysis", metadata=metadata, arrays=arrays
    )
    with pytest.raises(ValueError, match="chamber"):
        load_analysis(short_history)


def _off_stride(config, arrays):
    config["observations"]["times_s"][1] = arrays["time"][1] = 30.0


@pytest.mark.parametrize(
    "change",
    [
        lambda c, a: c["processes"].reverse(),
        _off_stride,
        lambda c, a: c["observations"]["times_s"].__setitem__(0, False),
        lambda c, a: c["inputs"]["aerosol"].update(sha256="x"),
        lambda c, a: c["inputs"]["aerosol"]["units"].update(volume="L"),
        lambda c, a: c["processes"][1]["parameters"].update(
            chamber_radius_units="cm"
        ),
        lambda c, a: c["processes"][1]["parameters"].update(
            chamber_radius=-0.5
        ),
        lambda c, a: c["processes"][0].update(algorithm_mode="unknown"),
        lambda c, a: c["processes"].pop(),
        lambda c, a: c["processes"][1].update(parameters=None),
        lambda c, a: c["observations"].update(fields=None),
        lambda c, a: c["integration"].update(steps=True),
        lambda c, a: c["integration"].update(extra=0),
        lambda c, a: c.update(forcing={}),
    ],
)
def test_reject_rewritten_history(short_history, change):
    """Matching digests and metadata copies do not prove recipe validity."""
    metadata, arrays, _ = read_archive(short_history, kind="analysis")
    config = metadata["configuration"]
    change(config, arrays)
    metadata["numerical_settings"].update(
        config["integration"], processes=config["processes"]
    )
    metadata["source_identity"].update(
        aerosol_sha256=config["inputs"]["aerosol"]["sha256"],
        simulation_sha256=hashlib.sha256(_json_bytes(config)).hexdigest(),
    )
    write_archive(
        short_history, kind="analysis", metadata=metadata, arrays=arrays
    )
    with pytest.raises(ValueError):
        load_analysis(short_history)


@pytest.mark.parametrize(
    "dt,radius,eddy",
    [
        (200, "0.5 m", "0.001 1/s"),
        (10, "0.0001 m", "0.001 1/s"),
        (10, "1e-308 m", "1e308 1/s"),
        (5000, "1e-308 m", "0.001 1/s"),
    ],
)
def test_wall_preflight_includes_empty_bins(
    chamber, tmp_path, dt, radius, eddy
):
    """Coagulation can fill initially empty bins during a long run."""
    state = initial()
    state.particles.population[0, -50:] = 0
    save_aerosol(state, chamber)
    case = json.loads(SOURCE)
    case["integration"]["time_step_s"] = dt
    case["processes"][1]["parameters"].update(
        chamber_radius=radius, wall_eddy_diffusivity=eddy
    )
    recipe = json.dumps(case)
    output = tmp_path / "history"
    output.write_bytes(b"prior")
    with (
        patch.object(WallLossFactory, "get_builders") as wall,
        patch.object(CoagulationFactory, "get_builders") as brown,
    ):
        resolve_simulation(SOURCE, aerosol=chamber)
        with pytest.raises(ValueError, match="wall-loss"):
            resolve_simulation(recipe, aerosol=chamber)
        with pytest.raises(ValueError, match="wall-loss"):
            run_simulation(recipe, aerosol=chamber, output=output)
        wall.assert_not_called()
        brown.assert_not_called()
    assert output.read_bytes() == b"prior"


def test_wall_rate_limits(chamber):
    """Accept the float below the Euler limit and reject equality or above."""
    rates = np.full(150, np.nextafter(0.1, 0))
    with patch(
        "particula.recipes._chamber.get_spherical_wall_loss_coefficient_via_system_state",
        return_value=rates,
    ):
        resolve_simulation(SOURCE, aerosol=chamber)
        for rate in (np.nan, np.inf, -1.0, 0.1, np.nextafter(0.1, np.inf)):
            rates[-1] = rate
            with pytest.raises(ValueError, match="wall-loss"):
                resolve_simulation(SOURCE, aerosol=chamber)


def test_rounded_wall_limit_preserves_output(chamber, tmp_path):
    """At k dt = 1 the native (k N) dt can exceed N after coagulation."""
    state = initial()
    state.particles.population[0, -1] = 5
    save_aerosol(state, chamber)
    wall = par.dynamics.SphericalWallLossStrategy(
        wall_eddy_diffusivity=0.001,
        chamber_radius=0.3,
        distribution_type="discrete",
    )
    rate = wall.loss_coefficient(state.particles, 298.15, 101325.0).max()
    limit = 1 / rate
    if rate * limit < 1:
        limit = np.nextafter(limit, np.inf)
    case = json.loads(SOURCE)
    case["processes"][1]["parameters"]["chamber_radius"] = "0.3 m"
    case["integration"].update(steps=1, time_step_s=np.nextafter(limit, 0))
    resolve_simulation(json.dumps(case), aerosol=chamber)
    output = tmp_path / "history"
    output.write_bytes(b"prior")
    for dt in (limit, np.nextafter(limit, np.inf)):
        case["integration"]["time_step_s"] = dt
        source = json.dumps(case)
        with pytest.raises(ValueError, match="smaller integration.time_step_s"):
            resolve_simulation(source, aerosol=chamber)
        with pytest.raises(ValueError, match="smaller integration.time_step_s"):
            run_simulation(source, aerosol=chamber, output=output)
        assert output.read_bytes() == b"prior"


@pytest.mark.parametrize(
    "key", ["execution_id", "extra", "source_analysis_version"]
)
def test_chamber_source_identity_is_closed(short_history, key):
    """V2 histories cannot claim citation capture or legacy conversion."""
    metadata, arrays, _ = read_archive(short_history, kind="analysis")
    if key == "source_analysis_version":
        metadata[key] = 1
    else:
        metadata["source_identity"][key] = "unexpected"
    write_archive(
        short_history, kind="analysis", metadata=metadata, arrays=arrays
    )
    with pytest.raises(ValueError, match="chamber"):
        load_analysis(short_history)


def test_sample_volume_invariance(short_history, chamber, tmp_path):
    """Double counts and sampled volume at fixed chamber radius."""
    original = load_analysis(short_history)
    state = initial()
    state.particles.population[:] *= 2
    state.particles.volume[:] *= 2
    save_aerosol(state, chamber)
    recipe = json.loads(SOURCE)
    recipe["integration"]["steps"] = 7
    doubled = run_simulation(
        json.dumps(recipe), aerosol=chamber, output=tmp_path / "doubled"
    )
    assert doubled.arrays.keys() == original.arrays.keys()
    for name, values in original.arrays.items():
        factor = 2 if name in {"particle_population", "volume"} else 1
        assert_array_equal(doubled.arrays[name], values * factor)


@pytest.mark.parametrize(
    "fields",
    [
        ["volume"],
        ["particle_population"],
        ["particle_masses"],
        ["particle_population", "particle_masses"],
    ],
)
def test_airborne_field_subsets(chamber, tmp_path, fields):
    """Allow signed mass residuals and validate only available bin data."""
    path = _record_short(chamber, tmp_path, fields)
    metadata, arrays, _ = read_archive(path, kind="analysis")
    assert arrays["mass_closure_residual"][-1, 0, 0] < 0
    assert set(arrays) == set(fields) | {
        "time",
        "volume",
        "number_density",
        "particle_mass_density",
        "deposited_number_density",
        "deposited_mass_density",
        "mass_closure_residual",
    }
    for name in ("number_density", "particle_mass_density"):
        original = arrays[name][-1].copy()
        arrays[name][-1] = -original
        _rewrite_airborne(path, metadata, arrays)
        with pytest.raises(ValueError, match="nonnegative"):
            load_analysis(path)
        arrays[name][-1] = original


def _rewrite_airborne(path, metadata, arrays):
    """Keep the signed closure identity true even after changing mass."""
    mass = arrays["particle_mass_density"]
    arrays["mass_closure_residual"] = (
        mass + arrays["deposited_mass_density"] - mass[0]
    )
    write_archive(path, kind="analysis", metadata=metadata, arrays=arrays)


@pytest.mark.parametrize(
    "field", ["volume", "particle_population", "particle_masses"]
)
def test_sparse_mass_without_number(chamber, tmp_path, field):
    """A zero number density cannot carry positive airborne mass."""
    path = _record_short(chamber, tmp_path, [field])
    metadata, arrays, _ = read_archive(path, kind="analysis")
    arrays["number_density"][-1] = 0
    if "particle_population" in arrays:
        arrays["particle_population"][-1] = 0
    _rewrite_airborne(path, metadata, arrays)
    with pytest.raises(ValueError, match="zero number"):
        load_analysis(path)


@pytest.mark.parametrize("index,direction", [(0, 0.0), (-1, np.inf)])
def test_sparse_airborne_mass_bounds(chamber, tmp_path, index, direction):
    """Tolerate one rounding step at either endpoint but reject large errors."""
    path = _record_short(chamber, tmp_path, ["particle_masses"])
    metadata, arrays, _ = read_archive(path, kind="analysis")
    bound = (
        arrays["number_density"][-1, 0]
        * arrays["particle_masses"][0, 0, index, 0]
    )
    arrays["particle_mass_density"][-1] = np.nextafter(bound, direction)
    _rewrite_airborne(path, metadata, arrays)
    load_analysis(path)
    arrays["particle_mass_density"][-1] = bound * (0.9 if index == 0 else 1.1)
    _rewrite_airborne(path, metadata, arrays)
    with pytest.raises(ValueError, match="outside"):
        load_analysis(path)


def test_sparse_underflow(chamber, tmp_path):
    """Per-bin products can vanish even when the aggregate bound is positive."""
    state = initial()
    state.particles.population.fill(0)
    state.particles.population[0, :4] = 4e-304
    save_aerosol(state, chamber)
    path = _record_short(chamber, tmp_path, ["particle_masses"])
    arrays = load_analysis(path).arrays
    assert arrays["particle_mass_density"][0, 0, 0] == 0
    assert (
        arrays["number_density"][0, 0] * arrays["particle_masses"][0, 0, 0, 0]
        > 0
    )


@pytest.mark.parametrize("slots", [3, 1025, None])
def test_sparse_aerosol_metadata(chamber, tmp_path, slots):
    """Retain input size and gas-name constraints even without slot arrays."""
    path = _record_short(chamber, tmp_path, ["volume"])
    metadata, arrays, _ = read_archive(path, kind="analysis")
    if slots is None:
        metadata["science"]["gas_names"] = [" "]
    else:
        metadata["science"]["dimensions"]["slot"] = slots
    write_archive(path, kind="analysis", metadata=metadata, arrays=arrays)
    with pytest.raises(ValueError, match="aerosol"):
        load_analysis(path)


@pytest.mark.parametrize(
    "field,fields",
    [
        ("particle_population", ["particle_population"]),
        ("number_density", ["particle_population"]),
        ("particle_population", None),
        ("particle_mass_density", None),
        ("number_density", None),
    ],
)
def test_airborne_totals_must_match_bins(chamber, tmp_path, field, fields):
    """Reject a positive but inconsistent intermediate row."""
    path = _record_short(chamber, tmp_path, fields)
    metadata, arrays, _ = read_archive(path, kind="analysis")
    arrays[field][1] *= 0.9
    _rewrite_airborne(path, metadata, arrays)
    with pytest.raises(ValueError, match="disagree"):
        load_analysis(path)


@pytest.mark.parametrize("factor", [-1, 0, 1.01, 2])
def test_fixed_mass_grid_without_counts(chamber, tmp_path, factor):
    """Require positive, increasing and time-invariant bin masses."""
    path = _record_short(chamber, tmp_path, ["particle_masses"])
    metadata, arrays, _ = read_archive(path, kind="analysis")
    masses = arrays["particle_masses"]
    if factor == 1.01:
        masses[-1] *= factor
    else:
        masses[:, 0, 0, 0] *= factor
    _rewrite_airborne(path, metadata, arrays)
    with pytest.raises(ValueError, match="mass grid"):
        load_analysis(path)


@pytest.mark.parametrize("index", [0, 1])
def test_distribution_error_path(index, tmp_path):
    """Qualify the offending process for v2 while preserving v1 errors."""
    case = json.loads(SOURCE)
    case["processes"][index]["parameters"]["distribution_type"] = (
        "continuous_pdf"
    )
    with pytest.raises(ValueError) as error:
        resolve_simulation(json.dumps(case), aerosol=tmp_path / "missing")
    message = "parameters.distribution_type must be discrete"
    assert str(error.value) == f"processes[{index}].{message}"
    if index == 0:
        case["schema_version"] = "1"
        case["processes"].pop()
        with pytest.raises(ValueError) as error:
            resolve_simulation(json.dumps(case), aerosol=tmp_path / "missing")
        assert str(error.value) == message
