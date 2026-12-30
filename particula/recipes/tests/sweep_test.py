"""Stable case identities, resource bounds and standalone replay."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import particula as par
from particula.execution.archive import read_archive, write_archive
from particula.recipes import (
    expand_sweep,
    resolve_simulation,
    run_analysis,
    run_simulation,
    save_aerosol,
    sweep_schema,
)
from particula.recipes.tests.analysis_test import request_for
from particula.recipes.tests.isothermal_test import WATER, direct, water_box
from particula.recipes.tests.simulation_test import RECIPE

MATRIX = (Path(__file__).parents[1] / "fixtures" / "sweep.json").read_bytes()


def brownian():
    """Use the original simulation vector with explicit row units."""
    return {
        "schema_version": "1",
        "kind": "sweep",
        "root_seed": 0,
        "base": json.loads(RECIPE),
        "rows": [{"time_step": 0.1, "time_step_units": "s", "steps": 100}],
    }


def test_two_cases(tmp_path):
    """Replay both rows against independently specified standalone science."""
    binding = tmp_path / "input"
    save_aerosol(water_box(), binding)
    with patch("particula.recipes.simulation._build_process") as build:
        sweep = expand_sweep(
            MATRIX, aerosol=binding, max_cases=2, max_output_bytes=1120
        )
        build.assert_not_called()
    assert sweep.output_bytes == 1120
    assert len({case.seed for case in sweep.cases}) == 2
    gains = []
    for case, diffusion in zip(sweep.cases, [2.5e-5, 2e-5], strict=True):
        standalone = json.loads(WATER)
        standalone["processes"][0]["parameters"]["diffusion_coefficient"] = (
            diffusion
        )
        source = json.dumps(standalone)
        plan = resolve_simulation(source, aerosol=binding)
        assert plan.sha256 == case.simulation_sha256
        assert plan.output_bytes == case.output_bytes
        assert json.loads(case.recipe_json)["integration"]["root_seed"] is None
        expected = run_simulation(
            source, aerosol=binding, output=tmp_path / "direct"
        )
        actual = run_simulation(
            case.recipe_json,
            aerosol=binding,
            output=tmp_path / case.case_id,
            expected_sha256=case.simulation_sha256,
        )
        assert expected.metadata == actual.metadata
        for name, array in expected.arrays.items():
            np.testing.assert_array_equal(actual.arrays[name], array)
        mass = actual.arrays["particle_mass_density"][:, 0, 0]
        gains.append(mass[-1] - mass[0])
    assert gains[0] > gains[1] > 0
    path = tmp_path / "matrix"
    matrix = json.loads(MATRIX)
    matrix["rows"].reverse()
    path.write_text(json.dumps(matrix, sort_keys=True))
    assert (
        expand_sweep(path.read_bytes(), aerosol=binding).cases
        == sweep.cases[::-1]
    )
    save_aerosol(water_box(volume=2.0), binding)
    assert (
        expand_sweep(MATRIX, aerosol=binding).cases[0].case_id
        != sweep.cases[0].case_id
    )
    with pytest.raises(ValueError, match="expected_sha256"):
        run_simulation(
            case.recipe_json,
            aerosol=binding,
            output=tmp_path / "stale",
            expected_sha256=case.simulation_sha256,
        )
    assert not (tmp_path / "stale").exists()


def test_row_schedule_override(tmp_path):
    """Override both integration controls and replay at matched physical times."""
    binding = tmp_path / "input"
    save_aerosol(water_box(), binding)
    matrix = json.loads(MATRIX)
    matrix["base"]["observations"]["every_steps"] = 10
    matrix["rows"] = [{"time_step": 5e-5, "time_step_units": "s", "steps": 40}]
    (case,) = expand_sweep(json.dumps(matrix), aerosol=binding).cases
    result = run_simulation(
        case.recipe_json,
        aerosol=binding,
        output=tmp_path / "history",
        expected_sha256=case.simulation_sha256,
    )
    # The base also ends at 2 ms. A final timestamp alone misses a replay
    # with the original 20 steps instead of the requested 40 half steps.
    masses, gases = direct(refinement=2)
    np.testing.assert_array_equal(result.arrays["time"], np.arange(5) * 0.0005)
    np.testing.assert_array_equal(result.arrays["particle_masses"], masses)
    np.testing.assert_array_equal(result.arrays["gas_concentration"], gases)


def test_seed_vector(binding):
    """Changing matrix seed changes the assignment, never deterministic physics."""
    matrix = brownian()
    (case,) = expand_sweep(json.dumps(matrix), aerosol=binding).cases
    assert (
        case.simulation_sha256
        == resolve_simulation(RECIPE, aerosol=binding).sha256
    )
    assert (
        case.case_id
        == "14af356c2104656e89c9d62120f6a4df0d3aee7e9c4a0876a4a3a91dfa1eb062"
    )
    assert case.seed == 1490468740209599854
    del matrix["base"]["processes"][0]["algorithm_mode"]
    assert expand_sweep(json.dumps(matrix), aerosol=binding).cases == (case,)
    matrix["root_seed"] = 2**32 - 1
    (other,) = expand_sweep(json.dumps(matrix), aerosol=binding).cases
    assert other.seed != case.seed and other.case_id != case.case_id
    assert other.simulation_sha256 == case.simulation_sha256


def invalid():
    """Common structural negatives for the built-in and optional validators."""
    base = brownian()
    for seed in (None, -1, 2**32, True, 1.2):
        yield dict(base, root_seed=seed)
    for rows in ([], base["rows"] * 257, base["rows"] * 2):
        yield dict(base, rows=rows)
    for key, value in (
        ("time_step_units", "ms"),
        ("time_step", 0),
        ("steps", 1.5),
        ("steps_units", "1"),
        ("callback", "exec"),
        ("diffusion_coefficient", 2e-5),
    ):
        yield dict(base, rows=[{**base["rows"][0], key: value}])
    yield dict(base, schema_version="2")
    yield dict(base, kind="simulation")
    yield dict(base, base={**base["base"], "execution_mode": "warp_prepared"})
    for key in ("diffusion_coefficient", "diffusion_coefficient_units"):
        matrix = json.loads(MATRIX)
        del matrix["rows"][0][key]
        yield matrix


def test_rejections(binding):
    """An invalid row or limit fails the whole matrix before any execution."""
    for matrix in invalid():
        with pytest.raises(ValueError):
            expand_sweep(json.dumps(matrix), aerosol=binding)
    matrix = brownian()
    matrix["rows"].append(dict(matrix["rows"][0], steps=5))
    source = json.dumps(matrix)
    assert expand_sweep(source, aerosol=binding).output_bytes == 13 * 12 * 8
    for kwargs in (
        {"max_cases": 1},
        {"max_cases": True},
        {"max_output_bytes": 13 * 12 * 8 - 1},
        {"max_output_bytes": 2**29},
    ):
        with pytest.raises(ValueError):
            expand_sweep(source, aerosol=binding, **kwargs)
    for malformed in (
        source.replace('"steps": 5', '"steps": 5.00000000000000001'),
        source.replace('"root_seed": 0', '"root_seed": 0, "root_seed": 1'),
        source.replace('"time_step": 0.1', '"time_step": 1e400'),
    ):
        with pytest.raises(ValueError):
            expand_sweep(malformed, aerosol=binding)


def test_optional_schema():
    """Use the same corpus with the installed JSON Schema."""
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = sweep_schema()
    validator.check_schema(schema)
    check = validator(schema)
    check.validate(json.loads(MATRIX))
    check.validate(brownian())
    for matrix in invalid():
        assert not check.is_valid(matrix)


@pytest.mark.parametrize("count", [63, 127])
def test_unicode_replay_and_pinned_histogram(tmp_path, count):
    """Keep Unicode replay compact while preserving canonical hash bytes."""
    names = ["𝑁" * 127 + chr(0x20000 + i) for i in range(count)] + ["water"]
    state = water_box()
    box = par.Aerosol(
        particles=state.particles,
        gas=par.gas.GasData(
            name=names,
            molar_mass=np.array([0.029] * count + [0.01801528]),
            concentration=np.array(
                [[0.01] * count + [state.gas.concentration[0, 1]]]
            ),
            partitioning=np.array([False] * count + [True]),
        ),
        environment=par.gas.EnvironmentData(
            [298.15], [101325.0], [[0.0] * count + [1.02]]
        ),
    )
    binding = tmp_path / "input"
    save_aerosol(box, binding)
    base = json.loads(WATER)
    base["processes"][0]["parameters"].update(
        gas_names=names, water_gas_index=count
    )
    base["integration"]["steps"] = 1
    matrix = json.loads(MATRIX)
    matrix.update(
        base=base, rows=[dict(time_step=1e-4, time_step_units="s", steps=1)]
    )
    source = json.dumps(base, ensure_ascii=False)
    sweep = json.dumps(matrix, ensure_ascii=False)
    if count == 63:
        source, sweep = source.encode(), sweep.encode()
    assert max(len(source), len(sweep)) < 65536
    direct = tmp_path / "direct"
    expected = run_simulation(source, aerosol=binding, output=direct)
    canonical = json.dumps(
        expected.metadata["configuration"],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    assert len(canonical) > 65536
    digest = hashlib.sha256(canonical).hexdigest()
    assert digest == expected.metadata["source_identity"]["simulation_sha256"]

    (case,) = expand_sweep(sweep, aerosol=binding).cases
    assert case.simulation_sha256 == digest
    assert names[0] in case.recipe_json
    path = tmp_path / "case.json"
    path.write_text(case.recipe_json, encoding="utf-8")
    if count == 127:
        assert len(case.recipe_json) < 65536 < path.stat().st_size
        with pytest.raises(ValueError, match="65536"):
            resolve_simulation(path.read_bytes(), aerosol=binding)
    replay = tmp_path / "replay"
    actual = run_simulation(
        path.read_text(encoding="utf-8") if count == 127 else path.read_bytes(),
        aerosol=binding,
        output=replay,
        expected_sha256=digest,
    )
    assert actual.metadata == expected.metadata
    for name, values in expected.arrays.items():
        np.testing.assert_array_equal(actual.arrays[name], values)
    for parent in (direct, replay):
        hist = run_analysis(request_for(parent, time_row=1), parent=parent)
        assert hist.number_density_m3 == (3e9, 7e9)

    # Equivalent ASCII-escaped *external* documents are still too large.
    with pytest.raises(ValueError, match="65536"):
        resolve_simulation(json.dumps(base), aerosol=binding)
    with pytest.raises(ValueError, match="65536"):
        expand_sweep(json.dumps(matrix).encode(), aerosol=binding)
    with pytest.raises(ValueError, match="65536"):
        run_analysis(
            request_for(direct, time_row=1).ljust(65537), parent=direct
        )

    # A matching digest cannot authorize invalid archived process settings.
    meta, arrays, _ = read_archive(direct, kind="analysis")
    config = meta["configuration"]
    config["processes"][0]["parameters"]["update_gases"] = False
    meta["source_identity"]["simulation_sha256"] = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    write_archive(direct, kind="analysis", metadata=meta, arrays=arrays)
    with pytest.raises(ValueError, match="update_gases"):
        run_analysis(request_for(direct, time_row=1), parent=direct)


@pytest.mark.parametrize("invalid", ["inert", 0.0, np.inf, np.nan])
def test_water_preflight_before_build(tmp_path, monkeypatch, invalid):
    """Reject partial pressure overflow and invalid transport in one bin."""
    box = water_box()
    if invalid == "inert":
        box.gas.concentration[0, 0] = 1e305
        message = "gas partial pressure out of range"
    else:
        message = "invalid water transport"
        # At fixed diffusivity, low pressure no longer overflows Kn².
        # Inject the invalid coefficient directly at the preflight boundary.
        monkeypatch.setattr(
            "particula.recipes._condensation.get_first_order_mass_transport_k",
            lambda *args: np.array([1e-10, invalid, 1e-10, 1e-10]),
        )
    binding = tmp_path / "input"
    save_aerosol(box, binding)
    original = binding.read_bytes()
    with patch.object(
        par.dynamics.CondensationFactory, "get_strategy"
    ) as build:
        for resolve, source in (
            (resolve_simulation, WATER),
            (expand_sweep, MATRIX),
        ):
            with pytest.raises(ValueError, match=message):
                resolve(source, aerosol=binding)
        build.assert_not_called()
    assert binding.read_bytes() == original


def test_water_preflight_at_fixed_diffusivity(tmp_path):
    """Pressure alone cannot change transport, even at the old overflow case."""
    box = water_box()
    binding = tmp_path / "input"
    histories = []
    for pressure in (101325.0, 1e-300):  # Numerical stress, not a physical box.
        box.environment.pressure[0] = pressure
        save_aerosol(box, binding)
        original = binding.read_bytes()
        plan = resolve_simulation(WATER, aerosol=binding)
        sweep = expand_sweep(MATRIX, aerosol=binding)
        assert sweep.cases[0].simulation_sha256 == plan.sha256
        result = run_simulation(
            WATER, aerosol=binding, output=tmp_path / f"output-{pressure}"
        )
        histories.append(result.arrays)
        assert binding.read_bytes() == original
    for field in ("particle_masses", "gas_concentration"):
        assert not np.array_equal(
            histories[0][field][0], histories[0][field][-1]
        )
        np.testing.assert_array_equal(histories[0][field], histories[1][field])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("time_step_units", "ms"),
        ("time_step", 0),
        ("steps", 1.5),
        ("diffusion_coefficient", 0.0),
        ("diffusion_coefficient_units", "cm^2/s"),
    ],
)
def test_last_row_precedes_missing_binding(tmp_path, key, value):
    """An invalid final row rejects the matrix before any aerosol access."""
    matrix = json.loads(MATRIX)
    matrix["rows"][-1][key] = value
    with pytest.raises(ValueError, match=key):
        expand_sweep(json.dumps(matrix), aerosol=tmp_path / "absent")


def test_escape_surrogate_and_preserve_unicode(tmp_path):
    """Keep isolated surrogate escapes writable without expanding valid text."""
    state = water_box()
    state.gas.name[0] = "𝑁air\ud800"
    binding = tmp_path / "input"
    save_aerosol(state, binding)
    matrix = json.loads(MATRIX)
    matrix["base"]["processes"][0]["parameters"]["gas_names"] = state.gas.name
    source = json.dumps(matrix)
    case = expand_sweep(source, aerosol=binding).cases[0]
    assert "𝑁air\\ud800" in case.recipe_json
    path = tmp_path / "case.json"
    path.write_text(case.recipe_json, encoding="utf-8")
    direct = resolve_simulation(json.dumps(matrix["base"]), aerosol=binding)
    assert resolve_simulation(path.read_bytes(), aerosol=binding) == direct
    assert case.simulation_sha256 == direct.sha256


def test_replay_size_before_binding(tmp_path):
    """A short Python string may need too many escaped source characters."""
    matrix = json.loads(MATRIX)
    matrix["base"]["processes"][0]["parameters"]["gas_names"] = [
        "\ud800" * 120 + str(i) for i in range(100)
    ]
    source = json.dumps(matrix, ensure_ascii=False)
    assert len(source) < 65536
    with pytest.raises(ValueError, match="simulation text limit"):
        expand_sweep(source, aerosol=tmp_path / "absent")
