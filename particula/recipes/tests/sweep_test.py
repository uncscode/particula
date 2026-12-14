"""Stable case identities, resource bounds and standalone replay."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from particula.recipes import (
    expand_sweep,
    resolve_simulation,
    run_simulation,
    save_aerosol,
    sweep_schema,
)
from particula.recipes.tests.isothermal_test import WATER, water_box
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
