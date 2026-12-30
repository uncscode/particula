"""Registered histogram behavior over native, pinned v2 histories."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from particula import citations
from particula.execution.archive import read_archive, write_archive
from particula.recipes import (
    analysis_catalog,
    analysis_schema,
    run_analysis,
    run_simulation,
    save_aerosol,
)
from particula.recipes.tests.brownian_test import RECIPE, _initial
from particula.recipes.tests.isothermal_test import WATER, water_box

TEMPLATE = (
    Path(__file__).parents[1] / "fixtures" / "histogram.json"
).read_bytes()


def request_for(path, **changes):
    """Pin the actual file bytes, independently of the reader."""
    config = json.loads(TEMPLATE)
    config["parent_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.dumps({**config, **changes})


def test_rebin_one_parent(tmp_path):
    """Check full and partial integrals against original Brownian counts."""
    binding, parent = tmp_path / "box", tmp_path / "history"
    save_aerosol(_initial(0.25), binding)
    result = run_simulation(RECIPE, aerosol=binding, output=parent)
    original = parent.read_bytes()
    a = result.arrays
    # Take radii independently from the tutorial's fixed input grid.
    grid = np.logspace(-8, -5, 150)
    assert np.any(a["particle_population"][-1] != a["particle_population"][0])
    density = a["particle_population"][-1, 0] / 0.25
    ids = set()
    with patch("particula.recipes.simulation._build_process") as build:
        for lower, upper in [(9e-9, 1.1e-5), (6e-8, 1.7e-7)]:
            covered = density[(grid >= lower) & (grid <= upper)].sum()
            for n in (32, 64):
                edges = np.geomspace(lower, upper, n + 1)
                source = request_for(
                    parent, time_row=10, radius_edges=edges.tolist()
                )
                hist = run_analysis(source, parent=parent)
                assert hist.time_s == 10 and hist.time_row == 10
                assert hist.radius_edges_m == tuple(edges)
                assert (
                    hist.parent_sha256 == hashlib.sha256(original).hexdigest()
                )
                ids.add(hist.sha256)
                expected = [
                    density[(grid >= lo) & (grid < hi)].sum()
                    for lo, hi in zip(edges[:-1], edges[1:], strict=True)
                ]
                np.testing.assert_allclose(
                    hist.number_density_m3, expected, rtol=2e-15, atol=0
                )
                np.testing.assert_allclose(
                    sum(hist.number_density_m3), covered, rtol=2e-15, atol=0
                )
                if lower < grid[0]:
                    np.testing.assert_allclose(
                        covered, a["number_density"][-1, 0], rtol=2e-15, atol=0
                    )
                else:
                    assert 0 < covered < a["number_density"][-1, 0]
        build.assert_not_called()
    assert len(ids) == 4
    assert parent.read_bytes() == original


@pytest.fixture
def water_parent(tmp_path):
    """Keep every raw field and record changes of size at fixed count."""
    path = tmp_path / "water.analysis"
    save_aerosol(water_box(), tmp_path / "box")
    run_simulation(WATER, aerosol=tmp_path / "box", output=path)
    return path


def test_histogram_evidence_excludes_parent_and_verification(water_parent):
    """Separate a requested analysis from remote integrity replay."""
    from particula.remote._evidence import verify_science

    request = request_for(water_parent, time_row=0)
    with citations.collect() as analysis:
        result = run_analysis(request, parent=water_parent)
    assert analysis.cite().snapshots()[0].data()["observed"] == [
        "analysis.size_histogram"
    ]

    attempt = water_parent.parent
    water_parent.rename(attempt / "parent.analysis")
    (attempt / "work").mkdir()
    (attempt / "work" / "histogram.json").write_text(
        json.dumps({"schema_version": "1", **asdict(result)})
    )
    run = {
        "job": {"kind": "analysis", "analysis": json.loads(request)},
        "scientific_sha256": result.sha256,
    }
    with citations.collect() as replay:
        verify_science(run, attempt)
        with pytest.raises(ValueError, match="time_row"):
            bad = request_for(attempt / "parent.analysis", time_row=5)
            run_analysis(bad, parent=attempt / "parent.analysis")
    assert not replay.cite().snapshots()


def test_edges_and_time(water_parent):
    """Include first and last radii and assign interior ties to the right."""
    radii = water_box().particles.radii[0]
    source = request_for(water_parent, time_row=0, radius_edges=radii.tolist())
    initial = run_analysis(source, parent=water_parent)
    assert initial.number_density_m3 == (1e9, 2e9, 7e9)
    final = run_analysis(
        request_for(water_parent, radius_edges=radii.tolist()),
        parent=water_parent,
    )
    assert final.time_s == 0.002
    assert final.number_density_m3 == (1e9, 2e9, 3e9)
    assert final.sha256 != initial.sha256
    assert run_analysis(
        request_for(water_parent, radius_edges=[0, 1e-9]), parent=water_parent
    ).number_density_m3 == (0.0,)
    with pytest.raises(ValueError, match="time_row"):
        run_analysis(request_for(water_parent, time_row=5), parent=water_parent)
    water_parent.write_bytes(b"changed")
    with pytest.raises(ValueError, match="parent_sha256"):
        run_analysis(source, parent=water_parent)


def test_totals_only(tmp_path, binding):
    """Totals alone cannot identify the size distribution."""
    config = json.loads(RECIPE)
    config["observations"]["fields"] = [
        "number_density",
        "particle_mass_density",
    ]
    parent = tmp_path / "history"
    run_simulation(json.dumps(config), aerosol=binding, output=parent)
    with pytest.raises(ValueError, match="slot histories"):
        run_analysis(request_for(parent), parent=parent)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("science.material_density_kg_m3", [-1.0]),
        ("science.material_density_kg_m3", ["1000"]),
        ("science.gas_names", ["water", "air"]),
        ("science.population_storage", "density"),
        ("science.distribution_type", "particle_resolved"),
        ("science.observables.volume.unit", "L"),
        ("science.observables.particle_population.unit", "m^-3"),
        (
            "science.observables.particle_masses.axes",
            ["time", "box", "material", "slot"],
        ),
        ("numerical_settings.backend", "cuda"),
        ("configuration.kind", "other"),
        ("source_identity.simulation_sha256", "0" * 64),
        ("source_analysis_version", 1),
        ("arrays.particle_masses", -1.0),
        ("arrays.particle_population", -1.0),
        ("arrays.number_density", 1.0),
        ("arrays.particle_mass_density", 1.0),
        ("arrays.volume", 0.0),
        ("arrays.time", 5.0),
    ],
)
def test_reject_incompatible_history(water_parent, path, value):
    """Even a newly pinned archive must satisfy the simulation contract."""
    meta, arrays, _ = read_archive(water_parent, kind="analysis")
    if path.startswith("arrays."):
        arrays[path.split(".")[1]][-1] = value
    else:
        *keys, last = path.split(".")
        node = meta
        for key in keys:
            node = node[key]
        node[last] = value
    write_archive(water_parent, kind="analysis", metadata=meta, arrays=arrays)
    with patch("numpy.bincount") as bin_counts:
        with pytest.raises(ValueError):
            run_analysis(request_for(water_parent), parent=water_parent)
        bin_counts.assert_not_called()


INVALID = [
    {"radius_units": "nm"},
    {"radius_edges": [1]},
    {"radius_edges": [0, 0]},
    {"radius_edges": [-1, 1]},
    {"radius_edges": [0, True]},
    {"radius_edges": list(range(4098))},
    {"time_row": True},
    {"time_row": -1},
    {"time_row": 1.2},
    {"parent_sha256": "short"},
    {"operation": "eval"},
    {"version": "2"},
    {"kind": "simulation"},
    {"parameters": {}},
    {"steps": 1},
]


def test_discovery_and_base_rejections(tmp_path):
    """Closed operation parameters fail before reading the parent."""
    (entry,) = analysis_catalog()
    assert entry["fields"]["particle_population"]["unit"] == "count"
    assert entry["schema"] == analysis_schema()
    for change in [
        *INVALID,
        {"radius_edges": [2, 1]},
        {"radius_edges": [0, np.inf]},
    ]:
        with pytest.raises(ValueError):
            run_analysis(
                json.dumps({**json.loads(TEMPLATE), **change}),
                parent=tmp_path / "absent",
            )


def test_schema():
    """The optional validator recognizes the installed template and bounds."""
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = analysis_schema()
    validator.check_schema(schema)
    check = validator(schema)
    check.validate(json.loads(TEMPLATE))
    for change in INVALID:
        assert not check.is_valid({**json.loads(TEMPLATE), **change})


def test_positive_row_before_complete_evaporation(tmp_path):
    """Later evaporation does not erase a measurable initial population."""
    box = water_box(ratio=0.0)
    binding, parent = tmp_path / "box", tmp_path / "history"
    save_aerosol(box, binding)
    config = json.loads(WATER)
    config["integration"].update(time_step_s=0.01, steps=1)
    arrays = run_simulation(
        json.dumps(config), aerosol=binding, output=parent
    ).arrays
    assert np.all(arrays["particle_masses"][0] > 0)
    assert np.all(arrays["particle_masses"][1] == 0)
    liquid = np.sum(box.particles.population * box.particles.masses[..., 0])
    vapor = arrays["gas_concentration"][1, 0, 1] * box.particles.volume[0]
    np.testing.assert_allclose(vapor, liquid, rtol=2e-15, atol=0)
    initial = run_analysis(request_for(parent, time_row=0), parent=parent)
    expected = box.particles.population.sum() / box.particles.volume[0]
    assert sum(initial.number_density_m3) == expected == 1e10
    with pytest.raises(ValueError, match="radius"):
        run_analysis(request_for(parent, time_row=1), parent=parent)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_invalid_mass_outside_selected_row(water_parent, value):
    """An unselected water row still requires finite nonnegative masses."""
    meta, arrays, _ = read_archive(water_parent, kind="analysis")
    arrays["particle_masses"][-1, 0, 0, 0] = value
    write_archive(water_parent, kind="analysis", metadata=meta, arrays=arrays)
    with pytest.raises(ValueError, match="mass|finite"):
        run_analysis(request_for(water_parent, time_row=0), parent=water_parent)


@pytest.mark.parametrize("water", [True, False])
@pytest.mark.parametrize("mass", [0.0, 5e-324])
def test_positive_radius_required_outside_selected_row(tmp_path, water, mass):
    """A positive mass can still give zero radius in the original grid."""
    path, parent = tmp_path / "input", tmp_path / "history"
    save_aerosol(water_box() if water else _initial(0.25), path)
    run_simulation(WATER if water else RECIPE, aerosol=path, output=parent)
    meta, arrays, _ = read_archive(parent, kind="analysis")
    arrays["particle_masses"][0 if water else -1, 0, 0, 0] = mass
    write_archive(parent, kind="analysis", metadata=meta, arrays=arrays)
    with pytest.raises(ValueError, match="mass|radius"):
        run_analysis(request_for(parent, time_row=1), parent=parent)


@pytest.mark.parametrize("field", ["times", "molar_mass"])
def test_reject_boolean_provenance(tmp_path, binding, field):
    """Even a rehashed history cannot substitute booleans for numbers."""
    config = json.loads(RECIPE)
    config["integration"].update(steps=1, time_step_s=1)
    parent = tmp_path / "history"
    run_simulation(json.dumps(config), aerosol=binding, output=parent)
    meta, arrays, _ = read_archive(parent, kind="analysis")
    if field == "times":
        resolved = meta["configuration"]
        resolved["observations"]["times_s"] = [False, True]
        meta["source_identity"]["simulation_sha256"] = hashlib.sha256(
            json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    else:
        meta["science"]["gas_molar_mass_kg_mol"][0] = True
    write_archive(parent, kind="analysis", metadata=meta, arrays=arrays)
    with pytest.raises(ValueError):
        run_analysis(request_for(parent, time_row=1), parent=parent)


@pytest.mark.parametrize("row", [0, 2])
def test_reject_recorded_water_regrowth(water_parent, row):
    """A depleted populated bin cannot later regain liquid in this profile."""
    meta, arrays, _ = read_archive(water_parent, kind="analysis")
    arrays["particle_masses"][1, 0, 0, 0] = 0
    write_archive(water_parent, kind="analysis", metadata=meta, arrays=arrays)
    with pytest.raises(ValueError, match="depleted"):
        run_analysis(
            request_for(water_parent, time_row=row), parent=water_parent
        )


def test_reject_nonfinal_depletion_without_visible_regrowth(water_parent):
    """Two dry samples prove stepping continued after complete evaporation."""
    meta, arrays, _ = read_archive(water_parent, kind="analysis")
    arrays["particle_masses"][-2:, 0, 0, 0] = 0
    write_archive(water_parent, kind="analysis", metadata=meta, arrays=arrays)
    with pytest.raises(ValueError, match="depleted"):
        run_analysis(request_for(water_parent, time_row=0), parent=water_parent)


@pytest.mark.parametrize("row", [0, 3])
def test_reject_water_population_gap(tmp_path, row):
    """An empty intervening sample cannot hide regrowth from either wet row."""
    binding, parent = tmp_path / "box", tmp_path / "history"
    save_aerosol(water_box(), binding)
    config = json.loads(WATER)
    config["observations"]["fields"] = [
        "particle_population",
        "particle_masses",
        "volume",
    ]
    run_simulation(json.dumps(config), aerosol=binding, output=parent)
    meta, arrays, _ = read_archive(parent, kind="analysis")
    arrays["particle_masses"][1:3, 0, 0, 0] = 0
    arrays["particle_population"][2, 0, 0] = 0
    write_archive(parent, kind="analysis", metadata=meta, arrays=arrays)
    with pytest.raises(ValueError, match="population"):
        run_analysis(request_for(parent, time_row=row), parent=parent)


def test_reject_water_population_redistribution(water_parent):
    """Keeping the total count fixed does not permit swapping bin counts."""
    meta, arrays, _ = read_archive(water_parent, kind="analysis")
    counts = arrays["particle_population"][2, 0]
    counts[0], counts[1] = counts[1], counts[0]
    write_archive(water_parent, kind="analysis", metadata=meta, arrays=arrays)
    with pytest.raises(ValueError, match="population"):
        run_analysis(request_for(water_parent, time_row=0), parent=water_parent)


def test_empty_water_bin_stays_empty(tmp_path):
    """A permanently empty bin contributes zero to the observed population."""
    binding, parent = tmp_path / "box", tmp_path / "history"
    box = water_box()
    box.particles.population[0, 0] = 0
    save_aerosol(box, binding)
    result = run_simulation(WATER, aerosol=binding, output=parent)
    assert np.all(result.arrays["particle_population"][:, 0, 0] == 0)
    hist = run_analysis(request_for(parent, time_row=3), parent=parent)
    assert hist.number_density_m3 == (2e9, 7e9)
