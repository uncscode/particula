"""Time, ownership and atomic continuation of synthetic gas targets."""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog import ChemistryCatalog, gas_box
from particula.dynamics.chemistry.catalog.closed_box import BoxInputError
from particula.dynamics.chemistry.catalog.gas_box import run_gas_box
from particula.dynamics.chemistry.process import ChemistrySolver


@pytest.fixture
def case(tmp_path):
    """Bind a tiny local WACCM-style reaction with a stepped NO target."""
    source = tmp_path / "source"
    source.write_text(
        "Reactions\n[t] NO + O3 -> NO2 + O2 ; 3e-12,-1500\nEnd Reactions\n"
    )
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = catalog.import_file("waccm", source, release="1", mechanism="test")
    lock = tmp_path / "study.lock"
    catalog.export([sid], lock, target="lock")
    inputs = dict(
        format="particula.closed-gas-inputs/1",
        temperature_K=300,
        duration_s=10,
        pressure_Pa=92000,
        units="mol/m^3",
        provenance="Synthetic test",
        columns=[
            dict(
                name=name,
                initial=value,
                molar_mass_kg_per_mol=mass,
                saturation_ratio=0,
            )
            for name, mass, value in (
                ("O2", 0.031998, 0),
                ("NO", 0.030006, 1e-6),
                ("O3", 0.047997, 1e-6),
                ("NO2", 0.046005, 0),
            )
        ],
    )
    forcing = dict(
        format="particula.gas-targets/1",
        origin_utc="2025-01-01T00:00:00Z",
        units="mol/m^3",
        times_s=[0, 2, 7, 10],
        targets={
            "NO": dict(
                source="model",
                provenance="Synthetic step",
                interpolation="previous",
                max_gap_s=5,
                values=[1e-6, 2e-6, 0, 1e-6],
                qc=[0] * 4,
            )
        },
    )
    return dict(lock_path=lock, inputs=inputs, forcing=forcing, volume_m3=3)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("origin_utc", "2025-01-01"),
        ("origin_utc", "2025-02-30T12:00:00Z"),
        ("units", "ppm"),
        ("units", "kg/m^3"),
        ("format", "unknown"),
        ("times_s", [0, 2, 2, 10]),
        ("times_s", [0, 7, 2, 10]),
        ("times_s", [1, 2, 7, 10]),
        ("times_s", [0, 2, 7, 9]),
        ("times_s", [0, 2, 7, 11]),
        ("times_s", [0, 2, np.nan, 10]),
        ("times_s", np.ma.array([0, 2, 7, 10], mask=[0, 0, 1, 0])),
        ("targets", {}),
        ("targets", {"inert": {}}),
        ("source", "flux"),
        ("provenance", "  "),
        ("interpolation", "nearest"),
        ("max_gap_s", 4),
        ("max_gap_s", None),
        ("max_gap_s", np.inf),
        ("qc", [0, 0, 0, 1]),
        ("qc", [0, 0, 0, False]),
        ("qc", [0, 0, 0]),
        ("qc", [0, 0, 0, np.ma.masked]),
        ("values", [1e-6, 2e-6, 0]),
        ("values", [0, 0, 0, 0]),
        ("values", [1e-6, 0, 0, -1]),
        ("values", [1e-6, 0, 0, np.inf]),
        ("values", [1e-6, 0, 0, np.nan]),
        ("values", [1e-6, 0, 0, None]),
        ("values", [1e-6, 0, 0, "0"]),
        ("values", [1e-6, 0, 0, True]),
        ("values", [1e-6, 0, 0, 5e-324]),
        ("values", np.ma.array([1e-6, 0, 0, 1], mask=[0, 0, 0, 1])),
        ("values", np.ones((4, 1))),
        ("values", [1e-6, 0, 0, np.ma.masked]),
        ("values", [1e-6, 0, 0, 1e308]),
    ],
)
def test_reject_before_trials(case, key, bad, monkeypatch):
    """Even invalid samples beyond the first requested stop fail upfront."""
    forcing = case["forcing"]
    row = forcing if key in forcing else forcing["targets"]["NO"]
    row[key] = bad
    before = copy.deepcopy(case["inputs"])
    monkeypatch.setattr(
        gas_box,
        "_integrate_gas_extents",
        lambda *args, **kwargs: pytest.fail("started trials"),
    )
    with pytest.raises(BoxInputError):
        run_gas_box(**case, until_s=1)
    assert case["inputs"] == before


@pytest.mark.parametrize(
    "key",
    ["source", "provenance", "values", "qc", "interpolation", "max_gap_s"],
)
def test_missing_fields(case, key):
    """Require each source choice, even for a constant history."""
    del case["forcing"]["targets"]["NO"][key]
    with pytest.raises(BoxInputError, match=key):
        run_gas_box(**case)


@pytest.mark.parametrize(
    "override",
    [
        dict(prescribed=["NO"]),
        dict(backend="cuda"),
        dict(backend="warp"),
        dict(solver=ChemistrySolver(method="ros3")),
        dict(until_s=0),
        dict(until_s=11),
        dict(until_s=np.ma.masked),
        dict(forcing=None, until_s=5),
        dict(forcing=None, checkpoint={}),
    ],
)
def test_invalid_options(case, override):
    """No backend fallback, implicit continuation or competing owner."""
    with pytest.raises(BoxInputError):
        run_gas_box(**(case | override))


def test_file(case, tmp_path):
    """Reject duplicate names, underflow and hidden flux fields."""
    path = tmp_path / "targets.json"
    text = json.dumps(case["forcing"])
    for invalid in (
        text.replace('"NO":', '"NO": {}, "NO":'),
        text.replace("1e-06", "1e-600"),
    ):
        path.write_text(invalid)
        with pytest.raises(BoxInputError):
            run_gas_box(**(case | dict(forcing=path)))
    case["forcing"]["targets"]["NO"]["emission"] = 0
    with pytest.raises(BoxInputError, match="emission"):
        run_gas_box(**case)


def test_stage_sides_and_restart(case):
    """Incoming k4 sees the old value. Outgoing k1 sees the jump once."""
    case["solver"] = ChemistrySolver(first_step=10, max_step=10, atol=1)
    case["prescribed"] = ["O3"]
    full = run_gas_box(**case)
    assert full["statistics"]["accepted"] == 3
    assert full["statistics"]["rate_calls"] == 12
    assert full["species"]["NO"]["target_change"]["mol"] == 0
    # With both reactants held the error estimate must also vanish.
    case["solver"] = replace(case["solver"], atol=1e-20, rtol=0)
    first = run_gas_box(**case, until_s=2)
    assert first["statistics"]["rejected"] == 0
    assert first["species"]["NO"]["target_change"]["mol"] == pytest.approx(3e-6)
    saved = json.loads(json.dumps(first["checkpoint"]))
    resumed = run_gas_box(**case, checkpoint=saved)
    assert resumed["statistics"]["rejected"] == 0
    assert resumed["species"] == full["species"]
    assert resumed["start_s"] == 2
    assert resumed["exposure_mol_s_m3"]["NO"] == pytest.approx(12e-6)
    assert first["checkpoint"] == saved


def test_continuation_identity(case):
    """Bind time, schedule, provenance, inventory, volume and controls."""
    saved = run_gas_box(**case, until_s=2)["checkpoint"]
    for key in saved:
        with pytest.raises(BoxInputError):
            run_gas_box(**case, checkpoint=saved | {key: None})
    for override in (
        dict(volume_m3=2),
        dict(until_s=2),
        dict(until_s=1),
        dict(solver=ChemistrySolver(max_step=2)),
        dict(prescribed=["O3"]),
        dict(inputs=case["inputs"] | dict(temperature_K=310)),
        dict(forcing=case["forcing"] | dict(origin_utc="2025-01-02T00:00:00Z")),
    ):
        with pytest.raises(BoxInputError):
            run_gas_box(**(case | override), checkpoint=saved)
    finished = run_gas_box(**case, checkpoint=saved)
    with pytest.raises(BoxInputError):
        run_gas_box(**case, checkpoint=finished["checkpoint"])
    row = case["forcing"]["targets"]["NO"]
    row["values"][-1] = 0
    with pytest.raises(BoxInputError):
        run_gas_box(**case, checkpoint=saved)


def test_failed_continuation_and_retry(case):
    """Preserve arrays and checkpoint across failed work after a jump."""
    forcing = case["forcing"]
    row = forcing["targets"]["NO"]
    forcing["times_s"] = np.array(forcing["times_s"])
    row["qc"] = np.array(row["qc"])
    row["values"] = np.array(row["values"])
    arrays = forcing["times_s"], row["values"], row["qc"]
    original = copy.deepcopy(arrays)
    case["solver"] = ChemistrySolver(first_step=1, max_trials=2, atol=1)
    first = run_gas_box(**case, until_s=1)
    saved = copy.deepcopy(first["checkpoint"])
    expected = run_gas_box(**case, checkpoint=saved, until_s=3)
    with pytest.raises(RuntimeError, match="trial budget"):
        run_gas_box(**case, checkpoint=saved)
    assert run_gas_box(**case, checkpoint=saved, until_s=3) == expected
    assert saved == first["checkpoint"]
    expected["forcing"]["targets"]["NO"]["values"][0] = 0
    for array, before in zip(arrays, original, strict=True):
        np.testing.assert_array_equal(array, before)


def test_multiple_targets_and_mass(case):
    """Keep a supplied kg/m³ value even when molar conversion is lossy."""
    forcing = case["forcing"]
    case["inputs"]["units"] = forcing["units"] = "kg/m^3"
    target = forcing["targets"]["NO"]
    target["values"][-1] = 7e-12
    forcing["targets"]["NO2"] = target | dict(
        interpolation="linear", values=[0, 1e-8, 2e-8, 0]
    )
    result = run_gas_box(**case, solver=ChemistrySolver(rtol=1e-9, atol=1e-18))
    no = result["species"]["NO"]
    product = result["species"]["NO2"]
    assert no["final"]["kg_m3"] == 7e-12
    assert no["target_change"]["kg_m3"] == 7e-12 - 1e-6
    assert product["target_change"]["kg"] == 0
    assert product["replacement"]["mol"] == -no["replacement"]["mol"] < 0


@pytest.mark.parametrize("first", [0.2, 0.3])
def test_fractional_stage_endpoint(case, first, monkeypatch):
    """The final RK stage must reach the exact zero of a falling ramp."""
    from particula.dynamics.chemistry import binding

    seen = []
    case["inputs"]["duration_s"] = 0.9
    case["forcing"]["times_s"] = [0, 0.9]
    case["forcing"]["targets"]["NO"].update(
        values=[1e-6, 0], qc=[0, 0], interpolation="linear"
    )
    case["solver"] = ChemistrySolver(first_step=first, atol=1)
    rates = binding.MolarKinetics.extent_rates

    def record(self, state):
        seen.append(state.copy())
        return rates(self, state)

    monkeypatch.setattr(binding.MolarKinetics, "extent_rates", record)
    run = run_gas_box(**case)
    assert len(seen) == 8
    index = sorted(run["species"]).index("NO")
    assert seen[-1][index] == 0
