"""Time, ownership and atomic continuation of synthetic gas targets."""

import copy
import json
from dataclasses import replace
from fractions import Fraction
from math import inf, nextafter

import numpy as np
import pytest
from particula.dynamics.chemistry import process
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import (
    BoxInputError,
    IncompatibleBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.tests.budget_cases import (
    budget_report,
    continuation,
    simulation,
)
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation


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
    ("field", "key"),
    [("temperature", "temperature_K"), ("pressure", "pressure_Pa")],
)
def test_catalog_environment_checked_before_registration(case, field, key):
    """A mismatch in only the second box prevents all registration."""
    from particula.dynamics.chemistry.tests.process_test import (
        state_and_process,
    )

    box = bind_closed_box(lock_path=case["lock_path"], inputs=case["inputs"])
    state, _ = state_and_process("arrhenius", "rk23")
    state.gas.name[:] = box.gas.name
    state.gas.molar_mass[:] = box.gas.molar_mass
    state.gas.concentration[:] = box.gas.concentration
    state.environment.temperature[:] = box.environment.temperature
    state.environment.pressure[:] = box.environment.pressure
    values = getattr(state.environment, field)
    values[1] = nextafter(values[0], inf)
    gas = process.GasChemistry(box.bound, forcing=case["forcing"])
    with pytest.raises(
        IncompatibleBoxInputError, match=key + ".*box 1.*rebind"
    ):
        gas.initialize_budget(state)
    assert not state.fields.specs
    assert values[1] == nextafter(values[0], inf)
    values[1] = values[0]
    gas.initialize_budget(state)
    assert gas.report(state, box=1)["box"] == box.to_dict()


def test_environment_changes_after_preflight(case):
    """A fresh later start and an evolving environment use native conditions."""
    inputs = case["inputs"]
    box = bind_closed_box(lock_path=case["lock_path"], inputs=inputs)
    changed = inputs | dict(temperature_K=330, pressure_Pa=52000)
    rebound = bind_closed_box(lock_path=case["lock_path"], inputs=changed)
    gas = process.GasChemistry(box.bound, forcing=case["forcing"])
    results = []
    for start in (0, 1):
        state = box.aerosol(3)
        if start == 0:
            gas.initialize_budget(state)
        state.environment.temperature[:] = 330
        state.environment.pressure[:] = 52000
        if start:
            gas.initialize_budget(state, time=start)
        gas.execute(state, 0.25, time=start)
        report = gas.report(state)
        assert report["origin_s"] == start
        assert report["box"]["inputs"] == inputs
        results.append(report["final_kg_m3"])
    reference = budget_report(**(case | dict(inputs=changed)), until_s=0.25)
    assert reference["box"] == rebound.to_dict()
    assert reference["final_kg_m3"] == results[0] == results[1]
    assert results[0] != budget_report(**case, until_s=0.25)["final_kg_m3"]


@pytest.mark.parametrize("start", [0.0, 3.5])
def test_calendar_label_is_only_provenance(case, tmp_path, start):
    """Keep elapsed chemistry identical while binding the label to restart."""
    box = bind_closed_box(lock_path=case["lock_path"], inputs=case["inputs"])
    elapsed = case["forcing"].copy()
    del elapsed["origin_utc"]
    histories = [
        elapsed,
        case["forcing"],
        elapsed | {"origin_utc": "2024-02-29T23:59:59Z"},
    ]
    processes = [
        process.GasChemistry(box.bound, forcing=history)
        for history in histories
    ]
    trajectories = []
    for i, (gas, history) in enumerate(zip(processes, histories, strict=True)):
        state = box.aerosol(case["volume_m3"])
        if start:
            state.gas.concentration[0, 1] = 2e-6 * state.gas.molar_mass[1]
        gas.initialize_budget(state, time=start)
        owner = CPUSimulation(state, gas, time=start, time_step=10)
        trajectory = []
        for stop in (5, 7, 10):
            owner.step(stop)
            path = tmp_path / f"run-{i}-{stop}.npz"
            save_cpu_checkpoint(owner.checkpoint(), path)
            saved = load_cpu_checkpoint(path)
            for other in processes:
                if other is not gas:
                    with pytest.raises(
                        ValueError, match="incompatible|configuration"
                    ):
                        CPUSimulation.resume(saved, other)
            owner = CPUSimulation.resume(saved, gas)
            report = gas.report(owner.snapshot())
            assert report["origin_s"] == start
            assert report["time_s"] == owner.time == stop
            assert report.pop("forcing") == history
            report.pop("sha256")
            trajectory.append(report)
        # NO is held at 1 µmol/m³ until 2 s, 2 until 7 s, then zero.
        dose = 12e-6 if start == 0 else 7e-6
        assert report["exposure_mol_s_m3"]["NO"] == pytest.approx(
            dose, rel=1e-12, abs=0
        )
        trajectories.append(trajectory)
    assert trajectories[0] == trajectories[1] == trajectories[2]


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("origin_utc", None),
        ("origin_utc", False),
        ("origin_utc", "2025-1-1T00:00:00Z"),
        ("origin_utc", "2025-01-01T00:00:00+00:00"),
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
        (
            "times_s",
            np.ma.array([0, 2, 7, 10], mask=[False, False, True, False]),
        ),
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
        (
            "values",
            np.ma.array([1e-6, 0, 0, 1], mask=[False, False, False, True]),
        ),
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
        process,
        "_integrate_gas_extents",
        lambda *args, **kwargs: pytest.fail("started trials"),
    )
    with pytest.raises(BoxInputError):
        budget_report(**case, until_s=1)
    assert case["inputs"] == before


@pytest.mark.parametrize(
    "key",
    ["source", "provenance", "values", "qc", "interpolation", "max_gap_s"],
)
def test_missing_fields(case, key):
    """Require each source choice, even for a constant history."""
    del case["forcing"]["targets"]["NO"][key]
    with pytest.raises(BoxInputError, match=key):
        budget_report(**case)


@pytest.mark.parametrize(
    "override",
    [
        dict(prescribed=["NO"]),
        dict(solver=ChemistrySolver(method="ros3")),
        dict(until_s=np.ma.masked),
        dict(until_s=np.bool_(True)),
        dict(until_s=np.float64(np.nan)),
        dict(until_s=np.float64(np.inf)),
        dict(until_s=np.timedelta64(2, "ns")),
    ],
)
def test_invalid_options(case, override):
    """Reject invalid simulation bounds, solvers and competing owners."""
    with pytest.raises((TypeError, ValueError)):
        budget_report(**(case | override))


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
            budget_report(**(case | dict(forcing=path)))
    case["forcing"]["targets"]["NO"]["emission"] = 0
    with pytest.raises(BoxInputError, match="emission"):
        budget_report(**case)


def test_stage_sides_and_restart(case, tmp_path):
    """Incoming k4 sees the old value. Outgoing k1 sees the jump once."""
    case["solver"] = ChemistrySolver(first_step=10, max_step=10, atol=1)
    case["prescribed"] = ["O3"]
    full = budget_report(**case)
    assert full["statistics"]["accepted"] == 3
    assert full["statistics"]["rate_calls"] == 12
    assert full["species"]["NO"]["target_change"]["mol"] == 0
    # With both reactants held the error estimate must also vanish.
    case["solver"] = replace(case["solver"], atol=1e-20, rtol=0)
    owner, gas = simulation(**case)
    owner.step(2)
    first = gas.report(owner.snapshot())
    assert first["statistics"]["rejected"] == 0
    assert first["species"]["NO"]["target_change"]["mol"] == pytest.approx(3e-6)
    path = tmp_path / "chemistry.npz"
    save_cpu_checkpoint(owner.checkpoint(), path)
    saved = path.read_bytes()
    restarted = CPUSimulation.resume(load_cpu_checkpoint(path), gas)
    restarted.step(10)
    resumed = gas.report(restarted.snapshot())
    assert resumed["statistics"]["rejected"] == 0
    assert resumed["species"] == full["species"]
    assert resumed["start_s"] == 2
    assert resumed["exposure_mol_s_m3"]["NO"] == pytest.approx(12e-6)
    assert path.read_bytes() == saved
    assert gas.report(owner.snapshot()) == first


def test_continuation_identity(case):
    """Bind time, schedule, provenance, inventory, volume and controls."""
    owner, gas = simulation(**case)
    owner.step(2)
    saved = owner.checkpoint()
    with pytest.raises(ValueError, match="unsupported native CPU checkpoint"):
        CPUSimulation.resume({"time_s": 2, "state_mol_m3": []}, gas)
    with pytest.raises(ValueError, match="clock"):
        CPUSimulation.resume(replace(saved, time=1), gas)
    changed = copy.deepcopy(saved)
    changed.state[0].volume[:] = 2
    with pytest.raises(ValueError, match="volume"):
        CPUSimulation.resume(changed, gas)
    changed = copy.deepcopy(saved)
    changed.state[1].concentration[0, 1] = 0
    with pytest.raises(ValueError, match="prescribed"):
        CPUSimulation.resume(changed, gas)
    for override in (
        dict(solver=ChemistrySolver(max_step=2)),
        dict(prescribed=["O3"]),
        dict(inputs=case["inputs"] | dict(temperature_K=310)),
        dict(forcing=case["forcing"] | dict(origin_utc="2025-01-02T00:00:00Z")),
    ):
        _, other = simulation(**(case | override))
        with pytest.raises(ValueError, match="incompatible|configuration"):
            CPUSimulation.resume(saved, other)
    assert owner.step(2) == 2
    with pytest.raises(ValueError, match="precedes"):
        owner.step(1)
    assert owner.step(10) == 10
    with pytest.raises(BoxInputError):
        owner.step(11)
    row = case["forcing"]["targets"]["NO"]
    row["values"][-1] = 0
    _, other = simulation(**case)
    with pytest.raises(ValueError, match="incompatible|configuration"):
        CPUSimulation.resume(saved, other)
    assert (
        gas.report(owner.snapshot())["forcing"]["targets"]["NO"]["values"][-1]
        == 1e-6
    )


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
    owner, gas = simulation(**case)
    owner.step(1)
    saved = owner.checkpoint()
    first = gas.report(owner.snapshot())
    control = CPUSimulation.resume(saved, gas)
    control.step(3)
    expected = gas.report(control.snapshot())
    with pytest.raises(RuntimeError, match="trial budget"):
        owner.step(10)
    assert first == gas.report(owner.snapshot())
    assert first == gas.report(CPUSimulation.resume(saved, gas).snapshot())
    owner.step(3)
    assert gas.report(owner.snapshot()) == expected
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
    result = budget_report(
        **case, solver=ChemistrySolver(rtol=1e-9, atol=1e-18)
    )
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
    run = budget_report(**case)
    assert len(seen) == 8
    index = sorted(run["species"]).index("NO")
    assert seen[-1][index] == 0


@pytest.mark.parametrize(
    ("start", "end", "stop", "left", "right", "policy"),
    [
        (0.2, 0.9, 3 * 0.3, 1e-6, 0, "linear"),
        (0.2, 0.9, 0.8999999999999997, 1e-6, 0, "linear"),
        (0.2500000000000001, 1.5000000000000002, 1.5, 1e-6, 1e-23, "linear"),
        (0.2, 0.9, nextafter(0.2, 1), 0, 1e-6, "linear"),
        (0.2, 0.9, 3 * 0.3, 1e-6, 0, "previous"),
    ],
)
def test_stop_adjacent_to_knot(case, start, end, stop, left, right, policy):
    """Compare cuts to exact binary-time weights and integrated exposure."""
    case["inputs"]["duration_s"] = end
    case["inputs"]["columns"][1]["initial"] = left
    case["forcing"]["times_s"] = [0, start, end]
    case["forcing"]["targets"]["NO"].update(
        values=[left, left, right], qc=[0] * 3, interpolation=policy
    )
    case["prescribed"] = ["O3"]
    owner, gas = simulation(**case)
    owner.step(stop)
    partial = gas.report(owner.snapshot())
    restarted = CPUSimulation.resume(owner.checkpoint(), gas)
    restarted.step(end)
    resumed = gas.report(restarted.snapshot())
    full = budget_report(**case)

    a, b, t, initial, final = map(Fraction, (start, end, stop, left, right))
    incoming = final if policy == "linear" else initial
    expected = ((b - t) * initial + (t - a) * incoming) / (b - a)
    for report, time, limit, value in (
        (partial, t, expected, expected),
        (resumed, b, incoming, final),
        (full, b, incoming, final),
    ):
        area = a * initial + (time - a) * (initial + limit) / 2
        assert report["species"]["NO"]["final"]["mol_m3"] == pytest.approx(
            float(value), rel=2e-15, abs=0
        )
        assert report["exposure_mol_s_m3"]["NO"] == pytest.approx(
            float(area), rel=2e-15, abs=0
        )
    for name, field in (("NO", "replacement"), ("NO2", "final")):
        assert resumed["species"][name][field]["mol"] == pytest.approx(
            full["species"][name][field]["mol"], rel=2e-8, abs=0
        )


@pytest.mark.parametrize(
    ("times", "gap"),
    [
        ([0, 0.1, 0.2, 0.3, 0.4], 0.1),
        ([0, 0.3, 0.6, 0.9], 0.3),
    ],
)
def test_decimal_gap(case, times, gap):
    """Accept a decimal grid at its gap limit, preserving every timestamp."""
    case["inputs"]["duration_s"] = times[-1]
    forcing = case["forcing"]
    forcing["times_s"] = times
    forcing["targets"]["NO"].update(
        qc=[0] * len(times), values=[1e-6] * len(times), max_gap_s=gap
    )
    result = budget_report(**case)
    assert result["forcing"]["times_s"] == times
    assert result["time_s"] == times[-1]


@pytest.mark.parametrize("last", [0.400001, 0.4000000000000001])
def test_gap_excess_after_stop(case, last):
    """Even one decimal successor beyond the limit fails before a short run."""
    case["inputs"]["duration_s"] = last
    forcing = case["forcing"]
    forcing["times_s"] = [0, 0.1, 0.2, 0.3, last]
    forcing["targets"]["NO"].update(
        qc=[0] * 5, values=[1e-6] * 5, max_gap_s=0.1
    )
    with pytest.raises(BoxInputError, match="max_gap_s"):
        budget_report(**case, until_s=0.1)


@pytest.mark.parametrize(
    ("duration", "volume", "peak", "stop"),
    [
        (4.0, 1e300, 3e-322, 1.0),
        (1e307, 1.0, 3e-322, None),
        (4.0, 1e300, 1e-306, 1.0),
        (4.0, 1.0, 1e-6, nextafter(0, 1)),
    ],
)
def test_unresolved_ramp(case, duration, volume, peak, stop, monkeypatch):
    """A positive knot or cut cannot silently vanish via mass conversion."""
    case["inputs"]["duration_s"] = duration
    case["inputs"]["columns"][1]["initial"] = 0
    case["volume_m3"] = volume
    forcing = case["forcing"]
    forcing["times_s"] = [0, duration]
    forcing["targets"]["NO"].update(
        qc=[0, 0], values=[0, peak], interpolation="linear", max_gap_s=duration
    )
    monkeypatch.setattr(
        process,
        "_integrate_gas_extents",
        lambda *args, **kwargs: pytest.fail("started trials"),
    )
    with pytest.raises(BoxInputError, match="target"):
        budget_report(**case, until_s=stop)


def test_resolvable_trace_and_zero(case):
    """Keep small normal ramps, their exact zero endpoints and restart."""
    case["inputs"]["columns"][1]["initial"] = 0
    case["inputs"]["columns"][2]["initial"] = 0
    case["volume_m3"] = 1e300
    case["forcing"]["targets"]["NO"].update(
        values=[0, 2e-305, 0, 0], interpolation="linear"
    )
    owner, gas = simulation(**case)
    owner.step(1)
    partial = gas.report(owner.snapshot())
    no = partial["species"]["NO"]
    for field in ("target_change", "final"):
        np.testing.assert_allclose(no[field]["mol"], 1e-5, rtol=1e-14, atol=0)
    np.testing.assert_allclose(
        partial["exposure_mol_s_m3"]["NO"], 5e-306, rtol=1e-14, atol=0
    )
    restarted = CPUSimulation.resume(owner.checkpoint(), gas)
    restarted.step(10)
    end = gas.report(restarted.snapshot())
    assert end["species"]["NO"]["final"]["mol"] == 0
    assert end["species"]["NO"]["target_change"]["mol"] == 0
    whole, _ = simulation(**case)
    whole.step(10)
    assert continuation(restarted) == continuation(whole)


def test_forcing_file_errors(case, tmp_path):
    """File system errors preserve the actual cause and filename."""
    for path, error in [
        (tmp_path, IsADirectoryError),
        (tmp_path / "absent", FileNotFoundError),
    ]:
        with pytest.raises(error):
            budget_report(**(case | {"forcing": path}))


def test_numpy_stop_and_intact_checkpoint(case, tmp_path):
    """Use a NumPy stop and reject altered CPU checkpoint bytes."""
    times = np.array(case["forcing"]["times_s"], dtype=np.float64)
    case["forcing"]["times_s"] = times
    result = budget_report(**case, until_s=times[1])
    assert result == budget_report(**case, until_s=np.int64(2))
    owner, gas = simulation(**case)
    owner.step(times[1])
    path = tmp_path / "gas.npz"
    save_cpu_checkpoint(owner.checkpoint(), path)
    restarted = CPUSimulation.resume(load_cpu_checkpoint(path), gas)
    restarted.step(10)
    assert gas.report(restarted.snapshot())["start_s"] == 2
    path.write_bytes(path.read_bytes()[:64])
    with pytest.raises(ValueError):
        load_cpu_checkpoint(path)


def test_integer_target_matches_box_precision(case):
    """Compare both initial amounts at the precision used by the binder."""
    amount = 2**53 + 1
    case["inputs"]["units"] = case["forcing"]["units"] = "molecule/cm^3"
    case["inputs"]["columns"][1]["initial"] = amount
    case["inputs"]["columns"][2]["initial"] = 0
    row = case["forcing"]["targets"]["NO"]
    row["values"] = [amount] * 4
    result = budget_report(**case)
    no = result["species"]["NO"]
    assert no["initial"] == no["final"]
    assert no["target_change"]["mol"] == 0
    row["values"][0] += 4
    with pytest.raises(BoxInputError, match="disagrees with initial"):
        budget_report(**case)


@pytest.mark.parametrize("direction", [0.0, inf])
@pytest.mark.parametrize(
    ("units", "start", "divisor"),
    [
        ("mol/m^3", 1e-306, 1),
        ("molecule/cm^3", 1e-288, 602214076000000000),
        ("kg/m^3", 3e-308, 0.030006),
    ],
)
def test_tiny_shift_between_normal_targets(
    case, direction, units, start, divisor
):
    """Scale the signed change to box amounts before rounding density."""
    end = nextafter(start, direction)
    case["inputs"]["units"] = case["forcing"]["units"] = units
    case["inputs"]["columns"][1]["initial"] = start
    case["inputs"]["columns"][2]["initial"] = 0
    case["forcing"]["targets"]["NO"]["values"] = [start, end, end, end]
    case["volume_m3"] = 1e300
    result = budget_report(**case)
    change = result["species"]["NO"]["target_change"]
    molar = (Fraction(end) - Fraction(start)) / Fraction(divisor)
    density = molar * Fraction(0.030006)
    assert change["mol_m3"] == float(molar)
    assert change["kg_m3"] == float(density)
    volume = Fraction(case["volume_m3"])
    assert change["mol"] == float(molar * volume)
    assert change["kg"] == float(density * volume)
    assert result["atoms_mol"]["N"]["per_box"]["external"] == change["mol"]
    assert result["mass_kg"]["per_box"]["external"] == change["kg"]


@pytest.mark.parametrize("stop", [1e-225, 1e-215])
def test_tiny_fraction_of_large_ramp(case, stop):
    """A subnormal or zero time ratio can still give a normal target."""
    case["inputs"]["duration_s"] = 1e100
    case["inputs"]["columns"][1]["initial"] = 0
    case["inputs"]["columns"][2]["initial"] = 0
    case["forcing"]["times_s"] = [0, 1e100]
    case["forcing"]["targets"]["NO"].update(
        values=[0, 1e105], qc=[0, 0], interpolation="linear", max_gap_s=1e100
    )
    report = budget_report(**case, until_s=stop)
    assert report["species"]["NO"]["final"]["mol_m3"] == pytest.approx(
        stop * 1e5, rel=2e-15, abs=0
    )


def test_cumulative_subnormal_exposure(case):
    """Individual intervals can round to zero while their sum is nonzero."""
    times = [i * 1e-18 for i in range(11)]
    case["inputs"]["duration_s"] = times[-1]
    case["inputs"]["columns"][1]["initial"] = 1e-306
    case["inputs"]["columns"][2]["initial"] = 0
    case["forcing"]["times_s"] = times
    case["forcing"]["targets"]["NO"].update(values=[1e-306] * 11, qc=[0] * 11)
    report = budget_report(**case)
    assert report["exposure_mol_s_m3"]["NO"] == 1e-306 * times[-1] > 0


def test_finite_upper_endpoint(case):
    """A falling ramp can round above the largest finite endpoint."""
    from math import ldexp
    from sys import float_info

    high, low = float_info.max, ldexp(3, 970)
    start, end, stop = 0.00225, 0.25, 0.0022500000000000137
    case["volume_m3"] = 0.25
    case["inputs"]["columns"][1]["initial"] = high
    case["inputs"]["columns"][2]["initial"] = 0
    case["inputs"]["duration_s"] = end
    case["forcing"]["times_s"] = [0, start, end]
    case["forcing"]["targets"]["NO"].update(
        values=[high, high, low], qc=[0] * 3, interpolation="linear"
    )
    result = budget_report(**case, until_s=stop)
    a, b, t = map(Fraction, (start, end, stop))
    value = (Fraction(high) * (b - t) + Fraction(low) * (t - a)) / (b - a)
    area = Fraction(high) * a + (Fraction(high) + value) * (t - a) / 2
    assert result["species"]["NO"]["final"]["mol_m3"] == float(value)
    assert result["exposure_mol_s_m3"]["NO"] == pytest.approx(
        float(area), rel=2e-15, abs=0
    )


def test_short_cycles_only_visit_local_knots(case, monkeypatch):
    """Count samples and traversed pairs across a dense native trajectory."""
    from particula.dynamics.chemistry.catalog import gas_forcing

    n = 64
    case["inputs"]["columns"][2]["initial"] = 0
    case["inputs"]["duration_s"] = n
    case["forcing"]["times_s"] = list(range(n + 1))
    case["forcing"]["targets"]["NO"].update(
        values=[1e-6] * (n + 1), qc=[0] * (n + 1)
    )
    owner, gas = simulation(**case)
    samples = pairs = 0
    sample = gas_forcing._Target.sample
    pairwise = gas_forcing.pairwise

    def counted_sample(target, value):
        nonlocal samples
        samples += 1
        return sample(target, value)

    def counted_pairs(times):
        nonlocal pairs
        for pair in pairwise(times):
            pairs += 1
            yield pair

    monkeypatch.setattr(gas_forcing._Target, "sample", counted_sample)
    monkeypatch.setattr(gas_forcing, "pairwise", counted_pairs)
    for end in range(1, n + 1):
        owner.step(end)
    report = gas.report(owner.snapshot())
    assert report["exposure_mol_s_m3"]["NO"] == pytest.approx(n * 1e-6)
    assert samples <= 10 * n
    assert pairs <= 2 * n
    schedule = gas._budget.schedule
    assert copy.deepcopy(schedule) is schedule


@pytest.mark.parametrize("mode", ["linear", "previous"])
def test_trace_exposure_after_large_prefix(case, mode):
    """Start inside a small tail even when its preceding dose exceeds float."""
    case["volume_m3"] = 0.25
    case["inputs"]["columns"][1]["initial"] = 1e308
    case["inputs"]["columns"][2]["initial"] = 0
    case["forcing"]["times_s"] = [0, 2, 3, 4, 6, 7, 10]
    case["forcing"]["targets"]["NO"].update(
        values=[1e308, 1e308, 1e-100, 1e-100, 3e-100, 1e-100, 1e-100],
        qc=[0] * 7,
        interpolation=mode,
    )
    box = bind_closed_box(lock_path=case["lock_path"], inputs=case["inputs"])
    state = box.aerosol(case["volume_m3"])
    state.gas.concentration[:, 1] = 1e-100 * state.gas.molar_mass[1]
    gas = process.GasChemistry(box.bound, forcing=case["forcing"])
    gas.initialize_budget(state, time=3.5)
    owner = CPUSimulation(state, gas, time=3.5, time_step=10)
    owner.step(3.75)
    assert gas.report(owner.snapshot())["exposure_mol_s_m3"][
        "NO"
    ] == pytest.approx(0.25e-100, rel=2e-15, abs=0)
    owner.step(5.25)
    resumed = CPUSimulation.resume(owner.checkpoint(), gas)
    resumed.step(8.25)
    gas.execute(state, 4.75, time=3.5)
    area = gas.report(resumed.snapshot())["exposure_mol_s_m3"]["NO"]
    assert area == gas.report(state)["exposure_mol_s_m3"]["NO"]
    expected = (7.75 if mode == "linear" else 6.75) * 1e-100
    assert area == pytest.approx(expected, rel=2e-15, abs=0)
