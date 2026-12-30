"""Replay the isolated CAMx NO2 channel against analytical integrated J."""

import json
from copy import deepcopy
from dataclasses import replace
from math import exp, inf, nan, nextafter
from pathlib import Path

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog.cli import main
from particula.dynamics.chemistry.catalog.closed_box import (
    BoxInputError,
    IncompatibleBoxInputError,
    MissingBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.catalog.store import _fingerprint
from particula.dynamics.chemistry.mechanism import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.tests.budget_cases import continuation
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.runnable import RunnableSequence
from scripts.tests import _photolysis_checks as checks

_TIGHT = ChemistrySolver(rtol=1e-9, atol=1e-20, first_step=100, max_step=120)
_INITIAL = 20e-9 * 101325 / (8.31446261815324 * 298)


@pytest.fixture(scope="module")
def release(offline_catalog):
    """Use a private copy of the verified offline release."""
    return offline_catalog()


@pytest.fixture
def case(release, tmp_path):
    """Select the real row and read the public JSON verbatim."""
    catalog, snapshots = release
    lock = tmp_path / "no2.lock"
    catalog.export([snapshots["camx"]["id"] + "/1"], lock, target="lock")
    guide = (
        Path(__file__).resolve().parents[2]
        / "docs/guide/processes/gas-chemistry.md"
    )
    section = guide.read_text().split("## Run an isolated photolysis box")[1]
    inputs = json.loads(section.split("```json")[1].split("```")[0])
    return dict(lock_path=lock, inputs=inputs)


def _setup(case, *, start=0, volume=0.25, solver=_TIGHT):
    box = bind_closed_box(**case)
    state = box.aerosol(volume)
    gas = GasChemistry(box.bound, solver)
    gas.initialize_budget(state, time=start)
    return state, gas


def _check_components(result, dose):
    """Check all species and extent at one accepted time."""
    left = _INITIAL * exp(-dose)
    gain = _INITIAL - left
    expected = [left, gain, gain, gain]
    actual = [
        result["species"][name]["final"]["mol_m3"]
        for name in ("NO2", "NO", "O")
    ]
    (channel,) = result["channels"].values()
    actual.append(channel["extent_mol_m3"])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=_INITIAL * 2e-8)
    if dose == 0:
        assert actual[1:] == [0, 0, 0]
    else:
        assert channel["extent_mol_m3"] > 0


def _check(result, dose, state, interval, *, origin=0, volume=0.25):
    """Check the signed inventory independently of the kinetic tolerance."""
    checks.check_snapshot(result, state)
    checks.check_inventory(
        result,
        interval=interval,
        origin=origin,
        volume=volume,
        initial_mol_m3=_INITIAL,
        rtol=1e-12,
    )
    _check_components(result, dose)


def _observe(owner, gas, dose, interval, *, origin=0, volume=0.25):
    """Check the accepted clock and its native state against the report."""
    assert owner.time == interval[1]
    state = owner.snapshot()
    result = gas.report(state)
    _check(result, dose, state, interval, origin=origin, volume=volume)
    return result


def _triangle(t):
    if t <= 40:
        return 0.01 * t**2 / 80
    return 0.5 - 0.01 * max(100 - t, 0) ** 2 / 120


@pytest.mark.parametrize("volume", [0.25, 3.0])
@pytest.mark.parametrize("mode", ["dark", "constant", "pulse", "linear"])
def test_trajectory(case, volume, mode):
    """Start the controller beyond knots and sample on both sides."""
    series = case["inputs"]["photolysis"]["series"]
    if mode in ("constant", "dark"):
        series["values"] = [0.008 if mode == "constant" else 0] * 4
    if mode == "pulse":
        series.update(
            source="measurement",
            interpolation="previous",
            values=[0, 0.01, 0, 0.08],
        )
    state, gas = _setup(case, volume=volume)
    owner = CPUSimulation(state, gas, time_step=120)
    previous = 0
    for t in (20, 40, 55, 103, 120):
        owner.step(t)
        dose = dict(
            dark=0,
            constant=0.008 * t,
            pulse=0.01 * max(0, min(t, 100) - 40),
            linear=_triangle(t),
        )[mode]
        _observe(owner, gas, dose, (previous, t), volume=volume)
        previous = t


@pytest.mark.parametrize(
    ("method", "times", "values", "step", "stop", "dose"),
    [
        ("previous", [0, 100], [0.01, 0.01], 100, 100, 1),
        ("linear", [0, 200], [0.01, 0.01], 100, 200, 2),
        # Clip a longer planned step at a requested stop inside the series.
        ("linear", [0, 250], [0.01, 0.01], 150, 100, 1),
        # Restart the controller at a knot and use the incoming limit.
        ("previous", [0, 40, 140], [0, 0.01, 0], 100, 140, 1),
        ("linear", [0, 200], [0, 0.01], 200, 200, 1),
        (
            "linear",
            [0, 100],
            [0.001, 0.0010331763922365222],
            100,
            100,
            0.10165881961182611,
        ),
    ],
)
def test_embedded_error_cancellation(
    case, method, times, values, step, stop, dose
):
    """The embedded estimate alone can accept an inaccurate full trial."""
    case["inputs"]["duration_s"] = times[-1]
    history = case["inputs"]["photolysis"]
    history["times_s"] = times
    history["series"].update(
        values=values,
        qc=[0] * len(times),
        max_gap_s=times[-1],
        interpolation=method,
    )
    solver = replace(_TIGHT, first_step=step, max_step=step)
    state, gas = _setup(case, solver=solver)
    owner = CPUSimulation(state, gas, time_step=times[-1])
    owner.step(stop)
    result = _observe(owner, gas, dose, (0, stop))
    assert result["statistics"]["rejected"] > 0


def test_defect_rejection_uses_trial_budget(case):
    """A rejected full-dose trial publishes neither chemistry nor carry."""
    history = case["inputs"]["photolysis"]
    history["times_s"] = [0, 120]
    history["series"].update(values=[0.01] * 2, qc=[0, 0], max_gap_s=120)
    state, gas = _setup(case, solver=replace(_TIGHT, max_trials=1))
    owner = CPUSimulation(state, gas, time_step=120)
    before = continuation(owner)
    with pytest.raises(RuntimeError, match="maximum trial count"):
        owner.step(100)
    assert continuation(owner) == before


def test_restart(case, tmp_path):
    """Disk continuation retains the clock, compensation and J identity."""
    state, gas = _setup(case)
    run = CPUSimulation(state, gas, time_step=120)
    run.step(55)
    path = tmp_path / "run.npz"
    save_cpu_checkpoint(run.checkpoint(), path)
    saved = load_cpu_checkpoint(path)
    history = case["inputs"]["photolysis"]
    for obj, key, value in [
        (history, "origin_utc", "2025-01-01T00:00:00Z"),
        (history, "times_s", [0, 41, 100, 120]),
        (history["series"], "provenance", "Different model"),
        (history["series"], "source", "measurement"),
        (history["series"], "interpolation", "previous"),
        (history["series"], "values", [0, 0.01, 0.002, 0]),
    ]:
        original = obj.copy()
        obj[key] = value
        _, changed = _setup(case)
        with pytest.raises(ValueError, match="configuration|incompatible"):
            CPUSimulation.resume(saved, changed)
        obj.clear()
        obj.update(original)
    _, fresh = _setup(case)
    other = CPUSimulation.resume(saved, fresh)
    history["series"]["values"][1] = 0
    previous = 0
    for t in (55, 70, 100, 120):
        if t != 55:
            run.step(t)
            other.step(t)
        assert continuation(run) == continuation(other)
        report = _observe(run, gas, _triangle(t), (previous, t))
        assert report == _observe(other, fresh, _triangle(t), (previous, t))
        previous = t


def test_binding_is_fixed_at_restart(case):
    """A new pulse cannot be reported or resumed over a cached dark series."""
    light = bind_closed_box(**case)
    case["inputs"]["photolysis"]["series"]["values"] = [0] * 4
    state, gas = _setup(case)
    run = CPUSimulation(state, gas, time_step=120)
    run.step(55)
    saved = run.checkpoint()
    before = gas.report(run.snapshot())
    with pytest.raises(ValueError, match="binding"):
        gas.bound = light.bound
    assert gas.report(run.snapshot()) == before
    with pytest.raises(ValueError, match="configuration|incompatible"):
        CPUSimulation.resume(saved, GasChemistry(light.bound, _TIGHT))
    resumed = CPUSimulation.resume(saved, gas)
    resumed.step(120)
    _observe(resumed, gas, 0, (55, 120))


def test_recompile_before_restart(case):
    """Even balanced changes to the compiled branch must fail preflight."""
    case["inputs"]["columns"].reverse()
    state, gas = _setup(case)
    run = CPUSimulation(state, gas, time_step=120)
    run.step(55)
    saved = run.checkpoint()
    bound = gas.bound
    (net,) = bound.stoichiometry
    for change in (
        dict(stoichiometry=(tuple(2 * n for n in net),)),
        dict(orders=((1, 0, 0),)),
        dict(parameters=((0.01, 0, 0, 1),)),
        dict(gas_names=bound.gas_names[::-1]),
        dict(indices=bound.indices[::-1]),
        dict(indices=(2, 1, 3)),
        dict(molar_masses=bound.molar_masses[::-1]),
        dict(catalog_channels=()),
        dict(evolving_oxygen=True),
    ):
        with pytest.raises(ValueError, match="photolysis binding"):
            GasChemistry(replace(bound, **change), _TIGHT)
    fresh = GasChemistry(replace(bound), _TIGHT)
    resumed = CPUSimulation.resume(saved, fresh)
    resumed.step(120)
    _observe(resumed, fresh, _triangle(120), (55, 120))


def test_rehashed_mechanism(case):
    """A self-consistent record digest cannot authorize a different law."""
    box = bind_closed_box(**case)
    declared = box.bound.mechanism.to_dict()
    reaction = declared["reactions"][0]
    reaction["id"] += "56"
    record = box.to_dict()
    del record["sha256"]
    record["mechanism_sha256"] = _fingerprint(declared)
    record["sha256"] = _fingerprint(record)
    with pytest.raises(ValueError, match="reviewed mechanism"):
        GasChemistry(
            replace(
                box.bound,
                mechanism=ReactionMechanism.from_dict(declared),
                catalog_record=json.dumps(record),
                catalog_channels=(reaction["id"],),
            )
        )
    reaction["rate"] = dict(type="constant", k=0, units="1/s")
    with pytest.raises(ValueError, match="photolysis mechanism"):
        GasChemistry(
            replace(box.bound, mechanism=ReactionMechanism.from_dict(declared))
        )


def test_native_steps(case):
    """No prior dose on a late start, no reset on the next substep."""
    state, gas = _setup(case, start=11.5)
    gas.execute(state, 17, time=11.5, sub_steps=3)
    _check(
        gas.report(state),
        _triangle(28.5) - _triangle(11.5),
        state,
        (11.5 + 2 * (17 / 3), 28.5),
        origin=11.5,
    )
    seq = RunnableSequence()
    seq.add_process(gas)
    with pytest.raises(ValueError, match="clock"):
        seq.execute(state, 1)
    seq.execute(state, 85, time=28.5, sub_steps=4)
    _check(
        gas.report(state),
        _triangle(113.5) - _triangle(11.5),
        state,
        (92.25, 113.5),
        origin=11.5,
    )
    before = gas.report(state)
    with pytest.raises(ValueError, match="interval"):
        seq.execute(state, 7, time=113.5, sub_steps=7)
    assert gas.report(state) == before


def test_atomic_failure(case):
    """Exhaust a shared budget after a successful dark segment."""
    case["inputs"]["photolysis"]["series"]["interpolation"] = "previous"
    state, gas = _setup(
        case, solver=ChemistrySolver(max_trials=1, first_step=120, max_step=120)
    )
    before = gas.report(state)
    with pytest.raises(RuntimeError, match="trial budget"):
        gas.execute(state, 120)
    assert gas.report(state) == before


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("format", "particula.gas-targets/1"),
        ("units", "W/m^2"),
        ("units", "1/min"),
        ("channel", "1"),
        ("branching_included", False),
        ("branching_included", 1),
        ("origin_utc", "today"),
        ("times_s", [1, 40, 100, 120]),
        ("times_s", [0, 40, 100, 121]),
        ("times_s", [0, 40, 40, 120]),
        ("series.max_gap_s", 59),
        ("series.qc", [0, 0, 0, 1]),
        ("series.source", "irradiance"),
        ("series.provenance", ""),
        ("series.interpolation", "nearest"),
        ("series.scale", 1),
        ("series.values", [0, 1, 0]),
        *(
            ("series.values", [0, 0, 0, value])
            for value in (True, None, nextafter(0, 1), -1, inf, nan)
        ),
    ],
)
def test_bad_frequency(case, key, bad):
    """Validate the complete branch and time history before integration."""
    data = case["inputs"]["photolysis"]
    if key.startswith("series."):
        data = data["series"]
    data[key.split(".")[-1]] = bad
    with pytest.raises(BoxInputError):
        bind_closed_box(**case)


@pytest.mark.parametrize(
    ("source", "label"),
    [("waccm", "usr_NO2_aer"), ("camx", "12"), ("camx", "156"), ("camx", "3")],
)
def test_unreviewed_channel(case, release, source, label):
    """Matching the requested ID cannot activate a host or secondary row."""
    catalog, snapshots = release
    channel = snapshots[source]["id"] + "/" + label
    case["inputs"]["photolysis"]["channel"] = channel
    catalog.export([channel], case["lock_path"], target="lock")
    with pytest.raises(BoxInputError, match="isolated CAMx"):
        bind_closed_box(**case)


def test_source_and_inventory(case):
    """Rehashing a changed lock or changing the product budget must fail."""
    path = case["lock_path"]
    original = path.read_bytes()
    record = json.loads(original)
    del record["sha256"]
    record["reactions"][0]["products"] = {"NO": 1, "O1D": 1}
    record["sha256"] = _fingerprint(record)
    path.write_text(json.dumps(record))
    with pytest.raises(BoxInputError, match="isolated CAMx"):
        bind_closed_box(**case)
    path.write_bytes(original)
    columns = case["inputs"]["columns"]
    columns[-1]["molar_mass_kg_per_mol"] = 0.031998
    with pytest.raises(BoxInputError, match="molar mass"):
        bind_closed_box(**case)
    columns.pop()
    with pytest.raises(BoxInputError, match="gas:O"):
        bind_closed_box(**case)


def test_no_unforced_execution(case):
    """A detached mechanism cannot retain or invent a time history."""
    box = bind_closed_box(**case)
    mechanism = ReactionMechanism.from_dict(box.bound.mechanism.to_dict())
    assert mechanism == box.bound.mechanism
    with pytest.raises(ValueError, match="supplied J"):
        mechanism.bind(box.gas)
    with pytest.raises(ValueError, match="stage times"):
        box.bound.kinetics(298)
    with pytest.raises(ValueError, match="evolving"):
        GasChemistry(box.bound, prescribed=["NO2"])
    with pytest.raises(ValueError, match="evolving"):
        GasChemistry(box.bound, forcing=case["inputs"]["photolysis"])
    with pytest.raises(ValueError, match="custom network"):
        GasChemistry(box.bound, photolysis=case["inputs"]["photolysis"])
    copied = mechanism.to_dict()
    copied["reactions"].append(
        dict(
            copied["reactions"][0],
            id="thermal",
            rate={"type": "constant", "units": "1/s", "k": 0.001},
        )
    )
    with pytest.raises(ValueError, match="isolated"):
        ReactionMechanism.from_dict(copied)
    with pytest.raises(ValueError, match="rk23"):
        GasChemistry(box.bound, ChemistrySolver(method="ros3"))
    gas = GasChemistry(box.bound)
    with pytest.raises(NotImplementedError, match="CPU"):
        gas.integrate(box.gas.concentration[0], 298, 1)


def test_requirements_cli(case, capsys):
    """The exact lock describes bind inputs while export remains blocked."""
    main(["chem", "requirements", "--lock", str(case["lock_path"]), "--json"])
    report = json.loads(capsys.readouterr().out)
    channel = case["inputs"]["photolysis"]["channel"]
    row = report["channels"][channel]
    assert row["native_reaction"] is None
    assert row["raw_rate_model"]["A"] == 0
    assert "deck_photolysis" not in row["metadata"]
    assert row["dependencies"]["deck_photolysis"] == "primary"
    evidence = row["dependencies"]["deck_photolysis_evidence"]
    assert "line 10" in evidence and "did not retain" in evidence
    assert "photolysis frequency" in report["network_issue"]
    quantities = {}
    for item in report["inputs"]:
        assert item["channels"] == [channel]
        assert item["status"] == "required"
        assert item["provider"] != "host"
        quantities[item["quantity"], item["species"]] = item
    assert ("effective rate law", None) not in quantities
    for quantity, units in (
        ("temperature", "K"),
        ("pressure", "Pa"),
        ("elapsed time", "s"),
        ("reaction flux", "mol/m^3/s"),
    ):
        assert quantities[quantity, None]["units"] == units
    frequency = quantities["photolysis frequency", None]
    assert frequency["units"] == "1/s"
    assert frequency["role"] == "prescribed"
    assert "branching_included=true" in frequency["evidence"]
    for name in ("NO2", "NO", "O"):
        assert quantities["initial concentration", name]["units"] == "kg/m^3"
        assert quantities["molar mass", name]["units"] == "kg/mol"


@pytest.mark.parametrize(
    ("problem", "error", "field"),
    [
        ("absent", MissingBoxInputError, "inputs.photolysis"),
        ("null", IncompatibleBoxInputError, "photolysis"),
        ("units", IncompatibleBoxInputError, "photolysis.units"),
        ("host", IncompatibleBoxInputError, "selection"),
        ("replay", IncompatibleBoxInputError, "selection"),
    ],
)
def test_bind_diagnostic(
    case, release, tmp_path, capsys, problem, error, field
):
    """Only a fresh supported study can supply the missing branch history."""
    data = case["inputs"]
    if problem == "replay":
        case["inputs"] = bind_closed_box(**case).to_dict()
        data = case["inputs"]["inputs"]
    if problem == "host":
        catalog, snapshots = release
        channel = snapshots["waccm"]["id"] + "/usr_NO2_aer"
        catalog.export([channel], case["lock_path"], target="lock")
    if problem == "null":
        data["photolysis"] = None
    elif problem == "units":
        data["photolysis"]["units"] = "W/m^2"
    else:
        del data["photolysis"]

    with pytest.raises(error) as caught:
        bind_closed_box(**case)
    assert caught.value.field == field
    message = str(caught.value)
    if problem == "absent":
        assert "photolysis frequency" in message
        assert "particula.photolysis/1" in message
        assert "1/s" in message

    lock = case["lock_path"]
    before = lock.read_bytes()
    path = tmp_path / "inputs.json"
    saved = tmp_path / "saved.json"
    args = ["chem", "bind", "--lock", str(lock), "--json", "--inputs"]
    path.write_text(json.dumps(case["inputs"]))
    with pytest.raises(SystemExit, match="2"):
        main([*args, str(path), "--output", str(saved)])
    output = capsys.readouterr()
    assert not output.out
    assert json.loads(output.err) == dict(
        type=error.__name__, field=field, error=message
    )
    assert not saved.exists()
    assert lock.read_bytes() == before


@pytest.mark.parametrize("dark", [False, True])
def test_cli(case, tmp_path, capsys, dark):
    """Explicit darkness and the guide pulse both bind and replay."""
    lock = case["lock_path"]
    before = lock.read_bytes()
    path = tmp_path / "inputs.json"
    saved = tmp_path / "saved.json"
    args = ["chem", "bind", "--lock", str(lock), "--json", "--inputs"]
    data = case["inputs"]
    if dark:
        data["photolysis"]["series"]["values"] = [0] * 4
    path.write_text(json.dumps(data))
    main([*args, str(path), "--output", str(saved)])
    result = json.loads(capsys.readouterr().out)
    assert result == bind_closed_box(**case).to_dict()
    assert result["inputs"] == data
    main([*args, str(saved)])
    assert json.loads(capsys.readouterr().out) == result
    assert lock.read_bytes() == before


@pytest.mark.parametrize("method", ["previous", "linear"])
def test_stage_frequencies(case, monkeypatch, method):
    """A single trial on each side of a knot sees the physical stage J."""
    from particula.dynamics.chemistry.binding import _PhotolysisKinetics

    seen = []
    original = _PhotolysisKinetics.extent_rates

    def record(self, state, frequency):
        seen.append(frequency)
        return original(self, state, frequency)

    monkeypatch.setattr(_PhotolysisKinetics, "extent_rates", record)
    case["inputs"]["photolysis"]["series"]["interpolation"] = method
    state, gas = _setup(
        case, start=36, solver=ChemistrySolver(first_step=8, max_step=8, atol=1)
    )
    gas.execute(state, 8, time=36)
    if method == "previous":
        assert seen == [0] * 4 + [0.01] * 4
    else:
        expected = [0.01 * t / 40 for t in (36, 38, 39, 40)]
        expected.extend(0.01 * (100 - t) / 60 for t in (40, 42, 43, 44))
        np.testing.assert_allclose(seen, expected, rtol=1e-14, atol=0)


def test_duplicate_owner(case):
    """A second J process fails before the first can advance."""
    state, gas = _setup(case)
    sequence = RunnableSequence()
    sequence.add_process(gas)
    sequence.add_process(GasChemistry(gas.bound, name="duplicate"))
    before = gas.report(state)
    with pytest.raises(ValueError, match="only one gas budget"):
        sequence.execute(state, 40)
    assert gas.report(state) == before


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("spectral", [False, True], ids=["supplied", "derived"])
def test_prepared_rejection(case, device, spectral):
    """Reject device execution and CPU transfer before preparation."""
    wp = pytest.importorskip("warp")
    wp.init()
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from particula import ProcessRegistry
    from particula.cpu_transfer import CPUTransfer
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter

    if spectral:
        _supply_spectral_pulse(case)
    box = bind_closed_box(**case)
    gas = GasChemistry(box.bound)
    state = box.aerosol(1)
    before = state.gas.concentration.copy()
    registry: ProcessRegistry[GasChemistryAdapter] = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    wp.synchronize_device(device)
    for process in (gas, CPUTransfer(gas)):
        with pytest.raises(NotImplementedError, match="native CPU"):
            process.prepare(
                state, time_step=1, device=device, process_registry=registry
            )
        wp.synchronize_device(device)
        np.testing.assert_array_equal(state.gas.concentration, before)
        assert not state.fields.specs


def test_statistical_rejection(case):
    """The statistical route cannot discard the clock or the stage rates."""
    from particula.particles import StatisticalParticleData

    box = bind_closed_box(**case)
    gas = GasChemistry(box.bound)
    state = box.aerosol(1)
    state.particles = StatisticalParticleData.from_resolved(
        state.particles,
        species=("core",),
        capacity=2,
        buffer_capacity=0,
        attempts=0,
    )
    before = state.gas.concentration.copy()
    with pytest.raises(NotImplementedError, match="native CPU"):
        gas.execute(state, 1)
    with pytest.raises(NotImplementedError, match="native CPU"):
        CPUSimulation(state, gas, time_step=1)
    np.testing.assert_array_equal(state.gas.concentration, before)
    assert not state.fields.specs


@pytest.mark.parametrize(
    ("method", "times", "values", "dose"),
    [
        ("linear", [0, 1000, 76000, 77000, 86400], [0, 0.01, 0.01, 0, 0], 760),
        ("previous", [0, 80000, 81000], [0.01, 1e-4, 1e-4], 800.1),
    ],
)
def test_depleted_tail(case, method, times, values, dose):
    """Synthetic long exposures resolve the entire initial inventory."""
    case["inputs"]["duration_s"] = times[-1]
    history = case["inputs"]["photolysis"]
    history["times_s"] = times
    history["series"].update(
        values=values,
        qc=[0] * len(times),
        max_gap_s=times[-1],
        interpolation=method,
    )
    state, gas = _setup(
        case, solver=replace(_TIGHT, first_step=1, max_step=100)
    )
    owner = CPUSimulation(state, gas, time_step=times[-1])
    owner.step(times[-1])
    assert owner.time == times[-1]
    _observe(owner, gas, dose, (0, times[-1]))


@pytest.mark.parametrize("replenished", [False, True])
def test_depletion_without_initial_relative_scale(case, replenished):
    """Use absolute tolerance alone or supply NO2 after initialization."""
    inputs = case["inputs"]
    inputs["duration_s"] = 86400
    history = inputs["photolysis"]
    history["times_s"] = [0, 1000, 76000, 77000, 86400]
    history["series"].update(
        values=[0, 0.01, 0.01, 0, 0], qc=[0] * 5, max_gap_s=86400
    )
    solver = replace(
        _TIGHT, rtol=1e-9 if replenished else 0, first_step=1, max_step=100
    )
    if replenished:
        inputs["columns"][0]["initial"] = 0
    state, gas = _setup(case, solver=solver)
    if replenished:
        state.gas.concentration[0, 0] = _INITIAL * 0.046005
    owner = CPUSimulation(state, gas, time_step=86400)
    if replenished:
        owner.step(73000)
    owner.step(86400)
    assert owner.time == 86400
    result = gas.report(owner.snapshot())
    if not replenished:
        _check(result, 760, owner.snapshot(), (0, 86400))
        return
    _check_components(result, 760)
    addition = result["species"]["NO2"]["other_processes"]["mol_m3"]
    assert addition == pytest.approx(_INITIAL, rel=1e-12, abs=0)
    for budget in [*result["atoms_mol"].values(), result["mass_kg"]]:
        for row in budget.values():
            assert row["initial"] == row["external"] == 0
            assert row["other_processes"] > 0
            assert abs(row["residual"]) <= row["other_processes"] * 1e-12


@pytest.mark.parametrize("rtol", [0, 1e-9])
def test_unresolved_material_loss(case, rtol):
    """J times duration is one, although flux rounds to zero at this scale."""
    inputs = case["inputs"]
    inputs.update(duration_s=1e307, units="mol/m^3")
    del inputs["air_basis"]
    inputs["columns"][0]["initial"] = 1e-20
    history = inputs["photolysis"]
    history["times_s"] = [0, 1e307]
    history["series"].update(values=[1e-307] * 2, qc=[0, 0], max_gap_s=1e307)
    state, gas = _setup(
        case,
        solver=replace(_TIGHT, rtol=rtol, first_step=1e307, max_step=1e307),
    )
    before = gas.report(state)
    with pytest.raises(ValueError, match="flux underflows"):
        gas.execute(state, 1e307)
    assert gas.report(state) == before


def test_dense_history_is_shared(case, monkeypatch):
    """Short native cycles copy and serialize only the evolving ledger."""
    inputs = case["inputs"]
    count = 30000
    inputs["duration_s"] = count - 1
    history = inputs["photolysis"]
    history["times_s"] = list(range(count))
    marker = "Dense synthetic schedule"
    history["series"].update(
        values=[0.01] * count, qc=[0] * count, provenance=marker
    )
    state, gas = _setup(case)
    assert deepcopy(gas)._budget.photolysis is gas._budget.photolysis
    owner = CPUSimulation(state, gas, time_step=1)
    loads, dumps = json.loads, json.dumps

    def check_loads(data, **kwargs):
        assert data != gas.bound.catalog_record
        return loads(data, **kwargs)

    def check_dumps(data, **kwargs):
        text = dumps(data, **kwargs)
        assert marker not in text
        return text

    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", check_loads)
        patch.setattr(json, "dumps", check_dumps)
        for stop in (1, 2, 3):
            owner.step(stop)
    result = _observe(owner, gas, 0.03, (2, 3))
    assert result["box"]["inputs"] == inputs
    result["box"]["inputs"]["photolysis"]["series"]["values"][0] = 0
    assert gas.report(owner.snapshot())["box"]["inputs"] == inputs


def test_unrepresentable_frequency(case):
    """A positive ramp cut cannot silently underflow to darkness."""
    state, gas = _setup(case)
    owner = CPUSimulation(state, gas, time_step=120)
    before = continuation(owner)
    with pytest.raises(BoxInputError, match="underflows"):
        owner.step(nextafter(0, 1))
    assert owner.time == 0
    assert before == continuation(owner)


def test_refinement(case):
    """Check both step and tolerance refinement on a smooth ramp."""
    history = case["inputs"]["photolysis"]
    history["times_s"] = [0, 120]
    history["series"].update(values=[0.001, 0.012], qc=[0, 0], max_gap_s=120)

    def error(step, tolerance):
        solver = ChemistrySolver(
            first_step=step, max_step=step, rtol=tolerance, atol=1e-20
        )
        state, gas = _setup(case, solver=solver)
        gas.execute(state, 120)
        final = gas.report(state)["species"]["NO2"]["final"]["mol_m3"]
        return abs(final / _INITIAL - exp(-0.78))

    assert error(5, 1) < error(10, 1) < error(20, 1)
    assert error(120, 1e-9) < error(120, 1e-7) < error(120, 1e-5)


def _supply_spectral_pulse(case):
    """Build the same branch from the guide's synthetic actinic bins."""
    from ast import literal_eval

    from particula.dynamics.chemistry.catalog.spectral_photolysis import (
        synthetic_no2_photolysis,
    )

    guide = (
        Path(__file__).resolve().parents[2]
        / "docs/guide/processes/gas-chemistry.md"
    )
    section = guide.read_text().split(
        "### Calculate a synthetic branch frequency"
    )[1]
    spectrum = literal_eval(
        section.split("spectrum = ")[1].split("\ninputs[")[0]
    )
    inputs = case["inputs"]
    supplied = inputs.pop("photolysis")
    history = synthetic_no2_photolysis(inputs=inputs, spectrum=spectrum)
    assert history["channel"] == supplied["channel"]
    np.testing.assert_allclose(
        history["series"]["values"],
        supplied["series"]["values"],
        rtol=1e-14,
        atol=0,
    )
    assert history == synthetic_no2_photolysis(
        inputs=inputs, spectrum=dict(reversed(spectrum.items()))
    )
    assert json.loads(history["series"]["provenance"]) == spectrum
    inputs["photolysis"] = history


@pytest.mark.parametrize("spectral", [False, True])
@pytest.mark.parametrize("volume", [0.25, 3.0])
@pytest.mark.parametrize("start", [0, 11.5])
def test_spectral_pulse(case, tmp_path, spectral, volume, start):
    """Compare supplied and spectral pulses with a fresh disk continuation."""
    if spectral:
        _supply_spectral_pulse(case)
    state, gas = _setup(case, volume=volume, start=start)
    run = CPUSimulation(state, gas, time_step=120, time=start)
    run.step(55)
    path = tmp_path / "pulse.npz"
    save_cpu_checkpoint(run.checkpoint(), path)
    fresh = GasChemistry(gas.bound, _TIGHT)
    resumed = CPUSimulation.resume(load_cpu_checkpoint(path), fresh)
    for interval in ((start, 55), (55, 120)):
        stop = interval[1]
        if stop == 120:
            run.step(stop)
            resumed.step(stop)
        dose = _triangle(stop) - _triangle(start)
        result = _observe(run, gas, dose, interval, origin=start, volume=volume)
        assert result["box"]["inputs"] == case["inputs"]
        assert continuation(run) == continuation(resumed)
        assert result == _observe(
            resumed, fresh, dose, interval, origin=start, volume=volume
        )


def test_pulse_corruption(case):
    """Reject a plausible trajectory with a corrupt clock or ledger."""
    _supply_spectral_pulse(case)
    state, gas = _setup(case, volume=3.0)
    run = CPUSimulation(state, gas, time_step=120)
    run.step(55)
    resumed = CPUSimulation.resume(run.checkpoint(), gas)
    resumed.step(120)
    state = resumed.snapshot()
    result = gas.report(state)

    def check(report):
        _check(report, 0.5, state, (55, 120), volume=3.0)

    check(result)
    channel = checks.CHANNEL
    product = result["species"]["NO"]["final"]["mol_m3"]
    bad = deepcopy(result)
    bad["channels"]["wrong"] = bad["channels"].pop(channel)
    with pytest.raises(AssertionError):
        check(bad)

    for keys, value in (
        (("box", "selection_sha256"), "0" * 64),
        (("channels", channel, "reaction_id"), "wrong"),
        (("channels", channel, "orders", "gas:NO2"), 2),
        (("channels", channel, "net", "gas:O"), -1),
        (("origin_s",), 55),
        (("start_s",), 0),
        (("time_s",), 121),
        (("volume_m3",), 0.25),
        (("channels", channel, "extent_mol"), 0),
        (("species", "NO", "final", "mol_m3"), product + _INITIAL * 1e-8),
        (("species", "NO2", "chemistry", "mol"), 0),
        (("species", "NO", "replacement", "kg"), 1e-25),
        (("mass_kg", "per_box", "initial"), 1),
    ):
        bad = deepcopy(result)
        row = bad
        for key in keys[:-1]:
            row = row[key]
        row[keys[-1]] = value
        with pytest.raises(AssertionError):
            check(bad)


def test_isolated_photolysis_citations(case):
    """The selected NO2 channel does not identify the supplied J dataset."""
    from particula import citations

    state, gas = _setup(case)
    with citations.collect() as calls:
        gas.execute(state, 1.0)
    report = calls.cite()
    (snapshot,) = report.snapshots()
    assert snapshot.data()["observed"] == ["gas.chemistry.photolysis"]
    assert set(report.data()["works"]) == {"Particula"}
    assert any(
        item["scope"] == "gas.chemistry.photolysis"
        for issues in report.data()["unresolved"].values()
        for item in issues
    )
