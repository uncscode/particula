"""Check the offline rate inventory and reaction 54 against EAM's VMR law."""

import json
from dataclasses import asdict, astuple, replace
from decimal import Decimal, localcontext
from math import exp, expm1, fsum
from unittest import mock

import numpy as np
import pytest
from particula._cpu_batch import arrays
from particula.dynamics.chemistry.catalog.cli import main
from particula.dynamics.chemistry.catalog.closed_box import (
    BoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.catalog.e3sm import ho2no2_rate
from particula.dynamics.chemistry.catalog.store import _fingerprint
from particula.dynamics.chemistry.mechanism import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from scripts.catalog_rate_families import inventory
from scripts.tests._photolysis_checks import _check_amount, _check_balance

_FALLOFF_SOLVER = ChemistrySolver(rtol=1e-10, atol=1e-24)


@pytest.fixture(scope="module")
def release(offline_catalog):
    """Use a private copy of the verified offline release."""
    return offline_catalog()


@pytest.fixture
def case(release, tmp_path):
    """Use a gas layout different from both source and bound species order."""
    catalog, sources = release
    path = tmp_path / "selection.json"
    catalog.export([sources["e3sm"]["id"] + "/HO2NO2f"], path, target="lock")
    data = dict(
        format="particula.closed-gas-inputs/1",
        falloff="e3sm_ho2no2",
        provenance="synthetic source comparison",
        units="molecule/cm^3",
        temperature_K=300,
        pressure_Pa=1e5,
        duration_s=100,
        columns=[
            dict(
                name=name,
                initial=dose,
                molar_mass_kg_per_mol=mass,
                saturation_ratio=0,
            )
            for name, dose, mass in [
                ("NO2", 1e9, 0.046005),
                ("HO2", 1e9, 0.033006),
                ("HO2NO2", 0, 0.079011),
            ]
        ],
    )
    return dict(lock_path=path, inputs=data)


def _reference(temp, pressure):
    """Reproduce the two adjrxt multipliers in mixing-ratio coordinates.

    E3SM v3.0.0 mo_setinv:109, mo_setrxt:146-148, mo_jpl:33-37,
    mo_adjrxt:50,97, mo_rxt_rates_conv:64. Use cgs, Decimal, unequal
    reactants and a nonzero product for instantaneous rate and Jacobian.
    """
    with localcontext() as ctx:
        ctx.prec = 50
        t = Decimal(temp)
        m = 10 * Decimal(pressure) / (Decimal("1.38065e-16") * t)
        low = Decimal("1.90e-31") * (300 / t) ** Decimal("3.4")
        high = Decimal("4e-12") * (300 / t) ** Decimal("0.3")
        x = low * m / high
        f = Decimal("0.6") ** (1 / (1 + x.log10() ** 2))
        k = low / (1 + x) * f
        vmr = k * m * m
        scale = Decimal("6.02214076e17")
        flux = vmr * (Decimal("2e9") / m) * (Decimal("3e8") / m) * m / scale
        return np.array([m, low, high, x, f, k * m, k * m * scale, flux], float)


def _trajectory(box, k):
    process = GasChemistry(box.bound, ChemistrySolver(rtol=1e-10, atol=1e-24))
    state = box.aerosol(0.25)
    process.initialize_budget(state)
    sim = CPUSimulation(state, process, time_step=100)
    initial = 1e9 / 6.02214076e17
    errors = []
    for t in (10, 50, 100):
        sim.step(t)
        gas = sim.snapshot().gas
        molar = gas.concentration[0] / gas.molar_mass
        dose = 1e9 * k * t
        expected = initial * np.array([1, 1, dose]) / (1 + dose)
        np.testing.assert_allclose(molar, expected, rtol=3e-8, atol=1e-24)
        np.testing.assert_allclose(
            molar[:2] + molar[2], initial, rtol=2e-13, atol=0
        )
        errors.append((molar - expected).tolist())
    return errors


@pytest.mark.parametrize("temp", [220, 270, 300, 320])
@pytest.mark.parametrize("regime", ["low", "transition", "high", "guide"])
def test_falloff(case, temp, regime):
    """Test each term, progress and every evolving species independently."""
    transition = 1.38065e-17 * temp * 4e-12 / 1.9e-31 * (temp / 300) ** 3.1
    pressure = dict(low=100, transition=transition, high=1e7, guide=1e5)[regime]
    case["inputs"].update(temperature_K=temp, pressure_Pa=pressure)
    box = bind_closed_box(**case)
    rate = ho2no2_rate(temperature_k=temp, pressure_pa=pressure)
    ref = _reference(temp, pressure)
    assert (
        0 < rate.effective < min(rate.low * rate.air_molecules_cm3, rate.high)
    )
    kin = box.bound.kinetics(
        box.environment.temperature[0], pressure=box.environment.pressure[0]
    )
    assert box.bound.indices == (1, 2, 0)
    assert box.bound.orders == ((1, 0, 1),)
    state = np.array([3e8, 5e7, 2e9]) / 6.02214076e17
    actual = np.array(
        [*astuple(rate), *kin.coefficients, *kin.extent_rates(state)]
    )
    np.testing.assert_allclose(actual, ref, rtol=3e-14, atol=0)
    net = np.array([-1, 1, -1])
    np.testing.assert_allclose(
        kin.rate(0, state), net * ref[-1], rtol=3e-14, atol=0
    )
    for ho2 in (3e8, 0):
        state[0] = ho2 / 6.02214076e17
        jac = np.outer(net, [2e9, 0, ho2]) * ref[5]
        np.testing.assert_allclose(
            kin.jacobian(0, state), jac, rtol=3e-14, atol=0
        )
    print(
        json.dumps(
            dict(
                T=temp,
                P=pressure,
                ref=ref.tolist(),
                relative=(actual / ref - 1).tolist(),
                residuals=_trajectory(box, ref[5]),
            )
        )
    )


def _stored(state):
    """Include the native clock, compensation and cumulative extents."""
    return tuple(state.gas.name), {
        key: (value.shape, value.dtype, value.tobytes())
        for key, value in arrays(state).items()
    }


def _check_inventory(
    state, report, initial, loss, volume, solver=_FALLOFF_SOLVER
):
    """Reconstruct signed transfers and totals in NO2, HO2, HO2NO2 order."""
    assert report["format"] == "particula.gas-budget/1"
    assert report["backend"] == "cpu" and report["origin_s"] == 0
    assert report["solver"] == asdict(solver) and solver.method == "rk23"
    assert report["forcing"] is None and report["exposure_mol_s_m3"] == {}
    names = ("NO2", "HO2", "HO2NO2")
    masses = np.array([0.046005, 0.033006, 0.079011])
    assert tuple(state.gas.name) == names
    np.testing.assert_array_equal(state.gas.molar_mass, masses)
    assert state.particles.volume[0] == report["volume_m3"] == volume
    assert set(report["species"]) == set(names)
    assert set(report["atoms_mol"]) == {"N", "H", "O"}
    saved = report["box"]
    assert saved["close_oxygen"] is False
    columns = saved["inputs"]["columns"]
    assert tuple(col["name"] for col in columns) == names
    assert saved["inputs"]["units"] == "molecule/cm^3"
    np.testing.assert_array_equal(
        [col["initial"] / 6.02214076e17 for col in columns], initial
    )
    np.testing.assert_allclose(
        saved["initial_mol_m3"], initial, rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(
        saved["initial_kg_m3"], initial * masses, rtol=2e-15, atol=0
    )
    density = state.gas.concentration[0]
    np.testing.assert_array_equal(report["final_kg_m3"], density)
    assert np.all(density >= 0)
    final = density / masses
    ((key, channel),) = report["channels"].items()
    assert key == channel["reaction_id"] and key.endswith("/HO2NO2f")
    assert channel["orders"] == {"gas:NO2": 1, "gas:HO2": 1}
    assert channel["net"] == {"gas:NO2": -1, "gas:HO2": -1, "gas:HO2NO2": 1}
    extent = channel["extent_mol_m3"]
    assert extent >= 0 and channel["extent_mol"] == volume * extent
    signs = np.array([-1, -1, 1])
    expected = initial + signs * loss
    np.testing.assert_allclose(
        [*final, extent], [*expected, loss], rtol=3e-8, atol=1e-24
    )
    for i, name in enumerate(names):
        row = report["species"][name]
        assert row["mechanism_species"] == f"gas:{name}"
        assert row["role"] == "evolving" and row["prescribed"] is False
        mapping = saved["species_map"][row["mechanism_species"]]
        assert mapping["column"] == i and mapping["channels"] == [key]
        assert mapping["role"] == (
            "product" if name == "HO2NO2" else "evolving"
        )
        mass = masses[i]
        _check_amount(row["initial"], saved["initial_kg_m3"][i], mass, volume)
        _check_amount(row["final"], density[i], mass, volume)
        assert row["initial"]["mol_m3"] == saved["initial_mol_m3"][i]
        for field in ("replacement", "target_change", "other_processes"):
            assert row[field] == {"mol_m3": 0, "mol": 0, "kg_m3": 0, "kg": 0}
        change = signs[i] * extent
        assert abs(final[i] - initial[i] - change) <= 2e-13 * max(
            initial[i], extent
        )
        _check_amount(row["chemistry"], change * mass, mass, volume)
        assert row["chemistry"]["mol_m3"] == change

    for name, weights in (
        ("N", [1, 0, 1]),
        ("H", [0, 1, 1]),
        ("O", [2, 2, 4]),
        ("mass", masses),
    ):
        budget = (
            report["mass_kg"] if name == "mass" else report["atoms_mol"][name]
        )
        for basis, scale in (("per_m3", 1), ("per_box", volume)):
            _check_balance(
                budget[basis],
                fsum(initial * weights * scale),
                final * weights * scale,
                rtol=2e-13,
            )
    payload = report.copy()
    digest = payload.pop("sha256")
    assert digest == _fingerprint(payload)


def test_falloff_inventory_corruption(case):
    """Reject reversed molar transfers and inconsistent oxygen totals."""
    box = bind_closed_box(**case)
    state = box.aerosol(3)
    gas = GasChemistry(box.bound, ChemistrySolver(rtol=1e-10, atol=1e-24))
    gas.initialize_budget(state)
    gas.execute(state, 100)
    initial = np.array([1e9, 1e9, 0]) / 6.02214076e17
    dose = 1e9 * _reference(300, 1e5)[5] * 100
    loss = initial[0] * dose / (1 + dose)
    _check_inventory(state, gas.report(state), initial, loss, 3)

    def reject(report):
        # Exercise the physical checks even with a valid checksum.
        del report["sha256"]
        report["sha256"] = _fingerprint(report)
        with pytest.raises(AssertionError):
            _check_inventory(state, report, initial, loss, 3)

    for unit in ("mol", "mol_m3"):
        report = gas.report(state)
        report["species"]["NO2"]["chemistry"][unit] *= -1
        reject(report)

    # Each total alone is inside tolerance, but their difference is not.
    report = gas.report(state)
    oxygen = report["atoms_mol"]["O"]["per_box"]
    oxygen["initial"] *= 1 + 1.8e-13
    oxygen["final"] *= 1 - 1.8e-13
    oxygen["residual"] = 0
    reject(report)


@pytest.mark.parametrize(
    "solver",
    [_FALLOFF_SOLVER, ChemistrySolver(rtol=1e-12, atol=1e-26, max_step=0.5)],
    ids=["baseline", "refined"],
)
@pytest.mark.parametrize(
    "pressure", [100, 1.38065e-17 * 300 * 4e-12 / 1.9e-31, 1e7]
)
@pytest.mark.parametrize("volume", [0.25, 3.0])
@pytest.mark.parametrize("doses", [(1e9, 1e9, 0), (2e9, 3e8, 5e7)])
def test_falloff_restart(case, tmp_path, pressure, volume, doses, solver):
    """Compare every saved component to the integrated association law."""
    a, b, product = doses
    data = case["inputs"]
    data["pressure_Pa"] = pressure
    for col, value in zip(data["columns"], doses, strict=True):
        col["initial"] = value
    box = bind_closed_box(**case)
    state = box.aerosol(volume)
    initial_density = state.gas.concentration.copy()
    gas = GasChemistry(box.bound, solver)
    gas.initialize_budget(state)
    run = CPUSimulation(state, gas, time_step=100)
    k = _reference(300, pressure)[5]
    initial = np.array([a, b, product]) / 6.02214076e17

    def check_stop(start, stop):
        if stop:
            run.step(stop)
        if a == b:
            loss = a * a * k * stop / (1 + a * k * stop)
        else:
            # The difference a-b is constant and B/A decays exponentially.
            u = -expm1(-(a - b) * k * stop)
            loss = a * b * u / (a - b + b * u)
        snapshot = run.snapshot()
        report = gas.report(snapshot)
        assert report["box"]["inputs"] == data
        assert report["origin_s"] == 0 and report["start_s"] == start
        assert run.time == report["time_s"] == stop
        assert report["box"]["selection_sha256"] == selection["sha256"]
        channel = selection["reactions"][0]["id"]
        assert list(report["channels"]) == [channel]
        if stop == 0:
            assert run.completed_steps == 0
            assert report["channels"][channel]["extent_mol_m3"] == 0
            assert report["channels"][channel]["extent_mol"] == 0
            np.testing.assert_array_equal(
                snapshot.gas.concentration, initial_density
            )
            np.testing.assert_array_equal(
                report["box"]["initial_kg_m3"], initial_density[0]
            )
        _check_inventory(
            snapshot, report, initial, loss / 6.02214076e17, volume, solver
        )

    selection = json.loads(case["lock_path"].read_bytes())
    check_stop(0, 0)
    check_stop(0, 10)
    check_stop(10, 50)
    path = tmp_path / "association.npz"
    save_cpu_checkpoint(run.checkpoint(), path)
    saved = load_cpu_checkpoint(path)
    fresh = GasChemistry(bind_closed_box(**case).bound, solver)
    restored = CPUSimulation.resume(saved, fresh)

    def compare_restart(steps):
        resumed, original = restored.snapshot(), run.snapshot()
        assert restored.time == run.time
        assert restored.completed_steps == run.completed_steps == steps
        assert _stored(resumed) == _stored(original)
        report = fresh.report(resumed)
        assert report["origin_s"] == 0 and report["time_s"] == run.time
        assert report == gas.report(original)

    compare_restart(2)
    check_stop(50, 100)
    restored.step(100)
    compare_restart(3)

    data["pressure_Pa"] = 1e5
    changed = GasChemistry(bind_closed_box(**case).bound, solver)
    with pytest.raises(ValueError, match="configuration|incompatible"):
        CPUSimulation.resume(saved, changed)


def test_stale_falloff_map(case):
    """Reject a changed gas layout before touching the ledger or densities."""
    box = bind_closed_box(**case)
    state = box.aerosol(3)
    gas = GasChemistry(box.bound)
    gas.initialize_budget(state)
    state.gas.name.reverse()
    before = _stored(state)
    with pytest.raises(ValueError, match="layout"):
        gas.execute(state, 10)
    assert _stored(state) == before


def test_trial_exhaustion(case):
    """One 1 s trial cannot commit any part of the requested 10 s."""
    box = bind_closed_box(**case)
    state = box.aerosol(3)
    gas = GasChemistry(box.bound, ChemistrySolver(max_trials=1, first_step=1))
    gas.initialize_budget(state)
    run = CPUSimulation(state, gas, time_step=10)
    before = _stored(run.snapshot())
    with pytest.raises(RuntimeError, match="trial budget"):
        run.step(10)
    assert (run.time, run.completed_steps) == (0, 0)
    assert _stored(run.snapshot()) == before


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("initialized", [False, True])
def test_falloff_requires_native_cpu(case, device, initialized):
    """Reject at adapter planning or, with a budget, state preflight."""
    wp = pytest.importorskip("warp")
    wp.init()
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter
    from particula.execution.prepared import PreparedSimulation

    with (
        mock.patch.object(
            GasChemistryAdapter,
            "plan",
            autospec=True,
            side_effect=GasChemistryAdapter.plan,
        ) as plan,
        mock.patch.object(
            PreparedSimulation, "_upload", wraps=PreparedSimulation._upload
        ) as upload,
    ):
        _check_falloff_preparation(case, device, initialized)
    upload.assert_not_called()
    assert plan.call_count == (0 if initialized else 1)


def _check_falloff_preparation(case, device, initialized):
    """Exercise the real preparation guards and synchronize both sides."""
    import warp as wp
    from particula import ProcessRegistry
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter

    box = bind_closed_box(**case)
    gas = GasChemistry(box.bound)
    state = box.aerosol(0.25)
    registry: ProcessRegistry[GasChemistryAdapter] = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    if initialized:
        gas.initialize_budget(state)
        gas.execute(state, 10)
    before = _stored(state)
    wp.synchronize_device(device)
    with pytest.raises(
        NotImplementedError, match="gas budgets require native CPU"
    ):
        gas.prepare(
            state,
            time=10 if initialized else 0,
            time_step=1,
            device=device,
            process_registry=registry,
        )
    wp.synchronize_device(device)
    assert _stored(state) == before
    if initialized:
        assert gas.report(state)["time_s"] == 10
    else:
        assert not state.fields.specs


def test_signed_activation(release):
    """Generated EAM reaction 46 has +270/T, hence negative Ea."""
    catalog, sources = release
    (row,) = catalog.selection([sources["e3sm"]["id"] + "/lno_ho2"])[
        "reactions"
    ]
    rate = row["mechanism"]["reactions"][0]["rate"]
    assert rate["Ea_J_per_mol"] < 0
    for t in (220, 300, 320):
        k = rate["A"] * exp(-rate["Ea_J_per_mol"] / (8.31446261815324 * t))
        assert k == pytest.approx(
            3.3e-12 * exp(270 / t) * 6.02214076e17, rel=3e-14, abs=0
        )


def test_requirements_and_replay(case, release):
    """Only the dedicated binding can resolve the material and collider."""
    catalog, _ = release
    report = catalog.requirements(lock_path=case["lock_path"])
    assert report["network_issue"]
    required = {i["quantity"]: i for i in report["inputs"]}
    assert required["pressure"]["status"] == "required"
    assert required["effective coefficient"]["units"] == "m^3/mol/s"
    assert {
        i["species"]
        for i in report["inputs"]
        if i["quantity"] == "initial concentration"
    } == {"NO2", "HO2", "HO2NO2"}
    box = bind_closed_box(**case)
    case["inputs"] = box.to_dict()
    assert bind_closed_box(**case).bound == box.bound
    case["inputs"]["inputs"]["pressure_Pa"] = 99999
    with pytest.raises(BoxInputError, match="replay"):
        bind_closed_box(**case)
    with pytest.raises(ValueError, match="lock"):
        box.bound.mechanism.bind(box.gas)
    with pytest.raises(ValueError, match="freely"):
        GasChemistry(box.bound, prescribed=["HO2"])
    with pytest.raises(ValueError, match="pressure"):
        box.bound.kinetics(300)
    declaration = box.bound.mechanism.to_dict()
    declaration["reactions"][0]["products"] = {"gas:HO2NO2": 2}
    with pytest.raises(ValueError, match="isolated"):
        ReactionMechanism.from_dict(declaration)


def test_falloff_binding_integrity(case):
    """Direct diagnostics and native setup require the same locked layout."""
    box = bind_closed_box(**case)
    for patch in (
        dict(orders=((1, 1, 1),)),
        dict(orders=((True, False, True),)),
        dict(stoichiometry=((-1, 2, -1),)),
        dict(catalog_channels=()),
        dict(catalog_record=None),
        dict(catalog_record="{}"),
        dict(catalog_record="[]"),
        dict(catalog_record='{"inputs":null}'),
        dict(catalog_record='{"inputs":[]}'),
        dict(catalog_record='{"inputs":{}}'),
        dict(catalog_record="invalid JSON"),
        dict(catalog_record=box.to_dict()),
    ):
        modified = replace(box.bound, **patch)
        with pytest.raises(ValueError):
            modified.kinetics(300, pressure=1e5)
        with pytest.raises(ValueError):
            GasChemistry(modified)


def test_scalar_grid(case):
    """Allow real scalar conditions independently of the recorded start."""
    bound = bind_closed_box(**case).bound
    for dtype in (np.float32, np.float64, np.int32, np.int64, np.uint32):
        for temp, pressure in np.array([[220, 100], [320, 10_000_000]], dtype):
            kin = bound.kinetics(temp, pressure=pressure)
            expected = _reference(int(temp), int(pressure))[6]
            assert kin.coefficients[0] == pytest.approx(expected, rel=3e-14)
    for value in (
        True,
        np.bool_(True),
        np.timedelta64(300, "s"),
        np.array(300),
        np.array([300]),
        np.complex128(300),
        np.float32(np.inf),
        np.float64(np.nan),
        np.int32(90),
    ):
        with pytest.raises(ValueError, match="temperature_k"):
            ho2no2_rate(temperature_k=value, pressure_pa=1e5)
        with pytest.raises(ValueError, match="pressure_pa"):
            ho2no2_rate(temperature_k=300, pressure_pa=value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("temperature_K", 219),
        ("temperature_K", 321),
        ("pressure_Pa", 99),
        ("pressure_Pa", 1e7 + 1),
        ("pressure_Pa", float("nan")),
        ("pressure_Pa", True),
        ("falloff", "TROE"),
        ("efficiencies", {}),
        ("photolysis", {}),
        ("units", "ppm/min"),
    ],
)
def test_inputs(case, field, value):
    """Reject unsupported units, conditions and foreign inputs."""
    case["inputs"][field] = value
    with pytest.raises(BoxInputError):
        bind_closed_box(**case)


def test_opt_in(case):
    """Require explicit selection and reject an extra collider column."""
    data = case["inputs"]
    del data["falloff"]
    with pytest.raises(BoxInputError, match="falloff"):
        bind_closed_box(**case)
    data["falloff"] = "e3sm_ho2no2"
    data["columns"].append(dict(data["columns"][0], name="M"))
    with pytest.raises(BoxInputError, match="only"):
        bind_closed_box(**case)


@pytest.mark.parametrize(
    "key,label",
    [
        ("waccm", "tag_NO2_HO2"),
        ("waccm", "usr_NO2_aer"),
        ("e3sm", "uci7"),
        ("camx", "17"),
    ],
)
def test_other_sources(case, release, key, label):
    """Keep other source families and the reverse channel blocked."""
    catalog, sources = release
    catalog.export(
        [sources[key]["id"] + "/" + label], case["lock_path"], target="lock"
    )
    with pytest.raises(BoxInputError, match="isolated"):
        bind_closed_box(**case)
    del case["inputs"]["falloff"]
    with pytest.raises(BoxInputError, match="selection"):
        bind_closed_box(**case)


def test_rehashed_expression(case):
    """An internally consistent lock need not be the pinned source."""
    path = case["lock_path"]
    lock = json.loads(path.read_text())
    del lock["sha256"]
    lock["reactions"][0]["expression"] += ",unknown()"
    lock["sha256"] = _fingerprint(lock)
    path.write_text(json.dumps(lock))
    with pytest.raises(BoxInputError, match="isolated"):
        bind_closed_box(**case)


def test_changed_pressure(case, monkeypatch):
    """Read current pressure on every step and reject before publication."""
    box = bind_closed_box(**case)
    proc = GasChemistry(box.bound, ChemistrySolver(rtol=1e-10, atol=1e-24))
    monkeypatch.setattr(
        "particula.dynamics.chemistry.catalog.closed_box._falloff_box",
        lambda *args: pytest.fail("rebuilt the locked box after process setup"),
    )
    state = box.aerosol(1)
    proc.initialize_budget(state)
    initial = state.gas.concentration.copy()
    state.environment.pressure[:] = 99
    with pytest.raises(BoxInputError, match="pressure"):
        proc.execute(state, time_step=10)
    np.testing.assert_array_equal(state.gas.concentration, initial)
    state.environment.pressure[:] = 1e7
    proc.execute(state, time_step=10)
    k = _reference(300, 1e7)[5]
    assert state.gas.concentration[0, 0] / initial[0, 0] == pytest.approx(
        1 / (1 + 1e10 * k), rel=3e-8, abs=0
    )


def test_inventory(tmp_path):
    """Cover all configurations, including alternatives and denied rows."""
    output = tmp_path / "matrix"
    inventory(output)
    data = json.loads((output / "matrix.json").read_bytes())
    snapshots = data["snapshots"]
    assert len(snapshots) == 10
    expected = {snap["snapshot"]["id"]: snap for snap in snapshots.values()}
    seen = set()
    cam = {}
    with (output / "rates.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            assert row["id"] not in seen
            seen.add(row["id"])
            snapshot = expected[row["snapshot"]]
            if snapshot is snapshots["waccm"]:
                cam[row["id"].split("/")[-1]] = row
            assert snapshot["owner"]
            assert row["inputs"] and all(
                "units" in snapshot["inputs"][index] for index in row["inputs"]
            )
            if row["id"].endswith("/usr_NO2_aer"):
                assert {"routine", "heterogeneous"} <= set(row["tags"])
                assert row["source_atom_delta"] == {"H": 1, "O": 0.5}
                assert row["export_issue"]
            if row["id"].endswith(("/HO2NO2f", "/tag_NO2_HO2")):
                assert {"third_body", "falloff", "paired_fixed_M"} <= set(
                    row["tags"]
                )
                assert row["export_issue"]
    assert len(seen) == 19655
    assert snapshots["e3sm"]["counts"]["paired_fixed_M"] == 10
    assert snapshots["waccm"]["counts"]["paired_fixed_M"] == 32
    assert snapshots["waccm"]["counts"]["adjusted"] == 2
    assert snapshots["mcm"]["counts"]["pool"] == 125
    assert snapshots["mcm-full"]["counts"]["pool"] == 2525
    (channel,) = data["ro2"]["channels"].values()
    assert channel["dependencies"]["ro2_diagnostic"]["reactant"] == "C66O2"
    _check_cam_routines(cam)
    assert snapshots["mcm-full"]["counts"]["named"] > 6000
    assert snapshots["camx"]["counts"]["orders"] == 13
    assert snapshots["pmcamx"]["counts"]["orders"] == 11


def _check_cam_routines(cam):
    """Pin host-only dependencies that are absent from the deck expression."""
    row = cam["usr_NH4_strat_tau"]
    assert row["line"] == 1148 and row["raw_expression"] == "6.34e-08"
    assert row["tags"] == ["adjusted"]
    assert row["unknown"] == ["NH4", "NHDEP"]
    assert row["blockers"]["unmapped"] and row["export_issue"]
    note = " ".join(row["review"])
    assert "6.34e-08 1/s" in note and "troplevchem(i)" in note
    assert "retains the base at the boundary" in note
    assert "zero for k = tropchemlev(i)+1:pver" in note
    assert "mo_usrrxt.F90:265,455,1397-1407" in note

    row = cam["ST80_25_tau"]
    assert row["line"] == 1215 and row["raw_expression"] == "4.63e-07"
    assert row["tags"] == ["adjusted"]
    assert row["unknown"] == ["ST80_25"] and row["export_issue"]
    assert {"missing_side", "unmapped"} <= row["blockers"].keys()
    note = " ".join(row["review"])
    assert "zero for k = 1:troplev(i)" in note
    assert "4.63e-07 1/s for k > troplev(i)" in note
    assert "200 ppbv" in note and "pmid < 8000 Pa" in note
    assert "mo_gas_phase_chemdr.F90:82,351-352,899-905" in note

    for label, line, source, tags in (
        ("usr_CO_OH_b", 911, "730-743", {"third_body", "falloff"}),
        ("usr_HNO3_OH", 792, "690-697", {"third_body", "falloff"}),
        ("usr_HO2_HO2", 764, "749-762", {"third_body", "water_density"}),
        ("usr_SO3_H2O", 1132, "641-655", {"water_density"}),
        ("usr_CH3COCH3_OH", 968, "834-839", set()),
        ("usr_MCO3_NO2", 999, "769-771", {"paired_fixed_M", "third_body"}),
    ):
        row = cam[label]
        assert row["line"] == line
        assert set(row["tags"]) == tags | {"routine", "compound"}
        assert row["blockers"]["rate_law"] and row["export_issue"]
        note = " ".join(row["review"])
        assert f"mo_usrrxt.F90:{source}" in note and "T (K)" in note
        if "third_body" in tags or "water_density" in tags:
            assert "M (molecule/cm^3)" in note
        if "water_density" in tags:
            assert "h2ovmr" in note and "mol/mol" in note
            assert "invariant H2O" in note
    assert "usrrxt_hrates" in " ".join(cam["usr_HO2_HO2"]["review"])
    pairs = {
        "usr_CL2O2_M": "tag_CLO_CLO_M",
        "usr_HO2NO2_M": "tag_NO2_HO2",
        "usr_N2O5_M": "tag_NO2_NO3",
        "usr_PAN_M": "tag_CH3CO3_NO2",
        "usr_MPAN_M": "usr_MCO3_NO2",
        "usr_PBZNIT_M": "tag_ACBZO2_NO2",
    }
    assert {k for k, v in cam.items() if "reverse" in v["tags"]} == set(pairs)
    for label, forward in pairs.items():
        row = cam[label]
        assert row["forward_id"] == cam[forward]["id"]
        assert row["export_issue"] and cam[forward]["export_issue"]
        assert {"routine", "compound", "third_body", "paired_fixed_M"} <= set(
            row["tags"]
        )
        assert ("falloff" in row["tags"]) == ("falloff" in cam[forward]["tags"])
        assert forward in " ".join(row["review"])


@pytest.mark.parametrize("missing", ["type", "rate", "nonmapping"])
def test_malformed_export(release, tmp_path, monkeypatch, capsys, missing):
    """The falloff guard must preserve the native parser's CLI diagnostics."""
    catalog, sources = release
    path, dest = tmp_path / "bad.lock", tmp_path / "native.json"
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "db"))
    catalog.export([sources["e3sm"]["id"] + "/lno_ho2"], path, target="lock")
    lock = json.loads(path.read_text())
    del lock["sha256"]
    reaction = lock["reactions"][0]["mechanism"]["reactions"][0]
    expected = "unsupported rate type None"
    if missing == "type":
        del reaction["rate"]["type"]
    elif missing == "rate":
        del reaction["rate"]
        expected = "missing fields {'rate'}"
    else:
        reaction["rate"] = "e3sm_ho2no2"
    lock["sha256"] = _fingerprint(lock)
    path.write_text(json.dumps(lock))
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "chem",
                "export",
                "--lock",
                str(path),
                "--output",
                str(dest),
                "--json",
            ]
        )
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert not output.out and expected in json.loads(output.err)["error"]
    assert not dest.exists()


def test_forged_preconversion(case, release, tmp_path):
    """A rehashed lock cannot package the special law as generic chemistry."""
    catalog, _ = release
    path = case["lock_path"]
    mechanism = bind_closed_box(**case).bound.mechanism.to_dict()
    lock = json.loads(path.read_text())
    del lock["sha256"]
    (row,) = lock["reactions"]
    mechanism["reactions"][0]["id"] = row["source_id"]
    row.update(mechanism=mechanism, native_issue="")
    lock["sha256"] = _fingerprint(lock)
    path.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="catalog gas reaction"):
        catalog.requirements(lock_path=path)
    with pytest.raises(ValueError, match="original isolated"):
        catalog.export([], tmp_path / "native.json", lock_path=path)


def test_dry_basis(case):
    """Subtract water only for initial mixing ratios, never from the bath."""
    data = case["inputs"]
    data.update(units="ppb", air_basis="dry", water_pressure_Pa=2000)
    for column in data["columns"][:2]:
        column["initial"] = 2.0
    box = bind_closed_box(**case)
    initial = 2e-9 * 98000 / (8.31446261815324 * 300)
    np.testing.assert_allclose(
        box.to_dict()["initial_mol_m3"],
        [initial, initial, 0],
        rtol=3e-14,
        atol=0,
    )
    proc = GasChemistry(box.bound, ChemistrySolver(rtol=1e-10, atol=1e-24))
    state = box.aerosol(1)
    proc.initialize_budget(state)
    proc.execute(state, time_step=1)
    expected = initial / (1 + initial * _reference(300, 100000)[6])
    assert state.gas.concentration[0, 0] / 0.046005 == pytest.approx(
        expected, rel=3e-8, abs=0
    )


def test_falloff_citations(case, release):
    """Only a published reaction 54 update uses the EAM source and fit."""
    from particula import citations
    from particula.citations._catalog import load_catalog
    from particula.dynamics.chemistry.catalog import ChemistryCatalog

    with citations.collect() as setup:
        load_catalog()
        catalog, sources = release
        reader = ChemistryCatalog(catalog.path, read_only=True)
        reader.show(sources["e3sm"]["id"] + "/HO2NO2f")
        box = bind_closed_box(**case)
        process = GasChemistry(box.bound, _FALLOFF_SOLVER)
        state = box.aerosol(0.25)
        process.initialize_budget(state)
    assert not setup.cite().snapshots()
    owner = CPUSimulation(state, process, time_step=10, capture_citations=True)
    owner.step(10)
    with citations.collect() as calls:
        process.execute(state, 10)
    assert (
        owner.snapshot().gas.concentration.tobytes()
        == state.gas.concentration.tobytes()
    )
    works = calls.cite().data()["works"]
    assert set(owner.cite(mode="observed").data()["works"]) == set(works)
    assert set(works) == {"Particula", "E3SMv300"}
    assert {
        (use["scope"], use["category"], use["priority"])
        for use in works["E3SMv300"]["uses"]
    } == {
        ("gas.chemistry.eam.ho2no2", "Process", "P1"),
        ("gas.chemistry.eam.falloff", "Implementation", "P2"),
        ("gas.chemistry.eam.falloff", "Parameterization", "P2"),
    }


def test_replaced_falloff_conversion(case, monkeypatch):
    """The locked channel cannot establish that the host rate was used."""
    from particula import citations
    from particula.dynamics.chemistry.catalog.e3sm import HO2NO2Rate

    box = bind_closed_box(**case)
    process = GasChemistry(box.bound, _FALLOFF_SOLVER)
    state = box.aerosol(0.25)
    process.initialize_budget(state)
    monkeypatch.setattr(HO2NO2Rate, "m3_per_mol_s", property(lambda self: 0.0))
    with citations.collect() as calls:
        process.execute(state, 10)
    assert not calls.cite().snapshots()
