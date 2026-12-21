"""Test physical comparisons, evidence and denials for the CUDA assessment."""

from copy import deepcopy

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.process import GasChemistry
from scripts import assess_gas_chemistry as study
from scripts.gas_chemistry_checks import align, check_work, compare
from scripts.gas_chemistry_fixtures import (
    conversion,
    decay,
    selections,
    titration,
)


def _require_device(device):
    if device != "numpy":
        wp = pytest.importorskip("warp")
        if device.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("CUDA device unavailable")


@pytest.fixture(scope="module")
def locks(tmp_path_factory):
    """Rebuild the two pinned selections once from local release inputs."""
    return dict(selections(tmp_path_factory.mktemp("locks")))


@pytest.mark.parametrize("key", ["waccm", "mcm"])
@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_closed_titration(locks, key, device):
    """Compare both doses, column orders and volume scales, including restart."""
    _require_device(device)
    for trace in (True, False):
        aligned = []
        for reverse in (False, True):
            case = titration(key, locks[key], trace, reverse, 2)
            np.testing.assert_allclose(
                align(case, case.state), case.initial, rtol=1e-14, atol=0
            )
            actual, evidence = study.observe(case, device)
            reports = evidence["cpu_budget"]
            assert len(reports) == (2 if device == "numpy" else 0)
            assert evidence["restart"]["from_s"] == case.step
            assert evidence["time_s"] == [case.step, 2 * case.step]
            compare(case, actual, reports, device=device)
            aligned.append(actual)
        np.testing.assert_array_equal(*aligned)


def test_titration_preflight(locks):
    """Reject an invalid unit before binding."""
    case = titration("mcm", locks["mcm"], True, False, 1)
    data = case.source["inputs"]
    with pytest.raises(IncompatibleBoxInputError, match="units"):
        bind_closed_box(
            lock_path=locks["mcm"], inputs=data | {"units": "mol/cm^3"}
        )


def test_adapter_preflight(locks):
    """Reject a stale map and resident ledger before upload."""
    pytest.importorskip("warp")
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter

    case = titration("mcm", locks["mcm"], True, False, 1)
    gas = case.process
    before = case.state.gas.concentration.copy()
    with pytest.raises(NotImplementedError, match="gas budgets"):
        GasChemistryAdapter().plan(
            GasChemistry(gas.bound, gas.solver, track_budget=True), case.state
        )
    case.state.gas.name.reverse()
    with pytest.raises(ValueError, match="layout"):
        GasChemistryAdapter().plan(gas, case.state)
    np.testing.assert_array_equal(case.state.gas.concentration, before)


def test_detect_signed_ledger_error(locks):
    """A sign change can preserve every endpoint but break the extent audit."""
    case = titration("waccm", locks["waccm"], True, False, 1)
    actual, evidence = study.observe(case, "numpy")
    reports = evidence["cpu_budget"]
    compare(case, actual, reports)
    reports[0]["species"]["NO"]["chemistry"]["mol_m3"] *= -1
    with pytest.raises(AssertionError):
        compare(case, actual, reports)


def test_detect_column_unit_and_inert_errors():
    """Reject a mass-preserving lane swap, scaling mistake or changed tracer."""
    case = decay(True)
    actual, _ = study.observe(case, "numpy")
    compare(case, actual)
    wrong = actual.copy()
    wrong[0, 1] = wrong[0, 1, ::-1]
    with pytest.raises(AssertionError):
        compare(case, wrong)
    with pytest.raises(AssertionError):
        compare(case, actual * 1e6)
    changed = deepcopy(case.state)
    changed.gas.concentration[0, changed.gas.name.index("inert")] *= 2
    with pytest.raises(AssertionError):
        align(case, changed)


def test_missing_work():
    """A successful snapshot cannot qualify a box with no accepted work."""
    solver = conversion("ros3", False).process.solver
    with pytest.raises(ValueError, match="chemistry work"):
        check_work(np.array([[[1, 0, 1, 9], [0, 0, 0, 0]]]), solver)
    with pytest.raises(ValueError, match="ROS3"):
        check_work(np.array([[[1, 0, 0, 0]]]), solver)


@pytest.mark.cuda
def test_assessment_record(locks):
    """Keep independent CPU evidence and the measured CUDA residual separate."""
    _require_device("cuda:0")
    case = titration("mcm", locks["mcm"], True, False, 1)
    row = study.assess(case)
    cpu, cuda = row["numpy"], row["cuda:0"]
    assert len(cpu["cpu_budget"]) == 1 and not cuda["cpu_budget"]
    assert row["source"]["close_oxygen"]
    assert row["species"] == ("NO", "O3", "NO2", "O2")
    np.testing.assert_array_equal(
        row["cuda_minus_numpy_mol_m3"],
        np.asarray(cuda["mol_m3"]) - cpu["mol_m3"],
    )
    assert set(cuda["closed_residual"]) == {
        f"{name}_{scale}"
        for name in ("N_mol", "O_mol", "mass_kg")
        for scale in ("m3", "box")
    }


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_reject_changed_restart_volume(device, monkeypatch):
    """A resumed snapshot can retain the right densities in the wrong volume."""
    _require_device(device)
    name = "_cpu_step" if device == "numpy" else "_device_step"
    sample = getattr(study, name)
    uninterrupted = None

    def changed(owner, *args):
        nonlocal uninterrupted
        if uninterrupted is None:
            uninterrupted = owner
        result = sample(owner, *args)
        if owner is not uninterrupted:
            result[0].particles.volume[:] *= 10
        return result

    monkeypatch.setattr(study, name, changed)
    with pytest.raises(AssertionError):
        study.observe(decay(False), device)


@pytest.mark.parametrize(
    "path",
    [
        ("mass_kg", "per_box", "final"),
        ("mass_kg", "per_m3", "initial"),
        ("atoms_mol", "O", "per_box", "final"),
        ("atoms_mol", "N", "per_m3", "initial"),
        ("species", "NO", "chemistry", "kg"),
        ("species", "O2", "chemistry", "mol"),
        ("species", "O3", "initial", "kg_m3"),
        ("species", "NO2", "final", "kg"),
    ],
)
def test_reject_corrupt_inventory(locks, path):
    """Detect a corrupted field even with intact endpoints and residuals."""
    case = titration("waccm", locks["waccm"], True, True, 2)
    actual, evidence = study.observe(case, "numpy")
    reports = evidence["cpu_budget"]
    row = reports[0]
    for key in path[:-1]:
        row = row[key]
    row[path[-1]] *= -10
    with pytest.raises(AssertionError):
        compare(case, actual, reports)


def test_require_all_budget_reports(locks):
    """Every accepted CPU interval needs its own report."""
    case = titration("mcm", locks["mcm"], True, True, 2)
    actual, evidence = study.observe(case, "numpy")
    for partial in ([], evidence["cpu_budget"][:1]):
        with pytest.raises(ValueError, match="report count"):
            compare(case, actual, partial)


def test_ros3_work_bounds():
    """Rejected trials can stop before factorization or after one stage."""
    solver = conversion("ros3", False).process.solver
    check_work(np.array([[[1, 1, 1, 9], [1, 1, 2, 12]]]), solver)
    for counts in ([1, 0, 7, 3], [1, 0, 2, 9], [1, 0, 1, 8], [1, 1, 1, 10]):
        with pytest.raises(ValueError, match="ROS3"):
            check_work(np.array([[counts]]), solver)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_resident_ros3_rejections(device):
    """A factorized rejection completes either one stage or all three."""
    solver = conversion("ros3", False).process.solver
    check_work(
        np.array([[[1, 1, 1, 9], [1, 1, 2, 12], [1, 1, 2, 18]]]),
        solver,
        device=device,
    )
    for solves in (9, 10, 15):
        work = np.array([[[1, 1, 2, solves]]])
        with pytest.raises(ValueError, match="resident ROS3"):
            check_work(work, solver, device=device)
        check_work(work, solver, device="numpy")


@pytest.mark.parametrize(
    "work",
    [
        np.array([[[np.iinfo(np.int64).max, 1, 0, 0]]]),
        np.array([[[1, np.iinfo(np.uint64).max, 0, 0]]], dtype=np.uint64),
        np.array([[[1, -1, 0, 0]]]),
        np.array([[[1.5, 0, 0, 0]]]),
        np.array([[[True, False, False, False]]]),
        np.array([[[1, 0, 0]]]),
        np.empty((0, 1, 4), dtype=np.int64),
        np.ma.array([[[1, 0, 0, 0]]], mask=[[[False, True, False, False]]]),
    ],
)
def test_malformed_work(work):
    """Reject missing, fractional or overflowing counts before qualification."""
    solver = conversion("rk23", False).process.solver
    with pytest.raises(ValueError, match="chemistry work"):
        check_work(work, solver)


def test_reject_inconsistent_residual(locks):
    """Two small residuals with opposite signs can disagree beyond the limit."""
    case = titration("mcm", locks["mcm"], False, True, 1)
    actual, evidence = study.observe(case, "numpy")
    reports = evidence["cpu_budget"]
    # Perturb a product inside its component and inventory tolerances.
    # The reported N residual now has the opposite sign to the true change.
    actual[0, 0, 2] += 0.6e-12 * actual[0, 0, 2]
    nitrogen = reports[0]["atoms_mol"]["N"]["per_box"]
    nitrogen["residual"] = -0.9e-12 * nitrogen["initial"]
    with pytest.raises(ValueError, match="unclosed CPU ledger"):
        compare(case, actual, reports)
