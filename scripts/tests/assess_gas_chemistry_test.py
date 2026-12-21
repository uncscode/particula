"""Test physical comparisons, evidence and denials for the CUDA assessment."""

from copy import deepcopy

import numpy as np
import pytest
import warp as wp
from particula.dynamics.chemistry.adapter import GasChemistryAdapter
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


@pytest.fixture(scope="module")
def locks(tmp_path_factory):
    """Rebuild the two pinned selections once from local release inputs."""
    return dict(selections(tmp_path_factory.mktemp("locks")))


@pytest.mark.parametrize("key", ["waccm", "mcm"])
@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_closed_titration(locks, key, device):
    """Compare both doses, column orders and volume scales, including restart."""
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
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
            compare(case, actual, reports)
            aligned.append(actual)
        np.testing.assert_array_equal(*aligned)


def test_titration_preflight(locks):
    """Reject an invalid unit, stale map and resident ledger before upload."""
    case = titration("mcm", locks["mcm"], True, False, 1)
    data = case.source["inputs"]
    with pytest.raises(IncompatibleBoxInputError, match="units"):
        bind_closed_box(
            lock_path=locks["mcm"], inputs=data | {"units": "mol/cm^3"}
        )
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
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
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
