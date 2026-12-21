"""Check native observations independently of kinetic and budget kernels."""

import numpy as np
from scripts.catalog_box_checks import BUDGET_RTOL, COMPONENT_RTOL
from scripts.gas_chemistry_fixtures import NET

WORK = ("accepted", "rejected", "factorizations", "linear_solves")


def align(case, sample):
    """Validate the full layout and return active mol/m³ in reference order."""
    gas = sample.gas
    initial = case.state.gas
    np.testing.assert_array_equal(
        sample.particles.volume, case.state.particles.volume
    )
    np.testing.assert_array_equal(
        sample.environment.temperature, case.state.environment.temperature
    )
    np.testing.assert_array_equal(gas.name, initial.name)
    np.testing.assert_array_equal(gas.molar_mass, initial.molar_mass)
    active = [gas.name.index(n) for n in case.names]
    np.testing.assert_allclose(
        gas.molar_mass[active], case.masses, rtol=1e-14, atol=0
    )
    inert = [i for i, n in enumerate(gas.name) if n not in case.names]
    np.testing.assert_array_equal(
        gas.concentration[:, inert], initial.concentration[:, inert]
    )
    if not np.all(np.isfinite(gas.concentration) & (gas.concentration >= 0)):
        raise ValueError("invalid accepted inventory")
    return gas.concentration[:, active] / case.masses


def check_work(work, solver):
    """Validate per-box interval counters, including fresh device work."""
    accepted, rejected, factors, solves = np.moveaxis(work, -1, 0)
    if (
        np.any(work < 0)
        or np.any(accepted == 0)
        or np.any(accepted + rejected > solver.max_trials)
    ):
        raise ValueError("missing or invalid chemistry work")
    if solver.method == "ros3":
        if np.any(factors < accepted) or np.any(solves < 3 * accepted):
            raise ValueError("missing ROS3 work")
    elif np.any(factors) or np.any(solves):
        raise ValueError("unexpected RK23 linear solves")


def _ledger(case, report, expected, actual, time):
    """Check signed CPU extents, zero exchange and both inventory scales."""
    volume = case.state.particles.volume[0]
    np.testing.assert_equal(
        [report["volume_m3"], report["time_s"]], [volume, time]
    )
    np.testing.assert_equal(list(report["channels"]), [case.source["id"]])
    channel = report["channels"][case.source["id"]]
    np.testing.assert_equal(channel["orders"], {"gas:NO": 1, "gas:O3": 1})
    np.testing.assert_equal(
        channel["net"],
        dict(
            zip(
                ("gas:" + name for name in case.names),
                NET.tolist(),
                strict=True,
            )
        ),
    )
    extent = expected[0, 3]
    np.testing.assert_allclose(
        [channel["extent_mol_m3"], channel["extent_mol"]],
        [extent, extent * volume],
        rtol=COMPONENT_RTOL,
        atol=0,
    )
    for index, name in enumerate(case.names):
        sign = NET[index]
        row = report["species"][name]
        np.testing.assert_allclose(
            [row["initial"]["mol_m3"], row["final"]["mol_m3"]],
            [case.initial[0, index], actual[0, index]],
            rtol=BUDGET_RTOL,
            atol=0,
        )
        np.testing.assert_allclose(
            row["chemistry"]["mol_m3"],
            sign * extent,
            rtol=COMPONENT_RTOL,
            atol=0,
        )
        for key in ("replacement", "target_change", "other_processes"):
            np.testing.assert_array_equal(list(row[key].values()), 0)
    for budget in (
        report["mass_kg"],
        report["atoms_mol"]["N"],
        report["atoms_mol"]["O"],
    ):
        for scale in ("per_m3", "per_box"):
            entry = budget[scale]
            np.testing.assert_equal(
                [entry["external"], entry["other_processes"]], [0, 0]
            )
            if not abs(entry["residual"]) <= BUDGET_RTOL * entry["initial"]:
                raise ValueError("unclosed CPU ledger")


def compare(case, actual, reports=(), *, refinement=False):
    """Check active lanes and reconstruct closed budgets without inerts."""
    errors = {}
    for key, expected in case.expected.items():
        if not refinement:
            np.testing.assert_allclose(
                actual, expected, rtol=case.rtol, atol=case.atol
            )
        errors[key] = (actual - expected).tolist()
    weights = {"mass_kg": case.masses}
    if case.source:
        expected = case.expected["bimolecular"]
        np.testing.assert_allclose(
            actual - case.initial,
            expected[:, :, 3, None] * NET,
            rtol=COMPONENT_RTOL,
            atol=0,
        )
        weights.update(N_mol=[1, 0, 1, 0], O_mol=[1, 3, 2, 2])
        for i, report in enumerate(reports):
            _ledger(case, report, expected[i], actual[i], (i + 1) * case.step)
    budgets = {}
    for key, factors in weights.items():
        initial = case.initial @ factors
        values = actual @ factors
        for suffix, scale in (
            ("_m3", 1),
            ("_box", case.state.particles.volume),
        ):
            start = np.broadcast_to(initial * scale, values.shape)
            end = values * scale
            np.testing.assert_allclose(end, start, rtol=BUDGET_RTOL, atol=0)
            budgets[key + suffix] = (end - start).tolist()
    return dict(error_mol_m3=errors, closed_residual=budgets)
