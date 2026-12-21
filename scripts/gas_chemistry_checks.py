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
    np.testing.assert_array_equal(
        sample.environment.pressure, case.state.environment.pressure
    )
    np.testing.assert_array_equal(gas.partitioning, initial.partitioning)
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


def check_work(work, solver, device="numpy"):
    """Validate integer counts per interval and box on the selected backend."""
    if np.ma.isMaskedArray(work):
        raise ValueError("masked chemistry work")
    counts = np.asarray(work)
    if (
        counts.dtype.kind not in "iu"
        or not counts.size
        or counts.shape[-1:] != (len(WORK),)
    ):
        raise ValueError("expected four integer chemistry work counters")

    # These fixtures are small. Use Python integers so corrupted fixed-width
    # counters cannot wrap when summing trials or scaling stage counts.
    for row in counts.reshape(-1, len(WORK)).tolist():
        accepted, rejected, factors, solves = row
        trials = accepted + rejected
        if min(row) < 0 or not accepted or trials > solver.max_trials:
            raise ValueError("missing or invalid chemistry work")
        if solver.method == "ros3":
            if not (
                accepted <= factors <= trials
                and 9 * accepted <= solves <= 9 * factors
            ):
                raise ValueError("invalid ROS3 work")
            # Warp always completes the first stage after factorization.
            # The other two stages run together. NumPy can fail mid-stage.
            extra = solves - 3 * factors
            if device != "numpy" and (extra < 6 * accepted or extra % 6):
                raise ValueError("invalid resident ROS3 work")
        elif factors or solves:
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
    np.testing.assert_equal(sorted(report["species"]), sorted(case.names))
    np.testing.assert_equal(sorted(report["atoms_mol"]), ["N", "O"])
    gas = case.state.gas
    density = gas.concentration[0].copy()
    np.testing.assert_array_equal(report["box"]["initial_kg_m3"], density)
    np.testing.assert_allclose(
        report["box"]["initial_mol_m3"],
        density / gas.molar_mass,
        rtol=BUDGET_RTOL,
        atol=0,
    )
    for index, name in enumerate(case.names):
        mass = case.masses[index]
        density[gas.name.index(name)] = actual[0, index] * mass
        row = report["species"][name]
        for key, amount, rtol in (
            ("initial", case.initial[0, index], BUDGET_RTOL),
            ("final", actual[0, index], BUDGET_RTOL),
            ("chemistry", NET[index] * extent, COMPONENT_RTOL),
            ("replacement", 0, 0),
            ("target_change", 0, 0),
            ("other_processes", 0, 0),
        ):
            np.testing.assert_allclose(
                [row[key][unit] for unit in ("mol_m3", "mol", "kg_m3", "kg")],
                amount * np.array([1, volume, mass, mass * volume]),
                rtol=rtol,
                atol=0,
            )
    np.testing.assert_allclose(
        report["final_kg_m3"], density, rtol=BUDGET_RTOL, atol=0
    )


def _check_totals(report, key, scale, start, end):
    """Check reported totals against independent active-gas inventories."""
    budget = (
        report["mass_kg"]
        if key == "mass_kg"
        else report["atoms_mol"][key.removesuffix("_mol")]
    )
    entry = budget[scale]
    np.testing.assert_equal(
        [entry["external"], entry["other_processes"]], [0, 0]
    )
    np.testing.assert_allclose(
        [entry["initial"], entry["final"]],
        [start, end],
        rtol=BUDGET_RTOL,
        atol=0,
    )
    # Judge roundoff against the starting inventory, never a near-zero
    # residual or a scale supplied by the ledger being checked.
    residual = entry["residual"]
    limit = BUDGET_RTOL * start
    if not (abs(residual) <= limit and abs(residual - (end - start)) <= limit):
        raise ValueError("unclosed CPU ledger")


def compare(case, actual, reports=(), *, device="numpy", refinement=False):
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
        required = len(expected) if device == "numpy" else 0
        if len(reports) != required:
            raise ValueError("unexpected budget report count")
        for i, report in enumerate(reports):
            _ledger(case, report, expected[i], actual[i], (i + 1) * case.step)
    budgets = {}
    for key, factors in weights.items():
        initial = case.initial @ factors
        values = actual @ factors
        for suffix, scale, unit in (
            ("_m3", 1, "per_m3"),
            ("_box", case.state.particles.volume, "per_box"),
        ):
            start = np.broadcast_to(initial * scale, values.shape)
            end = values * scale
            np.testing.assert_allclose(end, start, rtol=BUDGET_RTOL, atol=0)
            for i, report in enumerate(reports):
                _check_totals(report, key, unit, start[i, 0], end[i, 0])
            budgets[key + suffix] = (end - start).tolist()
    return dict(error_mol_m3=errors, closed_residual=budgets)
