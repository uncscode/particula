"""Compare closed native gas chemistry on NumPy and synchronized CUDA.

Run python -m scripts.assess_gas_chemistry for the original Robertson
refinement table. Add --output PATH to also check the closed trajectories,
restart and pinned catalog cases and retain the observations as JSON.
"""

import argparse
import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation
from scipy.integrate import solve_ivp
from scripts.assess_numerical_methods import cases
from scripts.gas_chemistry_checks import WORK, align, check_work, compare
from scripts.gas_chemistry_fixtures import (
    Fixture,
    _permute,
    chamber,
    conversion,
    decay,
    selections,
    titration,
)


def benchmark():
    """Give the dimensionless Robertson reference explicit benchmark scales."""
    state = chamber()
    gas = state.gas
    gas.name[:] = ["A", "B", "C"]
    gas.molar_mass[:] = 0.1
    gas.concentration[:] = [0.1, 0.0, 0.0]
    a, b, c = ("gas:A", "gas:B", "gas:C")
    reactions = []
    for name, reactants, products, k, unit in (
        ("decay", {a: 1}, {b: 1}, 0.04, "1/s"),
        ("exchange", {b: 1, c: 1}, {a: 1, c: 1}, 1e4, "m^3/mol/s"),
        ("dimer", {b: 2}, {b: 1, c: 1}, 3e7, "m^3/mol/s"),
    ):
        reactions.append(
            dict(
                id=name,
                reactants=reactants,
                products=products,
                rate=dict(type="constant", k=k, units=unit),
            )
        )
    mechanism = ReactionMechanism(
        {
            "version": 1,
            "basis": "mol/m^3-air",
            "species": {a: {}, b: {}, c: {}},
            "reactions": reactions,
        }
    )
    return state, mechanism.bind(gas)


def reference(times):
    """Integrate the independently written Stage 2A right-hand side twice."""
    case = next(c for c in cases() if c["name"] == "robertson")
    results = []
    for method in ("Radau", "BDF"):
        sol = solve_ivp(
            case["rate"],
            (0.0, float(times[-1])),
            case["initial"],
            method=method,
            t_eval=times,
            rtol=1e-11,
            atol=[1e-14, 1e-17, 1e-14],
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        results.append(sol.y.T)
    radau, bdf = results
    np.testing.assert_allclose(radau, bdf, rtol=1e-8, atol=1e-14)
    return results


def _cpu_step(owner, process, stop, budget):
    """Record the work returned by each native CPU solve."""
    counts = []
    integrate = GasChemistry.integrate

    def counted(*args, **kwargs):
        result, stats = integrate(*args, **kwargs)
        counts.append([getattr(stats, key) for key in WORK])
        return result, stats

    with patch.object(GasChemistry, "integrate", counted):
        owner.step(stop)
    np.testing.assert_equal(owner.time, stop)
    state = owner.snapshot()
    report = None
    if budget:
        report = process.report(state)
        counts = [[report["statistics"][key] for key in WORK]]
    return state, owner.checkpoint(), np.array(counts), report


def _no_check(stage):
    """Leave device resource monitoring disabled for ordinary assessments."""


def _device_step(owner, device, stop, check=_no_check):
    """Download a synchronized snapshot and cumulative device work."""
    import warp as wp

    if owner.device.native != device:
        raise RuntimeError("unexpected prepared device")
    owner.step()
    wp.synchronize_device(device)
    check("step")
    np.testing.assert_equal(owner.current_time, stop)
    state = owner.snapshot()
    check("snapshot")
    saved = owner.checkpoint()
    check("checkpoint")
    (field,) = (p for p in saved.extension_state if p.role == "work_counts")
    counts = np.frombuffer(field.data, dtype=field.dtype).reshape(field.shape)
    # Differencing nonnegative int64 checkpoint counters cannot wrap.
    if counts.dtype != np.int64 or np.any(counts < 0):
        raise ValueError("invalid cumulative chemistry work")
    return state, saved, counts, None


def observe(case, device, *, adapter=None, device_check=None):
    """Use the same adapter and optional live checks on replay."""
    cpu = device == "numpy"
    budget = cpu and case.source is not None
    state, process = case.state, case.process
    if budget:
        state = deepcopy(state)
        process = GasChemistry(process.bound, process.solver, track_budget=True)
        process.initialize_budget(state)
    if cpu:
        context = nullcontext(
            CPUSimulation(state, process, time_step=case.step)
        )
    else:
        from particula import ProcessRegistry
        from particula.dynamics.chemistry.adapter import GasChemistryAdapter

        registry = ProcessRegistry()
        registry.register(
            GasChemistry, GasChemistryAdapter() if adapter is None else adapter
        )
        context = process.prepare(
            state, device=device, time_step=case.step, process_registry=registry
        )

    check = _no_check if cpu or device_check is None else device_check

    def sample(owner, stop):
        if cpu:
            return _cpu_step(owner, process, stop, budget)
        return _device_step(owner, device, stop, check)

    steps = len(next(iter(case.expected.values())))
    rows, work, reports, densities = [], [], [], []
    restart = None
    with context as owner:
        check("prepare")
        for i in range(1, steps + 1):
            result, saved, counts, report = sample(owner, case.step * i)
            rows.append(align(case, result))
            densities.append(result.gas.concentration.tolist())
            work.append(counts)
            if report is not None:
                reports.append(report)
            if i == steps - 1:
                checkpoint = saved
    if budget and len(reports) != steps:
        raise ValueError("missing CPU budget")
    if steps > 1:
        resumed = (
            nullcontext(CPUSimulation.resume(checkpoint, process))
            if cpu
            else process.resume(checkpoint, process_registry=registry)
        )
        with resumed as owner:
            check("resume")
            clock = owner.time if cpu else owner.current_time
            np.testing.assert_equal(clock, case.step * (steps - 1))
            restored = owner.snapshot()
            check("restored_snapshot")
            np.testing.assert_array_equal(align(case, restored), rows[-2])
            np.testing.assert_array_equal(
                restored.gas.concentration, densities[-2]
            )
            again, _, repeated, ledger = sample(owner, case.step * steps)
            np.testing.assert_array_equal(align(case, again), rows[-1])
            np.testing.assert_array_equal(
                again.gas.concentration, result.gas.concentration
            )
            np.testing.assert_array_equal(repeated, counts)
            np.testing.assert_equal(ledger, report)
            restart = dict(
                from_s=case.step * (steps - 1),
                time_s=case.step * steps,
                kg_m3=again.gas.concentration.tolist(),
                work_counts=repeated.tolist(),
                budget_sha256=ledger["sha256"] if ledger else None,
            )
    intervals = (
        np.asarray(work)
        if cpu
        else np.diff(work, axis=0, prepend=np.zeros_like(work[:1]))
    )
    np.testing.assert_equal(intervals.shape, (steps, len(case.initial), 4))
    check_work(intervals, process.solver, device=device)
    actual = np.asarray(rows)
    evidence = dict(
        time_s=[case.step * i for i in range(1, steps + 1)],
        kg_m3=densities,
        mol_m3=actual.tolist(),
        interval_work=intervals.tolist(),
        cpu_budget=reports,
        restart=restart,
    )
    return actual, evidence


def assess(case, *, refinement=False, adapter=None, device_check=None):
    """Compare all sampled states and keep signed residuals and input order."""
    initial = align(case, case.state)
    np.testing.assert_allclose(initial, case.initial, rtol=1e-14, atol=0)
    record = dict(
        case=case.name,
        refinement_only=refinement,
        molar_mass_kg_mol=case.state.gas.molar_mass.tolist(),
        pressure_Pa=case.state.environment.pressure.tolist(),
        source=case.source,
        solver=asdict(case.process.solver),
        mechanism=case.process.bound.mechanism.to_dict(),
        columns=case.state.gas.name,
        species=case.names,
        volume_m3=case.state.particles.volume.tolist(),
        temperature_K=case.state.environment.temperature.tolist(),
        initial_kg_m3=case.state.gas.concentration.tolist(),
        initial_mol_m3=case.initial.tolist(),
        step_s=case.step,
        rtol=case.rtol,
        atol_mol_m3=case.atol,
        reference_mol_m3={k: v.tolist() for k, v in case.expected.items()},
    )
    for device in ("numpy", "cuda:0"):
        actual, evidence = observe(
            case, device, adapter=adapter, device_check=device_check
        )
        comparisons = compare(
            case,
            actual,
            evidence["cpu_budget"],
            device=device,
            refinement=refinement,
        )
        record[device] = evidence | comparisons
    cpu = np.asarray(record["numpy"]["mol_m3"])
    cuda = np.asarray(record["cuda:0"]["mol_m3"])
    if not refinement:
        np.testing.assert_allclose(cuda, cpu, rtol=case.rtol, atol=case.atol)
    record["cuda_minus_numpy_mol_m3"] = (cuda - cpu).tolist()
    return record


def _stiff(times, refs, rtol, reverse=False):
    state, bound = benchmark()
    if reverse:
        _permute(state)
        bound = bound.mechanism.bind(state.gas)
    solver = ChemistrySolver(method="ros3", atol=1e-14, max_step=10, rtol=rtol)
    expected = {
        name: np.repeat(values[:, None, :], 2, axis=1)
        for name, values in zip(("Radau", "BDF"), refs, strict=True)
    }
    return Fixture(
        "Robertson",
        state,
        GasChemistry(bound, solver),
        float(times[0]),
        ("A", "B", "C"),
        np.full(3, 0.1),
        np.tile([1.0, 0.0, 0.0], (2, 1)),
        expected,
        2e-6,
        1e-12,
    )


def refinement_table(records):
    """Retain independent starts, both boxes and the original box-zero table."""
    times = np.array([1e-4, 1e-2, 1.0, 100.0])
    refs = reference(times)
    table = []
    previous: dict[str, np.ndarray] = {}
    for rtol in (1e-5, 1e-8):
        batch = []
        for i, t in enumerate(times):
            case = _stiff([t], [ref[i : i + 1] for ref in refs], rtol)
            batch.append(assess(case, refinement=rtol == 1e-5))
        records.extend(batch)
        for device in ("numpy", "cuda:0"):
            errors = np.max(
                np.abs(
                    [row[device]["error_mol_m3"]["Radau"][0] for row in batch]
                ),
                axis=0,
            )
            work = np.sum(
                [row[device]["interval_work"][0][0] for row in batch], axis=0
            )
            if device in previous and not np.all(errors < previous[device]):
                raise AssertionError(f"{device}: refinement failed {errors}")
            previous[device] = errors
            table.append(
                dict(
                    device=device,
                    rtol=rtol,
                    max_abs=errors[0].tolist(),
                    accepted=int(work[0]),
                    rejected=int(work[1]),
                    factorizations=int(work[2]),
                    solves=int(work[3]),
                )
            )
    return sorted(table, key=lambda row: row["device"] != "numpy")


def trajectories(work):
    """Yield the fixed comparison matrix, including both storage layouts."""
    times = np.arange(1, 5) * 25.0
    refs = reference(times)
    for reverse in (False, True):
        yield decay(reverse)
        for method in ("rk23", "ros3"):
            yield conversion(method, reverse)
        yield _stiff(times, refs, 1e-8, reverse)
    for key, path in selections(work):
        for trace in (True, False):
            for reverse in (False, True):
                for steps in (1, 2):
                    yield titration(key, path, trace, reverse, steps)


def main():
    """Require CUDA and write only complete comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Include all cases and save raw JSON"
    )
    args = parser.parse_args()
    import warp as wp

    device = wp.get_device("cuda:0")
    if not device.is_cuda:
        raise RuntimeError("CUDA required")
    records: list[dict] = []
    table = refinement_table(records)
    if args.output:
        with TemporaryDirectory() as directory:
            for case in trajectories(Path(directory)):
                records.append(assess(case))
        data = dict(
            device=device.name,
            target="cuda:0",
            precision="float64",
            work_columns=WORK,
            records=records,
        )
        args.output.write_text(
            json.dumps(data, allow_nan=False, indent=2) + "\n"
        )
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
