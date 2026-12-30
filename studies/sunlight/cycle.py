"""Synthetic closed NOx cycle. All concentrations use the fixed air basis."""

from zipfile import ZipFile

import numpy as np
from particula import Aerosol
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scipy.constants import R
from studies.sunlight.spectral import load_case

CASE = load_case()
VOLUME = CASE["volume_m3"]
MASS = np.array(CASE["kg_per_mol"])
AIR = CASE["pressure_Pa"] / (R * CASE["temperature_K"])
PPB = AIR * 1e-9
K = CASE["fixture"]["titration_m3_per_mol_s"]


def initial(label):
    """Return mol/m³ in NO, NO₂, O₃, O₂ order."""
    return np.r_[
        np.array(CASE["wet_ppb_NO_NO2_O3"][label]) * PPB,
        AIR * CASE["oxygen_mol_mol"],
    ]


def mechanism(k, reverse):
    """Include oxygen in the signed light balance at zero kinetic order."""
    reactions = [
        dict(
            id="light",
            reactants={"gas:NO2": 1, "gas:O2": 1},
            products={"gas:NO": 1, "gas:O3": 1},
            orders={"gas:O2": 0},
            rate=dict(type="photolysis", units="1/s"),
        ),
        dict(
            id="titration",
            reactants={"gas:NO": 1, "gas:O3": 1},
            products={"gas:NO2": 1, "gas:O2": 1},
            rate=dict(type="constant", k=k, units="m^3/mol/s"),
        ),
    ]
    return ReactionMechanism.from_dict(
        dict(
            version=1,
            basis="mol/m^3-air",
            species={
                "gas:NO": {"elements": {"N": 1, "O": 1}},
                "gas:NO2": {"elements": {"N": 1, "O": 2}},
                "gas:O3": {"elements": {"O": 3}},
                "gas:O2": {"elements": {"O": 2}},
            },
            reactions=reactions[::-1] if reverse else reactions,
        )
    )


def simulation(
    history, label="clean", *, step=300, k=K, reverse=False, tighten=1
):
    """Bind a new custom network and initialize its two-channel ledger."""
    state = Aerosol(
        particles=ParticleData(
            masses=np.full((1, 1, 1), 1e-18),
            population=np.ones((1, 1)),
            charge=np.zeros((1, 1)),
            density=np.array([1000.0]),
            volume=np.array([VOLUME]),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            CASE["species"],
            MASS,
            (initial(label) * MASS)[None],
            np.zeros(4, bool),
        ),
        environment=EnvironmentData(
            temperature=np.array([CASE["temperature_K"]]),
            pressure=np.array([CASE["pressure_Pa"]]),
            saturation_ratio=np.zeros((1, 4)),
        ),
    )
    solver = ChemistrySolver(
        method="rk23", rtol=1e-9 / tighten, atol=1e-19 / tighten
    )
    process = GasChemistry(
        mechanism(k, reverse).bind(state.gas), solver, photolysis=history
    )
    process.initialize_budget(state)
    return CPUSimulation(state, process, time_step=step), process


def oracle(history, label, times, k=K):
    """Solve only NO₂ in ppb. Restart DOP853 at each forcing break."""
    from scipy.integrate import solve_ivp

    no, x, ozone = CASE["wet_ppb_NO_NO2_O3"][label]
    nitrogen, odd = no + x, ozone + x
    series = history["series"]
    knots = history["times_s"]
    values = series["values"]
    times = np.asarray(times)
    saved = [x]
    gross = [0.0]
    cumulative = 0.0
    nodes, weights = np.polynomial.legendre.leggauss(5)
    for i, (left, right) in enumerate(zip(knots[:-1], knots[1:], strict=True)):
        slope = (
            (values[i + 1] - values[i]) / (right - left)
            if series["interpolation"] == "linear"
            else 0.0
        )

        def rhs(t, y, j=values[i], gradient=slope, origin=left):
            return (
                k * PPB * (nitrogen - y) * (odd - y)
                - (j + gradient * (t - origin)) * y
            )

        solution = solve_ivp(
            rhs,
            (left, right),
            [x],
            method="DOP853",
            rtol=1e-13,
            atol=1e-14,
            dense_output=True,
        )
        if not solution.success:
            raise ValueError(solution.message)
        x = solution.y[0, -1]
        # DOP853 dense output has degree seven. Five Gauss nodes per
        # polynomial piece integrate J(t)x(t) through degree eight.
        stop = np.searchsorted(times, right, side="right")
        outputs = times[len(saved) : stop]
        edges = np.union1d(solution.t, outputs)
        half = np.diff(edges) / 2
        points = edges[:-1, None] + half[:, None] * (1 + nodes)
        light = values[i] + slope * (points - left)
        x_nodes = solution.sol(points.ravel())[0].reshape(points.shape)
        integral = cumulative + np.cumsum(half * ((light * x_nodes) @ weights))
        cumulative = integral[-1]
        if len(outputs):
            saved.extend(solution.sol(outputs)[0])
            gross.extend(integral[np.searchsorted(edges, outputs) - 1])
    x = np.array(saved)
    traces = np.column_stack((nitrogen - x, x, odd - x))
    return traces, np.column_stack((gross, gross + x - x[0]))


def audit(label, concentration, extents, reported, reference):
    """Check state and reported changes independently against signed events."""
    start = initial(label)
    if not (
        np.all(concentration >= 0)
        and np.all(extents >= 0)
        and np.all(np.diff(extents, axis=0) >= 0)
    ):
        raise ValueError("negative inventory or extent")
    predicted = extents @ np.array([CASE["light_net"], CASE["titration_net"]])
    change = concentration - start
    # Normalize kg to mol of the lightest gas for the absolute mass floor.
    floor = 1e-9 * VOLUME * sum(start[:2])

    def check(error, inventory, unit=1.0):
        residual = np.max(abs(error * VOLUME), axis=0)
        limit = floor * unit + 64 * np.spacing(inventory * VOLUME)
        if not np.all(residual <= limit):
            raise ValueError(f"budget residual {residual} exceeds {limit}")
        return residual.tolist()

    errors = {
        "state_mol": check(change - predicted, start),
        "ledger_mol": check(reported - predicted, np.zeros(4)),
    }
    for name, weights in dict(
        N=CASE["nitrogen_atoms"],
        O=CASE["oxygen_atoms"],
        NOx=[1, 1, 0, 0],
        Ox=[0, 1, 1, 0],
        total=[1] * 4,
        mass=MASS,
    ).items():
        errors[name] = check(
            change @ weights,
            start @ weights,
            min(MASS) if name == "mass" else 1.0,
        )
    error = np.max(abs(concentration[:, :3] / PPB - reference), axis=0)
    oxygen_error = change[:, 3] - (reference[:, 1] - reference[0, 1]) * PPB
    if not (
        np.all(error <= 2e-5)
        and np.all(abs(oxygen_error) <= 2e-5 * PPB + 64 * np.spacing(start[3]))
    ):
        raise ValueError(f"oracle mismatch {error}")
    if concentration[:, 3].min() < AIR * (0.2095 - 20e-9) - 64 * np.spacing(
        start[3]
    ):
        raise ValueError("oxygen floor")
    errors["trace_ppb"] = error.tolist()
    errors["oxygen_oracle_mol"] = float(max(abs(oxygen_error)) * VOLUME)
    return errors


def _restart_pair(history, times):
    """Validate both checkpoint locations before writing either archive."""
    message = "expected a ramp and a knot"
    if not (
        isinstance(times, (list, tuple))
        and len(times) == 2
        and all(type(t) in (int, float) for t in times)
        and history["series"]["interpolation"] == "linear"
    ):
        raise ValueError(message)
    ramp, knot = times
    knots = history["times_s"]
    rates = history["series"]["values"]
    if not (knots[0] < ramp < knot < knots[-1] and knot in knots):
        raise ValueError(message)
    i = np.searchsorted(knots, ramp)
    if ramp == knots[i] or rates[i - 1] == rates[i]:
        raise ValueError(message)
    return ramp, knot


def _replay(copies, splits, checkpoints, fresh, run, state, report):
    """Compare every resumed observation with the uninterrupted owner."""
    t = run.time
    if t in splits:
        stamp = str(int(t)) if float(t).is_integer() else repr(float(t))
        path = checkpoints / f"split-{stamp}.zip"
        save_cpu_checkpoint(run.checkpoint(), path)
        _, bound = fresh()
        copies.append(
            (CPUSimulation.resume(load_cpu_checkpoint(path), bound), bound)
        )
    for other, bound in copies:
        other.step(t)
        replay = other.snapshot()
        if (
            other.time != t
            or bound.report(replay) != report
            or not np.array_equal(
                state.gas.concentration, replay.gas.concentration
            )
        ):
            raise ValueError("restart mismatch")


def _compare_payloads(copies, run, checkpoints):
    """Compare uncompressed contents, excluding ZIP timestamps."""
    if copies:

        def payload(owner, name):
            path = checkpoints / f"{name}.zip"
            save_cpu_checkpoint(owner.checkpoint(), path)
            with ZipFile(path) as archive:
                return {key: archive.read(key) for key in archive.namelist()}

        expected = payload(run, "continuous")
        for i, (other, _) in enumerate(copies):
            if payload(other, f"resumed-{i}") != expected:
                raise ValueError("restart payload mismatch")


def _schedule(end, step):
    """Keep each full step and the exact endpoint, including fractional s."""
    # Retain integer JSON timestamps for the original whole-second runs.
    if step.is_integer():
        step = int(step)
    times = [0]
    while times[-1] < end:
        stop = min(times[-1] + step, end)
        if stop <= times[-1]:
            raise ValueError("outer step cannot advance the clock")
        times.append(stop)
    return times


def trajectory(
    history,
    label="clean",
    *,
    step=300,
    k=K,
    reverse=False,
    tighten=1,
    checkpoints=None,
    restart_times=(30025, 30300),
):
    """Audit each outer boundary and optionally replay two suffixes."""

    def fresh():
        return simulation(
            history, label, step=step, k=k, reverse=reverse, tighten=tighten
        )

    run, process = fresh()
    end = history["times_s"][-1]
    times = _schedule(end, run.time_step)
    splits = ()
    if checkpoints is not None:
        splits = _restart_pair(history, restart_times)
        times = sorted(set(times).union(splits))
    copies = []
    concentrations = []
    extents = []
    changes = []
    for t in times:
        if t:
            run.step(t)
        state = run.snapshot()
        report = process.report(state)
        if (
            run.time != t
            or report["time_s"] != t
            or report["photolysis"] != history
        ):
            raise ValueError("clock or forcing mismatch")
        concentrations.append(state.gas.concentration[0] / MASS)
        extents.append(
            [
                report["channels"][name]["extent_mol_m3"]
                for name in ("light", "titration")
            ]
        )
        changes.append(
            [
                report["species"][name]["chemistry"]["mol_m3"]
                for name in CASE["species"]
            ]
        )
        _replay(copies, splits, checkpoints, fresh, run, state, report)
    _compare_payloads(copies, run, checkpoints)
    c = np.array(concentrations)
    e = np.array(extents)
    ref, gross = oracle(history, label, times, k)
    errors = audit(label, c, e, np.array(changes), ref)
    extent_error = np.max(abs(e / PPB - gross), axis=0)
    if not np.all(extent_error <= 2e-5):
        raise ValueError("unresolved channel extent")
    errors["extent_ppb"] = extent_error.tolist()
    if label == "dark":
        ratio = 0.125 * np.exp(-35 * PPB * k * np.array(times))
        errors["dark_ppb"] = float(
            max(abs(c[:, 0] / PPB - 35 * ratio / (1 - ratio)))
        )
        if errors["dark_ppb"] > 2e-5 or np.any(e[:, 0]):
            raise ValueError("dark titration mismatch")
    return dict(
        times_s=times,
        trace_ppb=(c[:, :3] / PPB).tolist(),
        oxygen_mol_m3=c[:, 3].tolist(),
        extents_mol=(e * VOLUME).tolist(),
        errors=errors,
        report=report,
    )
