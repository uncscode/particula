"""Independent thermal and matched native controls for the synthetic box."""

from math import pi, tan
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from particula import Aerosol
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from particula.util.constants import AVOGADRO_NUMBER
from scipy.integrate import solve_ivp

from ..cycle import MASS, mechanism
from .chemistry import (
    ATOL,
    DRY,
    ORIGIN_UTC,
    OXYGEN,
    VOLUME_M3,
    Case,
    audit,
    derivative,
    integrate,
)
from .comparison import SAMPLES, agreement, sampled
from .rates import coefficients
from .restart import replay


def isolated():
    """Impose zero light directly on 20/40 without admitting a new day."""
    case = Case("all", "background", 0.01, thermal=True)
    result = solve_ivp(
        lambda _, y: derivative(case, y, 0.0),
        (0, 86400),
        case.initial,
        method="Radau",
        rtol=2e-10,
        atol=ATOL,
        max_step=300,
        dense_output=True,
    )
    if not result.success or result.t[-1] != 86400:
        raise RuntimeError("incomplete thermal interval")
    t = np.union1d(result.t, SAMPLES)
    y = result.sol(t).T
    audit(case, y, seconds=t)
    if np.any(y[:, [0, 4, 6, 7, 8, 9, 10, 11, 12, 14]]):
        raise ValueError("unexpected thermal control channel")
    k = 1.2e-13 * np.exp(-2450 / 275.154) * case.scale
    ratio = 0.5 * np.exp(-20 * k * t)
    remaining = 20 * ratio / (1 - ratio)
    stored = 20 - remaining
    exact = np.column_stack((remaining, 20 + remaining, stored, stored, stored))
    return dict(
        remaining_ppb=remaining[-1],
        stored_ppb=stored[-1],
        error_ppb=agreement(y[:, [1, 2, 3, 5, 13]], exact),
    )


def forcing(kind):
    """Specify controls separately from the day Case admission contract."""
    case = (
        Case("prompt", "dark", 0)
        if kind == "dark"
        else Case("prompt", "background", 0.01)
    )
    t = np.arange(0, 86401, 300)
    if kind == "constant":
        values = np.full(len(t), case.peak)
        exact = 86400 * case.peak
    elif kind in ("linear", "dark"):
        values = np.array([case.light(s) for s in t])
        exact = 300 * case.peak / tan(pi / 288)
    else:
        raise ValueError("unknown history")
    history = dict(
        format="particula.photolysis/1",
        channel="light",
        branching_included=True,
        units="1/s",
        origin_utc=ORIGIN_UTC,
        times_s=t.tolist(),
        series=dict(
            source="model",
            provenance="imposed synthetic " + kind,
            interpolation="linear",
            max_gap_s=300,
            values=values.tolist(),
            qc=[0] * len(t),
        ),
    )
    return case, history, exact


def native(case, history):
    """Use the v1 mechanism with fresh exact-reference inventories and k."""
    temperature, pressure = DRY[case.dry]
    ppb = case.scale * 1e6 / AVOGADRO_NUMBER
    initial = np.r_[case.initial[:3], OXYGEN]
    state = Aerosol(
        particles=ParticleData(
            masses=np.full((1, 1, 1), 1e-18),
            population=np.ones((1, 1)),
            charge=np.zeros((1, 1)),
            density=np.array([1000.0]),
            volume=np.array([VOLUME_M3]),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["NO", "NO2", "O3", "O2"],
            MASS,
            (initial * ppb * MASS)[None],
            np.zeros(4, bool),
        ),
        environment=EnvironmentData(
            temperature=np.array([temperature]),
            pressure=np.array([float(pressure)]),
            saturation_ratio=np.zeros((1, 4)),
        ),
    )
    rate = (
        coefficients(temperature, case.scale * 1e9).titration * case.scale / ppb
    )
    process = GasChemistry(
        mechanism(rate, False).bind(state.gas),
        ChemistrySolver(method="rk23", rtol=1e-9, atol=1e-19),
        photolysis=history,
    )
    process.initialize_budget(state)
    run = CPUSimulation(state, process, time_step=300)
    rows = []
    for t in history["times_s"]:
        if t:
            run.step(t)
        snapshot = run.snapshot()
        report = process.report(snapshot)
        if (
            run.time != t
            or report["time_s"] != t
            or report["photolysis"] != history
        ):
            raise ValueError("native clock or forcing")
        row = np.zeros(15)
        actual = snapshot.gas.concentration[0] / MASS / ppb
        row[:3] = actual[:3]
        row[3] = report["species"]["O2"]["chemistry"]["mol_m3"] / ppb
        oxygen_mol = OXYGEN * ppb * VOLUME_M3
        residual = (actual[3] - OXYGEN - row[3]) * ppb * VOLUME_M3
        limit = 1e-9 * sum(initial[:2]) * ppb * VOLUME_M3
        if not abs(residual) <= limit + 64 * np.spacing(oxygen_mol):
            raise ValueError("native oxygen inventory")
        if actual[3] < OXYGEN - 20 - 64 * np.spacing(OXYGEN):
            raise ValueError("native oxygen floor")
        row[[6, 8]] = [
            report["channels"][name]["extent_mol_m3"] / ppb
            for name in ("light", "titration")
        ]
        rows.append(row)
    return np.array(rows)


def matched(kind):
    """Split a prompt reference at every knot. Compare at all 289 knots."""
    case, history, exact = forcing(kind)
    times = np.array(history["times_s"])
    values = history["series"]["values"]
    k = coefficients(275.154, case.scale * 1e9).titration * case.scale
    # NO determines both other traces. Integrate both extents independently.
    start, dioxide, ozone = case.initial[:3]
    y = [start, 0.0, 0.0, 0.0]
    rows = [y]
    nodes = [0.0]
    for i, left in enumerate(times[:-1]):

        def rhs(t, state, i=i, left=left):
            j = values[i] + (values[i + 1] - values[i]) * (t - left) / 300
            no = state[0]
            light = j * (start + dioxide - no)
            titrate = k * no * (ozone + no - start)
            return (light - titrate, light, titrate, j)

        result = solve_ivp(
            rhs, (left, left + 300), y, method="Radau", rtol=2e-11, atol=1e-13
        )
        if not result.success or result.t[-1] != left + 300:
            raise RuntimeError("incomplete matched reference")
        y = result.y[:, -1]
        rows.extend(result.y[:, 1:].T)
        nodes.extend(result.t[1:])
    no, light, titrate, dose = np.array(rows).T
    if not abs(dose[-1] - exact) <= 1e-12 * exact:
        raise ValueError("history quadrature")
    reference = np.zeros((len(nodes), 15))
    reference[:, [0, 1, 2, 3, 6, 8, 14]] = np.column_stack(
        (
            no,
            start + dioxide - no,
            ozone + no - start,
            start - no,
            light,
            titrate,
            dose,
        )
    )
    observed = native(case, history)
    audit(
        case,
        reference,
        ATOL / 100,
        seconds=None if kind == "constant" else nodes,
    )
    reference = reference[np.searchsorted(nodes, times)]
    audit(case, observed, seconds=None if kind == "constant" else times)
    errors = dict(
        trace_ppb=agreement(observed[:, :4], reference[:, :4]),
        extent_ppb=agreement(observed[:, [6, 8]], reference[:, [6, 8]]),
        dose=dose[-1],
        dose_error=abs(dose[-1] - exact),
    )
    if kind == "linear":
        analytic = sampled(integrate(case, times), times)
        errors.update(
            interpolation_ppb=abs(reference[:, :3] - analytic[:, :3]).max(),
            interpolation_extent_ppb=abs(
                reference[:, [6, 8]] - analytic[:, [6, 8]]
            ).max(),
            relative_dose=exact / analytic[-1, -1] - 1,
        )
    return errors


def controls():
    """Replay across a light edge, mid-ramp and sunset on disk."""
    case = Case("all", "background", 0.01)
    reference = sampled(integrate(case, SAMPLES))
    results = dict(
        isolated=isolated(),
        nonaligned_ppb=agreement(
            reference[:, :14],
            sampled(integrate(case, SAMPLES, step=137))[:, :14],
        ),
    )
    with TemporaryDirectory() as folder:
        for split in (21600, 32123, 64800):
            results[f"restart_{split}_ppb"] = replay(
                Path(folder) / "prefix.npz", case, split, reference
            )
    for kind in ("dark", "constant", "linear"):
        results[kind] = matched(kind)
    return results
