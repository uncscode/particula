"""Replay the frozen synthetic matrix, writing compact diagnostics to CSV."""

import csv
from dataclasses import asdict
from itertools import product
from math import pi

import numpy as np

from .chemistry import CHANNELS, DRY, MODES, OXYGEN, Case, integrate
from .rates import STRESSES, coefficients
from .reduced import reduced

SAMPLES = np.unique(
    np.r_[
        0:86401:60,
        32123,
        21600 + np.logspace(-8, -2, 7),
        64800 + np.logspace(-8, -2, 7),
    ]
)
LIMIT = 2e-5


def groups():
    """Yield matched sets with prompt first, keeping thermal rows separate."""
    for dry in DRY:
        for mix, peak in [
            ("dark", 0),
            *product(("clean", "background"), (0.001, 0.01)),
        ]:
            yield [Case(mode, mix, peak, dry) for mode in MODES]
            if mix == "background":
                for stress in STRESSES:
                    if stress != "central":
                        yield [
                            Case(mode, mix, peak, dry, stress)
                            for mode in ("prompt", "without_association", "all")
                        ]
            if dry == "reference":
                yield [
                    Case(mode, mix, peak, thermal=True)
                    for mode in ("prompt", "all")
                ]


def sampled(trace, times=SAMPLES):
    """Check day identity and exact darkness before selecting common rows."""
    t, y = trace.seconds, trace.states
    if (
        t.shape != (len(y),)
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
        or t[0] != 0
        or t[-1] != 86400
        or not np.array_equal(y[0], trace.case.initial)
        or not np.isin(times, t).all()
        or 64800 not in t
    ):
        raise ValueError("invalid day clock or initial state")
    dose = trace.case.peak * 86400 / pi
    if not abs(y[-1, -1] - dose) <= dose * 1e-12:
        raise ValueError("dose mismatch")
    return y[np.searchsorted(t, times)]


def agreement(first, second):
    """Maximum absolute ppb error over all supplied rows and columns."""
    if first.shape != second.shape:
        raise ValueError("unmatched shapes")
    error = np.abs(first - second).max()
    if not error <= LIMIT:
        raise ValueError(f"numerical disagreement {error}")
    return error


def screens(trace):
    """Compute removal frequencies even as atom abundance approaches zero."""
    case = trace.case
    if case.mode == "prompt":
        return {}
    c = case.scale
    rates = np.array(
        [
            coefficients(DRY[case.dry][0], c * (1e9 + d), case.stress)
            for d in trace.delta_ppb
        ]
    )
    no, dioxide, ozone, delta = trace.states[:, :4].T
    other = (
        rates[:, 2:6] * np.column_stack((ozone, no, dioxide, dioxide))
    ) @ MODES[case.mode]
    total = rates[:, 0] * (OXYGEN + delta) + other
    tau = 1 / (c * total)
    bulk = case.peak + c * (
        rates[:, 1] * (no + ozone)
        + case.thermal * rates[:, 6] * (dioxide + ozone)
    )
    return dict(
        competition=(other / total).max(),
        lifetime_s=tau.max(),
        time_ratio=tau.max() * max(pi / 43200, bulk.max()),
    )


def differences(y, reference):
    """Retain signed differences at the largest absolute excursions and end."""
    delta = y[:, :3] - reference[:, :3]
    result = {}
    for name, values in zip(("NO", "NO2", "O3"), delta.T, strict=True):
        index = abs(values).argmax()
        result[name + "_peak"] = values[index]
        result[name + "_s"] = SAMPLES[index]
        result[name + "_end"] = values[-1]
    return result


def evaluate(case):
    """Compare all states and gross extents on an identical common clock."""
    run = integrate(case, SAMPLES)
    y = sampled(run)
    refined = integrate(case, SAMPLES, step=150, tighten=10)
    other = reduced(case, SAMPLES)
    runs = (run, refined, other)
    row = dict(
        **asdict(case),
        **dict(
            zip([name + "_ppb" for name in CHANNELS], y[-1, 6:14], strict=True)
        ),
        **screens(run),
        max_mol=run.delta_mol.max(),
        max_Pa=run.pressure_pa.max(),
        min_delta_O2=min(r.states[:, 3].min() for r in runs),
        min_atom=min(r.states[:, 4].min() for r in runs),
        min_trace=min(r.states[:, [0, 1, 2, 5]].min() for r in runs),
        residual_mol=max(r.diagnostics["max_residual_mol"] for r in runs),
        dose_error=max(
            abs(r.states[-1, -1] - case.peak * 86400 / pi) for r in runs
        ),
        refined_error=agreement(y[:, :14], sampled(refined)[:, :14]),
        bdf_error=agreement(y[:, :14], sampled(other)[:, :14]),
    )
    if case.mixture == "dark" and not case.thermal:
        k = (
            coefficients(
                DRY[case.dry][0], case.scale * 1e9, case.stress
            ).titration
            * case.scale
        )
        ratio = 0.125 * np.exp(-35 * k * SAMPLES)
        no = 35 * ratio / (1 - ratio)
        row["dark_error"] = agreement(
            y[:, [0, 1, 2, 3, 8]],
            np.column_stack((no, 25 - no, 35 + no, 5 - no, 5 - no)),
        )
    for i, name in enumerate(("NO", "NO2", "O3", "delta_O2", "O", "NO3")):
        row[name + "_noon_ppb"] = y[np.searchsorted(SAMPLES, 43200), i]
        row[name + "_final_ppb"] = y[-1, i]
    return y, row


def write(path, rows):
    """Use nine significant digits, retaining tiny signed residuals."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            dict.fromkeys(key for row in rows for key in row),
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".9g") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def matrix(directory):
    """Separate the two thermal contrasts from the main matrix."""
    rows = []
    thermal = []
    unheated = {}
    for group in groups():
        for case in group:
            print(case, flush=True)
            y, row = evaluate(case)
            key = (case.mixture, case.peak)
            if case.mode == "prompt":
                prompt = y
                if (
                    case.dry == "reference"
                    and case.stress == "central"
                    and not case.thermal
                ):
                    unheated[key] = y
            if case.thermal:
                thermal.append(
                    row
                    | differences(
                        y, unheated[key] if case.mode == "prompt" else prompt
                    )
                )
            else:
                contrast = differences(y, prompt)
                if case.mode != "prompt":
                    row["instant_ok"] = row["competition"] < 0.001
                    row["lifetime_ok"] = (
                        row["lifetime_s"] < 0.001 and row["time_ratio"] < 0.001
                    )
                    row["trace_ok"] = (
                        max(
                            abs(contrast[name + "_peak"])
                            for name in ("NO", "NO2", "O3")
                        )
                        < 0.1
                    )
                rows.append(row | contrast)
    write(directory / "matrix.csv", rows)
    write(directory / "thermal.csv", thermal)
