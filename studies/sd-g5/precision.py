"""Independent checks of accepted CUDA journals for the wet chamber."""

import json
from dataclasses import asdict
from math import fsum, isfinite, ulp

import numpy as np
from feasibility import allowance
from growth import DENSITY
from journal import _check_frames
from pilot import LEVELS, UNIT, VOLUME, observe

ROUND = 64 * ulp(1.0)
CLOCKS = LEVELS["grid"][2]


def _clear(name, distance, budget):
    if not isfinite(distance) or not distance > budget >= 0:
        raise ArithmeticError(f"Unresolved {name}: {distance} vs {budget}")
    return distance - budget


def margins(flights, clock_rtol):
    """Require strict clearance in hazard, probability and absolute time."""
    checks = []
    origin = 0.0
    for leg in flights:
        if not isfinite(leg["box"]["origin_s"]):
            raise ArithmeticError("Nonfinite origin")
        z, uniform, inherited, _ = leg["ticket"]
        if z == 0:  # sole survivor
            continue
        _, residual, error, growth = leg["stop"]
        h = leg["hazard"]
        gap = abs(z - h)
        tie = 1e-13 * z
        check = dict(tie=_clear("tie edge", abs(gap - tie), error))
        motion = inherited + (ROUND + growth) * h
        if growth <= 0 or not error >= motion - ulp(motion):
            raise ArithmeticError("Missing wet uncertainty")
        check["motion"] = _clear("moving crossing", gap, tie + motion)
        # Include quadrature even on the first race, before any jump.
        atol = 0.01 * clock_rtol * min(1, z)
        budget = error + tie + 4 * (clock_rtol * h + atol)
        check["origin"] = _clear(
            "origin", gap, budget + leg["end_rate"] * origin
        )
        checks.append(check)
        if not residual:
            check["cdf"] = _boundaries(leg, clock_rtol)
            delta = inherited + 4 * (clock_rtol * z + atol)
            delta += (ROUND + 1e-13 + growth) * z
            time = leg["box"]["time"]
            origin += delta / leg["event_rate"] + ulp(time)
            check["clocks"] = [
                _clear(
                    "clock",
                    abs(fsum([time, -t, leg["box"]["time_low"]])),
                    origin,
                )
                for t in CLOCKS
            ]
        if abs(leg["box"]["origin_s"] - origin) > 4 * ulp(origin):
            raise ArithmeticError("Origin mismatch")
    return checks


def _boundaries(leg, clock_rtol):
    z, uniform, inherited, _ = leg["ticket"]
    budget = ROUND + leg["stop"][3] + 4 * clock_rtol + inherited / z
    total = leg["event_rate"]
    cumulative = 0.0
    checks = []
    for rate in leg["rates"]:
        if rate > 0:
            cumulative += rate
            share = cumulative / total
            if cumulative < total:
                checks.append(_clear("CDF", abs(uniform - share), budget))
            if uniform < share:
                return checks
    raise ArithmeticError("No winning channel")


def _bins(frame):
    mass = np.column_stack((frame.tags * UNIT, frame.film_kg))
    volume = (mass / DENSITY).sum(axis=1)
    radii = np.cbrt(3 * volume / (4 * np.pi))
    return np.searchsorted(np.array([12, 15, 16]) * 1e-9, radii).tolist()


def _amounts(frame):
    m = observe(frame)
    return np.array(
        [
            *frame.film_kg,
            VOLUME * frame.gas_kg_m3[1],
            m["gain"],
            m["sink"],
            m["uptake"],
            m["release"],
        ]
    )


def match_oracle(frames, oracle):
    """Compare every accepted jump and observation with tight G5c."""
    errors = []
    for frame, ref in zip(frames, oracle, strict=True):
        if (frame.pair, frame.tags, _bins(frame)) != (
            ref.pair,
            ref.tags,
            _bins(ref),
        ):
            raise ArithmeticError("Oracle trajectory mismatch")
        dt = abs(frame.time_s - ref.time_s) / ref.time_s
        mass = abs(_amounts(frame) - _amounts(ref)) / (
            ref.uptake_kg + ref.release_kg
        )
        if not (dt <= 2e-7 and np.all(mass <= 2e-6)):
            raise ArithmeticError(f"Oracle error {dt}, {mass}")
        errors.append((dt, mass.max()))
    return errors


def record(path, level, control):
    """Replay frames independently and retain signed phase residuals in kg."""
    _, cr, times = LEVELS[level]
    frames = json.loads(
        json.dumps(
            [asdict(f) for f in path.frames],
            default=np.ndarray.tolist,
            allow_nan=False,
        )
    )
    metrics = _check_frames(frames, times, control)
    residuals = []
    for frame in path.frames:
        m = observe(frame)
        net = m["uptake"] - m["release"]
        residuals.append(
            [m["gain"] - net, m["sink"] - net, m["gain"] - m["sink"]]
        )
    return dict(
        path_id=path.path_id,
        frames=frames,
        metrics=metrics,
        bins=_bins(path.frames[-1]),
        residuals=residuals,
        margins=[] if control else margins(path.flights, cr),
    )


def _events(row):
    return [f for f in row["frames"] if f["pair"] is not None]


def compare(base, other):
    """Classify both clocks up to and including the first differing race."""
    a, b = _events(base), _events(other)
    changes = []
    for left, right in zip(a, b, strict=False):
        x, y = left["time_s"], right["time_s"]
        pair = left["pair"] == right["pair"]
        sides = [[int(t > c) - int(t < c) for c in CLOCKS] for t in (x, y)]
        changes.append(
            dict(pair=pair, sides=sides, dt=y - x, relative=abs(y - x) / x)
        )
        if not pair or sides[0] != sides[1]:
            break
    return dict(
        path_id=other["path_id"],
        common=changes,
        same_count=len(a) == len(b),
        same_bins=base["bins"] == other["bins"],
    )


def check_comparison(result):
    """Stop at a changed decision, bin assignment or unresolved time."""
    if (
        not result["same_count"]
        or not result["same_bins"]
        or any(
            not jump["pair"]
            or jump["sides"][0] != jump["sides"][1]
            or not jump["relative"] <= 2e-7
            for jump in result["common"]
        )
    ):
        raise ArithmeticError(f"Unresolved trajectory: {result}")


def quarters(names, mean):
    """Apply each separate G5d limit, including both gross transfers."""
    means = dict(zip(names, mean, strict=True))
    limits = np.array([allowance(k, means) / 4 for k in names])
    if len(means) != 32 or not np.all(np.isfinite(limits) & (limits > 0)):
        raise ValueError("Invalid wet metric scales")
    return limits


def check_effects(low, high):
    """Keep the sign of the sink contrast, requiring either side of zero."""
    if not (
        np.isfinite([low, high]).all()
        and np.all(low <= high)
        and low[0] >= 0.1
        and (low[1] > 0 or high[1] < 0)
    ):
        raise ArithmeticError("Physical effect unresolved")
