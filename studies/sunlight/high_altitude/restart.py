"""Integrity checked solver restart for the synthetic half-sine only."""

import json
from dataclasses import asdict
from hashlib import sha256
from math import pi

import numpy as np

from .chemistry import (
    ATOL,
    BOUNDARIES,
    DRY,
    ORIGIN_UTC,
    SCHEMA,
    Case,
    Trace,
    _march,
    audit,
)
from .comparison import SAMPLES, agreement, sampled

_CANONICAL_LIGHT = Case.light


def identity(case, split):
    """Bind both clock and active forcing to the requested continuation."""
    if (
        type(case) is not Case
        or "light" in vars(case)
        or Case.light is not _CANONICAL_LIGHT
    ):
        raise ValueError("restart requires canonical Case and light law")
    if split not in (21600, 32123, 64800):
        raise ValueError("unknown split")
    return json.dumps(
        dict(
            schema=SCHEMA,
            origin=ORIGIN_UTC,
            case=asdict(case),
            dry=DRY[case.dry],
            edges=BOUNDARIES,
            history=dict(
                law="particula.sunlight.half-sine/1",
                peak_per_s=case.peak,
                open_interval_s=BOUNDARIES[1:3],
                outside_per_s=0,
            ),
            split=split,
            light=case.light(split),
        ),
        sort_keys=True,
    )


def _check_dose(case, seconds, values):
    """Compare every dose to the analytic integral, including dense output."""
    dawn, dusk = BOUNDARIES[1:3]
    day = dusk - dawn
    # The half-angle form avoids cancellation near dawn.
    elapsed = np.minimum(np.maximum(seconds - dawn, 0), day)
    expected = 2 * day * case.peak / pi * np.sin(pi * elapsed / (2 * day)) ** 2
    # Radau dense output is cubic. Use the solver error scale there,
    # retaining strict quadrature at the split and full-day endpoints.
    limit = ATOL[-1] + 2e-9 * expected
    limit[(seconds <= dawn) | (case.peak == 0)] = 0
    limit[seconds >= dusk] = 1e-12 * expected[seconds >= dusk]
    limit[-1] = 1e-12 * expected[-1]
    if not np.all(abs(values - expected) <= limit):
        raise ValueError("wrong accumulated dose")


def save(path, case, split):
    """Actually stop the solver at the split and persist the audited prefix."""
    metadata = identity(case, split)
    edges = [t for t in BOUNDARIES if t < split] + [split]
    prefix = _march(case, SAMPLES, case.initial, edges)
    _check_dose(case, prefix.seconds, prefix.states[:, -1])
    with path.open("wb") as stream:
        np.savez(
            stream,
            metadata=metadata,
            seconds=prefix.seconds,
            states=prefix.states,
        )
    return sha256(path.read_bytes()).hexdigest()


def resume(path, digest, case, split):
    """Verify digest, identity and prefix before a fresh Radau solve."""
    from io import BytesIO

    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("corrupt restart")
    with np.load(BytesIO(data), allow_pickle=False) as saved:
        if saved["metadata"].item() != identity(case, split):
            raise ValueError("wrong case or history")
        t, y = saved["seconds"], saved["states"]
    if t.dtype != np.float64 or y.dtype != np.float64 or not t.size:
        raise ValueError("invalid restart arrays")
    audit(case, y, seconds=t)
    if (
        t[0] != 0
        or t[-1] != split
        or not np.isin(SAMPLES[SAMPLES <= split], t).all()
        or not np.array_equal(y[0], case.initial)
    ):
        raise ValueError("wrong prefix clock or state")
    _check_dose(case, t, y[:, -1])
    edges = [split] + [v for v in BOUNDARIES if v > split]
    suffix = _march(case, SAMPLES, y[-1], edges)
    t = np.r_[t, suffix.seconds[1:]]
    y = np.vstack([y, suffix.states[1:]])
    _check_dose(case, t, y[:, -1])
    return sampled(Trace(case, t, y, audit(case, y, seconds=t)))


def replay(path, case, split, reference):
    """Check the joined trajectory including both sides of the disk boundary."""
    digest = save(path, case, split)
    joined = resume(path, digest, case, split)
    _check_dose(case, SAMPLES, reference[:, -1])
    return agreement(reference[:, :14], joined[:, :14])
