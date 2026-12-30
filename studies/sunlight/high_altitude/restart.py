"""Integrity checked solver restart for the synthetic half-sine only."""

import json
from dataclasses import asdict
from hashlib import sha256
from math import cos, pi

import numpy as np

from .chemistry import BOUNDARIES, DRY, ORIGIN_UTC, SCHEMA, Trace, _march, audit
from .comparison import SAMPLES, agreement, sampled


def identity(case, split):
    """Bind both clock and active forcing to the requested continuation."""
    if split not in (21600, 32123, 64800):
        raise ValueError("unknown split")
    return json.dumps(
        dict(
            schema=SCHEMA,
            origin=ORIGIN_UTC,
            case=asdict(case),
            dry=DRY[case.dry],
            edges=BOUNDARIES,
            history="half-sine",
            split=split,
            light=case.light(split),
        ),
        sort_keys=True,
    )


def save(path, case, split):
    """Actually stop the solver at the split and persist the audited prefix."""
    metadata = identity(case, split)
    edges = [t for t in BOUNDARIES if t < split] + [split]
    prefix = _march(case, SAMPLES, case.initial, edges)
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
    dose = case.peak * 43200 / pi * (1 - cos(pi * (split - 21600) / 43200))
    if not abs(y[-1, -1] - dose) <= 1e-12 * dose:
        raise ValueError("wrong prefix dose")
    edges = [split] + [v for v in BOUNDARIES if v > split]
    suffix = _march(case, SAMPLES, y[-1], edges)
    t = np.r_[t, suffix.seconds[1:]]
    y = np.vstack([y, suffix.states[1:]])
    return sampled(Trace(case, t, y, audit(case, y, seconds=t)))


def replay(path, case, split, reference):
    """Check the joined trajectory including both sides of the disk boundary."""
    digest = save(path, case, split)
    joined = resume(path, digest, case, split)
    return agreement(reference[:, :14], joined[:, :14])
