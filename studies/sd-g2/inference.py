"""Blinded pilot sizing and simultaneous whole-trajectory uncertainty."""

import numpy as np
from finite_box import A, B
from observables import NAMES, individual

REF = (0, 0)
CANDIDATES = tuple((w, s) for w in (1, 2, 4) for s in (16, 32, 64))
FINE = tuple(key for key in CANDIDATES if key[1] != 16)
FIELDS = (*NAMES, "loss", "area_loss", "second_gain", "mix_gain")
LIMITS = np.array([0.01, 0.01, 0.03] + [0.02] * (len(NAMES) - 3) + [0.10] * 4)
LIVE = np.array(
    [k not in ("B_11.5", "B_13.5", "B_15.0", "B_19.5") for k in FIELDS]
)
TOL = LIMITS[LIVE]
REL = np.array([i < 3 or i >= len(NAMES) for i in range(len(FIELDS))])[LIVE]
BASE = individual({A: 4096, B: 4096}, 8)


def fields(rows, *, check_spread=True):
    """Check support and append changes before reducing trajectories."""
    if (
        rows.ndim != 3
        or rows.shape[1:] != (2, len(NAMES))
        or len(rows) < (2 if check_spread else 1)
    ):
        raise ValueError("bad trajectory shape")
    change = (rows[:, :, :4] - BASE[:4]) * [-1, -1, 1, 1]
    x = np.concatenate([rows, change], axis=-1)
    if not (
        np.isfinite(x).all()
        and (x[:, :, ~LIVE] == 0).all()
        and (x >= 0).all()
        and (rows[:, :, 3:] <= 1 + 2e-12).all()
    ):
        raise ArithmeticError("nonfinite or out of support")
    if check_spread and np.any(np.ptp(x[:, :, LIVE], axis=0) == 0):
        raise ArithmeticError("unresolved spread")
    return x[:, :, LIVE]


def denominator(b):
    """Scale only relative fields. Never replace a zero reference."""
    den = np.where(REL, b, 1.0)
    if (den <= 0).any() or not np.isfinite(den).all():
        raise ArithmeticError("invalid denominator")
    return den


def stats(x):
    """Return path-level mean and sample standard deviation at each clock."""
    return x.mean(axis=0), x.std(axis=0, ddof=1)


def uncertainty(candidate, reference, n, r):
    """Independent-arm delta errors of means and differences of means."""
    a, s = candidate
    b, t = reference
    den = denominator(b)
    gradient = np.where(REL, a / den, 1.0)
    diff = np.hypot(s / np.sqrt(n), gradient * t / np.sqrt(r)) / den
    ref = t / np.sqrt(r) / den
    if not (
        np.isfinite(diff).all()
        and np.isfinite(ref).all()
        and (diff > 0).all()
        and (ref > 0).all()
    ):
        raise ArithmeticError("invalid spread")
    return diff, ref


def sizes(samples):
    """Freeze R first and n second, without revealing the pilot means."""
    if any(len(samples[k]) != 32 for k in (REF, *CANDIDATES)):
        raise ValueError("incomplete pilot")
    summary = {key: stats(fields(samples[key])) for key in (REF, *CANDIDATES)}
    ref = summary[REF]
    for r in (1024, 2048, 4096):
        if np.all(4 * uncertainty(ref, ref, r, r)[1] <= TOL / 4):
            break
    else:
        return None, None
    for n in (256, 512, 1024):
        if all(
            np.all(4 * uncertainty(summary[k], ref, n, r)[0] <= TOL / 2)
            for k in FINE
        ):
            return r, n
    return r, None


def resample(x, rng):
    """One ordinary bootstrap batch, one row of counts per resample."""
    n = len(x)
    ids = rng.integers(0, n, (64, n)) + np.arange(64)[:, None] * n
    counts = np.bincount(ids.ravel(), minlength=64 * n).reshape(64, n)
    return ((counts @ x.reshape(n, -1)) / n).reshape(64, *x.shape[1:])


def score(samples, root=0x47324202):
    """Simultaneous intervals with a single shared reference in each draw."""
    x = {key: fields(samples[key]) for key in (REF, *CANDIDATES)}
    summary = {key: stats(row) for key, row in x.items()}
    n, r = len(x[FINE[0]]), len(x[REF])
    if (
        n not in (256, 512, 1024)
        or r not in (1024, 2048, 4096)
        or any(len(x[k]) != n for k in CANDIDATES)
    ):
        raise ValueError("incomplete cohort")
    b, t = summary[REF]
    den = denominator(b)
    delta = {k: (summary[k][0] - b) / den for k in CANDIDATES}
    se = {k: uncertainty(summary[k], summary[REF], n, r)[0] for k in FINE}
    ref_se = t / np.sqrt(r) / den
    maxima = []
    generators = {k: np.random.default_rng([root, *k]) for k in (REF, *FINE)}
    for _ in range(16384 // 64):
        target = resample(x[REF], generators[REF])
        scale = denominator(target)
        peak = np.max(abs((target - b) / den / ref_se), axis=(1, 2))
        for k in FINE:
            a = resample(x[k], generators[k])
            error = ((a - target) / scale - delta[k]) / se[k]
            peak = np.maximum(peak, np.max(abs(error), axis=(1, 2)))
        maxima.extend(peak)
    critical = float(np.quantile(maxima, 0.975, method="higher"))
    if not np.isfinite(critical) or critical <= 0:
        raise ArithmeticError("invalid maximum")
    widths = {k: critical * se[k] for k in FINE}
    worst = {k: float(np.max((abs(delta[k]) + widths[k]) / TOL)) for k in FINE}
    ref_width = critical * ref_se
    precise = bool(np.all(ref_width <= TOL / 4))
    return dict(
        critical=critical,
        reference_precise=precise,
        inside=precise and max(worst.values()) <= 1,
        worst={str(k): v for k, v in worst.items()},
        reference_width=ref_width.tolist(),
        fields=np.array(FIELDS)[LIVE].tolist(),
        means={str(k): v[0].tolist() for k, v in summary.items()},
        differences={str(k): v.tolist() for k, v in delta.items()},
        halfwidth={str(k): v.tolist() for k, v in widths.items()},
    )
