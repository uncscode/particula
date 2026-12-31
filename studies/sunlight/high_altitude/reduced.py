"""Independent BDF balance reduction for the imposed half-sine day."""

from itertools import pairwise
from math import pi

import numpy as np
from scipy.integrate import solve_ivp

from .chemistry import ATOL, BOUNDARIES, DRY, OXYGEN, Trace, audit
from .rates import coefficients


def unpack(case, y):
    """Recover NO2, O3 and ΔO2 by nitrogen and odd oxygen balances."""
    no, atom, loss, back, abstract, store, thermal, light, titrate = y
    start, dioxide, ozone = case.initial[:3]
    nitrate = store + thermal
    diverted = loss + abstract + nitrate
    delta = start - no - nitrate
    stabilization = light - atom - loss - back - abstract - store
    if case.mode == "prompt":
        stabilization = 0 * light
    return (
        no,
        dioxide + delta,
        ozone - delta - atom - 2 * diverted,
        delta + atom + 3 * (loss + abstract) + 2 * nitrate,
        atom,
        nitrate,
        light,
        stabilization,
        titrate,
        loss,
        back,
        abstract,
        store,
        thermal,
    )


def active_variables(case):
    """Select independent BDF coordinates in unpack order."""
    full = case.mode in ("all", "without_association")
    return np.array(
        [
            True,  # NO
            case.mode != "prompt",
            full,
            full or case.mode == "return",
            full or case.mode == "abstraction",
            case.mode in ("all", "association"),
            case.thermal,
            True,  # light
            True,  # titration
        ]
    )


def rhs(case, t, y):
    """Evolve NO, free atoms and seven event counters without NET or MODES."""
    return _rhs(case, t, y, active_variables(case))


def _rhs(case, t, y, active):
    """Use the coordinate mask computed once for a BDF trajectory."""
    no, dioxide, ozone, delta, atom = unpack(case, y)[:5]
    c = case.scale
    k = coefficients(
        DRY[case.dry][0], c * (1e9 + atom + y[2] + y[4]), case.stress
    )
    j = case.light(t) * dioxide
    titrate = c * k.titration * no * ozone
    thermal = c * k.thermal * dioxide * ozone if active[6] else 0
    loss = c * k.ozone_loss * ozone * atom if active[2] else 0
    back = c * k.return_no * no * atom if active[3] else 0
    abstract = c * k.abstraction * dioxide * atom if active[4] else 0
    store = c * k.association * dioxide * atom if active[5] else 0
    free = (
        0
        if not active[1]
        else j
        - c * k.stabilization * (OXYGEN + delta) * atom
        - loss
        - back
        - abstract
        - store
    )
    return (
        j + abstract - back - titrate,
        free,
        loss,
        back,
        abstract,
        store,
        thermal,
        j,
        titrate,
    )


def reduced(case, samples):
    """Include every accepted BDF node and requested dense sample in audit."""
    active = active_variables(case)

    def derivative(t, values):
        state = np.zeros(active.size)
        state[active] = values
        return np.asarray(_rhs(case, t, state, active))[active]

    y = np.zeros(active.sum())
    y[0] = case.initial[0]
    times = [np.array([0.0])]
    rows = [y[None]]
    for left, right in pairwise(BOUNDARIES):
        result = solve_ivp(
            derivative,
            (left, right),
            y,
            method="BDF",
            dense_output=True,
            max_step=137,
            rtol=2e-12,
            atol=np.array([1e-14, 1e-20] + [1e-14] * 7)[active],
        )
        if not result.success or result.t[-1] != right:
            raise RuntimeError("incomplete BDF interval")
        y = result.y[:, -1]
        dense = np.setdiff1d(
            samples[(samples > left) & (samples < right)], result.t
        )
        times.extend([result.t[1:], dense])
        rows.extend(
            [
                result.y[:, 1:].T,
                result.sol(dense).T if dense.size else np.empty((0, y.size)),
            ]
        )
    t = np.concatenate(times)
    order = t.argsort()
    t = t[order]
    # Independent Gauss integration on the accepted and sample intervals.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    half = np.diff(t) / 2
    points = t[:-1, None] + half[:, None] * (1 + nodes)
    light = np.where(
        (points > 21600) & (points < 64800),
        case.peak * np.sin(pi * (points - 21600) / 43200),
        0.0,
    )
    dose = np.r_[0.0, np.cumsum(half * (light @ weights))]
    # Disabled coordinates never enter BDF or its dense interpolant.
    history = np.zeros((active.size, t.size))
    history[active] = np.vstack(rows)[order].T
    states = np.column_stack((*unpack(case, history), dose))
    diagnostics = audit(case, states, ATOL / 1000, seconds=t)
    return Trace(case, t, states, diagnostics)
