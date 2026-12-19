"""Perturb mobility after matching both phases at identical initial conditions.

The independent variable is the diffusivity of the slow population. Humidity
motivates its range but is not a solved thermodynamic state in this calculation.
"""

import numpy as np
import polars as pl
from accessibility import matching_alpha
from matrix import Host, conductance, match_mixture
from mobility import proxy
from transport import evolve, radial


def initial_states(n, b, host):
    """Four starts plus a decomposition into pure gas and two particle pools."""
    weights = radial(n, 1.0e-7, 1.0e-20, 1.0, 1.0, 2.0)[0]
    basis = np.zeros((3, n + 2))
    basis[0, -1] = 1.0
    basis[1, :n] = weights
    basis[2, -2] = 1.0
    g = 10**0.68 / 5
    return {
        "equal": np.array([b, 1 - b, g]),
        "no_gas": np.array([b, 1 - b, 0.0]),
        "equal_gas": np.array([host.mobile, 1 - host.mobile, g]),
        "uniform": np.array([host.mobile, 1 - host.mobile, host.c / 5]),
    }, basis


def propagate(
    host,
    b,
    dry,
    wet,
    switch,
    ramp,
    ratio,
    growth,
    n,
    steps,
    stop=4.0,
    trace=None,
    prepared=None,
):
    """Apply one shared propagator to every start, preserving inert dilution."""
    coeff, states = initial_states(n, b, host)
    if prepared is not None:
        states = prepared.copy()
    totals = states.sum(axis=1)
    assert np.all((totals > 0) & (totals < 1 + 1e-7))
    initial_mass = 5.0
    rates = {
        v: conductance(1.0, 200 * v, host.alpha) * v**3 for v in (1.0, growth)
    }
    dt = 3 * 3600 / steps
    if trace is not None:
        trace.append(1.0)
    for j in range(steps):
        time = (j + 0.5) * 3 / steps
        m = initial_mass * np.exp(-0.43 * time)
        if time < switch or time >= stop:
            w = 0.0
        else:
            w = min((time - switch) / ramp, 1.0) if ramp else 1.0
        r = 1 + (growth - 1) * w
        k = (
            rates[r]
            if r in rates
            else conductance(1.0, 200 * r, host.alpha) * r**3
        )
        c = host.c * ratio**w
        g = k * m
        if dry == 0 and w == 0:
            inventory = states[:, -2:].sum(axis=1)
            target = inventory * host.mobile * m / (host.mobile * m + c)
            change = (target - states[:, -1]) * (
                -np.expm1(-dt * k * (host.mobile * m + c))
            )
            states[:, -1] += change
            states[:, -2] -= change
        else:
            db = wet if w == 1 else dry * (wet / dry) ** w
            step = Host(c, host.mobile, host.alpha, db, 2.0)
            gas, op = step.operator(m, g, 1.0e-7 * r, n)
            assert gas == n
            root, eig, vec = op
            states = (((states / root) @ vec) * np.exp(dt * eig)) @ vec.T * root
        if trace is not None:
            trace.append(coeff["equal"] @ (states.sum(axis=1) - states[:, -2]))
    assert (
        states.min() > -1.0e-7
        and np.max(abs(states.sum(axis=1) - totals)) < 1.0e-6
    )
    resp = states.sum(axis=1) - states[:, -2]
    if prepared is not None:
        return resp
    return resp, {name: values @ resp for name, values in coeff.items()}


def run(source):
    """Change slow exchange, loading and final volatility one at a time."""
    c = (
        10
        ** source["mixtures"].filter(pl.col("sample") == "W1c")["log_c"].item()
    )
    assert abs(c - 10**0.68) < 1.0e-12
    a = match_mixture(c).mobile
    b = a * c / 13
    hosts = [Host(c, b, 1.0), Host(13.0, a, matching_alpha(c))]
    lower = proxy() / 3.0e8
    upper = proxy() / 1.0e3
    rows = []
    tracks = []
    for name, dry, switch, ramp, ratios, growth, stop in [
        ("frozen", 0.0, 4.0, 0.0, [1.0, 1.0], 1.0, 4.0),
        ("unblock", 0.0, 2.0, 0.0, [1.0, 1.0], 1.0, 4.0),
        ("dry", lower, 4.0, 0.0, [1.0, 1.0], 1.0, 4.0),
        ("late", lower, 2.0, 0.0, [1.0, 1.0], 1.0, 4.0),
        ("early", lower, 1.0, 0.0, [1.0, 1.0], 1.0, 4.0),
        ("brief", lower, 2.0, 0.0, [1.0, 1.0], 1.0, 2.25),
        ("slow_rise", lower, 2.0, 0.5, [1.0, 1.0], 1.0, 4.0),
        ("all", lower, 0.0, 0.0, [1.0, 1.0], 1.0, 4.0),
        ("grow", lower, 2.0, 0.0, [1.0, 1.0], 1.1, 4.0),
        ("both_half", lower, 2.0, 0.0, [0.5, 0.5], 1.1, 4.0),
        ("both_twice", lower, 2.0, 0.0, [2.0, 2.0], 1.1, 4.0),
        ("equal_K", lower, 2.0, 0.0, [13 / c, 1.0], 1.1, 4.0),
        ("reverse", lower, 2.0, 0.0, [2.0, 0.5], 1.1, 4.0),
        ("only_grow", lower, 2.0, 0.0, [1.0, 1.0], 1.1, 4.0),
    ]:
        for n, steps in (
            [(24, 120), (48, 240), (96, 480)]
            if name in ("late", "dry", "unblock")
            else [(32, 240)]
        ):
            pair = []
            for h, ratio in zip(hosts, ratios, strict=True):
                wet = lower if name == "only_grow" else upper
                trace = [] if n == 96 and name in ("late", "dry") else None
                resp, out = propagate(
                    h,
                    b,
                    dry,
                    wet,
                    switch,
                    ramp,
                    ratio,
                    growth,
                    n,
                    steps,
                    stop,
                    trace,
                )
                if trace is not None:
                    assert (
                        len(trace) == steps + 1
                        and abs(trace[-1] - out["equal"]) < 1e-8
                    )
                    for i, p in enumerate(trace):
                        tracks.append(
                            dict(
                                case=name,
                                low=h.c < 13,
                                hours=3 * i / steps,
                                particle=p,
                            )
                        )
                pair.append((resp, out))
            (u, x), (v, y) = pair
            if name == "frozen":
                assert np.max(abs(u - v)) < 1e-10
            for start in x:
                rows.append(
                    dict(
                        case=name,
                        start=start,
                        n=n,
                        steps=steps,
                        dry=dry,
                        wet=wet,
                        switch=switch,
                        ramp=ramp,
                        stop=stop,
                        radius_factor=growth,
                        ratio1=ratios[0],
                        ratio2=ratios[1],
                        mobile1=u[0],
                        slow1=u[1],
                        gas1=u[2],
                        mobile2=v[0],
                        slow2=v[1],
                        gas2=v[2],
                        low=x[start],
                        high=y[start],
                        gap=x[start] - y[start],
                    )
                )
    return {
        "conditioning": pl.DataFrame(rows),
        "switch_curves": pl.DataFrame(tracks),
    }


def preparation(k_low):
    """Track absolute fractions of a unit total tracer inventory, including wall loss."""
    a = match_mixture(k_low).mobile
    b = a * k_low / 13
    alpha = matching_alpha(k_low)
    k = conductance(5.0, 200.0, alpha)
    p0 = 5 / (5 + k_low)
    assert abs((1 - a) - p0 * (1 - b)) < 1e-12
    rows = []
    for n, steps in [(48, 240), (96, 480)]:
        for viscosity in [0.0, 3e8, 1e7, 1e4]:
            db = proxy() / viscosity if viscosity else 0.0
            h = Host(13.0, a, alpha, db, 2.0)
            _, basis = initial_states(n, b, h)
            meta = []
            cohort = []
            for wall in [0.0, 10.0]:
                rate = 1 / (wall * 60) if wall else 0.0
                gas, op = h.operator(5.0, k, 1.0e-7, n, rate)
                dose = op[0] ** 2
                dose[gas] = 0
                for age in [0.0, 1.0, 3.0, 15.0, 30.0, 60.0]:
                    state = evolve(dose, age * 60, op)
                    if not db:
                        state = np.r_[basis[1, :n] * (1 - a), state]
                    p = state.sum() - state[-2]
                    assert min(state) > -1e-8 and state.sum() <= 1 + 1.0e-7
                    cohort.append(state)
                    meta.append(
                        dict(
                            n=n,
                            viscosity=viscosity or None,
                            db=db,
                            wall=wall,
                            age_min=age,
                            particle=p,
                            gas=state[-2],
                            remaining=state.sum(),
                            b=state[-1] / p,
                            enhance=(p - state[-1]) / state[-1] * a / (1 - a),
                        )
                    )
            states = np.array(cohort)
            for switch in (4.0, 2.0):
                low = (
                    propagate(
                        Host(k_low, b, 1.0),
                        b,
                        db,
                        proxy() / 1e3,
                        switch,
                        0.0,
                        1.0,
                        1.0,
                        n,
                        steps,
                    )[1]["equal"]
                    * p0
                )
                result = propagate(
                    h,
                    b,
                    db,
                    proxy() / 1e3,
                    switch,
                    0.0,
                    1.0,
                    1.0,
                    n,
                    steps,
                    prepared=states,
                )
                for row, high in zip(meta, result, strict=True):
                    rows.append(
                        dict(
                            **row,
                            switch_h=switch,
                            low=low,
                            high=high,
                            gap=low - high,
                        )
                    )
    return pl.DataFrame(rows)
