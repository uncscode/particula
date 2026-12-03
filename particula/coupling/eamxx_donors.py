"""Donor-cell residence and finite inventories for the periodic CPU exchange."""

import numpy as np

from particula.coupling.eamxx_split import DENSITY, LENGTH, SEED_MASS
from particula.dynamics.parcel import (
    RD,
    RHO_W,
    RV,
    WATER_FACTOR,
    _equilibrium,
    _saturation_pressure,
)
from particula.gas.properties.thermal_conductivity import (
    get_thermal_conductivity,
)


def residence(start, end, initial_faces, final_faces, dt):
    """Cut straight substep paths at periodic faces and moving pressure faces.

    Return row ID, flat host-cell ID and seconds, sorted in particle/path order.
    Each column's pressure faces vary linearly in time.
    """
    n = len(start)
    ids = np.arange(n)
    dims = np.array(initial_faces.shape[:2])
    width = LENGTH / dims
    shift = end - start
    # Parameterize by f in [0,1]. Horizontal faces use unwrapped coordinates.
    pid, cuts = [ids, ids], [np.zeros(n), np.ones(n)]
    for axis in range(2):
        a = start[:, axis] / width[axis]
        b = end[:, axis] / width[axis]
        lower = np.floor(np.minimum(a, b))
        crossings = np.ceil(np.maximum(a, b)) - lower - 1
        for j in range(1, int(crossings.max(initial=0)) + 1):
            keep = crossings >= j
            pid.append(ids[keep])
            cuts.append((lower[keep] + j - a[keep]) / (b[keep] - a[keep]))

    def intervals(rows, points):
        rows, points = np.concatenate(rows), np.concatenate(points)
        order = np.lexsort((points, rows))
        rows, points = rows[order], points[order]
        keep = (rows[:-1] == rows[1:]) & (points[1:] > points[:-1])
        return rows[:-1][keep], points[:-1][keep], points[1:][keep]

    row, left, right = intervals(pid, cuts)
    xy = start[row, :2] + shift[row, :2] * ((left + right) / 2)[:, None]
    x, y = (np.floor(xy / width).astype(int) % dims).T
    first = initial_faces[x, y]
    slope = final_faces[x, y] - first
    relative = start[row, 2, None] - first
    velocity = shift[row, 2, None] - slope
    fraction = np.divide(
        -relative,
        velocity,
        out=np.full_like(relative, np.inf),
        where=velocity != 0,
    )
    seg, face = np.where(
        (fraction > left[:, None]) & (fraction < right[:, None])
    )
    segment = np.arange(len(row))
    seg, left, right = intervals(
        [segment, segment, seg], [left, right, fraction[seg, face]]
    )
    middle = (left + right) / 2
    k = ((relative[seg] + velocity[seg] * middle[:, None]) >= 0).sum(axis=1) - 1
    cells = np.ravel_multi_index(
        (x[seg], y[seg], k), (*dims, first.shape[-1] - 1)
    )
    return row[seg], cells, dt * (right - left)


def chemistry(a, b, air, dry, count, visits, dt, rate):
    """Solve A→B→particle for fixed residence-weighted area in each donor.

    A and B are kg/kg moist air and have equal molar masses. The controlled
    A reaction uses rate in s^-1. B's sink scales with area per kg of air.
    Return gas ratios, new dry kg per particle and represented donor uptake.
    """
    row, cell, seconds = visits
    share = (dry[row] / SEED_MASS) ** (2 / 3) * seconds
    weights = count[row] * share
    area_time = np.bincount(cell, weights, minlength=air.size)
    alpha = dt * rate
    beta = (rate * area_time / (1e8 * air.ravel())).reshape(air.shape)
    delta = abs(beta - alpha)
    divided = np.divide(
        -np.expm1(-delta), delta, out=np.ones_like(delta), where=delta > 0
    )
    made = -np.expm1(-alpha) * a
    b_from_a = a * alpha * np.exp(-np.minimum(alpha, beta)) * divided
    loss = np.where(
        beta > 0, np.maximum(0.0, made - b_from_a) - b * np.expm1(-beta), 0.0
    )
    # Evaluate B directly to retain the small residual at strong depletion.
    remaining = np.where(beta > 0, b * np.exp(-beta) + b_from_a, b + made)
    gain = air * loss
    increment = np.bincount(
        row, gain.ravel()[cell] * share / area_time[cell], minlength=len(dry)
    )
    return a * np.exp(-alpha), remaining, dry + increment, gain


def wet_geometry(dry, water):
    """Wet radius (m) and water volume fraction for internally mixed seeds."""
    liquid = water / RHO_W
    volume = dry / DENSITY + liquid
    return np.cbrt(3 * volume / (4 * np.pi)), liquid / volume


def water_demand(dry, water, rh, temperature, pressure, seconds, latent):
    """Backward Euler diffusional growth in squared radius below saturation.

    Use the parcel's liquid saturation pressure, κ-Köhler relation (κ=0.3)
    and continuum diffusion/thermal resistances. Above saturation hold water.
    """
    dry_r = np.cbrt(3 * dry / (4 * np.pi * DENSITY))
    wet_r, _ = wet_geometry(dry, water)
    saturation = _saturation_pressure(temperature)
    diffusion = 2.11e-5 * (temperature / 273.15) ** 1.94 * (101325 / pressure)
    resistance = RHO_W * (
        RV * temperature / (diffusion * saturation)
        + latent
        / (get_thermal_conductivity(temperature) * temperature)
        * (latent / (RV * temperature) - 1)
    )
    step = 2 * seconds / resistance
    lo = dry_r.copy()
    hi = np.sqrt(wet_r**2 + step * np.minimum(rh, 1))
    for _ in range(38):
        r = (lo + hi) / 2
        residual = (
            r**2
            - wet_r**2
            + step * (_equilibrium(r, dry_r, temperature, 0.3) - rh)
        )
        lo, hi = np.where(residual < 0, r, lo), np.where(residual < 0, hi, r)
    r = (lo + hi) / 2
    target = WATER_FACTOR * (r - dry_r) * (r * r + r * dry_r + dry_r**2)
    return np.where((rh < 1) & (seconds > 0), target - water, 0.0)


def share_water(cell, count, demand, available):
    """Limit simultaneous positive demands to donor vapor plus evaporation."""
    evaporation = np.bincount(
        cell, count * np.maximum(-demand, 0), minlength=available.size
    )
    requests = np.bincount(
        cell, count * np.maximum(demand, 0), minlength=available.size
    )
    supply = available.ravel() + evaporation
    # Scaling and then summing many represented gains can round above the
    # donor inventory. Reserve its summation error only at the supply limit.
    visits = np.bincount(cell, minlength=available.size)
    guard = (2 * visits + 4) * np.finfo(float).eps
    usable = supply * (1 - guard)
    scale = np.divide(
        usable, requests, out=np.ones_like(supply), where=requests > usable
    )
    accepted = np.where(demand > 0, demand * np.minimum(1, scale[cell]), demand)
    return accepted, np.bincount(
        cell, count * accepted, minlength=available.size
    ).reshape(available.shape)


def move_liquid(previous, current, represented, transport):
    """Record signed kg carried across donor boundaries before reaction."""
    changes = previous != current
    np.add.at(transport.ravel(), previous[changes], -represented[changes])
    np.add.at(transport.ravel(), current[changes], represented[changes])


def water_exchange(
    qv, temp, pressure, air, dry, liquid, count, visits, latent, cp, ledger=None
):
    """Process each particle's successive visits with shared finite donors."""
    row, cell, seconds = visits
    liquid = liquid.copy()
    net = np.zeros_like(qv)
    saturated = 0.0
    if not row.size:
        return liquid, net, saturated
    # A particle's next donor sees the accepted water from its preceding one.
    ix = np.arange(len(row))
    ordinal = ix - np.maximum.accumulate(
        np.where(np.r_[True, np.diff(row) != 0], ix, 0)
    )
    for j in range(ordinal.max() + 1):
        take = ordinal == j
        r, c, h = row[take], cell[take], seconds[take]
        if ledger is not None:
            locations, transport = ledger
            move_liquid(locations[r], c, count[r] * liquid[r], transport)
            locations[r] = c
        dq = net.ravel()[c] / air.ravel()[c]
        t = temp.ravel()[c] + latent / cp * dq
        q = qv.ravel()[c] - dq
        p = pressure.ravel()[c]
        rh = p * q / (RD / RV + (1 - RD / RV) * q) / _saturation_pressure(t)
        saturated += np.sum(count[r] * h * (rh >= 1))
        demand = water_demand(dry[r], liquid[r], rh, t, p, h, latent)
        accepted, change = share_water(
            c, count[r], demand, np.maximum(0.0, qv * air - net)
        )
        liquid[r] += accepted
        net += change
    return liquid, net, saturated
