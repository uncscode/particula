"""Free-energy phase tests at fixed chamber humidity and their activation transfer."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import warnings
from scipy.special import xlogy
from common import model, RHO, T, M_WATER, masses_from_molality, equilibrium
from particula_aiomfac.model import _tables
from activation import Physics, peaks
from lookup import mixed

Prepared = type(model("AS", 8))
NATIVE = Prepared.evaluate
THRESHOLD = 0.0002


def chamber_temperature(rh):
    # Inverse Magnus saturation pressure over liquid water. Water-vapor
    # pressure 610 Pa assumes the controlled gas was water dominated.
    x = np.log((610 / (rh / 100)) / 611.2)
    return 273.15 + 243.12 * x / (17.62 - x)


def dry_x(host, chain, v):
    md = model(host, chain)
    return (v * 1300.0 / md.salt_mw[0]) / (
        v * 1300.0 / md.salt_mw[0] + (1 - v) * RHO[host] / md.salt_mw[1]
    )


def hull_values(x, y):
    hull = []
    for i in range(len(x)):
        while len(hull) > 1:
            a, b = hull[-2:]
            if (y[i] - y[b]) * (x[b] - x[a]) > (y[b] - y[a]) * (x[i] - x[b]):
                break
            hull.pop()
        hull.append(i)
    return np.array(hull)


def charge_grid(chain, v, rh, mode):
    na = 202
    nh4 = 204
    so4 = 261
    org = 300 + chain
    md = model("AS", chain)
    tab = _tables()
    masses = {
        na: tab["SMWC"][na - 201] * 0.001,
        nh4: tab["SMWC"][nh4 - 201] * 0.001,
        so4: tab["SMWA"][so4 - 241] * 0.001,
    }
    masses[org] = md.salt_mw[0] - masses[na]
    assert abs(2 * masses[nh4] + masses[so4] - md.salt_mw[1]) < 5e-8
    mw = np.array([masses[i] for i in md.ions])
    ion_model = replace(
        md,
        ncomponents=5,
        virtual_count=0,
        neutral_indices=np.array([0]),
        salt_indices=np.arange(1, 5),
        salt_mw=mw,
        stoich=np.eye(4),
    )
    nx, nm, nt = {
        "pilot": (51, 141, 17),
        "fine": (95, 221, 33),
        "refined": (151, 321, 65),
    }[mode]
    # Mole fraction of dry organic formula units converts to fraction of charge.
    x = dry_x("AS", chain, v)
    p = x / (2 - x)
    temp = chamber_temperature(rh)
    m = np.geomspace(0.005, 430.0, nm)
    stride = np.log(m[1] / m[0])
    u = m[None, :]
    d = []
    base = []
    prod = []
    sums = []
    axes = []
    for ang in np.unique(np.r_[np.arange(nt - 1) * np.pi / (nt - 1), np.pi / 4]):
        c = np.array([np.cos(ang), np.sin(ang)])
        pos = min((1 - p) / z if z > 0 else -p / z for z in c if abs(z) > 1e-10)
        neg = max(-p / z if z > 0 else (1 - p) / z for z in c if abs(z) > 1e-10)
        s = np.unique(np.r_[np.linspace(neg, pos, nx), 0.0])
        x1, y = np.clip(p + s[:, None] * c, 0, 1).T
        ions = {
            na: y[:, None] * u,
            nh4: (1 - y)[:, None] * u,
            org: x1[:, None] * u,
            so4: (1 - x1[:, None]) * u / 2,
        }
        mass = np.concatenate(
            [
                np.ones((len(s), nm, 1)),
                np.stack([ions[i] * masses[i] for i in md.ions], axis=-1),
            ],
            axis=2,
        )
        r = ion_model.evaluate(mass, temp)
        im = r.ion_molalities
        chem = np.sum(
            xlogy(im, im)
            + np.multiply(
                im, r.ion_log_coefficients, out=np.zeros_like(im), where=im > 0
            ),
            axis=-1,
        )
        z = (np.log(r.neutral_activities[..., 0] / (rh / 100)) / M_WATER + chem) / u
        if not np.all(np.isfinite(z)):
            raise RuntimeError("nonfinite charge basis")
        base.append(z)
        prod.append(ions[org] * ions[so4] / u)
        sums.append(ions[org] + ions[so4])
        axes.append((ang, s, x1, y))
    return axes, base, prod, sums, p, m, stride


def gap(data, lam, scale):
    axes, base, prod, sums, p, m, stride = data
    output = []
    for (ang, s, x, y), g, a, n in zip(axes, base, prod, sums):
        grid = g + lam * a / (1 + n / scale)
        j = grid.argmin(axis=1)
        i = np.arange(len(j))
        values = grid[i, j].copy()
        mopt = m[j].copy()
        ok = (j > 0) & (j < len(m) - 1)
        k = i[ok]
        mid = j[ok]
        l, c, r = grid[k, mid - 1], grid[k, mid], grid[k, mid + 1]
        shift = np.clip((l - r) / (2 * np.maximum(l + r - 2 * c, 1e-12)), -1, 1)
        values[k] = c + 0.25 * (r - l) * shift
        mopt[k] *= np.exp(shift * stride)
        hull = hull_values(s, values)
        idx = np.flatnonzero(s == 0)[0]
        where = np.searchsorted(hull, idx)
        right = hull[where]
        left = right if right == idx else hull[where - 1]
        delta = (values[idx] - np.interp(0.0, s[hull], values[hull])) * 2 / (1 + p)
        output.append(
            (
                max(0, delta),
                ang,
                x[left],
                y[left],
                x[right],
                y[right],
                mopt[left],
                mopt[right],
                not (ok[left] and ok[right]),
            )
        )
    return max(output, key=lambda x: x[0]), min(
        output, key=lambda x: abs(x[1] - np.pi / 4)
    )


def gated(data, star, pow_):
    axes, base, prod, sums, p, m, stride = data
    a = [j * (n / (star + n)) ** pow_ if pow_ else j for j, n in zip(prod, sums)]
    return axes, base, a, sums, p, m, stride


def calibrate(data, star, power):
    d = gated(data, star, power)
    lo, hi = 0.0, 4.0
    assert gap(d, hi, 12.0)[0][0] > THRESHOLD
    for _ in range(26):
        mid = (lo + hi) / 2
        if gap(d, mid, 12.0)[0][0] < THRESHOLD:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def increments(t, s, lam, scale):
    denom = 1.0 + (t + s) / scale
    a = lam * s * (1.0 + s / scale) / denom**2
    b = lam * t * (1.0 + t / scale) / denom**2
    w = -M_WATER * lam * t * s / denom**2
    return w, a, b


@contextmanager
def host_interaction(host, chain, lam, scale):
    def eval_mod(md, masses, temp, *, diagnostics=False):
        out = NATIVE(md, masses, temp, diagnostics=diagnostics)
        organic = md.ions.index(300 + chain)
        anion = md.ions.index(261 if host == "AS" else 242)
        t, s = out.ion_molalities[..., organic], out.ion_molalities[..., anion]
        w, a, b = increments(t, s, lam, scale)
        lng = out.ion_log_coefficients.copy()
        lng[..., organic] += a
        lng[..., anion] += b
        neutral = out.neutral_log_coefficients.copy()
        neutral[..., 0] += w
        act = out.neutral_activities.copy()
        act[..., 0] *= np.exp(np.clip(w, -700, 700))
        return replace(
            out,
            ion_log_coefficients=lng,
            neutral_log_coefficients=neutral,
            neutral_activities=act,
        )

    with patch.object(Prepared, "evaluate", eval_mod):
        yield


def task(inp):
    r, ir, lam8, scale, calibration, inventory, parent = inp
    chain, host = r["chain"], r["host"]
    lam = lam8 * (chain - 1) / 7
    q = float(parent["q" + str(chain)]) if inventory == "C2C7_fitted" else 1.0
    p = float(parent["p"]) if inventory == "C2C7_fitted" else 1.0

    def law(h, c, t, s):
        return mixed(h, c, t, s) + increments(t, s, lam, scale)[0]

    with patch("activation.mixed", law):
        pk = peaks(r, q, p, "salt", Physics(), n=193)
    direct = []
    nphase = []
    gap = 0
    with warnings.catch_warnings(), host_interaction(host, chain, lam, scale):
        warnings.simplefilter("ignore")
        for idx, d in enumerate(r["sizes"]):
            t, s = pk["m"][0, idx], pk["host_m"][0, idx]
            try:
                eq = equilibrium(
                    model(host, chain), masses_from_molality(host, chain, t, s), T
                )
                aw = np.log(eq.alpha.neutral_activities[0])
                h = pk["h"][0, idx] + aw - pk["law"][0, idx]
                nphase.append(1 + (eq.beta is not None))
                direct.append(abs(aw - pk["law"][0, idx]))
            except (ValueError, RuntimeError, ArithmeticError):
                gap += 1
    return dict(
        row=ir,
        chain=chain,
        host=host,
        v=r["v"],
        lambda8=lam8,
        scale=scale,
        calibration=calibration,
        inventory=inventory,
        obs=r["obs"],
        sd=r["sd"],
        q=q,
        p=p,
        pred=pk["k"].mean(),
        k_small=pk["k"][0, 0],
        small_nm=r["sizes"][0],
        k_large=pk["k"][0, -1],
        large_nm=r["sizes"][-1],
        m_org_max=pk["m"].max(),
        m_host_max=pk["host_m"].max(),
        max_bulk_phases=max(nphase, default=0),
        phase_gaps=gap,
        max_phase_logaw_delta=max(direct, default=np.nan),
    )
