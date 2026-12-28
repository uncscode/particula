"""Run the reported Graciosa receiver flights and compare with saved results."""

from itertools import product

import numpy as np
import polars as pl
import warp as wp
from particula.gpu.properties.particle_properties import (
    vapor_transition_correction_wp,
)
from transfer import H, R, constants, library, line, optimize, receiver, table

f = wp.float64


@wp.func
def dragtime(r: f, rho: f, rel: f):
    mu = f(1.813800585198193e-5)
    kn = f(6.6e-8) / r
    slip = f(1.0) + kn * (f(1.257) + f(0.4) * wp.exp(-f(1.1) / kn))
    re = f(2.4) * r * wp.abs(rel) / mu
    mult = f(1.0)
    if re >= f(0.1):
        mult += f(0.15) * wp.pow(re, f(0.687))
    return f(2.0) * rho * r * r * slip / (f(9.0) * mu * mult)


@wp.kernel
def flight(
    params: wp.array2d(dtype=f),
    out: wp.array2d(dtype=f),
    n: int,
    seed: int,
    dtmax: f,
    evap: f,
):
    idx = wp.tid()
    i = idx // n
    rd = params[i, 0] * f(5.0e-7)
    rh = params[i, 1]
    vel = params[i, 2]
    rms = params[i, 3]
    corr = params[i, 4]
    beta = params[i, 5]
    diff = params[i, 6]
    zone = params[i, 7]
    z = params[i, 8]
    # Initial equivalent water volume v0. Dry material adds b*v0.
    b = f(35.0 / 2160.0)
    w = f(1.0)
    wend = f(1.1) * b * rh / (f(1.0) - rh)
    r0 = rd / wp.pow(b, f(1.0 / 3.0))
    r = r0 * wp.pow(b + w, f(1.0 / 3.0))
    rng = wp.rand_init(seed, idx)
    tauair = f(270.0)  # 13.5 L at 3 L/min
    remain = f(1.0)
    exitw = f(0.0)
    exita = f(0.0)
    exitb = f(0.0)
    age = f(0.0)
    rfact = params[i, 9]
    alk = params[i, 10]
    air = f(0.0)
    clock = f(0.0)
    # X = retained fraction at zero gas, Y = response to constant gas per v0
    X = f(1.0)
    Y = f(0.0)
    event = f(0.0)
    steps = f(0.0)
    while clock < f(1350.0):
        rho = (f(1000.0) * w + f(2160.0) * b) / (w + b)
        tau = dragtime(r, rho, air - vel)
        h = dtmax
        if clock < wp.min(f(0.2), f(8.0) * tau):
            h = wp.min(h, wp.max(f(0.000001), f(0.04) * tau * rfact))
        if wp.abs(w - wend) > f(1.0e-7):
            h = wp.min(h, f(0.08) * rfact * r * r / evap)
        h = wp.min(h, wp.max(f(0.00000001), f(0.2) * (clock + f(0.0000001))))
        # OU vertical air velocity, exponential relaxation of drop velocity
        decay = wp.exp(-h / corr)
        air1 = decay * air + wp.sqrt(f(1.0) - decay * decay) * rms * f(
            wp.randn(rng)
        )
        mean = (air + air1) * f(0.5)
        vt = mean - f(9.80665) * (f(1.0) - f(1.2) / rho) * tau
        dv = (vel - vt) * (f(1.0) - wp.exp(-h / tau))
        znext = z + vt * h + tau * dv
        air = air1
        vel = vel - dv
        if znext <= f(0.0):
            event = f(1.0)
            h = h * z / (z - znext)
        elif znext >= f(0.25):
            event = f(2.0)
            h = h * (f(0.25) - z) / (znext - z)
        # d(w)/dt = -3*r*evap/r0^3*(aw-RH). Linearized exponential,
        # monotonically approaching kappa equilibrium for constant RH.
        lam = (
            f(3.0)
            * r
            * evap
            * (f(1.0) - rh)
            / (r0 * r0 * r0 * (w + f(1.1) * b))
        )
        w1 = wend + (w - wend) * wp.exp(-h * lam)
        wm = (w + w1) * f(0.5)
        rm = r0 * wp.pow(wm + b, f(1.0 / 3.0))
        # alk = 0 for constant pH, else smoothly switch with water loss
        bb = beta
        if alk > f(0.0):
            prog = wp.min(f(1.0), (f(1.0) - wm) / alk)
            bb = beta * wp.exp(f(14.012) * (f(1.0) - prog))
        rate = f(3.0) * rm * diff / (r0 * r0 * r0 * bb * wm)
        if params[i, 12] > f(0.0):
            rate *= vapor_transition_correction_wp(
                params[i, 11] / rm, params[i, 12]
            )
        change = f(1.0) - wp.exp(-h * rate)
        if h * rate < f(1.0e-5):
            change = h * rate * (f(1.0) - h * rate * f(0.5))
        X1 = X * (f(1.0) - change)
        Y1 = Y + (bb * wm - Y) * change
        # Evaluate the conditional mean over exponential sampling times.
        if z > f(0.25) * (f(1.0) - zone):
            hazard = h / (tauair * zone)
            take = (
                remain
                * hazard
                * (f(1.0) - hazard * f(0.5) + hazard * hazard / f(6.0))
            )
            exitw += take * wm
            exita += take * (X + X1) * f(0.5)
            exitb += take * (Y + Y1) * f(0.5)
            remain -= take
        age += h * remain
        X = X1
        Y = Y1
        r = r0 * wp.pow(w1 + b, f(1.0 / 3.0))
        w = w1
        clock += h
        steps += f(1.0)
        z = znext
        if event > f(0.0):
            break
    out[idx, 0] = event
    out[idx, 1] = age
    out[idx, 2] = w
    out[idx, 3] = X
    out[idx, 4] = Y
    out[idx, 5] = steps
    out[idx, 6] = remain
    out[idx, 7] = exitw
    out[idx, 8] = exita
    out[idx, 9] = exitb


def execute(params, n, seed, dt, device="cuda:0"):
    p = wp.array(np.array(params, dtype=float), device=device, dtype=f)
    out = wp.empty((len(params) * n, 10), device=device, dtype=f)
    wp.launch(
        flight,
        dim=len(params) * n,
        inputs=[p, out, n, seed, dt, float(constants())],
        device=device,
    )
    wp.synchronize_device(device)
    x = out.numpy().reshape(len(params), n, 10)
    assert (
        np.isfinite(x).all()
        and (x >= 0).all()
        and (x[:, :, 2:4] <= 1 + 1e-12).all()
    )
    return x


def config(
    v,
    sig,
    tc,
    zone,
    rh,
    rfact=1.0,
    ph=8.1,
    scale=1.0,
    z=0.001,
    diff=1e-5,
    grid=None,
):
    if grid is None:
        grid = [
            0.03,
            0.05,
            0.075,
            0.1,
            0.15,
            0.2,
            0.3,
            0.4,
            0.5,
            0.65,
            0.8,
            1.0,
            1.25,
            1.5,
            2.0,
            2.5,
            3.0,
            4.0,
            5.0,
            7.0,
            10.0,
        ]
    return [
        [d, rh, v, sig, tc, R * 298 * H(ph, scale), diff, zone, z, rfact, 0.0]
        for d in grid
    ]


def reduce_paths(params, x, dt, seed, rep=8):
    rows = []
    for p, u in zip(params, x):
        d, rh, v, sig, tc, beta, diff, zone, z, rfact, alk = p[:11]
        for j, t in enumerate(np.split(u, rep)):
            ev, life, w, a, b, steps, rem, ew, ea, eb = t.T
            assert np.all(
                (rem <= 1) & (ea <= 1 - rem + 1e-11) & (ew <= 1 - rem + 1e-11)
            )
            vals = dict(
                d=d,
                rh=rh,
                v=v,
                sig=sig,
                tc=tc,
                beta=beta,
                diff=diff,
                zone=zone,
                z=z,
                dt=dt,
                seed=seed,
                rfact=rfact,
                alk=alk,
                n=len(t),
                rep=j,
                escape=(1 - rem).mean(),
                returned=((ev == 1) * rem).mean(),
                lid=((ev == 2) * rem).mean(),
                censor=((ev == 0) * rem).mean(),
                t=life.mean(),
                w=(w * rem + ew).mean(),
                loss=(1 - a * rem - ea).mean(),
                uptake=(b * rem + eb).mean(),
                exit_w=ew.mean(),
                exit_a=ea.mean(),
                exit_b=eb.mean(),
                steps=steps.mean(),
                return_w=((ev == 1) * w * rem).mean(),
                return_a=((ev == 1) * a * rem).mean(),
                return_b=((ev == 1) * b * rem).mean(),
            )
            rows.append(vals)

    return pl.DataFrame(rows)


def blocks(
    code, refine=False, alpha=None, scale=1.0, small=False, gradual=False
):
    """Use the same random streams across the chemistry alternatives."""
    i, j, k, m, h = map(int, code)
    grid = None
    if refine:
        grid = np.r_[
            table("spectrum.csv", True)["d_um"].to_numpy(),
            np.geomspace(0.87, 10.0, 19),
        ]
    factor = 0.25 if small else 0.5
    p = config(
        2.0,
        [0.03, 0.1, 0.01][i],
        [0.05, 0.25][m],
        [1.0, 0.2][j],
        [0.9, 0.97][k],
        rfact=factor,
        ph=2.0 if gradual else 8.1,
        scale=scale,
        z=[0.001, 0.025][h],
        grid=grid,
    )
    speed = np.sqrt(8 * 8.314462618 * 298 / (np.pi * 0.11402))
    for row in p:
        if gradual:
            row[10] = 1.0 - 9.0 * 1.1 * 35 / 2160
        # Zero flags the continuum control. Physical alpha is positive.
        row.extend([3e-5 / speed, alpha or 0.0])
    n, width = (8192, 8) if refine else (16384, len(p))
    dt = 0.005 * factor
    groups = []
    for pos in range(0, len(p), width):
        seed = (700000 if refine else 45000) + int(code) + 997 * pos
        params = p[pos : pos + width]
        groups.append(
            reduce_paths(params, execute(params, n, seed, dt), dt, seed)
        )
    return pl.concat(groups)


def combine(frame):
    """Pool equal-size blocks before fitting launch rates."""
    return frame.group_by("d").mean().sort("d")


def solve(t, alpha=None, ph=2.0, fac=1.0, fixed=False):
    """Return the best donor and shared state at the point of dilution."""
    fit = receiver(t)
    if fit is None:
        return None
    donors = library(float(t["rh"][0]), ph, fac, alpha)
    if fixed:
        donors = donors.filter((pl.col("d") == 10) & (pl.col("speed") == 5))
    return optimize(t, donors, fit, ph, fac)


def replay():
    """Repeat the feasibility grid, size refinement and detector calculations."""
    checks = table("checks.json")
    expected = table("paths.csv")
    valid = []
    for indices in product(range(3), range(2), range(2), range(2), range(2)):
        code = "".join(map(str, indices))
        t = combine(blocks(code))
        result = solve(t)
        row = expected.filter(pl.col("case") == "path" + code).row(
            0, named=True
        )
        feasible = (
            row["resolved_share"] > 0.999999
            and row["orig"] <= 1800
            and row["pct_cap"] <= 100
        )
        assert feasible == (result is not None), code
        if result:
            valid.append((result[0]["total"], code))
        print(code, "feasible" if result else "excluded", flush=True)
    print("Feasible cases", len(valid), "largest inventory", max(valid))
    code = "20101"
    assert len(valid) == 28 and max(valid)[1] == code
    np.testing.assert_allclose(
        max(valid)[0], checks["continuum_21_ppt"], rtol=0.01
    )
    fine = combine(blocks(code, True))
    total = solve(fine)[0]["total"]
    np.testing.assert_allclose(total, checks["continuum_55_ppt"], rtol=0.01)
    expected = table("transfer.csv")
    for alpha, scale, small in [
        (1.0, 1.0, False),
        (0.1, 1.0, False),
        (0.01, 1.0, False),
        (1.0, 0.1, False),
        (1.0, 1.0, True),
    ]:
        frame = blocks(code, True, alpha, scale, small)
        t = combine(frame)
        key = f"fs{code}a{round(alpha * 100):03d}" + (
            "t" if small else "h" if scale != 1 else ""
        )
        if key == "fs20101a100":
            totals = [
                solve(combine(g), alpha, fixed=True)[0]["total"]
                for g in frame.partition_by("rep")
            ]
            np.testing.assert_allclose(totals, checks["blocks_ppt"], rtol=0.02)
            print("Eight blocks", totals)
        for row in expected.filter(pl.col("case") == key).iter_rows(named=True):
            z, state = solve(t, alpha, row["ph"], row["fac"])
            out = line(t, state, 0.485, row["post"], fac=scale, alpha=alpha)
            print(
                key,
                row["ph"],
                row["post"],
                z["total"],
                out["line_ppt"],
                flush=True,
            )
            np.testing.assert_allclose(
                [z["total"], out["line_ppt"]],
                [row["total"], row["line_ppt"]],
                rtol=0.01,
            )
    t = combine(blocks(code, True, 1.0, gradual=True))
    z, state = solve(t, 1.0)
    out = line(t, state, 0.485, alpha=1.0, gradual=True, prec=0.1)
    print("Gradual acidification", out["line_ppt"])
    np.testing.assert_allclose(
        [z["gas"], z["total"], out["line_ppt"]],
        checks["gradual_ppt"],
        rtol=0.01,
    )


if __name__ == "__main__":
    replay()
