# %% Ice activation, depositional growth, entrainment, sublimation and fallout.
"""Run matched zeolite cloud parcels on the CUDA device."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import itertools
import json
import time
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
import warp as wp
from scipy.optimize import brentq
from boxes import load, smooth, source_radii

f64 = wp.float64
T0 = 230.0
P0 = 30000.0
EPS = 0.622
RD = 287.05
CP = 1005.0
LS = 2.834e6
G0 = 9.80665
RHO = 917.0
WATER_FACTOR = 4 * np.pi * RHO / 3
S0 = 1.06
END = 1.31774
MIX_TIME = 1200.0
PAPER = Path(__file__).resolve().parents[1]


def esi(t):
    return np.exp(
        9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t
    )


def mixing_ratio(e, p):
    return EPS * e / (p - e)


def dry_at_height(dz):
    t = T0 - G0 * dz / CP
    return t, P0 * (t / T0) ** (CP / RD)


Q0 = mixing_ratio(S0 * esi(T0), P0)


def peak_no_ice(dz):
    t, p = dry_at_height(dz)
    return p * Q0 / (EPS + Q0) / esi(t)


HEIGHT = brentq(lambda z: peak_no_ice(z) - END, 1.0, 500.0)
TOP_T, TOP_P = dry_at_height(HEIGHT)


@dataclass(frozen=True)
class Case:
    case: str
    speed: float = 0.2
    entrained: float = 0.5
    env_rhi: float = 0.65
    env_warming: float = 0.0
    old_L: float = 0.0
    old_radius_um: float = 20.0
    settling: float = 1.0
    alpha: float = 1.0
    mineral_L: float = 100.0
    equal_iwc: float = 0.0
    response_scale: float = 1.0
    humid_bias: float = 0.0
    edge_settling: float = 1.0


def suite():
    cases = [
        Case("reference"),
        Case("closed", entrained=0.0),
        Case("saturated_edge", env_rhi=1.0),
        Case("fixed_mass", equal_iwc=2.0),
        Case("fixed_mass_slow_mix", equal_iwc=2.0, entrained=0.15),
        Case("inherited", old_L=10.0),
        Case("dry_edge", entrained=0.70),
        Case("no_fallout", settling=0.0),
        Case("warm_edge", env_warming=2.0),
    ]
    for speed, ent, rhi, seed in itertools.product(
        [0.1, 0.5], [0.15, 0.35, 0.5, 0.7], [0.50, 0.8], [0.0, 10.0]
    ):
        cases.append(Case(f"sweep_{len(cases)}", speed, ent, rhi, old_L=seed))
    for seed, ent, alpha in itertools.product(
        [0.0, 10.0, 100.0], [0.35, 0.5], [0.1, 1.0]
    ):
        cases.append(
            Case(
                f"feedback_{len(cases)}", old_L=seed, entrained=ent, alpha=alpha
            )
        )
    for mass, ent, rhi in itertools.product(
        [0.5, 2.0, 8.0], [0.15, 0.35, 0.5, 0.7], [0.5, 0.8]
    ):
        cases.append(
            Case(
                f"mass_{len(cases)}", equal_iwc=mass, entrained=ent, env_rhi=rhi
            )
        )
    for ent, sc, h in itertools.product(
        [0.35, 0.5, 0.7], [0.7, 1.3], [-1.0, 1.0]
    ):
        cases.append(
            Case(
                f"error_{len(cases)}",
                entrained=ent,
                response_scale=sc,
                humid_bias=h,
            )
        )
    for mass, ent, settling in itertools.product(
        [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        [0.25, 0.35, 0.45, 0.5, 0.55, 0.65, 0.7],
        [0.0, 1.0],
    ):
        cases.append(
            Case(
                f"edge_scan_{len(cases)}",
                equal_iwc=mass,
                entrained=ent,
                env_rhi=0.5,
                edge_settling=settling,
            )
        )
    return cases


@wp.func
def ice_pressure(t: f64):
    return wp.exp(
        f64(9.550426)
        - f64(5723.265) / t
        + f64(3.53068) * wp.log(t)
        - f64(0.00728332) * t
    )


@wp.kernel
def evolve(
    params: wp.array2d(dtype=f64),
    weights: wp.array2d(dtype=f64),
    th: wp.array(dtype=f64),
    vfall: wp.array(dtype=f64),
    core: f64,
    dzmax: f64,
    end_temp: f64,
    qinitial: f64,
    dt_hint: f64,
    r: wp.array2d(dtype=f64),
    n: wp.array2d(dtype=f64),
    hist: wp.array3d(dtype=f64),
    rs: wp.array3d(dtype=f64),
    ns: wp.array3d(dtype=f64),
):
    i = wp.tid()
    rate = params[i, 0]
    entr = params[i, 1]
    env_rh = params[i, 2]
    dw = params[i, 3]
    old = params[i, 4]
    rold = params[i, 5]
    fallout = params[i, 6]
    alpha = params[i, 7]
    abundance = params[i, 8]
    match_mass = params[i, 9]
    nb = th.shape[0]
    ice_density = f64(917.0)
    # Use the same factor for births, deaths, budgets, and optical size outputs.
    massfactor = f64(4.0) * f64(3.14159265358979323846) * ice_density / f64(3.0)
    t = f64(230.0)
    p = f64(30000.0)
    q = qinitial
    rd = f64(287.05)
    cp = f64(1005.0)
    ls = f64(2834000.0)
    eps = f64(0.622)
    rho = p / (rd * t * (f64(1.0) + q / eps))
    for k in range(nb):
        n[i, k] = weights[i, k] * abundance * f64(1000.0) / rho
        r[i, k] = core
    r[i, nb] = rold
    n[i, nb] = old * f64(1000.0) / rho
    ice = massfactor * n[i, nb] * rold * rold * rold
    initial = q + ice
    net_mix = f64(0.0)
    fall = f64(0.0)
    evap = f64(0.0)
    depos = f64(0.0)
    mixice = f64(0.0)
    maximum = f64(0.0)
    limit = f64(0.0)
    for phase in range(2):
        if phase == 1:
            fallout *= params[i, 10]
        duration = dzmax / rate if phase == 0 else f64(1200.0)
        # 40 equal output intervals per phase, exact endpoints at every refinement.
        sub = int(wp.ceil(duration / (f64(40.0) * dt_hint)))
        dt = duration / f64(sub * 40)
        mix = f64(0.0)
        if phase == 1:
            mix = f64(1.0) - wp.exp(wp.log(f64(1.0) - entr) * dt / duration)
        for block in range(40):
            for it in range(sub):
                if phase == 0:
                    next_p = p * wp.exp(-f64(9.80665) * rate * dt / (rd * t))
                    t *= wp.pow(next_p / p, rd / cp)
                    p = next_p
                else:
                    # Environment T is fixed relative to the unheated ascent endpoint.
                    env_t = end_temp + dw
                    e = env_rh * ice_pressure(env_t)
                    qe = eps * e / (p - e)
                    net_mix += mix * (qe - q - ice)
                    mixice += mix * ice
                    q += mix * (qe - q)
                    t += mix * (env_t - t)
                es = ice_pressure(t)
                s = p * q / (eps + q) / es
                maximum = wp.max(maximum, s)
                dens = es / (f64(461.5) * t)
                diffus = (
                    f64(2.11e-5)
                    * wp.pow(t / f64(273.15), f64(1.94))
                    * f64(101325.0)
                    / p
                )
                g = f64(1.0) / (
                    ice_density / (diffus * dens)
                    + ice_density
                    * ls
                    / (f64(0.0205) * t)
                    * (ls / (f64(461.5) * t) - f64(1.0))
                )
                ell = (
                    f64(4.0)
                    * g
                    * ice_density
                    / (
                        alpha
                        * wp.sqrt(
                            f64(8.0) * f64(461.5) * t / f64(3.141592653589793)
                        )
                        * dens
                    )
                )
                exchange = f64(0.0)
                ice = f64(0.0)
                for k in range(nb + 1):
                    weight = n[i, k] * (f64(1.0) - mix)
                    rad = r[i, k]
                    base = core
                    if k == nb:
                        base = f64(0.0)
                    active = rad > base
                    if k < nb:
                        active = active or s >= th[k]
                    if active and weight > f64(0.0):
                        u = rad + ell
                        sq = u * u + f64(2.0) * g * dt * (s - f64(1.0))
                        new = wp.max(base, wp.sqrt(wp.max(f64(0.0), sq)) - ell)
                        gain = (
                            massfactor
                            * weight
                            * (new - rad)
                            * (new * new + new * rad + rad * rad)
                        )
                        exchange += gain
                        evap += wp.max(f64(0.0), -gain)
                        depos += wp.max(f64(0.0), gain)
                        rad = new
                        if rad > base:
                            # Well-mixed layer exports at the terminal fall speed / depth.
                            pos = wp.min(
                                rad * f64(1e6), f64(vfall.shape[0] - 1)
                            )
                            j = wp.min(int(pos), vfall.shape[0] - 2)
                            speed = vfall[j] + (pos - f64(j)) * (
                                vfall[j + 1] - vfall[j]
                            )
                            loss = weight * (
                                f64(1.0)
                                - wp.exp(-fallout * speed * dt / f64(500.0))
                            )
                            limit = wp.max(limit, rad)
                            fall += (
                                massfactor
                                * loss
                                * (rad * rad * rad - base * base * base)
                            )
                            weight -= loss
                            ice += (
                                massfactor
                                * weight
                                * (rad * rad * rad - base * base * base)
                            )
                    r[i, k] = rad
                    n[i, k] = weight
                q -= exchange
                t += ls * exchange / cp
            if phase == 0 and block == 39 and match_mass > f64(0.0):
                # Equal total ice water, humidity, pressure (to integrator precision)
                # and temperature before dry mixing; preserve crystal counts.
                t = f64(228.0)
                es = ice_pressure(t)
                q = eps * es / (p - es)
                rho = p / (rd * t * (f64(1.0) + q / eps))
                target = match_mass * f64(1e-6) / rho
                if ice > f64(0.0):
                    scale = target / ice
                    for k in range(nb + 1):
                        base = core if k < nb else f64(0.0)
                        rad = r[i, k]
                        if rad > base:
                            r[i, k] = wp.pow(
                                base * base * base
                                + scale
                                * (rad * rad * rad - base * base * base),
                                f64(1.0) / f64(3.0),
                            )
                    ice = target
                initial = q + ice
                net_mix = f64(0.0)
                fall = f64(0.0)
                depos = f64(0.0)
                evap = f64(0.0)
                mixice = f64(0.0)
            idx = phase * 40 + block
            rho = p / (rd * t * (f64(1.0) + q / eps))
            count = f64(0.0)
            area = f64(0.0)
            vol = f64(0.0)
            for k in range(nb + 1):
                rad = r[i, k]
                base = core if k < nb else f64(0.0)
                if rad > base:
                    conc = n[i, k] * rho
                    count += conc
                    area += conc * rad * rad
                    vol += conc * rad * rad * rad
                    if block == 39:
                        rs[i, phase, k] = rad
                        ns[i, phase, k] = conc
            hist[i, idx, 0] = t
            hist[i, idx, 1] = p
            hist[i, idx, 2] = p * q / (eps + q) / ice_pressure(t)
            hist[i, idx, 3] = count / f64(1000.0)
            hist[i, idx, 4] = ice * rho * f64(1e6)
            hist[i, idx, 5] = area * f64(2.0 * 3.141592653589793 * 500.0)
            hist[i, idx, 6] = vol / wp.max(f64(1e-40), area) * f64(1e6)
            hist[i, idx, 7] = q + ice - initial - net_mix + fall
            hist[i, idx, 8] = fall
            hist[i, idx, 9] = evap
            hist[i, idx, 10] = depos
            hist[i, idx, 11] = mixice
            hist[i, idx, 12] = q
            hist[i, idx, 13] = rho
            hist[i, idx, 14] = maximum
            hist[i, idx, 15] = limit


def fall_speeds():
    # Schiller–Naumann drag, sphere, fixed 228 K and 300 hPa.
    radii = np.arange(501) * 1e-6
    mu = 1.716e-5 * (228 / 273.15) ** 1.5 * (273.15 + 111) / (228 + 111)
    air = 30000 / (RD * 228)
    stokes = 2 * (RHO - air) * G0 * radii**2 / (9 * mu)
    v = stokes.copy()
    for _ in range(60):
        v = stokes / (1 + 0.15 * (2 * radii * air * v / mu) ** 0.687)
    return v


H = [
    "T_K",
    "pressure_Pa",
    "Sice",
    "ice_L",
    "iwc_mg_m3",
    "tau_area",
    "reff_um",
    "budget_error_kg_kg",
    "fall_kg_kg",
    "sublimated_kg_kg",
    "deposited_kg_kg",
    "diluted_ice_kg_kg",
    "vapor_kg_kg",
    "air_kg_m3",
    "max_Sice",
    "max_radius_m",
]


def run(out, pilot=False):
    out.mkdir(parents=True, exist_ok=True)
    cases = (
        suite()
        if not pilot
        else [
            Case("reference"),
            Case("inherited", old_L=10),
            Case("fixed_mass", equal_iwc=2.0),
        ]
    )
    cats = ["dried", "compact"]
    dev = wp.get_device("cuda:0")
    assert dev.is_cuda
    data = load()
    dry = source_radii()
    times = []
    outputs = []
    specs = []
    all_hist = []
    for bins, dt in (
        [(32, 4.0)] if pilot else [(64, 2.0), (128, 1.0), (256, 0.5)]
    ):
        tick = time.monotonic()
        edges = np.linspace(1.0, END, bins + 1)
        params = []
        weights = []
        for c in cases:
            for name in cats:
                v = data[name]
                offset = c.humid_bias
                xx = v[:, 0] + abs(offset) * (
                    v[:, 1 if offset > 0 else 2] - v[:, 0]
                )
                tmp = v.copy()
                tmp[:, 0] = xx
                cdf = np.where(
                    edges < xx[0], 0.0, smooth(tmp, edges) * c.response_scale
                )
                weights.append(np.diff(cdf))
                params.append(
                    [
                        c.speed,
                        c.entrained,
                        c.env_rhi,
                        c.env_warming,
                        c.old_L,
                        c.old_radius_um * 1e-6,
                        c.settling,
                        c.alpha,
                        c.mineral_L,
                        c.equal_iwc,
                        c.edge_settling,
                    ]
                )
        dim = len(params)
        arr = lambda x: wp.array(np.array(x), dtype=f64, device=dev)
        zero = lambda shape: wp.zeros(shape, dtype=f64, device=dev)
        hist = zero((dim, 80, len(H)))
        rs = zero((dim, 2, bins + 1))
        ns = zero((dim, 2, bins + 1))
        wp.launch(
            evolve,
            dim,
            inputs=[
                arr(params),
                arr(weights),
                arr((edges[:-1] + edges[1:]) / 2),
                arr(fall_speeds()),
                dry,
                HEIGHT,
                TOP_T,
                Q0,
                dt,
                zero((dim, bins + 1)),
                zero((dim, bins + 1)),
                hist,
                rs,
                ns,
            ],
            device=dev,
        )
        wp.synchronize_device(dev)
        states = hist.numpy()
        sizes = rs.numpy()
        counts = ns.numpy()
        assert (
            np.isfinite(states).all()
            and np.max(abs(states[:, :, 7])) < 1e-11
            and np.min(states[:, :, 3:6]) >= 0
        )
        assert states[:, :, 15].max() < 500e-6
        times.append(time.monotonic() - tick)
        for j, c in enumerate(cases):
            for a, name in enumerate(cats):
                i = 2 * j + a
                for k, st in [(39, "peak"), (79, "mixed")]:
                    outputs.append(
                        dict(
                            **asdict(c),
                            coating=name,
                            stage=st,
                            bins=bins,
                            dt=dt,
                            **dict(zip(H, states[i, k])),
                        )
                    )
                    if (
                        bins == 256
                        and (
                            j < 9
                            or c.case in ["mass_57", "mass_59", "sweep_38"]
                        )
                    ) or pilot:
                        for rad, num in zip(
                            sizes[i, k // 40], counts[i, k // 40]
                        ):
                            if num > 0:
                                specs.append(
                                    dict(
                                        case=c.case,
                                        stage=st,
                                        coating=name,
                                        radius_um=rad * 1e6,
                                        number_L=num / 1000,
                                    )
                                )
                        if sizes[i, k // 40].sum() == 0:
                            specs.append(
                                dict(
                                    case=c.case,
                                    stage=st,
                                    coating=name,
                                    radius_um=dry * 1e6,
                                    number_L=0.0,
                                )
                            )
                if bins == 256 or pilot:
                    for k in range(80):
                        sec = HEIGHT / c.speed * min(
                            1, (k + 1) / 40
                        ) + MIX_TIME * max(0, (k + 1 - 40) / 40)
                        all_hist.append(
                            dict(
                                case=c.case,
                                coating=name,
                                seconds=sec,
                                mix_seconds=(k - 39) * MIX_TIME / 40
                                if k >= 39
                                else 0.0,
                                phase="ascent" if k < 40 else "edge",
                                **dict(zip(H, states[i, k])),
                            )
                        )
    pd.DataFrame(outputs).to_csv(out / "states.csv", index=False)
    pd.DataFrame(all_hist).to_csv(
        out / "history.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(specs).to_csv(out / "spectra.csv", index=False)
    info = dict(
        device=dev.name,
        warp=wp.__version__,
        cases=len(cases),
        trajectories=len(outputs) // 2,
        elapsed=times,
        height_m=HEIGHT,
        adiabatic_top_K=TOP_T,
        core_radius_m=dry,
        initial_kg_kg=Q0,
    )
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    run(a.out, a.pilot)
