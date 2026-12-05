"""Independent NumPy parcel integration testing fixed thresholds and time-dependent freezing."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

from cloud_parcel import (
    CP,
    EPS,
    G0,
    HEIGHT,
    LS,
    MIX_TIME,
    P0,
    Q0,
    RD,
    RHO,
    T0,
    TOP_T,
    WATER_FACTOR,
    END,
    esi,
    fall_speeds,
    load,
    smooth,
    source_radii,
)


def simulate(
    name,
    model,
    pool,
    seed,
    dt_hint,
    bins=256,
    *,
    pulse=None,
    lookup=None,
    scan=None,
):
    data = load()[name]
    if scan is not None:
        humidity_bias, scale = scan
        data = data.copy()
        data[:, 0] += abs(humidity_bias) * (
            data[:, 1 if humidity_bias > 0 else 2] - data[:, 0]
        )
        data[:, 3] *= scale
    threshold_edges = np.linspace(1, END, bins + 1)
    # Fixed-threshold cohorts and the independent kinetic lookup use the same scan.
    sw = lambda x: np.where(x >= data[0, 0], smooth(data, x), 0.0)
    knots = np.linspace(1, END, 8193)
    response = sw(knots)
    base = source_radii()
    dry_density = lambda p, t, q: p / (RD * t * (1 + q / EPS))
    t, p, q = T0, P0, Q0
    rho = dry_density(p, t, q)
    remaining = pool * 100000 / rho
    dtlist = [(HEIGHT / 0.2, 0), (MIX_TIME, 1)]
    maxsteps = sum(
        int(np.ceil(interval / (40 * dt_hint))) * 40 for interval, _ in dtlist
    )
    size = bins + 1 if model == "threshold" else maxsteps + 1
    dry = np.full(size, base)
    dry[0] = 0.0
    r = dry.copy()
    r[0] = 20e-6
    n = np.zeros(size)
    n[0] = seed * 1000 / rho
    if model == "threshold":
        n[1:] = np.diff(sw(threshold_edges)) * 1e5 / rho
        th = (threshold_edges[:-1] + threshold_edges[1:]) / 2
    vfall = fall_speeds()
    time_idx = 0
    outputs = []
    for duration, edge in dtlist:
        steps = 40 * int(np.ceil(duration / (40 * dt_hint)))
        dt = duration / steps
        if edge and pulse is not None:
            target, replace, environment_rh = pulse
            t = 228.0
            q = EPS * esi(t) / (p - esi(t))
            rho = dry_density(p, t, q)
            wet = (r > dry) & (n > 0)
            excess = r[wet] ** 3 - dry[wet] ** 3
            current = WATER_FACTOR * np.sum(n[wet] * excess) * rho * 1e6
            r[wet] = np.cbrt(dry[wet] ** 3 + excess * target / current)
            if lookup is not None:
                nm = n[wet] * rho
                tau = (
                    np.pi
                    * 500
                    * np.sum(
                        nm * r[wet] ** 2 * np.interp(r[wet] * 1e6, *lookup)
                    )
                )
                outputs[-1]["transmission"] = 100 * np.exp(
                    -tau / np.cos(np.pi / 4)
                )
                outputs[-1]["matched_number_L"] = nm.sum() / 1000
                outputs[-1]["matched_reff_um"] = (
                    1e6 * np.sum(nm * r[wet] ** 3) / np.sum(nm * r[wet] ** 2)
                )
                outputs[-1]["matched_iwc"] = (
                    WATER_FACTOR
                    * 1e6
                    * np.sum(nm * (r[wet] ** 3 - dry[wet] ** 3))
                )
        else:
            replace, environment_rh = 0.5, 0.65
        mix = 1 - (1 - replace) ** (dt / duration) if edge else 0.0
        for _ in range(steps):
            time_idx += 1
            if edge:
                e = environment_rh * esi(TOP_T)
                q += mix * (EPS * e / (p - e) - q)
                t += mix * (TOP_T - t)
                n *= 1 - mix
                remaining *= 1 - mix
            else:
                next_p = p * np.exp(-G0 * 0.2 * dt / (RD * t))
                t *= (next_p / p) ** (RD / CP)
                p = next_p
            es = esi(t)
            s = p * q / (EPS + q) / es
            dens = es / (461.5 * t)
            diff = 2.11e-5 * (t / 273.15) ** 1.94 * 101325 / p
            g = 1 / (
                RHO / (diff * dens)
                + RHO * LS / (0.0205 * t) * (LS / (461.5 * t) - 1)
            )
            ell = 4 * g * RHO / (np.sqrt(8 * 461.5 * t / np.pi) * dens)
            active = r > dry
            if model == "threshold":
                active[1:] |= s >= th
            elif s >= data[0, 0]:
                f = np.interp(s, knots, response)
                new = -remaining * np.expm1(dt / 10 * np.log1p(-f / pool))
                n[time_idx] = new
                remaining -= new
                active[time_idx] = new > 0
            use = active & (n > 0)
            rv = r[use]
            core = dry[use]
            w = n[use]
            rn = np.maximum(
                core,
                np.sqrt(np.maximum(0, (rv + ell) ** 2 + 2 * g * dt * (s - 1)))
                - ell,
            )
            exchange = WATER_FACTOR * np.sum(
                w * (rn - rv) * (rn * rn + rv * rn + rv * rv)
            )
            q -= exchange
            t += LS / CP * exchange
            n[use] = w * np.exp(
                -np.interp(rn * 1e6, np.arange(len(vfall)), vfall) * dt / 500
            )
            r[use] = rn
        rho = dry_density(p, t, q)
        ice = (r > dry) & (n > 0)
        count = n[ice] * rho
        outputs.append(
            dict(
                model=model,
                coating=name,
                dt=dt_hint,
                pool=pool,
                old_L=seed,
                stage="mixed" if edge else "peak",
                ice_L=count.sum() / 1000,
                tau_area=1000 * np.pi * np.sum(count * r[ice] ** 2),
                iwc_mg_m3=WATER_FACTOR
                * 1e6
                * np.sum(count * (r[ice] ** 3 - dry[ice] ** 3)),
            )
        )
        if edge and lookup is not None:
            assert not np.any(r[ice] * 1e6 > lookup[0][-1])
            outputs[-1]["final_iwc"] = outputs[-1]["iwc_mg_m3"]
            tau = (
                np.pi
                * 500
                * np.sum(count * r[ice] ** 2 * np.interp(r[ice] * 1e6, *lookup))
            )
            outputs[-1]["transmission"] = 100 * np.exp(-tau / np.cos(np.pi / 4))
    return outputs


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    rows = []
    for name in ["dried", "compact"]:
        for seed in [0.0, 10.0]:
            rows.extend(simulate(name, "threshold", 1.0, seed, 0.5))
            for dt in [2.0, 1.0]:
                for pool in [0.12, 0.3, 1.0]:
                    rows.extend(simulate(name, "kinetic", pool, seed, dt))
    pd.DataFrame(rows).to_csv(a.out / "exposure.csv", index=False)
