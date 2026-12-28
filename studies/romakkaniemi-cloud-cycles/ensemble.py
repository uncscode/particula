"""Sobol designs and interventions before the fourth ascent."""

import numpy as np
from scipy.stats import qmc
import sim as s


def design(selected):
    """Return independent design points for the broad or screened sample."""
    count, seed = (1536, 77) if selected else (512, 19)
    for i, u in enumerate(qmc.Sobol(16, seed=seed).random_base2(11)[:count]):

        def linear(j, a, b):
            return a + (b - a) * u[j]

        def log(j, a, b):
            return a * (b / a) ** u[j]

        temp = linear(0, 277, 283) if selected else linear(0, 276, 284)
        w = log(1, 0.08, 0.7) if selected else log(1, 0.1, 2)
        depth = linear(3, 100, 300)
        air = 94000 / ((s.R if selected else 8.314) * temp)
        water = 0.002 * depth if selected else 2e-6 * depth * 1e3
        modes = [
            (
                log(9, 200, 1500) if selected else log(9, 300, 3000),
                linear(10, 15, 25),
                1.6,
            ),
            (
                log(11, 80, 300) if selected else log(11, 150, 900),
                linear(12, 45, 80 if selected else 75),
                linear(13, 1.4, 1.9),
            ),
        ]
        insol = linear(14, 0.2, 0.6)
        d, n = s.bins(modes, 48, 40.0, 300.0, 8)
        volume = np.pi / 6 * (d * 1e-9) ** 3
        rho = (94000 - 0.9 * s.es(temp)) / (s.R * temp) * s.MWA
        bound = (
            2
            * (
                volume
                / (s.VS + insol / (1 - insol) * 0.13214 / 2000)
                * n
                * 1e6
                / rho
            ).sum()
            * s.MWA
            * 1e9
        )
        gases = dict(
            nh3=max(0.0, log(5, 64, 523) * water / air - bound),
            so2=linear(6, 7.1, 12.0) / air,
            h2o2=log(7, 0.05, 1.5),
            o3=linear(8, 20, 50),
            T=temp,
            p=94000.0,
            insol=insol,
            aN=log(15, 0.05, 1.0),
        )
        yield (
            i,
            w,
            log(2, 0.05, 2.0),
            depth,
            modes,
            log(4, 46, 479) * water / air,
            gases,
        )


def calculate(task, ids):
    """Batch equal-size grids. Screen, follow full paths or save restart states."""
    selected = task in ("screen", "matched", "retain")
    core = 96 if task in ("matched", "retain", "fine", "shift") else 48
    cases = []
    times = []
    meta = []
    for i, w, last, depth, modes, acid, gases in design(selected):
        if ids is not None and i not in ids:
            continue
        d, n = s.bins(
            modes, core, 40.0, 300.0, core // 6, 0.5 if task == "shift" else 0.0
        )
        base = s.base(0.9, gases["T"], 94000.0)
        dt = float(np.clip(1 / w, 1, 8))
        for ratio in (
            [1.0, 0.5, 0.25, 0.15] if task == "matched" else [last / w]
        ):
            speeds = (w,) * 3 + (ratio * w if selected else last,)
            screen = task == "screen"
            if screen:
                speeds = (w,)
            elif task == "retain":
                speeds = speeds[:3]
            knots, t, b = s.path(
                speeds, depth, base, t0=600.0 if screen else 3600.0
            )
            for g in [acid] if screen else [0.0, acid]:
                cases.append(
                    s.case(
                        d,
                        n,
                        **gases,
                        hno3=g,
                        knots=knots,
                        coag=float(task not in ("screen", "off")),
                        dtc=float(np.clip(4 / w, 4, 20))
                        if screen
                        else dt / (2 if task == "step" else 1),
                        dtd=10.0 if task == "step" else 20.0,
                        every=max(6.0, 2 * dt),
                        rtol=1e-4 if task == "step" else 3e-4,
                    )
                )
                times.append(
                    sorted([1.0, *([3600.0] if not screen else []), *t, *b])
                )
            meta.append((i, w, ratio, depth, base, dt, acid, gases["aN"]))
    out = s.run(cases, times)
    for k, (i, w, ratio, depth, base, dt, acid, accommodation) in enumerate(
        meta
    ):
        if task == "screen":
            r = out[k]
            yield dict(
                id=i,
                N_obs=s.drops(r, 1) / r["vol"][1] / r["rho0"],
                pH=-np.log10(r["hplus"][1]),
                gain=r["made"][-1] / (r["S"][0] @ r["n"][0]),
            )
            continue
        a, b = out[2 * k : 2 * k + 2]
        if task == "retain":
            yield from restart(i, w, depth, base, dt, acid, accommodation, a, b)
            continue
        row = dict(id=i, ratio=ratio, w=w)
        if task == "matched":
            row["w2"] = ratio * w
        for h, r in enumerate((a, b)):
            if task == "matched":
                row[f"pH_{h}"] = -np.log10(r["hplus"][2])
            for cycle in range(1, 5):
                row[f"n{cycle}_{h}"] = s.drops(r, 2 * cycle)
            row[f"tot4_{h}"] = r["n"][8].sum() * r["rho0"] * 1e-6
            row[f"smax4_{h}"] = r["smax"][8]
            row[f"gain3_{h}"] = r["made"][7] / (r["S"][0] @ r["n"][0])
        yield row


def restart(i, w, depth, base, dt, acid, accommodation, a, b):
    """Hold sulfate and surviving numbers fixed within each history."""
    for ratio in (1.0, 0.25):
        speed = ratio * w
        knots, top, _ = s.path((speed,), depth, base)
        cases = []
        names = [
            "no acid",
            "acid throughout",
            "gas removed, nitrate kept",
            "gas and nitrate removed",
            "acid only in last cloud",
        ]
        for j, r in enumerate((a, b, b, b, a)):
            state = [r[key][7].copy() for key in ("n", "S", "V", "W", "N", "A")]
            gas = r["gN"][7] * s.MWA * 1e9
            if j in (2, 3):
                gas = 0.0
            if j == 3:
                state[5] = np.maximum(state[5] - state[4], 0)
                state[4].fill(0)
            if j == 4:
                gas = acid
            cases.append(
                s.case(
                    np.ones_like(state[0]),
                    state[0],
                    state=state,
                    hno3=gas,
                    nh3=r["gA"][7] * s.MWA * 1e9,
                    T=r["T"][7],
                    p=r["p"][7],
                    rh=r["rh"][7],
                    aN=accommodation,
                    knots=knots,
                    dtc=dt,
                )
            )
        for name, q in zip(
            names, s.run(cases, [1.0, base / speed, top[0]]), strict=True
        ):
            yield dict(id=i, ratio=ratio, treatment=name, drops=s.drops(q))
