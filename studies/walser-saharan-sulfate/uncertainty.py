# %%
"""Perturb flight inputs and sulfate purity, then condition on both days."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from study import MODES, ERROR, CLASS, curvature, thresholds
from constraints import pop, LOW, HIGH
from optical import scatter, efficiency, activation, HORIZ_LOW, HORIZ_HIGH
from bounds import interval

JULY11_LOW = np.array([0.203, 0.087, 0.058, -0.166, -0.126, -0.082])
JULY11_HIGH = np.array([0.698, 0.379, 0.268, 0.193, 0.091, 0.148])
JULY11_DLOW = np.array([290, 352, 419, 468, 530, 610])
JULY11_DHIGH = np.array([331, 393, 469, 540, 614, 702])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=1536)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    grid = np.geomspace(3, 3200, 1201)
    effs = []
    for idx in [1.5 + 0j, 1.55 + 0.0025j, 1.6 + 0.005j]:
        for xs in scatter(grid, idx, 48):
            for scale in [0.87, 1.0, 1.13]:
                effs.append(efficiency(xs, scale=scale))
    rng = np.random.default_rng(202612091)
    rows = []
    points = 0
    for k in range(args.n):
        m = MODES["10July"] + rng.uniform(-1, 1, (3, 3)) * ERROR
        cl = np.array([rng.dirichlet(x * nn + 0.5) for x, nn in zip(CLASS, [55, 172])])
        vclass = [
            rng.uniform(0, 0.10),
            rng.uniform(0.10, 0.70),
            rng.uniform(0.70, 1.0),
            1.0,
        ]
        sh = (rng.uniform(-4, 4), rng.uniform(0, 40))
        size = rng.uniform(0.9, 1.1)
        coarse = rng.uniform(0.02, 0.08)
        rr = rng.uniform(0.01, 0.05)
        ks = rng.uniform(0.53, 0.67)
        other = rng.uniform(0.02, 0.20)
        purity = rng.uniform(0.80, 1.0)
        temp = rng.uniform(309, 315)
        ss = rng.uniform(0.0019, 0.0021)
        a = curvature(temp)

        # Use every optical convention for each composition, with the SAME
        # convention on both days. Spare the activation work on clear failures.
        def model(flight, modes=None):
            return pop(
                flight, 220, sh, vclass, coarse, modes=modes, classes=cl, scale=size
            )

        next_pop = model("next")
        day2 = model("11July")

        def optics_test(population, lo, hi, dl, dh):
            d, n, v, _ = population

            # Compute projection once for all 18 transfer functions.
            def project(x, num):
                ix = np.searchsorted(grid, x).clip(1, len(grid) - 1) - 1
                w = np.clip((x - grid[ix]) / (grid[ix + 1] - grid[ix]), 0, 1)
                return np.bincount(
                    ix, num * (1 - w), minlength=len(grid)
                ) + np.bincount(ix + 1, num * w, minlength=len(grid))

            arrays = np.asarray(effs)
            den = project(d, n) @ arrays
            dm = project(d, n * d) @ arrays / den
            rem = d * np.cbrt(1 - v)
            b = rem > 0
            net = 1 - (project(rem[b], n[b]) @ arrays) / den
            return np.all(
                (net >= lo - 0.0025)
                & (net <= hi + 0.0025)
                & (dm >= dl - 1.0)
                & (dm <= dh + 1.0),
                axis=1,
            )

        accepted = optics_test(
            next_pop, LOW, HIGH, HORIZ_LOW, HORIZ_HIGH
        ) & optics_test(day2, JULY11_LOW, JULY11_HIGH, JULY11_DLOW, JULY11_DHIGH)
        row = dict(
            draw=k,
            optical_choices=int(accepted.sum()),
            purity=purity,
            refractory_kappa=rr,
            other_kappa=other,
            salt_kappa=ks,
            scale=size,
            inner=sh[0],
            outer=sh[1],
            temp=temp,
            ss=ss,
        )
        if np.any(accepted):
            for flight, population in [
                ("next", next_pop),
                ("11July", day2),
                ("10July", model("10July", m)),
            ]:
                d, n, v, stage = population
                # Mixed non-sulfate volatile material can supply hygroscopicity,
                # survives the fossil subtraction, and evaporates in the heater.
                salt = v * purity * d**3
                core = (1 - v * purity) * d**3
                req = np.zeros_like(d)
                for vi in np.unique(v):
                    b = v == vi
                    fixed_k = (rr * (1 - vi) + other * vi * (1 - purity)) / (
                        1 - vi * purity
                    )
                    req[b] = thresholds(core[b], fixed_k, ks, a, ss, "cuda:0")
                points += len(d)
                active = activation(core, salt, req)
                row[flight] = n @ active
            b = (d >= 75) & (d < 100)

            def local(f):
                return interval(n[b], salt[b], req[b], core[b], f, 0.0)

            cap = local(0.62)[3]
            f12 = (
                brentq(lambda f: local(f)[0] - 12.3, cap, 1.0)
                if local(1.0)[0] > 12.3
                else np.nan
            )
            row.update(
                cap=cap,
                f12=f12,
                loss_near_at62=local(0.62)[0],
                salt_share=(n[b] @ salt[b]) / (n @ salt),
            )
            for fossil in [0.49, 0.62, 0.75]:
                for name, groups in [("bulk", np.zeros_like(stage)), ("stage", stage)]:
                    row[name + str(fossil)] = sum(
                        interval(
                            n[groups == g],
                            salt[groups == g],
                            req[groups == g],
                            core[groups == g],
                            fossil,
                            0.0,
                        )[0]
                        for g in np.unique(groups)
                    )
                row["uniform" + str(fossil)] = n @ (
                    active - activation(core, salt * (1 - fossil), req)
                )
                for beta in [2.0, -2.0]:
                    logd = np.log(d / 100.0)
                    off = brentq(
                        lambda off: (n * salt) @ expit(off + beta * logd) / (n @ salt)
                        - fossil,
                        -60,
                        60,
                    )
                    row["smooth" + str(beta) + "_" + str(fossil)] = n @ (
                        active
                        - activation(core, salt * (1 - expit(off + beta * logd)), req)
                    )
        rows.append(row)
    df = pd.DataFrame(rows)
    valid = (
        (abs(df["10July"] - 160.1) <= 12.3)
        & (abs(df["next"] - 149.9) <= 11.3)
        & (abs(df["11July"] - 171) <= 11.5)
    )
    df["all_counts"] = valid
    df.to_csv(args.out / "uncertainty.csv", index=False, float_format="%.10g")
    print(
        df[valid][
            [
                "cap",
                "f12",
                "salt_share",
                "stage0.62",
                "uniform0.62",
                "smooth2.0_0.62",
                "smooth-2.0_0.62",
            ]
        ]
        .agg(["min", "max"])
        .to_string()
    )
    (args.out / "run.json").write_text(
        json.dumps(
            dict(
                draws=args.n,
                all_counts=int(valid.sum()),
                pass_optics=int((df.optical_choices > 0).sum()),
                cuda_threshold_points=points,
                wall_s=time.monotonic() - start,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
