# %% A second freezing law under the same randomized environmental pulse.
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ensemble import inputs, SEEDS, CONFIRM_SEEDS, ROOT
from exposure import simulate


def worker(task):
    seed, draw, pool, dt, case, shifts = task
    lut = np.loadtxt(ROOT / "spectral/qext.csv", delimiter=",", skiprows=1).T
    model = "threshold" if pool == 0 else "kinetic"
    from cloud_parcel import load, smooth

    if model == "kinetic" and any(
        smooth(data, data[-1, 0]) * scale >= pool
        for data, (_, scale) in zip(
            [load()["dried"], load()["compact"]], shifts
        )
    ):
        return dict(
            seed=seed,
            draw=draw,
            pool=pool,
            dt=dt,
            water=case[0],
            replace=case[1],
            rh=case[2],
            valid=False,
            initial_pp=np.nan,
            final_pp=np.nan,
        )
    rows = [
        simulate(
            name, model, pool or 1, 0.0, dt, pulse=case, lookup=lut, scan=shift
        )
        for name, shift in zip(["dried", "compact"], shifts)
    ]
    assert all(abs(r[0]["matched_iwc"] - case[0]) < 1e-8 for r in rows)
    return dict(
        seed=seed,
        draw=draw,
        pool=pool,
        dt=dt,
        water=case[0],
        replace=case[1],
        rh=case[2],
        valid=True,
        initial_pp=rows[0][0]["transmission"] - rows[1][0]["transmission"],
        final_pp=rows[0][1]["transmission"] - rows[1][1]["transmission"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--joint", action="store_true")
    p.add_argument("--dt", type=float, default=2.0)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    tasks = []
    for seed in CONFIRM_SEEDS if args.confirm else SEEDS:
        frame = inputs(
            np.random.default_rng(seed).random((args.n, 8)),
            "joint" if args.joint else "environment",
        )
        for i, row in frame.iterrows():
            for pool in [0.0, 0.12, 0.3, 1.0]:
                tasks.append(
                    (
                        seed,
                        i,
                        pool,
                        args.dt,
                        (row.water, row["replace"], row.rh),
                        [(row.h_d, row.scale_d), (row.h_c, row.scale_c)],
                    )
                )
    with ProcessPoolExecutor(args.workers) as ex:
        result = list(ex.map(worker, tasks, chunksize=4))
    pd.DataFrame(result).to_csv(args.out, index=False)
