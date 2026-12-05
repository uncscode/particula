"""Frozen chamber calibration, independent cloud preparations, matched laws."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cloud-extension/monte-carlo"))
from ensemble import inputs
from exposure import simulate
from functools import cache


@cache
def optical_table():
    return np.loadtxt(
        ROOT.parent / "cloud-extension/monte-carlo/spectral/qext.csv",
        delimiter=",",
        skiprows=1,
    ).T


SCANS = {
    "central": [(0, 1), (0, 1)],
    "dried_high": [(-0.5, 1.15), (0.5, 0.85)],
    "dried_low": [(0.5, 0.85), (-0.5, 1.15)],
}


def evaluate(task):
    split, scan, seed, i, pool, pulse = task
    rows = [
        simulate(
            coating,
            "kinetic" if pool else "threshold",
            pool or 1.0,
            0.0,
            2.0,
            pulse=pulse,
            lookup=optical_table(),
            scan=calibration,
        )
        for coating, calibration in zip(["dried", "compact"], SCANS[scan])
    ]
    assert all(abs(a["matched_iwc"] - pulse[0]) < 1e-8 for a, b in rows)
    d, c = [b["transmission"] / 100 for a, b in rows]
    beam_ratio = 10.0 / (500.0 / np.cos(np.pi / 4))
    return dict(
        split=split,
        scan=scan,
        seed=seed,
        draw=i,
        pool=pool,
        valid=True,
        water=pulse[0],
        replace=pulse[1],
        rh=pulse[2],
        transmission_d=d,
        transmission_c=c,
        final_pp=100 * (d - c),
        ten_m_pp=100 * (d**beam_ratio - c**beam_ratio),
    )


if __name__ == "__main__":
    tasks = []
    for split, seed in [
        ("calibrate", 225031),
        ("evaluate", 668113),
        ("confirm", 923171),
        ("recalibrate", 371257),
        ("replication", 813019),
    ]:
        frame = inputs(
            np.random.default_rng(seed).random((128, 8)), "environment"
        )
        for i, row in frame.iterrows():
            for scan in SCANS:
                for pool in [0.0, 0.3]:
                    tasks.append(
                        (
                            split,
                            scan,
                            seed,
                            i,
                            pool,
                            (row.water, row["replace"], row.rh),
                        )
                    )
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(evaluate, tasks, chunksize=4))
    frame = pd.DataFrame(rows)
    assert frame.valid.all()
    frame.to_csv(
        ROOT / "campaign-bank.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(
        frame.groupby(["split", "scan", "pool"]).final_pp.agg(
            ["size", "mean", "std"]
        )
    )
