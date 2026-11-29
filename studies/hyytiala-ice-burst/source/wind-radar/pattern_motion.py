# %% Bulk echo translation learned away from the camera and before the burst.
import argparse
from pathlib import Path

import numpy as np
from wind_test import FIELDS, HERE, TARGET, agreement, make_sampler, wind_at, write


def run(out):
    archive = np.load(HERE / "cband.npz")
    t = archive["time"]
    sample = make_sampler(archive)
    # At 2 km spacing the grid is comparable to one original azimuth bin.
    grid = np.arange(-30, 31, 2)
    xy = [(e, n) for e in grid for n in grid]
    cube = np.array(
        [[sample(i, 1000 * e, 1000 * n) for e, n in xy] for i in range(len(t))]
    ).reshape(len(t), len(grid), len(grid), 3)
    e, n = np.meshgrid(grid, grid, indexing="ij")
    a, b = np.where((np.hypot(e, n) >= 8) & (np.hypot(e, n) <= 14))
    lag = 2
    train = np.flatnonzero((t >= 880) & (t < 930))  # target scans 14:40–15:25
    test = np.flatnonzero(t >= 930)  # target scans 15:30–17:00
    motions = []
    curves = []
    checks = []
    for east in range(-8, 9):
        for north in range(-8, 9):
            pred = cube[(train - lag)[:, None], a - east, b - north, 0]
            obs = cube[train[:, None], a, b, 0]
            mae = np.nanmean(abs(pred - obs))
            motions.append(dict(dx_km=east * 2, dy_km=north * 2, training_mae=mae))
    best = min(motions, key=lambda r: r["training_mae"])
    pattern = np.array([best["dx_km"], best["dy_km"]]) * 1000 / 600
    arr = np.load(HERE.parent / "spectra" / "slow-echo-fields.npz")
    g = np.argmin(abs(arr["height_m"] - TARGET))
    minutes = arr["minute"] + 0.5
    for label, v in (
        ("trained_pattern", pattern),
        ("wind_409", wind_at(TARGET)),
        ("stationary", np.zeros(2)),
    ):
        f = []
        y = []
        power = []
        for i in test:
            delta = 60 * (t[i] - t[i - lag]) * v
            pre = sample(i - lag, *(-delta))
            obs = sample(i, 0, 0)
            sel = abs(minutes - t[i]) < 2.5
            h = np.mean(arr["excess_h"][sel, g]) if sel.sum() == 5 else np.nan
            power.append(h)
            f.append(pre)
            y.append(obs)
            curves.append(
                dict(
                    model=label,
                    utc_min=t[i],
                    east_m_s=v[0],
                    north_m_s=v[1],
                    site_Z=obs[0],
                    pred_Z=pre[0],
                    slow_power=h,
                )
            )
        f, y, power = np.array(f), np.array(y), np.array(power)
        for k, field in enumerate(FIELDS):
            count, mae, r = agreement(f[:, k], y[:, k])
            ok = np.isfinite(power) & np.isfinite(f[:, k])
            _, _, rp = agreement(f[ok, k], power[ok])
            _, _, drp = agreement(np.diff(f[ok, k]), np.diff(power[ok]))
            checks.append(
                dict(
                    model=label,
                    field=field,
                    east_m_s=v[0],
                    north_m_s=v[1],
                    scans=count,
                    mae=mae,
                    rank_corr=r,
                    ice_scans=sum(ok),
                    ice_power_rho=rp,
                    ice_change_rho=drp,
                )
            )
    write(out / "motion-search.csv", motions)
    write(out / "motion-scores.csv", checks)
    write(out / "motion-history.csv", curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE)
    run(p.parse_args().out)
