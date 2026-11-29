# %% Are there enough unclassified small particles to erase the residual?
import argparse
from pathlib import Path

import numpy as np
from extract import field
from study import HERE, camera, cases, cpu_one, events, write_rows


def extract_small(raw, dest):
    f, g = raw / "matchDat.nc", raw / "trackDat.nc"
    time = field(f, "time", "<i8", -1)
    np.testing.assert_array_equal(time, field(g, "time", "<i8", -1))
    target = np.load(HERE / "camera.npz")["time"]
    ix = np.searchsorted(time, target)
    np.testing.assert_array_equal(time[ix], target)
    D = field(g, "D_bins", "<f4", -1)
    small = D < 9 * 46e-6  # Author notebook literal.
    n = len(time)
    psd = field(f, "PSD", "<f4", (n, 5, 2, 300))[ix, 0, 0][:, small]
    v = field(g, "velocity_dist", "<f4", (n, 4, 2, 300, 4))[ix, 0, 0, :, 2][:, small]
    right = field(f, "D_bins_right", "<f4", (n, 300))[ix][:, small]
    left = field(f, "D_bins_left", "<f4", (n, 300))[ix][:, small]
    np.savez_compressed(
        dest / "small-input.npz",
        number=psd.astype(float) * (right.astype(float) - left),
        v=v,
        D=D[small],
    )


def analyze(dest, inp):
    small = np.load(inp / "small-input.npz")
    v = small["v"]
    n = small["number"]
    d = small["D"]
    i, j = np.where((n > 0) & np.isfinite(v) & (v > 0))
    ev = np.stack([i + 0.5, np.ones(len(i)), v[i, j], n[i, j] * v[i, j], d[j]])
    c = cases(True)[-1]
    s, _ = cpu_one(c, ev)
    obs = events()
    src, _ = cpu_one(c, obs)
    rows = []
    for name, u, z in [("arrival", obs[0], ev[0]), ("radar", src, s)]:
        for lo in [0, 60]:
            keep = (u >= lo) & (u < lo + 60)
            half = obs[3, keep & (obs[1] == 0)].sum() / 2
            clas = obs[3, keep & (obs[1] == 1)].sum()
            ss = (z >= lo) & (z < lo + 60)
            total = ev[3, ss].sum()
            rows.append(
                dict(
                    frame=name,
                    phase=2 + lo // 60,
                    classified_per_pair=clas / half,
                    small_per_pair=total / half,
                    small_m2_s=total / 60,
                    small_lt_0p25_m2_s=ev[3, ss & (ev[4] < 0.00025)].sum() / 60,
                )
            )
    write_rows(dest / "small-pool.csv", rows)
    counts, speeds, _ = camera()
    zz = slice(60, 150)
    f = {key: np.nansum(counts[key][zz] * speeds[key][zz]) / 90 for key in counts}
    u = np.nansum((n * v)[zz]) / 90
    parent = f["droplet"] - f["hemisphere"] / 2
    write_rows(
        dest / "upper-reference.csv",
        [
            dict(
                phase="III",
                small_signed=u,
                reconstructed_parent=parent,
                equation5=f["sip"] / parent,
                equation6=(f["sip"] + u) / parent,
                plot_notebook_upper=(f["sip"] + u + f["droplet"] + f["hemisphere"] / 2)
                / parent,
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path)
    p.add_argument("--dest", type=Path, default=HERE)
    p.add_argument("--inputs", type=Path, default=HERE)
    args = p.parse_args()
    if args.raw:
        extract_small(args.raw, args.dest)
    analyze(args.dest, args.dest if args.raw else args.inputs)
