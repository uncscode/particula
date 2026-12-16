"""Resolution and registration stress tests."""

import numpy as np
import polars as pl
from layered import split
from profiles import ei, profiles, sonde
from timing import match, trial

a = profiles()["June_IGRA"]
z = np.arange(7800, 6299, -1)
p = np.arange(350, 501, 50) * 100.0
alt = np.arange(5500, 8701)
ps = sonde(alt, 0)
zp = np.interp(np.log(p), np.log(ps[0, ::-1]), alt[::-1])
t = np.interp(zp, alt, ps[1])
e = np.interp(zp, alt, ps[2]) * ei(t)
q = 0.622 * e / (p - 0.378 * e)


def up(v):
    """Interpolate the coarsened profile back onto the one-metre height grid."""
    return np.interp(z, zp[::-1], v[::-1])


b = a.copy()
b[0] = np.exp(up(np.log(p)))
b[1] = up(t)
b[2] = up(q) * b[0] / (0.622 + 0.378 * up(q)) / ei(b[1])
rows = []
for label, env in [
    ("base", a),
    ("plus80", sonde(z + 80, 0)),
    ("minus80", sonde(z - 80, 0)),
    ("coarse", b),
    ("ERA", profiles()["June_30.5_114.5"]),
]:
    for d in [0.0, 0.25]:
        for m in [0, 1]:
            s = match(env, d, m, "y60")
            ref = trial(env, d, m, s, 2400, step=2)
            v = match(env, d, m, 840)
            ans = trial(env, d, m, v, step=2)
            assert abs(ans["end_s"] - 840) < 0.3
            rows.append(
                dict(
                    label=label,
                    d=d,
                    mode=m,
                    min_RHi=env[2].min(),
                    mean_RHi=env[2].mean(),
                    inferred=ref["r0"],
                    arrival=ref["arrived"],
                    elapsed=ref["end_s"],
                    distance=ref["distance"],
                    target_r=ans["r0"],
                    drop=ans["y60"],
                )
            )
            if m == 0:
                print(rows[-1], flush=True)
pl.DataFrame(rows).write_csv("vertical.csv")
# Ratio at the predicted height versus ±4 gates. Compare all three smoothing widths.
env, _ = split()
field = pl.read_csv("signal.csv")
rows = []
for case in (
    pl.read_csv("challenge_check.csv")
    .filter(pl.col("bound") == 0.5)
    .sort("mass")
    .iter_rows(named=True)
):
    a = env[case["profile"]].copy()
    blend = np.clip((np.arange(1501) - case["depth"] + 50) / 100, 0, 1)
    a[3] = a[3] * (1 - blend) + (case["final"] - case["down"]) * blend
    # Recover the same calibrated speed by case key.
    matchrow = pl.read_csv("late_matches.csv").filter(
        (pl.col("profile") == case["profile"])
        & (pl.col("down") == case["down"])
        & (pl.col("depth") == case["depth"])
        & (pl.col("mode") == case["mode"])
        & (pl.col("final") == case["final"])
    )
    assert matchrow.height == 1
    r, sol = trial(
        a,
        case["down"],
        case["mode"],
        matchrow["speed"].item(),
        step=1,
        trace=True,
    )
    for minute in range(14):
        y, sq, _ = sol.sol(60 * minute)
        for width in [1, 3, 5]:
            sig = field.filter(
                (pl.col("minute") == 25 + minute) & (pl.col("width") == width)
            )
            ratio = dict(sig.select("gate", "ratio").rows())
            for offset in [-4, 0, 4]:
                gate = round(257 - y / 30) + offset
                rows.append(
                    dict(
                        mass=case["mass"],
                        minute=minute,
                        descent=y,
                        mass_ug=4 * np.pi / 3 * 917 * sq**1.5 * 1e-9,
                        width=width,
                        offset=offset,
                        gate=gate,
                        relative=ratio[gate] / max(ratio.values())
                        if gate in ratio
                        else None,
                    )
                )
out = pl.DataFrame(rows)
out.write_csv("track.csv")
print(
    out.filter((pl.col("minute") >= 2) & (pl.col("width") == 1))
    .group_by("mass", "offset")
    .agg(
        pl.col("relative").count(), pl.col("relative").median().alias("median")
    )
    .sort("mass", "offset")
)
