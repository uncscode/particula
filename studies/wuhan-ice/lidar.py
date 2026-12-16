"""Raw signal feature extraction. Not absolute depolarization."""

import numpy as np
import polars as pl
from scipy.ndimage import uniform_filter1d
from sources import channels

rows = []
for name, first, t0, start, end in [
    ("20190601", 10, 25, 201, 263),
    ("20200528", 0, 8, 225, 252),
]:
    raw = channels(name)
    b = np.arange(160, 340)
    p = raw["1_PC"].astype(float)
    q = raw["2_PC"].astype(float)
    assert np.all(np.isfinite(p + q))
    clip = np.maximum(raw["clip1"], raw["clip2"])
    for t in range(t0 - 1, t0 + 16):
        i = t - first
        sel = (b >= start) & (b <= end)
        if t in [t0, t0 + 1, t0 + 6, t0 + 10, t0 + 14]:
            print(
                name,
                t,
                "bg",
                raw["bg1_PC"][i],
                raw["bg2_PC"][i],
                "clip",
                np.unique(clip[sel, i]),
                "range",
                q[sel, i].max(),
            )
        for width in [1, 3, 5]:
            x = uniform_filter1d(p[:, i] - raw["bg1_PC"][i], width)
            y = uniform_filter1d(q[:, i] - raw["bg2_PC"][i], width)
            ok = (
                sel
                & (x > 0.10)
                & (x < 6)
                & (y > 0.1)
                & (uniform_filter1d(clip[:, i].astype(float), width) == 0)
            )
            for channel, val in [
                ("ratio", y / np.maximum(x, 0.1)),
                ("second", y),
            ]:
                if not ok.any():
                    continue
                j = np.argmax(np.where(ok, val, -np.inf))
                rows.append(
                    dict(
                        date=name,
                        minute=t,
                        offset=t - t0,
                        width=width,
                        feature=channel,
                        gate=b[j],
                        score=val[j],
                        raw1=p[j, i],
                        raw2=q[j, i],
                        gates=int(ok.sum()),
                    )
                )
a = pl.DataFrame(rows)
key = ["date", "width", "feature"]
base = a.filter(pl.col("offset") == 0).select(
    *key, pl.col("gate").alias("base")
)
a = (
    a.join(base, on=key, how="left")
    .with_columns(((pl.col("base") - pl.col("gate")) * 30).alias("descent_m"))
    .sort(*key, "offset")
)
a.write_csv("lidar.csv")
for d in ["20190601", "20200528"]:
    for f in ["ratio", "second"]:
        for w in [1, 3, 5]:
            x = a.filter(
                (pl.col("feature") == f)
                & (pl.col("date") == d)
                & (pl.col("width") == w)
            )
            print(d, f, w, dict(x.select("offset", "descent_m").rows()))
