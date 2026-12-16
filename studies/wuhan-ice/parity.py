"""Compare the same 1 m controls on the host and the CUDA device."""

import numpy as np
import polars as pl
import warp as wp
from study import atmos, fall, prepare

wp.init()
data = prepare()
a = pl.read_csv("controls1.0.csv")
cases = np.array(
    [
        [
            list(data).index(r["profile"]),
            data[r["profile"]].shape[1] - 1,
            r["r0"],
            r["down"],
            r["scale"],
            r["mode"],
            0.0,
            0.0,
        ]
        for r in a.iter_rows(named=True)
    ],
    dtype="f",
)
inputs = [atmos(data), np.load("velocity.npy").astype("f"), cases]
result = {}
for dev in ["cpu", "cuda:0"]:
    arrays = [wp.array(x, dtype=float, device=dev) for x in inputs]
    out = wp.zeros((len(cases), 20), dtype=float, device=dev)
    wp.launch(fall, len(cases), inputs=[*arrays, out, 1.0], device=dev)
    wp.synchronize_device(dev)
    result[dev] = out.numpy().copy()

c, g = result.values()
assert np.isfinite(c).all() and np.isfinite(g).all()
print("arrival disagreements", sum((c[:, 0] == 0) != (g[:, 0] == 0)))
print(
    "max dt on shared arrivals",
    np.max(np.abs(c[:, 2] - g[:, 2])[(c[:, 0] == 0) & (g[:, 0] == 0)]),
)
