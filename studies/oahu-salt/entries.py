"""Replay the two subcloud ensembles on CUDA device 0."""

import time
from pathlib import Path

import numpy as np
import polars as pl
from reference import citations, weights
from scipy.signal import lfilter
from solver import cases, run


def force(start, count, tau, end, seed=782311):
    # Each history index owns one independent stream, coupled across cases.
    """Draw reproducible one-second winds shared by the growth choices."""
    a = np.exp(-1.0 / tau)
    raw = np.array(
        [
            np.random.default_rng([seed, i]).standard_normal((int(end), 2))
            for i in range(start, start + count)
        ]
    )
    raw[:, 1:] *= np.sqrt(1 - a * a)
    return np.ascontiguousarray(
        lfilter([1.0], [1.0, -a], raw, axis=1), dtype=np.float32
    )


dest = Path("results")
spectrum = weights().filter(pl.col("z") >= 80)
np.testing.assert_(spectrum["slide"].n_unique() == 12)
# Accumulate integer thousandths so parallel reductions cannot change
# the last bit of a bin concentration. Each of the 12 slides has equal weight.
scaled = spectrum["n"].to_numpy() * 1000
np.testing.assert_allclose(scaled, np.rint(scaled), atol=1e-8, rtol=0)
bins = (
    spectrum.with_columns(pl.Series("n", np.rint(scaled).astype(np.int64)))
    .group_by("dry")
    .agg(pl.sum("n"))
    .sort("dry")
)
sizes = np.union1d(bins.filter(pl.col("n") > 0)["dry"].to_numpy(), [12.2])
n = np.interp(sizes, bins["dry"], bins["n"]) / 12000
start = time.monotonic()
with citations.collect(
    label="Oahu cloud entry, replay with the original Particula atmosphere"
) as c:
    for wind in (40, 22):
        cfg = dict(
            step=0.5,
            tau=60.0,
            sigma=0.3,
            w=wind / 100,
            sw=0.0,
            w0=wind / 100,
            end=3600 if wind == 40 else 7200,
            seed=782311,
            mode=2,
            delay=1021.0,
            phase=1.0,
            top=1050.0,
        )
        lev = [0, 850, 1021]
        rr = []
        for i in range(8192 // 256):
            f = force(50000 + 256 * i, 256, cfg["tau"], cfg["end"], cfg["seed"])
            out = []
            for h in lev:
                p = dict(cfg, kin=int(h == 0), delay=h or 1021)
                p.pop("seed")
                p["amp"] = p.pop("sigma")
                p["w1"] = p.pop("w")
                df, _ = run(cases(seed=np.arange(256), d=sizes, **p), forcing=f)
                r = df["r"].to_numpy().reshape(-1, len(n))
                passed = df["passed"].to_numpy().reshape(r.shape).astype(bool)
                out.append(r * passed)
            rr.append(np.array(out))
            print(
                wind,
                i,
                "completed all three heights",
                round(time.monotonic() - start, 2),
                flush=True,
            )
        radii = np.concatenate(rr, axis=1)
        np.savez_compressed(
            dest / f"entry{wind}.npz", r=radii, d=sizes, n=n, levels=lev
        )
        for h, r in zip(lev, radii, strict=True):
            print(
                wind, h, [(r >= k).mean(0) @ n for k in (1, 40, 50)], flush=True
            )
c.cite().save(str(dest / "entry-methods.json"))
