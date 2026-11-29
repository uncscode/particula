# %% Joint blockwise stress and conservative conditional missing-speed bounds.
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
from study import (
    HERE,
    altitude,
    camera,
    cases,
    cpu_one,
    events,
    json_dump,
    totals,
    write_rows,
)
from transport_gpu import paths


def unknown_bounds(dest):
    counts, vel, _ = camera()
    ev = events()
    c = cases(True)[-1]
    src, nh = cpu_one(c, ev)
    res = totals(c, ev, src, nh)
    rows = []
    nodes = np.arange(301) * 0.5
    for label, lo in [("early", 0), ("late", 60)]:
        extra = []
        for kind in ["sip", "hemisphere"]:
            # Conservative bound under a class-wide observed speed ceiling.
            # On each linear height segment h(s)/(a-s) has no interior
            # extremum. Include the limiting value as source time approaches arrival.
            n, v = counts[kind], vel[kind]
            cap = np.nanmax(np.where(n > 0, v, np.nan))
            i, j = np.where((n > 0) & ~np.isfinite(v))
            total = 0.0
            for minute in np.unique(i):
                a = minute + 0.5
                if a <= lo:
                    continue
                end = min(a, lo + 60)
                s = nodes[(nodes >= lo) & (nodes <= end) & (nodes < a)]
                vv = altitude("central_m", s) / (60 * (a - s))
                reachable_min = vv.min()
                reachable_max = np.inf if end == a else vv.max()
                if reachable_min <= cap:
                    total += n[minute, j[i == minute]].sum() * min(cap, reachable_max)
            extra.append(total / 60)
        ss = res[label + "_sip"]
        pp = res[label + "_pair"]
        rows.append(
            dict(
                hour=label,
                sip_flux=ss,
                pair_flux=pp,
                max_extra_sip=extra[0],
                max_extra_pair=extra[1] / 2,
                minimum_ratio=ss / (pp + extra[1] / 2),
                maximum_ratio=(ss + extra[0]) / pp,
            )
        )
    write_rows(dest / "missing-speed-envelope.csv", rows)


def joint(dest):
    start = perf_counter()
    wp.init()
    device = wp.get_device("cuda:0")
    ev = events()
    t, k, v, f, _ = ev
    nn = 301
    nodes = np.arange(nn) * 0.5
    base = cases(True)[-1]
    seed = 21871
    rng = np.random.default_rng(seed)
    cen = altitude("central_m", nodes)
    lo = altitude("low_m", nodes)
    hi = altitude("high_m", nodes)

    def d(x):
        return wp.array(
            np.ascontiguousarray(x, dtype="float64"), dtype=wp.float64, device=device
        )

    one = d(np.ones(32))
    zero = d(np.zeros(32))
    rows = []
    for block in [5, 10, 15]:
        anchor = np.arange(0, 150 + block, block)
        for batch in range(8):
            coefs = rng.uniform(-1, 1, (32, len(anchor)))
            tracks = []
            for coef in coefs:
                z = np.interp(nodes, anchor, coef)
                tracks.append(cen + np.where(z >= 0, z * (hi - cen), z * (cen - lo)))
            shape = (len(coefs), len(k))
            out = wp.empty(shape, dtype=wp.float64, device=device)
            hits = wp.empty(shape, dtype=wp.int32, device=device)
            wp.launch(
                paths,
                dim=shape,
                inputs=[
                    d(t),
                    d(k),
                    d(v),
                    d(nodes),
                    d(tracks),
                    one,
                    zero,
                    zero,
                    one,
                    nn,
                    out,
                    hits,
                ],
                device=device,
            )
            for j, (s, nh) in enumerate(zip(out.numpy(), hits.numpy())):
                s[s < -900] = np.nan
                r = totals(base, ev, s, nh)
                ef = ev.copy()
                gains = rng.uniform(-1, 1, (2, int(np.ceil(209 / block))))
                ef[3] *= 1 + gains[k.astype(int), (t // block).astype(int)] * np.where(
                    k == 0, 0.2, 0.05
                )
                both = totals(base, ef, s, nh)
                rows.append(
                    dict(
                        block_min=block,
                        seed=seed,
                        member=batch * 32 + j,
                        radar_only=r["late_over_early"],
                        radar_and_class=both["late_over_early"],
                    )
                )
    write_rows(dest / "joint-block-stress.csv", rows)
    json_dump(
        dest / "joint-block-run.json",
        dict(
            scenarios=len(rows),
            trajectory_cases=len(rows) * len(k),
            device=device.name,
            seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--dest", type=Path, default=HERE)
    dest = a.parse_args().dest
    unknown_bounds(dest)
    joint(dest)
