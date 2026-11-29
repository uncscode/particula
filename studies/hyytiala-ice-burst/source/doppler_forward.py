# %% Forward propagation across observed Doppler cells using camera speed outside them.
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
from forward import HOLD, sample_speeds, score
from study import HERE, altitude, cases, cpu_one, events, json_dump, write_rows


@wp.kernel
def descend(
    tau: wp.array(dtype=wp.float64),
    height: wp.array(dtype=wp.float64),
    v: wp.array(dtype=wp.float64),
    slow: wp.array2d(dtype=wp.float64),
    weight: wp.array(dtype=wp.float64),
    z0: wp.float64,
    dz: wp.float64,
    step: wp.float64,
    nmax: int,
    out: wp.array3d(dtype=wp.float64),
):
    i, j, k = wp.tid()
    t = tau[j]
    z = height[j]
    landed = wp.float64(-999.0)
    for m in range(nmax):
        if t >= wp.float64(209.0):
            break
        minute = int(wp.floor(t + step / wp.float64(120.0) + wp.float64(30.0)))
        zmid = z - v[k] * step / wp.float64(2.0)
        gate = int(wp.floor((zmid - z0) / dz + wp.float64(0.5)))
        speed = v[k]
        if minute >= 0 and minute < 180 and gate >= 0 and gate < 36:
            vv = slow[minute, gate]
            if vv > wp.float64(-90.0):
                speed += weight[i] * (vv - speed)
        if z - speed * step <= wp.float64(0.0) and speed > wp.float64(0.0):
            landed = t + z / speed / wp.float64(60.0)
            break
        z -= speed * step
        t += step / wp.float64(60.0)
    out[i, j, k] = landed


def main(dest):
    wp.init()
    device = wp.get_device("cuda:0")
    assert device.is_cuda
    start = perf_counter()
    ev = events()
    src, _ = cpu_one(cases(True)[-1], ev)
    t, k, v, f, diam = ev
    obs = np.bincount(t[k == 1].astype(int), weights=f[k == 1], minlength=209)
    d = np.load(HERE / "spectra" / "slow-echo-fields.npz")
    z = d["height_m"]
    field = np.where(d["detected"] & d["available"], d["centroid"], -999.0)

    def arr(x):
        return wp.array(
            np.ascontiguousarray(x, dtype="float64"), dtype=wp.float64, device=device
        )

    scores = []
    pred = []
    control = []
    npaths = 0
    for step, spacing, nquant in [(10.0, 1.0, 64), (5.0, 0.5, 128), (2.5, 0.25, 256)]:
        q = sample_speeds(ev, HOLD, nquant, False)[0]
        tau = np.arange(spacing / 2, 150.0, spacing)
        height = altitude("central_m", tau)
        weights = [0.0, 0.5, 1.0]
        shape = (len(weights), len(tau), len(q))
        out = wp.empty(shape, dtype=wp.float64, device=device)
        wp.launch(
            descend,
            dim=shape,
            device=device,
            inputs=[
                arr(tau),
                arr(height),
                arr(q),
                arr(field),
                arr(weights),
                z[0],
                np.diff(z).mean(),
                step,
                int(np.ceil(209 * 60 / step)) + 4,
                out,
            ],
        )
        arrival = out.numpy()
        npaths += arrival.size
        ref = tau[:, None] + height[:, None] / (60 * q)
        inside = ref < 208.0
        np.testing.assert_allclose(arrival[0][inside], ref[inside], rtol=0, atol=1e-9)
        for iw, w in enumerate(weights):
            basis = np.zeros((209, 4))
            under = 0.0
            expected = 0.0
            for phase in [0, 1]:
                for large in [0, 1]:
                    selected = (
                        (k == 0)
                        & np.isfinite(src)
                        & ((src >= 60) == phase)
                        & ((diam >= 0.0005) == large)
                    )
                    supply = np.bincount(
                        (src[selected] / spacing).astype(int),
                        weights=f[selected] / 2,
                        minlength=len(tau),
                    )
                    a = arrival[iw]
                    budget = np.broadcast_to(supply[:, None] / len(q), a.shape)
                    use = (a >= 0) & (a < 209)
                    basis[:, 2 * phase + large] = np.bincount(
                        a[use].astype(int), weights=budget[use], minlength=209
                    )
                    under += budget[~use].sum()
                    expected += supply.sum()
            np.testing.assert_allclose(basis.sum() + under, expected, rtol=5e-13)
            name = f"radar_weight_{w}_step_{step}"
            s, p = score(basis, obs, HOLD, name)
            scores += s
            pred += p
            control.append(
                dict(
                    case=name,
                    dt_s=step,
                    source_bin_min=spacing,
                    speed_quantiles=nquant,
                    weight=w,
                    out_of_record=under / expected,
                )
            )
    write_rows(dest / "doppler-forward-scores.csv", scores)
    write_rows(dest / "doppler-forward-blocks.csv", pred)
    write_rows(dest / "doppler-forward-checks.csv", control)
    json_dump(
        dest / "doppler-forward-run.json",
        dict(
            configurations=len(control),
            trajectory_cases=npaths,
            seconds=perf_counter() - start,
            device=device.name,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=HERE)
    main(p.parse_args().dest)
