"""Test area recovery against starts, weights and blank spectra."""

import numpy as np
import polars as pl
from profiles import evaluate, fit, sources
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline


def refit(data, out):
    """Warm-start both weightings from each of ten competing solutions."""
    _, _, _, e, y = next(sources(data))
    fitted = pl.read_csv(
        out / "parameters.csv", schema_overrides={"profile": pl.String}
    )
    starts = []
    for _, g in fitted.group_by("uniform", "profile", maintain_order=True):
        z = g.select("height", "centre", "width").to_numpy().T.flatten()
        starts.append(np.r_[z, g["decay"][0]])
    rows = []
    curves = []
    params = []
    pooled = []
    for uniform, wide in [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ]:
        grid = np.linspace(278, 320, 421) if uniform else e
        curve = CubicSpline(e, y)(grid) if uniform else y
        scenarios = (
            ["expanded"]
            if wide
            else ["base", "centres", "0.005", "0.010", "0.015"]
        )
        for condition in scenarios:
            for ratio in [0.2, 0.8, None]:
                initial = pooled if wide else starts
                results = [
                    fit(grid, curve, ratio, 0, a, "base" if wide else condition)
                    for a in initial
                ]
                i = min(range(len(results)), key=lambda j: results[j].cost)
                best = results[i]
                z = best.x.copy()
                m = evaluate(e, z, ratio)[0]
                name = "free" if ratio is None else str(ratio)
                if ratio is not None:
                    z[12] = ratio * z[0] * z[26] / z[38]
                if not wide:
                    pooled.append(z.copy())
                r = z[12] * z[38] / (z[0] * z[26])
                rows.append(
                    dict(
                        uniform=uniform,
                        condition=condition,
                        profile=name,
                        ratio=r,
                        best=i,
                        success=best.success,
                        n_ok=sum(q.success for q in results),
                        rms=np.sqrt(np.mean((m - y) ** 2)),
                        maximum=abs(m - y).max(),
                        objective=best.cost,
                        decay=z[-1],
                        peak12=z[24],
                        peak13=z[25],
                        width12=z[37],
                        width13=z[38],
                        h12=z[11],
                        h13=z[12],
                    )
                )
                if wide:
                    np.testing.assert_allclose(
                        m, evaluate(e, z, None)[0], atol=1e-12
                    )
                    params.extend(
                        dict(
                            uniform=uniform,
                            profile=name,
                            peak=j + 1,
                            height=z[j],
                            centre=z[13 + j],
                            width=z[26 + j],
                            decay=z[-1],
                        )
                        for j in range(13)
                    )
                    curves.extend(
                        dict(
                            uniform=uniform,
                            profile=name,
                            energy=x,
                            obs=u,
                            model=v,
                        )
                        for x, u, v in zip(e, y, m, strict=True)
                    )
    pl.DataFrame(params).write_csv(out / "stress_parameters.csv")
    pl.DataFrame(rows).write_csv(out / "stress.csv")
    pl.DataFrame(curves).write_csv(out / "stress_curves.csv")


def blanks(raw, out):
    """Fixed model comparison under translations of the original aperture."""
    import h5py
    from channel import translated

    with h5py.File(raw / "F532_190309093.mat", "r") as f:
        v = f["Snew/spectr"][()]
        mask = f["Particles/partmask"][()] > 0
        tag = f["Particles/partsootT"][6] > 0
        e = f["Snew/eVenergy"][()].ravel()
    y, dy = translated(
        v, mask[6], tag, ~ndi.binary_dilation(mask.any(0), iterations=3)
    )
    trials = pl.read_csv(out / "stress_curves.csv", infer_schema_length=None)
    rows = []
    for uniform in (False, True):
        model = []
        for label in ("0.2", "0.8"):
            c = trials.filter(
                (pl.col("uniform") == uniform) & (pl.col("profile") == label)
            )
            np.testing.assert_allclose(y, c["obs"])
            model.append(c["model"].to_numpy())
        for k, valid in [("all", np.ones(len(e), bool)), ("post", e >= 295)]:
            a, b = np.array(model)[:, valid]
            delta = b - a
            baseline = y[valid]
            noise = dy[valid].T
            # Positive projection indicates the higher-ratio fit is closer.
            score = ((baseline - 0.5 * (a + b)) @ delta) / (delta @ delta)
            perturb = noise @ delta / (delta @ delta)
            rows.append(
                dict(
                    uniform=uniform,
                    mask=k,
                    n=len(noise),
                    model_diff=np.mean(delta**2) ** 0.5,
                    noise_rms=np.median(np.mean(noise**2, axis=1) ** 0.5),
                    margin=score,
                    favor_high=np.mean(score + perturb > 0),
                    low_win=np.mean(perturb < 0.5),
                    high_win=np.mean(perturb > -0.5),
                )
            )
    pl.DataFrame(rows).write_csv(out / "stress_blank.csv")
