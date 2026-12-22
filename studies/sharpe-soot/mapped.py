"""Four-energy decisions on a separate wildfire archive.

Use only fields with both a 111-energy archived OD stack and particle masks.
The atmospheric spectra were collected independently of the Sharpe maps.
Never substitute nearest energies from a short stack missing the 307 eV band.
"""

from pathlib import Path

import h5py
import numpy as np
import polars as pl
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline, interp1d
from scipy.signal import correlate

BANDS = (285.4, 288.5, 307.0, 320.0, 301.0, 315.0)


def read(folder):
    """Read aligned OD and archived binary tags in row-column order."""
    for key in ("093", "111", "113"):
        with h5py.File(folder / f"F532_190309{key}.mat", "r") as f:
            e = f["Snew/eVenergy"][()].ravel()
            od = f["Snew/spectr"][()].transpose(0, 2, 1)
            mask = f["Particles/partmask"][()].transpose(0, 2, 1) > 0
            tag = f["Particles/partsootT"][()].transpose(0, 2, 1).sum(0) > 0
            binary = f[f["Snew/BinCompMap"][()].ravel()[2]][()].T
            np.testing.assert_array_equal(binary > 0, tag)
            if len(e) != 111 or mask.sum(0).max() != 1:
                raise ValueError("Unexpected archive geometry")
            yield int(key), e, od, mask, tag


def selected(od, e):
    """Return pre-edge corrected bands with two nonoverlapping native sets."""
    ix = np.abs(e[:, None] - BANDS).argmin(0)
    np.testing.assert_allclose(
        e[ix[:4]], [285.4, 288.55, 306.778, 320.001], atol=1e-4
    )
    # Each native check has its own pre-edge and high-energy reference.
    # These are distinct energies from one stack, not independent repeats.
    other = np.c_[ix - 1, ix + 1]
    other[3] = [len(e) - 3, len(e) - 2]
    if set(ix) & set(other.ravel()):
        raise ValueError("Both native checks must use disjoint energy sets")
    return {
        "linear": interp1d(e, od, axis=0)(BANDS) - od[0],
        "native": od[ix] - od[0],
        "adjacent": od[other].mean(1) - od[1],
        "spline": CubicSpline(e, od, axis=0)(BANDS) - od[0],
        "raw": interp1d(e, od, axis=0)(BANDS),
    }


def metrics(values, peak):
    """Compute three index scales, aromaticity, ratio and curvature."""
    a, c, g, j, u, v = values
    with np.errstate(divide="ignore", invalid="ignore"):
        numerator = (g - c) / (g + c) * a * g / j
        return np.array(
            [
                a / j / 2.338,
                numerator / peak,
                numerator / values[:4].max(0),
                numerator / j,
                c / g,
                (g - (8 * u + 6 * v) / 14) / j,
            ]
        )


def balanced(m, t, jump, bins):
    """Retain common thickness strata with equal total weight in both groups."""
    groups = [m & t, m & ~t]
    sel = np.digitize(jump, np.quantile(jump[m], np.arange(1, bins) / bins))
    w = np.zeros((2, *m.shape))
    for k in range(bins):
        a, b = (g & (sel == k) for g in groups)
        n = min(a.sum(), b.sum())
        if n:
            w[0, a] = n / a.sum()
            w[1, b] = n / b.sum()
    return w


def contrast(bands, weights):
    """Compute directional contrasts between weighted apertures."""
    mean = np.einsum("iyx,kyx->ik", weights, bands)
    c, g, j, u, v = mean[:, 1:].T
    return np.diff(c / g).item(), -np.diff(
        (g - (8 * u + 6 * v) / 14) / j
    ).item()


def stresses(positions, sets, e, od):
    """Stress-test registration and thickness balancing."""
    m, t = positions
    for bins in [1, 5, 10, 20]:
        w = balanced(m, t, od[-1] - od[0], bins)
        if w.sum() <= 0:
            continue
        for name in ["linear", "native", "adjacent", "spline"]:
            frames = sets[name]
            checks = [(0, 0, 0)]
            if name == "linear":
                for band in (1, 2):
                    for dx in (-0.5, 0.5):
                        checks += [(band, dx, 0), (band, 0, dx)]
            for band, dy, dx in checks:
                x = frames.copy()
                if band:
                    k = BANDS[band]
                    image = interp1d(e, od, axis=0)(k)
                    x[band] += (
                        ndi.shift(image, (dy, dx), order=1, mode="nearest")
                        - image
                    )
                delta, shape = contrast(x, w)
                yield dict(
                    method=name,
                    bins=bins,
                    shift=band,
                    dy=dy,
                    dx=dx,
                    total=w[0].sum(),
                    delta=delta,
                    curvature=shape,
                )


def intervals(m, t, q, bg):
    """Translate both supports together over blank areas. These overlap."""
    y, x = np.nonzero(m)
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    ok = (
        correlate(bg.astype(float), m[box].astype(float), "valid")
        > m.sum() - 0.1
    )
    z = []
    for w in [m & t, m & ~t]:
        noise = np.stack(
            [
                correlate(
                    (a - a[bg].mean()) * bg, w[box].astype(float), "valid"
                )[ok]
                for a in q
            ]
        )
        z.append(q[:, w].sum(1)[:, None] + noise)
    _, c, g, j, u, v = np.stack(z, axis=1)
    if not ok.any() or (g <= 0).any() or (j <= 0).any():
        return {"blank_n": int(ok.sum())}
    stat = np.diff(c / g, axis=0)[0]
    k = -np.diff((g - (8 * u + 6 * v) / 14) / j, axis=0)[0]
    return dict(
        blank_n=int(ok.sum()),
        low=np.quantile(stat, 0.05),
        high=np.quantile(stat, 0.95),
        k_low=np.quantile(k, 0.05),
        k_high=np.quantile(k, 0.95),
    )


def summaries(raw, target):  # noqa: C901 (nested acquisition groups)
    """Record all four marked objects and all other objects as controls."""
    rows, paired, check, ray = [], [], [], []
    for field, e, od, masks, tag in read(raw):
        stack = selected(od, e)
        bg = ~ndi.binary_dilation(masks.any(0), iterations=3)
        for p, m in enumerate(masks, 1):
            info = dict(field=field, particle=p)
            if (m & tag).any() and (m & ~tag).any():
                check.extend(
                    dict(**info, **r) for r in stresses((m, tag), stack, e, od)
                )
                pair = intervals(m, tag, stack["linear"], bg)
                d, k = contrast(
                    stack["linear"], np.stack([m & tag, m & ~tag]).astype(float)
                )
                paired.append(dict(**info, delta=d, curvature=k, **pair))
            for label, z in [
                ("all", m),
                ("marked", m & tag),
                ("rest", m & ~tag),
            ]:
                if not z.any() or (label == "rest" and z.sum() == m.sum()):
                    continue
                calls = {}
                for name, q in stack.items():
                    offset = 1 if name == "adjacent" else 0
                    scan = od[:, z]
                    if name != "raw":
                        scan = scan - scan[offset]
                    x = q[:, z]
                    a, c, g, j, _, _ = x
                    eligible = (x[:4] > 0).all(0)
                    mean = metrics(x.mean(1), scan.mean(1).max())
                    score, s, four, jump, _, _ = metrics(x, scan.max(0))
                    use = eligible & (s > 0.1)
                    calls[name] = use
                    rows.append(
                        dict(
                            **info,
                            area=label,
                            method=name,
                            count=int(z.sum()),
                            positive=int(eligible.sum()),
                            peak=scan.mean(1).max(),
                            a=a.mean(),
                            c=c.mean(),
                            g=g.mean(),
                            j=j.mean(),
                            aromatic=mean[0],
                            si=mean[1],
                            four=mean[2],
                            jump=mean[3],
                            rho=mean[4],
                            curvature=mean[5],
                            hits=int(use.sum()),
                            hits4=int((eligible & (four > 0.1)).sum()),
                            hitsj=int((eligible & (jump > 0.1)).sum()),
                            gate=int((eligible & (score > 0.35)).sum()),
                            gated_hits=int((use & (score > 0.35)).sum()),
                            recurrent=int((use & calls["linear"]).sum()),
                            native_overlap=int(
                                (use & calls.get("native", use)).sum()
                            ),
                        )
                    )
                if field == 93 and p == 7 and label == "all":
                    coords = np.argwhere(z)
                    for idx, (y, x) in enumerate(coords):
                        values = stack["linear"][:, y, x]
                        maximum = od[:, y, x].max() - od[0, y, x]
                        rec = dict(
                            row=y,
                            column=x,
                            mark=int(tag[y, x]),
                            peak=maximum,
                            **dict(
                                zip(
                                    ["a", "c", "g", "j", "u", "v"],
                                    values,
                                    strict=True,
                                )
                            ),
                            **{k: int(arr[idx]) for k, arr in calls.items()},
                        )
                        ray.append(rec)
    for table, name in [
        (rows, "transfer_si"),
        (paired, "contrasts_si"),
        (check, "drift_si"),
        (ray, "rays_si"),
    ]:
        pl.DataFrame(table).write_csv(target / (name + ".csv"))


if __name__ == "__main__":
    import sys

    summaries(Path(sys.argv[1]), Path(sys.argv[2]))


def mixture_limits(raw, folder, output):
    """Test full and sparse fits, using identical sampled energies per fit.

    Minimize the largest absolute normalized OD residual for each fixed
    library weight. Translate the same island shape onto field blanks
    and compare against the corresponding maximum perturbation. One
    test also allows the remaining local spectrum as a host template.
    """
    from channel import translated
    from spectra import library, mixture, read_panels

    panels = read_panels(folder)
    table = []
    for field, e, od, masks, marked in read(raw):
        bg = ~ndi.binary_dilation(masks.any(0), iterations=3)
        idx = np.abs(e[:, None] - np.array(BANDS)).argmin(0)
        for p, m in enumerate(masks, 1):
            if not (m & marked).any() or not (m & ~marked).any():
                continue
            z, dz = translated(od, m, m & marked, bg)
            h, dh = translated(od, m, m & ~marked, bg)
            for mode in ["global", "local"]:
                for offset in [0.0, -0.1, 0.1]:
                    _, templates = library(panels, e, h, mode, offset)
                    for key, keep in [
                        ("two", np.isin(e, e[idx[[0, 2]]])),
                        ("index", np.isin(e, e[idx[:4]])),
                        ("flanks", np.isin(e, e[idx])),
                        ("scan", e >= 284.5),
                    ]:
                        diff = np.abs(dz[keep]).max(0)
                        bound = np.quantile(diff, 0.90)
                        upper, _ = mixture(z, templates, keep, eps=bound)
                        for f in [0.0, 0.2, 1.0]:
                            err, coef = mixture(z, templates, keep, share=f)
                            local = coef[-1] if mode == "local" else 0.0
                            pred = coef @ templates
                            score = metrics(pred[idx], pred.max())
                            table.append(
                                dict(
                                    field=field,
                                    particle=p,
                                    mode=mode,
                                    offset=offset,
                                    group=key,
                                    share=f,
                                    local=local,
                                    upper=upper,
                                    observed_si=metrics(z[idx], z.max())[1],
                                    predicted_si=score[1],
                                    residual=err,
                                    positions=len(diff),
                                    p90=bound,
                                    p95=np.quantile(diff, 0.95),
                                    paired=np.quantile(
                                        abs(dz[keep] - local * dh[keep]).max(0),
                                        0.90,
                                    ),
                                )
                            )
    pl.DataFrame(table, infer_schema_length=None).write_csv(
        output / "index_limits.csv"
    )
