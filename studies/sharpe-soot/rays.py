"""Exploratory local-host and oxygen prediction tests on 093, object 7.

All predictors are in optical depth so that thin rays are not over-weighted.
No independent fire or unexposed validation data enter this calculation.
"""

import h5py
import numpy as np
import polars as pl
from channel import translated
from columns import oxygen
from response import CARBON_SLOPE, blur
from scipy import ndimage as ndi
from scipy.spatial import Delaunay
from spectra import FLAMES, library, read_panels

POST = [(0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)]


def extract(raw, out):
    """Build the local spectra and record displacements independently."""
    data = np.load(out / "maps093.npz")
    with h5py.File(raw / "F532_190309093.mat", "r") as f:
        e = f["Snew/eVenergy"][()].ravel()
        v = f["Snew/spectr"][()].transpose(0, 2, 1)
    m = data["labels"] == 7
    tag = m & (data["soot"] > 0)
    other = m & ~tag
    bg = ~ndi.binary_dilation(data["labels"] > 0, iterations=3)
    y, dy = translated(v, m, tag, bg)
    host, dh = translated(v, m, other, bg)
    panels = read_panels(out)
    rows = []
    for offset in (0.0, -0.1, 0.1):
        _, t = library(panels, e, host, "local", offset)
        for x in (0.0, 0.2):
            for i, label in enumerate(FLAMES):
                est = (1 - x) * host + x * t[i]
                err = est - y
                for name, sel in [
                    ("two", np.isin(e, [285.4, 306.778])),
                    ("scan", e >= 284.5),
                ]:
                    noise = abs(dy[sel] - (1 - x) * dh[sel]).max(0)
                    ix = np.where(sel)[0][abs(err[sel]).argmax()]
                    rows.append(
                        dict(
                            x=x,
                            shift=offset,
                            flame=label,
                            bands=name,
                            error=abs(err[ix]),
                            worst=e[ix],
                            p90=np.quantile(noise, 0.90),
                            p95=np.quantile(noise, 0.95),
                        )
                    )
    pl.DataFrame(rows).write_csv(out / "strict.csv")
    rr, cc = np.nonzero(m)
    idx = np.isin(e, [285.4, 306.778])
    v0 = v[0, m]
    spec = v[idx][:, m] - v0
    table = dict(
        y=rr - rr.min(),
        x=cc - cc.min(),
        tag=tag[m].astype(int),
        jump=data["c"][m],
        aromatic=spec[0],
        above=spec[1],
    )
    np.testing.assert_allclose(table["jump"], v[-1, m] - v0)
    for i, delta in enumerate(POST):
        valid, bg, _, o = oxygen(
            data["raw"], data["shifts"], data["labels"] > 0, post=delta
        )
        if not valid[m].all():
            raise ValueError("Incomplete coverage")
        table[f"o{i}"] = o[m]
        if i == 0:
            # Preserve covariance by sampling whole blank patches.
            noise = patches(m, o, bg)
            np.save(out / "blank_rays.npy", noise)
    pl.DataFrame(table).write_csv(out / "rays.csv")


def patches(m, o, bg):
    """Whole translations, including holes in the original mask."""
    yy, xx = np.nonzero(m)
    yy, xx = yy - yy.min(), xx - xx.min()
    start = (
        np.indices((o.shape[0] - yy.max(), o.shape[1] - xx.max()))
        .reshape(2, -1)
        .T
    )
    y = start[:, 0, None] + yy
    x = start[:, 1, None] + xx
    ok = bg[y, x].all(1)
    return o[y[ok], x[ok]] - o[bg].mean()


def smooth(t, width):
    """Linear operator on the 216 rays, zero outside this object."""
    y, x = t["y"].to_numpy(), t["x"].to_numpy()
    a = np.zeros((len(x), y.max() + 1, x.max() + 1))
    a[np.arange(len(x)), y, x] = 1
    return blur(a, (0, width, width))[:, y, x]


def fit(x, y, groups):
    """Compute a full fit and predictions for omitted quadrants."""
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    pred = np.zeros_like(y)
    for k in range(4):
        keep = groups != k
        pred[~keep] = (
            x[~keep] @ np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
        )
    return beta, np.sqrt(np.mean((pred - y) ** 2))


def regression(t, panels, widths):
    """Extrapolation to reference spectra is an instability diagnostic."""
    a = t.select("jump", "aromatic", "above").to_numpy()
    y, x = t["y"].to_numpy(), t["x"].to_numpy()
    groups = (y > y.mean()) * 2 + (x > x.mean())
    idx = np.array([278, 285.4, 306.778, 320.001])
    _, flame = library(panels, idx, None, "library", 0.0)
    targets = np.column_stack([np.ones(4), flame[:4, 1:3]])
    for width in widths:
        kernel = smooth(t, width)
        design = kernel @ a
        region = Delaunay(design[:, 1:] / design[:, [0]])
        support = region.find_simplex(targets[:, 1:]) >= 0
        for i, (dy, dx) in enumerate(POST):
            response = t[f"o{i}"].to_numpy()
            _, base = fit(design[:, :1], response, groups)
            beta, loss = fit(design, response, groups)
            for label, pred, inside in zip(
                FLAMES, targets @ beta, support, strict=True
            ):
                yield dict(
                    width=width,
                    dy=dy,
                    dx=dx,
                    carbon=base,
                    both=loss,
                    improvement=1 - loss / base,
                    flame=label,
                    inside=inside,
                    pred=pred,
                    delta=pred - CARBON_SLOPE,
                )


def pockets(t, width, noise):
    """Enumerate compact components with equal integrated signal.

    A circular patch grows from each tagged centre over tagged rays only,
    in order of distance. Ties are shared. Each uses exactly one fifth
    of the marked C jump. Fit only the common oxygen gain on unmarked rays.
    """
    pos = t.select("y", "x").to_numpy()
    jump, tag = t["jump"].to_numpy(), t["tag"].to_numpy() > 0
    basis = jump * tag
    patterns = [np.zeros_like(jump), 0.2 * basis]
    for p in pos[tag]:
        distance = ((pos - p) ** 2).sum(1)
        rem = 0.2 * basis.sum()
        patch = np.zeros_like(jump)
        for radius in np.unique(distance[tag]):
            sel = (distance == radius) & tag
            patch[sel] = basis[sel] * min(1.0, rem / basis[sel].sum())
            rem -= patch[sel].sum()
            if rem < 1.0e-10:
                break
        np.testing.assert_allclose(patch.sum(), 0.2 * basis.sum())
        patterns.append(patch)
    patterns = np.stack(patterns)
    kernel = smooth(t, width)
    part = patterns @ kernel
    host = (jump - patterns) @ kernel
    names = ["empty", "diffuse"] + ["patch"] * tag.sum()
    coords = np.vstack([[[-1, -1], [-1, -1]], pos[tag]])
    # Identical observed rest support. Include leakage in each candidate.
    rr = host[:, ~tag].sum(1)
    oo = CARBON_SLOPE * part
    o = t["o0"].to_numpy()
    scale = (o[~tag].sum() - oo[:, ~tag].sum(1)) / rr
    model = oo + scale[:, None] * host
    for i, (dy, dx) in enumerate(POST):
        obs = t[f"o{i}"].to_numpy()
        gain = (obs[~tag].sum() - oo[:, ~tag].sum(1)) / rr
        pred = oo + gain[:, None] * host
        rmse = np.sqrt(np.mean((pred - obs) ** 2, axis=1))
        # Search the same 73 centres under the diffuse null. Refit the
        # rest-ray gain in every candidate for every translated blank.
        sims = pred[1] + noise
        ss = sims[:, ~tag].sum(1)
        b = host / rr[:, None]
        u = oo - oo[:, ~tag].sum(1)[:, None] * b
        # ||y - u - sum(y_rest) b||², expanded to avoid a large cube.
        loss = (
            (sims * sims).sum(1)[:, None]
            + (u * u).sum(1)
            + (ss[:, None] ** 2) * (b * b).sum(1)
            - 2 * sims @ u.T
            - 2 * ss[:, None] * (sims @ b.T)
            + 2 * ss[:, None] * (u * b).sum(1)
        )
        np.testing.assert_allclose(
            loss[0], ((sims[0] - u - ss[0] * b) ** 2).sum(1)
        )
        values = np.sqrt(np.maximum(loss, 0) / len(t))
        improvement = values[:, 1] - values[:, 2:].min(1)
        observed = rmse[1] - rmse[2:].min()
        # If that patch were true, add translated blank noise, refit the
        # gain for each hypothesis and compare against the diffuse version.
        for j, name in enumerate(names):
            detect = None
            if i == 0 and j >= 2:
                pseudo = model[j] + noise

                def rss(q, pseudo=pseudo):
                    g = (pseudo[:, ~tag].sum(1) - oo[q, ~tag].sum()) / rr[q]
                    return ((pseudo - oo[q] - g[:, None] * host[q]) ** 2).sum(1)

                detect = (rss(j) < rss(1)).mean()
            yield dict(
                width=width,
                dy=dy,
                dx=dx,
                kind=name,
                y=coords[j, 0],
                x=coords[j, 1],
                rays=(patterns[j] > 0).sum(),
                gain=gain[j],
                rmse=rmse[j],
                d_rmse=rmse[j] - rmse[1],
                detection=detect,
                observed=observed,
                search95=np.quantile(improvement, 0.95),
                exceed=(improvement >= observed).mean(),
            )


def run(data, out):
    """Score all spatial contrasts, including shifts that reverse signs."""
    t = pl.read_csv(data / "rays.csv")
    width = (
        pl.read_csv(data / "blur.csv")
        .filter(
            (pl.col("field") == 93)
            & (pl.col("model") == "carbon")
            & (pl.col("omit") == 0)
        )["sigma"]
        .item()
    )
    widths = [0.0, width]
    reg = list(regression(t, read_panels(data), widths))
    pl.DataFrame(reg).write_csv(out / "regression.csv")
    if (data / "blank_rays.npy").exists():
        noise = np.load(data / "blank_rays.npy")
        rows = [row for s in widths for row in pockets(t, s, noise)]
        pl.DataFrame(rows, infer_schema_length=None).write_csv(
            out / "pockets.csv"
        )
