"""Can an oxygen-poor pocket carry the assigned carbon-edge signal?

Given a flame reference share of the tagged jump, put it in compact
patches of varying dilution. Check the measured carbon spectrum on each
proposed support separately. The oxygen fit never selects a reference.
"""

import h5py
import numpy as np
import polars as pl
from rays import patches, smooth
from response import CARBON_SLOPE
from scipy import ndimage as ndi
from spectra import library, mixture, read_panels


def pattern(t, cap):
    """Each patch starts on a marked ray, retaining ties on its boundary."""
    pos = t.select("y", "x").to_numpy()
    jump = t["jump"].to_numpy()
    tag = t["tag"].to_numpy() > 0
    targets = pos[tag]
    distance = ((targets[:, None] - pos) ** 2).sum(2)
    basis = jump * tag
    required = 0.2 * basis.sum()
    assignment = []
    for d in distance:
        amount = np.zeros_like(jump)
        for radius in np.unique(d[tag]):
            tied = tag & (d == radius)
            amount[tied] = basis[tied] * min(
                cap, (required - amount.sum()) / basis[tied].sum()
            )
            if required - amount.sum() < 1e-10:
                break
        assignment.append(amount)
    assignment = np.stack(assignment)
    np.testing.assert_allclose(assignment.sum(1), required)
    if np.max(assignment / jump) > cap + 1.0e-10:
        raise ValueError("Overfilled ray")
    return targets, assignment


def fits(source, data):
    """Report oxygen residuals alongside spectral feasibility."""
    t = pl.read_csv(data / "rays.csv")
    panels = read_panels(data)
    a = np.load(data / "maps093.npz")
    with h5py.File(source / "F532_190309093.mat", "r") as f:
        e = f["Snew/eVenergy"][()].ravel()
        v = f["Snew/spectr"][()].transpose(0, 2, 1)
    width = (
        pl.read_csv(data / "blur.csv")
        .filter(
            (pl.col("field") == 93)
            & (pl.col("model") == "carbon")
            & (pl.col("omit") == 0)
        )["sigma"]
        .item()
    )
    m = a["labels"] == 7
    tag = t["tag"].to_numpy() > 0
    spectrum = v[:, m]
    host = spectrum[:, ~tag].sum(1)
    host = (host - host[0]) / (host[-1] - host[0])
    jump = t["jump"].to_numpy()
    o = t["o0"].to_numpy()
    bg = ~ndi.binary_dilation(a["labels"] > 0, iterations=3)
    sel = np.isin(e, [278, 285.4, 306.778, 320.001])
    noise = np.stack([patches(m, u, bg) for u in v[sel]])
    noise -= noise[:1]
    template = {
        dx: library(panels, e, host, "local", dx)[1] for dx in [0.0, -0.1, 0.1]
    }
    kernel = smooth(t, width)
    for cap in [1.0, 0.75, 0.5, 0.35, 0.25, 0.2]:
        pos, patterns = pattern(t, cap)
        patches_mask = (patterns > 0).astype(float)
        signal = spectrum @ patches_mask.T
        signal -= signal[:1]
        perturbed = signal[sel, None, :] + noise @ patches_mask.T
        if np.min(perturbed[-1]) <= 0:
            raise ValueError("Nonpositive C jump on translated support")
        error = np.max(
            abs(
                perturbed[1:3] / perturbed[-1]
                - (signal[sel][1:3] / signal[-1])[:, None, :]
            ),
            axis=0,
        )
        eps = np.quantile(error, [0.90, 0.95], axis=0)
        remain = tag[None, :].astype(float) - patches_mask
        complement = spectrum @ remain.T
        complement -= complement[:1]
        if cap > 0.2:
            draws = complement[sel, None, :] + noise @ remain.T
            if np.min(draws[-1]) <= 0:
                raise ValueError("Background dominates remaining rays")
            err2 = np.max(
                abs(
                    draws[1:3] / draws[-1]
                    - (complement[sel][1:3] / complement[-1])[:, None, :]
                ),
                axis=0,
            )
            eps2 = np.quantile(err2, 0.90, axis=0)
        loss = []
        for op in [np.eye(len(t)), kernel]:
            contribution = CARBON_SLOPE * patterns @ op
            h = (jump - patterns) @ op
            gain = (o[~tag].sum() - contribution[:, ~tag].sum(1)) / h[
                :, ~tag
            ].sum(1)
            residual = contribution + gain[:, None] * h - o
            loss.append(np.sqrt(np.mean(residual**2, axis=1)))
        for j, (row, col) in enumerate(pos):
            x = patterns[j].sum() / signal[-1, j]
            y = signal[:, j] / signal[-1, j]
            pair = np.isin(e, [285.4, 306.778])
            score = [
                mixture(y, lib, pair, share=x)[0] for lib in template.values()
            ]
            if cap > 0.2:
                expected = complement[:, j] / complement[-1, j]
                err_out = mixture(expected, template[0.0], pair, share=0.0)[0]
                lim_out = eps2[j]
            else:
                err_out = lim_out = None
            scan = mixture(y, template[0.0], e >= 284.5, share=x)[0]
            yield dict(
                err_out=err_out,
                lim_out=lim_out,
                scan=scan,
                cap=cap,
                row=row,
                col=col,
                rays=int(patches_mask[j].sum()),
                required=x,
                aromatic=y[pair][0],
                above=y[pair][1],
                err=score[0],
                minus=score[1],
                plus=score[2],
                p90=eps[0, j],
                p95=eps[1, j],
                rmse=loss[0][j],
                blurred=loss[1][j],
            )


def run(raw, data):
    """Reconstruct observations from the full carbon and oxygen fields."""
    output = pl.DataFrame(list(fits(raw, data)))
    output.write_csv(data / "footprints.csv")


def selected(raw, data):
    """Test the full spectrum on each oxygen-selected footprint."""
    from channel import translated

    g = pl.read_csv(data / "footprints.csv")
    t = pl.read_csv(data / "rays.csv")
    panels = read_panels(data)
    a = np.load(data / "maps093.npz")
    with h5py.File(raw / "F532_190309093.mat", "r") as f:
        e = f["Snew/eVenergy"][()].ravel()
        v = f["Snew/spectr"][()].transpose(0, 2, 1)
    m = a["labels"] == 7
    tag = a["soot"] > 0
    bg = ~ndi.binary_dilation(a["labels"] > 0, iterations=3)
    host, _ = translated(v, m, m & ~tag, bg)
    rows = []
    for cap in (1.0, 0.75, 0.5, 0.35, 0.25, 0.2):
        pos, patterns = pattern(t, cap)
        group = g.filter(pl.col("cap") == cap)
        j = group["blurred"].arg_min()
        row = group.row(j, named=True)
        np.testing.assert_array_equal(pos[j], [row["row"], row["col"]])
        select = m.copy()
        select[m] = patterns[j] > 0
        y, dy = translated(v, m, select, bg)
        for name, mask in [
            ("two", np.isin(e, [285.4, 306.778])),
            ("extra", np.isin(e, [285.4, 288.55, 306.778])),
            ("scan", e >= 284.5),
        ]:
            eps = np.quantile(np.max(abs(dy[mask]), axis=0), [0.9, 0.95])
            for dx in [0.0, 0.1, -0.1]:
                w = library(panels, e, host, "local", dx)[1]
                x = row["required"]
                err = mixture(y, w, mask, share=x)[0]
                err0 = mixture(y, w, mask, share=0.0)[0]
                if dx == 0.0 and name == "scan":
                    np.testing.assert_allclose(err, row["scan"], atol=1e-10)
                rows.append(
                    dict(
                        cap=cap,
                        cy=row["row"],
                        cx=row["col"],
                        bands=name,
                        offset=dx,
                        required=x,
                        rays=select.sum(),
                        err=err,
                        err0=err0,
                        p90=eps[0],
                        p95=eps[1],
                    )
                )
    pl.DataFrame(rows).write_csv(data / "foot_scan.csv")
