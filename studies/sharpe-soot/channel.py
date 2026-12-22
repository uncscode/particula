"""Stress-test an additional X-ray reading on archived 111-energy fields.

Choose a fifth energy post hoc. Estimate correlated perturbations by
translating the complete object footprint over each available blank patch.
There is no independent validation sample for this choice of energy.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import polars as pl
from scipy import ndimage as ndi
from scipy import signal
from spectra import library, mixture, read_panels


def translated(v, mask, t, bg):
    """Perturb all channels jointly by their mean-centred blank sums."""
    x, y = np.nonzero(mask)
    box = np.s_[x.min() : x.max() + 1, y.min() : y.max() + 1]
    area = signal.correlate(
        bg.astype(float), mask[box].astype(float), mode="valid"
    )
    valid = area > mask.sum() - 0.1
    total = v[:, t].sum(1)
    base = (total - total[0]) / (total[-1] - total[0])
    residuals = np.stack(
        [
            signal.correlate(
                (a - a[bg].mean()) * bg, t[box].astype(float), mode="valid"
            )[valid]
            for a in v
        ]
    )
    u = total[:, None] + residuals
    if not np.all(u[-1] > u[0]):
        raise ValueError("Nonpositive perturbed jump")
    return base, (u - u[0]) / (u[-1] - u[0]) - base[:, None]


def test(panels, key, source):
    """Score each nonanchor channel on the same C jump scale."""
    with h5py.File(source / f"F532_190309{key}.mat", "r") as f:
        s = f["Snew"]
        mask = f["Particles/partmask"][()] > 0
        tag = f["Particles/partsootT"][()] > 0
        e = s["eVenergy"][()].ravel()
        spec = s["spectr"][()]
    bg = ~ndi.binary_dilation(mask.any(0), iterations=3)
    for j in np.where(tag.any((1, 2)))[0]:
        m, t = mask[j], tag[j]
        y, dy = translated(spec, m, t, bg)
        host, dh = translated(spec, m, m & ~t, bg)
        primary = np.isin(e, [285.4, 306.778])
        options = {"two": primary, "scan": e >= 284.5}
        options.update(
            {
                str(ev): primary | (e == ev)
                for ev in e[(e >= 284.5) & (e < 320) & ~primary]
            }
        )
        for offset in [0.0, -0.1, 0.1]:
            _, templates = library(panels, e, host, "local", offset)
            for label, keep in options.items():
                if offset and label not in ("two", "scan", "288.55", "286.75"):
                    continue
                fluctuation = abs(dy[keep]).max(0)
                eps = np.quantile(fluctuation, 0.90)
                limit, _ = mixture(y, templates, keep, eps=eps)
                row = dict(
                    field=int(key),
                    particle=j + 1,
                    option=label,
                    offset=offset,
                    n=len(fluctuation),
                    p90=eps,
                    p95=np.quantile(fluctuation, 0.95),
                    upper=limit,
                )
                for share in [0.0, 0.2]:
                    err, w = mixture(y, templates, keep, share=share)
                    row[f"error_{int(100 * share)}"] = err
                    # How much does the local-host member change the
                    # diagnostic? Move both apertures together.
                    row[f"paired_{int(100 * share)}"] = np.quantile(
                        abs(dy[keep] - w[-1] * dh[keep]).max(0), 0.90
                    )
                yield row


def analyze(raw, folder):
    """All four carriers with a full scan, without exclusions."""
    p = read_panels(folder)
    records = [row for key in ["093", "113"] for row in test(p, key, raw)]
    pl.DataFrame(records, infer_schema_length=None).write_csv(
        folder / "channels.csv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    analyze(args.raw, args.folder)
