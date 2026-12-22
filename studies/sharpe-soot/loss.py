"""An independent path-length sensitivity check from Mathai et al. S7–S8."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image
from population import rescale_loss
from scipy import ndimage


def marks(mask, minimum):
    """Return centroids of connected ink regions, including unresolved pairs."""
    labs, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    indices = np.flatnonzero(np.bincount(labs.ravel())[1:] >= minimum) + 1
    return sorted(
        (x, y) for y, x in ndimage.center_of_mass(mask, labs, indices)
    )


def extract(sources, out):
    """Read only S10 in the supplementary PDF. Axes use integer pixels."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        subprocess.run(  # noqa: S603 (local pdfimages and pinned PDF)
            [
                shutil.which("pdfimages") or "pdfimages",
                "-f",
                "10",
                "-l",
                "10",
                "-png",
                sources / "mathai-si.pdf",
                root / "s",
            ],
            check=True,
        )
        img, plot = [
            np.asarray(Image.open(root / f"s-{i:03d}.png")).astype(int)
            for i in range(2)
        ]
    if img.shape != (833, 1115, 3) or plot.shape != (651, 1236, 3):
        raise ValueError("Unexpected panel dimensions")
    r, g, b = img.transpose(2, 0, 1)
    y, x = np.indices(r.shape)
    region = (y > 315) & (y < 630) & (x > 300) & (x < 980)
    coords = []
    for name, mask in [
        ("orange", (r - b > 125) & (r - g > 62)),
        ("blue", (b - r > 90) & (b - g > 27)),
    ]:
        for u, v in marks(mask & region, 65):
            d = (u - 139.5) * 300 / 864
            t = (729 - v) * 300 / 629
            coords.append(
                dict(
                    colour=name, x=u, y=v, diameter_nm=d, path_nm=t, ratio=t / d
                )
            )
    pl.DataFrame(coords).write_csv(out / "path_marks.csv")
    r, g, b = plot.transpose(2, 0, 1)
    y, x = np.indices(r.shape)
    region = (x > 161) & (x < 1102) & (y > 110) & (y < 550)
    left = marks(region & (b - r > 140), 45)
    right = marks(region & (r - b > 140), 45)
    rows = []
    for t, (u, v), (a, c) in zip(
        [131.5, 141.5, 151.5, 161.5, 171.5, 181.5, 186.0],
        left,
        right,
        strict=True,
    ):
        np.testing.assert_allclose(
            130 + (np.array([u, a]) - 154.5) * 65 / 958, t, atol=0.1
        )
        rows.append(
            dict(
                path_nm=t,
                x_n=u,
                y_n=v,
                x_k=a,
                y_k=c,
                n=1.1 + (570 - v) * 0.3 / 492,
                k=0.01 + (570 - c) * 0.06 / 492,
            )
        )
    pl.DataFrame(rows).write_csv(out / "path_series.csv")


def test_series(data, out):
    """Predict from the shortest path and perturb centroids."""
    t = pl.read_csv(data / "path_series.csv")
    m = t["n"].to_numpy() + 1j * t["k"].to_numpy()
    rows = []
    for i, p in enumerate(t["path_nm"]):
        f = p / t["path_nm"][0]
        estimate = rescale_loss(np.array([m[0]]), f)[0]
        reverse = rescale_loss(np.array([m[-1]]), p / t["path_nm"][-1])[0]
        # One vertical pixel in either direction on each of two axes.
        corners = [
            (s * 0.3 + 1j * q * 0.06) / 492 for s in (-1, 1) for q in (-1, 1)
        ]
        shifted = rescale_loss(m[0] + np.array(corners), f)
        rows.append(
            dict(
                path_nm=p,
                n_model=estimate.real,
                n_reverse=reverse.real,
                k_reverse=reverse.imag,
                reverse_delta_n=reverse.real - m[i].real,
                reverse_relative_k=reverse.imag / m[i].imag - 1,
                k_model=estimate.imag,
                delta_n=estimate.real - m[i].real,
                relative_k=estimate.imag / m[i].imag - 1,
                max_delta_n=max(abs(shifted.real - m[i].real)) + 0.3 / 492,
                max_relative_k=max(
                    abs(
                        shifted.imag[:, None]
                        / (m[i].imag + np.array([-0.06, 0.06]) / 492)
                        - 1
                    ).ravel()
                ),
            )
        )
    pl.DataFrame(rows).write_csv(out / "path_predictions.csv")
