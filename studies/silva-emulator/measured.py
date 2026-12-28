"""Test a frozen droplet screen on measured size distributions."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import polars as pl
from transfer import ascend, merge

DATA = Path(__file__).resolve().parents[2] / "website/public/study-data"


def tables(name, digest, members):
    """Read named inputs only after checking the published archive."""
    path = DATA / name
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected archive: {name}")
    with ZipFile(path) as z:
        for member in members:
            with z.open(member + ".csv") as stream:
                yield pl.read_csv(stream, infer_schema_length=None)


def spectra():
    """Yield midpoint diameters (nm) and bin counts per initial cm³."""
    sizes, forcing = tables(
        "helmos-activation/source-data.zip",
        "595c9c3855316480213166612c14c59aa37489e7e8efd280618d8bbfad098493",
        ["sizes", "forcing"],
    )
    for index in (0, 11):
        n = sizes[f"event{index}"].to_numpy().clip(0)
        total = forcing.filter(i=index)["Ntot_HAC_amb"].item()
        yield f"Helmos {index}", sizes["nm"].to_numpy(), n * (total / n.sum())
    prefix = "aging-chemistry/observations/"
    sizes, segments = tables(
        "williams-flats-smoke/replay.zip",
        "b8d86f44c0206a37314f7f0362c908c39c2e93e3d25e6f12ab9cf41d8f67ab3c",
        [prefix + "segment-spectra", prefix + "bands"],
    )
    for index in (0, 9):
        rows = sizes.filter(day=7, segment=index).sort("d_um")
        co = (
            segments.filter(day=7, segment=index)["co_excess_ppbv"]
            .unique()
            .item()
        )
        n = (
            rows["cold_n_per_co"].to_numpy()
            * co
            * (950 / 1013)
            * (273 / 288.15)
        )
        counts = n.clip(0) * (n.sum() / n.clip(0).sum())
        yield f"Smoke {index}", rows["d_um"].to_numpy() * 1000, counts


def grid(d, n, bins, shifted=False):
    """Integrate bins with uniform number per log diameter."""
    if not (np.all(np.diff(d) > 0) and np.all(n >= 0) and n.sum() > 0):
        raise ValueError("Invalid source spectrum")
    x = np.log(d)
    edges = np.r_[
        x[0] - (x[1] - x[0]) / 2,
        (x[1:] + x[:-1]) / 2,
        x[-1] + (x[-1] - x[-2]) / 2,
    ]
    target = np.linspace(edges[0], edges[-1], bins + 1)
    if shifted:
        target[1:-1] += (target[1] - target[0]) / 2
    count = np.diff(np.interp(target, edges, np.r_[0, n.cumsum()]))
    np.testing.assert_allclose(count.sum(), n.sum(), rtol=1e-12)
    return np.exp((target[1:] + target[:-1]) / 2), count


def pair(d, n, speed, compressed):
    """Time both integrations including any grouping, excluding common input."""
    start = perf_counter()
    results = []
    for k in (np.full_like(d, 0.4), np.where(d < 170, 0.12, 0.65)):
        state = d, n, k
        if compressed:
            state = merge(*state)
            x, a, h = state
            np.testing.assert_allclose(
                [a.sum(), a @ x**3, a @ (h * x**3)],
                [n.sum(), n @ d**3, n @ (k * d**3)],
                rtol=1e-11,
            )
        results.append(ascend(*state, speed))
    return (*np.subtract(results[1], results[0]), perf_counter() - start)


def compare(name, d, n, speed):
    """Integrate one spectrum and speed on matched grids."""

    def evaluate(label, bins, shift=False):
        ccn, wet, seconds = pair(
            *grid(d, n, bins, shift), speed, label == "screen"
        )
        print(
            name,
            n.sum(),
            speed,
            label,
            ccn,
            wet,
            seconds,
            sep=",",
            flush=True,
        )
        return wet

    screen = evaluate("screen", 513)
    ref = evaluate("reference", 513)
    coarse = evaluate("coarse", 257)
    if abs(screen) <= 10 or any(
        abs(y + 100) <= 50 or (y < -100 and screen >= 0) for y in (ref, coarse)
    ):
        evaluate("shifted", 513, True)


def run():
    """Run the eight comparisons and refine marginal cases."""
    print("spectrum,total,speed,grid,ccn,wet,seconds", flush=True)
    for name, d, n in spectra():
        for speed in (1, 2):
            compare(name, d, n, speed)


if __name__ == "__main__":
    run()
