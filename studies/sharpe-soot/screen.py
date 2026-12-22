"""Try to defeat the bare/intervention measurement on explicit grids."""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from rival import CORE, FIT, D, W, baseline, result

from optics import CHAR, LOW, SOOT, index, sphere


def paired(data):
    """Keep the reference sources intact and adjust no loss parameters.

    Only the first two soot prescriptions are broadband brackets. The
    secondary grid uses effective, model-specific Mie values tabulated by
    Forestieri et al. for three selected flame settings at common bands.
    """
    t = pl.read_csv(data / "wildfire.csv")
    yield "reference", index(W)
    yield "char", index(W, CHAR)
    for part in t.partition_by("sample"):
        part = part.sort("wave")
        np.testing.assert_array_equal(part["wave"].to_numpy(), W)
        yield part["sample"][0], 1.31 + 1j * part["k"].to_numpy()


def prior(data):
    """Cross literature spectra with independent optical brackets."""
    for key, h in paired(data):
        for band, idx in [("central", SOOT), ("low", LOW)]:
            values = result(D, CORE, W, h, idx)
            yield summary(key, band, W, values, baseline(W))
        # Each row holds an effective Mie m, not a direct material reading.
        # Forestieri et al. Tables 1 and 2. Matched settings use 532 and
        # 630 nm; 405, 781 have inconsistent coverage. Interpolate host k.
        wave = np.array([532, 630])
        b = np.interp(wave, W, h.real) + 1j * np.interp(wave, W, h.imag)
        for label, m in [
            ("methane_small", [1.96 + 1.01j, 2.01 + 0.89j]),
            ("methane_all", [2.24 + 1.19j, 2.14 + 0.94j]),
            ("ethylene_denuded", [1.46 + 0.54j, 1.78 + 0.45j]),
        ]:
            values = result(D, CORE, wave, b, np.array(m))
            yield summary(key, label, wave, values, baseline(wave))


def summary(key, label, wave, v, base):
    """Measure overlap and the largest precursor-ratio difference."""
    err = abs((v - base) / (v + base))
    return dict(
        host=key,
        soot=label,
        first=wave[0],
        last=wave[-1],
        max_share=v[:, 2].max(),
        min_share=v[:, 2].min(),
        abs_error=err[:, 0].max(),
        sca_error=err[:, 1].max(),
        gap_bare=abs(v[:, 3] - base[:, 3]).max(),
    )


def solve_grid():
    """Match the two absorption bands by bisection on the low-loss branch."""
    base = baseline(W)
    # Fixed shape, with one stress in which core diameter may differ.
    for delta in [0.0, -5.0, 5.0]:
        dc = CORE + delta
        for n in [1.4, 1.44, 1.46, 1.48, 1.49, 1.50, 1.52, 1.54, 1.58]:
            g = np.array(
                [
                    a + 1j * b
                    for a, b in product(
                        np.arange(1.65, 2.351, 0.05),
                        np.arange(0.40, 1.001, 0.025),
                    )
                ]
            )
            bare = sphere(dc, FIT, g[:, None])[0] * 1.0e12

            def err(k, g=g, n=n, dc=dc):
                from dissipation import losses

                return (
                    losses(D, FIT, (dc / D) ** 3, g[:, None], n + 1j * k)[0]
                    * 1e12
                    - base[[0, -1], 0]
                )

            lo = np.full_like(bare, 0.005)
            hi = np.full_like(bare, 0.20)
            valid = np.all((err(lo) < 0) & (err(hi) > 0), 1)
            for _ in range(23):
                mid = (lo + hi) * 0.5
                pos = err(mid) > 0
                hi = np.where(pos, mid, hi)
                lo = np.where(pos, lo, mid)
            k = (lo + hi) * 0.5
            alpha = np.log(k[:, 0] / k[:, 1]) / np.log(FIT[1] / FIT[0])
            h = n + 1j * k[:, [0]] * (FIT[0] / W) ** alpha[:, None]
            v = result(D, dc, W, h, g[:, None])
            for j in np.flatnonzero(valid & (alpha >= 0) & (alpha <= 2.5)):
                u = summary("fitted", "grid", W, v[j], base)
                yield dict(
                    dc=dc,
                    n=n,
                    real=g[j].real,
                    imag=g[j].imag,
                    k450=k[j, 0],
                    k870=k[j, 1],
                    alpha=alpha[j],
                    gap2=np.abs(v[j, [0, -1], 3] - base[[0, -1], 3]).max(),
                    gap450=abs(v[j, 0, 3] - base[0, 3]),
                    gap870=abs(v[j, -1, 3] - base[-1, 3]),
                    **u,
                )


def reduce(t):
    """Keep counts and closest examples. The grid is unweighted."""
    for table in t.partition_by("dc"):
        for limit, tol in product([0.45, 0.5], [0.01, 0.025, 0.05, 0.1]):
            match = table.filter(
                (pl.col("max_share") < limit)
                & (pl.col("abs_error") <= tol)
                & (pl.col("sca_error") <= tol)
            )
            best = match.sort("gap2").head(1)
            yield dict(
                dc=table["dc"][0],
                limit=limit,
                tolerance=tol,
                rooted=table.height,
                intact=match.height,
                bare=match.filter(pl.col("gap2") <= 0.06).height,
                four=match.filter(pl.col("gap_bare") <= 0.06).height,
                minimum=match["gap2"].min(),
                **{
                    k: (best[k][0] if best.height else None)
                    for k in [
                        "real",
                        "imag",
                        "n",
                        "k450",
                        "k870",
                        "alpha",
                        "min_share",
                        "max_share",
                        "gap450",
                        "gap870",
                        "abs_error",
                        "sca_error",
                    ]
                },
            )


def main(folder):
    """Compare prior and fitted index grids separately."""
    pl.DataFrame(list(prior(folder))).write_csv(folder / "prior_indices.csv")
    t = pl.DataFrame(list(solve_grid()))
    pl.DataFrame(list(reduce(t)), infer_schema_length=None).write_csv(
        folder / "fitted_indices.csv"
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
