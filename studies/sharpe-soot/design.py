"""Decision boundaries for conditional optical measurements.

Intervals are envelopes over explicit scenarios. Entries are not samples
from a probability distribution and overlap is not a significance test.
"""

import itertools

import numpy as np
import polars as pl
from budget import MODES, WAVES, cross_sections

from optics import LOW, RICH, SOOT, index, mix, sphere


def indistinguishable(d, f):
    """The effective index is an exact homogeneous alternative at every size."""
    for w in WAVES:
        host = index(w)
        exact = mix(f, host, SOOT)
        for diam in (150.0, d, 550.0):
            c = cross_sections(diam, w, f, "dispersed", host, SOOT)
            q = cross_sections(diam, w, 0.0, "dispersed", exact, SOOT)
            np.testing.assert_allclose(c, q, rtol=1e-12)
        yield dict(wave=w, n=exact.real, k=exact.imag, k_host=host.imag)


def band_tests(data, d, f):
    """Two measured k curves vs the dispersed target and other layouts."""
    fire = pl.read_csv(data / "wildfire.csv")
    scale = np.arange(75, 126, 1) / 100
    # Independent size uncertainty for the two hypotheses.
    diam = (d * scale)[:, None, None, None]
    rad = np.array([-0.03, 0.0, 0.03])[None, :, None, None]
    key = fire.filter(pl.col("sample").is_in(["C3_16", "C5_21"]))
    k = key["k"].to_numpy().reshape(1, 1, 2, 4)
    af, ef = sphere(diam, WAVES, (1.31 + rad) + 1j * k)
    fire_ssa = 1 - af / ef
    # Cross reported k550 and w at central values and bracket endpoints,
    # including corners. These are stress cases, not confidence limits.
    ri = list(itertools.product([0.053, 0.056, 0.059], [-0.01, 0.49, 0.99]))
    hosts = (
        np.stack([index(WAVES, (RICH[0], kv, w)) for kv, w in ri])[
            None, None, :, :
        ]
        + rad
    )
    for mode in MODES:
        refs = []
        for soot in (SOOT, LOW):
            a, s = cross_sections(diam, WAVES, f, mode, hosts, soot)
            refs.append(s / (a + s))
        reference = np.stack(refs, axis=3)
        for extent in [0, 2, 5, 10, 15, 20, 25]:
            use = abs(scale - 1) <= extent / 100 + 1.0e-8
            for kind in ("fixed", "n", "full"):
                a = fire_ssa[use]
                b = reference[use]
                if kind == "fixed":
                    a = a[:, 1:2]
                    b = b[:, 1:2]
                if kind != "full":
                    b = b[:, :, 4:5, 0:1]
                low = a.reshape(-1, 4)
                high = b.reshape(-1, 4)
                for j, w in enumerate(WAVES):
                    gap = high[:, j].min() - low[:, j].max()
                    yield dict(
                        mode=mode,
                        wave=w,
                        extent=extent,
                        models=kind,
                        ref_min=high[:, j].min(),
                        ref_max=high[:, j].max(),
                        dark_min=low[:, j].min(),
                        dark_max=low[:, j].max(),
                        gap=gap,
                        max_abs_error=max(0.0, gap / 2),
                    )


def k_bounds(d, f):
    """How tightly must the local host loss index be known?

    Independent host uncertainty under each assignment. Require the two
    absorption intervals to be disjoint after a further symmetric relative
    error. Scan in 0.5% steps. Do not assume a monotonic Mie response.
    """
    step = np.arange(0, 101) * 0.005
    w = WAVES[None, :]
    ri = index(w)
    shifts = np.r_[-step[:0:-1], step]
    host = ri.real + 1j * ri.imag * (1 + shifts[:, None])
    for mode in MODES:
        alternative = cross_sections(d, w, f, mode, host, SOOT)[0]
        baseline = sphere(d, w, host)[0] * 1e12

        # Symmetric lower and upper endpoints grown cumulatively.
        def envelope(a, op):
            return op.accumulate(op(a[100:], a[100::-1]), axis=0)

        hi = envelope(baseline, np.maximum)
        lo = envelope(alternative, np.minimum)
        for j, wave in enumerate(WAVES):
            for tolerance in [0.0, 0.05, 0.10, 0.15]:
                separates = lo[:, j] * (1 - tolerance) > hi[:, j] * (
                    1 + tolerance
                )
                bound = step[separates].max() if separates.any() else None
                yield dict(
                    mode=mode,
                    wave=wave,
                    tolerance=tolerance,
                    largest_tested=bound,
                    k=ri[0, j].imag,
                    ratio=lo[0, j] / hi[0, j],
                )


def run(data, out, d, f):
    """Report explicit decisions with no averaging across assumptions."""
    for key, rows in [
        ("effective", indistinguishable(d, f)),
        ("bounds", k_bounds(d, f)),
        ("decision", band_tests(data, d, f)),
    ]:
        pl.DataFrame(list(rows), infer_schema_length=None).write_csv(
            out / f"{key}.csv"
        )
