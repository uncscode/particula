"""Decision boundaries for conditional optical measurements.

Intervals are envelopes over explicit scenarios. Entries are not samples
from a probability distribution and overlap is not a significance test.
"""

import numpy as np
import polars as pl
from budget import MODES, WAVES, cross_sections

from optics import SOOT, index, mix, sphere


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


def run(out, d, f):
    """Report explicit decisions with no averaging across assumptions."""
    for key, rows in [
        ("effective", indistinguishable(d, f)),
        ("bounds", k_bounds(d, f)),
    ]:
        pl.DataFrame(list(rows), infer_schema_length=None).write_csv(
            out / f"{key}.csv"
        )
