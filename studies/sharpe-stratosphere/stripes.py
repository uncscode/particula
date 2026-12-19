"""Stress tests using composition intervals and cumulative mark counts."""

from copy import copy

import numpy as np
from constraints import Constraints, projection, spectra, states
from evidence import DATA, read_table
from flight import assign
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.stats import beta
from whole import load


def constrain(study, margin=None, bounds=False):
    """Allocate distinct carriers to the visible marks by interval matching."""
    extra = study.extra
    i, c, u = study.grid
    n = len(c)
    cells = np.unique(np.column_stack([i, c]), axis=0)
    ids = cells[:, 0].astype(int)
    f, j = np.where(study.obs.by_size[:, ids] > 0)
    values = load(study.p.diameter[ids], cells[:, 1])[j]
    blocks = [extra.ub]
    limits = [extra.limit]
    if margin is not None:
        stripes = read_table(DATA / "digitizations.zip", "stripes")
        flights = read_table(DATA / "digitizations.zip", "flights").sort(
            "flight"
        )
        matrices = []
        thresholds = []
        for flight, number in enumerate(flights["flight"]):
            g = np.sort(stripes.filter(flight=number)["ec_px"].to_numpy() / 313)
            # All intervals have the same width. For each consecutive run,
            # require its enclosing interval to hold at least that many cores.
            # Disjoint intervals are covered by their separate inequalities.
            for start in np.unique(g):
                for stop in np.unique(g[g >= start]):
                    inside = (
                        (f == flight)
                        & (values >= start - margin)
                        & (values <= stop + margin)
                    )
                    matrices.append(-inside.astype(float))
                    thresholds.append(
                        -np.count_nonzero((g >= start) & (g <= stop)) / 135
                    )
        blocks.append(
            hstack([csr_matrix((len(matrices), n)), csr_matrix(matrices)])
        )
        limits.append(np.array(thresholds))
    if bounds:
        y = np.rint(136 * np.cumsum(study.p.projected)[:-1]).astype(int)
        low = np.maximum(y - 1, 0)
        high = np.minimum(y, 135)
        tail = 0.05 / 18
        minimum = beta.ppf(tail, low, 136 - low)
        maximum = beta.ppf(1 - tail, high + 1, 135 - high)
        minimum[low == 0] = 0
        maximum[high == 135] = 1
        p = projection(u, np.arange(1, 10) / 10)
        blocks.append(
            hstack([csr_matrix(np.vstack([p, -p])), csr_matrix((18, len(f)))])
        )
        limits.append(np.r_[maximum, -minimum])
    return Constraints(
        extra.eq, extra.target, vstack(blocks), np.concatenate(limits)
    )


def composition(study):
    """Stress the missing association of EC load with diameter."""
    for margin, bounds in (
        (None, True),
        (0.025, False),
        (0.025, True),
        (0.05, True),
        (0.10, True),
    ):
        extra = constrain(study, margin, bounds)
        name = (
            "edge_counts"
            if margin is None
            else f"runs_{margin}" + ("_edges" if bounds else "")
        )
        study.run(
            name,
            study.spectra[550],
            ("mass", "mass_shared_cdf", "mass_d43", "joint"),
            extra=extra,
        )

    # A 5 or 10 nm core grid can miss an entire high-loading interval.
    # Rebuild state, flight and optical matrices together at 2.5 nm.
    for step, lower, upper in ((2.5, 40, 300), (10, 40, 400), (10, 80, 300)):
        variant = copy(study)
        variant.grid = states(
            study.p, np.arange(lower, upper + 1, step), step=0.025, cap=0.875
        )
        variant.extra = assign(study.p, variant.grid, study.obs)
        values = spectra(study.p, variant.grid)
        for margin in (0.025, None) if step == 2.5 else (None,):
            extra = (
                variant.extra
                if margin is None
                else constrain(variant, margin, True)
            )
            name = f"support_{lower}_{upper}_{step}"
            if margin is not None:
                name += "_runs"
            # Record results on the owning study, passing the revised matrices.
            study.run(
                name,
                values,
                ("mass", "mass_d43", "mass_shared_cdf"),
                grid=variant.grid,
                extra=extra,
            )
        print(f"Core support {lower} to {upper} nm, step {step} nm", flush=True)
