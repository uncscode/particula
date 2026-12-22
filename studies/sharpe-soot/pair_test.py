"""A matched-control version of the radial diagnostic for a laboratory series."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
from gradient import Design, aperture, draws
from joint import CUT, N
from repeat import wilson
from visibility import references


def pairs():
    """Define common errors and differential mismatches between arms."""
    for state in ["core", "dispersed"]:
        base = Design(state)
        for name, v in [
            ("aligned", base),
            ("drift", replace(base, shift=0.25)),
            ("narrow", replace(base, beam=30.0)),
            ("wide", replace(base, beam=40.0)),
            ("ring", replace(base, beam=50.0)),
            ("low_q", replace(base, q=1.0)),
            ("aromatic", replace(base, host=21)),
            ("other_host", replace(base, host=32)),
        ]:
            yield name, v, replace(v, geometry="dispersed")
        for name, v in [
            ("shift_010", replace(base, shift=0.1)),
            ("shift_025", replace(base, shift=0.25)),
            ("beam_1", replace(base, beam=36.0)),
            ("beam_2", replace(base, beam=37.0)),
            ("beam_5", replace(base, beam=40.0)),
            ("loss_2", replace(base, bias=0.02)),
        ]:
            yield name, v, Design("dispersed")
        for dx in [0.0, 0.25]:
            yield (
                "organic" if not dx else "organic_shift",
                replace(base, shift=dx),
                Design("organic", shift=dx),
            )


def simulate(refs):
    """Score paired contrasts on independently sampled fresh particles."""
    rng = np.random.default_rng(17217391)
    for k, (label, obj, control) in enumerate(pairs()):
        m, n = aperture(refs, obj)
        p, _ = aperture(refs, control)
        for count in [1024, 4096]:
            diff = draws(rng, m, n, count) - draws(rng, p, n, count)
            for size in [8, 16, 32, 64]:
                z = diff[:, :size]
                t = z.mean(1) / z.std(1, ddof=1) * np.sqrt(size)
                hits = (t > CUT).sum()
                lo, hi = wilson(hits, N)
                yield dict(
                    case=k,
                    model=label,
                    **vars(obj),
                    control=control.geometry,
                    control_shift=control.shift,
                    control_beam=control.beam,
                    count=count,
                    size=size,
                    trials=N,
                    mean=z.mean(),
                    sd=z.std(),
                    hit=hits / N,
                    low=lo,
                    high=hi,
                )


def main(folder):
    """Write the paired calibration series."""
    pl.DataFrame(list(simulate(references(folder)))).write_csv(
        folder / "paired_radius.csv"
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
