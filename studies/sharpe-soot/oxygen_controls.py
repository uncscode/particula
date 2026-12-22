"""Exploratory controls on projected oxygen response, conditional on masks.

Use only observed blank displacements for a spatial noise diagnostic. The
result is neither a calibrated noise distribution nor a confidence interval.
No inferred organic calibration is shared between different scans.
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from archive import PAIRS
from columns import contrast, oxygen
from scipy import ndimage as ndi
from scipy import signal


def blank_trials(t, r, bg, o):
    """Translate a whole pattern over fully supported blanks."""
    y, x = np.nonzero(t | r)
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]

    def summed(image, pattern):
        return signal.correlate(
            image.astype(float), pattern[box].astype(float), mode="valid"
        )

    ok = summed(bg, t | r) > (t | r).sum() - 0.1
    if not ok.any():
        raise ValueError("No full blank templates")
    centered = (o - o[bg].mean()) * bg
    return summed(centered, t)[ok], summed(centered, r)[ok]


def translated(c, t, r, bg, o):
    """Add blank sums to the measured pair to show sensitivity to readout."""
    a, b = blank_trials(t, r, bg, o)
    rr = o[r].sum() + b
    if np.all(rr <= 0):
        raise ValueError("Unresolved reference O signal")
    good = rr > 0
    d = (o[t].sum() + a[good]) / rr[good] * c[r].sum() / c[t].sum()
    return len(rr), len(d), *np.quantile(d, [0.05, 0.95])


def compare(key, data):
    """Use the same ray masks and control sums for every spatial predictor."""
    c, org, tag, tm, labels = [
        data[k] for k in ("c", "org", "soot", "b", "labels")
    ]
    tag = tag > 0
    m = labels > 0
    targets = np.unique(labels[tag])
    carrier = np.isin(labels, targets)
    valid, bg, od, o = oxygen(data["raw"], data["shifts"], m)
    outside = valid & m & ~carrier
    if not valid[carrier].all():
        raise ValueError("Incomplete carrier coverage")
    base = {
        "exclusive": np.maximum(org, 0),
        "shared": tm[0],
        "shared_salt": tm[0] + tm[1],
        "carbon": np.maximum(c * m, 0),
    }
    for i in [0, *targets]:
        select = carrier if i == 0 else labels == i
        t = select & tag
        r = select & ~tag
        n, ok, low, high = translated(c, t, r, bg, o)
        for sigma in (0, 0.5, 1, 1.5, 2, 3):
            for name, raw in base.items():
                # Unit gain cancels within D. sigma measures EXTRA spread
                # on images which are themselves already blurred.
                a = ndi.gaussian_filter(raw, sigma)
                pred = a[t].sum() * o[r].sum() / a[r].sum()
                transfer = a[t].sum() * o[outside].sum() / a[outside].sum()
                yield dict(
                    field=int(key),
                    particle=i,
                    model=name,
                    sigma=sigma,
                    obs=contrast(c, o, t, r),
                    predicted=contrast(c, a, t, r),
                    o_tag=o[t].sum(),
                    o_rest=o[r].sum(),
                    n_tag=t.sum(),
                    n_rest=r.sum(),
                    c_tag=c[t].sum(),
                    c_rest=c[r].sum(),
                    from_rest=pred / o[t].sum(),
                    from_outside=transfer / o[t].sum(),
                    blank_n=n,
                    blank_valid=ok,
                    blank_low=low,
                    blank_high=high,
                )


def calibrations(key, data):
    """Leave out each unmarked object in turn to quantify gain variation."""
    m = data["labels"] > 0
    v, _, _, o = oxygen(data["raw"], data["shifts"], m)
    tags = data["soot"] > 0
    ids = data["labels"]
    outside = v & m & ~np.isin(ids, np.unique(ids[tags]))
    for i in np.unique(ids[outside]):
        t = outside & (ids == i)
        r = outside & ~t
        for name, x in [("shared", data["b"][0]), ("carbon", data["c"])]:
            yield dict(
                field=int(key),
                particle=i,
                model=name,
                n=t.sum(),
                tag=o[t].sum(),
                predicted=x[t].sum() * o[r].sum() / x[r].sum(),
            )


def analyze(source, out):
    """Run all four pairs including weaker short stacks."""
    tests, cal = [], []
    for key in PAIRS:
        with np.load(source / f"maps{key}.npz") as data:
            tests.extend(compare(key, data))
            cal.extend(calibrations(key, data))
    pl.DataFrame(tests).write_csv(out / "spatial.csv")
    pl.DataFrame(cal).write_csv(out / "calibration.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.source, args.out)
