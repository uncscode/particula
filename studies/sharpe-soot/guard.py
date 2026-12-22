"""Check the added carboxyl-to-jump condition on new Poisson realizations."""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from joint import (
    CURVE,
    CUT,
    RATIO,
    N,
    Scene,
    aperture_means,
    scenarios,
    scores,
    spectra,
)
from repeat import N_BLANK, masks, wilson

# This contrast drops the 307 channel. Errors in pre-edge and 320 remain.
CJ = np.stack([RATIO[0], CURVE[1]])
WEIGHTS = {
    "equal": [1, 1, 1, 1, 1, 1],
    "flanks": [0.5, 1, 1.25, 1.25, 1.25, 0.75],
    "contrast": [0.25, 1.375, 0.875, 1.5, 0.625, 1.375],
}


def design():
    """Include single-channel and paired errors in independent runs."""
    for k, s in enumerate(scenarios()):
        if k < 24:
            yield "main", s
        elif (s.bias_g or s.loss) and s.shape in ("step", "taper"):
            yield "one", s
        elif s.shape == "boundary" and abs(s.shift_g) == 0.25:
            yield "boundary", s
    for shape, h, bias in product(
        ["step", "taper"], [0.25, 0.50], [0.02, 0.05, 0.1]
    ):
        yield "paired", Scene(shape, h, loss=bias, bias_g=bias)


def trials(folder):
    """Estimate detection for the same total counts under three designs."""
    aper = masks(folder)
    curve = spectra(folder)
    n = np.array([a.sum() for a in aper[1:]])
    rng = np.random.default_rng(778361)
    for k, (key, s) in enumerate(design()):
        prob, scale, dk = aperture_means(s, aper, curve)
        d = -np.log(prob)
        for label, w in WEIGHTS.items():
            if key != "main" and label != "equal":
                continue
            np.testing.assert_allclose(sum(w), 6)
            for count in [1024, 4096, 8192, 16384]:
                weights = np.array(w) * count
                obs = rng.poisson(prob * weights * n[:, None], size=(N, 2, 6))
                blank = rng.poisson(N_BLANK * weights, size=(N, 6))
                od = np.log((blank[:, None, :] + 0.5) / N_BLANK) - np.log(
                    (obs + 0.5) / n[:, None]
                )
                v = 1 / (obs + 0.5)
                a = scores(od, v, blank, n, RATIO, 1) > CUT
                b = scores(od, v, blank, n, CURVE, -1) > CUT
                c = scores(od, v, blank, n, CJ, 1) > CUT
                hits = (b & c).sum()
                lo, hi = wilson(hits, N)
                yield dict(
                    case=k,
                    model=key,
                    allocation=label,
                    **vars(s),
                    scale=scale,
                    delta_k=dk,
                    expected_cj=np.diff((d @ CJ[0]) / (d @ CJ[1]))[0],
                    count=count,
                    trials=N,
                    old=(a & b).mean(),
                    chord=b.mean(),
                    carboxyl=c.mean(),
                    both=hits / N,
                    all_three=(a & b & c).mean(),
                    low=lo,
                    high=hi,
                )


def main(folder):
    """Write the two-contrast protection and its failure cases."""
    t = pl.DataFrame(list(trials(folder)))
    t.write_csv(folder / "guard.csv")
    for a in t.partition_by("model", "allocation", "effect", "count"):
        print(
            *[a[k][0] for k in ["model", "allocation", "effect", "count"]],
            a["both"].min(),
            a["both"].max(),
        )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
