"""Identify size information lost in an unlabelled four-diameter mixture summary."""

from common import ROWS, save
import numpy as np


def main():
    out = []
    for r in ROWS:
        ds = np.array(r["sizes"])
        n = len(ds)
        mu = r["obs"]
        sd = r["sd"]
        shape = np.log(ds) - np.mean(np.log(ds))
        # Illustrative: all variability is attributed to equally weighted
        # size means, with the usual sample SD. Both alternative trends have
        # identical reported summaries by construction.
        trend = shape / shape.std(ddof=1) * sd
        radius = (n - 1) / np.sqrt(n) * sd
        for label, values in [("increases", mu + trend), ("decreases", mu - trend)]:
            assert np.isclose(values.mean(), mu) and np.isclose(values.std(ddof=1), sd)
            for d, val in zip(ds, values):
                out.append(
                    dict(
                        host=r["host"],
                        v=r["v"],
                        chain=r["chain"],
                        d=d,
                        scenario=label,
                        k=val,
                        mean=mu,
                        sample_sd=sd,
                        one_size_lower=mu - radius,
                        one_size_upper=mu + radius,
                    )
                )
    save("size_identifiability.csv", out)
