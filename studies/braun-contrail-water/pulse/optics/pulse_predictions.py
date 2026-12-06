"""Replay fixed gas-constrained FT5 mixtures through a light-scattering probe."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

from optical_operator import HERE, forward, load_response

sys.path.insert(0, str(HERE.parent))
from detector import HISTORIES, load_sources

CALIBRATIONS = ("water", "ice", "water_wide", "ice_wide")


def published_edges():
    obs = pd.read_csv(HERE.parents[1] / "spectra/bins.csv").query('color=="orange"')
    return np.r_[obs.lower_um.to_numpy(), obs.upper_um.iloc[-1]], obs.number_fraction.to_numpy()


def index_edges(edges, targets):
    index = np.argmin(abs(edges[:, None] - np.asarray(targets)), axis=0)
    np.testing.assert_allclose(edges[index], targets, rtol=1e-7)
    return index


def get_simulations(directory, out):
    observed, expected = published_edges()
    mode = expected.argmax()
    sample = load_sources()
    simulations, spectra, crossings = [], [], []
    for cal in CALIBRATIONS:
        grid, signal, edges, thresholds = load_response(cal, directory)
        published = index_edges(edges, observed)
        s = index_edges(edges, [observed[mode], 1.5, 2., observed[mode + 1]])
        # In the absence of pulse noise, record *all* physical threshold crossings.
        for i in s:
            x = np.log(signal / thresholds[i])
            change = np.flatnonzero((x[:-1] < 0) != (x[1:] < 0))
            for j in change:
                fraction = -x[j] / (x[j + 1] - x[j])
                diameter = np.exp(np.log(grid[j]) + fraction * np.log(grid[j + 1] / grid[j]))
                crossings.append((cal, edges[i], diameter, "up" if x[j] < 0 else "down"))
        for h in HISTORIES:
            d = np.exp(np.concatenate([v[0] for v in sample[h]]))
            n = np.concatenate([v[1] for v in sample[h]])
            for gain in np.linspace(.9, 1.1, 9):
                for noise in (0., .025, .05, .075, .10):
                    pulses = forward(d, n, grid, signal, thresholds, gain=gain, noise=noise)
                    np.testing.assert_allclose(pulses.sum(), n.sum(), rtol=2e-12)
                    # CDF at each signal cut. Indices are the original cut indices.
                    cm = np.cumsum(pulses[:-1])
                    aggregate = np.diff(cm[published])
                    normalized = aggregate / aggregate.sum()
                    parts = np.diff(cm[s])
                    tv = .5 * np.abs(normalized - expected).sum()
                    simulations.append((cal, h, gain, noise, pulses[0], pulses[-1],
                                        aggregate.sum(), parts.sum() / aggregate.sum(),
                                        (parts[1] + parts[2]) / parts.sum(),
                                        parts[2] / parts.sum(), tv))
                    if np.isclose(gain, 1.) and np.isclose(noise, .05):
                        spectra.extend((cal, h, lo, hi, obs, pred) for lo, hi, obs, pred in
                                       zip(observed[:-1], observed[1:], expected, normalized))
    df = pd.DataFrame(simulations, columns=["calibration", "history", "pulse_gain", "log_pulse_sd",
        "under_per_kg", "over_per_kg", "detected_per_kg", "broad_fraction", "above_1p5_within_broad",
        "above_2_within_broad", "tv"])
    df.to_csv(out / "predictions.csv", index=False, float_format="%.12g")
    pd.DataFrame(spectra, columns=["calibration", "history", "lower_um", "upper_um", "flight_fraction",
        "predicted_fraction"]).to_csv(out / "spectra.csv", index=False, float_format="%.12g")
    pd.DataFrame(crossings, columns=["calibration", "label_um", "physical_crossing_um",
        "crossing"]).to_csv(out / "crossings.csv", index=False, float_format="%.12g")
    return df


def power(table, out):
    """Exact two-split multinomial probability of a unique compatible history."""
    rows = []
    for treatment, subset in [("nominal water", table.query('calibration=="water" and abs(pulse_gain-1)<1e-6 and log_pulse_sd==.05')),
                              ("four calibrations and gain/noise", table)]:
        for size in (8, 32, 64, 128, 256):
            k = np.arange(size + 1)
            p = subset[["above_1p5_within_broad", "above_2_within_broad"]].to_numpy().clip(0, 1)
            # Two nested counts per set of pulses. Overall exclusion <=5% per
            # setting by Bonferroni; union over the shared calibration nuisance.
            lo = binom.ppf(.0125, size, p).astype(int)
            hi = binom.ppf(.9875, size, p).astype(int)
            ok = np.zeros((3, size + 1, size + 1), bool)
            labels = subset.history.map(dict(zip(HISTORIES,range(3)))).to_numpy()
            for h, (a,b), (c,d) in zip(labels, lo, hi):
                ok[h, a:c+1, b:d+1] = True
            unique = (ok.sum(axis=0)==1)
            decision = np.where(unique, ok.argmax(axis=0), -1)
            for h, ij in enumerate(HISTORIES):
                lows, highs = [], []
                for qa,qb in p[labels==h]:
                    # P(A=a, B=b) with B a subset of A. Sum exact conditional
                    # binomial CDFs over contiguous accepted ranges at each a.
                    def prob(mask):
                        starts = mask & ~np.pad(mask[:, :-1], ((0,0),(1,0)))
                        ends = mask & ~np.pad(mask[:, 1:], ((0,0),(0,1)))
                        ai, bi = np.where(starts)
                        aj, bj = np.where(ends)
                        np.testing.assert_array_equal(ai, aj)
                        q = np.clip(qb/qa if qa else 0.,0,1)
                        intervals = binom.cdf(bj, ai, q) - binom.cdf(bi-1, ai, q)
                        return np.sum(binom.pmf(ai,size,qa)*intervals)
                    lows.append(prob(decision == h))
                    highs.append(prob((decision >= 0)&(decision != h)))
                rows.append((treatment, size, ij, min(lows), max(highs)))
    pd.DataFrame(rows,columns=["instrument","independent_pulses","history","min_correct","max_wrong"]).to_csv(
        out / "classification.csv", index=False, float_format="%.12g")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--curves", type=Path, default=HERE)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    result=get_simulations(args.curves,args.output)
    power(result,args.output)

if __name__ == "__main__":
    main()
