"""Rescore the saved CLOUD run 1833 mixed-light spectra on CPU."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Vapor transfer", "Hard sphere", "Attraction")


def late_spectra(root=ROOT):
    """Align 288-cell predictions and measurements above the 2.9 nm inlet."""
    with (root / "forcing.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    missing = np.array(
        [{"True": True, "False": False}[row["small_missing"]] for row in rows]
    )
    with np.load(root / "spectra.npz") as data:
        stage = data["stage"]
        np.testing.assert_array_equal(stage, [int(r["stage"]) for r in rows])
        np.testing.assert_allclose(
            data["time"],
            [float(r["archive_h"]) for r in rows],
            rtol=0,
            atol=1e-12,
        )
        idx = np.flatnonzero((stage >= 21) & (stage <= 25))
        # The mixed replay starts at the first post-cleaning observation.
        keep = ~missing[idx]
        keep[0] = False
        obs = data["observed"][idx[keep], 4:]
        widths = np.diff(data["edges"])[4:]
    with np.load(root / "full-transfer/predictions-288.npz") as data:
        pred = data["mixed"][:, keep, 4:]
    return pred, obs, widths


def scores(pred, obs, widths):
    """Return primary, matched and offset-10 factors for each growth law.

    Predictions have axes (law, scan, channel) and observations (scan, channel).
    Both are particles/cm³ per decade. Widths are differences in log10 diameter.
    """

    def factor(model, offset):
        error = np.abs(np.log10((model + offset) / (obs + offset)))
        per_scan = np.average(error, axis=2, weights=widths)
        return 10 ** per_scan.mean(axis=1)

    matched = np.where(pred <= 1, 0, pred)
    return np.column_stack(
        (factor(pred, 1), factor(matched, 1), factor(pred, 10))
    )


if __name__ == "__main__":
    pred, obs, widths = late_spectra()
    zeros = obs == 0
    print(f"{len(obs)} spectra, {zeros.sum()} decoded zeros in {obs.size} bins")
    print(
        "Model           Primary  Matched  Offset 10   Zeros with 0 < model ≤ 1"
    )
    for name, model, factors in zip(
        MODELS, pred, scores(pred, obs, widths), strict=True
    ):
        count = np.count_nonzero(zeros & (model > 0) & (model <= 1))
        print(
            f"{name:15} {factors[0]:7.2f} {factors[1]:8.2f} "
            f"{factors[2]:10.2f} {count:11}"
        )
