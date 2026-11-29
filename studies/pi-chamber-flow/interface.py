"""Compare a common optical-interface shift with spatial exposure in a flow."""

from pathlib import Path

import numpy as np
import pandas as pd
from fit import (
    DATA,
    WORK,
    chamber_grid,
    gate_samples,
    model,
    observations,
    score,
    tracer,
)
from scripts.pi_chamber_lidar.data import member

PARAMS = ["family", "speed", "length", "K", "tau", "width"]
SHIFTS = np.arange(0, 0.071, 0.01)


def shifted_profiles(pairs, markers, shifts):
    """Translate the measured, already gate-averaged background vertically."""
    profiles = {}
    for shift in shifts:
        group = pairs.copy()
        for loading, rows in pairs.groupby("loading"):
            bg = markers[markers["case"] == loading + "-B"]
            z, signal = bg.height_m, bg.range_corrected_signal_m2
            group.loc[rows.index, "B"] = np.interp(
                rows.height_m + shift,
                np.r_[z, 1.0],
                np.r_[signal, 0.0],
                right=0.0,
            )
        profiles[shift] = group
    return profiles


def interfaces(markers, predictions):
    """Uppermost downward crossing of half the profile maximum."""
    rows = []
    for loading, group in predictions.groupby("loading"):
        profiles = {}
        for state in ["B", "E"]:
            src = markers[markers["case"] == loading + "-" + state]
            profiles[state] = (
                src.height_m.to_numpy(),
                src.range_corrected_signal_m2.to_numpy(),
            )
        for name in [
            "rigid shift",
            "inlet only",
            "single roll",
            "central downdraft",
            "central updraft",
        ]:
            profiles[name] = (group.height_m.to_numpy(), group[name].to_numpy())
        for name, (z, y) in profiles.items():
            half = np.max(y) / 2
            i = np.flatnonzero((y[:-1] >= half) & (y[1:] < half))[-1]
            h = np.interp(half, y[i : i + 2][::-1], z[i : i + 2][::-1])
            rows.append(dict(loading=loading, profile=name, height_m=h))
    return pd.DataFrame(rows)


def shifted_fit(data, out):
    """Check whether a common downward optical shift changes flow selection."""
    markers = pd.read_csv(member(data, "observations/lidar_profiles.csv"))
    pairs = observations(data)
    variants = shifted_profiles(pairs, markers, SHIFTS)
    coarse = chamber_grid(24)
    candidates = pd.read_csv(out / "screen.csv")[PARAMS].to_dict("records")
    rows = []
    for row in candidates:
        field = tracer(coarse, model(row), row["K"], row["tau"])
        c, w = gate_samples(coarse, field, pairs.height_m.to_numpy())
        trials = [
            dict(row, shift=d, **score(g, c, w)[0]) for d, g in variants.items()
        ]
        rows.append(min(trials, key=lambda r: r["train"]))
    shortlist = (
        pd.DataFrame(rows)
        .sort_values("train")
        .groupby("family", sort=False)
        .head(5)
    )
    fine = chamber_grid(48)
    finalists = []
    for row in shortlist[PARAMS].to_dict("records"):
        field = tracer(fine, model(row), row["K"], row["tau"])
        c, w = gate_samples(fine, field, pairs.height_m.to_numpy())
        trials = [
            dict(row, shift=d, **score(g, c, w)[0]) for d, g in variants.items()
        ]
        finalists.append(min(trials, key=lambda r: r["train"]))
    zeros = np.zeros((len(pairs), 1))
    pure = [
        dict(family="rigid shift", shift=d, **score(g, zeros, np.ones(1))[0])
        for d, g in variants.items()
    ]
    finalists.append(min(pure, key=lambda r: r["train"]))
    selected = (
        pd.DataFrame(finalists)
        .sort_values("train")
        .groupby("family", sort=False)
        .head(1)
    )
    selected.to_csv(out / "shift_selections.csv", index=False)
    predictions = pairs.copy()
    checks = []
    for row in selected.to_dict("records"):
        for nz, beam in [(48, 0), (80, 0), (120, 0), (80, -0.08), (80, 0.08)]:
            if row["family"] == "rigid shift":
                c, w = zeros, np.ones(1)
            else:
                grid = chamber_grid(nz)
                field = tracer(grid, model(row), row["K"], row["tau"])
                c, w = gate_samples(
                    grid, field, pairs.height_m.to_numpy(), beam
                )
            stats, pred = score(variants[row["shift"]], c, w, row)
            checks.append(dict(row, nz=nz, beam_x=beam) | stats)
            if nz == 120:
                predictions[row["family"]] = pred
    predictions.to_csv(out / "shift_profiles.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "shift_checks.csv", index=False)
    interfaces(markers, predictions).to_csv(
        out / "interface_heights.csv", index=False
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=WORK)
    args = parser.parse_args()
    shifted_fit(args.data, args.out)
