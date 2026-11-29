"""Descriptive fits and transfer of a frozen response shape between loadings."""

import argparse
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
from interface import PARAMS, SHIFTS, shifted_profiles
from scripts.pi_chamber_lidar.data import member


def load_fit(row, grid, pairs, backgrounds):
    """Calculate the full-height response and its fitted optical amplitudes."""
    if row["family"] in ("rigid shift", "uniform"):
        samples, weights = np.zeros((len(pairs), 1)), np.ones(1)
        inputs = backgrounds[row["shift"]]
    else:
        field = tracer(grid, model(row), row["K"], row["tau"])
        samples, weights = gate_samples(grid, field, pairs.height_m.to_numpy())
        inputs = pairs
    stats, pred = score(inputs, samples, weights)
    return dict(row, **stats), pred, inputs, samples, weights


def transfer(data, out):
    """Transfer each source loading’s fitted shape to the other loading."""
    pairs = observations(data)
    pairs["fit"] = True
    # Common normalization for all-height descriptive fits.
    pairs["scale"] = pairs.loading.map(
        pairs[pairs.height_m <= 0.7].groupby("loading").B.mean()
    )
    markers = pd.read_csv(member(data, "observations/lidar_profiles.csv"))
    backgrounds = shifted_profiles(pairs, markers, SHIFTS)
    candidates = pd.read_csv(out / "screen.csv")[PARAMS].to_dict("records")
    candidates += [dict(family="rigid shift", shift=d) for d in SHIFTS]
    candidates.append(dict(family="uniform", shift=0.0))
    rows = []
    grid = chamber_grid(48)
    for row in candidates:
        rows.append(load_fit(row, grid, pairs, backgrounds)[0])
    scores = pd.DataFrame(rows)
    # Keep all three selectors independent of target loading in transfer.
    choices = []
    for select in ["train", "clean_train", "polluted_train"]:
        group = (
            scores.sort_values(select)
            .groupby("family", sort=False)
            .head(1)
            .copy()
        )
        group["selector"] = select
        choices.append(group)
    chosen = pd.concat(choices, ignore_index=True)
    chosen.to_csv(out / "all_height_selections.csv", index=False)
    fine = chamber_grid(120)
    transfers, curve = [], pairs[["loading", "height_m", "B", "E"]].copy()
    for row in chosen.to_dict("records"):
        if row["family"] == "uniform" or row["family"] == "rigid shift":
            inputs = backgrounds[row["shift"]]
            c, w = np.zeros((len(pairs), 1)), np.ones(1)
        else:
            inputs = pairs
            field = tracer(fine, model(row), row["K"], row["tau"])
            c, w = gate_samples(fine, field, pairs.height_m.to_numpy())
        if row["selector"] == "train":
            stats, pred = score(inputs, c, w, row)
            curve[row["family"]] = pred
            continue
        source = row["selector"].split("_")[0]
        target = "polluted" if source == "clean" else "clean"
        sensitivity = row[f"{source}_s"]
        g = inputs[inputs.loading == target]
        relative = np.exp(-sensitivity * c[g.index]) @ w
        base = g.B.to_numpy() * relative
        interior = g.height_m.to_numpy() <= 0.7
        upper = g.height_m.to_numpy() > 0.7
        observed = g.E.to_numpy()
        gain = (
            base[interior]
            @ observed[interior]
            / (base[interior] @ base[interior])
        )
        rmse = np.sqrt(np.mean((gain * base[upper] - observed[upper]) ** 2))
        transfers.append(
            dict(
                family=row["family"],
                source=source,
                target=target,
                gain=gain,
                gates=upper.sum(),
                upper_rmse_m2=rmse,
                normalized_rmse=rmse / g.scale.iloc[0],
            )
        )
    pd.DataFrame(transfers).to_csv(out / "loading_transfer.csv", index=False)
    curve.to_csv(out / "all_height_profiles.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=WORK)
    args = parser.parse_args()
    transfer(args.data, args.out)
