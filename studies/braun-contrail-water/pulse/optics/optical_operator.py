"""Convert an ice population into counts in electronics pulse-height intervals."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent


def load_response(calibration="water", directory=HERE):
    """Return diameter, collected ice scattering, channel labels, signal cuts."""
    curves = pd.read_csv(directory / "angular-response.csv")
    cuts = pd.read_csv(directory / "thresholds.csv").query("calibration == @calibration")
    cuts = cuts.sort_values("edge_um")
    if cuts.empty:
        raise ValueError(f"No thresholds for {calibration}")
    column = "ice_wide_um2" if calibration.endswith("_wide") else "ice_collected_um2"
    return (curves.diameter_um.to_numpy(), curves[column].to_numpy(),
            cuts.edge_um.to_numpy(), cuts.signal_um2.to_numpy())


def forward(diameter, number, grid, signal, thresholds, gain=1., noise=.05):
    """Expected counts. Noise is log-amplitude SD; gain multiplies pulse height.

    Input last axis holds a population's sizes; return the same leading shape,
    then underflow, each interval, and overflow. Each pulse contributes once.
    Size interpolation is in log cross section versus log diameter.
    """
    d, n = np.broadcast_arrays(np.asarray(diameter, float), np.asarray(number, float))
    if not np.all(np.isfinite(n)) or np.any(n < 0):
        raise ValueError("Invalid population count")
    if gain <= 0 or noise < 0 or np.any(np.diff(thresholds) < 0) or np.any(thresholds <= 0):
        raise ValueError("Invalid gain, noise or signal thresholds")
    occupied = n > 0
    if np.any(~np.isfinite(d[occupied])) or np.any(d[occupied] < grid[0]) or np.any(d[occupied] > grid[-1]):
        raise ValueError("Occupied ice sizes outside optical table")
    n2 = n.reshape(-1, n.shape[-1])
    d2 = np.where(occupied, d, grid[0]).reshape(n2.shape)
    cuts = np.log(thresholds)
    log_grid, log_signal = np.log(grid), np.log(signal) + np.log(gain)
    results = np.empty((len(n2), len(cuts) + 1))
    for start in range(0, len(n2), 256):
        weights = n2[start:start + 256]
        mean = np.interp(np.log(d2[start:start + 256]), log_grid, log_signal)
        cdf = np.zeros((len(weights), len(cuts) + 2))
        cdf[:, -1] = weights.sum(axis=-1)
        for i, cut in enumerate(cuts, 1):
            probability = ndtr((cut - mean) / noise) if noise else mean < cut
            cdf[:, i] = np.einsum("ij,ij->i", probability, weights)
        results[start:start + len(weights)] = np.maximum(np.diff(cdf, axis=-1), 0)
    return results.reshape(n.shape[:-1] + (results.shape[-1],))
