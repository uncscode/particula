"""Resident grid search and prediction on independent held-out replicates."""

import numpy as np
import warp as wp

from particula.execution._condensation_ode_kernels import (
    FloatMatrix,
    FloatVector,
)


@wp.kernel
def _training(
    samples: FloatMatrix,
    curves: FloatMatrix,
    scale: FloatVector,
    losses: FloatMatrix,
):
    run, curve = wp.tid()  # type: ignore[misc]
    total = wp.float64(0)
    for k in range(curves.shape[1]):
        error = (samples[run, k] - curves[curve, k]) / scale[k % scale.shape[0]]
        total += error * error
    losses[run, curve] = total


@wp.kernel
def _heldout(
    samples: FloatMatrix,
    curves: FloatMatrix,
    scale: FloatVector,
    losses: FloatMatrix,
    settings: int,
    out: FloatMatrix,
):
    run, model = wp.tid()  # type: ignore[misc]
    first = model * settings
    chosen = int(first)
    for j in range(1, settings):
        if losses[run, first + j] < losses[run, chosen]:
            chosen = first + j
    total = wp.float64(0)
    for k in range(curves.shape[1]):
        error = (samples[run, k] - curves[chosen, k]) / scale[
            k % scale.shape[0]
        ]
        total += error * error
    out[run, model] = wp.float64(0.5) * total


def score_bank(train, test, bank, sd, device, batch_size):
    """Upload templates once and return per-campaign held-out scores."""
    models, settings, nt, nc = bank.shape
    options = {"dtype": wp.float64, "device": device}
    curves = wp.array(
        np.ascontiguousarray(bank.reshape(-1, nt * nc)), **options
    )
    scale = wp.array(sd, **options)
    results = np.empty((len(train), models))
    for start in range(0, len(train), batch_size):
        section = slice(start, start + batch_size)
        fit = wp.array(
            np.ascontiguousarray(train[section].reshape(-1, nt * nc)), **options
        )
        hold = wp.array(
            np.ascontiguousarray(test[section].reshape(-1, nt * nc)), **options
        )
        grid_loss = wp.empty((fit.shape[0], models * settings), **options)
        out = wp.empty((fit.shape[0], models), **options)
        wp.launch(
            _training,
            dim=grid_loss.shape,
            inputs=[fit, curves, scale, grid_loss],
            device=device,
        )
        wp.launch(
            _heldout,
            dim=out.shape,
            inputs=[hold, curves, scale, grid_loss, settings, out],
            device=device,
        )
        results[section] = out.numpy()
    return results
