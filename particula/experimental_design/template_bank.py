"""Bounded nuisance-grid refits for large sets of simulated experiments."""

import numpy as np

from particula.citations._collection import successful


@successful("design.templates")
def score_template_bank(
    training, held_out, templates, *, scale, device="numpy", batch_size=256
):
    """Select a nuisance setting on training data and score a fresh replicate.

    training and held_out have axes (campaign, exposure, channel). templates
    has axes (candidate, nuisance setting, exposure, channel); each entry is
    an expected signal in physical units. scale gives one positive standard
    deviation per channel. This loss assumes independent Gaussian errors
    after conditioning on the nuisance setting and complete measurements.
    Use a covariance-aware likelihood for correlated or masked measurements.
    Each candidate independently selects its minimum training loss. Exact
    ties select the first supplied setting. Return held-out half squared
    standardized residual sums with axes (campaign, candidate).

    Device 'numpy' supplies the reference. 'cpu' or 'cuda:0' selects native
    Warp. The Warp implementation uploads the template bank once and batches
    independent campaign pairs, downloading only the held-out losses.
    """
    train = np.asarray(training, dtype=np.float64)
    test = np.asarray(held_out, dtype=np.float64)
    bank = np.asarray(templates, dtype=np.float64)
    sd = np.asarray(scale, dtype=np.float64)
    if (
        train.ndim != 3
        or test.shape != train.shape
        or bank.ndim != 4
        or train.shape[1:] != bank.shape[2:]
        or not train.size
        or not bank.size
    ):
        raise ValueError(
            "Supply matching campaign and template exposure/channel axes"
        )
    if (
        sd.shape != (train.shape[-1],)
        or np.any(sd <= 0)
        or not all(np.isfinite(a).all() for a in (train, test, bank, sd))
    ):
        raise ValueError(
            "Require finite signals and positive finite channel scales"
        )
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, (int, np.integer))
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer")
    if device != "numpy":
        from particula.experimental_design._template_warp import score_bank

        return score_bank(train, test, bank, sd, device, batch_size)

    losses = np.empty((len(train), len(bank)))
    for start in range(0, len(train), batch_size):
        batch = slice(start, start + batch_size)
        for model, curves in enumerate(bank):
            # Retain only the best training score and setting per replicate.
            best = np.full(len(train[batch]), np.inf)
            indices = np.zeros(len(best), dtype=np.intp)
            for j, curve in enumerate(curves):
                score = np.sum(((train[batch] - curve) / sd) ** 2, axis=(1, 2))
                improved = score < best
                indices[improved] = j
                best = np.minimum(best, score)
            delta = (test[batch] - curves[indices]) / sd
            losses[batch, model] = 0.5 * np.sum(delta**2, axis=(1, 2))
    return losses
