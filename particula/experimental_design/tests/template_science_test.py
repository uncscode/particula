"""Independent multi-exposure Gaussian template checks on NumPy and Warp."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from particula.experimental_design import score_template_bank


def _require_warp(device):
    """Exercise each installed Warp backend without gating NumPy on Warp."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Select a device for the direct kernel checks."""
    _require_warp(request.param)
    return request.param


@pytest.mark.parametrize("scoring_device", ["numpy", "cpu", "cuda:0"])
def test_second_exposure_can_reverse_the_selected_template(scoring_device):
    """Nuisance selection uses both exposures and the channel noise scales.

    NIST/SEMATECH (2012), §6.5.4.2, https://doi.org/10.18434/M32189.
    Synthetic independent errors have SDs 8 nm and 1 cm⁻³. Relative to
    a common background the first model predicts zero or (1,0,0,3)
    in SDs. The second predicts (0,2,1,0) or (0,0,3,0). Each has a
    third setting 10 SDs above background on every axis, so the number
    of settings differs from the number of models. Squared training
    distances are (9,1,349) and (14,18,349) for campaign one, then
    (5,13,345) and (6,2,345) for campaign two. Only the selected curves
    score the fresh measurements, at half their squared distance.
    """
    if scoring_device != "numpy":
        _require_warp(scoring_device)
    bank = np.array(
        [
            [[[40, 5], [40, 5]], [[48, 5], [40, 8]], [[120, 15], [120, 15]]],
            [[[40, 7], [48, 5]], [[40, 5], [64, 5]], [[120, 15], [120, 15]]],
        ]
    )
    train = [[[40, 5], [40, 8]], [[48, 5], [56, 5]]]
    held = [[[48, 6], [48, 6]], [[40, 7], [48, 7]]]
    # Held residuals (0,1,1,-2), (1,-1,0,1), (0,2,1,2), (0,2,-2,2).
    for batch_size in (1, 256):
        scores = score_template_bank(
            train,
            held,
            bank,
            scale=[8, 1],
            device=scoring_device,
            batch_size=batch_size,
        )
        assert_array_equal(scores, [[3, 1.5], [4.5, 6]])


def test_warp_training_grid_repeats_scales_for_each_exposure(device):
    """Each template gets its full dimensionless chi-square before selection.

    NIST/SEMATECH (2012), §6.5.4.2, https://doi.org/10.18434/M32189.
    Synthetic independent diameter and concentration errors have SDs
    2 nm and 4 cm⁻³. Relative to curve zero the scans in SDs are
    (1,0,-2,3) and (0,2,1,0), with squared lengths 14 and 5.
    Moving a curve by k along one axis changes chi-square by k²-2kr
    for standardized residual r on that axis. The other two curves
    move by 2 along the third axis and 1 along the fourth.
    """
    import warp as wp
    from particula.experimental_design._template_warp import _training

    options = {"dtype": wp.float64, "device": device}
    samples = wp.array(np.array([[22, 8, 16, 20], [20, 16, 22, 8]]), **options)
    curves = wp.array(
        np.array([[20, 8, 20, 8], [20, 8, 24, 8], [20, 8, 20, 12]]), **options
    )
    scale = wp.array(np.array([2, 4]), **options)
    losses = wp.empty((2, 3), **options)
    wp.launch(
        _training,
        dim=(2, 3),
        inputs=[samples, curves, scale, losses],
        device=device,
    )
    # Integer arithmetic in binary64 with power-of-two scales is exact.
    assert_array_equal(losses.numpy(), [[14, 26, 9], [5, 5, 6]])


def test_warp_heldout_uses_first_minimum_within_each_candidate(device):
    """A fresh observation cannot break a training tie or refit a model.

    NIST/SEMATECH (2012), §6.5.4.2, https://doi.org/10.18434/M32189.
    Particula (2026), score_template_bank, first-setting tie policy,
    https://github.com/uncscode/particula/blob/95ce335536bb2705bc5970d75dfff6a4ab6525a5/particula/experimental_design/template_bank.py
    Supply synthetic training distances directly. Among each group of
    three, choose global curves 1 and 5, then 2 and 3. With independent
    errors (4 nm, 2 cm⁻³ SD) the held residuals in SDs are respectively
    (1,0,0,2), (0,1,-3,0), (0,0,1,1) and (3,0,1,1).
    """
    import warp as wp
    from particula.experimental_design._template_warp import _heldout

    options = {"dtype": wp.float64, "device": device}
    held = wp.array(np.array([[20, 8, 20, 8], [20, 8, 24, 10]]), **options)
    curves = wp.array(
        np.array(
            [
                [24, 8, 20, 8],
                [16, 8, 20, 4],
                [20, 8, 20, 8],
                [8, 8, 20, 8],
                [20, 8, 24, 10],
                [20, 6, 32, 8],
            ]
        ),
        **options,
    )
    scale = wp.array(np.array([4, 2]), **options)
    losses = wp.array(
        np.array([[8, 1, 1, 7, 4, 2], [5, 4, 2, 1, 1, 7]]), **options
    )
    scores = wp.empty((2, 2), **options)
    wp.launch(
        _heldout,
        dim=(2, 2),
        inputs=[held, curves, scale, losses, 3, scores],
        device=device,
    )
    assert_array_equal(scores.numpy(), [[2.5, 5], [1, 5.5]])
