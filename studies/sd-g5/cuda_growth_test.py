"""Manufactured and independent endpoints for isolated four-member boxes."""

import os
from math import exp, pi

import numpy as np
import pytest
from growth import Chamber
from numpy.testing import assert_allclose, assert_array_equal

if os.environ.get("G5_REQUIRE_CUDA") == "1":
    import warp as wp
else:
    wp = pytest.importorskip("warp")

from cuda_growth import _checked, _spacing, _step_size, grow  # noqa: E402

V = 4e-16
CORES = (
    4
    * pi
    * (10e-9) ** 3
    / 3
    * np.array([[1400, 0], [1400, 0], [0, 1800], [0, 1800]])
)
FILM = np.full((1, 4), 1e-21)
GAS = np.array([[1e-6, 4e-7]])


@pytest.fixture(
    scope="module",
    params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)],
)
def device(request):
    """Run the same fixtures on Warp CPU and explicitly on the first GPU."""
    target = request.param
    if target == "cuda:0" and not wp.is_cuda_available():
        if os.environ.get("G5_REQUIRE_CUDA") == "1":
            pytest.fail("Required cuda:0 unavailable")
        pytest.skip("CUDA unavailable")
    print(target, wp.get_device(target).name)
    return target


def test_depletion(device):
    """Twelve e-folds expose stale vapor and wrong volume or lane."""
    residual = GAS[0, 1] * exp(-12)
    loss = V * (GAS[0, 1] - residual)
    expected = np.r_[loss * np.arange(1, 5) / 10, GAS[0, 0], residual, loss, 0]
    errors = []
    for rtol in (1e-8, 1e-9):
        result = grow(
            CORES[None],
            FILM * 0,
            GAS,
            0.24,
            rtol=rtol,
            law="sink",
            device=device,
        )
        y = result.state[0]
        assert_allclose(y, expected, rtol=2e-6, atol=0)
        assert y[4] == GAS[0, 0] and y[5] > 0 and y[7] == 0
        errors.append(abs(y[5] / residual - 1))
    print("relative residual errors", errors)
    assert errors[1] < errors[0]


def test_reversal(device):
    """Count opposing fluxes and a reversal even at zero net member gain."""
    result = grow(CORES[None], FILM, GAS, 1.0, law="reversal", device=device)
    y = result.state[0]
    assert result.attempts[0] > result.accepted[0]
    changes = np.r_[y[:4] - FILM[0], V * (GAS[0, 1] - y[5]), y[6:]]
    assert_allclose(
        changes / 1e-22, [0, -0.5, 0, 0, -0.5, 0.25, 0.75], rtol=0, atol=2e-7
    )


def test_zero_and_rounding(device):
    """Exact zero flux, with independently computed single-step allowances."""
    for law, film, gas in [
        ("zero", FILM, GAS),
        ("wet", FILM * 0, GAS * [1, 0]),
    ]:
        result = grow(CORES[None], film, gas, 1e-6, law=law, device=device)
        assert_array_equal(result.state[0], np.r_[film[0], gas[0], 0, 0])
        assert_array_equal(result.accepted, [1])
        assert_array_equal(
            result.rounding_kg[0],
            [np.spacing(film).sum() / 2, V * (np.spacing(gas[0, 1]) / 2)],
        )


def test_accumulated_rounding(device):
    """Constant reservoirs contribute one half-spacing per accepted step."""
    result = grow(CORES[None], FILM, GAS, 12e-6, law="zero", device=device)
    assert_array_equal(result.accepted, [4])
    expected = [np.spacing(FILM).sum() / 2, V * np.spacing(GAS[0, 1]) / 2]
    assert_array_equal(result.rounding_kg[0], 4 * np.array(expected))


@wp.kernel(enable_backward=False)
def _probe(
    values: wp.array2d(dtype=wp.float64),
    output: wp.array2d(dtype=wp.float64),
):
    p = wp.tid()
    output[p, 0] = _spacing(values[p, 0])
    output[p, 1] = _step_size(values[p, 1], values[p, 2], values[p, 3])


def test_spacing_and_progress(device):
    """Probe signed zero, binade boundaries and unrepresentable half steps."""
    eps = np.spacing(1.0)
    values = np.array(
        [
            [0.0, 1e-6, 2e-6, 3e-6],
            [-0.0, 1.0, eps / 2, 1 + eps],
            [1.0, 1 + eps, eps / 2, 1 + 2 * eps],
            [2.0**-80, 1.0, eps, 1 + 2 * eps],
            [2.0**20, 1.0, 4 * eps, 1 + 2 * eps],
        ]
    )
    out = wp.empty((len(values), 2), dtype=wp.float64, device=device)
    wp.launch(
        _probe,
        dim=len(values),
        inputs=[wp.array(values, dtype=wp.float64, device=device)],
        outputs=[out],
        device=device,
    )
    wp.synchronize_device(device)
    actual = out.numpy()
    assert_array_equal(actual[:, 0], np.spacing(abs(values[:, 0])))
    # Both directions of a round-to-even tie leave no intermediate time.
    assert_array_equal(actual[:, 1], [3e-6 - 1e-6, 0, 0, eps, 2 * eps])


def test_rounded_endpoint(device):
    """Finish a rounded last step exactly once, including after rejections."""
    assert 2e-6 < 3e-6 - 1e-6 and 1e-6 + 2e-6 == 3e-6
    for law, film, gas in [
        ("zero", FILM, GAS),
        ("wet", FILM * 0, GAS * [1, 0]),
    ]:
        result = grow(
            CORES[None], film, gas, 3e-6, law=law, max_attempts=2, device=device
        )
        assert_array_equal(result.accepted, [2])
        assert_array_equal(result.state[0], np.r_[film[0], gas[0], 0, 0])


@pytest.mark.parametrize("duration", [1e-6, 5.25e-6])
def test_wet_short_interval(device, duration):
    """The first 1 µs trial must be rejected even when it spans the call."""
    result = grow(CORES[None], FILM, GAS, duration, device=device)
    assert result.attempts[0] > result.accepted[0] > 0
    target = Chamber(CORES, V, 1).grow(FILM[0], GAS[0], duration, rtol=1e-11)
    assert_allclose(
        _metrics(result.state[0], FILM[0], GAS[0]),
        _metrics(target, FILM[0], GAS[0]),
        rtol=0,
        atol=2e-6 * target[6:].sum(),
    )


def _metrics(state, film, gas):
    gain = (state[:4] - film).sum()
    loss = V * (gas[1] - state[5])
    return np.r_[state[:4], V * state[5], gain, loss, state[6:]]


def test_wet_precision(device):
    """Rounding molar masses or transition coefficients to fp32 fails here."""
    rhs = Chamber(CORES, V, 1).rhs
    start = np.r_[FILM[0], GAS[0], 0, 0]
    h = 1e-8
    k1 = rhs(0, start)
    k2 = rhs(h / 2, start + h * k1 / 2)
    k3 = rhs(3 * h / 4, start + 3 * h * k2 / 4)
    expected = h * (2 * k1 + 3 * k2 + 4 * k3) / 9
    result = grow(CORES[None], FILM, GAS, h, device=device)
    assert_array_equal(result.accepted, [1])
    assert_allclose(result.state[0, 6:], expected[6:], rtol=2e-13, atol=0)


def test_wet_endpoints(device):
    """Compare both schedules and tighter growth against a tiny CPU oracle."""
    cores = np.stack((CORES, CORES[::-1]))
    film = np.vstack((FILM, FILM * [0.3, 1.4, 0.8, 1.1]))
    gas = np.vstack((GAS, [2e-6, 0]))
    baseline = grow(cores, film, gas, 0.24, device=device)
    # The clock-only refinement has the same growth inputs. A fresh call
    # must reproduce the baseline without retaining any previous transfers.
    replay = grow(cores, film, gas, 0.24, device=device)
    assert_array_equal(replay.state, baseline.state)
    assert_array_equal(replay.accepted, baseline.accepted)
    tighter = grow(cores, film, gas, 0.24, rtol=1e-9, device=device)
    first = grow(cores, film, gas, 0.12, device=device).state
    split = grow(cores, first[:, :4], first[:, 4:6], 0.12, device=device).state
    split[:, 6:] += first[:, 6:]
    print(
        "wet endpoints",
        baseline.state,
        baseline.rounding_kg,
        baseline.accepted,
        baseline.attempts,
    )
    for p in range(2):
        target = Chamber(cores[p], V, 1).grow(film[p], gas[p], 0.24, rtol=1e-11)
        assert (target[6:] > 0).all()
        expected = _metrics(target, film[p], gas[p])
        gross = target[6:].sum()
        measured = []
        for state in (baseline.state, tighter.state, split):
            assert state[p, 4] == gas[p, 0]
            measured.append(_metrics(state[p], film[p], gas[p]))
            assert_allclose(measured[-1], expected, rtol=0, atol=2e-6 * gross)
        print(
            "max error / gross",
            np.max(abs(measured - expected), axis=1) / gross,
        )
        assert np.max(np.ptp(measured, axis=0)) <= 2e-6 * gross
    # Changing only core composition must be visible in the individual films.
    swapped = grow(cores[::-1], film, gas, 0.24, device=device)
    assert abs(swapped.state[0, 0] - baseline.state[0, 0]) > 1e-23


def test_batch_isolation_and_lanes(device):
    """Check a tail lane, batch order, gas mapping and input ownership."""
    cores = np.repeat(CORES[None], 33, axis=0)
    cores[2::3] = CORES[::-1]
    film = np.repeat(FILM, 33, axis=0)
    gas = GAS * np.linspace(0.5, 1.5, 33)[:, None]
    inputs = [x.copy() for x in (cores, film, gas)]
    result = grow(cores, film, gas, 0.01, device=device)
    reverse = grow(
        cores[::-1],
        film[::-1],
        gas[::-1, ::-1],
        0.01,
        vapor_lane=0,
        device=device,
    )
    for row in range(len(cores)):
        single = grow(
            cores[[row]], film[[row]], gas[[row]], 0.01, device=device
        )
        assert_array_equal(result.state[row], single.state[0])
    assert_array_equal(
        result.state, reverse.state[::-1, [0, 1, 2, 3, 5, 4, 6, 7]]
    )
    assert_array_equal(result.state[:, 4], gas[:, 0])
    assert len(np.unique(result.state[:, 5])) == 33
    for original, current in zip(inputs, (cores, film, gas), strict=True):
        assert_array_equal(original, current)


def test_refuse_partial_batch(device):
    """Refuse invalid trials, exhausted solves and lost reservoir debits."""
    with pytest.raises(ArithmeticError, match="Box 1: invalid trial"):
        grow(
            np.stack([CORES, CORES]),
            np.vstack([FILM, FILM * 0]),
            np.vstack([GAS, GAS]),
            0.24,
            law="reversal",
            device=device,
        )
    with pytest.raises(ArithmeticError, match="invalid trial"):
        grow(CORES[None] * 1e-30, FILM * 0, GAS, 0.24, device=device)
    with pytest.raises(ArithmeticError, match="invalid trial"):
        grow(CORES[None], FILM, GAS * 0, 0.24, law="reversal", device=device)
    with pytest.raises(
        ArithmeticError, match=r"Box 0: budget \(0 accepted, 1 attempts\)"
    ):
        grow(CORES[None], FILM, GAS, 1e-6, law="lost_debit", device=device)
    with pytest.raises(ArithmeticError, match="Unresolved exchange budget"):
        grow(CORES[None], FILM, GAS, 1e-21, law="sink", device=device)
    with pytest.raises(ArithmeticError, match="step limit"):
        grow(CORES[None], FILM, GAS, 0.24, max_attempts=1, device=device)


def test_missing_launch(device, monkeypatch):
    """Refuse partial and complete no-ops even when the law is zero."""
    launch = wp.launch

    def only_first(*args, **kwargs):
        kwargs["dim"] = 1
        return launch(*args, **kwargs)

    monkeypatch.setattr(wp, "launch", only_first)
    with pytest.raises(ArithmeticError, match="Box 1: missing launch"):
        grow(
            np.stack([CORES, CORES]),
            np.vstack([FILM, FILM]),
            np.vstack([GAS, GAS]),
            0.24,
            law="zero",
            device=device,
        )
    monkeypatch.setattr(wp, "launch", lambda *args, **kwargs: None)
    with pytest.raises(ArithmeticError, match="missing launch"):
        grow(CORES[None], FILM, GAS, 0.24, law="zero", device=device)


@pytest.mark.parametrize(
    "value", [True, np.bool_(True), [0.1], np.array([0.1]), np.array(0.1)]
)
def test_invalid_controls(value, monkeypatch):
    """Reject booleans and arrays before launching the solver."""
    monkeypatch.setattr(wp, "launch", lambda *a, **kw: pytest.fail("launched"))
    with pytest.raises(ValueError, match="scalar"):
        grow(CORES[None], FILM, GAS, value)
    with pytest.raises(ValueError, match="scalar"):
        grow(CORES[None], FILM, GAS, 0.24, rtol=value)


def test_faults():
    """Reject missing debits even inside rounding, wrong lanes and NaNs."""
    with pytest.raises(ValueError, match="lane"):
        grow(CORES[None], FILM, GAS, 0.24, vapor_lane=2)
    counts = np.array([[1, 1, 1]])
    gas_rounding = V * np.spacing(GAS[0, 1]) / 2
    film_rounding = np.spacing(FILM).sum() / 2
    output = np.r_[
        FILM[0], GAS[0], gas_rounding, 0, film_rounding, gas_rounding
    ][None]
    with pytest.raises(ArithmeticError, match="Incomplete batch"):
        _checked(output, counts[:0], FILM, GAS, 1, 1)
    for column in (0, 5):
        bad = output.copy()
        bad[0, column] += np.spacing(bad[0, column]) * (
            1 if column == 0 else -1
        )
        with pytest.raises(ArithmeticError, match="budget"):
            _checked(bad, counts, FILM, GAS, 1, 1)
    output[0, 4] /= 2
    with pytest.raises(ArithmeticError, match="inert"):
        _checked(output, counts, FILM, GAS, 1, 1)
    output[0, 6] = np.nan
    with pytest.raises(ArithmeticError, match="Invalid result"):
        _checked(output, counts, FILM, GAS, 1, 1)


def test_gross_budget():
    """Bracket the relative allowance even with correctly signed phases."""
    loss = V * GAS[0, 1]
    end = np.r_[FILM[0] + loss / 4, GAS[0, 0], 0, loss, 0, 0, 0][None]
    counts = np.array([[1, 1, 1]])
    for column in (0, 5):
        scale = 1 if column == 0 else V
        bad = end.copy()
        bad[0, column] += 0.5e-9 * loss / scale
        _checked(bad, counts, FILM, GAS, 1, 1)
        bad[0, column] += 1.5e-9 * loss / scale
        with pytest.raises(ArithmeticError, match="budget"):
            _checked(bad, counts, FILM, GAS, 1, 1)
