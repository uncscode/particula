"""Independent small checks for the timing prototype only."""

import os
from itertools import product

import numpy as np
import pytest
from coupled import brownian
from growth import wet_flux
from numpy.testing import assert_allclose, assert_array_equal
from pilot import END, FILM, GAS, TAGS, UNIT, VOLUME

if os.environ.get("G5_REQUIRE_CUDA") == "1":
    import warp as wp
else:
    wp = pytest.importorskip("warp")

import candidate_cuda as c  # noqa: E402

H = END / 128
FIXTURE = 0x47354146
ONE = np.array([[[0, 2, 1, 3, 0, 0.999]]])


@pytest.fixture
def cuda():
    """Never substitute CPU for the requested device."""
    if not wp.is_cuda_available():
        if os.environ.get("G5_REQUIRE_CUDA") == "1":
            pytest.fail("Required CUDA missing")
        pytest.skip("CUDA unavailable")
    assert wp.get_device(c.DEVICE).is_cuda


def test_plan():
    """Preserve the unsplit exposure, fixed other process and stream prefix."""
    for order, level, variant in product(c.ORDERS, c.LEVELS, c.VARIANTS):
        n, calls = c.schedule(order, level, variant)
        assert n == level * (1 + (variant == "cycle"))
        for op, refine in (("C", "collision"), ("G", "growth")):
            durations = [h for code, h in calls if code == op]
            count = order.count(op) * (1 + (variant == refine))
            assert durations == [END / n / count] * count
    ids = [110000002, 110000003]
    assert_array_equal(
        c.tickets(FIXTURE, ids, 128),
        c.tickets(FIXTURE, ids[::-1], 256)[::-1, :128],
    )
    with pytest.raises(ValueError, match="Duplicate"):
        c.tickets(FIXTURE, ids * 2, 32)
    with pytest.raises(ValueError, match="exposure"):
        c.run(np.empty((1, 128, 6)), 128, (("G", H), ("C", H), ("G", H)))


def _growth(cores, film):
    gas = GAS[1]
    gross = np.zeros(2)
    for _ in range(4):
        change = wet_flux(0, cores, film, gas) * H / 4
        gross += [change.clip(min=0).sum(), -change.clip(max=0).sum()]
        gas -= change.sum() / VOLUME
        film = film + change
    return film, gas, gross


def test_growth(cuda):
    """Compare four independent explicit substeps and a zero kernel."""
    film, gas, gross = _growth(UNIT * TAGS, np.array(FILM))
    batch = c.Batch(ONE[:, :0])
    batch.growth(H, 0)
    standalone = batch.finish(4)
    c.audit(**standalone)
    assert_allclose(standalone["mass"][0, :, 2], film, rtol=2e-14)
    assert_allclose(standalone["gas"][0, 1], gas, rtol=2e-14)
    assert_allclose(standalone["gross"][0], gross, rtol=2e-13)
    batch = c.Batch(ONE)
    batch.growth(H, 0)
    assert_array_equal(batch.draws.numpy(), ONE)
    batch.collision(H, 0, 4, zero=True)
    control = batch.finish(5)
    for field in ("mass", "weight", "gross", "gas"):
        assert_array_equal(standalone[field], control[field])
    assert_array_equal(control["done"], [5])
    assert not control["record"].any()


def test_merge(cuda):
    """An A+B product gets one film update and its freed slot gets none."""
    batch = c.Batch(ONE)
    batch.collision(H, 0, 0)
    row = batch.finish(1)
    c.audit(**row)
    assert_array_equal(row["weight"], [[0, 1, 1, 1]])
    initial = np.column_stack((UNIT * TAGS, FILM))
    expected = initial.copy()
    expected[2] += initial[0]
    expected[0] = 0
    assert_array_equal(row["mass"][0], expected)
    assert_array_equal(row["gas"], [GAS])
    assert not row["gross"].any()
    batch.growth(H, 1, zero=True)
    control = batch.finish(5)
    c.audit(**control)
    for field in ("mass", "weight", "gross", "gas"):
        assert_array_equal(row[field], control[field])
    batch.growth(H, 5)
    final = batch.finish(9)
    c.audit(**final)
    film, gas, gross = _growth(expected[1:, :2], expected[1:, 2])
    assert_allclose(final["mass"][0, 1:, 2], film, rtol=2e-14)
    assert_allclose(final["gas"][0, 1], gas, rtol=2e-14)
    assert_allclose(final["gross"][0], gross, rtol=2e-13)


def test_refresh(cuda):
    """Measure a changed wet rate and reject equality with the ticket."""
    batch = c.Batch(ONE)
    batch.growth(H, 0)
    batch.collision(H, 0, 4)
    row = batch.finish(5)
    c.audit(**row)
    film, _, _ = _growth(UNIT * TAGS, np.array(FILM))
    wet = np.column_stack((UNIT * TAGS, film))
    p = 3 * brownian(0, wet[0], wet[2]) * H / VOLUME
    assert_allclose(row["record"][0, 0, 1], p, rtol=3e-14)
    boundary = ONE.copy()
    boundary[0, 0, 4] = row["record"][0, 0, 1]
    batch = c.Batch(boundary)
    batch.growth(H, 0)
    batch.collision(H, 0, 4)
    assert_array_equal(batch.finish(5)["weight"], np.ones((1, 4)))


@pytest.mark.parametrize(
    "kernel", [c._match, c._proposal, c._apply, c._exchange]
)
def test_omission(cuda, monkeypatch, kernel):
    """Silently skip one intermediate launch, keeping caller tickets intact."""
    launch = wp.launch
    seen = 0

    def omit(which, *args, **kwargs):
        nonlocal seen
        if which is kernel:
            seen += 1
            if seen == 2:
                return
        return launch(which, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", omit)
    draws = np.tile(ONE, (2, 128, 1))
    with pytest.raises(ArithmeticError, match="Missing stage"):
        c.run(draws, *c.schedule("GC", 128, "base"))
    assert_array_equal(draws, np.tile(ONE, (2, 128, 1)))


def test_refusals(cuda):
    """Reject unsafe admission, bad tickets, late damage and path omissions."""
    with pytest.raises(ValueError, match="tickets"):
        c.Batch(ONE + 1)
    batch = c.Batch(ONE)
    batch.collision(1.0, 0, 0)
    with pytest.raises(ArithmeticError):
        c.audit(**batch.finish(1))
    batch = c.Batch(np.tile(ONE, (2, 1, 1)))
    batch.growth(H, 0)
    batch.collision(H, 0, 4)
    for name in ("gross", "gas", "weight", "done", "mass"):
        row = batch.finish(5)
        row[name].reshape(2, -1)[-1, 0] += 1
        with pytest.raises((ArithmeticError, ValueError)):
            c.audit(**row)


@pytest.mark.parametrize("order", c.ORDERS)
def test_cycle(cuda, order):
    """Check complete paths and the sole endpoint under lane reordering."""
    ids = [110000000, 110000001]
    draws = c.tickets(FIXTURE, ids, 128)
    plan = c.schedule(order, 128, "base")
    row = c.run(draws, *plan)
    assert row["time_s"] == END
    assert_array_equal(
        row["metrics"], c.run(draws[::-1].copy(), *plan)["metrics"][::-1]
    )


def test_predictions():
    """Keep 141-path checks out of the fit, including an isolated tail miss."""
    import candidate_timing as t

    fits = [0.03, 0.04, 0.05]
    assert t.prediction(fits, [0.09], [0.10]) == 0.11
    with pytest.raises(ArithmeticError, match="tail miss"):
        t.prediction(fits, [0.01], [0.12])
    with pytest.raises(ArithmeticError, match="full miss"):
        t.prediction(fits, [0.12])
    with pytest.raises(ValueError, match="Incomplete"):
        t.prediction(fits[:2])


def test_streams():
    """Allow pairing only within the same cell, group and repetition."""
    import candidate_timing as t

    allocations = {}
    assert len({t.CHECK, t.FIT, t.WARM, FIXTURE}) == 4
    for call in t.matrix():
        group = (call.group, call.rep, *call.cell[:2], call.prefix)
        for key in call.ids:
            assert 111000000 <= key < 120000000
            assert allocations.setdefault(key, group) == group
    assert len(allocations) == 8 + 6 * 3 * (128 + 141)


def test_fixture_archive(cuda, tmp_path):
    """Exercise the largest stage count on two fixture IDs with a fresh archive."""
    import candidate_timing as t

    ids = (110000004, 110000005)
    draws = c.tickets(FIXTURE, ids, 512)
    result = c.run(draws, *c.schedule("GCG", 256, "cycle"))
    path = tmp_path / "fixture.npz"
    assert len(t._archive(path, result)) == 64
    assert result["stages"] == 512 * 9
    with pytest.raises(FileExistsError):
        t._archive(path, result)
