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


def _odd_matching(second_h):
    # First merge 0 and 2. The second permutation leaves product 2
    # unpaired after deleting empty slot 0. Both second tickets exceed p.
    draws = np.array([[ONE[0, 0], [1, 0, 3, 2, 0.9, 0.8]]])
    batch = c.Batch(draws)
    batch.collision(H, 0, 0)
    batch.collision(second_h, 1, 1)
    return batch.finish(2)


def _three_rates():
    initial = np.column_stack((UNIT * TAGS, FILM))
    initial[2] += initial[0]
    return np.array(
        [
            3 * brownian(0, initial[i], initial[j]) / VOLUME
            for i, j in ((1, 3), (1, 2), (2, 3))
        ]
    )


def test_odd_matching(cuda):
    """Use factor three for the sole selected pair and bound all three."""
    row = _odd_matching(H)
    probabilities = H * _three_rates()
    assert probabilities[0] < probabilities.max()
    assert_allclose(
        row["record"][0, 1],
        [probabilities.max(), probabilities[0], 0],
        rtol=3e-14,
    )
    c.audit(**row)
    # Both tickets reject, so checking only the number of hits cannot
    # distinguish the spare slot from the selected slot.
    row["record"][0, 1, 1:] = row["record"][0, 1, 1:][::-1]
    with pytest.raises(ArithmeticError, match="spare ticket"):
        c.audit(**row)


def test_unsafe_unmatched_pair(cuda):
    """Reject even when only a pair outside the matching exceeds 0.25."""
    h = 0.0155
    selected, unmatched, other = h * _three_rates()
    assert selected < 0.25 and other < 0.25 < unmatched
    row = _odd_matching(h)
    assert_array_equal(row["done"], [1])
    assert not row["record"][0, 1].any()
    with pytest.raises(ArithmeticError, match="Missing stage"):
        c.audit(**row)


@pytest.mark.parametrize("swap", [(0, 2), (1, 3)])
def test_wrong_surviving_slot(cuda, swap):
    """Reject relocation to the donor and an A/B swap at constant counts."""
    batch = c.Batch(ONE)
    batch.collision(H, 0, 0)
    row = batch.finish(1)
    c.audit(**row)
    for field in ("mass", "weight"):
        row[field][0, list(swap)] = row[field][0, list(reversed(swap))]
    with pytest.raises(ArithmeticError, match="survivor or core"):
        c.audit(**row)


def test_closed_failure(tmp_path):
    """Even a matching digest in a replacement ledger grants no price."""
    import hashlib
    import json

    import candidate_timing as t

    data = b"plain text"
    (tmp_path / "000.npz").write_bytes(data)
    rows = [
        dict(attempt=0, cycles=1, passes=1, calls=[]),
        dict(returned=0, sha256=hashlib.sha256(data).hexdigest()),
        dict(closed=0, seconds=-1),
        dict(failure="injected"),
        dict(complete=True),
    ]
    (tmp_path / "ledger.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in rows)
    )
    with pytest.raises(ValueError, match="published refusal"):
        t.verify_refusal(tmp_path)
    with pytest.raises(ValueError, match="Changed archive"):
        t._verify_archive(tmp_path, dict(returned=0, sha256="0" * 64))
    with pytest.raises(ValueError):
        t._verify_archive(tmp_path, rows[1])


def test_unequal_selected_rates(cuda):
    """Only the second pair wins when its ticket lies between the rates."""
    ticket = 0.028288023336068512
    draws = np.array([[[2, 3, 0, 1, 0.99, ticket]]])
    batch = c.Batch(draws)
    batch.collision(H, 0, 0)
    result = batch.finish(1)
    initial = np.column_stack((UNIT * TAGS, FILM))
    bb, aa = [
        3 * brownian(0, initial[i], initial[i + 1]) * H / VOLUME for i in (2, 0)
    ]
    assert bb < ticket < aa
    assert_allclose(result["record"][0, 0, 1:], [bb, aa], rtol=3e-14)
    assert_array_equal(result["weight"], [[0, 1, 1, 1]])
    initial[1] += initial[0]
    initial[0] = 0
    assert_array_equal(result["mass"][0], initial)
    c.audit(**result)


def test_io_schedule():
    """Translate IDs without changing pass sharing or the 128+13 split."""
    import candidate_io as io
    import candidate_timing as t

    assert len({io.FIT, io.CHECK, io.WARM, t.FIT, t.CHECK, t.WARM}) == 6
    for old, new in zip(t.matrix(), io.matrix(), strict=True):
        assert (new.cell, new.group, new.rep) == (old.cell, old.group, old.rep)
        assert new.prefix == {"warm": io.WARM, "fit": io.FIT}.get(
            new.group, io.CHECK
        )
        assert new.first == old.first + 20_000_000
        assert new.size == old.size
        assert io.CONTROL < new.first < new.ids.stop <= 140_000_000


@pytest.mark.parametrize("done", [[], [5], [5, 5, 5], [[5], [5]], [4, 4]])
def test_io_receipts(done):
    """Even mutually consistent shortened arrays must fail the planned size."""
    import candidate_io as io

    result = dict(done=np.array(done), stages=np.array(5))
    with pytest.raises(ArithmeticError, match="stage count"):
        io.check_stages(result, 2, 5)
    result.update(done=np.array([4, 4]), stages=np.array(4))
    with pytest.raises(ArithmeticError, match="stage count"):
        io.check_stages(result, 2, 5)


@pytest.mark.parametrize("fault", [False, True])
def test_io_stops(tmp_path, monkeypatch, fault):
    """Retain all misses but never continue through a correctness fault."""
    import json

    import candidate_io as io

    def dispatch(stream, index, call):
        if index == 75 and fault:
            raise ArithmeticError("injected")
        return (40_000_000 if index in (74, 146) else 10_000_000), [1, 1, 0, 0]

    monkeypatch.setenv("G5_REQUIRE_CUDA", "1")
    monkeypatch.setattr(io, "_resources", lambda *args: {})
    monkeypatch.setattr(io, "_dispatch", dispatch)
    output = tmp_path / "new"
    if fault:
        with pytest.raises(ArithmeticError, match="injected"):
            io.measure(output)
    else:
        io.measure(output)
    rows = list(
        map(json.loads, (output / "ledger.jsonl").read_text().splitlines())
    )
    if fault:
        assert "injected" in rows[-2]["failure"]
        assert not any("complete" in row for row in rows)
    else:
        assert rows[-2] == dict(
            complete=True, misses=3, extrapolation_rejected=True
        )
        misses = [row for row in rows if row.get("miss")]
        assert [row["group"] for row in misses] == ["full", "tail", "pair"]
        assert [row["limit"] for row in misses] == [30_000_000] * 2 + [
            60_000_000
        ]
    with pytest.raises(FileExistsError):
        io.measure(output)


def test_split_archive(tmp_path):
    """Preserve archive contents, including scalar dtype and exclusive creation."""
    from candidate_archive import archive
    from candidate_timing import _archive

    data = dict(ids=np.arange(4), stages=np.array(640))
    path = tmp_path / "split.npz"
    digest, ns = archive(path, data)
    assert digest == _archive(tmp_path / "prior.npz", data)
    assert set(ns) == {"write", "read", "digest", "decode", "compare"}
    assert min(ns.values()) >= 0
    with pytest.raises(FileExistsError):
        archive(path, data)
