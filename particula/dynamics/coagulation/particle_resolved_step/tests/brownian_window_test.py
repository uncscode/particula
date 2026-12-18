"""Tiny CPU checks for the private finite Brownian window."""

import hashlib
import sys
from dataclasses import replace
from math import pi

import numpy as np
import pytest
from particula.dynamics.coagulation.particle_resolved_step import (
    _brownian_window as window,
)
from particula.particles.particle_data import ParticleData


def _box():
    """Create the smallest measured slot layout."""
    mass = 4 * pi / 3 * 1400 * (10e-9) ** 3
    tags = np.zeros((1, 2048, 2))
    tags[0, ::2, 0] = mass
    tags[0, 1::2, 1] = 8 * mass
    return ParticleData(
        masses=tags,
        charge=np.zeros((1, 2048)),
        population=np.full((1, 2048), 4.0),
        density=np.full(2, 1400.0),
        volume=np.array([8192 / 1e13]),
        distribution_type="particle_resolved",
    )


def _start(x, **changes):
    controls = dict(
        box_id=0,
        backend="numpy",
        sampler="pcg64",
        time_step=1.25,
        temperature=293.0,
        pressure=101325.0,
    )
    return window._start(x, **(controls | changes))


def test_reject_unsupported_controls():
    """Check the initial fingerprint before any matching."""
    x = _box()
    for changes in (
        dict(box_id=True),
        dict(box_id=-1),
        dict(box_id=2**32),
        dict(time_step=2.5),
        dict(time_step=np.array(1.25)),
        dict(temperature=293.15),
        dict(pressure=1.0),
        dict(backend="automatic"),
    ):
        with pytest.raises((ValueError, TypeError)):
            _start(x, **changes)
    for name in ("volume", "density", "masses", "charge", "population"):
        y = _box()
        arr = getattr(y, name)
        arr.flat[0] = np.nextafter(arr.flat[0], np.inf)
        with pytest.raises(ValueError):
            _start(y)
    x.masses[0, [0, 1]] = x.masses[0, [1, 0]]
    with pytest.raises(ValueError, match="initial Brownian"):
        _start(x)


def test_noncanonical_zeros():
    """Reject negative zero before any byte-sensitive state is saved."""
    for name, index in (("masses", (0, 0, 1)), ("charge", (0, 0))):
        x = _box()
        getattr(x, name)[index] = -0.0
        with pytest.raises(ValueError, match="positive zeros"):
            _start(x)


def test_runtime_and_no_op(monkeypatch):
    """No automatic fallbacks or silent changes of stream identity."""
    assert window._advance(()) == ()
    monkeypatch.setattr(np, "__version__", "different")
    with pytest.raises(ValueError, match="explicit numpy"):
        _start(_box(), backend="automatic")
    with pytest.raises(ValueError, match="permutation runtime"):
        _start(_box())


def test_checkpoint_is_detached_and_cannot_reset(monkeypatch):
    """A single CPU pass consumes only the copy and its private stream."""
    # Exercise checkpoint logic on the local runtime without claiming
    # parity of the permutation stream across NumPy versions.
    monkeypatch.setattr(window, "_runtime", lambda backend: None)
    x = _box()
    expected = _start(_box())

    def change_source(backend):
        x.masses[0, [0, 1]] = x.masses[0, [1, 0]]

    with monkeypatch.context() as m:
        m.setattr(window, "_runtime", change_source)
        initial = _start(x)
    assert initial == expected
    x.population.fill(0)
    initial.snapshot().masses.fill(0)
    assert initial == _start(_box())
    with pytest.raises(ValueError, match="duplicate"):
        window._advance((initial, initial))
    (result,) = window._advance((initial,))
    live = result.window
    assert live.time == 1.25 and initial.time == 0
    assert live.stream != initial.stream
    assert (
        result.data[:, 2].sum() == 8192 - live.snapshot().population.sum() > 0
    )
    with pytest.raises(ValueError, match="initial Brownian"):
        _start(live.snapshot())
    for change in (
        dict(completed=0),
        dict(stream=initial.stream),
        dict(box_id=42),
        dict(passes=64),
        dict(masses=initial.masses),
        dict(backend="cuda:0"),
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            window._advance((replace(live, **change),))


@pytest.mark.skipif(
    sys.version_info[:3] != (3, 12, 12)
    or sys.byteorder != "little"
    or np.__version__ != "2.3.4"
    or np.dtype(np.intp).itemsize != 8,
    reason="exact G2 permutation runtime required",
)
def test_pinned_payload():
    """Compare the exact first-pass bytes only on the archived runtime."""
    (result,) = window._advance((_start(_box()),))
    live = result.window
    # Archived ID 0, weight 4, 32 passes. Include slot order and holes.
    y = live.snapshot()
    sha = hashlib.sha256()
    for arr in (y.population, y.masses, y.charge, y.volume, y.density):
        sha.update(str((arr.shape, arr.dtype)).encode())
        sha.update(arr.tobytes())
    assert sha.hexdigest() == (
        "14f5d8acec28392c7bc50ca88cd191747dea7c0afafe5964c3692103f574816f"
    )


def test_supplied_brownian_rate_and_threshold():
    """Check an A–B pair against the independent G2 finite-box kernel."""
    initial = _start(_box(), sampler="supplied")
    order = np.arange(2048, dtype=np.intp)
    tickets = np.full(1024, 0.99)
    control = window._step(initial, (order, tickets))
    k, p, _ = control.data[0]
    # finite_box.kernel(1, 8), and the grouped bound captured before G3.
    expected_k = 2.945085984793428e-15
    expected_p = 2047 * expected_k * 4 / 8.192e-10 * 1.25
    assert k == pytest.approx(expected_k, rel=1e-12, abs=0)
    assert p == pytest.approx(expected_p, rel=1e-12, abs=0)
    assert control.bound == pytest.approx(
        0.036795599431592954, rel=1e-12, abs=0
    )
    # Test adjacent tickets relative to this runtime's rounding of p.
    tickets[:3] = np.nextafter(p, 0.0), p, np.nextafter(p, 1.0)
    out = window._step(initial, (order, tickets))
    np.testing.assert_array_equal(out.data[:3, 1], [p, p, p])
    np.testing.assert_array_equal(out.data[:3, 2], [4, 0, 0])


def test_supplied_continuation(monkeypatch):
    """Exercise a portable tie split and unequal collection without RNG."""
    initial = _start(_box(), sampler="supplied")
    order = np.arange(2048, dtype=np.intp)
    tickets = np.full(1024, 0.99)
    tickets[0] = 0.0
    first = window._step(initial, (order, tickets))
    assert first.window.time == 1.25
    assert first.window.stream == b""
    expected = _box()
    mass = expected.masses[0, 0, 0]
    expected.population[0, :2] = 2
    expected.masses[0, :2] = [mass, 8 * mass]
    assert first.window.counts == expected.population.tobytes()
    assert first.window.masses == expected.masses.tobytes()
    np.testing.assert_array_equal(first.data[:, 2], [4] + [0] * 1023)

    # Collect two A monomers from slot 2 into the two AB members of 0.
    order[:3] = [2, 0, 1]
    second = window._step(first.window, (order, tickets))
    expected.population[0, 2] = 2
    expected.masses[0, 0, 0] = 2 * mass
    assert second.window.counts == expected.population.tobytes()
    assert second.window.masses == expected.masses.tobytes()
    assert second.window.time == 2.5
    assert second.window == window._step(first.window, (order, tickets)).window
    order.fill(0)
    tickets.fill(np.nan)
    np.testing.assert_array_equal(second.pairs[0], [2, 0])
    assert second.tickets[0] == 0
    np.testing.assert_array_equal(first.pairs[0], [0, 1])
    with pytest.raises(ValueError, match="checkpoint"):
        window._advance((first.window,))
    monkeypatch.setattr(np, "__version__", "other")
    with pytest.raises(ValueError, match="checkpoint"):
        window._step(first.window, (order, tickets))


def test_no_collection_still_advances_clock():
    """A byte-identical snapshot must not start a new window."""
    original = _start(_box(), sampler="supplied")
    schedule = np.arange(2048, dtype=np.intp), np.full(1024, 0.99)
    after = window._step(original, schedule).window
    assert after.time == 1.25
    assert (after.counts, after.masses) == (original.counts, original.masses)
    for state in (after.snapshot(), after.snapshot().copy()):
        for sampler in ("pcg64", "supplied"):
            with pytest.raises(ValueError, match="snapshot"):
                _start(state, sampler=sampler)


def test_schedule_rejection():
    """Reject non-permutations, invalid tickets and unsupported selectors."""
    with pytest.raises(ValueError, match="sampler"):
        _start(_box(), sampler="auto")
    with pytest.raises(ValueError, match="require numpy"):
        _start(_box(), backend="cuda:0", sampler="supplied")
    initial = _start(_box(), sampler="supplied")
    order = np.arange(2048, dtype=np.intp)
    tickets = np.zeros(1024)
    for bad in (order[:-1], order * 0, order + 1):
        with pytest.raises(ValueError):
            window._step(initial, (bad, tickets))
    for bad_ticket in (-1.0, 1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="tickets"):
            window._step(initial, (order, np.full(1024, bad_ticket)))
    with pytest.raises(TypeError):
        window._step(initial, (order.astype(float), tickets))
    assert initial == _start(_box(), sampler="supplied")


def test_inventory_bound_to_each_checkpoint(monkeypatch):
    """Preserve validated totals, even when the next step or a copy fails."""
    start = _start(_box(), sampler="supplied")
    order = np.arange(2048, dtype=np.intp)
    tickets = np.full(1024, 0.99)
    tickets[0] = 0
    first = window._step(start, (order, tickets)).window
    assert start.totals.members == 8192
    assert first.totals.members == 8188
    totals = first.totals
    detached = totals.inventory()
    detached.species.fill(0)
    for change in (
        totals._replace(members=8192),
        totals._replace(species=(0.0, totals.species[1])),
        totals._replace(volume=0.0),
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            window._step(replace(first, totals=change), (order, tickets))

    apply = window._numpy_pass

    def corrupt(state, *args):
        data = apply(state, *args)
        # A small species gain passes the looser cumulative tolerance.
        state.masses[0, :, 0] *= 1 + 1e-13
        return data

    with monkeypatch.context() as patch:
        patch.setattr(window, "_numpy_pass", corrupt)
        with pytest.raises(ArithmeticError, match="species"):
            window._step(first, (order, tickets))
    retry = window._step(first, (order, tickets)).window
    assert retry.totals.members == 8186
    for current in (start, first, retry):
        expected = window.sd._preflight(current.snapshot(), False, None)
        assert current.totals == window._Totals.freeze(expected)


def test_reject_mixed_laws_before_draw(monkeypatch):
    """An incompatible second box must prevent the first draw."""
    monkeypatch.setattr(window, "_runtime", lambda backend: None)
    pinned = _start(_box())
    supplied = _start(_box(), box_id=1, sampler="supplied")
    with pytest.raises(ValueError, match="checkpoint"):
        window._step(pinned, (np.arange(2048), np.zeros(1024)))
    monkeypatch.setattr(window, "_step", lambda _: pytest.fail("early draw"))
    with pytest.raises(ValueError, match="checkpoint"):
        window._advance((pinned, supplied))
