"""CPU diagnostics on prescribed radii, independent of the growth solver."""

from dataclasses import replace

import numpy as np
import pytest
from particula.dynamics._parcel_events import ActivationEvent, observe
from particula.particles.properties.kappa_kohler import (
    get_kappa_kohler_critical_dry_diameter,
)
from particula.util.constants import GAS_CONSTANT


def _row(wet, **overrides):
    """Return one occupied row with equal cores and distinct counts."""
    row = dict(
        cell_id=47,
        class_id=np.arange(5, 5 + len(wet), dtype=np.int64),
        counts=np.arange(3, 3 + len(wet), dtype=np.float64),
        dry_mass=0.25,
        dry=np.full(len(wet), 50e-9),
        wet=np.array(wet, dtype=np.float64),
        temperature=292.0,
        kappa=0.6,
    )
    return row | overrides


def _critical() -> float:
    """Use the returned binary64 peak to create an exact equality sample."""
    return observe(None, 0.0, **_row([50e-9]))[1].critical_radius[0]


@pytest.mark.parametrize("temperature", [273.15, 300.0, 308.15])
@pytest.mark.parametrize("kappa", [0.0001, 0.6, 2.0])
def test_full_equilibrium(temperature, kappa):
    """Check stationarity and the inverse diameter for warm liquid water."""
    dry = np.array([3e-9, 50e-9, 300e-9])
    _, sample, _ = observe(
        None, 0.0, **_row(dry, dry=dry, temperature=temperature, kappa=kappa)
    )
    radius = np.array(sample.critical_radius)
    kelvin = 2 * 0.072 * 0.01801528 / (1000 * GAS_CONSTANT * temperature)
    water = radius**3 - dry**3
    ratio = water / (water + kappa * dry**3) * np.exp(kelvin / radius)
    np.testing.assert_allclose(
        kelvin * water * (water + kappa * dry**3),
        3 * kappa * dry**3 * radius**4,
        atol=0,
        rtol=5e-14,
    )
    np.testing.assert_allclose(
        1 + np.array(sample.critical_supersaturation),
        ratio,
        atol=0,
        rtol=1e-15,
    )
    diameter = get_kappa_kohler_critical_dry_diameter(
        kappa, 1 + np.array(sample.critical_supersaturation), 2 * kelvin
    )
    np.testing.assert_allclose(diameter, 2 * dry, atol=0, rtol=2e-12)


@pytest.mark.parametrize("scale,first", [(8.0, False), (12.0, True)])
def test_high_kappa_global_maximum(scale, first):
    """At two local peaks, the higher branch depends on core size."""
    kelvin = 2 * 0.072 * 0.01801528 / (1000 * GAS_CONSTANT * 292)
    dry = np.array([kelvin / scale])
    _, sample, _ = observe(None, 0.0, **_row(dry, dry=dry, kappa=1000.0))
    (radius,) = sample.critical_radius
    assert (radius < 2 * dry[0]) == first
    diameter = get_kappa_kohler_critical_dry_diameter(
        1000.0, 1 + sample.critical_supersaturation[0], 2 * kelvin
    )
    np.testing.assert_allclose(diameter, 2 * dry[0], rtol=3e-14, atol=0)


def test_event_order_and_weighted_counts():
    """Interpolate in radius difference, preserving time order across IDs."""
    radius = _critical()
    delta = 2.0**-26
    old, initial, _ = observe(
        None, 1.0, **_row([radius - 3 * delta, radius + delta])
    )
    row = _row([radius + delta, radius - 3 * delta])
    current, sample, events = observe(old, 5.0, **row)
    assert initial.active_ids == (6,)
    assert events == (
        ActivationEvent(47, 6, "down", 1, 2.0, 4, 16.0),
        ActivationEvent(47, 5, "up", 1, 4.0, 3, 12.0),
    )
    assert sample.active_ids == (5,)
    assert sample.active_count == sample.up_count == 3
    assert sample.up_per_kg == sample.active_per_kg == 12.0
    assert (sample.down_count, sample.down_per_kg) == (4, 16.0)
    assert observe(current, 5.0, **row) == (current, sample, ())
    # Changing the source arrays after publication cannot change diagnostics.
    row["wet"].fill(0)
    assert (
        current.wet == sample.wet_radius == (radius + delta, radius - 3 * delta)
    )


def test_temperature_moves_threshold_at_fixed_radius():
    """Crossing depends on local temperature even with unchanged liquid."""
    radius = _critical()
    old, first, _ = observe(None, 1.0, **_row([radius], temperature=280.0))
    _, last, events = observe(old, 3.0, **_row([radius], temperature=300.0))
    left, right = first.critical_radius[0], last.critical_radius[0]
    assert left < radius < right
    assert events[0].direction == "down"
    assert events[0].time_s == pytest.approx(
        1 + 2 * (radius - left) / (right - left), rel=1e-15, abs=0
    )


def test_resume_at_both_directions_of_equality():
    """Replay the strict active set and both weighted prefixes over a split."""
    radius = _critical()
    before, after = np.nextafter(radius, 0), np.nextafter(radius, np.inf)
    history = [before, radius, after, radius, before, after]
    previous = None
    all_events: list[ActivationEvent] = []
    samples = []
    for time, wet in enumerate(history):
        row = _row([wet])
        previous, sample, events = observe(previous, float(time), **row)
        samples.append(sample)
        all_events.extend(events)
        resumed, duplicate, repeated = observe(previous, float(time), **row)
        assert (resumed, duplicate, repeated) == (previous, sample, ())
        previous = resumed

    assert all_events == [
        ActivationEvent(47, 5, "up", 1, 1.0, 3, 12.0),
        ActivationEvent(47, 5, "down", 2, 3.0, 3, 12.0),
        ActivationEvent(47, 5, "up", 3, 4.5, 3, 12.0),
    ]
    for time, sample in enumerate(samples):
        up = sum(
            e.count
            for e in all_events
            if e.direction == "up" and time > e.time_s
        )
        down = sum(
            e.count
            for e in all_events
            if e.direction == "down" and time >= e.time_s
        )
        assert (sample.up_count, sample.down_count) == (up, down)
        assert sample.active_count == up - down
        assert sample.pending_ids == ((5,) if history[time] == radius else ())


def test_touches_plateau_and_unresolved_start():
    """Only a touch from below leaves all reconstructed counts unchanged."""
    radius = _critical()
    low, high = _row([radius * 0.9]), _row([radius * 1.1])
    equal = _row([radius])
    old, _, _ = observe(None, 0.0, **low)
    pending, _, _ = observe(old, 1.0, **equal)
    _, last, events = observe(pending, 2.0, **low)
    assert not events and not last.pending_ids
    assert last.active_count == last.up_count == last.down_count == 0
    with pytest.raises(ValueError, match="plateau"):
        observe(pending, 2.0, **equal)
    old, _, _ = observe(None, 0.0, **high)
    pending, _, _ = observe(old, 1.0, **equal)
    with pytest.raises(ValueError, match="touch from above"):
        observe(pending, 2.0, **high)
    pending, _, _ = observe(None, 0.0, **equal)
    with pytest.raises(ValueError, match="initial equality"):
        observe(pending, 1.0, **high)


def test_clock_resolution_and_tied_events():
    """Hold an ambiguous ordering, including a rounded endpoint crossing."""
    low = _row([50e-9, 50e-9])
    high = _row([2e-6, 2e-6])
    state, _, _ = observe(None, 1.0, **low)
    with pytest.raises(ValueError, match="simultaneous"):
        observe(state, 2.0, **high)
    with pytest.raises(ValueError, match="crossing clock"):
        observe(state, np.nextafter(1.0, 2.0), **high)


def test_empty_row():
    """An empty cell has no class roots, transitions or represented counts."""
    state, sample, events = observe(None, 0.0, **_row([]))
    assert not state.history and not events
    assert not sample.class_id and not sample.critical_radius
    assert sample.active_count == sample.up_count == sample.down_count == 0


@pytest.mark.parametrize(
    "change",
    [
        {"class_id": np.array([5, 5])},
        {"class_id": np.array([6, 5])},
        {"class_id": np.array([5.0, 6.0])},
        {"dry": np.array([0.0, 50e-9])},
        {"counts": np.array([1.5, 3.0])},
        {"counts": np.array([0.0, 3.0])},
        {"wet": np.array([np.nan, 1e-6])},
        {"temperature": 310.0},
        {"dry_mass": 0.0},
        {"kappa": 0.0},
    ],
)
def test_bad_samples(change):
    """Never record malformed occupied rows."""
    with pytest.raises(ValueError):
        observe(None, 0.0, **(_row([1e-6, 1e-6]) | change))


def test_stale_continuation():
    """Reject mismatched boundary data before counting another transition."""
    row = _row([1e-6])
    state, _, _ = observe(None, 0.0, **row)
    for change in (
        dict(wet=(1.1e-6,)),
        dict(dry=(40e-9,)),
        dict(temperature=291.0),
        dict(cell_id=48),
        dict(class_id=(10,)),
        dict(counts=(4,)),
        dict(dry_mass=1.0),
        dict(time_s=0.2),
        dict(kappa=1.2),
        dict(history=()),
    ):
        with pytest.raises(ValueError, match="continuation"):
            observe(replace(state, **change), 0.0, **row)


@pytest.mark.parametrize(
    "change",
    [
        {"up": -1},
        {"down": 1},
        {"distance": np.nan},
        {"distance": 1.5e-6},
        {"time_s": 0.5},
        {"pending": True},
    ],
)
def test_corrupt_event_state(change):
    """A stale sign, count or strict clock cannot seed a resumed trace."""
    row = _row([1e-6])
    state, _, _ = observe(None, 0.0, **row)
    prior = replace(state.history[0], **change)
    with pytest.raises(ValueError, match="continuation"):
        observe(replace(state, history=(prior,)), 0.0, **row)
