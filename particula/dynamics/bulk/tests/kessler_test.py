"""Independent checks of the WRF option 1 closed-box collection subset."""

import doctest
import json

import numpy as np
import pytest

from particula import citations, dynamics
from particula.dynamics.bulk import kessler
from particula.dynamics.bulk.kessler import (
    get_kessler_collection_rates,
    get_wrf_kessler_transfer,
)


def test_concrete_example():
    """Keep the documented calculation usable from the concrete module."""
    assert not hasattr(dynamics, "get_kessler_collection_rates")
    assert not hasattr(dynamics, "get_wrf_kessler_transfer")
    result = doctest.testmod(kessler, raise_on_error=True)
    assert result.attempted > 0


# Decimal scalar calculation with 100 significant digits, using decimal
# literals in WRF v4.6.1 module_mp_kessler.F lines 23-26 and 205-207.
# f = 1/(1 + 2.2 dt qr**(7/8)), A = .001 max(qc - .001, 0),
# B = qc * 2.2 qr**(7/8), P = qc (1 - f) + f dt A.
@pytest.mark.parametrize(
    ("cloud", "rain", "seconds", "auto", "accretion", "production"),
    [
        (0.003, 0.0005, 60, 2e-6, 8.533804498108235e-6, 5.398831284808428e-4),
        (
            0.003,
            0.0005,
            0.25,
            2e-6,
            8.533804498108235e-6,
            2.6315796756542897e-6,
        ),
        (0.00075, 0.0005, 120, 0, 2.1334511245270588e-6, 1.908627270115517e-4),
        (0.001, 0.003, 30, 0, 1.36428083614115e-5, 2.904199423201609e-4),
        (0.001, 1e-40, 100, 0, 2.2e-38, 2.2e-36),
        (0.0002, 1e-6, 1e6, 0, 2.4743018308375358e-9, 1.850428251819755e-4),
    ],
)
def test_scalar_reference(cloud, rain, seconds, auto, accretion, production):
    """Compare each contribution and increment without a near-zero floor."""
    qc, qr = np.array([cloud]), np.array([rain])
    rates = get_kessler_collection_rates(qc, qr)
    step = get_wrf_kessler_transfer(qc, qr, seconds)
    np.testing.assert_allclose(rates, [[auto], [accretion]], rtol=1e-15, atol=0)
    np.testing.assert_allclose(step, [production], rtol=1e-15, atol=0)


def test_precision_dependent_rain_onset():
    """Illustrate cancellation in a binary32 transcription below threshold."""
    qc, qr = np.array([9e-4]), np.array([1e-11])
    cloud32, rain32 = qc.astype(np.float32), qr.astype(np.float32)
    initial = rain32.copy()
    for _ in range(30):
        # No autoconversion in either trajectory. Only the accretion
        # fraction needs to be transcribed from WRF lines 205-207.
        factor = 1 / (1 + 2.2 * 60 * rain32**0.875)
        assert factor.dtype == np.float32
        production = cloud32 * (1 - factor)
        cloud32 -= production
        rain32 += production
        transfer = get_wrf_kessler_transfer(qc, qr, 60)
        qc -= transfer
        qr += transfer
    np.testing.assert_array_equal(rain32, initial)
    np.testing.assert_allclose(qr, [3.17764e-4], rtol=1e-6, atol=0)


def test_rain_free_threshold():
    """Only the excess can initiate rain and it cannot accrete in this step."""
    threshold = 0.001
    below = np.nextafter(threshold, 0)
    above = np.nextafter(threshold, 1)
    qc = np.array([0, below, threshold, above, 0.002])
    qr = np.zeros_like(qc)
    auto, accretion = get_kessler_collection_rates(qc, qr)
    spacing = 2.0**-62
    np.testing.assert_array_equal(auto, [0, 0, 0, spacing / 1000, 1e-6])
    np.testing.assert_array_equal(accretion, np.zeros_like(qc))
    step = get_wrf_kessler_transfer(qc, qr, 100)
    np.testing.assert_array_equal(step, [0, 0, 0, spacing / 10, 0.0001])
    assert (qc - step)[3] == above
    assert (qr + step)[3] > 0


def test_mixed_box_budget_and_isolation():
    """Check dry, rain-only, tiny, cloudy and rainy boxes independently."""
    qc = np.array([0.0, 0.0, 0.0005, 0.001, 0.002, 0.003])
    qr = np.array([0.0, 0.01, np.nextafter(0.0, 1.0), 0, 0, 0.0005])
    before = qc.copy(), qr.copy()
    auto, accretion = get_kessler_collection_rates(qc, qr)
    step = get_wrf_kessler_transfer(qc, qr, 60)
    for vector in (auto, accretion, step):
        assert vector.shape == qc.shape and vector.dtype == np.float64
        assert np.isfinite(vector).all() and np.all(vector >= 0)
        np.testing.assert_array_equal(vector[:2], [0, 0])
        assert not np.shares_memory(vector, qc)
        assert not np.shares_memory(vector, qr)
    assert accretion[2] > 0 and step[2] > qr[2]
    assert np.all(step <= qc)
    np.testing.assert_allclose(
        (qc - step) + (qr + step), qc + qr, rtol=3e-16, atol=0
    )
    np.testing.assert_array_equal(get_wrf_kessler_transfer(qc, qr, 0), 0)
    np.testing.assert_array_equal((qc, qr), before)


def test_donor_limit():
    """Reject overdraw before damping, even if strong accretion masks it."""
    qc = np.array([0.002, 0.002])
    qr = np.array([0.0, 0.005])
    # A = 1e-6 kg/kg/s in each box, so the donor runs out at 2000 s.
    np.testing.assert_array_equal(get_wrf_kessler_transfer(qc, qr, 2000), qc)
    with pytest.raises(ValueError, match="available cloud"):
        get_wrf_kessler_transfer(qc, qr, np.nextafter(2000.0, np.inf))
    with pytest.raises(ValueError, match="available cloud"):
        get_wrf_kessler_transfer(qc, np.full_like(qr, 0.1), 2001)
    np.testing.assert_array_equal(qc, [0.002, 0.002])
    np.testing.assert_array_equal(qr, [0.0, 0.005])


def test_refinement_toward_continuous_rate():
    """At fixed initial state the rate defect vanishes linearly in dt."""
    qc, qr = np.array([0.003]), np.array([0.0005])
    continuous = sum(get_kessler_collection_rates(qc, qr))
    errors = []
    for dt in (1.0, 0.5, 0.25, 0.125):
        effective = get_wrf_kessler_transfer(qc, qr, dt) / dt
        assert 0 < effective[0] < continuous[0]
        errors.append((continuous[0] - effective[0]) / continuous[0])
    assert errors[-1] < 0.00036
    np.testing.assert_allclose(np.diff(np.log2(errors)), -1, rtol=0, atol=0.003)


def test_closed_box_refinement():
    """Refine through rain onset and through growth of an existing seed."""
    # Independent scalar DOP853 integration to 120 s with rtol=1e-13,
    # atol=1e-19. With water total Q fixed, r starts at 0 or 0.0005 and
    # dr/dt = max(Q-r-0.001, 0)/1000 + 2.2 (Q-r) r**(7/8).
    reference = np.array([0.0007004407099633804, 0.002227555654709894])
    errors = []
    for dt in (5.0, 2.5, 1.25):
        qc = np.array([0.003, 0.003])
        qr = np.array([0.0, 0.0005])
        total = qc + qr
        for _ in range(int(120 / dt)):
            transfer = get_wrf_kessler_transfer(qc, qr, dt)
            qc -= transfer
            qr += transfer
        np.testing.assert_allclose(qc + qr, total, rtol=2e-15, atol=0)
        errors.append(np.abs(qr - reference))
    # The leading global error halves under timestep halving.
    ratios = np.array(errors[1:]) / np.array(errors[:-1])
    assert np.all((ratios > 0.49) & (ratios < 0.52))
    assert np.all(errors[-1] < 1.6e-5)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (np.array([np.nan]), ValueError),
        (np.array([np.inf]), ValueError),
        (np.array([-np.nextafter(0.0, 1.0)]), ValueError),
        (np.zeros(0), ValueError),
        (np.zeros(2), ValueError),
        (np.zeros((1, 1)), ValueError),
        (np.array(0.0), ValueError),
        (np.zeros(1, dtype=np.float32), TypeError),
        (np.ma.array([0.0], mask=True), TypeError),
        ([0.0], TypeError),
    ],
)
def test_invalid_fields(bad, error):
    """Reject invalid boxes even on a zero step and without broadcasting."""
    good = np.array([0.002])
    for qc, qr in ((bad, good), (good, bad)):
        with pytest.raises(error):
            get_kessler_collection_rates(qc, qr)
        with pytest.raises(error):
            get_wrf_kessler_transfer(qc, qr, 0.0)


@pytest.mark.parametrize("bad", [-1, -np.inf, np.inf, np.nan, 10**400])
def test_invalid_duration(bad):
    """Time must fit a nonnegative finite float64 scalar."""
    with pytest.raises(ValueError, match="time_step"):
        get_wrf_kessler_transfer(np.zeros(1), np.zeros(1), bad)


@pytest.mark.parametrize("bad", [False, "60", np.array([1.0])])
def test_invalid_duration_type(bad):
    """Reject coercion of flags, text and vectors into a timestep."""
    with pytest.raises(TypeError, match="time_step"):
        get_wrf_kessler_transfer(np.zeros(1), np.zeros(1), bad)


def test_overflow():
    """Do not return a nonfinite rate or allow rain to overflow."""
    huge = np.array([np.finfo(np.float64).max])
    with pytest.raises(FloatingPointError):
        get_kessler_collection_rates(huge, huge)
    with pytest.raises(FloatingPointError):
        get_wrf_kessler_transfer(huge, huge, 1.0)


@pytest.mark.parametrize("continuous", [True, False])
def test_method_attribution(continuous, tmp_path):
    """Select only the requested law, with a durable source locator."""
    qc, qr = np.array([0.003]), np.array([0.0005])

    def evaluate():
        if continuous:
            return get_kessler_collection_rates(qc, qr)
        return get_wrf_kessler_transfer(qc, qr, 60)

    expected = evaluate()
    with citations.collect() as run:
        actual = evaluate()
    np.testing.assert_array_equal(actual, expected)
    report = run.cite()
    scope = "bulk.kessler.continuous" if continuous else "bulk.kessler.wrf461"
    assert report.snapshots()[0].data()["observed"] == [scope]
    credit = report.data()["works"]["WRF461"]
    assert {use["scope"] for use in credit["uses"]} == {"bulk.kessler", scope}
    source = credit["work"]
    assert source["version"] == "4.6.1"
    assert source["URL"].endswith(
        "/d66e442fccc04111067e29274c9f9eaccc3cef28/phys/module_mp_kessler.F#L205-L212"
    )
    origin = report.data()["works"]["Kessler1969WarmRain"]
    (use,) = origin["uses"]
    assert use["scope"] == "bulk.kessler"
    assert "§8.1.1" in use["locator"]
    assert "historical origin" in use["evidence"]
    assert "WRF v4.6.1" in use["evidence"]
    assert "monograph was not checked" in use["evidence"]

    bibliography = tmp_path / "sources.json"
    report.export(bibliography, format="csl-json")
    works = {work["id"]: work for work in json.loads(bibliography.read_text())}
    assert works["Kessler1969WarmRain"]["DOI"] == "10.1007/978-1-935704-36-2"
    assert works["WRF461"]["URL"] == source["URL"]
    methods = tmp_path / "methods.md"
    report.export(methods, format="markdown")
    text = methods.read_text()
    assert "Edwin Kessler" in text
    assert ("binary32" in text) == (not continuous)


def test_no_provenance_for_noop_or_failure():
    """An unused interval or invalid calculation supplies no scheme result."""
    qc, qr = np.array([0.003]), np.zeros(1)
    with citations.collect() as run:
        get_wrf_kessler_transfer(qc, qr, 0)
        with pytest.raises(ValueError):
            get_wrf_kessler_transfer(qc, qr, 2000)
        with pytest.raises(ValueError):
            get_kessler_collection_rates(qc, -qc)
    assert not run.cite().data()["works"]
