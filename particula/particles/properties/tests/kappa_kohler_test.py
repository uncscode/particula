"""Physical checks for equilibrium κ-Köhler activation (all lengths m)."""

import numpy as np
import pytest
from particula.particles import (
    get_kappa_kohler_critical_dry_diameter,
    get_kappa_kohler_critical_saturation_ratio,
    get_kelvin_radius,
)
from particula.particles.properties.tests.kohler_reference import (
    KELVIN_DIAMETER,
    forward_peak,
    forward_threshold,
)


@pytest.mark.parametrize("kappa", [0, 0.01, 0.1, 0.3, 0.6, 1])
@pytest.mark.parametrize("ratio", [1.001, 1.002, 1.005, 1.01])
def test_forward_peak_and_threshold(kappa, ratio):
    """Both the dry length and actual forward supersaturation must close."""
    log_target = np.log(ratio)
    coarse = np.linspace(-40, 40, 321)
    fine = np.linspace(-50, 50, 801)
    reference = forward_threshold(kappa, log_target, fine)
    np.testing.assert_allclose(
        forward_threshold(kappa, log_target, coarse),
        reference,
        rtol=1e-10,
        atol=0,
    )
    diameter = get_kappa_kohler_critical_dry_diameter(
        kappa, ratio, KELVIN_DIAMETER
    )
    np.testing.assert_allclose(diameter, reference, rtol=1e-9, atol=0)
    np.testing.assert_allclose(
        forward_peak(diameter, kappa, fine), log_target, rtol=1e-9, atol=0
    )
    assert forward_peak(0.999 * diameter, kappa, fine) > log_target
    assert forward_peak(1.001 * diameter, kappa, fine) < log_target


@pytest.mark.parametrize(
    ("kappa", "ratio", "expected_m"),
    [
        (0.3, np.nextafter(1.0, 2.0), 45.26725244609933),
        (1000.0, np.exp(0.5), 0.22672742696165227e-9),
    ],
)
def test_global_barrier_outside_study_grid(kappa, ratio, expected_m):
    """Near saturation and competing local extrema have independent checks."""
    log_target = np.log(ratio)
    fine = np.linspace(-50, 50, 801)
    ref = forward_threshold(kappa, log_target, fine)
    np.testing.assert_allclose(ref, expected_m, atol=0, rtol=1e-10)
    diameter = get_kappa_kohler_critical_dry_diameter(
        kappa, ratio, KELVIN_DIAMETER
    )
    np.testing.assert_allclose(diameter, ref, rtol=1e-9, atol=0)
    np.testing.assert_allclose(
        forward_peak(diameter, kappa, fine), log_target, rtol=1e-9, atol=0
    )


def test_kelvin_limit_and_scale():
    """Recover the Kelvin diameter, approach it continuously, and scale in A."""
    radius = get_kelvin_radius(0.072, 997, 0.01801528, 298.15)
    kappas = np.array([0.0, 1e-24, 1e-10, 0.01, 0.3, 1.0])[:, None]
    ratios = np.array([1.001, 1.002, 1.01])
    sizes = get_kappa_kohler_critical_dry_diameter(kappas, ratios, 2 * radius)
    assert sizes.shape == (6, 3)
    assert sizes.dtype == np.float64
    np.testing.assert_allclose(
        sizes[0], 2 * radius / np.log(ratios), rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(sizes[1], sizes[0], rtol=1e-9, atol=0)
    assert np.all(np.diff(sizes, axis=1) < 0)
    assert np.all(np.diff(sizes, axis=0) <= 0)
    np.testing.assert_allclose(
        get_kappa_kohler_critical_dry_diameter(kappas, ratios, radius),
        sizes / 2,
        rtol=1e-12,
        atol=0,
    )


def test_scalar_and_empty_result():
    """Scalar arguments return metres as float and empty axes broadcast."""
    value = get_kappa_kohler_critical_dry_diameter(0.3, 1.002, KELVIN_DIAMETER)
    assert isinstance(value, float)
    assert value == pytest.approx(104.53745311998e-9, rel=1e-11, abs=0)
    empty = get_kappa_kohler_critical_dry_diameter(
        np.empty((0, 1)), np.array([1.001, 1.002]), KELVIN_DIAMETER
    )
    assert empty.shape == (0, 2)


@pytest.mark.parametrize(
    ("kappa", "ratio", "length"),
    [
        ([-0.1, 0.3], 1.002, 2e-9),
        (np.inf, 1.002, 2e-9),
        (np.nan, 1.002, 2e-9),
        (0.3, 1.0, 2e-9),
        (0.3, 0.5, 2e-9),
        (0.3, np.nan, 2e-9),
        (0.3, np.inf, 2e-9),
        (0.3, 1.002, -1e-9),
        (0.3, 1.002, 0),
        (0.3, 1.002, np.inf),
        (0.3, 1.002, np.nan),
        ([0.1, 0.3], [1.002, 1.003, 1.004], 2e-9),
    ],
)
def test_invalid_domain_and_shapes(kappa, ratio, length):
    """Reject invalid elements anywhere in the call and incompatible axes."""
    with pytest.raises(ValueError):
        get_kappa_kohler_critical_dry_diameter(kappa, ratio, length)


@pytest.mark.parametrize(
    ("ratio", "length"),
    [
        (np.nextafter(1.0, 2.0), np.finfo(np.float64).max),
        (np.finfo(np.float64).max, np.nextafter(0.0, 1.0)),
    ],
)
def test_unrepresentable_threshold(ratio, length):
    """A finite input combination may have no positive finite float result."""
    with pytest.raises(FloatingPointError):
        get_kappa_kohler_critical_dry_diameter(0.0, ratio, length)


def test_size_selected_supersaturation():
    """Recover both scan settings and round-trip the unrounded ratios."""
    length = 2 * get_kelvin_radius(0.072, 997, 0.01801528, 298.15)
    dry = np.array([40e-9, 100e-9])
    ratio, wet = get_kappa_kohler_critical_saturation_ratio(
        kappa=0.61, dry_diameter=dry, kelvin_diameter=length
    )
    np.testing.assert_allclose(
        100 * (ratio - 1), [0.59327, 0.14994], rtol=0, atol=5e-6
    )
    np.testing.assert_allclose(wet * 1e9, [236.99, 934.46], rtol=0, atol=0.005)
    recovered = get_kappa_kohler_critical_dry_diameter(0.61, ratio, length)
    np.testing.assert_allclose(recovered, dry, rtol=1e-9, atol=0)


@pytest.mark.parametrize(
    ("kappa", "kelvin_ratio", "growth_bounds"),
    [
        (0.01, 0.1, (1, 2)),
        (0.61, 0.02, (5, 15)),
        # Both curves have two maxima. The larger droplet wins only at 9.
        (1000, 9, (16, 17)),
        (1000, 10, (1.1, 1.2)),
    ],
)
def test_global_forward_maximum(kappa, kelvin_ratio, growth_bounds):
    """Search independently in wet diameter and check the returned location."""
    dry = KELVIN_DIAMETER / kelvin_ratio
    ratio, wet = get_kappa_kohler_critical_saturation_ratio(
        kappa, dry, KELVIN_DIAMETER
    )
    assert type(ratio) is float
    assert type(wet) is float
    expected = forward_peak(dry, kappa, np.linspace(-50, 50, 801))
    assert np.log(ratio) == pytest.approx(expected, rel=1e-11, abs=0)
    growth = wet / dry
    assert growth_bounds[0] < growth < growth_bounds[1]
    water = growth**3 - 1
    actual = KELVIN_DIAMETER / wet + np.log(water / (water + kappa))
    assert actual == pytest.approx(expected, rel=1e-11, abs=0)
    # The derivative in wet diameter must vanish at that same peak.
    assert 3 * kappa * growth**4 == pytest.approx(
        kelvin_ratio * water * (water + kappa), rel=1e-12, abs=0
    )


def test_forward_kelvin_limit_and_broadcast():
    """Broadcast independent axes without modifying input diameters."""
    kappas = np.array([0, 1e-24, 0.61, 1000])[:, None, None]
    dry = np.array([40e-9, 100e-9])[:, None]
    length = np.array([1e-9, 2e-9, 3e-9])
    ratio, wet = get_kappa_kohler_critical_saturation_ratio(kappas, dry, length)
    for result in ratio, wet:
        assert result.shape == (4, 2, 3)
        assert result.dtype == np.float64
    np.testing.assert_array_equal(dry, [[40e-9], [100e-9]])
    np.testing.assert_array_equal(wet[0], np.broadcast_to(dry, (2, 3)))
    np.testing.assert_allclose(ratio[0], np.exp(length / dry), rtol=2e-15)
    np.testing.assert_allclose(wet[1], wet[0], rtol=1e-9, atol=0)
    assert np.all(np.diff(ratio, axis=0) <= 0)
    assert np.all(np.diff(wet, axis=0) > 0)
    recovered = get_kappa_kohler_critical_dry_diameter(kappas, ratio, length)
    np.testing.assert_allclose(
        recovered, np.broadcast_to(dry, ratio.shape), rtol=1e-9, atol=0
    )
    empty = get_kappa_kohler_critical_saturation_ratio([], 1e-7, 2e-9)
    assert all(result.shape == (0,) for result in empty)


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("invalid", [-1, np.inf, np.nan, 1 + 0j])
def test_forward_invalid_elements(index, invalid):
    """Reject nonphysical and complex values anywhere in the input."""
    args = [0.3, 1e-7, 2e-9]
    args[index] = [args[index], invalid]
    with pytest.raises(ValueError):
        get_kappa_kohler_critical_saturation_ratio(*args)


@pytest.mark.parametrize(
    ("kappa", "dry", "length"),
    [(1, 0, 1), (1, 1, 0), ([1, 2], [1, 2, 3], 1)],
)
def test_forward_invalid_lengths_and_shapes(kappa, dry, length):
    """Both lengths must be positive and axes compatible."""
    with pytest.raises(ValueError):
        get_kappa_kohler_critical_saturation_ratio(kappa, dry, length)


@pytest.mark.parametrize(
    ("kappa", "dry", "length"),
    [
        (0, 1e-12, 2e-9),  # exp overflows
        (0.3, 1e3, 2e-9),  # ratio rounds to one
        (1, 1e308, 1e307),  # wet diameter overflows
        (1, 1e-300, 1e300),
        (1, 1e300, 1e-300),
    ],
)
def test_unrepresentable_forward_peak(kappa, dry, length):
    """Fail the entire call if either result is unrepresentable."""
    with pytest.raises(FloatingPointError):
        get_kappa_kohler_critical_saturation_ratio(
            kappa, [1e-7, dry], [2e-9, length]
        )


def test_forward_near_unity_competing_peaks():
    """Resolve the inner peak even when its two log terms cancel in float64."""
    # A high-precision stationary-point solve for the exact binary inputs
    # gives log(S) = 1.5345371050809683e-15. The outer peak rounds to 1.
    length = 119.79952992301779
    ratio, wet = get_kappa_kohler_critical_saturation_ratio(
        [0, 1000, 1e50], 1.0, [0.1, 9, length]
    )
    assert ratio[2] == 1.0000000000000016
    assert wet[2] == pytest.approx(1.008563354306487, rel=2e-15, abs=0)
    assert 16 < wet[1] < 17
    with pytest.raises(FloatingPointError):
        get_kappa_kohler_critical_saturation_ratio(
            1e50, 1.0, np.nextafter(length, 0)
        )


def test_forward_peak_diameter_across_rounded_tie():
    """Select the higher peak before rounding its height to float64."""
    dry = 9.202350075411315e-9
    length = 8.360763632905838e-8
    # Independent 80-digit bisection in wet/dry diameter gives an outer
    # advantage of 1.36e-17 in log(S). The next length reverses the order.
    _, wet = get_kappa_kohler_critical_saturation_ratio(
        1000, dry, [length, np.nextafter(length, np.inf)]
    )
    np.testing.assert_allclose(
        wet, [1.5104431717129142e-7, 1.0843831317535576e-8], rtol=2e-14, atol=0
    )


def test_forward_peak_location_precision():
    """Rounding either stationary location can reverse this close pair."""
    # The inner peak is higher by 3.78e-31 in log(S) at these binary inputs.
    ratio, wet = get_kappa_kohler_critical_saturation_ratio(
        1e6, 6.990255799472878e-9, 1.1466197280166352e-7
    )
    assert ratio == pytest.approx(1.0259848915338283, rel=2e-15, abs=0)
    assert wet == pytest.approx(7.519850007990536e-9, rel=2e-15, abs=0)


def test_forward_float64_rounding_boundaries():
    """Only reject peaks that actually round to unity or infinity."""
    length = 2.922459462201381e-11
    ratio, _ = get_kappa_kohler_critical_saturation_ratio(0.3, 1.0, length)
    assert ratio == np.nextafter(1.0, 2.0)
    with pytest.raises(FloatingPointError):
        get_kappa_kohler_critical_saturation_ratio(
            0.3, 1.0, np.nextafter(length, 0)
        )

    length = 7.09782712893384
    with pytest.raises(FloatingPointError):
        get_kappa_kohler_critical_saturation_ratio(0, 0.01, length)
    ratio, _ = get_kappa_kohler_critical_saturation_ratio(
        0, 0.01, np.nextafter(length, 0)
    )
    assert np.isfinite(ratio)


def test_forward_wet_diameter_rounding_boundary():
    """Rounding the growth factor first can cause spurious size overflow."""
    dry = 9.565325379265094e307
    _, wet = get_kappa_kohler_critical_saturation_ratio(1, dry, dry)
    assert wet == np.finfo(float).max
    larger = np.nextafter(dry, np.inf)
    with pytest.raises(FloatingPointError):
        get_kappa_kohler_critical_saturation_ratio(1, larger, larger)


def test_forward_nearly_flat_stationary_point():
    """Resolve the critical size where the slope's two turns coalesce."""
    ratio, wet = get_kappa_kohler_critical_saturation_ratio(
        34.970562748477136, 1.0, 5.713476555700555
    )
    assert ratio == pytest.approx(2.902812082306793, rel=1e-14)
    assert wet == pytest.approx(2.02003199856971, rel=1e-14)
