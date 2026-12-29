"""Check each mode on a grid that samples only the far tail of one mode."""

import numpy as np
import pytest
from particula.particles import (
    create_lognormal_binned_particle_data,
    get_lognormal_pdf_distribution,
    get_lognormal_pmf_distribution,
)

_RADIUS = np.geomspace(1e-9, 1e-7, 1001)
_MODES = np.array([30e-9, 10e-6])
_COUNTS = np.array([1.0, 4.0])


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("gsd", [1.10, 1.12, 1.127])
@pytest.mark.parametrize("kind", ["continuous_pdf", "discrete"])
def test_zero_area_rejects_the_whole_mixture(kind, gsd):
    """A zero integral can occur even with a nonzero endpoint density."""
    deviations = np.array([1.4, gsd])
    generator = (
        get_lognormal_pdf_distribution
        if kind == "continuous_pdf"
        else get_lognormal_pmf_distribution
    )
    with pytest.raises(ValueError, match=r"mode\[1\].*grid") as exc:
        generator(_RADIUS, _MODES, deviations, _COUNTS)
    with pytest.raises(ValueError) as factory_exc:
        create_lognormal_binned_particle_data(
            distribution_type=kind,
            radius_bins=_RADIUS,
            mode=_MODES,
            geometric_standard_deviation=deviations,
            number_concentration=_COUNTS,
        )
    assert str(factory_exc.value) == str(exc.value)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("gsd", [1.128, 1.13, 1.20, 1.40])
@pytest.mark.parametrize("kind", ["continuous_pdf", "discrete"])
def test_clipped_modes_keep_their_own_counts(kind, gsd):
    """Check the full mixture against two independent log-radius shapes."""
    deviations = np.array([1.4, gsd])
    # On a geometric grid forward bin widths are proportional to radius.
    # For a radius PDF the two end nodes instead carry half-panel weights.
    log_weight = (
        -0.5 * (np.log(_RADIUS[:, None] / _MODES) / np.log(deviations)) ** 2
    )
    weights = np.exp(log_weight - log_weight.max(axis=0))
    if kind == "continuous_pdf":
        generator = get_lognormal_pdf_distribution
        weights /= _RADIUS[:, None]
        intervals = np.diff(_RADIUS)
        widths = (np.r_[0, intervals] + np.r_[intervals, 0]) / 2
        totals = widths @ weights
    else:
        generator = get_lognormal_pmf_distribution
        totals = weights.sum(axis=0)
    expected = (weights / totals) @ _COUNTS
    actual = generator(_RADIUS, _MODES, deviations, _COUNTS)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=0)

    data = create_lognormal_binned_particle_data(
        distribution_type=kind,
        radius_bins=_RADIUS,
        mode=_MODES,
        geometric_standard_deviation=deviations,
        number_concentration=_COUNTS,
        volume=0.25,
    )
    np.testing.assert_allclose(
        data.population[0], 0.25 * expected, rtol=2e-12, atol=0
    )
    np.testing.assert_allclose(data.number_density, [5.0], rtol=2e-14, atol=0)


def test_pmf_uses_each_modes_bin_sum_on_an_irregular_grid():
    """Different endpoint clipping must not transfer counts between modes."""
    radii = 1e-9 * np.array([25.0, 40.0, 60.0, 100.0, 160.0])
    widths = np.array([15.0, 20.0, 40.0, 60.0, 90.0])
    scales = np.array([30e-9, 150e-9])
    deviations = np.array([1.3, 1.4])
    expected = np.zeros_like(radii)
    for scale, gsd, count in zip(scales, deviations, _COUNTS, strict=True):
        z = np.log(radii / scale) / np.log(gsd)
        weights = np.exp(-0.5 * z**2) * widths / radii
        expected += count * weights / weights.sum()
    actual = get_lognormal_pmf_distribution(radii, scales, deviations, _COUNTS)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_unrepresentable_density_or_population_raises():
    """Reject overflow both before and after applying the air volume."""
    with pytest.raises(ValueError, match="population"):
        get_lognormal_pdf_distribution(
            _RADIUS, _MODES[:1], np.array([1.4]), np.array([1e305])
        )
    with pytest.raises(ValueError, match="volume"):
        create_lognormal_binned_particle_data(
            distribution_type="discrete",
            radius_bins=_RADIUS,
            mode=_MODES[:1],
            geometric_standard_deviation=[1.4],
            number_concentration=[1e305],
            volume=1e8,
        )


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
def test_small_scale_preserves_tail_shape_before_integration(kind):
    """A normal area can still contain rounded subnormal SciPy weights."""
    radii = np.geomspace(1e-9, 2e-9, 70)
    scale = 1e-30
    sigma = 1.299
    data = create_lognormal_binned_particle_data(
        distribution_type=kind,
        radius_bins=radii,
        mode=scale,
        geometric_standard_deviation=np.exp(sigma),
        number_concentration=1.0,
    )
    # Evaluate the difference of squares relative to the first grid node.
    delta = np.log(radii / radii[0])
    weights = np.exp(
        -delta * (2 * np.log(radii[0] / scale) + delta) / (2 * sigma**2)
    )
    if kind == "discrete":
        expected = weights / weights.sum()
    else:
        weights /= radii
        expected = weights / np.trapezoid(weights, radii)
    np.testing.assert_allclose(data.population[0], expected, rtol=2e-12, atol=0)


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
def test_volume_cannot_erase_one_mode(kind):
    """The other mode could hide underflow of a represented count."""
    with pytest.raises(ValueError, match=r"mode\[0\].*volume"):
        create_lognormal_binned_particle_data(
            distribution_type=kind,
            number_concentration=[1e-240, 1.0],
            volume=1e-100,
        )
