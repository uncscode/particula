"""Check each mode on a grid that samples only the far tail of one mode."""

import numpy as np
import pytest
from particula.particles import (
    create_lognormal_binned_particle_data,
    get_lognormal_pdf_distribution,
    get_lognormal_pmf_distribution,
)

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

_RADIUS = np.geomspace(1e-9, 1e-7, 1001)
_MODES = np.array([30e-9, 10e-6])
_COUNTS = np.array([1.0, 4.0])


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


@pytest.mark.parametrize("kind", ["continuous_pdf", "discrete"])
def test_density_must_survive_conversion_back_from_counts(kind):
    """A large volume can mask rounding during a number density read."""
    with pytest.raises(ValueError, match="number density"):
        create_lognormal_binned_particle_data(
            distribution_type=kind,
            radius_bins=[1.0, 2.0, 3.0],
            mode=2.0,
            geometric_standard_deviation=1.4,
            number_concentration=2 * np.finfo(float).smallest_subnormal,
            volume=1e100,
        )


def test_normal_count_cannot_disappear_across_large_radius_intervals():
    """The modal total fits in float64 but the PDF ordinates do not."""
    with pytest.raises(ValueError, match=r"mode\[0\].*population"):
        create_lognormal_binned_particle_data(
            distribution_type="continuous_pdf",
            radius_bins=[1e30, 2e30, 3e30],
            mode=2e30,
            geometric_standard_deviation=1.4,
            number_concentration=1e-5,
            volume=1e-300,
        )


@pytest.mark.parametrize("kind", ["continuous_pdf", "discrete"])
def test_count_rescues_a_representable_tail_bin(kind):
    """A relative tail weight can underflow before the final count is applied."""
    radii = np.array([1.35e-8, 2e-8, 3e-8, 1e-7])
    data = create_lognormal_binned_particle_data(
        distribution_type=kind,
        radius_bins=radii,
        mode=1e-5,
        geometric_standard_deviation=1.13,
        number_concentration=1e30,
    )
    # The last node dominates the normalization to float64 precision.
    z = np.log(radii / 1e-5) / np.log(1.13)
    log_ratio = (z[-1] ** 2 - z[0] ** 2) / 2 + np.log(radii[-1] / radii[0])
    if kind == "continuous_pdf":
        factor = 2 / (radii[-1] - radii[-2])
    else:
        factor = 6.5e-9 / 4.9e-7
    expected = np.exp(log_ratio + np.log(1e30 * factor))
    np.testing.assert_allclose(
        data.population[0, 0], expected, rtol=2e-12, atol=0
    )


@pytest.mark.parametrize("width", [1.0e-180, 2.0e-162])
def test_uniform_pmf_grid_retains_the_last_bin(width):
    """A squared interval may underflow even when every width is equal."""
    nodes = np.array([1.0, 2.0, 3.0])
    actual = get_lognormal_pmf_distribution(
        nodes * width, np.array([4 * width]), np.array([1.4]), np.array([1.0])
    )
    weights = np.exp(-0.5 * (np.log(nodes / 4) / np.log(1.4)) ** 2) / nodes
    np.testing.assert_allclose(
        actual, weights / weights.sum(), rtol=1e-12, atol=0
    )


@pytest.mark.parametrize(
    "generator",
    [get_lognormal_pdf_distribution, get_lognormal_pmf_distribution],
)
def test_check_realized_counts_before_mixing(generator):
    """Reject rounded-away contributions without losing ordinary inputs."""
    radii = np.array([1.0, 2.0, 3.0])
    modes = np.array([1.0, 2.0])
    deviations = np.array([1.4, 1.4])
    with pytest.raises(ValueError, match=r"mode\[1\].*population"):
        generator(
            radii,
            modes,
            deviations,
            np.array([1.0, 2 * np.finfo(float).smallest_subnormal]),
        )
    actual = generator(
        radii, modes, deviations, np.array([1e9, 1e9], dtype=np.float32)
    )
    total = (
        np.trapezoid(actual, radii)
        if generator is get_lognormal_pdf_distribution
        else actual.sum()
    )
    np.testing.assert_allclose(total, 2e9, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    ("generator", "radii", "scales", "gsd", "count"),
    [
        (
            get_lognormal_pmf_distribution,
            [1.0, 2.0, 3.0],
            [1.0, 3.0],
            1.1,
            1.2e308,
        ),
        (
            get_lognormal_pdf_distribution,
            [1e-9, 2e-9, 3e-9],
            [1.6e-9, 2.3e-9],
            1.4,
            9e298,
        ),
    ],
)
def test_combined_population_must_have_a_finite_total(
    generator, radii, scales, gsd, count
):
    """Even finite bins can overflow when summed or integrated."""
    with pytest.raises(ValueError, match="^Lognormal population"):
        generator(
            np.array(radii),
            np.array(scales),
            np.full(2, gsd),
            np.full(2, count),
        )

    # A small volume makes the stored counts representable. The density
    # reduction still overflows, but only after the modes are combined.
    with pytest.raises(ValueError, match="^Lognormal number density"):
        create_lognormal_binned_particle_data(
            distribution_type=(
                "discrete"
                if generator is get_lognormal_pmf_distribution
                else "continuous_pdf"
            ),
            radius_bins=radii,
            mode=scales,
            geometric_standard_deviation=[gsd, gsd],
            number_concentration=[count, count],
            volume=1e-10,
        )


def test_finite_counts_cannot_overflow_on_density_read():
    """A tiny volume can put density ordinates beyond float64 range."""
    with pytest.raises(ValueError, match="number density"):
        create_lognormal_binned_particle_data(
            distribution_type="continuous_pdf",
            radius_bins=[1e-9, 2e-9, 3e-9],
            mode=2e-9,
            geometric_standard_deviation=1.4,
            number_concentration=1e301,
            volume=1e-20,
        )


def test_rounded_pdf_mixture_must_still_integrate_to_the_requested_total():
    """Subnormal trapezoids can round differently after adding two modes."""
    unit = np.finfo(float).smallest_subnormal
    with pytest.raises(ValueError, match="^Lognormal population"):
        get_lognormal_pdf_distribution(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 3.0]),
            np.array([1.05, 1.3]),
            np.array([unit, 2 * unit]),
        )


@pytest.mark.parametrize("kind", ["continuous_pdf", "discrete"])
def test_other_modes_cannot_hide_subnormal_input_density(kind):
    """A large volume rescues raw counts but cannot rescue the density read."""
    with pytest.raises(ValueError, match=r"mode\[1\].*number density"):
        create_lognormal_binned_particle_data(
            distribution_type=kind,
            radius_bins=np.arange(1.0, 7.0),
            mode=[6.0, 2.0],
            geometric_standard_deviation=[1.003, 1.7],
            number_concentration=[1.0, np.finfo(float).smallest_subnormal],
            volume=1e100,
        )


@pytest.mark.parametrize("kind", ["continuous_pdf", "discrete"])
def test_factory_checks_each_density_before_mixing(kind):
    """A valid mixture total can hide a lost or rounded density profile."""
    if kind == "continuous_pdf":
        # Spreading the small mode over huge panels erases its ordinates.
        radii = 1e20 * np.arange(1.0, 7.0)
        modes = [6e20, 2e20]
    else:
        # Each narrow bin rounds a little in the same direction.
        radii = np.r_[1.0, 10.0 + np.arange(20_000) * 2.0**-48]
        modes = [1.0, 10 * np.exp(np.log(1.13) ** 2)]
    with pytest.raises(ValueError, match=r"mode\[1\].*number density"):
        create_lognormal_binned_particle_data(
            distribution_type=kind,
            radius_bins=radii,
            mode=modes,
            geometric_standard_deviation=[1.003, 1.13],
            number_concentration=[1.0, np.finfo(float).tiny],
            volume=1e100,
        )


@pytest.mark.parametrize(
    ("generator", "nodes"),
    [
        (get_lognormal_pdf_distribution, [1.0]),
        (get_lognormal_pmf_distribution, [1.0, 2.0]),
        (get_lognormal_pdf_distribution, [1.0, 2.0, 2.0]),
        (get_lognormal_pmf_distribution, [1.0, 3.0, 2.0]),
    ],
)
def test_direct_generators_reject_invalid_grids(generator, nodes):
    """Reject missing or nonpositive intervals before normalization."""
    with pytest.raises(ValueError, match="increasing grid"):
        generator(
            np.array(nodes), np.array([1.0]), np.array([1.4]), np.array([1.0])
        )
