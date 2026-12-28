"""Tests for the size_distribution_convert module."""

import numpy as np
import pytest
from particula.particles import get_bin_number_density, get_distribution_in_dn
from particula.particles.properties.convert_size_distribution import (
    DNdlogDPtoPDFConversionStrategy,
    DNdlogDPtoPMFConversionStrategy,
    PMFtoPDFConversionStrategy,
    SizerConverter,
    get_distribution_conversion_strategy,
)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize(
    "diameters",
    [
        [1e-7, 1e-6, 1e-5],  # Negative lower edges in the original example.
        [1.0, 3.0, 9.0],  # Lower edges exactly zero.
        [10.0, 11.0, 17.0],  # Only the extrapolated width (36) is too large.
    ],
)
def test_nonpositive_inferred_edges_raise_before_logarithm(diameters, inverse):
    """Reject the whole conversion if any inferred bin reaches zero."""
    with np.errstate(divide="raise", invalid="raise"):
        with pytest.raises(ValueError, match="positive.*edges"):
            get_distribution_in_dn(np.array(diameters), np.ones(3), inverse)


def test_doubling_centers_do_not_imply_geometric_edges():
    """The two conventions integrate over different diameter ratios."""
    centers = np.array([1.0, 2.0, 4.0]) * 1e-7
    density = np.array([1e6, 1e5, 1e4])
    # Arithmetic endpoints are D/2 and 3D/2 for these centers.
    integrated = get_distribution_in_dn(centers, density)
    np.testing.assert_allclose(integrated, density * np.log10(3), rtol=1e-14)
    np.testing.assert_allclose(
        get_distribution_in_dn(centers, integrated, inverse=True),
        density,
        rtol=1e-14,
    )
    edges = np.array([1.0, 2.0, 4.0, 8.0]) * 1e-7 / np.sqrt(2)
    np.testing.assert_allclose(
        get_bin_number_density(density, edges),
        density * np.log10(2),
        rtol=1e-14,
    )


def test_dndlogdp_to_pms_conversion_strategy():
    """Test the conversion from dn/dlogdp to PMS format."""
    strategy = DNdlogDPtoPMFConversionStrategy()
    diameters = np.array([1, 2, 3])
    concentration = np.array([0.1, 0.2, 0.3])
    expected = np.array([0.04771213, 0.04436975, 0.04383841])
    # call function
    converted_concentration = strategy.convert(diameters, concentration)
    assert np.allclose(converted_concentration, expected, atol=1e-6)
    # call inverse function
    converted_inverse = strategy.convert(
        diameters, converted_concentration, inverse=True
    )
    assert np.allclose(converted_inverse, concentration, atol=1e-6)


def test_pms_to_pdf_conversion_strategy():
    """Test the conversion from PMS to PDF format."""
    strategy = PMFtoPDFConversionStrategy()
    diameters = np.array([1, 10, 30])
    concentration = np.array([0.1, 0.2, 0.3])
    expected = np.array([0.01111111, 0.01, 0.00681818])
    # call function
    converted_concentration = strategy.convert(diameters, concentration)
    assert np.allclose(converted_concentration, expected, atol=1e-6)
    # call inverse function
    converted_inverse = strategy.convert(
        diameters, converted_concentration, inverse=True
    )
    assert np.allclose(converted_inverse, concentration, atol=1e-6)


def test_dndlogdp_to_pdf_conversion_strategy():
    """Test the conversion from dn/dlogdp to PDF format."""
    strategy = DNdlogDPtoPDFConversionStrategy()
    diameters = np.array([1, 2, 3])
    concentration = np.array([0.1, 0.2, 0.3])
    expected = np.array([0.04771213, 0.04436975, 0.04383841])
    # call function
    converted_concentration = strategy.convert(diameters, concentration)
    assert np.allclose(converted_concentration, expected, atol=1e-6)
    # call inverse function
    converted_inverse = strategy.convert(
        diameters, converted_concentration, inverse=True
    )
    assert np.allclose(converted_inverse, concentration, atol=1e-6)


def test_converter():
    """Test the Converter class."""
    strategy = DNdlogDPtoPMFConversionStrategy()
    converter = SizerConverter(strategy)
    diameters = np.array([1, 2, 3])
    concentration = np.array([0.1, 0.2, 0.3])
    expected = np.array([0.04771213, 0.04436975, 0.04383841])
    # call function
    converted_concentration = converter.convert(diameters, concentration)
    assert np.allclose(converted_concentration, expected, atol=1e-6)
    # call inverse function
    converted_inverse = converter.convert(
        diameters, converted_concentration, inverse=True
    )
    assert np.allclose(converted_inverse, concentration, atol=1e-6)


def test_get_conversion_strategy():
    """Test the get_conversion_strategy function."""
    strategy = get_distribution_conversion_strategy("dn/dlogdp", "pmf")
    assert isinstance(strategy, DNdlogDPtoPMFConversionStrategy)

    strategy = get_distribution_conversion_strategy("pmf", "pdf")
    assert isinstance(strategy, PMFtoPDFConversionStrategy)

    strategy = get_distribution_conversion_strategy("dn/dlogdp", "pdf")
    assert isinstance(strategy, DNdlogDPtoPDFConversionStrategy)

    try:
        strategy = get_distribution_conversion_strategy("invalid", "pmf")
        raise AssertionError()  # Should raise a ValueError
    except ValueError:
        assert True

    try:
        strategy = get_distribution_conversion_strategy("dn/dlogdp", "invalid")
        raise AssertionError()  # Should raise a ValueError
    except ValueError:
        assert True
