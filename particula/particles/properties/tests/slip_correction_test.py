"""test the slip correction factor calculation."""

import numpy as np
import pytest
from particula.particles.properties.slip_correction_module import (
    get_cunningham_slip_correction,
)


def test_cunningham_slip_correction_basic():
    """Test with basis input values."""
    # previous method
    knudsen_number = 0.5
    expected = 1 + knudsen_number * (
        1.257 + 0.4 * np.exp(-1.1 / knudsen_number)
    )
    assert np.isclose(get_cunningham_slip_correction(knudsen_number), expected)


def test_cunningham_slip_correction_array():
    """Test with an array of Knudsen numbers."""
    knudsen_numbers = np.array([0.1, 1, 10])
    expected = 1 + knudsen_numbers * (
        1.257 + 0.4 * np.exp(-1.1 / knudsen_numbers)
    )
    np.testing.assert_allclose(
        get_cunningham_slip_correction(knudsen_numbers), expected
    )


def test_cunningham_slip_correction_high_value():
    """Test with a high Knudsen number to check behavior approaching."""
    knudsen_number = 100
    expected = 1 + knudsen_number * (
        1.257 + 0.4 * np.exp(-1.1 / knudsen_number)
    )
    assert np.isclose(get_cunningham_slip_correction(knudsen_number), expected)


def test_cunningham_slip_correction_low_value():
    """Test with a low Knudsen number (approaching zero)."""
    knudsen_number = 0.01
    expected = 1 + knudsen_number * (
        1.257 + 0.4 * np.exp(-1.1 / knudsen_number)
    )
    assert np.isclose(get_cunningham_slip_correction(knudsen_number), expected)


def test_cunningham_slip_correction_negative_value():
    """Test with a negative Knudsen number to see if the function handles it,
    remove once value error handling is implemented in the function.
    """
    knudsen_number = -0.5
    with pytest.raises(ValueError):
        get_cunningham_slip_correction(knudsen_number)


def test_cunningham_slip_correction_type_error():
    """Test with an incorrect type for the Knudsen number input."""
    knudsen_number = "0.5"  # Incorrect type (string)
    with pytest.raises(TypeError):
        get_cunningham_slip_correction(knudsen_number)


def test_cunningham_continuum_limit_is_exact_without_division_warning() -> None:
    """The zero-Kn correction is one for scalar and array inputs."""
    assert get_cunningham_slip_correction(0.0) == 1.0
    corrected = get_cunningham_slip_correction(np.array([0.0, -0.0, 1e-4]))
    np.testing.assert_array_equal(corrected[:2], [1.0, 1.0])
    # At Kn=10⁻⁴ the exponential is negligible and the linear slip term remains.
    np.testing.assert_allclose(corrected[2], 1.0001257, rtol=2e-15, atol=0)


@pytest.mark.parametrize("scalar", [True, False])
def test_supplied_kn_davies_fit_and_bibliography(scalar):
    """At Kn = 1.10 / ln(2), the exponential contributes exactly 0.200."""
    from particula import citations

    half = 1.10 / np.log(2.0)
    kn = float(half) if scalar else np.array([[0.0, half], [half / 2, -0.0]])
    expected = (
        1 + half * 1.457
        if scalar
        else np.array([[1, 1 + half * 1.457], [1 + half / 2 * 1.357, 1]])
    )
    baseline = get_cunningham_slip_correction(kn)
    with (
        citations.collect() as run,
        np.errstate(divide="raise", invalid="raise"),
    ):
        for _ in range(3):
            result = get_cunningham_slip_correction(kn)
    np.testing.assert_array_equal(result, baseline, strict=True)
    np.testing.assert_allclose(result, expected, rtol=2e-15, atol=0)
    report = run.cite()
    assert report.snapshots()[0].data()["observed"] == [
        "particle.transport.slip.numpy"
    ]
    works = report.data()["works"]
    assert {key: item["priority"] for key, item in works.items()} == {
        "Particula": "P1",
        "Davies1945Resistance": "P2",
        "Mailler2023AerSett": "P3",
        "Cunningham1910SteadyFall": "P3",
    }
    assert {
        (key, u["category"], u["locator"], u["scope"])
        for key, work in works.items()
        if key != "Particula"
        for u in work["uses"]
    } == {
        (
            "Davies1945Resistance",
            "Parameterization",
            "Abstract, slip correction in gases",
            "particle.transport.slip",
        ),
        (
            "Cunningham1910SteadyFall",
            "Theory",
            "Abstract, first treatment (smooth sphere in a gas)",
            "particle.transport.slip",
        ),
        (
            "Mailler2023AerSett",
            "Parameterization",
            "Section 5, Eq. (22)",
            "particle.transport.slip",
        ),
    }
    (pending,) = report.data()["unresolved"].values()
    assert {u["scope"] for u in pending} == {
        "particle.transport",
        "particle.transport.slip.numpy",
    }


def test_slip_unqualified_discarded_and_sibling_inputs():
    """Only a completed finite native slip calculation supplies new evidence."""
    from particula import citations, particles
    from particula.citations._collection import attempt

    class Foreign(np.ndarray):
        pass

    with citations.collect() as run:
        with attempt():
            assert get_cunningham_slip_correction(-0.0) == 1
        with pytest.raises(ValueError, match="nonnegative"):
            get_cunningham_slip_correction(-0.5)
        assert get_cunningham_slip_correction(np.array([])).size == 0
        with pytest.warns(RuntimeWarning, match="overflow"):
            result = get_cunningham_slip_correction(
                np.array([0.0, np.finfo(float).max])
            )
        assert np.isposinf(result[1])
        opaque = np.array([0.5]).view(Foreign)
        assert isinstance(get_cunningham_slip_correction(opaque), Foreign)
        assert particles.get_aerodynamic_mobility(1.0, 1.65, 1.0) > 0
    assert run.cite().snapshots() == ()
