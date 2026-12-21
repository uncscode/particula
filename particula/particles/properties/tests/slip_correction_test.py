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


def test_davies_fit_at_known_exponential_weights():
    """Half and quarter weights give independent scalar and array oracles."""
    from particula import citations

    half = 1.10 / np.log(2.0)
    assert get_cunningham_slip_correction(float(half)) == pytest.approx(
        1 + half * 1.457, rel=2e-15, abs=0
    )
    kn = np.array([[0.0, half], [half / 2, -0.0]])
    expected = [[1.0, 1 + half * 1.457], [1 + half / 2 * 1.357, 1.0]]
    with citations.collect() as run:
        factors = get_cunningham_slip_correction(kn)
    np.testing.assert_allclose(factors, expected, rtol=2e-15, atol=0)
    assert run.cite().snapshots()[0].data()["observed"] == [
        "particle.transport.slip.numpy"
    ]


def test_supplied_kn_davies_fit_and_bibliography():
    """Supplying Kn credits the slip fit and its sources."""
    from particula import citations

    with citations.collect() as run:
        assert get_cunningham_slip_correction(0.5) == pytest.approx(
            1.6506606316724666, rel=2e-15, abs=0
        )
    report = run.cite()
    assert report.snapshots()[0].data()["observed"] == [
        "particle.transport.slip.numpy"
    ]
    works = report.data()["works"]
    assert {key: w["priority"] for key, w in works.items()} == {
        "Particula": "P1",
        "Davies1945Resistance": "P2",
        "Mailler2023AerSett": "P3",
        "Cunningham1910SteadyFall": "P3",
    }
    assert (
        works["Davies1945Resistance"]["uses"][0]["category"]
        == "Parameterization"
    )
    assert works["Cunningham1910SteadyFall"]["uses"][0]["category"] == "Theory"
    (mailler,) = works["Mailler2023AerSett"]["uses"]
    assert (mailler["category"], mailler["locator"]) == (
        "Parameterization",
        "Section 5, Eq. (22)",
    )


def test_nonfinite_slip_result_preserves_warning_without_credit():
    """Overflow produces the usual warning and no observed use."""
    from particula import citations

    with (
        citations.collect() as run,
        pytest.warns(RuntimeWarning, match="overflow"),
    ):
        result = get_cunningham_slip_correction(np.finfo(float).max)
    assert np.isposinf(result)
    assert run.cite().snapshots() == ()


def test_rejected_input_cannot_credit_its_nested_calculation():
    """Work performed during a failed conversion supplies no slip citation."""
    from particula import citations

    class Rejected:
        def __array__(self, dtype=None, copy=None):
            get_cunningham_slip_correction(0.5)
            return np.array(-0.25, dtype=dtype)

    with (
        citations.collect() as run,
        pytest.raises(ValueError, match="nonnegative"),
    ):
        get_cunningham_slip_correction(Rejected())
    assert run.cite().snapshots() == ()


def test_unexpected_keyword_preserves_public_error_with_capture():
    """The validator rejects the same extra keyword in either capture mode."""
    from particula import citations

    message = "got an unexpected keyword argument 'func'"
    with pytest.raises(TypeError, match=message):
        get_cunningham_slip_correction(0.5, func=None)
    with citations.collect() as run, pytest.raises(TypeError, match=message):
        get_cunningham_slip_correction(0.5, func=None)
    assert run.cite().snapshots() == ()
