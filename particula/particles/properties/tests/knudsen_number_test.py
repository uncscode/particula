"""test knudsen number utility.

the knudsen number goes like:
    0   for larger  particles
    inf for smaller particles
"""

import numpy as np
import pytest
from particula.particles.properties.knudsen_number_module import (
    get_knudsen_number,
)


def test_basic_calculation():
    """Test the basic calculation of the Knudsen number."""
    kn = get_knudsen_number(0.1, 0.05)
    assert kn == 2.0


def test_numpy_array_input():
    """Test when numpy arrays are provided for radius."""
    mfp = np.array([0.1])
    radius = np.array([0.05, 0.1])
    expected_results = np.array([2.0, 1.0])
    kn = get_knudsen_number(mfp, radius)
    np.testing.assert_array_equal(kn, expected_results)


def test_array_in_both_inputs():
    """Test when numpy arrays are provided for both radius and mfp."""
    mfp = np.array([0.1, 0.2])
    radius = np.array([0.05, 0.1, 0.8, 3])
    expected_results = mfp[np.newaxis, :] / radius[:, np.newaxis]
    kn = get_knudsen_number(mfp, radius)
    np.testing.assert_array_equal(kn, expected_results)


def test_zero_particle_radius():
    """Test when the particle radius is zero,
    which should raise an exception.
    """
    with pytest.raises(ZeroDivisionError):
        get_knudsen_number(0.1, 0.0)


def test_negative_inputs():
    """Test when negative inputs are provided to the function."""
    with pytest.raises(ValueError):
        get_knudsen_number(-0.1, 0.05)


def test_invalid_type_inputs():
    """Test when invalid input types are provided to the function."""
    with pytest.raises(TypeError):
        get_knudsen_number("0.1", 0.05)  # Invalid string input

    with pytest.raises(TypeError):
        get_knudsen_number(0.1, "0.05")  # Invalid string input


@pytest.mark.parametrize(
    ("path_nm", "diameter_nm", "expected"),
    [
        (60.0, 120.0, 1.0),
        (60.0, [120, 240, 180], [1, 0.5, 2 / 3]),
        ([0, 60, 120], [120, 240, 240], [0, 0.5, 1]),
        ([60], [120, 240], [1, 0.5]),
        ([60, 120], [120], [1, 2]),
        ([60, 120], [60, 120, 240], [[2, 4], [1, 2], [0.5, 1]]),
    ],
)
def test_diameter_convention_and_attribution(path_nm, diameter_nm, expected):
    """Mailler et al., Eq. (19) gives unity at D = 2λ for spheres."""
    from particula import citations

    def meters(value, scale):
        return (
            np.array(value, dtype=float) * scale
            if isinstance(value, list)
            else value * scale
        )

    with citations.collect() as run:
        kn = get_knudsen_number(
            meters(path_nm, 1e-9), meters(diameter_nm, 0.5e-9)
        )
    np.testing.assert_allclose(kn, expected, rtol=2e-15, atol=0)
    report = run.cite()
    (snap,) = report.snapshots()
    assert snap.data()["observed"] == ["particle.transport.knudsen.numpy"]
    works = report.data()["works"]
    assert {key: entry["priority"] for key, entry in works.items()} == {
        "Particula": "P1",
        "Mailler2023AerSett": "P3",
    }
    (use,) = works["Mailler2023AerSett"]["uses"]
    assert (use["category"], use["locator"], use["scope"]) == (
        "Definition",
        "Section 5, Eq. (19)",
        "particle.transport.knudsen",
    )
    (pending,) = report.data()["unresolved"].values()
    assert {item["scope"] for item in pending} == {
        "particle.transport",
        "particle.transport.knudsen.numpy",
    }


def test_unselected_or_unqualified_knudsen_calls():
    """Supplied Kn, pair diffusion and discarded calculations earn no work."""
    from particula import citations, particles
    from particula.citations._collection import attempt

    class Constant(float):
        def __truediv__(self, other):
            return 3.0

    with citations.collect() as control:
        assert particles.get_cunningham_slip_correction(0.5) > 1
        assert particles.get_diffusive_knudsen_number(1e-7, 1e-18, 1e-10) > 0
        with attempt():
            assert get_knudsen_number(1.0, 2.0) == 0.5
        with pytest.raises(ZeroDivisionError):
            get_knudsen_number(1.0, 0.0)
        with pytest.raises(ValueError, match="same size"):
            get_knudsen_number(np.array([1.0]), 2.0)
        with pytest.raises(ValueError, match="broadcast"):
            get_knudsen_number(np.ones((2, 3)), np.ones((3, 2)))
        assert not get_knudsen_number(1.0, np.array([])).size
        with np.errstate(divide="ignore"):
            assert np.isinf(get_knudsen_number(1.0, np.array([0.0]))).all()
        assert get_knudsen_number(Constant(1.0), 2.0) == 3.0
    assert control.cite().snapshots()[0].data()["observed"] == [
        "particle.transport.slip.numpy"
    ]


def test_repeated_calls_in_independent_scopes():
    """An already credited enclosing scope cannot hide a nested first use."""
    from particula import citations

    with citations.collect() as outer:
        for _ in range(100):
            get_knudsen_number(1.0, 2.0)
        with citations.collect() as inner:
            get_knudsen_number(2.0, 1.0)
    combined = citations.combine(inner.cite(), outer.cite())
    assert len(combined.snapshots()) == 2
    assert all(
        snap.data()["observed"] == ["particle.transport.knudsen.numpy"]
        for snap in combined.snapshots()
    )
    assert len(combined.data()["works"]["Mailler2023AerSett"]["uses"]) == 2


@pytest.mark.parametrize("radius", [[60e-9, -0.0], [0.0, -0.0]])
def test_mixed_signed_zero_does_not_credit_nonfinite_vector(radius):
    """A finite maximum cannot mask negative infinity at a zero radius."""
    from particula import citations

    with (
        citations.collect() as run,
        pytest.warns(RuntimeWarning, match="divide by zero"),
    ):
        kn = get_knudsen_number(60e-9, np.array(radius))
    assert np.isneginf(kn[-1])
    assert run.cite().snapshots() == ()
