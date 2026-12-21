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


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("callback", ["validation", "multiply"])
def test_opaque_kn_callbacks_do_not_supply_slip_evidence(callback, prior):
    """Only the surrounding scope's earlier work survives opaque callbacks."""
    from contextlib import nullcontext

    from particula import citations, particles

    calls = []

    def discarded():
        import warnings

        warnings.warn("opaque input evaluated", RuntimeWarning, stacklevel=2)
        calls.append(get_cunningham_slip_correction(0.5))
        particles.get_knudsen_number(1.0, 2.0)

    class Rejected:
        def __array__(self, dtype=None, copy=None):
            discarded()
            return np.array(-0.25, dtype=dtype)

    class Opaque(np.ndarray):
        def __mul__(self, value):
            discarded()
            return np.zeros(self.shape)

    for active in (False, True):
        calls.clear()
        with citations.collect() if active else nullcontext() as run:
            if prior:
                get_cunningham_slip_correction(0.0)
            with pytest.warns(
                RuntimeWarning, match="opaque input evaluated"
            ) as emitted:
                if callback == "validation":
                    with pytest.raises(ValueError, match="must be nonnegative"):
                        get_cunningham_slip_correction(Rejected())
                else:
                    result = get_cunningham_slip_correction(
                        knudsen_number=np.array([0.5]).view(Opaque)
                    )
                    np.testing.assert_array_equal(result, [1.0], strict=True)
            assert len(emitted) == 1
        assert len(calls) == 1
        if active:
            snaps = run.cite().snapshots()
            assert [s.data()["observed"] for s in snaps] == (
                [["particle.transport.slip.numpy"]] if prior else []
            )


@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize(
    ("number", "event", "flag"),
    [(float(np.finfo(float).max), "overflow", 2), (0.001, "underflow", 4)],
)
def test_floating_point_callback_cannot_credit_discarded_calculations(
    scalar, number, event, flag
):
    """An ordinary NumPy operation may invoke user code before returning."""
    from contextlib import nullcontext

    from particula import citations, particles

    calls = []

    def report(error, flag):
        calls.append((error, flag))
        get_cunningham_slip_correction(0.5)
        particles.get_knudsen_number(1.0, 2.0)

    value = number if scalar else np.array([number])
    previous = np.seterrcall(report)
    try:
        for active in (False, True):
            calls.clear()
            with (
                citations.collect() if active else nullcontext() as scope,
                np.errstate(
                    over="call" if event == "overflow" else "ignore",
                    under="call" if event == "underflow" else "ignore",
                ),
            ):
                result = get_cunningham_slip_correction(value)
            if event == "overflow":
                assert np.all(np.isposinf(result))
            else:
                np.testing.assert_allclose(result, 1.001257, rtol=2e-15)
            assert calls == [(event, flag)]
            if active:
                snaps = scope.cite().snapshots()
                assert [s.data()["observed"] for s in snaps] == (
                    []
                    if event == "overflow"
                    else [["particle.transport.slip.numpy"]]
                )
    finally:
        np.seterrcall(previous)


@pytest.mark.parametrize("prior", [False, True])
def test_unusual_keywords_preserve_binding_and_prior_marks(prior):
    """Only the original validator may compare or reject caller keywords."""
    from contextlib import nullcontext

    from particula import citations, particles

    comparisons = []

    class Keyword(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            comparisons.append(other)
            if other == "func":
                get_cunningham_slip_correction(0.5)
            return str.__eq__(self, other)

    expected_comparisons = None
    for active in (False, True):
        comparisons.clear()
        with citations.collect() if active else nullcontext() as scope:
            if prior:
                particles.get_knudsen_number(1.0, 2.0)
            with pytest.raises(ValueError) as negative:
                get_cunningham_slip_correction(
                    **{Keyword("knudsen_number"): -1}
                )
            assert (
                str(negative.value)
                == "Argument 'knudsen_number' must be nonnegative."
            )
        if active:
            assert comparisons == expected_comparisons
            assert [s.data()["observed"] for s in scope.cite().snapshots()] == (
                [["particle.transport.knudsen.numpy"]] if prior else []
            )
        else:
            assert "func" not in comparisons
            expected_comparisons = list(comparisons)


@pytest.mark.parametrize("active", [False, True])
def test_unexpected_func_keyword_is_rejected_by_original_validator(active):
    """Extra keywords cannot bind a citation helper's own parameters."""
    from contextlib import nullcontext

    from particula import citations

    with citations.collect() if active else nullcontext() as scope:
        with pytest.raises(TypeError) as extra:
            get_cunningham_slip_correction(0.5, func=None)
        assert str(extra.value) == "got an unexpected keyword argument 'func'"
    if active:
        assert not scope.cite().snapshots()
