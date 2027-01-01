"""Tests for validation helpers and the validate_inputs decorator."""

import numpy as np
import pytest
from particula.util.validate_inputs import (
    validate_finite,
    validate_inputs,
    validate_negative,
    validate_nonnegative,
    validate_nonpositive,
    validate_nonzero,
    validate_positive,
)

# Define a sample function to test the decorator
some_dict = {
    "x": "positive",
    "y": "negative",
    "z": "nonpositive",
    "w": "nonnegative",
    "v": "nonzero",
}


@validate_inputs(some_dict)
def sample_function(x, y, z, w, v):
    """A sample function to test the decorator."""
    return x, y, z, w, v


def test_validate_positive():
    """Raises an error when a positive argument is negative."""
    with pytest.raises(ValueError, match="Argument 'x' must be positive."):
        sample_function(x=-1, y=-1, z=0, w=0, v=1)


def test_validate_positive_helper_accepts_positive_arrays():
    """Positive helper should allow positive array values."""
    validate_positive(np.array([1.0, 2.0]), "x")


def test_validate_negative():
    """Raises an error when a negative argument is positive."""
    with pytest.raises(ValueError, match="Argument 'y' must be negative."):
        sample_function(1, 1, 0, 0, 1)


def test_validate_negative_helper_accepts_negative_arrays():
    """Negative helper should allow negative array values."""
    validate_negative(np.array([-1.0, -2.0]), "y")


def test_validate_nonpositive():
    """Raises an error when a nonpositive argument is positive."""
    with pytest.raises(ValueError, match="Argument 'z' must be nonpositive."):
        sample_function(1, -1, 1, 0, 1)


def test_validate_nonpositive_helper_accepts_zero_and_negative_values():
    """Nonpositive helper should allow zero and negative values."""
    validate_nonpositive(np.array([0.0, -1.0]), "z")


def test_validate_nonnegative():
    """Raises an error when a nonnegative argument is negative."""
    with pytest.raises(ValueError, match="Argument 'w' must be nonnegative."):
        sample_function(1, -1, 0, -1, 1)


def test_validate_nonnegative_helper_accepts_zero_and_positive_values():
    """Nonnegative helper should allow zero and positive values."""
    validate_nonnegative(np.array([0.0, 1.0]), "w")


def test_validate_nonzero():
    """Raises an error when a nonzero argument is zero."""
    with pytest.raises(ValueError, match="Argument 'v' must be nonzero."):
        sample_function(1, -1, 0, 0, 0)


def test_validate_nonzero_helper_accepts_nonzero_values():
    """Nonzero helper should allow nonzero scalar and array values."""
    validate_nonzero(np.array([-1.0, 1.0]), "v")


def test_valid_inputs():
    """Raise an error when all arguments are valid."""
    assert sample_function(1, -1, 0, 0, 1) == (1, -1, 0, 0, 1)


def test_valid_finite():
    """Raises an error when a finite argument is infinite."""
    some_dict2 = {"x": "finite"}

    @validate_inputs(some_dict2)
    def sample_function2(x):
        """A sample function to test the decorator."""
        return x

    with pytest.raises(
        ValueError,
        match=r"Argument 'x' must be finite \(no inf or NaN\).",
    ):
        sample_function2(np.nan)


def test_validate_finite_helper_accepts_finite_values():
    """Finite helper should allow finite scalar and array values."""
    validate_finite(np.array([0.0, 1.0]), "x")


def test_none_skips_validation():
    """Test that None values skip validation."""
    some_dict3 = {"x": "positive"}

    @validate_inputs(some_dict3)
    def sample_function3(x=None):
        """Function that allows None input."""
        return x

    assert sample_function3(None) is None


def test_missing_required_argument_preserves_signature_error():
    """Missing required args should raise the wrapped function signature error."""
    with pytest.raises(TypeError, match="missing.*required"):
        sample_function(1, -1, 0, 0)


def test_unknown_validator_target_raises_clear_error():
    """Unknown validator targets should fail with a descriptive error."""

    @validate_inputs({"missing_arg": "positive"})
    def sample_function_unknown_target(x):
        """Function with a validator targeting a missing argument."""
        return x

    with pytest.raises(
        ValueError,
        match=(
            "Invalid validation target 'missing_arg' for function "
            "'sample_function_unknown_target'."
        ),
    ):
        sample_function_unknown_target(1)


def test_unknown_validator_target_preserves_signature_type_error_first():
    """Signature TypeError should take precedence over target validation."""

    @validate_inputs({"missing_arg": "positive"})
    def sample_function_missing_required(x):
        """Function with a missing required argument and invalid target."""
        return x

    with pytest.raises(TypeError, match="missing.*required"):
        sample_function_missing_required()


def test_default_argument_is_validated_when_not_explicitly_passed():
    """Defaulted arguments should still participate in validation."""

    @validate_inputs({"x": "positive"})
    def sample_function4(x=0):
        """Function with an invalid default value for validation."""
        return x

    with pytest.raises(ValueError, match="Argument 'x' must be positive."):
        sample_function4()


def test_default_argument_can_pass_validation():
    """Valid defaults should still allow successful calls."""

    @validate_inputs({"x": "positive"})
    def sample_function5(x=1):
        """Function with a valid default value for validation."""
        return x

    assert sample_function5() == 1


def test_unknown_validation_raises_clear_error():
    """Unknown validation names should raise a descriptive ValueError."""

    @validate_inputs({"x": "mystery"})
    def sample_function6(x):
        """Function with an unsupported validator."""
        return x

    with pytest.raises(
        ValueError,
        match="Unknown validation 'mystery' for argument 'x'.",
    ):
        sample_function6(1)


def test_validation_preserves_mixed_and_keyword_call_signatures():
    """Incomplete or invalid calls still use the original signature rules."""

    @validate_inputs({"x": "positive", "y": "positive"})
    def ordinary(x, y):
        return x + y

    assert ordinary(y=2, x=1) == ordinary(1, y=2) == ordinary(1, 2)
    with pytest.raises(TypeError):
        ordinary(x=-1, z=2)
    with pytest.raises(TypeError):
        ordinary(1, x=-1)

    @validate_inputs({"x": "positive"})
    def restricted(x, /, *, y):
        return x + y

    assert restricted(1, y=2) == 3
    with pytest.raises(TypeError):
        restricted(x=-1, y=2)
    with pytest.raises(TypeError):
        restricted(-1, 2)


@pytest.mark.parametrize(
    "wrap", [float, np.float64, np.asarray, lambda x: np.array([[x]])]
)
def test_singleton_double_validation(wrap):
    """Preserve the original argument, sign errors and finite checks."""

    @validate_inputs({"value": "positive"})
    def positive(value):
        return value

    smallest = wrap(np.nextafter(0.0, 1.0))
    assert positive(smallest) is smallest
    for value in (-np.inf, -0.0, 0.0):
        with pytest.raises(ValueError, match="must be positive"):
            positive(wrap(value))
    for value in (np.inf, np.nan):
        with pytest.raises(ValueError, match="must be finite"):
            positive(wrap(value))


@pytest.mark.parametrize("shape", [(0, 2), (2, 3)])
def test_validation_reduces_all_axes_without_replacing_the_input(shape):
    """Empty arrays satisfy both checks. Bad trailing entries cannot hide."""

    @validate_inputs({"value": "positive"})
    def positive(value):
        return value

    values = np.ones(shape)
    assert positive(values) is values
    if values.size:
        values[-1, -1] = 0
        with pytest.raises(ValueError, match="positive"):
            positive(values)
        values[-1, -1] = np.inf
        with pytest.raises(ValueError, match="finite"):
            positive(values)


@pytest.mark.parametrize(
    ("rule", "value"),
    [
        ("negative", -np.inf),
        ("nonpositive", -np.inf),
        ("nonnegative", np.inf),
        ("nonzero", np.nan),
    ],
)
@pytest.mark.parametrize("shape", [(2, 3), (16,)])
def test_sign_checks_also_reject_nonfinite_trailing_values(rule, value, shape):
    """A sign check alone can admit infinity or a nonzero NaN."""

    @validate_inputs({"x": rule})
    def checked(x):
        pytest.fail("the invalid input reached the function")

    values = np.full(
        shape, -1.0 if rule in ("negative", "nonpositive") else 1.0
    )
    values.flat[-1] = value
    before = values.copy()
    with pytest.raises(ValueError, match="must be finite"):
        checked(values)
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize("size", [0, 2, 4096, 4097])
def test_strided_validation_checks_every_entry(size):
    """Count both signs and nonfinite entries across the reduction boundary."""

    @validate_inputs({"x": "nonnegative"})
    def checked(x):
        return x

    values = np.ones((size, 2))[:, 0]
    assert checked(values) is values
    if size:
        values[-1] = -1
        with pytest.raises(ValueError, match="nonnegative"):
            checked(values)
        values[-1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            checked(values)


def test_masked_validation_respects_excluded_entries():
    """A masked array retains its own reduction behavior in direct helpers."""
    values = np.ma.array([1.0, -1.0, np.inf], mask=[False, True, True])
    validate_positive(values, "value")
    validate_finite(values, "value")
    values.mask[1] = False
    with pytest.raises(ValueError, match="positive"):
        validate_positive(values, "value")


@pytest.mark.parametrize("size", [8, 9, 16, 17])
@pytest.mark.parametrize("rule", ["positive", "nonnegative"])
def test_small_vector_sign_and_finiteness(size, rule):
    """Strided doubles keep sign precedence, signed zero and identity."""

    @validate_inputs({"x": rule})
    def checked(x):
        return x

    values = np.ones(2 * size)[::-2]
    values[0] = np.nextafter(0.0, 1.0)
    assert checked(values) is values
    values[-1] = -0.0
    if rule == "positive":
        with pytest.raises(ValueError, match="must be positive"):
            checked(values)
    else:
        assert checked(values) is values
    values[-1] = -1.0
    with pytest.raises(ValueError, match=f"must be {rule}"):
        checked(values)
    for bad in (np.inf, np.nan):
        values[-1] = 1.0
        values[0] = bad
        with pytest.raises(ValueError, match="must be finite"):
            checked(values)
        values[-1] = -1.0
        with pytest.raises(ValueError, match=f"must be {rule}"):
            checked(values)


@pytest.mark.parametrize("size", [0, 1, 16, 17])
def test_finite_strided_vector(size):
    """Accept either sign and check the last element across the cutoff."""

    @validate_inputs({"x": "finite"})
    def checked(x):
        return x

    values = np.full(2 * size, -1.0)[::-2]
    validate_finite(values, "x")
    assert checked(values) is values
    if size:
        for bad in (-np.inf, np.inf, np.nan):
            values[-1] = bad
            with pytest.raises(ValueError, match="must be finite"):
                validate_finite(values, "x")
            with pytest.raises(ValueError, match="must be finite"):
                checked(values)
