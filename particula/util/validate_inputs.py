"""Tools to validate function inputs, ensuring they meet various constraints.

This module provides decorators and helper functions to check if
arguments are positive, negative, nonzero, finite, etc.

Examples:
    ``` py
    from particula.util.validate_inputs import validate_inputs

    @validate_inputs({"radius": "positive", "concentration": "nonnegative"})
    def example_function(radius, concentration):
        return radius * concentration
    ```
"""

import inspect
import math
from functools import wraps

import numpy as np

_ANY = np.logical_or.reduce
_ALL = np.logical_and.reduce


def _reduce_mask(mask, reduction):
    """A single comparison already determines the reduction of a singleton."""
    if type(mask) is bool or type(mask) is np.bool_:
        return bool(mask)
    if type(mask) is np.ndarray:
        if mask.size == 1:
            return bool(mask)
        # Counting short boolean masks avoids ufunc reduction overhead.
        # Keep the logical reduction for long masks and other dtypes.
        if mask.size <= 4096 and mask.dtype.type is np.bool_:
            count = np.count_nonzero(mask)
            return count != 0 if reduction is np.any else count == mask.size
        reduce = _ANY if reduction is np.any else _ALL
        # Reduce over all axes with a boolean accumulator.
        return reduce(mask, None, bool)
    return reduction(mask)


def validate_positive(value, name):
    """Validate that a numeric array or scalar is strictly positive.

    Args:
        value (ArrayLike): Array-like numeric values to check.
        name (str): The argument name, used in the error message.

    Raises:
        ValueError: If any element is <= 0.
    """
    if _reduce_mask(value <= 0, np.any):
        raise ValueError(f"Argument '{name}' must be positive.")


def validate_negative(value, name):
    """Validate that a numeric array or scalar is strictly negative.

    Args:
        value (ArrayLike): Array-like numeric values to check.
        name (str): The argument name, used in the error message.

    Raises:
        ValueError: If any element is >= 0.
    """
    if _reduce_mask(value >= 0, np.any):
        raise ValueError(f"Argument '{name}' must be negative.")


def validate_nonpositive(value, name):
    """Validate that a numeric array or scalar is nonpositive (<= 0).

    Args:
        value (ArrayLike): Array-like numeric values to check.
        name (str): The argument name, used in the error message.

    Raises:
        ValueError: If any element is > 0.
    """
    if _reduce_mask(value > 0, np.any):
        raise ValueError(f"Argument '{name}' must be nonpositive.")


def validate_nonnegative(value, name):
    """Validate that a numeric array or scalar is nonnegative (>= 0).

    Args:
        value (ArrayLike): Array-like numeric values to check.
        name (str): The argument name, used in the error message.

    Raises:
        ValueError: If any element is < 0.
    """
    if _reduce_mask(value < 0, np.any):
        raise ValueError(f"Argument '{name}' must be nonnegative.")


def validate_nonzero(value, name):
    """Validate that a numeric array or scalar is nonzero.

    Args:
        value (ArrayLike): Array-like numeric values to check.
        name (str): The argument name, used in the error message.

    Raises:
        ValueError: If any element is 0.
    """
    if _reduce_mask(value == 0, np.any):
        raise ValueError(f"Argument '{name}' must be nonzero.")


def validate_finite(value, name):
    """Validate that a numeric array or scalar has no infinities or NaNs.

    Args:
        value (ArrayLike): Array-like numeric values to check.
        name (str): The argument name, used in the error message.

    Raises:
        ValueError: If any element is inf or NaN.
    """
    if type(value) is float:
        finite = math.isfinite(value)
    else:
        finite = _reduce_mask(np.isfinite(value), np.all)
    if not finite:
        raise ValueError(f"Argument '{name}' must be finite (no inf or NaN).")


def _validation_value(value):
    """Check singleton doubles without allocating array comparison masks."""
    if type(value) is float:
        return value
    if type(value) is np.float64:
        return float(value)
    array = np.asarray(value)
    if array.size == 1 and array.dtype == np.float64:
        return array.item()
    return array


def _valid_small_vector(value, rule):
    """Recognize valid short double vectors without allocating two masks."""
    # Keep the normal checks for failures so a bad sign anywhere still
    # takes precedence over nonfinite values elsewhere in the vector.
    if rule == "finite":
        return all(map(math.isfinite, value.tolist()))
    if rule not in ("positive", "nonnegative"):
        return False
    positive = rule == "positive"
    for item in value.tolist():
        if not math.isfinite(item) or (item <= 0 if positive else item < 0):
            return False
    return True


def _validate_constraint(value, name, comp):
    """Check the sign before finiteness for every constrained argument."""
    # The common scalar rules need neither NumPy nor a mask reduction.
    # Fall through on failure to preserve the usual error priority.
    if type(value) is float and math.isfinite(value):
        if (comp == "positive" and value > 0) or (
            comp == "nonnegative" and value >= 0
        ):
            return
    if (
        type(value) is np.ndarray
        and value.ndim == 1
        and value.size <= 16
        and value.dtype.type is np.float64
        and _valid_small_vector(value, comp)
    ):
        return
    if comp == "positive":
        validate_positive(value, name)
    elif comp == "negative":
        validate_negative(value, name)
    elif comp == "nonpositive":
        validate_nonpositive(value, name)
    elif comp == "nonnegative":
        validate_nonnegative(value, name)
    elif comp == "nonzero":
        validate_nonzero(value, name)
    elif comp != "finite":
        raise ValueError(f"Unknown validation '{comp}' for argument '{name}'.")
    validate_finite(value, name)


def validate_inputs(dict_args):
    """A decorator to validate function inputs against specified constraints.

    The constraints are defined by a dictionary of argument names and their
    validation types (e.g., "positive", "negative", "nonnegative", etc.). If
    any argument violates its constraint, a ValueError is raised. Arguments
    explicitly passed as ``None`` are ignored and no validation is performed
    on them.

    Args:
        dict_args (dict[str, str]): Map argument names to constraint types.
            The constraint type is one of:
            - "positive" : Must be strictly > 0.
            - "negative" : Must be strictly < 0.
            - "nonpositive" : Must be <= 0.
            - "nonnegative" : Must be >= 0.
            - "nonzero" : Must be != 0.
            - "finite" : Must not contain inf or NaN.

    Returns:
        result (Callable): A decorator that applies the specified input
            validations.

    Examples:
        ``` py
        from particula.util.validate_inputs import validate_inputs

        @validate_inputs({"mass": "positive", "temperature": "nonnegative"})
        def some_function(mass, temperature):
            return mass * temperature
        ```
    """

    def decorator(func):
        sig = inspect.signature(func)

        names = tuple(sig.parameters)
        ordinary = all(
            p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            for p in sig.parameters.values()
        )

        def arguments_for(args, kwargs):
            # Complete ordinary calls have no defaults or ambiguity to resolve.
            if ordinary:
                if not args and kwargs.keys() == sig.parameters.keys():
                    return kwargs
                if not kwargs and len(args) == len(names):
                    return dict(zip(names, args, strict=True))
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            return bound.arguments

        @wraps(func)
        def wrapper(*args, **kwargs):
            arguments = arguments_for(args, kwargs)
            for name, comp in dict_args.items():
                if name not in arguments:
                    raise ValueError(
                        "Invalid validation target "
                        f"'{name}' for function '{func.__name__}'."
                    )
                if arguments[name] is None:
                    continue
                value = _validation_value(arguments[name])
                _validate_constraint(value, name, comp)
            return func(*args, **kwargs)

        return wrapper

    return decorator
