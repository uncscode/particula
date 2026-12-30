"""Stage phase properties and scalar roots through final balance checks."""

from functools import wraps
from inspect import signature

import numpy as np

from particula._citation_guard import call_unobserved, native_real
from particula.activity._capture import observing


def _native(value, depth=0):
    """Allow ordinary arrays and sequences, including unused NaN columns."""
    if type(value) is list or type(value) is tuple:
        return depth < 2 and all(_native(item, depth + 1) for item in value)
    return value is None or native_real(value)


def partitioning_query(func):
    """Commit a nonempty native solve only after its result is accepted."""
    parameters = signature(func)

    @wraps(func)
    def wrapped(*args, **kwargs):
        if not observing():
            return func(*args, **kwargs)
        from particula.citations._collection import attempt, suppress

        try:
            arguments = parameters.bind(*args, **kwargs).arguments
        except TypeError:
            # Preserve the original entry point's argument errors.
            return func(*args, **kwargs)
        strategy = arguments.pop("self", None)
        if (strategy is not None and strategy.activity_model is not None) or (
            not all(_native(value) for value in arguments.values())
        ):
            with suppress():
                return call_unobserved(func, *args, **kwargs)

        with attempt() as accept:
            result = func(*args, **kwargs)
            inventory = arguments["concentration_organic_matter"]
            if np.any(np.asarray(inventory, dtype=float) > 0):
                accept()
            return result

    return wrapped
