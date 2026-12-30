"""Lazy evidence for accepted CPU particle distribution calculations."""

from functools import wraps

import numpy as np

from particula._citation_guard import call_unobserved, seen_marks


def record(scope: str, *, selected: bool = True) -> None:
    """Publish a selected branch only inside an explicit collector."""
    if selected and seen_marks() is not None:
        from particula.citations._collection import mark

        mark(scope)


def record_array(result, *scopes: str) -> None:
    """Exclude empty, overloaded and nonfinite results from array credit."""
    if seen_marks() is None:
        return
    # NumberSpectrum returns the in-range bins and both tails.
    arrays = result if isinstance(result, tuple) else (result,)
    if all(
        type(values) is np.ndarray
        and values.dtype.kind in "fiu"
        and values.size
        and np.isfinite(values).all()
        for values in arrays
    ):
        for scope in scopes:
            record(scope)


def array_query(*scopes: str):
    """Isolate validation and publish only finite, nonempty array results."""

    def decorate(func):
        @wraps(func)
        def wrapped(*args, **kwargs):
            if seen_marks() is None:
                return func(*args, **kwargs)
            from particula.citations._collection import _current, suppress

            if _current() is None:
                return func(*args, **kwargs)
            with suppress():
                result = call_unobserved(func, *args, **kwargs)
            record_array(result, *scopes)
            return result

        return wrapped

    return decorate


def staged_distribution(func):
    """Discard intermediate selections if the enclosing operation fails."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        if seen_marks() is None:
            return func(*args, **kwargs)
        from particula.citations._collection import attempt

        with attempt() as accept:
            result = func(*args, **kwargs)
            accept()
            return result

    return wrapped
