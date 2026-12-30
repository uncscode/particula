"""Keep nested coupling observations provisional until the caller succeeds."""

from functools import wraps

import numpy as np

from particula._citation_guard import native_real, seen_marks


def staged(func):
    """Only publish observations from a complete synchronous operation."""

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


def selected(scope, *values):
    """Record a native branch with optional host result checks."""
    if seen_marks() is not None and all(
        native_real(v) and np.size(v) and np.isfinite(v).all() for v in values
    ):
        from particula.citations._collection import mark

        mark(scope)


def observed(result, *scopes):
    """Record completed, finite dispersion queries in an explicit scope."""
    for scope in scopes:
        selected(scope, result)
    return result
