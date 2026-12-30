"""Keep nested coupling observations provisional until the caller succeeds."""

from functools import partial, wraps

import numpy as np

from particula._citation_guard import native_real, seen_marks


def staged(func=None, *, accept_owner=None):
    """Publish nested uses on normal return and optional owner acceptance.

    A completed native step or interval keeps its credit if an external
    caller raises later. A schedule also needs constructor acceptance.
    """
    if func is None:
        return partial(staged, accept_owner=accept_owner)

    @wraps(func)
    def wrapped(*args, **kwargs):
        if seen_marks() is None:
            return func(*args, **kwargs)
        from particula.citations._collection import _current, attempt

        if _current() is None:
            return func(*args, **kwargs)
        with attempt() as accept:
            result = func(*args, **kwargs)
            if accept_owner is None or accept_owner(
                args[0] if args else kwargs["self"]
            ):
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
