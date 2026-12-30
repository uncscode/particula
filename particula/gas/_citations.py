"""Observe completed native gas queries in explicit collection scopes."""

from functools import wraps
from inspect import signature

import numpy as np

from particula._citation_guard import call_unobserved, native_real, seen_marks
from particula.gas.properties.dynamic_viscosity import _positive_real


def _finite(value):
    """Avoid invoking overloaded operators or coercing opaque operands."""
    return type(value) is int or (
        native_real(value) and np.size(value) and np.all(np.isfinite(value))
    )


def _evaluate(calculate, args, kwargs, check_dispatch, dispatch):
    """Return the numerical result and whether native dispatch qualified."""
    if check_dispatch is not None and not check_dispatch(
        args[0] if args else kwargs.get("self")
    ):
        return call_unobserved(calculate, *args, **kwargs), False
    if dispatch is None:
        return call_unobserved(calculate, *args, **kwargs), True
    # The calculation reports which functions actually ran.
    token = dispatch.set(False)
    try:
        result = call_unobserved(calculate, *args, **kwargs)
        return result, dispatch.get()
    finally:
        dispatch.reset(token)


def gas_query(*scopes, select=None, check_dispatch=None, dispatch=None):
    """Publish direct uses only after validation and a finite native return.

    A selector receives explicitly supplied arguments, so a caller can
    override a default with an equal value. Mask nested calls until the
    enclosing calculation has established which inputs contributed.
    """

    def decorate(calculate):
        parameters = signature(calculate)

        @wraps(calculate)
        def wrapped(*args, **kwargs):
            # A diagnostic callback can run inside a native shear step
            # even when public collection is absent or suppressed.
            if seen_marks() is None:
                return call_unobserved(calculate, *args, **kwargs)
            from particula.citations._collection import _current, mark, suppress

            if _current() is None:
                return call_unobserved(calculate, *args, **kwargs)
            with suppress():
                result, native = _evaluate(
                    calculate, args, kwargs, check_dispatch, dispatch
                )
            if (
                not native
                or not all(type(key) is str for key in kwargs)
                or not _finite(result)
            ):
                return result
            supplied = parameters.bind(*args, **kwargs).arguments
            if select is None:
                if not _positive_real(result) or not all(
                    _finite(value) for value in supplied.values()
                ):
                    return result
                uses = scopes
            else:
                uses = select(supplied, result)
            for scope in uses:
                mark(scope)
            return result

        return wrapped

    return decorate
