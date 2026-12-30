"""Lazy evidence for accepted CPU particle distribution calculations."""

from collections.abc import Callable
from functools import wraps
from inspect import signature
from typing import ParamSpec, TypeVar

import numpy as np

from particula._citation_guard import call_unobserved, native_real, seen_marks

_P = ParamSpec("_P")
_R = TypeVar("_R")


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
    if arrays and all(
        type(values) is np.ndarray
        and values.dtype.kind in "fiu"
        and values.size
        and np.isfinite(values).all()
        for values in arrays
    ):
        for scope in scopes:
            record(scope)


def _native_conversion(func, args, kwargs) -> bool:
    """Exclude operands that can replace the width arithmetic themselves."""
    bound = signature(func).bind(*args, **kwargs)
    return all(
        native_real(value) or type(value) is bool or type(value) is np.bool_
        for name, value in bound.arguments.items()
        if name != "self"
    )


def array_query(
    *scopes: str, native_only: bool = False
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Isolate validation and publish only finite, nonempty array results."""

    def decorate(func: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(func)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            if seen_marks() is None:
                return func(*args, **kwargs)
            from particula.citations._collection import _current, suppress

            if _current() is None:
                return func(*args, **kwargs)
            with suppress():
                result = call_unobserved(func, *args, **kwargs)
            if not native_only or _native_conversion(func, args, kwargs):
                record_array(result, *scopes)
            return result

        return wrapped

    return decorate


def staged_distribution(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Discard intermediate selections if the enclosing operation fails."""

    @wraps(func)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if seen_marks() is None:
            return func(*args, **kwargs)
        from particula.citations._collection import attempt

        with attempt() as accept:
            result = func(*args, **kwargs)
            accept()
            return result

    return wrapped
