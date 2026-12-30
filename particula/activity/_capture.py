"""Stage nested activity calculations until the enclosing query succeeds."""

from functools import wraps
from inspect import signature

import numpy as np

from particula._citation_guard import call_unobserved, native_real, seen_marks


def _supported(value, depth=0):
    """Allow native operands and optional functional group names."""
    if value is None or type(value) is str:
        return True
    if type(value) is list or type(value) is tuple:
        return depth < 3 and all(_supported(item, depth + 1) for item in value)
    if type(value) is int:
        return True
    return native_real(value) and np.all(np.isfinite(value))


def _in_domain(arguments):
    """Check bound parameter names for physical compositions and ratios."""
    if "molar_mass_ratio" in arguments:
        ratio = np.asarray(arguments["molar_mass_ratio"])
        if ratio.dtype.kind not in "fiub" or not np.all(ratio > 0):
            return False
    if "organic_mole_fraction" in arguments:
        x = np.asarray(arguments["organic_mole_fraction"])
        return x.dtype.kind in "fiub" and np.all((x >= 0) & (x <= 1))
    if "mass_concentration" in arguments:
        mass = np.asarray(arguments["mass_concentration"])
        return (
            mass.dtype.kind in "fiub" and np.all(mass >= 0) and np.any(mass > 0)
        )
    return True


def _finite(value):
    """Check arrays, phase records, and sampled-curve diagnostics."""
    if isinstance(value, tuple):
        return all(_finite(item) for item in value if item is not None)
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    return native_real(value) and np.size(value) and np.all(np.isfinite(value))


def selected(scope):
    """Record a contributing branch within an activity query."""
    if seen_marks() is not None:
        from particula.citations._collection import mark

        mark(scope)


def observing():
    """Skip extra selection checks outside active, unmasked queries."""
    if seen_marks() is None:
        return False
    from particula.citations._collection import _current

    return _current() is not None


def activity_query(*scopes, require_nonzero=False):
    """Commit nested uses only for successful nonempty native results."""

    def decorate(func):
        parameters = signature(func)
        method = "self" in parameters.parameters

        @wraps(func)
        def wrapped(*args, **kwargs):
            if not observing():
                return func(*args, **kwargs)
            from particula.citations._collection import (
                attempt,
                mark,
                suppress,
            )

            operands = args[1:] if method else args
            if not all(
                _supported(arg) for arg in (*operands, *kwargs.values())
            ):
                with suppress():
                    return call_unobserved(func, *args, **kwargs)
            with attempt() as accept:
                result = func(*args, **kwargs)
                arguments = parameters.bind(*args, **kwargs).arguments
                if (
                    _finite(result)
                    and _in_domain(arguments)
                    and (not require_nonzero or np.any(result))
                ):
                    for scope in scopes:
                        mark(scope)
                    accept()
                return result

        return wrapped

    return decorate
