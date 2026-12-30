"""Stage direct CPU property uses until a native calculation succeeds."""

from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from inspect import signature
from typing import TypeVar

import numpy as np

from particula._citation_guard import call_unobserved, native_real, seen_marks
from particula.gas.properties.dynamic_viscosity import (
    _DEFAULT_USES as _VISCOSITY,
)
from particula.gas.properties.dynamic_viscosity import _positive_real
from particula.gas.properties.mean_free_path import _DEFAULT_USES as _PATH

AIR = (
    _VISCOSITY
    | _PATH
    | {
        "particle.transport.knudsen.numpy",
        "particle.transport.slip.numpy",
    }
)

_F = TypeVar("_F", bound=Callable)
# A masked callback must never contribute to the enclosing calculation.
_selected: ContextVar[frozenset[str] | None] = ContextVar(
    "particle_property_uses", default=None
)


def observing() -> bool:
    """Whether the active property can still publish evidence."""
    return _selected.get() is not None


def positive_intermediates(*quantities) -> None:
    """Require finite positive intermediates through the calculation."""
    if observing():
        require_native(all(_positive_real(v) for v in quantities))


def select(*scopes: str) -> None:
    """Add an evaluated branch, ignoring masked and unqualified queries."""
    current = _selected.get()
    if current is not None:
        _selected.set(current.union(scopes))


def require_native(condition) -> None:
    """Discard the chain if any consumed helper or intermediate is opaque."""
    if not condition and observing():
        _selected.set(None)


def checked(actual: _F, original: _F) -> _F:
    """Check the binding used, even if a replacement restores itself."""
    if _selected.get() is not None:
        require_native(actual is original)
    return actual


def _finite(value):
    if type(value) is int:
        return True
    return native_real(value) and np.size(value) and np.all(np.isfinite(value))


def legacy_counts_supported(concentration, volume):
    """Check the operands before a legacy concentration becomes a count."""
    if not (
        type(volume) is np.ndarray
        and type(concentration) is np.ndarray
        and _finite(concentration)
        and np.all(concentration >= 0)
        and _positive_real(volume)
    ):
        return False
    dtype = np.result_type(concentration, volume)
    if dtype.kind not in "iu":
        return True
    # A wrapped product can still have the correct sign.
    limit = np.asarray(np.iinfo(dtype).max, dtype=dtype)
    return np.all(
        concentration <= limit // np.asarray(volume, dtype=dtype)[..., None]
    )


def counts_fit_sum(population, eligible):
    """Check integer activation totals before crediting a native reduction."""
    if (
        type(population) is not np.ndarray
        or population.shape != eligible.shape[:2]
    ):
        return False
    if population.dtype.kind not in "iu" or not population.size:
        return True
    # NumPy promotes narrow integers to platform width. Only fall back to
    # exact Python sums where the per-slot bound cannot rule out wrapping.
    accumulator = np.sum(np.empty(0, dtype=population.dtype)).dtype
    limit = np.iinfo(accumulator).max
    if int(population.max()) <= limit // population.shape[1]:
        return True
    return np.all(
        np.sum(eligible * population[..., None], axis=1, dtype=object) <= limit
    )


def _operand(name, value, depth=0):
    if name in ("drag_model", "shape_key"):
        return type(value) is str
    if name in ("boltzmann_constant", "gravitational_acceleration"):
        return _positive_real(value)
    if name in ("tol", "max_iter", "re_threshold"):
        if not _finite(value) or np.ndim(value) != 0:
            return False
        kind = np.asarray(value).dtype.kind
        if kind not in "iuf":
            return False
        if name == "max_iter":
            return value > 0 and kind in "iu"
        return value > 0 if name == "tol" else value >= 0
    if name == "fluid_density":
        return _finite(value) and np.all(value >= 0)
    if type(value) is tuple or type(value) is list:
        # Defer cyclic or over-dimensional input to NumPy's own validator.
        return (
            bool(value)
            and depth < 64
            and all(_operand(name, item, depth + 1) for item in value)
        )
    return _finite(value)


def _completed(inputs, result, uses, spectrum, positive):
    if spectrum:
        # _evaluate checks the actual arrays and dry seeds.
        return (
            uses if _finite(result.equilibrium_ccn_number_concentration) else ()
        )
    outputs = result if type(result) is tuple else (result,)
    valid = _positive_real if positive else _finite
    if not all(valid(v) for v in outputs):
        return ()
    shape = inputs.get("shape_factor", inputs.get("aerodynamic_shape_factor"))
    if shape is not None and np.any(np.asarray(shape) != 1):
        uses = uses | {"particle.transport.shape"}
    return uses


def property_query(
    *scopes: str, spectrum: bool = False, positive: bool = False
) -> Callable[[_F], _F]:
    """Isolate validation, diagnostics and nested calls from direct credit."""

    def decorate(func):
        parameters = signature(func)

        @wraps(func)
        def wrapped(*args, **kwargs):
            if seen_marks() is None:
                return func(*args, **kwargs)
            from particula.citations._collection import _current, mark, suppress

            token = _selected.set(None)
            try:
                if _current() is None:
                    return call_unobserved(func, *args, **kwargs)
                with suppress():
                    if not all(type(k) is str for k in kwargs):
                        return call_unobserved(func, *args, **kwargs)
                    try:
                        inputs = parameters.bind(*args, **kwargs).arguments
                    except TypeError:
                        return call_unobserved(func, *args, **kwargs)
                    if not spectrum and not all(
                        _operand(k, v) for k, v in inputs.items()
                    ):
                        return call_unobserved(func, *args, **kwargs)
                    _selected.set(frozenset(scopes))
                    result = call_unobserved(func, *args, **kwargs)
                    uses = _selected.get()
                    if not uses:
                        return result
                    uses = _completed(inputs, result, uses, spectrum, positive)
            finally:
                _selected.reset(token)
            for scope in uses:
                mark(scope)
            return result

        return wrapped

    return decorate


def activation_uses(kappa) -> None:
    """Separate wettable insoluble seeds from finite solute effects."""
    if observing() and np.size(kappa):
        if np.any(kappa == 0):
            select("particle.activation.kelvin_limit")
        if np.any(kappa > 0):
            select("particle.activation.kohler")
