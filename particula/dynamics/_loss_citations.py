"""Opt-in citation boundaries for direct chamber loss calculations."""

from collections.abc import Callable
from functools import wraps
from inspect import signature
from typing import TypeVar

import numpy as np

from particula._citation_guard import call_unobserved, native_real, seen_marks
from particula.gas.properties.dynamic_viscosity import (
    _DEFAULT_USES as _VISCOSITY,
)
from particula.gas.properties.mean_free_path import _DEFAULT_USES as _PATH
from particula.particles.properties import (
    diffusion_coefficient,
    settling_velocity,
)
from particula.particles.properties.aerodynamic_mobility_module import (
    _SCOPE as _MOBILITY,
)
from particula.particles.properties.knudsen_number_module import (
    _SCOPE as _KNUDSEN,
)
from particula.particles.properties.slip_correction_module import (
    _SCOPE as _SLIP,
)

_Query = TypeVar("_Query", bound=Callable)

# These two helpers use private, unobserved air and mobility calculations.
# Credit the fixed chain only while the functions it calls are still native.
_TRANSPORT = tuple(
    (module, name, getattr(module, name))
    for module, names in (
        (
            diffusion_coefficient,
            ("_unobserved_mobility", "get_diffusion_coefficient"),
        ),
        (settling_velocity, ("get_particle_settling_velocity",)),
    )
    for name in (
        "_unobserved_viscosity",
        "_unobserved_path",
        "get_knudsen_number",
        "get_cunningham_slip_correction",
        *names,
    )
)


def _valid(name, value, scope=None):
    """Check inputs for evidence without changing numerical admission."""
    if name == "chamber_dimensions" and (
        type(value) is tuple or type(value) is list
    ):
        return all(_valid("length", side) for side in value)
    if not native_real(value):
        return False
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        return False
    # Reversing drift exchanges the two identical absorbing caps.
    if name == "settling_velocity" and scope in {
        "wall.rectangular",
        "wall.cylindrical",
    }:
        # abs(dtype.min) overflows back to a negative signed integer.
        return array.dtype.kind != "i" or not np.any(
            array == np.iinfo(array.dtype).min
        )
    if name in {
        "wall_eddy_diffusivity",
        "diffusion_coefficient",
        "settling_velocity",
        "particle_concentration",
        "concentration",
        "input_flow_rate",
        "coefficient",
        "time_step",
    }:
        return np.all(array >= 0)
    return np.all(array > 0)


def loss_query(
    scope: str, *, dependencies: tuple[str, ...] = (), transport: bool = False
) -> Callable[[_Query], _Query]:
    """Isolate callbacks and publish only finite direct results."""

    def decorate(func):
        parameters = signature(func)
        bindings = [(name, func.__globals__[name]) for name in dependencies]

        @wraps(func)
        def wrapped(*args, **kwargs):
            if seen_marks() is None:
                return func(*args, **kwargs)
            from particula.citations._collection import _current, mark, suppress

            if _current() is None:
                return call_unobserved(func, *args, **kwargs)
            with suppress():
                result = call_unobserved(func, *args, **kwargs)
                if not all(type(key) is str for key in kwargs):
                    return result
                inputs = parameters.bind(*args, **kwargs).arguments
                if not (
                    native_real(result)
                    and np.size(result)
                    and np.isfinite(result).all()
                    and all(_valid(k, v, scope) for k, v in inputs.items())
                    and all(func.__globals__.get(k) is v for k, v in bindings)
                ):
                    return result
            mark(scope)
            if transport and all(
                vars(module).get(key) is original
                for module, key, original in _TRANSPORT
            ):
                for use in _VISCOSITY | _PATH | {_KNUDSEN, _SLIP}:
                    mark(use)
                if np.any(np.asarray(inputs["wall_eddy_diffusivity"]) > 0):
                    mark(_MOBILITY)
            return result

        return wrapped

    return decorate


def wall_rate(coefficient: str) -> Callable[[_Query], _Query]:
    """Keep the native coefficient only if the signed rate succeeds."""

    def decorate(func):
        parameters = signature(func)
        original = func.__globals__[coefficient]

        @wraps(func)
        def wrapped(*args, **kwargs):
            if seen_marks() is None:
                return func(*args, **kwargs)
            from particula.citations._collection import attempt, suppress

            if func.__globals__.get(coefficient) is not original:
                with suppress():
                    return call_unobserved(func, *args, **kwargs)
            with attempt() as accept:
                result = func(*args, **kwargs)
                if not all(type(key) is str for key in kwargs):
                    return result
                inputs = parameters.bind(*args, **kwargs).arguments
                if (
                    native_real(result)
                    and np.size(result)
                    and np.isfinite(result).all()
                    and all(_valid(k, v) for k, v in inputs.items())
                ):
                    accept()
                return result

        return wrapped

    return decorate
