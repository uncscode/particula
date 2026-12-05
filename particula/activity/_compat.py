"""Compatibility wrappers for activity functions scheduled for removal."""

import warnings
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _warn_renamed(legacy_name: str, replacement_name: str) -> None:
    """Warn at the site that called the deprecated activity function."""
    warnings.warn(
        f"{legacy_name} is deprecated and will be removed in Particula 0.5.0. "
        f"Use {replacement_name} instead.",
        DeprecationWarning,
        stacklevel=3,
    )


def _deprecated_alias(
    legacy_name: str, replacement: Callable[_P, _R]
) -> Callable[_P, _R]:
    """Preserve the signature and forward calls to the replacement."""
    replacement_name = replacement.__name__

    @wraps(replacement)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        _warn_renamed(legacy_name, replacement_name)
        return replacement(*args, **kwargs)

    wrapper.__name__ = wrapper.__qualname__ = legacy_name
    wrapper.__doc__ = (
        f"Deprecated alias for ``{replacement_name}``. "
        "Scheduled for removal in Particula 0.5.0."
    )
    return wrapper
