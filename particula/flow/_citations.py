"""Select sources at the host boundary of an explicit flow query."""

from functools import wraps
from inspect import getattr_static

import numpy as np

from particula._citation_guard import call_unobserved, native_real, seen_marks


def _finite(result):
    """Require actual samples, including all components of a section."""
    if type(result) is tuple:
        return all(_finite(value) for value in result)
    return native_real(result) and np.size(result) and np.isfinite(result).all()


def observe(selection, *, owner=None):
    """Publish only the selected outer result, after NumPy or Warp returns."""

    def decorate(query):
        @wraps(query)
        def wrapped(self, *args, **kwargs):
            if seen_marks() is None:
                return query(self, *args, **kwargs)
            from particula.citations._collection import _current, mark, suppress

            if _current() is None:
                return query(self, *args, **kwargs)
            with suppress():
                result = call_unobserved(query, self, *args, **kwargs)
                if owner is not None and type(self) is not owner():
                    return result
                if isinstance(selection, str):
                    scopes = (selection,)
                else:
                    scopes = selection(self, *args, **kwargs)
                if not scopes or not _finite(result):
                    return result
            for scope in scopes:
                mark(scope)
            return result

        return wrapped

    return decorate


def _kid_source(profile, columns):
    """Require the original array and the values consumed by this query."""
    from particula.flow.kinematic.kid_profile import KidProfile

    if type(profile) is not KidProfile or type(profile.case) is not str:
        return ()
    source = profile.__dict__.get("_source_table")
    if source is None:
        return ()
    table, original, case = source
    if (
        table is profile.table
        and profile.case == case
        and table.shape == original.shape
        and table.dtype == original.dtype
        and np.array_equal(table[:, columns], original[:, columns])
    ):
        return (f"flow.kid.{case}.profile",)
    return ()


def kid_profile(profile, *args, **kwargs):
    """Density interpolation uses only height and transport density."""
    return _kid_source(profile, (0, 4))


def kid_thermodynamics(profile, *args, **kwargs):
    """Atmospheric samples use height, temperature, pressure and vapor."""
    return _kid_source(profile, (0, 1, 2, 3))


def _kid_scopes(field, *, wind):
    """Recognize concrete benchmarks, never a name on a custom KidField."""
    from particula.flow.kinematic.kid import HawaiianCumulus, KidStratocumulus
    from particula.flow.kinematic.kid_squall import KidSquallLine

    if type(field) is HawaiianCumulus:
        scope = "flow.kid.cumulus"
    elif type(field) is KidStratocumulus:
        scope = "flow.kid.stratocumulus"
    elif type(field) is KidSquallLine:
        profile = kid_profile(field.profile)
        cached = field.__dict__.get("_scale_source")
        if cached is not None and cached[0] is field.normalization:
            if cached[1] != profile:
                profile = (*profile, *cached[1])
        return ("flow.kid.squall", *profile)
    else:
        return ()
    return (scope, *_density(field.profile)) if wind else (scope,)


def kid_section(field, x, z, time):
    """A raw section can return finite results outside the forcing record."""
    if not all(native_real(value) for value in (x, z, time)):
        return ()
    if (
        np.ndim(time)
        or not 0 <= time <= field.duration
        or (type(x) is not int and not np.isfinite(x).all())
        or not np.all((0 <= np.asarray(z)) & (np.asarray(z) <= field.depth))
    ):
        return ()
    return _kid_scopes(field, wind=False)


def kid_velocity(field, *args, **kwargs):
    """All native wind conversions divide by the selected density."""
    return _kid_scopes(field, wind=True)


def _vocals(profile, *methods):
    """Check only the hydrostatic dependencies used on the selected path."""
    from particula.flow.profiles import VocalsProfile

    if not issubclass(type(profile), VocalsProfile):
        return ()
    # Resolve descriptors without invoking user-supplied properties.
    for name in (
        "__getattribute__",
        "_surface_temperature",
        "_lapse",
        *methods,
    ):
        if getattr_static(profile, name) is not getattr_static(
            VocalsProfile, name
        ):
            return ()
    return ("flow.vocals",)


def vocals_profile(profile, *args, **kwargs):
    """Inherited point queries may still use native thermodynamics."""
    return _vocals(profile, "_temperature", "sample")


def _density(profile):
    """Resolve the active atmosphere independently of its wind model."""
    return kid_profile(profile) or _vocals(
        profile, "_temperature", "sample", "density"
    )


def eddy_velocity(eddy, *args, device="cpu", **kwargs):
    """Warp evaluates hydrostatics in the kernel instead of calling density."""
    if isinstance(device, str) and device == "cpu":
        return ("flow.eddy", *_density(eddy.profile))
    return ("flow.eddy", *_vocals(eddy.profile))
