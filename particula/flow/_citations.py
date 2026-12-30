"""Select sources at the host boundary of an explicit flow query."""

from functools import wraps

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


def kid_profile(profile, *args, **kwargs):
    """A cached, supplied table does not establish packaged provenance."""
    from particula.flow.kinematic.kid_profile import KidProfile

    if type(profile) is KidProfile and type(profile.case) is str:
        source = profile.__dict__.get("_source_table")
        if (
            source is not None
            and source[0] is profile.table
            and source[1] == profile.table.tobytes()
            and source[2] == profile.case
        ):
            return (f"flow.kid.{profile.case}.profile",)
    return ()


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


def vocals_profile(profile, *args, **kwargs):
    """Subclasses can supply thermodynamics in place of hydrostatics."""
    from particula.flow.profiles import VocalsProfile

    return ("flow.vocals",) if type(profile) is VocalsProfile else ()


def _density(profile):
    """Resolve a concrete atmosphere independently of its wind model."""
    return kid_profile(profile) or vocals_profile(profile)


def eddy_velocity(eddy, *args, device="cpu", **kwargs):
    """Warp evaluates hydrostatics in the kernel instead of calling density."""
    from particula.flow.profiles import VocalsProfile

    if isinstance(device, str) and device == "cpu":
        return ("flow.eddy", *_density(eddy.profile))
    profile_type = type(eddy.profile)
    if (
        isinstance(eddy.profile, VocalsProfile)
        and profile_type._surface_temperature
        is VocalsProfile._surface_temperature
        and profile_type._lapse is VocalsProfile._lapse
    ):
        return ("flow.eddy", "flow.vocals")
    return ("flow.eddy",)
