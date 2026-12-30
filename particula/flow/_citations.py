"""Select sources at the host boundary of an explicit flow query."""

from functools import wraps

import numpy as np

from particula._citation_guard import call_unobserved, native_real, seen_marks


def _finite(result):
    """Require actual samples, including all components of a section."""
    if type(result) is tuple:
        return all(_finite(value) for value in result)
    return native_real(result) and np.size(result) and np.isfinite(result).all()


def observe(selection):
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
                if isinstance(selection, str):
                    scopes = (selection,)
                else:
                    scopes = selection(self)
                if not scopes or not _finite(result):
                    return result
            for scope in scopes:
                mark(scope)
            return result

        return wrapped

    return decorate


def kid_profile(profile):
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


def kid_section(field, *, wind=False):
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
    return (scope, *kid_profile(field.profile)) if wind else (scope,)


def kid_velocity(field):
    """All native wind conversions divide by the selected density."""
    return kid_section(field, wind=True)


def vocals_profile(profile):
    """Subclasses can supply thermodynamics in place of hydrostatics."""
    from particula.flow.profiles import VocalsProfile

    return ("flow.vocals",) if type(profile) is VocalsProfile else ()


def eddy_velocity(eddy):
    """A supplied density model need not be the VOCALS atmosphere."""
    return ("flow.eddy", *vocals_profile(eddy.profile))
