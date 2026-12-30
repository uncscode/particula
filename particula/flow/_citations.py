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
        if source is not None and source is profile.table:
            return (f"flow.kid.{profile.case}.profile",)
    return ()


def kid_section(field):
    """Recognize concrete benchmarks, never a name on a custom KidField."""
    from particula.flow.kinematic.kid import HawaiianCumulus, KidStratocumulus
    from particula.flow.kinematic.kid_squall import KidSquallLine

    if type(field) is HawaiianCumulus:
        return ("flow.kid.cumulus",)
    if type(field) is KidStratocumulus:
        return ("flow.kid.stratocumulus",)
    if type(field) is KidSquallLine:
        return ("flow.kid.squall", *kid_profile(field.profile))
    return ()


def kid_velocity(field):
    """All native wind conversions divide by the selected density."""
    scopes = kid_section(field)
    if not scopes:
        return ()
    return (scopes[0], *kid_profile(field.profile))


def eddy_velocity(eddy):
    """A supplied density model need not be the VOCALS atmosphere."""
    from particula.flow.profiles import VocalsProfile

    if type(eddy.profile) is VocalsProfile:
        return ("flow.eddy", "flow.vocals")
    return ("flow.eddy",)
