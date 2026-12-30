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


def _uses_native(model, base, *methods):
    """Check inherited methods without invoking user-supplied properties."""
    return issubclass(type(model), base) and all(
        getattr_static(model, name) is getattr_static(base, name)
        for name in ("__getattribute__", *methods)
    )


def _kid_source(profile, columns, *methods):
    """Require the original array and the values consumed by this query."""
    from particula.flow.kinematic.kid_profile import KidProfile

    if not _uses_native(profile, KidProfile, *methods):
        return ()
    if (
        getattr_static(type(profile), "table") is not KidProfile.table
        or getattr_static(type(profile), "_source_table")
        is not KidProfile._source_table
    ):
        return ()
    source = profile.__dict__.get("_source_table")
    if source is None:
        return ()
    table, original, case = source
    if (
        table is profile.__dict__.get("table")
        and type(case) is str
        and profile.__dict__.get("case") == case
        and table.shape == original.shape
        and table.dtype == original.dtype
        and np.array_equal(table[:, columns], original[:, columns])
    ):
        return (f"flow.kid.{case}.profile",)
    return ()


def kid_normalization(profile):
    """The squall maximum uses density on a fixed grid of its own."""
    return _kid_source(profile, (4,))


def kid_profile(profile, *args, **kwargs):
    """Density interpolation uses only height and transport density."""
    return _kid_source(profile, (0, 4), "_segment", "_value")


def kid_layer(profile, *args, **kwargs):
    """Slopes and layer integrals read the tabulated densities directly."""
    return _kid_source(profile, (0, 4), "_segment")


def kid_thermodynamics(profile, *args, **kwargs):
    """Atmospheric samples use height, temperature, pressure and vapor."""
    return _kid_source(profile, (0, 1, 2, 3), "_segment", "_value")


def _squall_sources(field, sources, *, gradient):
    """Combine distinct inputs to the requested part of the section."""
    if gradient:
        sources += _kid_source(
            field.profile, (0, 4), "_segment", "density_gradient"
        )
    cached = field.__dict__.get("_scale_source")
    if cached is not None and cached[0] is field.normalization:
        sources += cached[1]
    return tuple(dict.fromkeys(sources))


def _kid_case(field, time):
    """Check the concrete case before reading its published clock."""
    from particula.flow.kinematic.kid import HawaiianCumulus, KidStratocumulus
    from particula.flow.kinematic.kid_squall import KidSquallLine

    if type(field) is HawaiianCumulus:
        scope = "flow.kid.cumulus"
    elif type(field) is KidStratocumulus:
        scope = "flow.kid.stratocumulus"
    elif type(field) is KidSquallLine:
        scope = "flow.kid.squall"
    else:
        return None

    if (
        native_real(time)
        and not np.ndim(time)
        and 0 <= time <= type(field).duration
    ):
        return scope
    return None


def _kid_scopes(field, scope, query, *, warp=False):
    """Match the actual wind path separately from the density conversion."""
    from particula.flow.kinematic.kid import HawaiianCumulus
    from particula.flow.kinematic.kid_squall import KidSquallLine

    # Width and depth are class constants, unlike configurable peak
    # speeds. A replacement domain is outside the audited spatial cases.
    if "depth" in vars(field) or "width" in vars(field):
        return ()
    wind = query == "velocity"
    if warp and "_warp_parameters" in vars(field):
        return ()
    if wind and not warp and "section" in vars(field):
        return _density(field.profile)

    sources = ()
    if wind or type(field) is KidSquallLine:
        # The device interpolates table columns directly. Only NumPy
        # calls the configured profile's density method.
        sources = (
            _kid_source(field.profile, (0, 4))
            if warp
            else _density(field.profile)
        )
    if type(field) is KidSquallLine:
        sources = _squall_sources(
            field, sources, gradient=not warp and query != "streamfunction"
        )
    if type(field) is HawaiianCumulus and (
        "controls" in vars(field) or "_controls" in vars(field)
    ):
        return sources
    return (scope, *sources)


def kid_controls(field, time):
    """Select only the original Hawaiian forcing clock."""
    if not _kid_case(field, time) or "_controls" in vars(field):
        return ()
    return ("flow.kid.cumulus.controls",)


def kid_section(field, x, z, time):
    """A raw section can return finite results outside the forcing record."""
    scope = _kid_case(field, time)
    if not scope or not all(native_real(value) for value in (x, z)):
        return ()
    if (type(x) is not int and not np.isfinite(x).all()) or not np.all(
        (0 <= np.asarray(z)) & (np.asarray(z) <= type(field).depth)
    ):
        return ()
    return _kid_scopes(field, scope, "section")


def kid_streamfunction(field, x, z, time):
    """The validated scalar primitive discards both section derivatives."""
    scope = _kid_case(field, time)
    if not scope or "section" in vars(field):
        return ()
    return _kid_scopes(field, scope, "streamfunction")


def kid_velocity(field, xyz, time, *, device="cpu"):
    """All native wind conversions divide by the selected density."""
    scope = _kid_case(field, time)
    if not scope:
        return ()
    warp = not (isinstance(device, str) and device == "cpu")
    return _kid_scopes(field, scope, "velocity", warp=warp)


def _vocals(profile, *methods):
    """Check only the hydrostatic dependencies used on the selected path."""
    from particula.flow.profiles import VocalsProfile

    if _uses_native(
        profile, VocalsProfile, "_surface_temperature", "_lapse", *methods
    ):
        return ("flow.vocals",)
    return ()


def vocals_profile(profile, *args, **kwargs):
    """Inherited point queries may still use native thermodynamics."""
    return _vocals(profile, "_temperature", "sample")


def _density(profile):
    """Resolve the active atmosphere independently of its wind model."""
    return _kid_source(
        profile, (0, 4), "_segment", "_value", "density"
    ) or _vocals(profile, "_temperature", "sample", "density")


def eddy_velocity(eddy, *args, device="cpu", **kwargs):
    """Warp evaluates hydrostatics in the kernel instead of calling density."""
    if isinstance(device, str) and device == "cpu":
        return ("flow.eddy", *_density(eddy.profile))
    return ("flow.eddy", *_vocals(eddy.profile))
