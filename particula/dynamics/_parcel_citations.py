"""Selection boundaries for parcel trajectories and heating calculations."""

from functools import wraps

import numpy as np

from particula._citation_guard import native_real, seen_marks


def accepted(*dependencies):
    """Keep nested observations provisional through final output checks."""

    def decorate(func):
        bindings = {key: func.__globals__[key] for key in dependencies}

        def native():
            return all(
                func.__globals__.get(key) is original
                for key, original in bindings.items()
            )

        @wraps(func)
        def wrapped(*args, **kwargs):
            if seen_marks() is None:
                return func(*args, **kwargs)
            from particula.citations._collection import attempt

            with attempt() as accept:
                eligible = native()
                result = func(*args, **kwargs)
                if eligible and native():
                    accept()
                return result

        return wrapped

    return decorate


def record(*scopes):
    """Record methods selected by a completed calculation."""
    if seen_marks() is not None:
        from particula.citations._collection import mark

        for scope in scopes:
            mark(scope)


def growth():
    """Shared squared-radius law in closed parcels and forced replay."""
    record(
        "parcel.growth",
        "parcel.equilibrium",
        "gas.thermal_conductivity",
        "gas.vapor_pressure.clausius_clapeyron",
    )


def multivapor(result, enabled, native_conductivity):
    """Use accepted output, never the activity callbacks in Radau trials."""
    if seen_marks() is None:
        return
    if not all(
        np.isfinite(field).all()
        for field in (
            result.pressure,
            result.temperature,
            result.volume,
            result.height,
            result.vapor,
            result.liquid,
            result.masses,
            result.wet_radius,
            result.supersaturation,
        )
    ):
        return
    record("parcel.multivapor", "gas.vapor_pressure.clausius_clapeyron")
    state = result.initial
    if np.any(enabled) and np.any(state.number > 0):
        record("parcel.surface_balance")
        if native_conductivity:
            record("gas.thermal_conductivity")


def water(exchange, mass, thermal, *, native_solver=True, native_growth=True):
    """Distinguish the integrated budgets from optional phase exchange."""
    if seen_marks() is None or not native_solver:
        return
    record("parcel.thermodynamics", "gas.vapor_pressure.clausius_clapeyron")
    if (
        native_growth
        and (
            exchange is True
            or type(exchange) is np.bool_
            or native_real(exchange)
        )
        and exchange
    ):
        growth()
        if mass is not None:
            record("parcel.mass_accommodation")
        if thermal is not None:
            record("parcel.thermal_accommodation")


def replay(history, first_bin):
    """Only new intervals with represented particles use the growth law."""
    if seen_marks() is not None and len(history) > 1:
        record("parcel.replay", "gas.vapor_pressure.clausius_clapeyron")
        if np.any(history[1:, :, first_bin::3] > 0):
            growth()
