"""Opt-in evidence for CPU optics and the bundled spectrum editions."""

from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256

import numpy as np

from particula._citation_guard import seen_marks


def record(scope):
    """Record a contributing branch only inside a live collection."""
    if seen_marks() is not None:
        from particula.citations._collection import mark

        mark(scope)


def staged(func):
    """Roll back inner calculations if a later layer or tile fails."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        if seen_marks() is None:
            return func(*args, **kwargs)
        from particula.citations._collection import attempt

        with attempt() as accept:
            result = func(*args, **kwargs)
            accept()
            return result

    return wrapped


def array_result(scope):
    """Credit only finite, nonempty leaf results, including named tuples."""

    def decorate(func):
        @wraps(func)
        def wrapped(*args, **kwargs):
            if seen_marks() is None:
                return func(*args, **kwargs)
            from particula.citations._collection import _current, suppress

            if _current() is None:
                return func(*args, **kwargs)
            with suppress():
                result = func(*args, **kwargs)
            values = result if isinstance(result, tuple) else (result,)
            if all(
                (type(x) is np.ndarray or isinstance(x, np.generic))
                and x.dtype.kind in "fciub"
                and x.size
                and np.isfinite(x).all()
                for x in values
            ):
                record(scope)
            return result

        return wrapped

    return decorate


def record_amplitudes(counts, s1, s2):
    """Exclude empty angles, skipped series and invalid amplitudes."""
    if (
        seen_marks() is not None
        and s1.size
        and np.any(counts >= 1)
        and np.isfinite(s1).all()
        and np.isfinite(s2).all()
    ):
        record("optics.angular")


# Direct predictions retain every group. Inverse calls project the same
# bulk arrays onto a detector, independently of any derivative seeds.
_response = ContextVar("optics_response", default=None)


def contributing_particles(density, index=None):
    """Require an occupied bin in a group retained by the detector."""
    if seen_marks() is None:
        return nullcontext()
    active = density > 0
    response = _response.get()
    if response is not None:
        extinction, scattering, absorption = np.any(response, axis=0).T
        # The efficiency reduction sets lossless absorption to zero
        # independently of the multipole sums.
        absorbing = index is None or index.imag != 0
        active &= (extinction | scattering)[:, None] | (
            absorption[:, None] & absorbing
        )
    if index is not None:
        # Retrieval uses a unit medium. Matched bins skip the Mie series.
        active &= index != 1
    return contributing(np.any(active))


def trial_prediction(evaluate, point, seeds, response=None):
    """Cache forward evidence with its result, without accepting a trial."""
    if seen_marks() is None:
        return evaluate(point, seeds), ()
    from particula.citations._collection import _current, attempt

    with attempt():
        token = _response.set(response)
        try:
            result = evaluate(point, seeds)
        finally:
            _response.reset(token)
        frame = _current()
        if frame is None or not frame.uses:
            return result, ()
        bulk, _ = result
        if (
            type(bulk) is not np.ndarray
            or not bulk.size
            or not np.isfinite(bulk).all()
        ):
            return result, ()
        return result, tuple(frame.uses)


def contributing(selected):
    """Mask intermediate spectra that will be discarded or replaced."""
    if selected or seen_marks() is None:
        return nullcontext()
    from particula.citations._collection import suppress

    return suppress()


# SHA-256 of the loaded little-endian float64 fields, in C order.
# Check the consumed fields even on a cache hit. Columns that the caller
# replaces cannot establish or invalidate the identities of other fields.
_TSIS = (
    "4674476d2aacc7ae5a9c8e41b631264fb924348936bdeb4b0365e3fc2c54eaea",
    "4170e49cc2d451e068ef468a23924dc9a47f219734d9c4aaa6015c56a8ccf62d",
)
_PROFILE = (
    "6841226ed1902b33bbdf5c042a2c75024206d49abd134bbb49369f1eb03c9b79",
    "c40322e3b2622e3afb08e0af332f6e0c97ca35bdcab259af0c3096ed44fabaa7",
)
# Node count, wavelengths, band edges, weights and layer absorption depths.
_GRIDS = {
    "full": (
        4082,
        "295a1cba4055fbbd47eabe708ec147d60139a637c0d2286a78bb56cefe6a6e5f",
        "918a5c0b387add183c13984845e8380355e192f6586db114a9c2a01a4225e5da",
        "f8aa8ad34928190864d2e441cd16e15de958e39a7e79a4b5fc0321fda921e327",
        "4c0ea087a7e8eb86ba790b82b699bc73b15ef829e32d5f767f3104a9eebac613",
    ),
    "reduced": (
        217,
        "923a360ddca5fec8b77754b54ec8f0061bd057994005332df91fd6208d9f07cb",
        "5ffee61e5936dd687f53ebff973d95080af4923921c429716c4d7b1f1aa1a384",
        "ce7c69071520e7662c031c8fde2d56cc2a2274d359a43ae6e013f6b2d6ea92f9",
        "3bde0a0f661f33846c6d853967705ac58d3ae81bf984ce5da965474258b2f6a1",
    ),
}


def _matches(values, shape, digest):
    return (
        type(values) is np.ndarray
        and values.shape == shape
        and values.dtype == np.float64
        and sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()
        == digest
    )


def record_sun(nm, flux):
    """Identify the binned extension independently of its interpolation."""
    if seen_marks() is None:
        return
    from particula.citations._collection import _current

    if (
        _current() is not None
        and _matches(nm, (3722,), _TSIS[0])
        and _matches(flux, (3722,), _TSIS[1])
    ):
        record("optics.tsis")


def record_reference(data, grid, *, custom, pressure, absorption):
    """Identify retained fields, including band edges on a custom grid."""
    if seen_marks() is None or type(data) is not dict or type(grid) is not str:
        return
    from particula.citations._collection import _current

    if _current() is None:
        return
    count, wave, bounds, weight, depth = _GRIDS[grid]
    heights = _matches(data.get("interface_height_m"), (50,), _PROFILE[0])
    if (
        pressure
        and heights
        and _matches(data.get("pressure_pa"), (50,), _PROFILE[1])
    ):
        record("optics.pressure")
    if not _matches(data.get("band_bounds_m"), (count, 2), bounds):
        return
    nodes = _matches(data.get("wavelength_m"), (count,), wave) and _matches(
        data.get("weight_m"), (count,), weight
    )
    if nodes or custom:
        record(f"optics.grid.{grid}")
    if (
        absorption
        and heights
        and nodes
        and _matches(data.get("absorption_tau"), (49, count), depth)
    ):
        record("optics.absorption")
