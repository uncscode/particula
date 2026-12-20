"""Controlled spectral checks for the isolated CAMx CB6r5 NO2 branch.

Integrate actinic photon flux times absorption cross section times branch
yield (Bohn et al., 2008, Eq. 2, doi:10.5194/acpd-8-10301-2008).
This supplies a frequency history only. No physical spectrum, temperature
law or atmospheric radiation model is qualified here.
"""

from fractions import Fraction
from itertools import pairwise

from scipy.constants import c, h

from particula.dynamics.chemistry.catalog.closed_box import (
    BoxInputError,
    IncompatibleBoxInputError,
    _conditions,
    _fields,
    _number,
)
from particula.dynamics.chemistry.catalog.gas_forcing import _vector
from particula.dynamics.chemistry.catalog.photolysis import _read_photolysis
from particula.dynamics.chemistry.catalog.store import _json

_CHANNEL = (
    "camx:CB6r5@f1954108b1fc6ad31e0cee504af09d6e79e87ecf4b3446dee86f18d1"
    "e1bf08a6:catalog@5c406f091c63fb4c42ef103b73c0efd3800a5c0d06e5886eca0"
    "c93dfdc7a0fb9/1"
)
_DECLARATIONS = {
    "format": ("synthetic-no2-bins/1",),
    "angular_basis": ("actinic-4pi-at-box",),
    "wavelength_units": ("nm", "m"),
    "flux_units": ("photons/cm^2/s/nm", "W/m^2/m"),
    "absorption_units": ("cm^2/molecule", "m^2/molecule"),
}


def _check_contract(data, temperature):
    _fields(
        data,
        "spectrum",
        (
            *_DECLARATIONS,
            "branching_included",
            "temperature_K",
            "recipe",
            "version",
            "rights",
            "uncertainty",
            "band",
            "bins",
            "absorption",
            "branch_yield",
            "times_s",
            "flux",
            "qc",
            "interpolation",
            "max_gap_s",
        ),
    )
    for key, choices in _DECLARATIONS.items():
        if data[key] not in choices:
            raise IncompatibleBoxInputError(key, f"expected one of {choices}")
    if data["branching_included"] is not False:
        raise IncompatibleBoxInputError(
            "branching_included", "supply unweighted flux and absorption"
        )
    _number(data["temperature_K"], "temperature_K")
    if data["temperature_K"] != temperature:
        raise IncompatibleBoxInputError("temperature_K", "must match the box")
    for key in ("recipe", "version", "rights", "uncertainty"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise IncompatibleBoxInputError(key, "identify synthetic inputs")


def _coordinate(value: int | float) -> Fraction:
    """Keep integral coordinates exact and fractional ones decimal."""
    # The shortest spelling of an integral float can name a different
    # integer. Keep rational arithmetic through widths and midpoints.
    return Fraction(value if value.is_integer() else str(value))


def _check_clock(data, history):
    """Compare the validated native history with the original JSON numbers."""
    times = history["times_s"]
    gap = history["series"]["max_gap_s"]
    if tuple(data["times_s"]) != times:
        raise IncompatibleBoxInputError("times_s", "knot changes in binary64")
    if data["max_gap_s"] != gap:
        raise IncompatibleBoxInputError(
            "max_gap_s", "limit changes in binary64"
        )

    limit = _coordinate(gap)
    if any(b - a > limit for a, b in pairwise(map(_coordinate, times))):
        raise IncompatibleBoxInputError("max_gap_s", "interval exceeds limit")


def _interval(pair):
    _vector(pair, "wavelength")
    edges = [_coordinate(edge) for edge in pair]
    if len(edges) != 2 or not 0 < edges[0] < edges[1]:
        raise IncompatibleBoxInputError("wavelength", "need 0 < left < right")
    return edges[0], edges[1]


def _weights(data):
    """Form exact bin integrals per unit spectral density in declared units."""
    left, stop = _interval(data["band"])
    nm = 1 if data["wavelength_units"] == "nm" else 10**9
    area = 1 if data["absorption_units"] == "cm^2/molecule" else 10**4
    weights = []
    for pair, sigma, phi in zip(
        data["bins"],
        _vector(data["absorption"], "absorption"),
        _vector(data["branch_yield"], "branch_yield"),
        strict=True,
    ):
        start, end = _interval(pair)
        if start != left or end > stop:
            raise IncompatibleBoxInputError("bins", "gap, overlap or overrun")
        if phi > 1:
            raise IncompatibleBoxInputError("branch_yield", "must be in [0, 1]")
        weight = (end - start) * nm * area * Fraction(sigma) * Fraction(phi)
        if data["flux_units"] == "W/m^2/m":
            # Per m² per m to per cm² per nm, then E_photon = hc/lambda.
            # For constant energy density the midpoint integral is exact.
            midpoint_m = (start + end) * nm / (2 * 10**9)
            weight *= midpoint_m / (10**13 * Fraction(str(h)) * int(c))
        weights.append(weight)
        left = end
    if left != stop:
        raise IncompatibleBoxInputError("bins", "cover the entire band")
    return weights


def _integrate(row, weights):
    # Round once so intermediate scaling cannot turn a lit bin into darkness.
    flux = _vector(row, "flux")
    total = sum(
        Fraction(value) * weight
        for value, weight in zip(flux, weights, strict=True)
    )
    result = float(total)
    if total and not result:
        raise IncompatibleBoxInputError("flux", "positive J underflows")
    return result


def synthetic_no2_photolysis(*, inputs: dict, spectrum: dict) -> dict:
    """Supply branch-inclusive J for a synthetic NO2 → NO + O box check.

    Args:
        inputs: Closed gas inputs specifying fixed temperature in K and
            duration in s. Binding to the reviewed lock remains separate.
            Temperature, duration, time knots and the gap limit must retain
            their values when converted to binary64. Native time validation
            still applies, including the gap check on the shortest decimal
            representations of the times and limit.
        spectrum: Synthetic JSON mapping as in the gas chemistry guide.
            Each [left, right] bin (nm or m) has constant NO2 absorption
            (cm² or m² per molecule) and dimensionless branch yield.
            Flux is the local 4π actinic density (photons/cm²/s/nm or
            W/m²/m), one row per elapsed time, one column per bin.

    Returns:
        Detached particula.photolysis/1 mapping in 1/s. The series stores
        the synthetic recipe and inputs as JSON provenance. Neither input
        is mutated. No calendar dependence or extrapolation is supported.

    Raises:
        BoxInputError: Invalid declaration, grid, history or numeric domain.
    """
    try:
        temperature, _, duration = _conditions(inputs)
        for key, value in (
            ("temperature_K", temperature),
            ("duration_s", duration),
        ):
            if inputs[key] != value:
                raise IncompatibleBoxInputError(
                    key, "value changes in binary64"
                )
        provenance = _json(spectrum)
        _check_contract(spectrum, temperature)
        weights = _weights(spectrum)
        series = {
            "source": "model",
            "provenance": provenance,
            "interpolation": spectrum["interpolation"],
            "max_gap_s": spectrum["max_gap_s"],
            "values": [_integrate(row, weights) for row in spectrum["flux"]],
            "qc": spectrum["qc"],
        }
        history = _read_photolysis(
            {
                "format": "particula.photolysis/1",
                "channel": _CHANNEL,
                "branching_included": True,
                "units": "1/s",
                "times_s": spectrum["times_s"],
                "series": series,
            },
            _CHANNEL,
            duration,
        )
        _check_clock(spectrum, history)
        return dict(history, times_s=list(history["times_s"]))
    except BoxInputError:
        raise
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise IncompatibleBoxInputError("spectrum", str(exc)) from exc
