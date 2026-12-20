"""Numerical oracles for synthetic, box-local spectral photolysis."""

import json
from copy import deepcopy
from itertools import pairwise

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog.closed_box import BoxInputError
from particula.dynamics.chemistry.catalog.spectral_photolysis import (
    synthetic_no2_photolysis,
)
from scipy.integrate import quad

_BOX = {
    "format": "particula.closed-gas-inputs/1",
    "temperature_K": 298,
    "duration_s": 10,
    "pressure_Pa": 101325,
    "provenance": "Unit test",
    "units": "mol/m^3",
    "columns": [],
}


@pytest.fixture
def spectrum():
    """Two unequal bins, constant at t=0 and dark at t=10 s."""
    return {
        "format": "synthetic-no2-bins/1",
        "recipe": "Invented two-bin control",
        "version": "1",
        "rights": "MIT",
        "uncertainty": "Defined numbers only",
        "angular_basis": "actinic-4pi-at-box",
        "branching_included": False,
        "temperature_K": 298,
        "wavelength_units": "nm",
        "band": [300, 340],
        "bins": [[300, 310], [310, 340]],
        "absorption_units": "cm^2/molecule",
        "absorption": [2e-19, 2e-19],
        "branch_yield": [0.25, 0.25],
        "flux_units": "photons/cm^2/s/nm",
        "times_s": [0, 10],
        "flux": [[1e15, 1e15], [0, 0]],
        "qc": [0, 0],
        "max_gap_s": 10,
        "interpolation": "previous",
    }


def _values(data):
    return synthetic_no2_photolysis(inputs=_BOX, spectrum=data)["series"][
        "values"
    ]


def test_constant_and_dark(spectrum):
    """40 nm × 1e15 × 2e-19 × 0.25 = 0.002/s. Keep provenance detached."""
    before = deepcopy(spectrum)
    history = synthetic_no2_photolysis(inputs=_BOX, spectrum=spectrum)
    assert spectrum == before
    spectrum["flux"][0][0] = spectrum["qc"][0] = spectrum["times_s"][0] = 1
    assert history["times_s"] == [0, 10]
    assert history["branching_included"] is True
    assert history["units"] == "1/s"
    series = history["series"]
    assert series["qc"] == [0, 0]
    assert series["interpolation"] == "previous"
    assert series["source"] == "model"
    assert json.loads(series["provenance"]) == before
    np.testing.assert_allclose(series["values"], [0.002, 0], rtol=1e-14, atol=0)


@pytest.mark.parametrize("metres", [True, False])
@pytest.mark.parametrize("square_metres", [True, False])
@pytest.mark.parametrize("energy", [True, False])
def test_structured_quadrature(spectrum, metres, square_metres, energy):
    """Integrate independently in SI using the exact SI definitions of h, c."""
    if metres:
        spectrum.update(
            wavelength_units="m",
            band=[3e-7, 3.4e-7],
            bins=[[3e-7, 3.1e-7], [3.1e-7, 3.4e-7]],
        )
    spectrum.update(absorption=[3e-19, 5e-19], branch_yield=[0.8, 0.2])
    if square_metres:
        spectrum.update(
            absorption_units="m^2/molecule", absorption=[3e-23, 5e-23]
        )
    if energy:
        spectrum.update(flux_units="W/m^2/m", flux=[[2e9, 7e9], [0, 0]])
    else:
        spectrum["flux"][0] = [2e15, 7e15]

    def integrand(wave):
        blue = wave < 3.1e-7
        density = 2e28 if blue else 7e28  # photons/m²/s/m
        if energy:
            density = (
                (2e9 if blue else 7e9) * wave / (6.62607015e-34 * 299792458)
            )
        return density * (3e-23 * 0.8 if blue else 5e-23 * 0.2)

    expected, _ = quad(integrand, 3e-7, 3.4e-7, points=[3.1e-7], epsabs=1e-18)
    np.testing.assert_allclose(
        _values(spectrum), [expected, 0], rtol=1e-12, atol=0
    )


def test_refinement(spectrum):
    """Midpoint sampling of x² on [0, 1] should converge at second order."""
    errors = []
    for count in (4, 8, 16, 32):
        bins = list(pairwise(np.linspace(300, 340, count + 1).tolist()))
        x = [(a + b - 600) / 80 for a, b in bins]
        spectrum.update(
            bins=bins,
            flux=[[1e15 * t for t in x], [0] * count],
            absorption=[1e-18] * count,
            branch_yield=x,
        )
        errors.append(abs(_values(spectrum)[0] - 0.04 / 3))
    np.testing.assert_allclose(
        np.array(errors[:-1]) / errors[1:], 4, rtol=1e-11
    )


@pytest.mark.parametrize(
    "change",
    [
        {"format": "measurement"},
        {"angular_basis": "direct-normal"},
        {"angular_basis": "diffuse-horizontal"},
        {"angular_basis": ""},
        {"flux_units": "W/m^2"},
        {"flux": [1, 2]},
        {"flux": [[0], [0, 1]]},
        {"flux": [[0, 1]]},
        {"flux": [[1, -1], [0, 0]]},
        {"flux": [[float("nan"), 1], [0, 0]]},
        {"flux": [[True, 0], [0, 0]]},
        {"branching_included": True},
        {"branching_included": 0},
        {"secondary_scale": 0.5},
        {"branch_yield": [0, 1.01]},
        {"branch_yield": [1]},
        {"absorption": [1, -1]},
        {"absorption_units": "m^2/mol"},
        {"bins": [[300, 310], [311, 340]]},
        {"bins": [[300, 310], [309, 340]]},
        {"bins": [[300, 300], [300, 340]]},
        {"band": [300, 341]},
        {"band": [301, 340]},
        {"band": [300, 339]},
        {"temperature_K": 294},
        {"recipe": ""},
        {"rights": " "},
        {"uncertainty": None},
        {"times_s": [0, 9]},
        {"qc": [0, 1]},
        {"max_gap_s": 9},
        {"origin_utc": "local noon"},
        {"absorption": [1e-300] * 2, "flux": [[1e-100] * 2, [0] * 2]},
        {"absorption": [1e-300] * 2, "flux": [[1e-12] * 2, [0] * 2]},
        {"absorption": [1e308, 0]},
    ],
)
def test_reject_invalid_spectra(spectrum, change):
    """Fail closed even when an incomplete bin or row would appear dark."""
    spectrum.update(change)
    with pytest.raises(BoxInputError):
        _values(spectrum)


@pytest.mark.parametrize(
    "key", ["angular_basis", "bins", "version", "branch_yield"]
)
def test_missing_declaration(spectrum, key):
    """Require explicit spectral and provenance information."""
    del spectrum[key]
    with pytest.raises(BoxInputError, match=key):
        _values(spectrum)


def test_integer_gap(spectrum):
    """An integer edge must not round onto its neighbor and conceal a gap."""
    edge = 2**53
    spectrum.update(
        band=[edge - 2, edge + 4],
        bins=[[edge - 2, edge], [edge + 1, edge + 4]],
    )
    with pytest.raises(BoxInputError, match="gap"):
        _values(spectrum)


@pytest.mark.parametrize("right_type", [float, int])
def test_integral_float_edge(spectrum, right_type):
    """Two 16 nm bins share an edge even if its float prints four nm high."""
    n = 2**55
    edge = float(n + 48)
    spectrum.update(
        band=[n + 32, n + 64],
        bins=[[n + 32, edge], [right_type(edge), n + 64]],
        absorption=[1e-18, 1e-18],
        branch_yield=[0.2, 0.8],
    )
    # 1e15 × 1e-18 × (0.2 × 16 + 0.8 × 16) = 0.016/s.
    np.testing.assert_allclose(
        _values(spectrum), [0.016, 0], rtol=1e-14, atol=0
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_reject_gap_or_overlap_hidden_by_float_spelling(spectrum, reverse):
    """The shortest float spelling must not join unequal boundaries."""
    n = 2**55
    left, right = float(n + 48), n + 52
    if reverse:
        left, right = right, left
    spectrum.update(
        band=[n + 32, n + 64],
        bins=[[n + 32, left], [right, n + 64]],
    )
    with pytest.raises(BoxInputError, match="gap, overlap"):
        _values(spectrum)


def test_decimal_wavelength_width(spectrum):
    """Fractional edges keep the two declared 0.001 nm widths."""
    spectrum.update(
        band=[350, 350.002],
        bins=[[350, 350.001], [350.001, 350.002]],
    )
    np.testing.assert_allclose(_values(spectrum), [1e-7, 0], rtol=1e-14, atol=0)


def _pulse(spectrum, times, gap, duration):
    """Place a stepped pulse in the last interval of a long dark history."""
    spectrum.update(
        times_s=times,
        max_gap_s=gap,
        flux=[[0, 0]] * (len(times) - 2) + [[5e15, 5e15], [0, 0]],
        qc=[0] * len(times),
    )
    return synthetic_no2_photolysis(
        inputs=dict(_BOX, duration_s=duration), spectrum=spectrum
    )


_N = 2**53


@pytest.mark.parametrize(
    "times,gap,duration",
    [
        ([0, _N], _N, _N + 1),  # shortened box
        ([0, _N + 1], _N, _N + 1),  # excess gap hidden by rounding
        ([0, _N + 1], _N, _N),  # overshoot
        ([0, _N + 4], _N + 3, _N + 4),  # limit rounded up
        ([0, _N], _N + 1, _N),  # limit rounded down
        ([0, _N, _N + 3, _N + 6], _N, _N + 6),  # shifted pulse
        # Both endpoints and the limit fit binary64, but their shortest
        # decimal spellings hide a one-second excess in the last gap.
        ([0, 255, 2**60 + 256], 2**60, 2**60 + 256),
    ],
)
def test_reject_changed_clock(spectrum, times, gap, duration):
    """Do not emit a history that disagrees with its declared exposure."""
    with pytest.raises(BoxInputError, match="times_s|duration_s|max_gap_s"):
        _pulse(spectrum, times, gap, duration)


@pytest.mark.parametrize(
    "box,declared", [(_N, _N + 1), (_N + 1, _N), (_N + 1, _N + 1)]
)
def test_reject_rounded_temperature(spectrum, box, declared):
    """Matching rounded floats cannot establish a common temperature."""
    spectrum["temperature_K"] = declared
    with pytest.raises(BoxInputError, match="temperature_K"):
        synthetic_no2_photolysis(
            inputs=dict(_BOX, temperature_K=box), spectrum=spectrum
        )


def test_exact_large_clock(spectrum):
    """Representable integers above 2**53 preserve a four-second pulse."""
    times = [0, _N, _N + 2, _N + 6]
    history = _pulse(spectrum, times, _N + 2, times[-1])
    assert history["times_s"] == times
    assert history["series"]["max_gap_s"] == _N + 2
    start, stop = history["times_s"][-2:]
    assert (stop - start) * history["series"]["values"][-2] == pytest.approx(
        0.04, rel=1e-14, abs=0
    )


def test_native_gap_check_still_applies(spectrum):
    """The native decimal gap check can reject an exact binary64 schedule."""
    n = 2**55
    with pytest.raises(BoxInputError, match="interval exceeds max_gap_s"):
        _pulse(spectrum, [0, 48, n + 48], n, n + 48)


def test_exact_temperature_and_decimal_clock(spectrum):
    """Retain ordinary decimal gap semantics and exact large temperatures."""
    spectrum.update(
        temperature_K=_N + 2,
        times_s=[0, 0.1, 0.4],
        max_gap_s=0.3,
        flux=[[0, 0]] * 3,
        qc=[0] * 3,
    )
    history = synthetic_no2_photolysis(
        inputs=dict(_BOX, temperature_K=float(_N + 2), duration_s=0.4),
        spectrum=spectrum,
    )
    assert history["times_s"] == [0, 0.1, 0.4]
