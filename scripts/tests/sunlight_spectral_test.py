"""Independent conversion checks and rejection controls for synthetic J."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import pairwise
from math import nextafter

import pytest
from particula.dynamics.chemistry.catalog.spectral_photolysis import (
    synthetic_no2_photolysis,
)
from scipy.constants import c, h
from scipy.integrate import quad
from studies.sunlight import spectral
from studies.sunlight.spectral import Cell, Quadrature, Spectrum, integrate

CASE = spectral.load_case()
FIX = CASE["fixture"]
CELLS = tuple(Cell(a, b) for a, b in pairwise(FIX["vacuum_edges_nm"]))
FIELD = tuple(FIX["scalar_energy_W_m2_m"])
SPEC = Spectrum(
    cells=CELLS,
    kind="density",
    units="W/m^2/m",
    angular_basis="actinic-4pi-at-box",
    coordinates="vacuum-nm",
    temperature_k=275.154,
    pressure_pa=79397.239,
    branching_included=False,
    source="original-synthetic",
    times_s=(0, 10, 20),
    flux=(FIELD, (0, 0, 0), tuple(2 * x for x in FIELD)),
)
PHOTONS = replace(SPEC, units="photons/cm^2/s/nm", flux=((1e15,) * 3,) * 3)


def test_energy():
    """Compare every term with SI quadrature and the analytic first moment."""
    result = integrate(SPEC)
    expected = []
    for lo, hi, sigma, y in [
        (350, 352, 2e-23, 1),
        (352, 355, 4e-23, 0.25),
        (355, 356, 1e-23, 0),
    ]:
        expected.append(
            quad(
                lambda x, sigma=sigma, y=y: 1e8 * x / (h * c) * sigma * y,
                lo * 1e-9,
                hi * 1e-9,
                epsabs=0,
                epsrel=1e-13,
            )[0]
        )
    for row, scale in zip(result.bands_per_s, (1, 0, 2), strict=True):
        assert row == pytest.approx(
            [scale * x for x in expected], rel=1e-12, abs=0
        )
    exact = (
        1e8
        * (2e-23 * (352**2 - 350**2) + 1e-23 * (355**2 - 352**2))
        * 1e-18
        / (2 * h * c)
    )
    assert result.history["series"]["values"] == pytest.approx(
        [exact, 0, 2 * exact], rel=1e-12, abs=0
    )


def test_photons():
    """Bin totals omit a second width. Node spacing is not a weight."""
    totals = replace(
        PHOTONS,
        kind="integral",
        units="photons/cm^2/s",
        flux=((2e15, 3e15, 1e15),) * 3,
    )
    grid = (Quadrature(350, 352, (350.1, 351.4), (0.5e-9, 1.5e-9)), *CELLS[1:])
    nodes = replace(PHOTONS, cells=grid, flux=((4e15, 0, 1e15, 1e15),) * 3)
    for spec in (PHOTONS, totals, nodes):
        result = integrate(spec)
        assert result.bands_per_s == ((4e-4, 3e-4, 0),) * 3
        assert result.history["series"]["values"] == [7e-4] * 3
    energy = replace(SPEC, cells=grid, flux=((4e8, 0, 0, 0),) * 3)
    assert integrate(energy).bands_per_s[0][0] == pytest.approx(
        4e8 * 350.1e-9 * 0.5e-9 * 2e-23 / (h * c), rel=1e-12, abs=0
    )


def test_line_crossing():
    """Move a 0.001 nm line across the invented 355 nm cutoff."""
    cells = tuple(
        Cell(a, b) for a, b in pairwise((350, 352, 354.999, 355, 355.001, 356))
    )
    line = replace(
        PHOTONS,
        cells=cells,
        flux=((0, 0, 1e18, 0, 0), (0, 0, 0, 1e18, 0), (0,) * 5),
    )
    assert integrate(line).history["series"]["values"] == [1e-4, 0, 0]


@pytest.mark.parametrize("spec", [SPEC, PHOTONS])
def test_overlap(spec):
    """Compare only J with the isolated channel on common constant bins."""
    isolated = synthetic_no2_photolysis(
        inputs=dict(
            format="particula.closed-gas-inputs/1",
            temperature_K=275.154,
            duration_s=20,
            pressure_Pa=79397.239,
            provenance="test",
            units="mol/m^3",
            columns=[],
        ),
        spectrum=dict(
            format="synthetic-no2-bins/1",
            recipe="invented",
            version="1",
            rights="MIT",
            uncertainty="exact",
            angular_basis=spec.angular_basis,
            branching_included=False,
            temperature_K=275.154,
            wavelength_units="nm",
            band=[350, 356],
            bins=[[350, 352], [352, 355], [355, 356]],
            absorption_units="cm^2/molecule",
            absorption=FIX["absorption_cm2_per_molecule"],
            branch_yield=FIX["branch_fraction"],
            flux_units=spec.units,
            times_s=list(spec.times_s),
            flux=list(map(list, spec.flux)),
            qc=[0] * 3,
            max_gap_s=300,
            interpolation="linear",
        ),
    )
    result = integrate(spec)
    assert result.history["series"]["values"] == pytest.approx(
        isolated["series"]["values"], rel=1e-12, abs=0
    )
    assert result.history["channel"] == "light"
    assert result.history["origin_utc"] == CASE["utc"][0]
    assert result.history["branching_included"] is True
    assert (
        result.history_sha256
        == sha256(
            json.dumps(
                result.history, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
    )
    assert (
        result.history_sha256
        != integrate(replace(spec, times_s=(0, 11, 20))).history_sha256
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(angular_basis="irradiance"),
        dict(coordinates="air-nm"),
        dict(branching_included=True),
        dict(branching_included=0),
        dict(source="external"),
        dict(temperature_k=298),
        dict(pressure_pa=101325),
        dict(kind="integral"),
        dict(units="photons/cm^2/s"),
        dict(units="W/m^2/nm"),
        *(
            dict(flux=((x, 0, 0),) * 3)
            for x in (-1, True, 1e-300, float("inf"), float("nan"))
        ),
        dict(
            kind="integral",
            units="photons/cm^2/s",
            cells=(Quadrature(350, 352, (351,), (2e-9,)), *CELLS[1:]),
        ),
    ],
)
def test_reject(changes):
    """Fail closed on declarations and arithmetic loss."""
    with pytest.raises(ValueError):
        integrate(replace(SPEC, **changes))


@pytest.mark.parametrize(
    "times", [(0,), (1, 10, 20), (0, 10, 9), (0, 0, 20), (0, 10, 311)]
)
def test_invalid_clock(times):
    """Keep a complete flux row at each invalid time."""
    with pytest.raises(ValueError, match="invalid synthetic clock"):
        integrate(replace(SPEC, times_s=times, flux=(FIELD,) * len(times)))


@pytest.mark.parametrize(
    "flux,reason",
    [
        ((FIELD,) * 2, "shorter"),
        ((FIELD,) * 4, "longer"),
        ((FIELD[:2],) * 3, "longer"),
        ((FIELD + (1e8,),) * 3, "shorter"),
    ],
)
def test_flux_shape(flux, reason):
    """Check each direction of the row and sample count mismatches."""
    with pytest.raises(ValueError, match=f"argument 2 is {reason}"):
        integrate(replace(SPEC, flux=flux))


def test_incomplete_support():
    """Dropping the zero-yield band leaves a well-shaped partial spectrum."""
    with pytest.raises(ValueError, match="incomplete support"):
        integrate(replace(SPEC, cells=CELLS[:-1], flux=(FIELD[:2],) * 3))


@pytest.mark.parametrize(
    "cells",
    [
        (Cell(349, 352), *CELLS[1:]),
        (Cell(351, 352), *CELLS[1:]),
        (Cell(350, 351), Cell(351.5, 352), *CELLS[1:]),
        (Cell(350, 351), Cell(351, 350.5), Cell(350.5, 352), *CELLS[1:]),
        (Cell(350, 351), *CELLS[1:]),
        (CELLS[0], Cell(351, 355), CELLS[2]),
        (Cell(350, 353), Cell(353, 355), CELLS[2]),
        (Cell(350, 350), *CELLS),
        (*CELLS, Cell(356, 357)),
    ],
)
def test_invalid_support(cells):
    """Keep one sample per cell for gaps, overlaps and unresolved edges."""
    with pytest.raises(ValueError, match="resolve contiguous support"):
        integrate(replace(SPEC, cells=cells, flux=((1e8,) * len(cells),) * 3))


def test_contiguous_split():
    """Splitting a constant band preserves J at the maximum legal gap."""
    split = replace(
        SPEC,
        cells=(Cell(350, 351), Cell(351, 352), *CELLS[1:]),
        times_s=(0, 300),
        flux=((1e8,) * 4,) * 2,
    )
    result = integrate(split)
    baseline = integrate(SPEC)
    assert result.history["times_s"] == [0, 300]
    assert result.bands_per_s == (baseline.bands_per_s[0],) * 2
    assert (
        result.history["series"]["values"]
        == [baseline.history["series"]["values"][0]] * 2
    )


@pytest.mark.parametrize(
    "nodes,reason", [((), "longer"), ((350.5, 351.5), "shorter")]
)
def test_node_count(nodes, reason):
    """Match the row size that silent truncation would otherwise accept."""
    cell = Quadrature(350, 352, nodes, (2e-9,))
    row = FIELD[1:] if not nodes else FIELD
    with pytest.raises(ValueError, match=f"argument 2 is {reason}"):
        integrate(replace(SPEC, cells=(cell, *CELLS[1:]), flux=(row,) * 3))


@pytest.mark.parametrize(
    "weights,reason",
    [
        ((0, 2e-9), "invalid quadrature node or weight"),
        ((-1e-9, 3e-9), "finite nonnegative number"),
        ((0.5e-9, 0.5e-9), "weights must integrate a constant"),
    ],
)
def test_invalid_weights(weights, reason):
    """Use ordered nodes and isolate positivity from total width."""
    cell = Quadrature(350, 352, (350.5, 351.5), weights)
    with pytest.raises(ValueError, match=reason):
        integrate(
            replace(SPEC, cells=(cell, *CELLS[1:]), flux=((1e8,) * 4,) * 3)
        )


@pytest.mark.parametrize(
    "path,value",
    [
        (("extra",), 0),
        (("fixture", "extra"), 0),
        (("wet_ppb_NO_NO2_O3", "extra"), 0),
        (("fixture", "branch_fraction", 0), True),
        (("fixture", "branch_fraction", 1), 1.01),
        (("fixture", "branch_fraction", 2), -0.1),
        (("fixture", "branching_included"), True),
        (("fixture", "absorption_cm2_per_molecule", 1), 1e-19),
        (("wet_ppb_NO_NO2_O3", "clean", 0), False),
        (("station",), "klam"),
        *(
            ((name, 0), True)
            for name in (
                "light_orders",
                "titration_orders",
                "nitrogen_atoms",
                "oxygen_atoms",
                "light_net",
                "titration_net",
            )
        ),
    ],
)
def test_rehashed(monkeypatch, tmp_path, path, value):
    """An edited ledger cannot authorize replacement v1 inputs."""
    case = spectral.load_case()
    target = case
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    raw = json.dumps(case).encode()
    ledger = (spectral._ROOT / "sources.md").read_text(encoding="utf-8")
    (tmp_path / "sources.md").write_text(
        ledger.replace(spectral._CASE, sha256(raw).hexdigest()),
        encoding="utf-8",
    )
    (tmp_path / "case-v1.json").write_bytes(raw)
    monkeypatch.setattr(spectral, "_ROOT", tmp_path)
    expected = (
        "numeric"
        if type(value) is bool and path[-1] != "branching_included"
        else "fields"
        if path[-1] in ("extra", "branching_included")
        else "yield"
        if "branch_fraction" in path
        else "identity"
    )
    with pytest.raises(ValueError, match=expected):
        integrate(SPEC)


def test_ledger_and_duplicate(monkeypatch, tmp_path):
    """A stray digest and duplicate nested key must both fail."""
    raw = (spectral._ROOT / "case-v1.json").read_bytes()
    (tmp_path / "case-v1.json").write_bytes(raw)
    (tmp_path / "sources.md").write_text(spectral._CASE, encoding="utf-8")
    monkeypatch.setattr(spectral, "_ROOT", tmp_path)
    with pytest.raises(ValueError, match="ledger"):
        integrate(SPEC)
    (tmp_path / "case-v1.json").write_bytes(
        raw.replace(b'"fixture": {', b'"fixture": {"source": 0,')
    )
    with pytest.raises(ValueError, match="duplicate"):
        integrate(SPEC)


def test_endpoint():
    """A node on an internal edge belongs to the next band."""
    spec = replace(
        PHOTONS,
        cells=(
            CELLS[0],
            Quadrature(352, 355, (352,), (3e-9,)),
            Quadrature(355, 356, (356,), (1e-9,)),
        ),
    )
    assert integrate(spec).bands_per_s == integrate(PHOTONS).bands_per_s


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0)])
def test_mapping_order(order):
    """Sorted JSON keys must never hide order-dependent flux samples."""
    row = dict.fromkeys(order, 1e8)
    with pytest.raises(ValueError, match="tuple"):
        integrate(replace(SPEC, flux=(row,) * 3))


@pytest.mark.parametrize("invalid", [{}, set(), [], "123", b"123", None, 1])
@pytest.mark.parametrize(
    "field", ["times_s", "flux", "row", "cells", "nodes_nm", "weights_m"]
)
def test_container_types(invalid, field):
    """Reject malformed containers before interpreting their contents."""
    if field in ("nodes_nm", "weights_m"):
        cell = Quadrature(350, 352, (351,), (2e-9,))
        cells = (replace(cell, **{field: invalid}), *CELLS[1:])
        spec = replace(SPEC, cells=cells)
    elif field == "row":
        spec = replace(SPEC, flux=(invalid,) * 3)
    else:
        spec = replace(SPEC, **{field: invalid})
    with pytest.raises(ValueError, match="tuple"):
        integrate(spec)


def test_record_types():
    """Only concrete study records define the provenance being hashed."""
    with pytest.raises(ValueError, match="Spectrum"):
        integrate(vars(SPEC))
    with pytest.raises(ValueError, match="Cell"):
        integrate(replace(SPEC, cells=(vars(CELLS[0]), *CELLS[1:])))


def _isolate_cell(cell, samples):
    """Illuminate only one subinterval of the first molecular band."""
    cells = (
        Cell(350, cell.left_nm),
        cell,
        Cell(cell.right_nm, 352),
        *CELLS[1:],
    )
    return replace(PHOTONS, cells=cells, flux=((0, *samples, 0, 0, 0),) * 3)


@pytest.mark.parametrize(
    "left,right,width_nm,expected",
    [
        (350.1, 351.4, 1.3, 2.6e-4),
        (351.0, 351.001, 0.001, 2e-7),
        (351.0, nextafter(351.0, 352.0), 6e-14, 1.2e-17),
    ],
)
def test_quadrature_widths(left, right, width_nm, expected):
    """Both weight conventions retain the exact decimal line integral."""
    edge = _isolate_cell(Cell(left, right), (1e15,))
    assert integrate(edge).bands_per_s[0][0] == expected
    for width in (width_nm * 1e-9, (right - left) * 1e-9):
        cell = Quadrature(left, right, (left,), (width,))
        spec = _isolate_cell(cell, (1e15,))
        assert integrate(spec).bands_per_s == integrate(edge).bands_per_s
        for factor in (0, 1e9, 1.001, 1 + 1.1e-14, 1 - 1.1e-14):
            wrong = replace(cell, weights_m=(width * factor,))
            with pytest.raises(ValueError, match="weights"):
                integrate(_isolate_cell(wrong, (1e15,)))


def test_split_weights():
    """Keep the 1:3 ratio across a narrow cell with nonuniform flux."""
    width = (351.001 - 351.0) * 1e-9
    cell = Quadrature(
        351, 351.001, (351.0001, 351.0007), (width / 4, 3 * width / 4)
    )
    spec = _isolate_cell(cell, (4e15, 0))
    assert integrate(spec).bands_per_s[0][0] == pytest.approx(
        2e-7, rel=1e-15, abs=0
    )


@pytest.mark.parametrize(
    "field", ["units", "kind", "angular_basis", "source", "coordinates"]
)
def test_declarations_require_strings(field):
    """Reject unhashable labels and subclasses before comparing declarations."""

    class Label(str):
        pass

    for invalid in ([], {}, Label(getattr(SPEC, field))):
        with pytest.raises(ValueError, match="string"):
            integrate(replace(SPEC, **{field: invalid}))


def test_threshold_quadrature():
    """Split the last active 0.001 nm before the zero-yield band."""
    half = (355 - 354.999) * 1e-9 / 2
    line = Quadrature(354.999, 355, (354.9992, 354.9998), (half, half))
    cells = (CELLS[0], Cell(352, 354.999), line, CELLS[2])
    spec = replace(PHOTONS, cells=cells, flux=((0, 0, 2e18, 0, 0),) * 3)
    assert integrate(spec).history["series"]["values"] == [1e-4] * 3


def test_rate_representability():
    """Test binary64 at reported bands and totals, after exact accumulation."""
    cells = (Cell(350, 351), Cell(351, 352), *CELLS[1:])
    mixed = replace(SPEC, cells=cells, flux=((1e-295, 1e8, 1e8, 1e8),) * 3)
    reference = replace(mixed, flux=((0, 1e8, 1e8, 1e8),) * 3)
    assert integrate(mixed).bands_per_s == integrate(reference).bands_per_s
    assert integrate(mixed).bands_per_s[0][0] > 0
    with pytest.raises(ValueError, match="unrepresentable"):
        integrate(replace(mixed, flux=((1e-295, 0, 1e8, 1e8),) * 3))
    with pytest.raises(ValueError, match="subnormal"):
        integrate(replace(mixed, flux=((1e-315, 1e8, 1e8, 1e8),) * 3))


@pytest.mark.parametrize(
    "nodes", [(351, 351), (351, 350.5), (349, 351), (351, 352), (351, 353)]
)
def test_invalid_nodes(nodes):
    """Supply both samples so a shape error cannot mask bad nodes."""
    cell = Quadrature(350, 352, nodes, (1e-9, 1e-9))
    spec = replace(SPEC, cells=(cell, *CELLS[1:]), flux=((1e8,) * 4,) * 3)
    with pytest.raises(ValueError, match="invalid quadrature node"):
        integrate(spec)


def test_case_clock_limit():
    """Isolate the last allowed second with complete rows and legal gaps."""
    times = tuple(range(0, 86401, 300))
    boundary = replace(SPEC, times_s=times, flux=(FIELD,) * len(times))
    assert integrate(boundary).history["times_s"] == list(times)
    with pytest.raises(ValueError, match="invalid synthetic clock"):
        integrate(
            replace(
                boundary, times_s=(*times, 86401), flux=(*boundary.flux, FIELD)
            )
        )


def test_history_provenance():
    """Changing only zero-yield illumination changes provenance at equal J."""
    alternate = replace(PHOTONS, flux=((1e15, 1e15, 0),) * 3)
    case_hash = (
        "3298dc0830cbae9da79fbdf84d9388f78deb3757807f2e18d6a89c823ec8f47e"
    )
    histories = []
    for spec in (PHOTONS, alternate):
        data = json.dumps(
            asdict(spec), sort_keys=True, separators=(",", ":")
        ).encode()
        digest = sha256(data).hexdigest()
        result = integrate(spec)
        assert result.history == {
            "format": "particula.photolysis/1",
            "channel": "light",
            "origin_utc": "2025-07-01T06:00:00Z",
            "times_s": [0, 10, 20],
            "units": "1/s",
            "branching_included": True,
            "series": {
                "source": "model",
                "provenance": (
                    f"original-synthetic v1 case={case_hash} spectrum={digest}"
                ),
                "interpolation": "linear",
                "max_gap_s": 300,
                "values": [7e-4] * 3,
                "qc": [0, 0, 0],
            },
        }
        histories.append(result.history_sha256)
    assert histories[0] != histories[1]


def test_two_small_terms():
    """Two 2e-308 per second contributions make a normal band and total."""
    cells = (Cell(350, 351), Cell(351, 352), *CELLS[1:])
    spec = replace(PHOTONS, cells=cells, flux=((1e-289, 1e-289, 0, 0),) * 3)
    result = integrate(spec)
    assert result.bands_per_s == ((4e-308, 0, 0),) * 3
    assert result.history["series"]["values"] == [4e-308] * 3


def test_narrow_energy_moment():
    """Symmetric two-point rule integrates the linear photon conversion."""
    half = (351.001 - 351.0) * 1e-9 / 2
    cell = Quadrature(351, 351.001, (351.00025, 351.00075), (half, half))
    spec = replace(_isolate_cell(cell, (1e8, 1e8)), units="W/m^2/m")
    # Factor the exact first moment as width × midpoint to avoid cancellation.
    expected = 1e8 * 2e-23 * 1e-12 * 351.0005e-9 / (h * c)
    assert integrate(spec).bands_per_s[0][0] == pytest.approx(
        expected, rel=1e-12, abs=0
    )


@pytest.mark.parametrize("edit", ["case", "ledger"])
def test_independent_pins(monkeypatch, tmp_path, edit):
    """Change only case bytes or only ledger multiplicity, never both."""
    raw = (spectral._ROOT / "case-v1.json").read_bytes()
    ledger = (spectral._ROOT / "sources.md").read_text(encoding="utf-8")
    if edit == "case":
        raw += b" "
        assert json.loads(raw) == CASE
    else:
        ledger += "\nThe [case](case-v1.json) digest is\n`ambiguous`.\n"
    (tmp_path / "case-v1.json").write_bytes(raw)
    (tmp_path / "sources.md").write_text(ledger, encoding="utf-8")
    monkeypatch.setattr(spectral, "_ROOT", tmp_path)
    with pytest.raises(ValueError, match="case identity or ledger mismatch"):
        spectral.load_case()
