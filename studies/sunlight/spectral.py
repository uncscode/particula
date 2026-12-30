"""Integrate original synthetic 4π spectra against the frozen NO2 branch."""

import json
import sys
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Literal

from particula.dynamics.chemistry.catalog.photolysis import _read_photolysis

_ROOT = Path(__file__).resolve().parent
_CASE = "3298dc0830cbae9da79fbdf84d9388f78deb3757807f2e18d6a89c823ec8f47e"
# Exact SI defining constants, J s and m/s.
_HC = Fraction("6.62607015e-34") * 299792458


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate case key")
    return result


def _keys(mapping, names):
    if type(mapping) is not dict or mapping.keys() != set(names.split()):
        raise ValueError("unexpected case fields")


def _number(value):
    if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
        raise ValueError("expected finite nonnegative number")
    if value and value < sys.float_info.min:
        raise ValueError("subnormal input")
    return (
        Fraction(str(value))
        if not float(value).is_integer()
        else Fraction(int(value))
    )


def load_case() -> dict:
    """Validate the repository case and ledger before returning a fresh copy."""
    raw = (_ROOT / "case-v1.json").read_bytes().replace(b"\r\n", b"\n")
    case = json.loads(raw, object_pairs_hook=_unique)
    _keys(
        case,
        """schema admission holdout_ids station latitude_deg_north
        longitude_deg_east ground_m_asl sensor_m_agl station_sensitivity_ft_asl
        timezone utc elapsed_s volume_m3 temperature_K pressure_Pa water_mol_mol
        oxygen_mol_mol species kg_per_mol nitrogen_atoms oxygen_atoms light_net
        light_orders titration_net titration_orders wet_ppb_NO_NO2_O3
        fixture""",
    )
    mixtures = case["wet_ppb_NO_NO2_O3"]
    _keys(mixtures, "clean background dark")
    fixture = case["fixture"]
    _keys(
        fixture,
        """source vacuum_edges_nm scalar_energy_W_m2_m
        absorption_cm2_per_molecule branch_fraction titration_m3_per_mol_s""",
    )
    for fields in (case, mixtures, fixture):
        for key, value in fields.items():
            if key in {
                "schema",
                "admission",
                "station",
                "timezone",
                "utc",
                "species",
                "source",
                "fixture",
                "wet_ppb_NO_NO2_O3",
            }:
                continue
            for item in value if isinstance(value, list) else [value]:
                if (
                    type(item) not in (int, float)
                    or not -sys.float_info.max <= item <= sys.float_info.max
                ):
                    raise ValueError("invalid numeric case field")
    if type(fixture["branch_fraction"]) is not list or any(
        not 0 <= y <= 1 for y in fixture["branch_fraction"]
    ):
        raise ValueError("invalid branch yield")
    ledger = (_ROOT / "sources.md").read_text(encoding="utf-8")
    marker = "The [case](case-v1.json) digest is\n"
    if (
        sha256(raw).hexdigest() != _CASE
        or ledger.count(marker) != 1
        or marker + f"`{_CASE}`.\n" not in ledger
    ):
        raise ValueError("case identity or ledger mismatch")
    return case


@dataclass(frozen=True)
class Cell:
    """Constant spectral flux or photon total between vacuum edges in nm."""

    left_nm: float
    right_nm: float


@dataclass(frozen=True)
class Quadrature(Cell):
    """Increasing vacuum nodes in nm and one positive weight in m per node."""

    nodes_nm: tuple[float, ...]
    weights_m: tuple[float, ...]


@dataclass(frozen=True, kw_only=True)
class Spectrum:
    """Synthetic 4π actinic flux at fixed temperature (K) and pressure (Pa).

    Each flux row corresponds to an elapsed time in seconds. Flatten samples
    in cell order, one per ordinary cell or per quadrature node. Supply
    spectral actinic flux density in W/m²/m or photons/cm²/s/nm, or photon
    totals in photons/cm²/s for ordinary cells only. Use vacuum nm throughout.
    """

    cells: tuple[Cell, ...]
    kind: Literal["density", "integral"]
    units: Literal["W/m^2/m", "photons/cm^2/s/nm", "photons/cm^2/s"]
    angular_basis: Literal["actinic-4pi-at-box"]
    coordinates: Literal["vacuum-nm"]
    temperature_k: float
    pressure_pa: float
    branching_included: Literal[False]
    source: Literal["original-synthetic"]
    times_s: tuple[float, ...]
    flux: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Evidence:
    """Detached history, SHA-256 of its canonical JSON and time × band J."""

    history: dict
    history_sha256: str
    bands_per_s: tuple[tuple[float, ...], ...]


def _check_structure(spec):
    """Keep iteration order identical to the arrays in JSON provenance."""
    if type(spec) is not Spectrum:
        raise ValueError("expected a Spectrum")
    labels = (
        spec.kind,
        spec.units,
        spec.source,
        spec.coordinates,
        spec.angular_basis,
    )
    if any(type(label) is not str for label in labels):
        raise ValueError("spectrum declarations must be built-in strings")
    if any(
        type(seq) is not tuple for seq in (spec.times_s, spec.cells, spec.flux)
    ):
        raise ValueError("times, cells and flux must be tuples")
    if any(type(row) is not tuple for row in spec.flux):
        raise ValueError("flux rows must be tuples")
    for cell in spec.cells:
        if type(cell) not in (Cell, Quadrature):
            raise ValueError("expected a Cell or Quadrature")
        if type(cell) is Quadrature and (
            type(cell.nodes_nm) is not tuple
            or type(cell.weights_m) is not tuple
        ):
            raise ValueError("quadrature nodes and weights must be tuples")


def _samples(cell, left, right, integrated, final):
    if type(cell) is Cell:
        yield (left + right) / 2, 1 if integrated else right - left
        return
    if integrated:
        raise ValueError("quadrature requires density")
    weights = [_number(w) * 10**9 for w in cell.weights_m]
    # Subtracting nearby binary64 endpoints can give a different width
    # from subtracting their decimal spellings. Check each independently.
    width = right - left
    binary_width = Fraction(cell.right_nm) - Fraction(cell.left_nm)
    total = sum(weights)
    if not any(
        abs(total / candidate - 1) <= Fraction("1e-14")
        for candidate in (width, binary_width)
    ):
        raise ValueError("weights must integrate a constant over the cell")
    previous = None
    for sample, weight in zip(cell.nodes_nm, weights, strict=True):
        node = _number(sample)
        if (
            not left <= node <= right
            or (node == right and not final)
            or weight <= 0
            or (previous is not None and node <= previous)
        ):
            raise ValueError("invalid quadrature node or weight")
        yield node, weight * width / total
        previous = node


def _coefficients(spec, fixture):
    edges = fixture["vacuum_edges_nm"]
    cursor = edges[0]
    band = 0
    for cell in spec.cells:
        left, right = _number(cell.left_nm), _number(cell.right_nm)
        if (
            band >= len(edges) - 1
            or left != cursor
            or not left < right <= edges[band + 1]
        ):
            raise ValueError("resolve contiguous support and every yield edge")
        sigma = _number(fixture["absorption_cm2_per_molecule"][band])
        branch = _number(fixture["branch_fraction"][band])
        for node, width in _samples(
            cell, left, right, spec.kind == "integral", right == edges[-1]
        ):
            # λ in m, then per m² per m → per cm² per nm.
            photons = node / 10**22 / _HC if spec.units == "W/m^2/m" else 1
            yield band, width * photons * sigma * branch
        cursor = right
        if cursor == edges[band + 1]:
            band += 1
    if cursor != edges[-1]:
        raise ValueError("incomplete support")


def _rate(value):
    if value > sys.float_info.max or 0 < value < sys.float_info.min:
        raise ValueError("unrepresentable rate")
    return float(value)


def _digest(mapping):
    data = json.dumps(
        mapping, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(data.encode()).hexdigest()


def integrate(spec: Spectrum) -> Evidence:
    """Build branch-inclusive light forcing for a short synthetic control.

    Args:
        spec: Complete 350–356 nm spectrum at v1 box conditions. Each of
            the N flux rows must resolve all molecular band boundaries.

    Returns:
        A light history with N frequencies in 1/s, its SHA-256 digest
        and an N × 3 tuple of band contributions in 1/s.

    Raises:
        ValueError: Invalid case, declarations, grid, clock, flux or
            unrepresentable reported rate.
    """
    _check_structure(spec)
    case = load_case()
    if (
        spec.source != "original-synthetic"
        or spec.coordinates != "vacuum-nm"
        or spec.angular_basis != "actinic-4pi-at-box"
        or spec.branching_included is not False
        or _number(spec.temperature_k) != _number(case["temperature_K"])
        or _number(spec.pressure_pa) != _number(case["pressure_Pa"])
        or (spec.kind, spec.units)
        not in {
            ("density", "W/m^2/m"),
            ("density", "photons/cm^2/s/nm"),
            ("integral", "photons/cm^2/s"),
        }
    ):
        raise ValueError("unsupported synthetic spectrum")
    times = [_number(t) for t in spec.times_s]
    if (
        len(times) < 2
        or times[0] != 0
        or times[-1] > case["elapsed_s"][-1]
        or any(not 0 < b - a <= 300 for a, b in pairwise(times))
    ):
        raise ValueError("invalid synthetic clock")
    fixture = case["fixture"]
    factors = list(_coefficients(spec, fixture))
    bands, totals = [], []
    for _, row in zip(times, spec.flux, strict=True):
        rates = [Fraction(0)] * len(fixture["branch_fraction"])
        for value, (band, factor) in zip(row, factors, strict=True):
            rates[band] += _number(value) * factor
        bands.append(tuple(map(_rate, rates)))
        totals.append(_rate(sum(rates)))
    history = {
        "format": "particula.photolysis/1",
        "channel": "light",
        "branching_included": True,
        "units": "1/s",
        "origin_utc": case["utc"][0],
        "times_s": list(spec.times_s),
        "series": {
            "source": "model",
            "provenance": (
                f"original-synthetic v1 case={_CASE} "
                f"spectrum={_digest(asdict(spec))}"
            ),
            "interpolation": "linear",
            "max_gap_s": 300,
            "values": totals,
            "qc": [0] * len(times),
        },
    }
    _read_photolysis(history, "light", spec.times_s[-1])
    return Evidence(history, _digest(history), tuple(bands))
