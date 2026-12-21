"""Independent inventory checks for the isolated CAMx CB6r5 NO2 examples."""

# Shared pytest assertions for the pulse and day fixtures.
# ruff: noqa: S101

from fractions import Fraction
from math import fsum, isclose, ulp
from sys import float_info

import numpy as np

# Pinned catalog 1.0.0 selection, channel and guide masses [kg/mol].
SELECTION = "4789707a3a77cdfbe31fd4255efe194da18245d3020b43b5327077fb21ea39a0"
CHANNEL = (
    "camx:CB6r5@f1954108b1fc6ad31e0cee504af09d6e79e87ecf4b3446dee86f18d1e1bf08a6"
    ":catalog@5c406f091c63fb4c42ef103b73c0efd3800a5c0d06e5886eca0c93dfdc7a0fb9/1"
)
MASSES = {"NO2": 0.046005, "NO": 0.030006, "O": 0.015999}


def _check_amount(amount, density, mass, volume):
    """Convert kg/m³ independently. Allow roundoff, with no absolute floor."""
    assert amount["kg_m3"] == density
    assert amount["mol"] == amount["mol_m3"] * volume
    if 0 < abs(density) < float_info.min:
        # In depleted tails kg/m³ can retain just a few bits. Check both
        # forward products, rounding each to binary64 only once.
        exact = Fraction(amount["mol_m3"]) * Fraction(mass)
        assert density == float(exact)
        assert amount["kg"] == float(exact * Fraction(volume))
    else:
        assert amount["kg"] == density * volume
        assert isclose(amount["mol_m3"], density / mass, rel_tol=2e-15)


def _check_balance(row, initial, contributions, rtol):
    """Check both the reported difference and the native inventory change."""
    assert row["external"] == row["other_processes"] == 0
    reported = fsum(
        (
            row["final"],
            -row["initial"],
            -row["external"],
            -row["other_processes"],
        )
    )
    native = fsum((*contributions, -initial))
    # Converting kg to mol and rounding each total separately can change
    # the last few bits relative to summing all signed terms together.
    roundoff = 4 * ulp(initial)
    assert abs(row["residual"]) <= initial * rtol
    for delta in (reported, native):
        assert abs(delta) <= initial * rtol
        assert abs(delta - row["residual"]) <= roundoff
    assert abs(row["initial"] - initial) <= roundoff
    assert abs(row["final"] - fsum(contributions)) <= roundoff


def check_snapshot(report, state):
    """Match detached densities to native columns in their actual order."""
    names = [col["name"] for col in report["box"]["inputs"]["columns"]]
    assert tuple(state.gas.name) == tuple(names)
    np.testing.assert_array_equal(
        state.gas.molar_mass, [MASSES[k] for k in names]
    )
    np.testing.assert_array_equal(
        report["final_kg_m3"], state.gas.concentration[0]
    )
    assert state.particles.volume[0] == report["volume_m3"]


def check_inventory(report, *, interval, origin, volume, initial_mol_m3, rtol):
    """Reconstruct the closed CAMx row from kg/m³ on both inventory scales."""
    assert report["solver"]["method"] == "rk23"
    assert report["backend"] == "cpu"
    assert report["volume_m3"] == volume
    assert report["origin_s"] == origin
    assert (report["start_s"], report["time_s"]) == interval
    saved = report["box"]
    assert saved["selection_sha256"] == SELECTION
    assert saved["close_oxygen"] is False
    assert saved["inputs"]["photolysis"]["channel"] == CHANNEL
    ((key, channel),) = report["channels"].items()
    assert key == channel["reaction_id"] == CHANNEL
    assert channel["orders"] == {"gas:NO2": 1}
    assert channel["net"] == {"gas:NO2": -1, "gas:NO": 1, "gas:O": 1}
    gases = report["species"]
    assert set(gases) == set(MASSES)
    assert set(report["atoms_mol"]) == {"N", "O"}
    names = [col["name"] for col in saved["inputs"]["columns"]]
    assert len(names) == 3 and set(names) == set(MASSES)
    initial = dict(zip(names, saved["initial_kg_m3"], strict=True))
    final = dict(zip(names, report["final_kg_m3"], strict=True))
    assert initial["NO"] == initial["O"] == 0
    start = initial["NO2"] / MASSES["NO2"]
    assert isclose(start, initial_mol_m3, rel_tol=rtol)
    extent = channel["extent_mol_m3"]
    assert extent >= 0 and channel["extent_mol"] == extent * volume

    for name, mass in MASSES.items():
        before, after = initial[name], final[name]
        row = gases[name]
        assert row["mechanism_species"] == f"gas:{name}"
        assert row["role"] == "evolving" and row["prescribed"] is False
        assert after >= 0
        _check_amount(row["initial"], before, mass, volume)
        _check_amount(row["final"], after, mass, volume)
        change = -extent if name == "NO2" else extent
        _check_amount(row["chemistry"], change * mass, mass, volume)
        for field in ("replacement", "target_change", "other_processes"):
            _check_amount(row[field], 0, mass, volume)
        if extent == 0:
            assert after == before
        for unit, scale in (
            ("mol_m3", 1),
            ("mol", volume),
            ("kg_m3", mass),
            ("kg", mass * volume),
        ):
            delta = fsum(
                (
                    row["final"][unit],
                    -row["initial"][unit],
                    -row["chemistry"][unit],
                )
            )
            assert abs(delta) <= start * scale * rtol
        assert (
            abs(fsum((after / mass, -before / mass, -change))) <= start * rtol
        )

    left, no, oxygen = (final[k] / MASSES[k] for k in ("NO2", "NO", "O"))
    for basis, scale in (("per_box", volume), ("per_m3", 1)):
        _check_balance(
            report["mass_kg"][basis],
            initial["NO2"] * scale,
            [v * scale for v in final.values()],
            rtol,
        )
        _check_balance(
            report["atoms_mol"]["N"][basis],
            start * scale,
            [left * scale, no * scale],
            rtol,
        )
        _check_balance(
            report["atoms_mol"]["O"][basis],
            2 * start * scale,
            [2 * left * scale, no * scale, oxygen * scale],
            rtol,
        )
