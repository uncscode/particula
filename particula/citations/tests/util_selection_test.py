"""Only completed property lookups and calculated mixtures supply evidence."""

import numpy as np
import pytest

from particula import citations, util
from particula.optics import get_mie_efficiencies


def _observed(run):
    return {
        scope
        for snapshot in run.cite().snapshots()
        for scope in snapshot.data()["observed"]
    }


def test_mixture_and_supplied_index():
    """Equal volumes transform to 1/7 and 1/4, with mean 11/56."""
    mix = util.get_effective_refractive_index
    reference = mix(1.5, 2.0, 1.0, 1.0)
    with citations.collect() as calculated:
        index = mix(1.5, 2.0, 1.0, 1.0)
        mixed = get_mie_efficiencies(1e-7, 550e-9, index)
    with citations.collect() as supplied:
        direct = get_mie_efficiencies(1e-7, 550e-9, 26 / 15)
    assert index == reference
    assert mixed.scattering == pytest.approx(direct.scattering)
    assert "util.mixing.direct_index" not in _observed(supplied)
    assert _observed(calculated) == _observed(supplied) | {
        "util.mixing.direct_index"
    }
    report = calculated.cite().data()
    assert any(
        gap["scope"] == "util.mixing.direct_index"
        for gaps in report["unresolved"].values()
        for gap in gaps
    )


def test_complex_mixture_and_noncontributing_calls():
    """Supplying constants or doing pair arithmetic earns no method credit."""
    mix = util.get_effective_refractive_index
    args = (1.5 + 0.1j, 1.33, 2.0, 1.0)
    expected = mix(*args)
    with citations.collect() as calculated:
        assert mix(*args) == expected
    assert _observed(calculated) == {"util.mixing.direct_index"}
    with citations.collect() as other:
        assert util.constants.GAS_CONSTANT > 0
        assert util.get_reduced_value(3, 6) == 2
        assert np.isnan(mix(np.nan, 1.33, 1, 1))
        mix(1.5, 1.33, -1, 2)
        mix(1.5, 1.33, 0, 1)
        mix(1.5, 1.33, True, True)
        mix(1.5, 1.33, 1e308, 1e308)
        mix(np.array([1.5]), 1.33, 1, 2)
        with pytest.raises(ZeroDivisionError):
            mix(1.5, 1.33, 0, 0)
    assert not other.cite().snapshots()


def test_identifier_paths():
    """Only the spelling suggestion uses sequence similarity."""
    pytest.importorskip("thermo")
    with citations.collect() as exact:
        assert util.get_chemical_search("water") == "water"
    with citations.collect() as fuzzy:
        assert util.get_chemical_search("watr") == "water"
    assert _observed(exact) == {"util.chemical.exact"}
    assert _observed(fuzzy) == {"util.chemical.fuzzy"}
    assert "ChemicalsIdentifiers" in exact.cite().data()["works"]
    assert "PythonDifflib" not in exact.cite().data()["works"]
    assert {"ChemicalsIdentifiers", "PythonDifflib"} <= set(
        fuzzy.cite().data()["works"]
    )


def test_property_record_and_temperature_grids():
    """Distinguish the fixed state from two explicit correlation queries."""
    pytest.importorskip("thermo")
    with citations.collect() as state:
        water = util.get_chemical_stp_properties("water")
    assert _observed(state) == {"util.chemical.properties"}
    assert "ThermoChemical" in state.cite().data()["works"]
    assert water["molar_mass"] == pytest.approx(0.01801528, rel=1e-4)
    temps = np.array([298.15, 320.0])
    pressure = util.get_chemical_vapor_pressure("water", temps)
    with citations.collect() as grid:
        for _ in range(2):
            np.testing.assert_array_equal(
                util.get_chemical_vapor_pressure("water", temps), pressure
            )
        sigma = util.get_chemical_surface_tension("water", 298.15)
    assert pressure[0] == pytest.approx(3170, rel=0.01)
    assert sigma == pytest.approx(0.072, rel=0.01)
    assert _observed(grid) == {
        "util.chemical.surface_tension",
        "util.chemical.vapor_pressure",
    }
    assert len(grid.cite().data()["works"]["ThermoChemical"]["uses"]) == 2
    with citations.collect() as empty:
        assert not util.get_chemical_surface_tension("water", []).size
    assert not empty.cite().snapshots()


def test_missing_and_replaced_backends(monkeypatch):
    """Backend failures, misses and incidental calls leave no evidence."""
    from particula.util.chemical import chemical_search, chemical_vapor_pressure

    def replacement(identifier):
        util.get_effective_refractive_index(1.5, 1.33, 1, 2)
        raise ValueError(identifier)

    monkeypatch.setattr(chemical_search, "CHEMICALS_AVAILABLE", True)
    monkeypatch.setattr(chemical_search, "get_pubchem_db", None)
    monkeypatch.setattr(chemical_search, "CAS_from_any", replacement)
    with citations.collect() as run:
        assert util.get_chemical_search("unknown") == "No Match"
        monkeypatch.setattr(chemical_vapor_pressure, "Chemical", replacement)
        with pytest.raises(ValueError, match="unknown"):
            util.get_chemical_vapor_pressure("unknown", 300)
        monkeypatch.setattr(chemical_vapor_pressure, "Chemical", None)
        with pytest.raises(ImportError):
            util.get_chemical_vapor_pressure("water", 300)
    assert not run.cite().snapshots()


def test_implicit_conversions_are_not_lookup_evidence():
    """Preserve permissive conversions without citing opaque inputs."""
    pytest.importorskip("thermo")

    class Temperature:
        def __float__(self):
            util.get_effective_refractive_index(1.5, 1.33, 1, 2)
            return 298.15

    pressure = util.get_chemical_vapor_pressure
    for raw in (True, np.array([True]), "298.15", Temperature()):
        reference = pressure("water", raw)
        with citations.collect() as run:
            np.testing.assert_array_equal(pressure("water", raw), reference)
        assert not run.cite().snapshots()
    with citations.collect() as valid:
        pressure("water", [[298.15, 300]])
    assert _observed(valid) == {"util.chemical.vapor_pressure"}


def test_blank_names_and_replaced_providers(monkeypatch):
    """Blank names and replacement lookups cannot identify a source."""
    from types import SimpleNamespace

    from particula.util.chemical import (
        chemical_search,
        chemical_surface_tension,
        thermo_import,
    )

    monkeypatch.setattr(chemical_search, "CHEMICALS_AVAILABLE", True)
    monkeypatch.setattr(chemical_search, "get_pubchem_db", None)
    if chemical_search.CAS_from_any is not None:
        with citations.collect() as blank:
            for query in ("", "   "):
                util.get_chemical_search(query)
        assert not blank.cite().snapshots()

    def resolver(name):
        return "fake"

    def chemical(name):
        return SimpleNamespace(SurfaceTension=lambda **kwargs: 0.05)

    for module in (thermo_import, chemical_search):
        monkeypatch.setattr(module, "CAS_from_any", resolver)
    for module in (thermo_import, chemical_surface_tension):
        monkeypatch.setattr(module, "Chemical", chemical)
    with citations.collect() as run:
        assert util.get_chemical_search("water") == "water"
        assert util.get_chemical_surface_tension("water", 300) == 0.05
    assert not run.cite().snapshots()


@pytest.mark.parametrize("cycle", [False, True])
def test_temperature_conversion_cannot_rewrite_evidence(cycle):
    """A converter can replace itself with a number or the list itself."""
    pytest.importorskip("thermo")

    class Temperature:
        def __float__(self):
            values[0] = values if cycle else 298.15
            return 298.15

    for query in (
        util.get_chemical_vapor_pressure,
        util.get_chemical_surface_tension,
    ):
        values = [Temperature()]
        reference = query("water", values)
        values = [Temperature()]
        with citations.collect() as run:
            result = query("water", values)
        np.testing.assert_array_equal(result, reference)
        assert not run.cite().snapshots()


def test_shared_and_cyclic_inputs_preserve_numpy_errors(monkeypatch):
    """Eligibility must not retrace shared branches or recurse on cycles."""
    pytest.importorskip("thermo")
    from particula.util.chemical import _capture

    checks = 0
    original = _capture.native_real

    def count(value):
        nonlocal checks
        checks += 1
        return original(value)

    monkeypatch.setattr(_capture, "native_real", count)
    tree = [298.15]
    for _ in range(12):
        tree = [tree, tree]
    cycle = []
    cycle.append(cycle)
    with citations.collect() as run:
        for raw in ([298.15, tree], cycle):
            with pytest.raises(ValueError):
                util.get_chemical_vapor_pressure("water", raw)
    assert checks <= 2
    assert not run.cite().snapshots()
