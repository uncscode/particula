"""Unit tests for particula.util.chemical.chemical_search.

These tests check:
    • normal behaviour when the optional ``thermo`` package is present;
    • expected ImportError when ``thermo`` is absent or deliberately disabled.
"""

import pytest
from particula.util.chemical.chemical_search import (
    CHEMICALS_AVAILABLE,
    get_chemical_search,
)


@pytest.mark.skipif(not CHEMICALS_AVAILABLE, reason="thermo not installed")
def test_get_chemical_search_exact_when_thermo_present():
    """Exact match should be returned when thermo is available."""
    assert get_chemical_search("water") == "water"


@pytest.mark.skipif(not CHEMICALS_AVAILABLE, reason="thermo not installed")
def test_get_chemical_search_fuzzy_when_thermo_present():
    """Fuzzy query resolves to closest name when thermo is available."""
    suggestion = get_chemical_search("watr")
    assert suggestion and suggestion.lower() == "water"


@pytest.mark.skipif(CHEMICALS_AVAILABLE, reason="thermo installed")
def test_get_chemical_search_raises_without_thermo():
    """ImportError is expected when thermo is not installed."""
    with pytest.raises(ImportError):
        get_chemical_search("water")


def test_pubchem_index_loads_on_search(monkeypatch):
    """Importing utility functions should leave the optional index unloaded."""
    import runpy
    from types import SimpleNamespace
    from unittest.mock import Mock

    from particula.util.chemical import chemical_search, thermo_import

    database = SimpleNamespace(finish_loading=Mock())
    lookup = Mock(return_value=database)
    monkeypatch.setattr(thermo_import, "CHEMICALS_AVAILABLE", True)
    monkeypatch.setattr(thermo_import, "get_pubchem_db", lookup)
    monkeypatch.setattr(thermo_import, "CAS_from_any", lambda name: "7732-18-5")
    search = runpy.run_path(chemical_search.__file__)["get_chemical_search"]
    lookup.assert_not_called()
    assert search("water") == "water"
    database.finish_loading.assert_called_once_with()


@pytest.mark.parametrize(
    "query, names, expected",
    [
        ("abcdefg", ["ab", "abc"], "abc"),
        ("abc", ["abcdefgh", "abcdefg"], "abcdefg"),
        ("abc", ["ab", "ac"], "ac"),
        ("abc", ["abcdefgh", "a"], "No Match"),
        ("", [""], ""),
        ("aaaaaaa", ["bbb", "aaa"], "aaa"),
        ("abc", ["aaaaaaa", "abç"], "abç"),
        ("αβγ", ["αβ", "ab"], "αβ"),
    ],
)
def test_fuzzy_search_keeps_cutoff_endpoints_and_ties(
    monkeypatch, query, names, expected
):
    """Retain exact 0.6 matches and difflib's lexicographic tiebreaker."""
    from types import SimpleNamespace

    from particula.util.chemical import chemical_search

    database = SimpleNamespace(name_index=names, finish_loading=lambda: None)
    monkeypatch.setattr(chemical_search, "CHEMICALS_AVAILABLE", True)
    monkeypatch.setattr(chemical_search, "CAS_from_any", None)
    monkeypatch.setattr(chemical_search, "get_pubchem_db", lambda: database)
    assert get_chemical_search(query) == expected


def test_no_fuzzy_match_without_a_name_index(monkeypatch):
    """A missing database must not turn an unresolved name into a match."""
    from particula.util.chemical import chemical_search

    monkeypatch.setattr(chemical_search, "CHEMICALS_AVAILABLE", True)
    monkeypatch.setattr(chemical_search, "CAS_from_any", None)
    monkeypatch.setattr(chemical_search, "get_pubchem_db", None)
    assert get_chemical_search("watr") == "No Match"


@pytest.mark.parametrize(
    ("query", "names"),
    [
        ("abc def", ["abc dez", "xbc def"]),
        ("abc def", ["abc dzz", "zbc def"]),
        ("abc def", ["abc dez", "abc déf"]),
        ("abc def", ["aabc def", "abcaa"]),
        ("abc def", ["abc xxx", "xyz"]),
        (" abc", ["aabc", " abc"]),
        ("a β", ["a a", "b β"]),
    ],
)
def test_multiword_search_matches_full_index(monkeypatch, query, names):
    """A prefix hit cannot exclude a better match or a tied later name."""
    from difflib import get_close_matches
    from types import SimpleNamespace

    from particula.util.chemical import chemical_search

    database = SimpleNamespace(name_index=names, finish_loading=lambda: None)
    monkeypatch.setattr(chemical_search, "CHEMICALS_AVAILABLE", True)
    monkeypatch.setattr(chemical_search, "CAS_from_any", None)
    monkeypatch.setattr(chemical_search, "get_pubchem_db", lambda: database)
    expected = get_close_matches(query, names, n=1, cutoff=0.6)
    assert get_chemical_search(query) == (
        expected[0] if expected else "No Match"
    )
