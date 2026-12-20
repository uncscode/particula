"""Helper utilities to resolve chemical identifiers to a canonical form.

The functions rely on the optional ``chemicals.identifiers`` back-end for
fast, exact look-ups and fall back to fuzzy matching the PubChem name
index when that package is unavailable.
"""

from difflib import get_close_matches
from threading import Lock

from particula.util.chemical.thermo_import import (
    CHEMICALS_AVAILABLE,
    CAS_from_any,
    get_pubchem_db,
)

# The optional database is large. Load it on the first identifier lookup.
_db_lock = Lock()


def get_chemical_search(identifier: str) -> str:
    """Resolve a chemical identifier to a canonical name or CAS number.

    The resolution proceeds in two stages:

    1. Exact search through ``chemicals.identifiers.CAS_from_any``
       (returns immediately when successful).
    2. Case-insensitive fuzzy matching against the PubChem name index that
       ships with *thermo* (Levenshtein distance via ``difflib``).

    Args:
        identifier: Arbitrary chemical name, formula, InChI, or CAS
            registry number.

    Returns:
        The resolved identifier string when a match is found, otherwise
            ``None``.

    Examples:
        ``` py title="Exact CAS lookup"
        from particula.util.materials.chemical_search import get_chemical_search
        assert get_chemical_search("64-17-5") == "64-17-5"      # ethanol
        ```
        ``` py title="Fuzzy text match"
        hit = get_chemical_search("soodim chlorid")             # typo
        # hit -> "7647-14-5"  (sodium chloride)
        ```

    References:
        - Wilson, N., et al., "Open-source tools for chemical identifiers,"
          *J. Chem. Inf. Model.* **60** (2020) 833–839.
        - "Chemical identifier,"
          [Wikipedia](https://en.wikipedia.org/wiki/Chemical_identifier).
    """
    # --- new guard -------------------------------------------------
    if not CHEMICALS_AVAILABLE:  # thermo must be present
        raise ImportError(
            "The 'thermo' package is required for chemical search "
            "operations but is not installed."
            'Please install it via pip install "particula[thermo]".'
        )
    # ---------------------------------------------------------------

    with _db_lock:
        database = get_pubchem_db() if get_pubchem_db is not None else None
        if database is not None:
            database.finish_loading()

    # 1. Exact resolution via ``chemicals`` (fast)
    if CAS_from_any is not None:
        try:
            if CAS_from_any(identifier):
                return identifier
        except ValueError:
            # CAS_from_any raises ValueError when identifier is not a valid CAS
            pass

    # 2. Fuzzy match
    if database is not None:
        # SequenceMatcher can match at most the shorter length. To reach
        # 0.6, 2 * min(m, n) / (m + n) >= 3/5, so 3m/7 <= n <= 7m/3.
        # Keep both endpoints and let difflib score and break ties as usual.
        size = len(identifier)
        shortest, longest = (3 * size + 6) // 7, 7 * size // 3
        # A matched character must occur in the query. Count every such
        # occurrence in the name, even repeats, as an upper bound on matches.
        # Use fast byte deletion only when bytes and characters coincide.
        query = identifier.encode("ascii") if identifier.isascii() else None
        candidate_names = [
            name
            for name in database.name_index
            if shortest <= len(name) <= longest
            and (
                query is None
                or not name.isascii()
                or 10
                * (len(name) - len(name.encode("ascii").translate(None, query)))
                >= 3 * (size + len(name))
            )
        ]
        matches = get_close_matches(
            identifier, candidate_names, n=1, cutoff=0.6
        )
        return matches[0] if matches else "No Match"
    return "No Match"
