"""Resolve identifiers or suggest a name from the chemicals index."""

from difflib import SequenceMatcher, get_close_matches
from threading import Lock

from particula._citation_guard import unqualified
from particula.util.chemical import thermo_import
from particula.util.chemical._capture import observing
from particula.util.chemical.thermo_import import (
    CHEMICALS_AVAILABLE,
    CAS_from_any,
    get_pubchem_db,
)

# The optional database is large. Load it on the first identifier lookup.
_db_lock = Lock()


def get_chemical_search(identifier: str) -> str:
    """Check an identifier, then try a close match against indexed names.

    Args:
        identifier: Chemical name, formula, InChI or CAS registry number.

    Returns:
        The original input if ``CAS_from_any`` resolves it. Otherwise,
        ``difflib.get_close_matches`` suggests one name with a similarity
        score of at least 0.6, or the function returns ``"No Match"``.
        Check the suggested identity before using its properties.

    Raises:
        ImportError: If the optional chemical packages are unavailable.

    Examples:
        ``` py title="Check a name and suggest a spelling"
        from particula.util import get_chemical_search
        assert get_chemical_search("water") == "water"
        assert get_chemical_search("watr") == "water"
        ```

    References:
        - [Chemical metadata](https://chemicals.readthedocs.io/chemicals.identifiers.html)
        - [Sequence matching](https://docs.python.org/3/library/difflib.html)
    """
    result, scope = _resolve(identifier)
    if scope and observing(identifier):
        from particula.citations._collection import mark

        mark(scope)
    return result


@unqualified
def _resolve(identifier):
    """Return the result and its successful lookup path together."""
    if not CHEMICALS_AVAILABLE:
        raise ImportError(
            "The 'thermo' package is required for chemical search "
            "operations but is not installed."
            'Please install it via pip install "particula[thermo]".'
        )

    with _db_lock:
        database = get_pubchem_db() if get_pubchem_db is not None else None
        if database is not None:
            database.finish_loading()

    # 1. Exact resolution via ``chemicals`` (fast)
    if CAS_from_any is not None:
        try:
            if CAS_from_any(identifier):
                if CAS_from_any is thermo_import._ORIGINAL_RESOLVER:
                    return identifier, "util.chemical.exact"
                return identifier, None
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
        candidates = [
            name
            for name in database.name_index
            if shortest <= len(name) <= longest
        ]
        matches = _closest_name(identifier, candidates)
        if matches:
            if get_pubchem_db is thermo_import._ORIGINAL_DATABASE:
                return matches[0], "util.chemical.fuzzy"
            return matches[0], None
    return "No Match", None


def _closest_name(identifier, candidates):
    """Use a known match to tighten the bound without excluding ties."""
    cutoff = 0.6
    if identifier and identifier.isascii():
        # A shared first word often gives a good starting score. It is
        # never required of the winner. Score in the same order as difflib.
        first, space, _ = identifier.partition(" ")
        if first and space:
            seed = get_close_matches(
                identifier,
                (name for name in candidates if name.startswith(first)),
                n=1,
                cutoff=cutoff,
            )
            if seed:
                cutoff = SequenceMatcher(None, seed[0], identifier).ratio()

        # Count all characters present in the query, even repeats. This
        # upper bound uses the same 2 * matches / total length as ratio().
        # Byte deletion is valid only when bytes and characters coincide.
        query = identifier.encode("ascii")
        candidates = [
            name
            for name in candidates
            if not name.isascii()
            or 2
            * (len(name) - len(name.encode("ascii").translate(None, query)))
            / (len(identifier) + len(name))
            >= cutoff
        ]
    return get_close_matches(identifier, candidates, n=1, cutoff=cutoff)
