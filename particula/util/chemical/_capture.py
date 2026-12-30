"""Citation selection shared by the two temperature-dependent queries."""

import numpy as np

from particula._citation_guard import seen_marks

from . import thermo_import


def record_grid(scope, backend, identifier, temps, result):
    """Credit Thermo once for a complete, finite temperature query."""
    if (
        seen_marks() is not None
        and backend is thermo_import.Chemical
        and type(identifier) is str
        and result.size
        and np.all(np.isfinite(temps))
        and np.all(temps > 0)
        and np.all(np.isfinite(result))
    ):
        from particula.citations._collection import mark

        mark(scope)
