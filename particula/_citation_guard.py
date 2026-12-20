"""Cheap context-local checks shared by numerical helpers and capture."""

from contextvars import ContextVar
from functools import wraps

# None means there are no collection frames. A set contains only marks
# known to be redundant for every owner that can see this context.
seen: ContextVar[frozenset[str] | None] = ContextVar(
    "citation_seen", default=None
)
seen_marks = seen.get


def unqualified(func):
    """Keep nested calls from an unaudited native owner out of an open scope."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        if seen_marks() is None:
            return func(*args, **kwargs)
        from particula.citations._collection import suppress

        with suppress():
            return func(*args, **kwargs)

    return wrapped


def direct_rate(func):
    """Stage an explicitly collected rate only on reviewed native dispatch."""

    @wraps(func)
    def wrapped(process, aerosol):
        if seen_marks() is None:
            return func(process, aerosol)
        from particula.execution._cpu_citations import run_rate_query

        return run_rate_query(func, process, aerosol)

    return wrapped
