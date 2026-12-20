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


def strategy_query(func):
    """Stage a direct kernel or net rate through its final validation."""

    @wraps(func)
    def wrapped(self, particle, temperature, pressure, **options):
        if seen_marks() is None:
            return func(self, particle, temperature, pressure, **options)
        from particula.execution._cpu_citations import run_strategy_query

        return run_strategy_query(
            func, self, particle, temperature, pressure, **options
        )

    return wrapped


def transport_query(func):
    """Stage the public system-state kernel through its final pair result."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        if seen_marks() is None:
            return func(*args, **kwargs)
        from particula.execution._cpu_citations import run_transport_query

        return run_transport_query(func, *args, **kwargs)

    return wrapped
