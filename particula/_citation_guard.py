"""Cheap context-local checks shared by numerical helpers and capture."""

from contextvars import ContextVar
from functools import wraps

# None means there are no collection frames. A set contains only marks
# known to be redundant for every owner that can see this context.
seen: ContextVar[frozenset[str] | None] = ContextVar(
    "citation_seen", default=None
)
seen_marks = seen.get

# A direct native query may observe its numerical returns while the public
# collection is masked during setup and evaluation.
transport_witness: ContextVar = ContextVar(
    "brownian_transport_witness", default=None
)
current_witness = transport_witness.get


def call_unobserved(func, *args, **kwargs):
    """Isolate an opaque call made during a native query."""
    if current_witness() is None:
        return func(*args, **kwargs)
    token = transport_witness.set(None)
    try:
        return func(*args, **kwargs)
    finally:
        transport_witness.reset(token)


def unqualified(func):
    """Keep nested calls from an unaudited native owner out of an open scope."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        if seen_marks() is None:
            return func(*args, **kwargs)
        from particula.citations._collection import suppress

        with suppress():
            return call_unobserved(func, *args, **kwargs)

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
