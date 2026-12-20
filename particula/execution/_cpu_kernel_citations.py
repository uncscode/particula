"""Isolate successful native composite child returns within a CPU attempt."""

from dataclasses import replace
from types import FunctionType, MethodType

from particula.citations._collection import _bind, _Boundary, _top
from particula.dynamics.coagulation.coagulation_strategy import (
    _native_validation,
    combine_coagulation_strategy,
)

# Exact child type and executed material law. No production laws enrolled yet.
_RULES: dict[tuple[type, object], str] = {}


class KernelScope(_Boundary):
    """A masked C04 frame admitting only the listed native child objects."""

    def __init__(self, children=(), child=None):
        super().__init__()
        self.child = child
        self.children = frozenset(map(id, children))
        self.uses = frozenset()
        self.gaps = frozenset()

    def __enter__(self):
        self._enter(masked=True)
        if self.child is None:
            self._observer_token = _native_validation._child_observer.set(
                child_scope
            )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            super().__exit__(exc_type, exc_value, traceback)
        finally:
            if self.child is None:
                _native_validation._child_observer.reset(self._observer_token)

    def _commit(self, frame):
        self.uses = frame.uses
        self.gaps = frame.gaps
        if self.child is not None:
            record_child(*self.child, self)


def child_scope(strategy, method, law):
    """Look up only the immediate enclosing trusted dispatch."""
    frame = _top()
    if frame is None:
        return None
    scope = frame.key.boundary()
    if isinstance(scope, KernelScope) and id(strategy) in scope.children:
        children = (
            strategy.strategies
            if type(strategy)
            is combine_coagulation_strategy.CombineCoagulationStrategy
            and law is combine_coagulation_strategy._NATIVE_COMBINE_LAW
            else ()
        )
        return KernelScope(children, (strategy, method, law))
    return None


def record_child(strategy, method, law, nested):
    """Record the callable that returned and its accepted descendants."""
    target = law if law is not None else method
    if type(target) is MethodType:
        target = target.__func__
    key = (
        _RULES.get((type(strategy), target))
        if type(target) is FunctionType
        else None
    )
    frame = _top()
    if frame is not None:
        uses = nested.uses | ({key} if key is not None else set())
        gaps = nested.gaps
        if key is None and not nested.children:
            cls = type(strategy)
            gaps = gaps | {
                f"Unindexed child result: {cls.__module__}.{cls.__qualname__}"
            }
        _bind(replace(frame, uses=frame.uses | uses, gaps=frame.gaps | gaps))
