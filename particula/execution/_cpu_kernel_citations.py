"""Stage evidence at actual native composite returns, outside scalar kernels."""

from contextvars import ContextVar
from functools import partial
from types import FunctionType, MethodType

from particula.citations._collection import _owner
from particula.dynamics.coagulation.coagulation_strategy import (
    combine_coagulation_strategy as composite,
)

_RULES: dict[tuple[type, object], str] = {}
# Each Context owns its accumulated evidence. No mutable log is exposed to
# a child task or a copied Context. Each native sum uses a stack-local set.
_results: ContextVar[frozenset] = ContextVar("native_composite_results")


class KernelScope:
    """Observe one qualified process on its opening task, thread and process."""

    def __init__(self, children):
        self.children = children
        self.owner = _owner()
        self.open = False

    def __enter__(self):
        self._results_token = _results.set(frozenset())
        self._observer_token = composite._sum_observer.set(self)
        self.open = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.open = False
        results = self.results = _results.get()
        composite._sum_observer.reset(self._observer_token)
        _results.reset(self._results_token)
        self.uses, self.gaps = set(), set()
        if exc_type is None:
            for cls, target in results:
                key = _RULES.get((cls, target))
                if key is None:
                    name = f"{cls.__module__}.{cls.__qualname__}"
                    self.gaps.add(f"Unindexed child result: {name}")
                else:
                    self.uses.add(key)

    def admits(self, children):
        return (
            self.open and children is self.children and self.owner == _owner()
        )

    def sum(
        self,
        children,
        particle,
        temperature,
        pressure,
        exclude_self_pairs,
        mode,
    ):
        results = set()
        # No opaque child or descriptor can see the enclosing observer.
        token = composite._sum_observer.set(None)
        try:
            result = _observed_sum(
                children,
                particle,
                temperature,
                pressure,
                exclude_self_pairs,
                mode,
                results,
            )
        finally:
            composite._sum_observer.reset(token)
        _results.set(_results.get() | results)
        return result


def _observed_sum(
    children, particle, temperature, pressure, exclude_self_pairs, mode, results
):
    evaluator = partial(
        composite._evaluate_material_kernel,
        _dispatch=partial(_execute_child, results),
    )
    return composite._sum_children(
        children,
        particle,
        temperature,
        pressure,
        exclude_self_pairs,
        mode,
        evaluator,
    )


def _execute_child(
    results, strategy, method, law, particle, temperature, pressure, options
):
    if (
        type(strategy) is composite.CombineCoagulationStrategy
        and law is composite._NATIVE_COMBINE_LAW
    ):
        with KernelScope(strategy.strategies) as nested:
            result = law(strategy, particle, temperature, pressure, **options)
        results.update(nested.results)
        return result
    if law is None:
        result = method(
            particle=particle,
            temperature=temperature,
            pressure=pressure,
            **options,
        )
        target = method.__func__ if type(method) is MethodType else method
    else:
        result = law(strategy, particle, temperature, pressure, **options)
        target = law
    results.add(
        (type(strategy), target if type(target) is FunctionType else None)
    )
    return result
