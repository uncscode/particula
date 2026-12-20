"""Accepted CPU execution evidence, independent of checkpoint state."""

from collections.abc import Callable
from inspect import getattr_static
from types import MethodType
from uuid import uuid4

from particula import citations
from particula.citations import _runs
from particula.citations._catalog import load_catalog
from particula.dynamics import (
    ChargedCoagulationStrategy,
    Coagulation,
    CombineCoagulationStrategy,
)
from particula.execution import _cpu_kernel_citations

_NATIVE_EXECUTE = Coagulation.execute


def _hook_inventory(cls, names):
    # Capture raw class dictionary entries, including absent overrides.
    return tuple(
        (vars(base), name, vars(base).get(name))
        for base in cls.__mro__
        if base is not object
        for name in names
    )


_PROCESS_HOOKS = (
    "execute",
    "_writer_fields",
    "_validate_batch",
    "_validate_gas_schema",
    "_box_worker",
    "_advance_box",
    "_execute_box",
    "_prepare_commit",
)
_STRATEGY_HOOKS = ("step", "kernel", "net_rate", "gain_rate", "loss_rate")
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)


def _native_dispatch(component, hooks, inventory):
    return vars(component).keys().isdisjoint(hooks) and all(
        namespace.get(name) is expected
        for namespace, name, expected in inventory
    )


_COMBINE_STEP = CombineCoagulationStrategy.step
_CHARGED_DIMENSIONLESS = ChargedCoagulationStrategy.dimensionless_kernel

# No scientific process is enrolled in the infrastructure phase. An entry
# requires a reviewed dispatch predicate for the entire contributing path.
_PROCESS_RULES: dict[tuple[type, Callable], Callable] = {}


def _name(component):
    cls = type(component)
    return f"{cls.__module__}.{cls.__qualname__}"


def _strategy_gaps(strategy, gaps, seen):
    if id(strategy) in seen:
        return
    seen.add(id(strategy))
    gaps.add(f"Unindexed configured strategy: {_name(strategy)}")
    attributes = getattr(strategy, "__dict__", {})
    for hook in ("step", "kernel", "dimensionless", "dimensionless_kernel"):
        if hook in attributes:
            gaps.add(f"Custom {_name(strategy)}.{hook} dispatch")
    if type(strategy) is CombineCoagulationStrategy:
        if getattr_static(strategy, "step") is not _COMBINE_STEP:
            gaps.add(f"Custom {_name(strategy)}.step dispatch")
            return
        for child in strategy.strategies:
            _strategy_gaps(child, gaps, seen)
    if type(strategy) is ChargedCoagulationStrategy and (
        getattr_static(strategy, "dimensionless_kernel")
        is not _CHARGED_DIMENSIONLESS
    ):
        gaps.add(f"Custom {_name(strategy)}.dimensionless_kernel dispatch")
    kernel = attributes.get("kernel_strategy")
    if kernel is not None:
        _strategy_gaps(kernel, gaps, seen)


class AcceptedEvidence:
    """Retain only distinct observations and gaps across successful cycles."""

    def __init__(self, resumed=False):
        self.execution = str(uuid4())
        self.resumed = resumed
        self.uses = set()
        self.gaps = set()
        self._report = None

    @staticmethod
    def record_process(process, bound_execute, uses, gaps):
        """Stage process-level evidence conditional on accepting the cycle."""
        execute = (
            bound_execute.__func__
            if type(bound_execute) is MethodType
            and bound_execute.__self__ is process
            else None
        )
        rule = _PROCESS_RULES.get((type(process), execute))
        if "execute" in vars(process) or (
            type(process) is Coagulation and execute is not _NATIVE_EXECUTE
        ):
            gaps.add(f"Custom {_name(process)}.execute dispatch")
            return
        if rule is not None:
            observed = rule(process)
            if observed is not None:
                uses.add(observed)
        gaps.add(f"Incomplete method coverage for process: {_name(process)}")
        if type(process) is Coagulation:
            strategy = process.coagulation_strategy
            gaps.add(f"Unindexed distribution: {strategy.distribution_type}")
            if (
                execute is _NATIVE_EXECUTE
                and type(strategy) is CombineCoagulationStrategy
                and strategy.distribution_type == "discrete"
                and _native_dispatch(process, _PROCESS_HOOKS, _PROCESS_DISPATCH)
                and _native_dispatch(
                    strategy, _STRATEGY_HOOKS, _COMBINE_DISPATCH
                )
            ):
                if _cpu_kernel_citations._RULES:
                    gaps.add(
                        f"Unindexed configured strategy: {_name(strategy)}"
                    )
                    return _cpu_kernel_citations.KernelScope(
                        strategy.strategies
                    )
                gaps.add("Composite child execution coverage is unqualified")
            elif type(strategy) is CombineCoagulationStrategy:
                for hook in _STRATEGY_HOOKS:
                    if not _native_dispatch(
                        strategy,
                        (hook,),
                        tuple(
                            entry
                            for entry in _COMBINE_DISPATCH
                            if entry[1] == hook
                        ),
                    ):
                        gaps.add(f"Custom {_name(strategy)}.{hook} dispatch")
            _strategy_gaps(strategy, gaps, set())
        return None

    def accept(self, stage):
        """Publish evidence once the complete native state has advanced."""
        uses, gaps = stage
        self.uses.update(uses)
        self.gaps.update(gaps)
        self._report = None

    def report(self, steps, time):
        """Resolve the catalog at most once per accepted boundary."""
        if self._report is not None:
            return self._report
        if not self.uses:
            return citations.combine()
        from particula import __version__

        snapshot = _runs.capture(
            load_catalog(),
            execution=self.execution,
            boundary=f"step {steps}, time {time!r} s",
            backend="native CPU",
            observed=self.uses,
            coverage="since-resume" if self.resumed else "partial",
            gaps=self.gaps,
            version=__version__,
        )
        self._report = _runs.combine([snapshot])
        return self._report
