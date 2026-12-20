"""Accepted CPU execution evidence, independent of checkpoint state."""

from collections.abc import Callable
from uuid import uuid4

from particula import citations
from particula.citations import _runs
from particula.citations._catalog import load_catalog
from particula.dynamics import Coagulation, CombineCoagulationStrategy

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
    for hook in ("step", "kernel", "dimensionless"):
        if hook in attributes:
            gaps.add(f"Custom {_name(strategy)}.{hook} dispatch")
    if type(strategy) is CombineCoagulationStrategy:
        for child in strategy.strategies:
            _strategy_gaps(child, gaps, seen)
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
    def record_process(process, uses, gaps):
        """Stage process-level evidence conditional on accepting the cycle."""
        execute = getattr(process.execute, "__func__", None)
        rule = _PROCESS_RULES.get((type(process), execute))
        if "execute" in vars(process):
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
            _strategy_gaps(strategy, gaps, set())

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
