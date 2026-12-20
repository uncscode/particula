"""Accepted CPU execution evidence, independent of checkpoint state."""

from collections.abc import Callable
from functools import lru_cache
from inspect import getattr_static
from types import GetSetDescriptorType, MethodType
from uuid import uuid4

import numpy as np

from particula import citations
from particula.aerosol import Aerosol
from particula.citations import _collection, _runs
from particula.citations._catalog import load_catalog
from particula.dynamics import (
    ChargedCoagulationStrategy,
    Coagulation,
    CombineCoagulationStrategy,
)
from particula.dynamics.coagulation import brownian_kernel, coagulation_rate
from particula.dynamics.coagulation.coagulation_strategy import (
    _native_step,
    _native_validation,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    brownian_coagulation_strategy as brownian,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    coagulation_strategy_abc as rate_strategy,
)
from particula.dynamics.particle_process import _NATIVE_COAGULATION_RATE_HOOKS
from particula.execution import _cpu_kernel_citations
from particula.particles.particle_data import ParticleData
from particula.particles.properties.knudsen_number_module import (
    _SCOPE as _PARTICLE_KNUDSEN,
)
from particula.particles.properties.knudsen_number_module import (
    _native_quotient,
)

_ADMITTED_MATERIAL = _native_validation.native_kernel(brownian._NATIVE_MATERIAL)
_NATIVE_EXECUTE = Coagulation.execute
_MISSING = object()


@lru_cache(maxsize=64)
def _namespaces(mro):
    # Cache only live class dictionaries. Replacement hooks and fields remain
    # visible, and a changed inheritance order gets a distinct entry.
    return tuple(vars(base) for base in mro if base is not object)


def _fields(component):
    """Read native storage without invoking user-defined descriptors."""
    for namespace in _namespaces(type(component).__mro__):
        accessor = namespace.get("__dict__")
        if accessor is not None:
            if type(accessor) is GetSetDescriptorType:
                return accessor.__get__(component)
            break
    return {}


def _stored(component, name):
    """Admit an ordinary instance field only on an unmodified lookup path."""
    value = _fields(component).get(name, _MISSING)
    if value is _MISSING:
        return _MISSING
    namespaces = _namespaces(type(component).__mro__)
    if any(name in ns or "__getattribute__" in ns for ns in namespaces):
        return _MISSING
    return value


def _native_rates():
    return (
        vars(rate_strategy).get("coagulation_rate") is coagulation_rate
        and vars(coagulation_rate).get("get_coagulation_gain_rate_discrete")
        is rate_strategy._ORIG_GAIN_DISCRETE
        and vars(coagulation_rate).get("get_coagulation_loss_rate_discrete")
        is rate_strategy._ORIG_LOSS_DISCRETE
    )


def _unchanged_hooks(obj, hooks):
    return _fields(obj).keys().isdisjoint(hooks) and all(
        getattr_static(type(obj), name, _MISSING) is hook
        for name, hook in hooks.items()
    )


def native_brownian_transport(process):
    """Identify the native discrete Brownian transport candidate."""
    if type(process) is not Coagulation:
        return False
    obj = _stored(process, "coagulation_strategy")
    mode = _stored(process, "algorithm_mode")
    return (
        type(mode) is str
        and mode in ("optimized", "reference")
        and _native_brownian_strategy(obj)
    )


def _native_brownian_strategy(obj):
    cls = brownian.BrownianCoagulationStrategy
    if type(obj) is not cls:
        return False
    distribution = _stored(obj, "distribution_type")
    kernel = getattr_static(cls, "kernel", _MISSING)
    return (
        type(distribution) is str
        and distribution == "discrete"
        and brownian.get_brownian_kernel_via_system_state
        is brownian._NATIVE_SYSTEM_KERNEL
        and brownian._material_kernel is brownian._NATIVE_MATERIAL
        and _native_transport_hooks()
        and rate_strategy.net_rate_native is _native_step._NATIVE_NET_RATE
        and _native_step.net_rate_native is _native_step._NATIVE_NET_RATE
        and _native_step._call_strategy_kernel
        is _native_step._NATIVE_CALL_KERNEL
        and _native_rates()
        and _unchanged_hooks(obj, brownian._NATIVE_RATE_HOOKS)
        and "kernel" not in _fields(obj)
        and kernel is brownian._NATIVE_KERNEL
        and vars(kernel).get("_coagulation_material_kernel")
        is brownian._NATIVE_LAW
    )


def run_rate_query(func, process, aerosol):
    """Admit actual helper returns only after the whole query succeeds."""
    parent = _collection._current()
    if parent is None:
        return func(process, aerosol)
    with _collection.suppress():
        qualified = (
            _PARTICLE_KNUDSEN not in parent.uses
            and type(aerosol) is Aerosol
            and type(aerosol.particles) is ParticleData
            and native_brownian_transport(process)
            and _unchanged_hooks(process, _NATIVE_COAGULATION_RATE_HOOKS)
        )
        if not qualified:
            return func(process, aerosol)
        proof = _TransportUse()
        result = func(process, aerosol, proof.box)
    proof.publish(result)
    return result


def _native_transport_hooks():
    return all(
        ns.get(name) is expected
        for ns, name, expected in brownian_kernel._NATIVE_TRANSPORT_HOOKS
    )


def run_transport_query(func, *args, **kwargs):
    parent = _collection._current()
    if parent is None:
        return func(*args, **kwargs)
    with _collection.suppress():
        if _PARTICLE_KNUDSEN in parent.uses or not _native_transport_hooks():
            return func(*args, **kwargs)
        proof = _TransportUse()
        result = proof.system_kernel(*args, **kwargs)
    proof.publish(result)
    return result


def run_strategy_query(
    func, strategy, particle, temperature, pressure, **options
):
    """Admit only the consumed quotient on the native numerical path."""
    args = (strategy, particle, temperature, pressure)
    parent = _collection._current()
    if parent is None:
        return func(*args, **options)
    with _collection.suppress():
        if (
            _PARTICLE_KNUDSEN in parent.uses
            or type(particle) is not ParticleData
            or not _native_brownian_strategy(strategy)
        ):
            return func(*args, **options)
        proof = _TransportUse()
        if func is brownian._NATIVE_KERNEL.__wrapped__:
            result = proof.kernel(*args, **options)
        else:
            result = proof.net_rate(*args, **options)
    proof.publish(result)
    return result


class _TransportUse:
    """A stack-local witness passed only to the native material calculation.

    The collector is masked while setup, validation and the numerical query
    run. One callback receives the exact quotient consumed in transport.
    """

    def __init__(self):
        self.observed = False

    def quotient(self, path, radius, result):
        if not self.observed:
            self.observed = _native_quotient(path, radius, result)

    def system_kernel(self, *args, **kwargs):
        return brownian_kernel._system_state_kernel(
            *args, **kwargs, observe=self.quotient
        )

    def kernel(self, *args, **kwargs):
        return _ADMITTED_MATERIAL(
            *args, **kwargs, system_kernel=self.material_system_kernel
        )

    def material_system_kernel(self, *args, **kwargs):
        target = brownian.get_brownian_kernel_via_system_state
        if (
            target is brownian._NATIVE_SYSTEM_KERNEL
            and _native_transport_hooks()
        ):
            return self.system_kernel(*args, **kwargs)
        return target(*args, **kwargs)

    def selected_kernel(self, method, *args, **kwargs):
        if (
            type(method) is MethodType
            and method.__func__ is brownian._NATIVE_KERNEL
            and _native_brownian_strategy(method.__self__)
        ):
            return self.kernel(method.__self__, *args, **kwargs)
        return method(*args, **kwargs)

    def net_rate(self, *args, **kwargs):
        return _native_step.net_rate_native(
            *args, **kwargs, _evaluate_kernel=self.selected_kernel
        )

    def box(self, worker, state):
        if (
            not self.observed
            and native_brownian_transport(worker)
            and _unchanged_hooks(worker, _NATIVE_COAGULATION_RATE_HOOKS)
        ):
            return worker._rate_box(state, _evaluate_native=self.net_rate)
        return worker._rate_box(state)

    def publish(self, result):
        if not self.observed:
            return
        if (
            type(result) is np.ndarray
            and result.dtype.kind in "fibu"
            and result.size
        ):
            if np.isfinite(np.max(result)) and np.isfinite(np.min(result)):
                _collection.mark(_PARTICLE_KNUDSEN)
        elif (
            type(result) is float or type(result) is np.float64
        ) and np.isfinite(result):
            _collection.mark(_PARTICLE_KNUDSEN)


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
_EXECUTE_DISPATCH = _hook_inventory(
    Coagulation, ("execute", "__getattribute__")
)
_STRATEGY_HOOKS = ("step", "kernel", "net_rate", "gain_rate", "loss_rate")
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)


def _native_dispatch(component, hooks, inventory):
    return _fields(component).keys().isdisjoint(hooks) and all(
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


def _ordinary_hook(component, attributes, name, expected):
    if name in attributes:
        return False
    for namespace in _namespaces(type(component).__mro__):
        if name in namespace:
            return namespace[name] is expected
    return False


def _strategy_gaps(strategy, gaps, seen):
    if id(strategy) in seen:
        return
    seen.add(id(strategy))
    gaps.add(f"Unindexed configured strategy: {_name(strategy)}")
    attributes = _fields(strategy)
    for hook in ("step", "kernel", "dimensionless", "dimensionless_kernel"):
        if hook in attributes:
            gaps.add(f"Custom {_name(strategy)}.{hook} dispatch")
    if type(strategy) is CombineCoagulationStrategy:
        if not _ordinary_hook(strategy, attributes, "step", _COMBINE_STEP):
            gaps.add(f"Custom {_name(strategy)}.step dispatch")
            return
        children = _stored(strategy, "strategies")
        if type(children) not in (tuple, list):
            gaps.add(f"Unqualified {_name(strategy)}.strategies dispatch")
            return
        for child in children:
            _strategy_gaps(child, gaps, seen)
    if type(strategy) is ChargedCoagulationStrategy and not _ordinary_hook(
        strategy, attributes, "dimensionless_kernel", _CHARGED_DIMENSIONLESS
    ):
        gaps.add(f"Custom {_name(strategy)}.dimensionless_kernel dispatch")
    kernel = _stored(strategy, "kernel_strategy")
    if kernel is not _MISSING and kernel is not None:
        _strategy_gaps(kernel, gaps, seen)


def _record_coagulation(process, strategy, gaps):
    if (
        type(strategy) is CombineCoagulationStrategy
        and not _cpu_kernel_citations._RULES
    ):
        # No child dispatch has been qualified. A single gap covers the
        # whole subtree even if its configuration changes during execution.
        gaps.add("Composite child execution coverage is unqualified")
        return None
    distribution = _stored(strategy, "distribution_type")
    if type(distribution) is not str:
        gaps.add("Unqualified distribution_type descriptor")
        return None
    gaps.add(f"Unindexed distribution: {distribution}")
    if (
        type(strategy) is CombineCoagulationStrategy
        and distribution == "discrete"
        and _native_dispatch(process, _PROCESS_HOOKS, _PROCESS_DISPATCH)
        and _native_dispatch(strategy, _STRATEGY_HOOKS, _COMBINE_DISPATCH)
    ):
        children = _stored(strategy, "strategies")
        if type(children) not in (tuple, list):
            gaps.add("Unqualified composite strategies descriptor")
            return None
        if not _native_rates():
            gaps.add("Custom discrete gain or loss function dispatch")
            return None
        gaps.add(f"Unindexed configured strategy: {_name(strategy)}")
        return _cpu_kernel_citations.KernelScope(children)
    elif type(strategy) is CombineCoagulationStrategy:
        for hook in _STRATEGY_HOOKS:
            if not _native_dispatch(
                strategy,
                (hook,),
                tuple(entry for entry in _COMBINE_DISPATCH if entry[1] == hook),
            ):
                gaps.add(f"Custom {_name(strategy)}.{hook} dispatch")
    _strategy_gaps(strategy, gaps, set())
    return None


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
        if "execute" in _fields(process) or (
            type(process) is Coagulation
            and (
                execute is not _NATIVE_EXECUTE
                or not _native_dispatch(
                    process, ("execute",), _EXECUTE_DISPATCH
                )
            )
        ):
            gaps.add(f"Custom {_name(process)}.execute dispatch")
            return
        if type(process) is Coagulation:
            strategy = _stored(process, "coagulation_strategy")
            if strategy is _MISSING:
                gaps.add("Unqualified coagulation_strategy descriptor")
                return None
        if rule is not None:
            observed = rule(process)
            if observed is not None:
                uses.add(observed)
        gaps.add(f"Incomplete method coverage for process: {_name(process)}")
        if type(process) is Coagulation:
            return _record_coagulation(process, strategy, gaps)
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
