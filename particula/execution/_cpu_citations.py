"""Accepted CPU execution evidence, independent of checkpoint state."""

from collections.abc import Callable
from contextlib import nullcontext
from contextvars import ContextVar
from functools import lru_cache
from inspect import getattr_static
from types import GetSetDescriptorType, MethodType
from uuid import uuid4
from weakref import ref

import numpy as np

from particula import citations
from particula._citation_guard import (
    call_unobserved,
    current_witness,
    native_real,
    transport_witness,
)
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
)
from particula.dynamics.coagulation.coagulation_strategy import (
    brownian_coagulation_strategy as brownian,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    coagulation_strategy_abc as rate_strategy,
)
from particula.dynamics.particle_process import _NATIVE_COAGULATION_RATE_HOOKS
from particula.execution import _cpu_kernel_citations
from particula.gas.properties.dynamic_viscosity import (
    _DEFAULT_USES as _AIR_VISCOSITY,
)
from particula.gas.properties.dynamic_viscosity import _positive_real
from particula.gas.properties.mean_free_path import (
    _DEFAULT_USES as _AIR_PATH,
)
from particula.particles.particle_data import ParticleData
from particula.particles.properties.aerodynamic_mobility_module import (
    _SCOPE as _MOBILITY,
)
from particula.particles.properties.knudsen_number_module import (
    _SCOPE as _PARTICLE_KNUDSEN,
)
from particula.particles.properties.knudsen_number_module import (
    _native_quotient,
)
from particula.particles.properties.mean_thermal_speed_module import (
    _SCOPE as _MEAN_SPEED,
)
from particula.particles.properties.slip_correction_module import (
    _SCOPE as _SLIP,
)

# Native Brownian transport uses the default air mass and viscosity law.
_OTHER_TRANSPORT = _AIR_VISCOSITY | {
    _PARTICLE_KNUDSEN,
    _SLIP,
    _MOBILITY,
    _MEAN_SPEED,
}
_BROWNIAN_TRANSPORT = _OTHER_TRANSPORT | _AIR_PATH
_RATE_USES = {
    mode: _BROWNIAN_TRANSPORT | {coagulation_rate._GAIN, loss}
    for mode, loss in (
        ("optimized", coagulation_rate._CONTRACTION),
        ("reference", coagulation_rate._OUTER),
    )
}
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
        return call_unobserved(func, process, aerosol)
    with _collection.suppress():
        mode = (
            _stored(process, "algorithm_mode")
            if type(process) is Coagulation
            else None
        )
        expected = _RATE_USES.get(mode) if type(mode) is str else None
        qualified = (
            expected is not None
            and not expected <= parent.uses
            and type(aerosol) is Aerosol
            and type(aerosol.particles) is ParticleData
            and native_brownian_transport(process)
            and _unchanged_hooks(process, _NATIVE_COAGULATION_RATE_HOOKS)
        )
        if not qualified:
            return func(process, aerosol)
        observed: frozenset[str] = frozenset()

        def box(worker, state):
            nonlocal observed
            method = worker._rate_box
            if (
                observed == expected
                or not native_brownian_transport(worker)
                or not _bound_to(
                    method, worker, _NATIVE_COAGULATION_RATE_HOOKS["_rate_box"]
                )
            ):
                return method(state)
            result, uses = _observe_return("box", method, state)
            observed |= uses
            return result

        result = func(process, aerosol, box)
    _publish_transport(observed, result)
    return result


def _native_transport_hooks():
    return all(
        ns.get(name) is expected
        for ns, name, expected in brownian_kernel._NATIVE_TRANSPORT_HOOKS
    )


def run_transport_query(func, *args, **kwargs):
    def eligible():
        return (
            type(kwargs.get("algorithm_mode")) is str
            and all(native_real(arg) for arg in args)
            and _native_transport_hooks()
        )

    return _run_query("system", func, args, kwargs, eligible)


def run_strategy_query(
    func, strategy, particle, temperature, pressure, **options
):
    """Run the original strategy and certify its actual numerical return."""

    def eligible():
        return (
            type(particle) is ParticleData
            and native_real(temperature)
            and native_real(pressure)
            and type(options.get("algorithm_mode", "optimized")) is str
            and _native_brownian_strategy(strategy)
        )

    stage = "kernel" if func is brownian._NATIVE_KERNEL.__wrapped__ else "net"
    return _run_query(
        stage,
        func,
        (strategy, particle, temperature, pressure),
        options,
        eligible,
    )


def _run_query(stage, func, args, options, eligible):
    parent = _collection._current()
    nested = parent is None and current_witness() is not None
    if parent is None and not nested:
        return func(*args, **options)
    with nullcontext() if nested else _collection.suppress():
        expected = _BROWNIAN_TRANSPORT
        if (
            stage == "net"
            and type(mode := options.get("algorithm_mode", "optimized")) is str
        ):
            expected = _RATE_USES.get(mode, expected)
        if (parent is not None and expected <= parent.uses) or not eligible():
            if nested:
                _child_return.set(())
            return call_unobserved(func, *args, **options)
        result, observed = _observe_return(stage, func, *args, **options)
    if nested:
        if observed:
            _remember(stage, result, target=_child_return, uses=observed)
        else:
            _child_return.set(())
    else:
        _publish_transport(observed, result)
    return result


def _publish_transport(observed, result):
    if not observed:
        return
    if type(result) is np.ndarray:
        if result.dtype.kind not in "fibu" or not result.size:
            return
    elif type(result) is not float and type(result) is not np.float64:
        return
    if np.isfinite(np.max(result)) and np.isfinite(np.min(result)):
        for scope in observed:
            _collection.mark(scope)


def _bound_to(method, obj, function):
    return (
        type(method) is MethodType
        and method.__self__ is obj
        and method.__func__ is function
    )


# Keep only the numerical returns awaiting their next consumer. Context copies
# cannot mutate the opening call's receipt or retain its particle arrays.
_receipt: ContextVar[tuple] = ContextVar(
    "brownian_transport_receipt", default=()
)


# A nested public query returns one weak witness to its immediate caller.
# Its intermediate transport, gain and loss values stay in its own frame.
_child_return: ContextVar[tuple] = ContextVar(
    "brownian_child_return", default=()
)


def _remember(stage, *values, target=_receipt, uses=None):
    # Carry the selected method set with the actual numerical returns.
    # A new transport or nested query supplies its own set.
    if uses is None:
        uses = _receipt.get()[-1]
    refs = []
    for value in values:
        if type(value) is np.ndarray:
            refs.append(ref(value))
        elif type(value) is float or type(value) is np.float64:
            refs.append(lambda value=value: value)
        else:
            target.set(())
            return
    target.set((stage, *refs, uses))


def _matches(stage, *values, target=_receipt):
    saved = target.get()
    return (
        len(saved) == len(values) + 2
        and saved[0] == stage
        and all(
            r() is value for r, value in zip(saved[1:-1], values, strict=True)
        )
    )


def _observe_return(stage, func, *args, **kwargs):
    child = _child_return.set(())
    receipt = _receipt.set(())
    token = transport_witness.set(_TransportUse)
    try:
        result = func(*args, **kwargs)
        uses = _receipt.get()[-1] if _matches(stage, result) else frozenset()
        return result, uses
    finally:
        transport_witness.reset(token)
        _receipt.reset(receipt)
        _child_return.reset(child)


class _TransportUse:
    """Follow actual native returns from diffusivity to a kernel or net rate."""

    @staticmethod
    def discard():
        _receipt.set(())

    @staticmethod
    def transport(
        path, radius, quotient, diffusivity, operands, speed, selected
    ):
        native_dispatch = all(
            actual is native
            for actual, native in zip(
                selected,
                brownian_kernel._NATIVE_TRANSPORT_FUNCTIONS,
                strict=True,
            )
        )
        # Never dispatch a citation-only NumPy reduction on an opaque return.
        if (
            native_dispatch
            and all(native_real(value) for value in operands)
            and native_real(speed)
            and native_real(quotient)
            and _native_quotient(path, radius, quotient)
        ):
            # A zero length can produce valid Kn = 0 and slip = 1.
            uses = (
                _BROWNIAN_TRANSPORT
                if _positive_real(path)
                else _OTHER_TRANSPORT
            )
            if not _positive_real(speed):
                uses = uses - {_MEAN_SPEED}
            _remember("diffusivity", diffusivity, uses=uses)
        else:
            _receipt.set(())

    @staticmethod
    def pair(transport, pair, diffusivity, result):
        if (
            transport is brownian_kernel._NATIVE_TRANSPORT
            and pair is brownian_kernel._NATIVE_PAIR
            and _matches("diffusivity", diffusivity)
        ):
            _remember("system", result)
        else:
            _receipt.set(())

    @staticmethod
    def material(law, system, result):
        if (
            law is brownian._NATIVE_MATERIAL
            and system is brownian._NATIVE_SYSTEM_KERNEL
            and _matches("system", result, target=_child_return)
        ):
            _remember("material", result, uses=_child_return.get()[-1])
        else:
            _receipt.set(())

    @staticmethod
    def kernel(method, material, matrix):
        if method is brownian._NATIVE_LAW and _matches("material", material):
            _remember("kernel", matrix)
        else:
            _receipt.set(())

    @staticmethod
    def selected_kernel(strategy, method, matrix):
        if (
            type(strategy) is brownian.BrownianCoagulationStrategy
            and _bound_to(method, strategy, brownian._NATIVE_KERNEL)
            and _matches("kernel", matrix, target=_child_return)
        ):
            _remember("selected", matrix, uses=_child_return.get()[-1])
        else:
            _receipt.set(())

    @staticmethod
    def rate_return(role, function, kernel, result, mode=None):
        if role == "loss":
            if function is rate_strategy._ORIG_LOSS_DISCRETE and _matches(
                "selected", kernel
            ):
                # Native validation supplies a vector and a square matrix.
                # Keep these uses provisional through gain and subtraction.
                loss = (
                    coagulation_rate._CONTRACTION
                    if mode == "optimized"
                    else coagulation_rate._OUTER
                )
                uses = _receipt.get()[-1] | {loss}
                _remember("loss", kernel, result, uses=uses)
        else:
            pending = _receipt.get()
            skipped = role == "empty_gain" and function is None
            if (
                (skipped or function is rate_strategy._ORIG_GAIN_DISCRETE)
                and pending
                and pending[0] == "loss"
                and pending[1]() is kernel
            ):
                # The native empty-population return participates in the
                # subtraction without evaluating the gain integral.
                uses = pending[-1]
                if not skipped:
                    uses = uses | {coagulation_rate._GAIN}
                _remember("gain", kernel, pending[2](), result, uses=uses)

    @staticmethod
    def net(strategy, kernel, loss_method, loss, gain_method, gain, net):
        if (
            _matches("gain", kernel, loss, gain)
            and _bound_to(
                loss_method, strategy, brownian._NATIVE_RATE_HOOKS["loss_rate"]
            )
            and _bound_to(
                gain_method, strategy, brownian._NATIVE_RATE_HOOKS["gain_rate"]
            )
        ):
            _remember("net", net)
        else:
            _receipt.set(())

    @staticmethod
    def box(evaluate, result):
        if evaluate is _native_step._NATIVE_NET_RATE and _matches(
            "net", result
        ):
            _remember("box", result)
        else:
            _receipt.set(())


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
