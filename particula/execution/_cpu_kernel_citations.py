"""Stage evidence at actual native composite returns, outside scalar kernels."""

from contextvars import ContextVar
from functools import partial
from types import FunctionType, MethodType
from typing import NamedTuple
from weakref import ReferenceType, ref

import numpy as np

from particula.citations._collection import _owner
from particula.dynamics import (
    ChargedCoagulationStrategy,
    TurbulentShearCoagulationStrategy,
)
from particula.dynamics.coagulation import coagulation_rate
from particula.dynamics.coagulation.coagulation_strategy import (
    brownian_coagulation_strategy as brownian,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    charged_coagulation_strategy as charged,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    coagulation_strategy_abc as rates,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    combine_coagulation_strategy as composite,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    turbulent_shear_coagulation_strategy as shear,
)

_RULES: dict[tuple[type, object], str] = {}
# Each Context owns its accumulated evidence. No mutable log is exposed to
# a child task or a copied Context. Each sum owns its child results.
_results: ContextVar[frozenset] = ContextVar("native_composite_results")


class _ShearTerms(NamedTuple):
    """A confirmed off-diagonal contribution or entries awaiting rounding."""

    off_diagonal: bool = False
    values: np.ndarray | None = None

    def survives(self):
        return self.off_diagonal or (
            self.values is not None and float(self.values.max(initial=0)) > 0
        )


class _PendingRates(NamedTuple):
    kernel: ReferenceType
    results: frozenset
    loss: ReferenceType | None = None
    gain: ReferenceType | None = None
    loss_scope: str | None = None
    empty_gain: bool = False
    vacant: bool = False
    shear: _ShearTerms | None = None


class _ChildResults:
    """Keep child evidence local to one material sum."""

    def __init__(self):
        self.entries = set()
        self.shear = None
        self.dtype = None

    def _add_shear(self, terms):
        if self.shear is None or terms.off_diagonal:
            self.shear = _ShearTerms(terms.off_diagonal)
        if self.shear.off_diagonal or terms.values is None:
            return
        # Only borderline terms need a subtotal. Reproduce the sum's
        # in-place dtype and order at each pair, even if a sibling or
        # callback changed the order of the particle radii.
        with np.errstate(all="ignore"):
            if self.shear.values is None:
                self.shear = _ShearTerms(values=terms.values.astype(self.dtype))
            else:
                np.add(self.shear.values, terms.values, out=self.shear.values)

    def record(self, cls, uses, matrix):
        if type(matrix) is not np.ndarray or matrix.dtype.kind != "f":
            _unqualified.set(True)
        else:
            if self.dtype is None:
                self.dtype = matrix.dtype
            if (
                cls is TurbulentShearCoagulationStrategy
                and type(uses) is frozenset
            ):
                # One positive off-diagonal entry suffices, since shear
                # is nonnegative and the mask removes only self-pairs.
                if matrix.shape[0] > 1 and float(matrix[0, 1]) > 0:
                    self._add_shear(_ShearTerms(off_diagonal=True))
                elif np.any(matrix):
                    self._add_shear(_ShearTerms(values=matrix))
                else:
                    self._add_shear(_ShearTerms())
                return
        self.entries.add((cls, uses))

    def include(self, nested, result):
        if (
            type(result) is np.ndarray
            and result.dtype.kind == "f"
            and self.dtype is None
        ):
            self.dtype = result.dtype
        if nested.shear is not None:
            self._add_shear(nested.shear)
        self.entries.update(
            (cls, target)
            for cls, target in nested.results
            if cls is not TurbulentShearCoagulationStrategy
            or type(target) is not frozenset
        )

    def pending(self, result, exclude_self_pairs):
        """Apply the material mask before restoring vacant slots."""
        if result.shape == (1, 1) and exclude_self_pairs:
            self.entries.clear()
            self.shear = None
        elif self.shear is not None:
            from particula.execution._cpu_citations import _SHEAR_KERNEL_USES

            if exclude_self_pairs and self.shear.values is not None:
                np.fill_diagonal(self.shear.values, 0)
            uses = _SHEAR_KERNEL_USES if self.shear.survives() else frozenset()
            self.entries.add((TurbulentShearCoagulationStrategy, uses))
        return _PendingRates(
            ref(result), frozenset(self.entries), shear=self.shear
        )


_pending: ContextVar[_PendingRates | None] = ContextVar(
    "pending_composite_rates", default=None
)
_unqualified: ContextVar[bool] = ContextVar(
    "unqualified_composite_rates", default=False
)
_NATIVE_KERNEL = composite.CombineCoagulationStrategy.kernel
_NATIVE_LOSS = rates.CoagulationStrategyABC.loss_rate
_NATIVE_GAIN = rates.CoagulationStrategyABC.gain_rate
_SHEAR_KERNEL = shear._NATIVE_KERNEL
_SHEAR_LAW = shear._NATIVE_LAW


def _bound_to(method, obj, function):
    return (
        type(method) is MethodType
        and method.__self__ is obj
        and method.__func__ is function
    )


_net_result: ContextVar[tuple | None] = ContextVar("net_result", default=None)


_custom_net_rate: ContextVar[bool] = ContextVar(
    "custom_net_rate", default=False
)


class KernelScope:
    """Observe one qualified process on its opening task, thread and process."""

    def __init__(self, children, *, nested=False):
        self.nested = nested
        self.children = children
        self.owner = _owner()
        self.open = False

    def __enter__(self):
        self._custom_token = _custom_net_rate.set(False)
        self._net_token = _net_result.set(None)
        self._pending_token = _pending.set(None)
        self._unqualified_token = _unqualified.set(False)
        self._results_token = _results.set(frozenset())
        self._observer_token = composite._sum_observer.set(self)
        self.open = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.open = False
        custom_net_rate = _custom_net_rate.get()
        _custom_net_rate.reset(self._custom_token)
        pending = _pending.get()
        self.witness = pending.kernel if self.nested and pending else None
        self.shear = pending.shear if pending else None
        results = self.results = (
            pending.results if self.nested and pending else _results.get()
        )
        unqualified = (
            _unqualified.get()
            or (not self.nested and pending is not None)
            or _net_result.get() is not None
        )
        self.qualified = not unqualified
        _net_result.reset(self._net_token)
        _pending.reset(self._pending_token)
        _unqualified.reset(self._unqualified_token)
        composite._sum_observer.reset(self._observer_token)
        _results.reset(self._results_token)
        self.uses, self.gaps = set(), set()
        if exc_type is None:
            if custom_net_rate:
                self.gaps.add("Custom net_rate dispatch in density update")
            if unqualified:
                self.gaps.add(
                    "Native gain/loss use of the composite kernel is unverified"
                )
            for cls, target in results if self.qualified else ():
                if type(target) is frozenset:
                    self.uses.update(target)
                    continue
                if issubclass(cls, ChargedCoagulationStrategy):
                    self.gaps.add(
                        "Charged child dimensionless_kernel and "
                        "kernel_strategy dispatch are unqualified"
                    )
                    continue
                key = _RULES.get((cls, target))
                if key is None:
                    name = f"{cls.__module__}.{cls.__qualname__}"
                    self.gaps.add(f"Unindexed child result: {name}")
                else:
                    self.uses.add(key)

    def check_kernel(self, strategy, method):
        """Require the actual outer kernel callable to be native."""
        if not _bound_to(method, strategy, _NATIVE_KERNEL):
            _unqualified.set(True)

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
        results = _ChildResults()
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
        if _pending.get() is not None:
            _unqualified.set(True)
        if type(result) is np.ndarray:
            _pending.set(results.pending(result, exclude_self_pairs))
        else:
            _pending.set(None)
            _unqualified.set(True)
        return result

    def kernel(self, method, material, matrix):
        """Follow the exact native sum through conversion or slot padding."""
        if method is not composite._NATIVE_COMBINE_LAW or matrix is material:
            return
        pending = _pending.get()
        if material is None:
            # No child ran. Keep the zero matrix for the native loss only.
            if pending is not None:
                _unqualified.set(True)
            _pending.set(_PendingRates(ref(matrix), frozenset(), vacant=True))
        elif pending is not None and pending.kernel() is material:
            _pending.set(pending._replace(kernel=ref(matrix)))

    def rate_return(self, role, function, kernel, result, mode=None):
        """Pin only a canonical numerical return for this exact matrix."""
        pending = _pending.get()
        if pending is None or pending.kernel() is not kernel:
            return
        if role == "loss":
            value = (
                ref(result)
                if function is rates._ORIG_LOSS_DISCRETE
                and type(result) is np.ndarray
                else None
            )
            loss = (
                coagulation_rate._CONTRACTION
                if mode == "optimized"
                else coagulation_rate._OUTER
            )
            _pending.set(pending._replace(loss=value, loss_scope=loss))
        elif role == "empty_gain":
            _pending.set(pending._replace(gain=ref(result), empty_gain=True))
        elif role == "gain":
            value = (
                ref(result)
                if function is rates._ORIG_GAIN_DISCRETE
                and type(result) is np.ndarray
                else None
            )
            _pending.set(pending._replace(gain=value))

    def consume(
        self, strategy, kernel, loss_method, loss, gain_method, gain, net
    ):
        """Commit only the exact gain and loss returns used by net rate."""
        pending = _pending.get()
        if pending is None:
            return
        _pending.set(None)
        if (
            self.open
            and self.owner == _owner()
            and pending.kernel() is kernel
            and pending.loss is not None
            and pending.loss() is loss
            and pending.gain is not None
            and pending.gain() is gain
            and loss is not None
            and gain is not None
            and _bound_to(loss_method, strategy, _NATIVE_LOSS)
            and _bound_to(gain_method, strategy, _NATIVE_GAIN)
        ):
            # Vacant slots skip all material laws but still consume loss.
            results = pending.results
            if pending.vacant or any(
                type(target) is frozenset for _, target in results
            ):
                uses = {pending.loss_scope}
                if not pending.empty_gain:
                    uses.add(coagulation_rate._GAIN)
                results = results | {(type(strategy), frozenset(uses))}
            _net_result.set((ref(net), results))
        else:
            _unqualified.set(True)

    def updated(self, rate, native_dispatch):
        """Credit the net rate used in the accepted density write."""
        receipt = _net_result.get()
        _net_result.set(None)
        if not native_dispatch:
            _custom_net_rate.set(True)
        if not native_dispatch or receipt is None or receipt[0]() is not rate:
            _unqualified.set(True)
        else:
            _results.set(_results.get() | receipt[1])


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
        from particula.execution._cpu_citations import _stored

        children = _stored(strategy, "strategies")
        if type(children) not in (tuple, list):
            _unqualified.set(True)
            return law(strategy, particle, temperature, pressure, **options)
        with KernelScope(children, nested=True) as nested:
            result = law(strategy, particle, temperature, pressure, **options)
        if (
            not nested.qualified
            or nested.witness is None
            or nested.witness() is not result
            or not nested.results
            or type(result) is not np.ndarray
            or result.dtype.kind != "f"
        ):
            _unqualified.set(True)
        results.include(nested, result)
        return result
    if (
        (
            type(strategy) is brownian.BrownianCoagulationStrategy
            and law is brownian._NATIVE_LAW
            and _bound_to(method, strategy, brownian._NATIVE_KERNEL)
        )
        or (
            type(strategy) is ChargedCoagulationStrategy
            and law is charged._NATIVE_LAW
            and _bound_to(method, strategy, charged._NATIVE_KERNEL)
        )
        or (
            type(strategy) is TurbulentShearCoagulationStrategy
            and law is _SHEAR_LAW
            and _bound_to(method, strategy, _SHEAR_KERNEL)
        )
    ) and (type(strategy), law) not in _RULES:
        from particula.execution._cpu_citations import (
            _indexed_strategy,
            _observe_return,
        )

        if _indexed_strategy(strategy, stage="kernel"):
            result, uses = _observe_return(
                "material",
                law,
                strategy,
                particle,
                temperature,
                pressure,
                **options,
            )
            results.record(type(strategy), uses, result)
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
    # Native shear can promote the sum when its controls use long double.
    # Keep the original restrictions on opaque and overridden children.
    if type(result) is not np.ndarray or (
        result.dtype != np.float64
        and not (
            result.dtype.kind == "f"
            and type(strategy) is TurbulentShearCoagulationStrategy
            and _bound_to(method, strategy, _SHEAR_KERNEL)
            and law is _SHEAR_LAW
        )
    ):
        _unqualified.set(True)
    results.record(
        type(strategy), target if type(target) is FunctionType else None, result
    )
    return result
