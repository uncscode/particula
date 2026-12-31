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
    density_uses,
    native_real,
    seen,
    transport_witness,
)
from particula.aerosol import Aerosol
from particula.citations import _collection, _runs
from particula.citations._catalog import load_catalog
from particula.dynamics import (
    ChargedCoagulationStrategy,
    Coagulation,
    CombineCoagulationStrategy,
    MassCondensation,
    TurbulentShearCoagulationStrategy,
)
from particula.dynamics.chemistry import binding as gas_binding
from particula.dynamics.chemistry import process as gas_process
from particula.dynamics.chemistry._citations import GasScope
from particula.dynamics.chemistry.binding import BoundMechanism
from particula.dynamics.chemistry.process import GasChemistry
from particula.dynamics.coagulation import brownian_kernel, coagulation_rate
from particula.dynamics.coagulation import (
    charged_dimensionless_kernel as dimensionless,
)
from particula.dynamics.coagulation import turbulent_shear_kernel as shear
from particula.dynamics.coagulation.coagulation_strategy import (
    _native_step,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    brownian_coagulation_strategy as brownian,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    charged_coagulation_strategy as charged,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    coagulation_strategy_abc as rate_strategy,
)
from particula.dynamics.condensation import _citations as growth
from particula.dynamics.particle_process import _NATIVE_COAGULATION_RATE_HOOKS
from particula.execution import _cpu_kernel_citations
from particula.gas.properties import kinematic_viscosity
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
from particula.particles.properties.coulomb_enhancement import _valid_contact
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
_PAIR = {
    "optimized": "coagulation.brownian.kernel.optimized",
    "reference": "coagulation.brownian.kernel.reference",
}
_OTHER_TRANSPORT = _AIR_VISCOSITY | {
    "coagulation.brownian.collection",
    _PARTICLE_KNUDSEN,
    _SLIP,
    _MOBILITY,
    _MEAN_SPEED,
}
_BROWNIAN_TRANSPORT = _OTHER_TRANSPORT | _AIR_PATH
_KERNEL_USES = {
    mode: _BROWNIAN_TRANSPORT | {implementation}
    for mode, implementation in _PAIR.items()
}
_RATE_USES = {
    mode: _KERNEL_USES[mode] | {coagulation_rate._GAIN, loss}
    for mode, loss in (
        ("optimized", coagulation_rate._CONTRACTION),
        ("reference", coagulation_rate._OUTER),
    )
}
_SHEAR = "coagulation.shear.kernel"
_SHEAR_UPDATE = "coagulation.shear.discrete"
_SHEAR_KERNEL_USES = kinematic_viscosity._AIR_USES | {_SHEAR}
_SHEAR_USES = {
    mode: _SHEAR_KERNEL_USES | (uses - _KERNEL_USES[mode])
    for mode, uses in _RATE_USES.items()
}
_STEP_USES = {
    mode: uses | {"coagulation.brownian.discrete"}
    for mode, uses in _RATE_USES.items()
}
_CHARGED_TRANSPORT = (
    _AIR_VISCOSITY
    | _AIR_PATH
    | {
        _PARTICLE_KNUDSEN,
        _SLIP,
        "particle.transport.friction.numpy",
        "coagulation.charged.dimensional",
    }
)
_CONTACT = "particle.coulomb.potential"
_KINETIC = "particle.coulomb.kinetic"
_CONTINUUM = "particle.coulomb.continuum"
_DIFFUSIVE = "particle.coulomb.diffusive_knudsen"
_NEUTRAL = _CHARGED_TRANSPORT | {_DIFFUSIVE, dimensionless._FIT}
_ENHANCED = _CHARGED_TRANSPORT | {_CONTACT, _KINETIC, _CONTINUUM, _DIFFUSIVE}
_REFERENCE = _CHARGED_TRANSPORT | {
    f"{scope}.numpy" for scope in (_CONTACT, _KINETIC, _CONTINUUM)
}
# A repeated reference calculation cannot add more than these methods.
# An optimized one can always encounter a new cutoff or fall back.
_FULL_REFERENCE = _REFERENCE | {
    _DIFFUSIVE + ".numpy",
    dimensionless._FIT,
    dimensionless._CORRECTION,
    dimensionless._MODEL + ".reference",
}
_FULL_RATE = _FULL_REFERENCE | {coagulation_rate._GAIN, coagulation_rate._OUTER}
_FULL_STEP = _FULL_RATE | {"coagulation.charged.discrete"}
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
    return _native_process(process, _native_brownian_strategy)


def _native_process(process, accepts):
    """Identify an admitted native discrete process."""
    if type(process) is not Coagulation:
        return False
    obj = _stored(process, "coagulation_strategy")
    mode = _stored(process, "algorithm_mode")
    return (
        type(mode) is str
        and mode in ("optimized", "reference")
        and accepts(obj)
    )


def _native_rate_path(stage):
    """Check the rate callable selected by this query or step."""
    if stage == "kernel":
        return True
    owner = rate_strategy if stage == "net" else _native_step
    return (
        owner.net_rate_native is _native_step._NATIVE_NET_RATE
        and _native_step._call_strategy_kernel
        is _native_step._NATIVE_CALL_KERNEL
        and _native_rates()
    )


def _native_brownian_strategy(obj, *, stage="step"):
    cls = brownian.BrownianCoagulationStrategy
    if type(obj) is not cls:
        return False
    distribution = _stored(obj, "distribution_type")
    kernel = vars(cls).get("kernel")
    return (
        type(distribution) is str
        and distribution == "discrete"
        and brownian.get_brownian_kernel_via_system_state
        is brownian._NATIVE_SYSTEM_KERNEL
        and brownian._material_kernel is brownian._NATIVE_MATERIAL
        and _native_transport_hooks()
        and _native_rate_path(stage)
        and _native_dispatch(obj, _STRATEGY_HOOKS, _BROWNIAN_DISPATCH)
        and kernel is brownian._NATIVE_KERNEL
        and vars(kernel).get("_coagulation_material_kernel")
        is brownian._NATIVE_LAW
    )


def _native_charged_strategy(obj, *, stage="step"):
    if type(obj) is not ChargedCoagulationStrategy:
        return False
    model = _stored(obj, "kernel_strategy")
    distribution = _stored(obj, "distribution_type")
    return (
        type(model) is charged.CoulombGopalakrishnan2012KernelStrategy
        and type(distribution) is str
        and distribution == "discrete"
        and _native_dispatch(obj, _CHARGED_HOOKS, _CHARGED_DISPATCH)
        and _native_dispatch(model, _MODEL_HOOKS, _MODEL_DISPATCH)
        and vars(charged._NATIVE_KERNEL).get("_coagulation_material_kernel")
        is charged._NATIVE_LAW
        and _native_rate_path(stage)
    )


def _native_shear_strategy(obj, *, stage="step"):
    if type(obj) is not TurbulentShearCoagulationStrategy:
        return False
    distribution = _stored(obj, "distribution_type")
    return (
        type(distribution) is str
        and distribution == "discrete"
        and native_real(_stored(obj, "fluid_density"))
        and native_real(_stored(obj, "turbulent_dissipation"))
        and _native_dispatch(obj, _STRATEGY_HOOKS, _SHEAR_DISPATCH)
        and vars(TurbulentShearCoagulationStrategy).get("kernel")
        is _cpu_kernel_citations._SHEAR_KERNEL
        and vars(_cpu_kernel_citations._SHEAR_KERNEL).get(
            "_coagulation_material_kernel"
        )
        is _cpu_kernel_citations._SHEAR_LAW
        and _native_rate_path(stage)
    )


def _indexed_strategy(obj, *, stage="step"):
    return (
        _native_brownian_strategy(obj, stage=stage)
        or _native_charged_strategy(obj, stage=stage)
        or _native_shear_strategy(obj, stage=stage)
    )


def _valid_reference_inputs(radius, mass, charge, temperature, pressure):
    """Bound integer operations on the original reference operands."""
    dtype = np.asarray(radius).dtype
    # Positive self pairs bound every cubed contact distance. Widen the
    # maximum before cubing, including when a wrapped cube would be zero.
    if (
        dtype.kind in "iu"
        and (2 * int(np.max(radius))) ** 3 > np.iinfo(dtype).max
    ):
        return False
    # Reference conversion promotes a scalar to a one-element array,
    # retaining its integer width for both reduced-mass operations.
    if type(mass) is int or isinstance(mass, np.integer):
        mass_dtype = np.asarray(mass).dtype
        if mass_dtype.kind not in "iu":
            return False
        value = int(mass)
        if max(2 * value, value**2) > np.iinfo(mass_dtype).max:
            return False
    return (
        _valid_contact(radius, charge, temperature)
        and _positive_real(mass)
        and _positive_real(pressure)
        and (type(mass) is not np.ndarray or mass.dtype.kind == "f")
    )


def run_charged_system(func, radius, mass, charge, temperature, pressure, mode):
    """Keep all provisional tiles local to this system-state query."""
    args = (radius, mass, charge, temperature, pressure, mode)
    parent = _collection._current()
    if parent is None:
        return call_unobserved(func, *args)
    with _collection.suppress():
        if (
            type(mode) is not str
            or (mode == "reference" and _FULL_REFERENCE <= parent.uses)
            or not all(native_real(x) for x in args[:-1])
        ):
            return call_unobserved(func, *args)
        result, uses = _observe_return("material", func, *args)
    if (
        uses
        and not uses <= parent.uses
        and result.size
        # Optimized preparation already checked the widened float64 inputs.
        # A fallback instead forms sums and products in the supplied dtype.
        and (
            dimensionless._MODEL + ".optimized" in uses
            or _valid_reference_inputs(
                radius, mass, charge, temperature, pressure
            )
        )
    ):
        _publish_transport(uses, result)
    return result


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
        if type(mode) is not str or mode not in _PAIR:
            return func(process, aerosol)
        is_charged = _native_process(process, _native_charged_strategy)
        is_shear = _native_process(process, _native_shear_strategy)
        if is_charged:
            expected = _FULL_RATE if mode == "reference" else None
        elif is_shear:
            expected = _SHEAR_USES[mode]
        else:
            expected = _RATE_USES[mode]
        qualified = (
            (expected is None or not expected <= parent.uses)
            and type(aerosol) is Aerosol
            and type(aerosol.particles) is ParticleData
            and (is_charged or is_shear or native_brownian_transport(process))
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
                or not _native_process(worker, _indexed_strategy)
                or not _bound_to(
                    method, worker, _NATIVE_COAGULATION_RATE_HOOKS["_rate_box"]
                )
            ):
                return method(state)
            result, uses = _observe_return("box", method, state)
            if uses:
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


def run_supplied_query(parent, *args, **options):
    """Supplied coefficients establish only the selected pair calculation."""
    func = brownian_kernel._NATIVE_PAIR
    with _collection.suppress():
        mode = options["algorithm_mode"]
        # Scalar floats cannot trigger the native shape fallback. For
        # arbitrary arrays keep watching until both returns are known.
        if (
            type(mode) is not str
            or (
                mode in _PAIR
                and _PAIR[mode] in parent.uses
                and (
                    _PAIR["reference"] in parent.uses
                    or all(type(value) is float for value in args)
                )
            )
            or not all(native_real(arg) for arg in args)
        ):
            return func(*args, **options)
        result, uses = _observe_return("supplied", func, *args, **options)
    radius, diffusion, length, speed, efficiency = args
    if (
        uses
        and all(
            _positive_real(x) for x in (radius, diffusion, speed, efficiency)
        )
        and np.size(length)
        and np.min(length) >= 0
        and np.isfinite(np.max(length))
    ):
        _publish_transport(uses, result, positive=True)
    return result


def _nested_shear_query(func, native, args):
    """Match each shear return to its immediate consumer."""
    if native is shear._NATIVE_EVALUATE:
        viscosity = args[2]
        result = call_unobserved(func, *args)
        if func is native and _matches("air", viscosity):
            _remember("shear_evaluation", viscosity, result)
        return result
    # A diagnostic query during a rate calculation has no shear
    # consumer. Keep its intermediates out of the caller's receipt.
    if _receipt.get() != ("shear_strategy",):
        return call_unobserved(func, *args)
    _child_return.set(())
    if func is not native:
        return call_unobserved(func, *args)
    result, uses = _observe_return("shear_pair", func, *args)
    if uses:
        _remember("shear_pair", result, target=_child_return, uses=uses)
    return result


def run_shear_query(func, native, radius, dissipation, *inputs):
    """Separate supplied viscosity from the validated air calculation."""
    args = (radius, dissipation, *inputs)
    if current_witness() is not None:
        return _nested_shear_query(func, native, args)
    if _collection._current() is None:
        return func(*args)
    with _collection.suppress():
        if not (
            func is native
            and type(radius) is np.ndarray
            and radius.ndim == 1
            and radius.dtype.kind == "f"
            and _positive_real(radius)
            and all(
                native_real(x) and type(x) is not np.ndarray for x in args[1:]
            )
            and all(_positive_real(x) for x in args[1:])
        ):
            return call_unobserved(func, *args)
        if func is shear._NATIVE_EVALUATE:
            result = func(*args)
            viscosity = inputs[0]
            # NumPy integers can wrap the denominator before division.
            if isinstance(viscosity, np.integer) and (
                120 * int(viscosity) > np.iinfo(viscosity.dtype).max
            ):
                return result
            uses = frozenset({_SHEAR})
        elif func is shear._NATIVE_SYSTEM_EVALUATE:
            result, uses = _observe_return("shear_pair", func, *args)
        else:
            return call_unobserved(func, *args)
    _publish_transport(uses, result, positive=True)
    return result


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
            and _indexed_strategy(strategy, stage=stage)
        )

    if (
        type(strategy) is CombineCoagulationStrategy
        and func is _cpu_kernel_citations._NATIVE_KERNEL.__wrapped__
        and _collection._current() is not None
    ):
        # A later sibling or final validation can reject an earlier child.
        args = (strategy, particle, temperature, pressure)
        with _collection.suppress():
            mode = options.get("algorithm_mode", "optimized")
            mask = options.get("exclude_self_pairs", False)
            children = _stored(strategy, "strategies")
            kind = _stored(strategy, "distribution_type")
            if not (
                type(kind) is str
                and kind == "discrete"
                and type(children) in (list, tuple)
                and (type(mask) is bool or type(mask) is np.bool_)
                and type(particle) is ParticleData
                and native_real(temperature)
                and native_real(pressure)
                and type(mode) is str
                and _native_dispatch(
                    strategy, _STRATEGY_HOOKS, _COMBINE_DISPATCH
                )
            ):
                return func(*args, **options)
            with _cpu_kernel_citations.KernelScope(
                children, nested=True
            ) as scope:
                result = func(*args, **options)
        if scope.witness is not None and scope.witness() is result:
            _publish_transport(scope.uses, result)
        return result

    stage = (
        "kernel"
        if (
            func is brownian._NATIVE_KERNEL.__wrapped__
            or func is charged._NATIVE_KERNEL.__wrapped__
            or func is _cpu_kernel_citations._SHEAR_KERNEL.__wrapped__
        )
        else "net"
    )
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
        mode = options.get("algorithm_mode", "optimized")
        if type(args[0]) is ChargedCoagulationStrategy and parent is not None:
            expected = _FULL_RATE if stage == "net" else _FULL_REFERENCE
            if (
                type(mode) is str
                and mode == "reference"
                and expected <= parent.uses
            ):
                return call_unobserved(func, *args, **options)
        # Admitted strategies supply matching one-dimensional material arrays.
        # Only skip a repeated system query for the common float64 vector
        # case. Other shapes or dtypes (including Boolean efficiency) can
        # select the reference backend after an optimized success.
        complete = (
            parent is not None
            and type(args[0]) is not ChargedCoagulationStrategy
            and type(args[0]) is not TurbulentShearCoagulationStrategy
            and type(mode) is str
            and mode in _PAIR
            and (
                stage != "system"
                or _PAIR["reference"] in parent.uses
                or (
                    type(args[0]) is np.ndarray
                    and type(args[1]) is np.ndarray
                    and args[0].dtype == args[1].dtype == np.float64
                    and args[0].ndim == 1
                    and args[0].shape == args[1].shape
                    and type(args[2]) is float
                    and type(args[3]) is float
                    and type(args[4]) is float
                )
            )
            and (_RATE_USES[mode] if stage == "net" else _KERNEL_USES[mode])
            <= parent.uses
        )
        if complete or not eligible():
            if nested:
                _child_return.set(())
            return call_unobserved(func, *args, **options)
        result, observed = _observe_return(stage, func, *args, **options)
    if nested:
        if observed is not None:
            _remember(stage, result, target=_child_return, uses=observed)
        else:
            _child_return.set(())
    elif stage == "system":
        if observed and _positive_real(args[4]):
            _publish_transport(observed, result, positive=True)
    else:
        _publish_transport(observed, result)
    return result


def _publish_transport(observed, result, *, positive=False):
    if not observed:
        return
    parent = _collection._current()
    if parent is None or observed <= parent.uses:
        return
    if type(result) is np.ndarray:
        if result.dtype.kind not in "fibu" or not result.size:
            return
    elif type(result) is not float and type(result) is not np.float64:
        return
    minimum = np.min(result)
    if (
        (not positive or minimum > 0)
        and np.isfinite(minimum)
        and np.isfinite(np.max(result))
    ):
        for scope in observed - parent.uses:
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
        elif type(value) is float or (
            native_real(value) and isinstance(value, np.floating)
        ):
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
    # Owners can request observation without opening a public collector.
    guard = seen.set(frozenset()) if seen.get() is None else None
    child = _child_return.set(())
    standalone = stage == "system" and current_witness() is None
    # Only an admitted shear query or child starts the air-to-kernel chain.
    if stage == "shear_pair":
        receipt = _receipt.set(("shear",))
    elif (
        stage in ("kernel", "material")
        and type(args[0]) is TurbulentShearCoagulationStrategy
    ):
        receipt = _receipt.set(("shear_strategy",))
    else:
        receipt = _receipt.set(("standalone",) if standalone else ())
    token = transport_witness.set(_TransportUse)
    try:
        result = func(*args, **kwargs)
        # An empty set certifies the native vacant matrix for downstream
        # rates. None means that the returned object was never witnessed.
        uses = _receipt.get()[-1] if _matches(stage, result) else None
        return result, uses
    finally:
        transport_witness.reset(token)
        _receipt.reset(receipt)
        _child_return.reset(child)
        if guard is not None:
            seen.reset(guard)


class _TransportUse:
    """Follow native returns through the selected kernel and net rate."""

    @staticmethod
    def discard():
        _receipt.set(("discarded",))

    @staticmethod
    def _tile(uses):
        pending = _receipt.get()
        if pending and pending[0] == "optimized":
            uses = uses | pending[1]
        _receipt.set(("optimized", uses))

    @staticmethod
    def charged_neutral():
        # The exact zero-product limit bypasses potential and enhancements.
        _TransportUse._tile(_NEUTRAL)

    @staticmethod
    def charged_cutoff(*, kinetic=False):
        # At the log threshold, exp(phi) can still round below 1e-80.
        uses = frozenset({_CONTACT, "coagulation.charged.cutoff"})
        _TransportUse._tile(uses | {_KINETIC} if kinetic else uses)

    @staticmethod
    def charged_terms(*, fit, correction):
        uses = _ENHANCED
        if fit:
            uses = uses | {dimensionless._FIT}
        if correction:
            uses = uses | {dimensionless._CORRECTION}
        _TransportUse._tile(uses)

    @staticmethod
    def charged_reference(selected, kn):
        # Replace the entire optimized attempt, even after successful tiles.
        # The reference conversion uses both factors even for H(0) = 0.
        uses = _REFERENCE
        if np.any(kn):
            uses = uses | {_DIFFUSIVE + ".numpy"}
        if np.any(selected):
            uses = uses | {dimensionless._CORRECTION}
        if not np.all(selected):
            uses = uses | {dimensionless._FIT}
        _receipt.set(("reference", uses))

    @staticmethod
    def charged_strategy_result(result):
        if all(
            ns.get(name) is law for ns, name, law in charged._REFERENCE_HOOKS
        ):
            _TransportUse.charged_result(result, "reference")
        else:
            _TransportUse.discard()

    @staticmethod
    def charged_result(result, mode):
        pending = _receipt.get()
        if pending and pending[0] == mode:
            _remember(
                "material",
                result,
                uses=pending[1] | {f"{dimensionless._MODEL}.{mode}"},
            )
        else:
            _receipt.set(())

    @staticmethod
    def implementation(diffusivity, result, mode):
        if _matches("diffusivity", diffusivity):
            uses = _receipt.get()[-1] | {_PAIR[mode]}
            _remember("pair", diffusivity, result, uses=uses)
        elif not _receipt.get():
            _remember("supplied", result, uses=frozenset({_PAIR[mode]}))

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
            valid_speed = _positive_real(speed)
            if _receipt.get() == ("standalone",) and not (
                valid_speed
                and _positive_real(radius)
                and _positive_real(diffusivity)
            ):
                _receipt.set(())
                return
            if not valid_speed:
                uses = uses - {_MEAN_SPEED}
            _remember("diffusivity", diffusivity, uses=uses)
        else:
            _receipt.set(())

    @staticmethod
    def pair(transport, pair, diffusivity, result):
        if (
            transport is brownian_kernel._NATIVE_TRANSPORT
            and pair is brownian_kernel._NATIVE_PAIR
            and _matches("pair", diffusivity, result)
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
    def viscosity(law, convert, dynamic, kinematic):
        # Native shear omits both air reference arguments.
        if (
            _receipt.get() == ("shear",)
            and law is kinematic_viscosity._NATIVE_LAW
            and convert is kinematic_viscosity._NATIVE_RATIO
            and _positive_real(dynamic)
            and _positive_real(kinematic)
        ):
            _remember("air", kinematic, uses=kinematic_viscosity._AIR_USES)

    @staticmethod
    def shear(air, kernel, kinematic, result):
        if (
            air is kinematic_viscosity._unobserved_air
            and kernel is shear._NATIVE_PAIR
            and _matches("shear_evaluation", kinematic, result)
            and type(result) is np.ndarray
            and result.dtype.kind == "f"
        ):
            _remember("shear_pair", result, uses=_SHEAR_KERNEL_USES)
        else:
            # A replacement may have reused and modified a nested return.
            _receipt.set(())

    @staticmethod
    def shear_material(system, result):
        if system is shear._NATIVE_SYSTEM and _matches(
            "shear_pair", result, target=_child_return
        ):
            _remember("material", result, uses=_child_return.get()[-1])
        else:
            _receipt.set(())

    @staticmethod
    def kernel(method, material, matrix):
        if (
            method is not brownian._NATIVE_LAW
            and method is not charged._NATIVE_LAW
            and method is not _cpu_kernel_citations._SHEAR_LAW
        ):
            _receipt.set(())
        elif material is None:
            _remember("kernel", matrix, uses=frozenset())
        elif _matches("material", material):
            # Test the actual float64 return. Zero kernels can still
            # supply the discrete rates without a shear contribution.
            if method is _cpu_kernel_citations._SHEAR_LAW and not np.any(
                matrix
            ):
                _remember("kernel", matrix, uses=frozenset())
            else:
                _remember("kernel", matrix)
        else:
            _receipt.set(())

    @staticmethod
    def selected_kernel(strategy, method, matrix):
        if (
            (
                type(strategy) is brownian.BrownianCoagulationStrategy
                and _bound_to(method, strategy, brownian._NATIVE_KERNEL)
            )
            or (
                type(strategy) is ChargedCoagulationStrategy
                and _bound_to(method, strategy, charged._NATIVE_KERNEL)
            )
            or (
                type(strategy) is TurbulentShearCoagulationStrategy
                and _bound_to(
                    method, strategy, _cpu_kernel_citations._SHEAR_KERNEL
                )
            )
        ) and _matches("kernel", matrix, target=_child_return):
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
    "_publish_batch",
)
_EXECUTE_DISPATCH = _hook_inventory(
    Coagulation, ("execute", "__getattribute__")
)
_STRATEGY_HOOKS = ("step", "kernel", "net_rate", "gain_rate", "loss_rate")
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
_BROWNIAN_DISPATCH = _hook_inventory(
    brownian.BrownianCoagulationStrategy, _STRATEGY_HOOKS
)
_CHARGED_HOOKS = (
    *_STRATEGY_HOOKS,
    "dimensionless_kernel",
    "diffusive_knudsen",
    "coulomb_potential_ratio",
    "friction_factor",
    "__getattribute__",
)
_CHARGED_DISPATCH = _hook_inventory(ChargedCoagulationStrategy, _CHARGED_HOOKS)
_MODEL_HOOKS = ("dimensionless", "kernel", "__getattribute__")
_MODEL_DISPATCH = _hook_inventory(
    charged.CoulombGopalakrishnan2012KernelStrategy, _MODEL_HOOKS
)
_SHEAR_DISPATCH = _hook_inventory(
    TurbulentShearCoagulationStrategy, _STRATEGY_HOOKS
)
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)


def _native_dispatch(component, hooks, inventory):
    return _fields(component).keys().isdisjoint(hooks) and all(
        namespace.get(name) is expected
        for namespace, name, expected in inventory
    )


_GAS_LOOKUP = _hook_inventory(GasChemistry, ("__getattribute__",))
_BINDING_HOOKS = (
    "__getattribute__",
    "validate",
    "requires_photolysis",
    "requires_pressure",
    "requires_falloff",
)
_BINDING_DISPATCH = _hook_inventory(BoundMechanism, _BINDING_HOOKS)


def _native_gas_rates(bound, *, closed, stiff):
    """Check only the rate evaluators consumed by this channel set."""
    if bound.requires_photolysis:
        from particula.dynamics.chemistry import gas_budget

        if (
            gas_budget._PhotolysisKinetics
            is not gas_binding._NATIVE_PHOTOLYSIS_TYPE
            or gas_process._PhotolysisKinetics
            is not gas_binding._NATIVE_PHOTOLYSIS_TYPE
            or gas_budget._PhotolysisKinetics.extent_rates
            is not gas_binding._NATIVE_PHOTOLYSIS
        ):
            return False
        return len(bound.mechanism.reactions) == 1 or (
            _unchanged_hooks(bound, gas_binding._NATIVE_NETWORK_HOOKS)
            and gas_binding._NetworkKinetics is gas_binding._NATIVE_NETWORK_TYPE
            and gas_binding._NetworkKinetics.extent_rates
            is gas_binding._NATIVE_NETWORK
            and gas_binding._thermal_rates is gas_binding._NATIVE_THERMAL
        )
    if not _unchanged_hooks(bound, gas_binding._NATIVE_MOLAR_HOOKS):
        return False
    molar = gas_binding.MolarKinetics
    if (
        molar is not gas_binding._NATIVE_MOLAR_TYPE
        or molar.extent_rates is not gas_binding._NATIVE_MOLAR
        or (closed and molar.rate is not gas_binding._NATIVE_TENDENCY)
        or (stiff and molar.jacobian is not gas_binding._NATIVE_JACOBIAN)
    ):
        return False
    if not bound.requires_pressure:
        return gas_binding._thermal_rates is gas_binding._NATIVE_THERMAL
    from particula.dynamics.chemistry.catalog import e3sm

    if e3sm._air_density is not e3sm._NATIVE_AIR:
        return False
    if bound.requires_falloff:
        return (
            e3sm.ho2no2_rate is e3sm._NATIVE_FALLOFF
            and e3sm.HO2NO2Rate is e3sm._NATIVE_RATE
            and e3sm.HO2NO2Rate.m3_per_mol_s is e3sm._NATIVE_CONVERSION
        )
    return e3sm.ho2_self_rates is e3sm._NATIVE_SELF


def _native_stages(stiff):
    """Qualify the selected gas solver's path to the derivative."""
    from particula.execution import ode

    if not stiff and ode._rk23_stages is not gas_process._NATIVE_STAGE:
        return False
    method = gas_process._NATIVE_ROS if stiff else gas_process._NATIVE_RK
    return all(
        vars(gas_process.AdaptiveSolver).get(name) is expected
        for hooks in (gas_process._NATIVE_BASE, method)
        for name, expected in hooks.items()
    )


def _native_gas_solver(process, bound):
    budget = _stored(process, "_budget")
    settings = _stored(process, "solver")
    if type(settings) is not gas_process.ChemistrySolver:
        return False
    stiff = settings.method == "ros3"
    if (
        gas_process._solver is not gas_process._NATIVE_SOLVER
        or gas_process._advance is not gas_process._NATIVE_ADVANCE
        or gas_process.ODEProblem is not gas_process._NATIVE_ODE
        or gas_process.AdaptiveSolver is not gas_process._NATIVE_ADAPTIVE
        or not _native_stages(stiff)
        or not _native_gas_rates(bound, closed=budget is None, stiff=stiff)
    ):
        return False
    if budget is None:
        return (
            _unchanged_hooks(process, gas_process._NATIVE_CLOSED_HOOKS)
            and gas_process._integrate_problem is gas_process._NATIVE_PROBLEM
        )
    from particula.dynamics.chemistry.gas_budget import (
        _NATIVE_BUDGET_HOOKS,
        _GasBudget,
    )

    return (
        type(budget) is _GasBudget
        and _unchanged_hooks(budget, _NATIVE_BUDGET_HOOKS)
        and gas_process._integrate_gas_extents is gas_process._NATIVE_EXTENTS
        and gas_process._extent_problem is gas_process._NATIVE_EXTENT_PROBLEM
        and all(
            vars(gas_process).get(name) is cls
            and all(vars(cls).get(key) is value for key, value in hooks.items())
            for name, (cls, hooks) in gas_process._NATIVE_BUDGET_SOLVERS.items()
        )
    )


def _native_gas_staging(process, aerosol):
    if (
        gas_process.BoxProcess.execute is gas_process._NATIVE_BOX_EXECUTE
        and _unchanged_hooks(process, gas_process._NATIVE_BOX_HOOKS)
    ):
        return True
    # Direct gas-only updates on statistical particles stage their own rows.
    # Simulation owners handle statistical coupling separately.
    from particula.particles.statistical_particle_data import (
        StatisticalParticleData,
    )

    return type(aerosol) is Aerosol and isinstance(
        _stored(aerosol, "_particles"), StatisticalParticleData
    )


def _gas_scope(process, aerosol=None):
    bound = _stored(process, "_bound")

    def qualified():
        return (
            type(bound) is BoundMechanism
            and _stored(process, "_bound") is bound
            and _native_gas_staging(process, aerosol)
            and _native_dispatch(process, ("__getattribute__",), _GAS_LOOKUP)
            and _unchanged_hooks(process, gas_process._NATIVE_GAS_HOOKS)
            and _native_dispatch(bound, _BINDING_HOOKS, _BINDING_DISPATCH)
            and _native_gas_solver(process, bound)
        )

    return GasScope(process, qualified) if qualified() else None


_COMBINE_STEP = CombineCoagulationStrategy.step
_CHARGED_DIMENSIONLESS = ChargedCoagulationStrategy.dimensionless_kernel

# Optional unconditional process rules are independent of result witnesses.
_PROCESS_RULES: dict[tuple[type, Callable], Callable] = {}


def _record_process_rule(process, rule, uses):
    """Stage an optional unconditional use after confirming native dispatch."""
    if rule is not None:
        observed = rule(process)
        if observed is not None:
            uses.add(observed)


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


def _heating_scope(process, execute, gaps):
    from particula.dynamics import optical_heating

    if type(process) is optical_heating.OpticalHeating:
        if execute is optical_heating._EXECUTE and optical_heating._native(
            process
        ):
            return _HeatingScope()
        gaps.add("Unqualified optical heating dispatch")
    return None


class _HeatingScope(_collection._Boundary):
    """Keep optical and thermal observations private until cycle acceptance."""

    gaps: frozenset[str] = frozenset()
    uses: frozenset[str] = frozenset()

    def __enter__(self):
        self._enter()

    def _commit(self, frame):
        self.uses = frame.uses


class _DensityScope:
    """Stage the set of rates consumed by successful positive writes."""

    def __enter__(self):
        self.token = density_uses.set(frozenset())

    def __exit__(self, exc_type, exc, tb):
        self.uses = density_uses.get() or frozenset()
        density_uses.reset(self.token)
        self.gaps = (
            set() if self.uses else {"No verified discrete density update"}
        )


def observe_density_rate(evaluate, strategy, *args, **kwargs):
    """Check the working strategy after box setup and control validation."""
    if evaluate is _native_step._NATIVE_NET_RATE and _native_shear_strategy(
        strategy
    ):
        # A vacant or zero kernel can still feed the discrete rates.
        result, uses = _observe_return(
            "net", evaluate, strategy, *args, **kwargs
        )
        if uses and _SHEAR in uses:
            uses = uses | {_SHEAR_UPDATE}
        return result, uses or frozenset()
    if evaluate is _native_step._NATIVE_NET_RATE and _indexed_strategy(
        strategy
    ):
        result, uses = _observe_return(
            "net", evaluate, strategy, *args, **kwargs
        )
        if uses:
            update = (
                "coagulation.charged.discrete"
                if type(strategy) is ChargedCoagulationStrategy
                else "coagulation.brownian.discrete"
            )
            uses = uses | {update}
        return result, uses
    return evaluate(strategy, *args, **kwargs), frozenset()


def run_step(func, args, kwargs):
    """Direct native execute or strategy step inside an explicit collector."""
    parent = _collection._current()
    if parent is None:
        return call_unobserved(func, *args, **kwargs)
    obj = args[0] if args else kwargs.get("self")
    with _collection.suppress():
        scope = None
        if type(obj) is GasChemistry:
            aerosol = args[1] if len(args) > 1 else kwargs.get("aerosol")
            scope = _gas_scope(obj, aerosol)
        elif type(obj) is Coagulation and _native_dispatch(
            obj, ("execute",), _EXECUTE_DISPATCH
        ):
            scope = _record_coagulation(
                obj, _stored(obj, "coagulation_strategy"), set(), parent.uses
            )
        elif _native_shear_strategy(obj):
            scope = _DensityScope()
        elif _native_charged_strategy(obj):
            scope = _charged_density_scope(
                kwargs.get("algorithm_mode", "optimized"), parent.uses
            )
        elif _native_brownian_strategy(obj):
            scope = _density_scope(
                kwargs.get("algorithm_mode", "optimized"), parent.uses
            )
        if scope is None:
            return call_unobserved(func, *args, **kwargs)
        with scope:
            result = func(*args, **kwargs)
    for use in scope.uses - parent.uses:
        _collection.mark(use)
    return result


def _charged_density_scope(mode, previous):
    if type(mode) is str and mode == "reference" and _FULL_STEP <= previous:
        return None
    return _DensityScope()


def _density_scope(mode, previous):
    # Admitted native discrete arrays have matching lengths. A successful
    # optimized step therefore selects the optimized kernel. Empty bins,
    # a fallback or a different loss reduction cannot satisfy this set.
    if (
        type(mode) is str
        and mode in _STEP_USES
        and _STEP_USES[mode] <= previous
    ):
        return None
    return _DensityScope()


def _record_coagulation(process, strategy, gaps, previous):
    if (
        type(strategy) is TurbulentShearCoagulationStrategy
        and _native_dispatch(process, _PROCESS_HOOKS, _PROCESS_DISPATCH)
        and _native_process(process, _native_shear_strategy)
    ):
        gaps.add(
            "Fixed-bin update and shear implementation lack verified sources"
        )
        mode = _stored(process, "algorithm_mode")
        if _SHEAR_UPDATE in previous and _SHEAR_USES[mode] <= previous:
            return None
        return _DensityScope()
    if (
        type(strategy) is ChargedCoagulationStrategy
        and _native_dispatch(process, _PROCESS_HOOKS, _PROCESS_DISPATCH)
        and _native_process(process, _native_charged_strategy)
    ):
        gaps.add(
            "Fixed-bin update and charged implementation lack verified sources"
        )
        return _charged_density_scope(
            _stored(process, "algorithm_mode"), previous
        )
    if (
        type(strategy) is brownian.BrownianCoagulationStrategy
        and _native_dispatch(process, _PROCESS_HOOKS, _PROCESS_DISPATCH)
        and native_brownian_transport(process)
    ):
        gaps.add(
            "Fixed-bin update and process implementation lack verified sources"
        )
        return _density_scope(_stored(process, "algorithm_mode"), previous)
    return _record_composite(process, strategy, gaps)


def _record_composite(process, strategy, gaps):
    """Admit a native sum or retain the uncovered strategy paths."""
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
        if (
            _native_step._call_strategy_kernel
            is not _native_step._NATIVE_CALL_KERNEL
        ):
            gaps.add("Custom kernel dispatch in density update")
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


_CONDENSATION_EXECUTE = MassCondensation.execute


class _CondensationScope(_collection._Boundary):
    """Keep process marks private until the owner accepts the entire cycle."""

    gaps: frozenset[str] = frozenset()
    uses: frozenset[str] = frozenset()

    def __init__(self, process):
        super().__init__()
        self.process = process

    def __enter__(self):
        self._enter()

    def _commit(self, frame):
        self.uses = frame.uses
        if not self.uses and not growth.qualified(self.process):
            self.gaps = frozenset(
                {"Unqualified condensation strategy or provider"}
            )


class AcceptedEvidence:
    """Retain only distinct observations and gaps across successful cycles."""

    def __init__(self, resumed=False):
        self.execution = str(uuid4())
        self.resumed = resumed
        self.uses = set()
        self.gaps = set()
        self._report = None

    @staticmethod
    def record_process(process, bound_execute, uses, gaps, previous=None):
        """Stage process-level evidence conditional on accepting the cycle."""
        execute = (
            bound_execute.__func__
            if type(bound_execute) is MethodType
            and bound_execute.__self__ is process
            else None
        )
        rule = _PROCESS_RULES.get((type(process), execute))
        if (
            "execute" in _fields(process)
            or (
                type(process) is GasChemistry
                and execute is not gas_process._NATIVE_EXECUTE
            )
            or (
                type(process) is Coagulation
                and (
                    execute is not _NATIVE_EXECUTE
                    or not _native_dispatch(
                        process, ("execute",), _EXECUTE_DISPATCH
                    )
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
        if type(process) is GasChemistry:
            scope = _gas_scope(process)
            gaps.add(
                "Unqualified GasChemistry dispatch"
                if scope is None
                else "Gas source data, fits and solver coverage are incomplete"
            )
            return scope
        _record_process_rule(process, rule, uses)
        gaps.add(f"Incomplete method coverage for process: {_name(process)}")
        if (
            type(process) is MassCondensation
            and execute is _CONDENSATION_EXECUTE
        ):
            return _CondensationScope(process)
        if type(process) is Coagulation:
            return _record_coagulation(
                process, strategy, gaps, uses if previous is None else previous
            )
        return _heating_scope(process, execute, gaps)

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
