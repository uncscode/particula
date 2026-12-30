"""Walk declared native configuration edges without evaluating physics."""

from inspect import getattr_static
from types import FunctionType

import numpy as np

from particula import __version__
from particula.citations import Report
from particula.citations._catalog import load_catalog
from particula.citations._preview import configuration
from particula.citations._records import Record
from particula.dynamics import (
    ChargedCoagulationStrategy,
    Coagulation,
    CoagulationStrategyABC,
    CombineCoagulationStrategy,
    Dilution,
    MassCondensation,
    Nucleation,
    TurbulentShearCoagulationStrategy,
    WallLoss,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    brownian_coagulation_strategy as brownian,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    charged_coagulation_strategy as charged,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    coagulation_strategy_abc as coagulation,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    combine_coagulation_strategy as composite,
)
from particula.dynamics.condensation import condensation_strategies as cs
from particula.dynamics.nucleation.nucleation_configuration import (
    NucleationSourceConfig,
)
from particula.execution._cpu_citations import (
    _COMBINE_DISPATCH,
    _MISSING,
    _PROCESS_DISPATCH,
    _PROCESS_HOOKS,
    _SHEAR,
    _STRATEGY_HOOKS,
    _fields,
    _native_charged_strategy,
    _native_dispatch,
    _native_shear_strategy,
    _stored,
    native_brownian_transport,
)
from particula.execution.cpu_configuration import _CONFIGURATION_TYPES
from particula.gas import vapor_pressure_strategies as vp

# These edges describe configuration storage, never bibliographic rules.
_THERMODYNAMICS = (
    "activity_strategy",
    "surface_strategy",
    "vapor_pressure_strategy",
)
_CHILDREN = {
    Coagulation: ("coagulation_strategy",),
    CombineCoagulationStrategy: ("strategies",),
    ChargedCoagulationStrategy: ("kernel_strategy",),
    Dilution: ("dilution_strategy",),
    MassCondensation: ("condensation_strategy",),
    Nucleation: ("source_config",),
    NucleationSourceConfig: ("strategy",),
    WallLoss: ("wall_loss_strategy",),
    cs.CondensationIsothermal: _THERMODYNAMICS,
    cs.CondensationIsothermalStaggered: _THERMODYNAMICS,
    cs.CondensationLatentHeat: (*_THERMODYNAMICS, "_latent_heat_strategy"),
    vp.LiquidClausiusHybridStrategy: ("liquid_strategy", "clausius_strategy"),
}

# Future enrollments map exact component types and named variants/dependencies
# to existing catalog scope IDs.
_DISCRETE_TRANSPORT = {
    "dynamic viscosity": "gas.viscosity.sutherland",
    "air Sutherland constant": "gas.viscosity.air_constant",
    "reference viscosity": "gas.viscosity.reference_viscosity",
    "reference temperature": "gas.viscosity.reference_temperature",
    "molecular mean free path": "gas.mean_free_path",
    "dry air molar mass": "gas.mean_free_path.air_molar_mass",
    "particle Knudsen number": "particle.transport.knudsen",
    "Cunningham slip correction": "particle.transport.slip",
}
_DISCRETE_RATES = {
    "discrete gain": "coagulation.discrete.gain",
    "discrete loss": "coagulation.discrete.loss",
}
_BROWNIAN_DEPENDENCIES = {
    "discrete Brownian update": "coagulation.brownian.discrete",
    "Brownian pair kernel": "coagulation.brownian.kernel",
    "Brownian collection length": "coagulation.brownian.collection",
    **_DISCRETE_TRANSPORT,
    "mechanical mobility": "particle.transport.mobility",
    "mean thermal speed": "particle.transport.mean_thermal_speed",
    **_DISCRETE_RATES,
}
_CHARGED_DEPENDENCIES = {
    **_DISCRETE_TRANSPORT,
    "particle friction": "particle.transport.friction",
    "contact potential": "particle.coulomb.potential",
    "kinetic enhancement": "particle.coulomb.kinetic",
    "continuum enhancement": "particle.coulomb.continuum",
    "diffusive Knudsen number": "particle.coulomb.diffusive_knudsen",
    "hard-sphere fit": "coagulation.charged.hard_sphere",
    "attractive correction": "coagulation.charged.attraction",
    "dimensional conversion": "coagulation.charged.dimensional",
    **_DISCRETE_RATES,
}
_SCOPES: dict[tuple[type, str], str] = {
    (brownian.BrownianCoagulationStrategy, name): scope
    for name, scope in _BROWNIAN_DEPENDENCIES.items()
}
_SCOPES.update(
    {
        (ChargedCoagulationStrategy, name): scope
        for name, scope in {
            **_CHARGED_DEPENDENCIES,
            "CoulombGopalakrishnan2012KernelStrategy": (
                "coagulation.charged.gopalakrishnan"
            ),
            "discrete charged update": "coagulation.charged.discrete",
            "repulsive cutoff": "coagulation.charged.cutoff",
            "optimized tile": "coagulation.charged.gopalakrishnan.optimized",
            "reference matrix": "coagulation.charged.gopalakrishnan.reference",
        }.items()
    }
)
_SCOPES[TurbulentShearCoagulationStrategy, "turbulent shear kernel"] = _SHEAR
# (dependency name, basis) for candidates declared by later module enrollments.
_DEPENDENCIES: dict[type, tuple[tuple[str, str], ...]] = {
    TurbulentShearCoagulationStrategy: (
        ("turbulent shear kernel", "conditional"),
    )
}


def _candidate(rows, path, cls, key="", basis="configured"):
    scope = _SCOPES.get((cls, key))
    rows.append(
        dict(
            path=path,
            component=key or cls.__name__,
            basis=basis,
            **({"scope": scope} if scope else {"gap": "unindexed"}),
        )
    )


def _opaque(rows, path, component, basis):
    rows.append(dict(path=path, component=component, basis=basis, gap="opaque"))


def _children(rows, obj, cls, path, basis, ancestors, mode, native_process):
    for field in _CHILDREN.get(cls, ()):
        child = _stored(obj, field)
        location = f"{path}.{field}"
        if child is _MISSING:
            _opaque(rows, location, field, basis)
        elif type(child) is list or type(child) is tuple:
            for i, item in enumerate(child):
                _visit(rows, item, f"{location}[{i}]", basis, ancestors, mode)
        elif child is not None:
            _visit(
                rows,
                child,
                location,
                basis,
                ancestors,
                mode,
                native_process=native_process and cls is Coagulation,
            )


def _plain_storage(obj):
    fields = _fields(obj)
    return (
        type(fields) is dict
        and all(type(key) is str for key in fields)
        and getattr_static(type(obj), "__getattribute__")
        is object.__getattribute__
    )


def _opaque_dispatch(obj: object) -> bool:
    """Detect opaque hooks without binding their descriptors."""
    hooks = (
        "execute",
        "step",
        "kernel",
        "dimensionless",
        "dimensionless_kernel",
        "diffusive_knudsen",
        "coulomb_potential_ratio",
        "friction_factor",
        "gain_rate",
        "loss_rate",
        "net_rate",
    )
    if not _plain_storage(obj):
        return True
    fields = _fields(obj)
    for name in hooks:
        hook = getattr_static(type(obj), name, _MISSING)
        if name in fields or (
            hook is not _MISSING and type(hook) is not FunctionType
        ):
            return True
    cls = type(obj)
    if cls is Coagulation:
        return not _native_dispatch(obj, _PROCESS_HOOKS, _PROCESS_DISPATCH)
    if cls is CombineCoagulationStrategy:
        kernel = getattr_static(cls, "kernel", _MISSING)
        return not (
            kernel is composite._NATIVE_COMBINE_KERNEL
            and vars(kernel).get("_coagulation_material_kernel")
            is composite._NATIVE_COMBINE_LAW
            and _native_dispatch(obj, _STRATEGY_HOOKS, _COMBINE_DISPATCH)
        )
    if cls is ChargedCoagulationStrategy:
        return not _native_charged_hooks(cls)
    if any(cls is model for model in charged._CHARGED_MODEL_IDS):
        return getattr_static(cls, "kernel", _MISSING) is not getattr_static(
            charged.ChargedKernelStrategyABC, "kernel", _MISSING
        )
    return False


def _inherits_native_step(cls: type) -> bool:
    # An inherited descriptor can bind differently for these two classes.
    return (
        getattr_static(cls, "step", _MISSING) is coagulation._NATIVE_STEP
        and getattr_static(CoagulationStrategyABC, "step", _MISSING)
        is coagulation._NATIVE_STEP
    )


def _native_charged_hooks(cls):
    # Mirror native charged dispatch by comparing raw functions. Binding a
    # descriptor just to identify it would execute arbitrary user code.
    inherited = (
        "diffusive_knudsen",
        "coulomb_potential_ratio",
        "friction_factor",
    )
    return (
        _inherits_native_step(cls)
        and all(
            getattr_static(cls, name, _MISSING)
            is getattr_static(CoagulationStrategyABC, name, _MISSING)
            for name in inherited
        )
        and getattr_static(cls, "kernel", _MISSING) is charged._NATIVE_KERNEL
        and getattr_static(cls, "dimensionless_kernel", _MISSING)
        is charged._NATIVE_DIMENSIONLESS_KERNEL
    )


def _has_charged_candidate(obj: object, mode: object) -> bool:
    if type(mode) is not str or mode != "optimized":
        return False
    kernel = _stored(obj, "kernel_strategy")
    return any(
        type(kernel) is cls for cls in charged._CHARGED_MODEL_IDS
    ) and not _opaque_dispatch(kernel)


def _brownian_transport_candidate(rows, process, path):
    """Dry candidate for a single native discrete Brownian process."""
    cls = brownian.BrownianCoagulationStrategy
    obj = _stored(process, "coagulation_strategy")
    if (
        type(obj) is cls
        and not _opaque_dispatch(obj)
        and native_brownian_transport(process)
    ):
        for component in _BROWNIAN_DEPENDENCIES:
            _candidate(
                rows,
                f"{path}.coagulation_strategy.{component}",
                cls,
                component,
                "conditional",
            )


def _resolved_pair_candidate(rows, process, path):
    """Only the top-level resolved step selects a direct pair evaluator."""
    obj = _stored(process, "coagulation_strategy")
    if (
        type(obj) is not ChargedCoagulationStrategy
        or not _plain_storage(obj)
        or "step" in _fields(obj)
        or not _inherits_native_step(type(obj))
    ):
        return
    distribution = _stored(obj, "distribution_type")
    if type(distribution) is not str or distribution != "particle_resolved":
        return
    path += ".coagulation_strategy"
    direct = _stored(obj, "use_direct_kernel")
    if type(direct) is not bool and type(direct) is not np.bool_:
        _opaque(
            rows, f"{path}.use_direct_kernel", "use_direct_kernel", "configured"
        )
        return
    _candidate(
        rows,
        f"{path}.use_direct_kernel",
        type(obj),
        f"use_direct_kernel={bool(direct)}",
    )
    if direct:
        kernel = _stored(obj, "kernel_strategy")
        if not any(type(kernel) is cls for cls in charged._CHARGED_MODEL_IDS):
            _opaque(
                rows,
                f"{path}.pair_evaluator",
                "direct pair evaluator selection",
                "conditional",
            )
            return
        evaluator = "direct pair evaluator"
    else:
        evaluator = "binned pair evaluator"
    _candidate(
        rows, f"{path}.pair_evaluator", type(obj), evaluator, "conditional"
    )


def _charged_candidates(rows, obj, path, basis, mode, standalone):
    """Name the configured model once and leave result choices conditional."""
    cls = ChargedCoagulationStrategy
    keys = (*_CHARGED_DEPENDENCIES, "reference matrix")
    if mode == "optimized":
        keys += ("optimized tile", "repulsive cutoff")
    if standalone:
        keys += ("discrete charged update",)
    model = _stored(obj, "kernel_strategy")
    if _opaque_dispatch(model):
        _opaque(rows, f"{path}.kernel_strategy", type(model).__name__, basis)
        return
    _candidate(
        rows, f"{path}.kernel_strategy", cls, type(model).__name__, basis
    )
    for key in keys:
        _candidate(rows, f"{path}.{key}", cls, key, "conditional")


def _visit(rows, obj, path, basis, ancestors, mode, *, native_process=False):
    # An unrecognized metaclass may implement hashing, comparisons and even
    # name lookup. Compare identities before inspecting any component storage.
    cls = next(
        (known for known in _CONFIGURATION_TYPES if type(obj) is known), None
    )
    if (
        cls is None
        or id(obj) in ancestors
        or _opaque_dispatch(obj)
        or (
            cls in charged._NATIVE_MODEL_DIMENSIONLESS
            and getattr_static(cls, "dimensionless", _MISSING)
            is not charged._NATIVE_MODEL_DIMENSIONLESS[cls]
        )
    ):
        name = type.__dict__["__name__"].__get__(type(obj))
        _opaque(rows, path, name, basis)
        return
    _candidate(rows, path, cls, basis=basis)
    if cls is Coagulation or cls is MassCondensation:
        mode = _stored(obj, "algorithm_mode")
        _selector(rows, path, cls, "algorithm_mode", mode, basis)
    if issubclass(cls, CoagulationStrategyABC):
        distribution = _stored(obj, "distribution_type")
        _selector(rows, path, cls, "distribution_type", distribution, basis)
    dependencies = _DEPENDENCIES.get(cls, ())
    if cls is TurbulentShearCoagulationStrategy and not _native_shear_strategy(
        obj
    ):
        dependencies = ()
    if (
        _native_charged_strategy(obj)
        and type(mode) is str
        and mode in ("optimized", "reference")
    ):
        _charged_candidates(rows, obj, path, basis, mode, native_process)
        return
    elif cls is ChargedCoagulationStrategy and _has_charged_candidate(
        obj, mode
    ):
        dependencies += (
            ("optimized matrix", "conditional"),
            ("reference fallback", "conditional"),
        )
    for key, dependency_basis in dependencies:
        _candidate(
            rows,
            f"{path}.{key}",
            cls,
            key,
            "conditional" if basis == "conditional" else dependency_basis,
        )
    _children(
        rows, obj, cls, path, basis, ancestors | {id(obj)}, mode, native_process
    )
    if cls is Coagulation and native_process:
        _brownian_transport_candidate(rows, obj, path)
        _resolved_pair_candidate(rows, obj, path)


def _selector(rows, path, cls, field, value, basis):
    if type(value) is str:
        _candidate(rows, f"{path}.{field}", cls, f"{field}={value}", basis)
    else:
        _opaque(rows, f"{path}.{field}", field, basis)


def configuration_report(processes: tuple, coupling: object | None) -> Report:
    """Describe the configured processes without accessing scientific state."""
    catalog = load_catalog()
    project = next(
        s["id"] for s in catalog.scopes.values() if s["kind"] == "project"
    )
    rows: list[Record] = [
        dict(
            path="simulation",
            component="CPUSimulation",
            basis="configured",
            scope=project,
        )
    ]
    for i, process in enumerate(processes):
        _visit(
            rows,
            process,
            f"processes[{i}]",
            "configured",
            set(),
            None,
            native_process=coupling is None,
        )
    if coupling is not None:
        _opaque(
            rows,
            "statistical_coupling",
            "StatisticalCoupling and cache reuse",
            "conditional",
        )
    return configuration(catalog, rows, __version__)
