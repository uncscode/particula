"""Stage condensation evidence at fixed-step and direct query boundaries."""

from contextvars import ContextVar
from functools import wraps
from inspect import getattr_static, signature

import numpy as np

from particula._citation_guard import native_real, seen_marks
from particula.gas import latent_heat_strategies as latent
from particula.gas import vapor_pressure_strategies as vapor
from particula.gas._citations import _finite, gas_query
from particula.gas.properties.vapor_pressure_module import _buck_uses
from particula.particles import activity_strategies as activity
from particula.particles import surface_strategies as surface

# Keep provisional uses immutable across copied contexts. The public collector
# stays masked during pressure validation, staging and statistical rebinding.
_uses: ContextVar[frozenset[str] | None] = ContextVar(
    "condensation_uses", default=None
)
observing = _uses.get


def _enhanced(factor, active):
    if factor is None:
        return False
    return np.any((np.asarray(factor, dtype=np.float64) > 1) & active)


def _heat_corrections(excess, vapor, heat, heat_flow):
    affected = excess != 0
    if heat is not None:
        # The solver normalizes supplied factors before testing cancellation.
        vapor = np.asarray(vapor, dtype=np.float64)
        heat = np.asarray(heat, dtype=np.float64)
        if np.any((vapor != heat) & affected):
            yield "condensation.heat_transition"
    if _enhanced(heat_flow, affected):
        yield "condensation.ventilation.heat"


def record_heat_corrections(excess, vapor, heat, heat_flow=None):
    """Use the actual transition ratio after empty slots have been masked."""
    previous = observing()
    if previous is not None:
        _uses.set(
            previous.union(_heat_corrections(excess, vapor, heat, heat_flow))
        )


def _direct_flow_uses(args, heated, thermal_excess):
    """Match airflow and thermal resistance on the same broadcast lane."""
    if _enhanced(args.get("vapor_ventilation_factor"), True):
        yield "condensation.ventilation.vapor"
    flow = args.get("heat_ventilation_factor")
    heat = args.get("heat_transition_factor")
    if thermal_excess is not None and (
        heat is not None or _enhanced(flow, heated)
    ):
        excess = thermal_excess(
            np.asarray(args["diffusion_coefficient"]),
            np.asarray(args["latent_heat"]),
            np.asarray(args["vapor_pressure_surface"]),
            np.asarray(args["thermal_conductivity"]),
            np.asarray(args["temperature"]),
            np.asarray(args["molar_mass"]),
        )
        yield from _heat_corrections(
            excess, args.get("vapor_transition_factor"), heat, flow
        )


def transfer_query(scope, thermal_excess=None):
    """Observe the supplied-input equations without inferring their inputs."""

    def select(args, result):
        if not all(_finite(x) for x in args.values() if x is not None):
            return
        if any(
            np.any(np.asarray(args[k]) < 0)
            for k in (
                "first_order_mass_transport",
                "diffusion_coefficient",
                "vapor_transition",
            )
            if k in args
        ):
            return
        if scope:
            yield scope
        if "latent_heat" in args:
            heated = np.asarray(args["latent_heat"]) > 0
            if np.any(heated):
                yield "condensation.latent_heat"
            yield from _direct_flow_uses(args, heated, thermal_excess)

    return gas_query(select=select)


_IDEAL = {
    activity.ActivityIdealMolar: "activity.ideal.molar",
    activity.ActivityIdealMass: "activity.ideal.mass",
    activity.ActivityIdealVolume: "activity.ideal.volume",
}
_TENSION = {
    surface.SurfaceStrategyMass: "condensation.tension.mass",
    surface.SurfaceStrategyMolar: "condensation.tension.molar",
    surface.SurfaceStrategyVolume: "condensation.tension.volume",
}
_VAPOR_HELPERS = {
    vapor.WaterBuckStrategy: vapor.get_buck_vapor_pressure,
    vapor.AntoineVaporPressureStrategy: vapor.get_antoine_vapor_pressure,
    vapor.ClausiusClapeyronStrategy: (
        vapor.get_clausius_clapeyron_vapor_pressure
    ),
}


def _bindings(classes, *names):
    return {
        cls: {name: getattr_static(cls, name) for name in names}
        for cls in classes
    }


_ACTIVITY_METHODS = _bindings(
    (*_IDEAL, activity.ActivityKappaParameter, activity.ActivityBAT),
    "activity",
    "partial_pressure",
    "neutral_activities",
)
_ACTIVITY_METHODS[activity.ActivityBAT]["_activity_pair"] = (
    activity.ActivityBAT._activity_pair
)
_SURFACE_METHODS = _bindings(
    _TENSION,
    "kelvin_term",
    "kelvin_radius",
    "effective_surface_tension",
    "_phase_weighted_tension",
    "get_density",
    "update_surface_tension",
)
_PRESSURE_METHODS = _bindings(
    (
        *_VAPOR_HELPERS,
        vapor.ConstantVaporPressureStrategy,
        vapor.TableVaporPressureStrategy,
        vapor.ArblasterLiquidVaporPressureStrategy,
        vapor.LiquidClausiusHybridStrategy,
    ),
    "pure_vapor_pressure",
    "partial_pressure",
)
_HEAT_METHODS = _bindings(
    (
        latent.ConstantLatentHeat,
        latent.LinearLatentHeat,
        latent.PowerLawLatentHeat,
    ),
    "latent_heat",
)


def _native(obj, bindings):
    """Check dispatch without reading properties on unknown providers."""
    for cls, methods in bindings.items():
        if type(obj) is cls:
            return vars(obj).keys().isdisjoint(methods) and all(
                getattr_static(cls, name, None) is method
                for name, method in methods.items()
            )
    return False


def qualified(owner):
    """Check native dispatch before allowing evidence from a growth call."""
    from particula.dynamics.condensation import condensation_strategies as cs
    from particula.dynamics.particle_process import (
        _CONDENSATION_METHODS,
        MassCondensation,
    )

    strategy = owner
    if type(owner) is MassCondensation:
        from particula.dynamics.condensation import _native_step
        from particula.dynamics.condensation import _optimized_cpu as fast
        from particula.dynamics.condensation import (
            statistical_condensation as stat,
        )

        if not (
            _native(owner, _CONDENSATION_METHODS)
            and intact(vars(fast), fast._RATE_BINDINGS)
            and _native_step.debit_gas is fast.debit_gas
            and _native_step.gas_limit is fast.gas_limit
            and intact(vars(stat), stat._ENTRY_POINTS)
        ):
            return False
        strategy = vars(owner).get("condensation_strategy")
    if not _native(strategy, cs._GROWTH_METHODS) or not intact(
        vars(cs), cs._RATE_BINDINGS
    ):
        return False
    raw = vars(strategy)
    heat = raw.get("_latent_heat_strategy")
    pressures = raw.get("vapor_pressure_strategy")
    if type(pressures) not in (tuple, list):
        pressures = (pressures,)
    return (
        _native(raw.get("activity_strategy"), _ACTIVITY_METHODS)
        and _native(raw.get("surface_strategy"), _SURFACE_METHODS)
        and (heat is None or _native(heat, _HEAT_METHODS))
        and all(_native(law, _PRESSURE_METHODS) for law in pressures)
    )


def _activity_uses(law, masses, active, targets):
    active = active & np.any(masses > 0, axis=1)
    if not np.any(active):
        return
    if type(law) in _IDEAL:
        yield _IDEAL[type(law)]
    elif type(law) is activity.ActivityBAT:
        yield "activity.bat.excess"
        yield "activity.bat.coefficients"
    else:
        wi = law.water_index
        if (
            not native_real(wi)
            or np.ndim(wi)
            or np.asarray(wi).dtype.kind not in "iu"
        ):
            return
        wi = int(wi) % masses.shape[1]
        solutes = targets[targets != wi]
        if solutes.size and np.any(masses[np.ix_(active, solutes)] > 0):
            yield "activity.kappa.solute"
        if np.any(targets == wi):
            water = masses[active, wi]
            if np.any(water == 0):
                yield "activity.kappa.dry"
            if np.any(water > 0):
                yield "activity.kappa"


def _vapor_uses(laws, sources, temperature, pressures):
    for source, pressure in zip(sources, pressures, strict=True):
        law = laws[source] if type(laws) in (list, tuple) else laws
        helper = _VAPOR_HELPERS.get(type(law))
        if helper is None:
            yield from vapor._pressure_uses(
                {"self": law, "temperature": temperature}, pressure
            )
        elif vars(vapor).get(helper.__name__) is helper and pressure > 0:
            if type(law) is vapor.WaterBuckStrategy:
                yield from _buck_uses(
                    {
                        "phase": vars(law).get("_phase"),
                        "temperature": temperature,
                    },
                    pressure,
                )
            elif type(law) is vapor.AntoineVaporPressureStrategy:
                yield "gas.vapor_pressure.antoine"
            else:
                yield "gas.vapor_pressure.clausius_clapeyron"


def record_pressures(strategy, sources, temperature, pressures):
    """Filter full gas evaluations by the lanes used in equilibrium."""
    previous = observing()
    if previous is not None and sources.size and native_real(temperature):
        _uses.set(
            previous.union(
                _vapor_uses(
                    strategy.vapor_pressure_strategy,
                    sources,
                    temperature,
                    pressures,
                )
            )
        )


def _surface_uses(sigma, plan):
    yield "condensation.kelvin"
    phase = sigma.phase_index if plan is None else plan.surface_phase_index
    if phase is not None and np.ndim(sigma.surface_tension) > 0:
        yield _TENSION[type(sigma)]
    if (
        sigma.surface_tension_table is not None
        and sigma.temperature_table is not None
    ):
        yield "condensation.tension.table"


def _heat_uses(strategy, temperature, heat):
    if heat is None:
        return
    if np.any(heat > 0):
        yield "condensation.latent_heat"
        yield "gas.thermal_conductivity"
    law = vars(strategy).get("_latent_heat_strategy")
    yield from latent._heat_uses(
        {"self": law, "temperature": temperature}, heat
    )


def record_rates(
    strategy,
    sources,
    targets,
    masses,
    population,
    temperature,
    heat,
    *,
    viscosity=None,
    vapor_flow=None,
    plan=None,
):
    """Observe only participating lanes and occupied slots of one rate call."""
    previous = observing()
    if previous is None or not sources.size:
        return
    active = population > 0
    if not np.any(active):
        return
    selected = {
        "condensation.flux",
        "condensation.transport",
        "condensation.transition",
        "particle.transport.knudsen",
    }
    if viscosity is None:
        selected.update(
            ("condensation.vapor_path", "particle.transport.mean_thermal_speed")
        )
    else:
        selected.add("gas.mean_free_path")
    selected.update(
        _activity_uses(strategy.activity_strategy, masses, active, targets)
    )
    selected.update(_surface_uses(strategy.surface_strategy, plan))
    selected.update(_heat_uses(strategy, temperature, heat))
    if _enhanced(vapor_flow, active):
        selected.add("condensation.ventilation.vapor")
    _uses.set(previous | selected)


def record_pdf_pivots():
    """Stage evidence only when an interior gap follows moving endpoints."""
    previous = observing()
    if previous is not None:
        _uses.set(previous.union(("condensation.pdf_pivots",)))


def record_fast(plan, masses, population):
    """Read the selected box plan while the input composition is still live."""
    if observing() is None:
        return
    for box, bp in enumerate(plan.boxes):
        if not np.any(population[box] > 0):
            continue
        record_pressures(plan.strategy, bp.sources, bp.temperature, bp.pure_vp)
        record_rates(
            plan.strategy,
            bp.sources,
            bp.targets,
            masses[box],
            population[box],
            bp.temperature,
            bp.latent_heat,
            plan=plan,
        )


def intact(namespace, originals):
    """Avoid crediting a native equation when its helper was substituted."""
    return all(namespace.get(name) is obj for name, obj in originals.items())


def _advancing(duration):
    return native_real(duration) and np.ndim(duration) == 0 and duration > 0


def observe(func):
    """Publish only after the outer rate, update or reconstruction succeeds."""
    params = signature(func)
    step = func.__name__ in ("step", "execute")

    @wraps(func)
    def wrapped(*args, **kwargs):
        if seen_marks() is None:
            return func(*args, **kwargs)
        from particula.citations._collection import _current, mark, suppress

        if _current() is None:
            return func(*args, **kwargs)
        from particula.dynamics.condensation import (
            condensation_strategies as cs,
        )
        from particula.dynamics.particle_process import MassCondensation
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        with suppress():
            supplied = params.bind(*args, **kwargs).arguments
            owner = supplied["self"]
            process = type(owner) is MassCondensation
            strategy = (
                vars(owner).get("condensation_strategy") if process else owner
            )
            if not qualified(owner):
                return func(*args, **kwargs)
            if step and not _advancing(supplied["time_step"]):
                return func(*args, **kwargs)
            token = _uses.set(frozenset())
            try:
                result = func(*args, **kwargs)
                selected = observing()
            finally:
                _uses.reset(token)
        if (
            not selected
            or "condensation.flux" not in selected
            or (not step and not _finite(result))
        ):
            return result
        if step:
            mark("condensation.inventory")
            mark(
                "condensation.staggered"
                if type(strategy) is cs.CondensationIsothermalStaggered
                else "condensation.euler"
            )
        if (
            process
            and type(supplied["aerosol"].particles) is StatisticalParticleData
        ):
            mark("condensation.statistical")
        for scope in selected:
            mark(scope)
        return result

    return wrapped
