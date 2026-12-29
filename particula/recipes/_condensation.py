"""Single-material, closed-box water transfer via native CPU condensation."""

import math

import numpy as np

from particula import Aerosol
from particula.dynamics import (
    CondensationFactory,
    MassCondensation,
    get_first_order_mass_transport_k,
)
from particula.dynamics.condensation.condensation_strategies import (
    MIN_PARTICLE_RADIUS_M,
    _vapor_path,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
    validate_condensation_state,
)
from particula.gas import (
    WaterBuckStrategy,
    get_partial_pressure,
)
from particula.particles import (
    ActivityIdealMass,
    SurfaceStrategyVolume,
    get_vapor_transition_correction,
)
from particula.recipes._validation import _integer, _keys, _number
from particula.recipes.aerosol import _check_names


def validate_parameters(params, schema):
    """Check the parameter set before loading data or building physics."""
    _keys(params, "processes[0].parameters", schema["required"])
    for key, spec in schema["properties"].items():
        value = params[key]
        if spec.get("type") == "number":
            number = _number(value, key)
            if not spec["minimum"] <= number <= spec["maximum"]:
                raise ValueError(f"parameters.{key} out of range")
            params[key] = number
        elif key == "particle_material_index":
            params[key] = _integer(value, key, 0, minimum=0)
        elif "const" in spec and (
            value != spec["const"] or type(value) is not type(spec["const"])
        ):
            raise ValueError(f"invalid parameters.{key}")
    _check_names(params["gas_names"])
    params["water_gas_index"] = _integer(
        params["water_gas_index"],
        "water_gas_index",
        len(params["gas_names"]) - 1,
        minimum=0,
    )


def _mapping(params):
    return CondensationSpeciesMap(
        tuple(params["gas_names"]),
        ((params["water_gas_index"], params["particle_material_index"]),),
    )


def _check_transport(state: Aerosol, params: dict) -> None:
    """Mirror native full-gas pressures and mapped-lane transport read-only."""
    gas = state.gas
    temperature = state.environment.temperature[0]
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            partial = get_partial_pressure(
                gas.concentration[0], gas.molar_mass, temperature
            )
            radius = np.maximum(state.particles.radii[0], MIN_PARTICLE_RADIUS_M)
            path = _vapor_path(
                molar_mass=float(gas.molar_mass[params["water_gas_index"]]),
                diffusion=params["diffusion_coefficient"],
                temperature=temperature,
                pressure=state.environment.pressure[0],
                dynamic_viscosity=None,
            )
            transition = get_vapor_transition_correction(
                knudsen_number=path / radius,
                mass_accommodation=params["accommodation_coefficient"],
            )
            transport = get_first_order_mass_transport_k(
                radius, transition, params["diffusion_coefficient"]
            )
    except (ArithmeticError, ValueError) as error:
        raise ValueError(
            "water transport or gas partial pressure out of range"
        ) from error
    if (
        not np.isfinite(partial).all()
        or not np.isfinite(transport).all()
        or np.any(np.asarray(transport) <= 0)
    ):
        raise ValueError("invalid water transport or gas partial pressure")


def check_water(state: Aerosol, params: dict) -> None:
    """Check the water mapping, initial transport and closed inventory."""
    gas, particles = state.gas, state.particles
    temperature = state.environment.temperature[0]
    validate_condensation_state(
        particles,
        gas,
        _mapping(params),
        temperature,
        state.environment.pressure[0],
    )
    index = params["water_gas_index"]
    if not gas.partitioning[index] or gas.partitioning.sum() != 1:
        raise ValueError("aerosol.partitioning must select only mapped water")
    if gas.molar_mass[index] != 0.01801528 or particles.density[0] != 1000:
        raise ValueError("water requires 0.01801528 kg/mol and 1000 kg/m^3")
    if not 273.15 <= temperature <= 313.15:
        raise ValueError(
            "water requires aerosol.temperature in [273.15, 313.15] K"
        )
    _check_transport(state, params)
    inventory(state, index)


def advance_water(
    execute, state: Aerosol, time_step: float, sub_steps: int
) -> None:
    """Advance equal native substeps only while populated bins contain water.

    A completely evaporated pure-water bin has no surface for further
    condensation. Check before each update so terminal depletion is valid.
    """
    duration = time_step / sub_steps
    particles = state.particles
    for _ in range(sub_steps):
        if np.any((particles.population > 0) & (particles.masses[..., 0] <= 0)):
            raise ValueError("cannot advance a depleted populated water bin")
        execute(state, time_step=duration, sub_steps=1)


def inventory(state: Aerosol, index: int) -> float:
    """Account for vapor and liquid independently of density observables."""
    p = state.particles
    with np.errstate(over="ignore", invalid="ignore"):
        vapor = state.gas.concentration[0, index] * p.volume[0]
        liquid = np.sum(p.population[0] * p.masses[0, :, 0])
        total = float(vapor + liquid)
    if not math.isfinite(total) or np.any(p.masses < 0) or vapor < 0:
        raise ValueError("invalid closed water inventory")
    return total


def build_condensation(process: dict, state: Aerosol) -> MassCondensation:
    """Bind the reviewed full-gas-order strategy without unit conversion."""
    params = process["parameters"]
    strategy = CondensationFactory().get_strategy(
        "isothermal",
        {
            "molar_mass": state.gas.molar_mass,
            "molar_mass_units": "kg/mol",
            "diffusion_coefficient": params["diffusion_coefficient"],
            "diffusion_coefficient_units": params[
                "diffusion_coefficient_units"
            ],
            "accommodation_coefficient": params["accommodation_coefficient"],
            "species_map": _mapping(params),
            "activity_strategy": ActivityIdealMass(),
            "surface_strategy": SurfaceStrategyVolume(
                surface_tension=params["surface_tension"],
                density=state.particles.density,
            ),
            "vapor_pressure_strategy": WaterBuckStrategy(),
        },
    )
    return MassCondensation(strategy, algorithm_mode=process["algorithm_mode"])
