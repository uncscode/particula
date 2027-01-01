"""One dry lognormal mode and one fixed tutorial-v1 Brownian process."""

import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from decimal import Context, Decimal, DecimalException, localcontext
from typing import TYPE_CHECKING

import numpy as np

from particula import Aerosol
from particula._json import _document, _keys, _number
from particula.dynamics import CoagulationFactory
from particula.gas import EnvironmentData, GasData
from particula.particles import create_lognormal_binned_particle_data
from particula.recipes.registry import BROWNIAN_V1
from particula.recipes.simulation import _history_bytes, _observations

if TYPE_CHECKING:
    from particula.experiments.local import ExperimentPlan

_PROFILE: dict = {
    "volume_m3": 0.25,
    "material_density_kg_m3": 1000,
    "shape": "dry spheres",
    "charge_e": 0,
    "carrier": "inert",
    "molar_mass_kg_mol": 0.02897,
    "concentration_kg_m3": 0,
    "saturation_ratio": 0,
    "temperature_K": 298.15,
    "pressure_Pa": 101325,
    "radius_bounds_m": [1e-8, 1e-5],
    "bins": 150,
    "forcing": None,
}
_HEADER = {"schema_version": "1", "kind": "experiment"}
_PROCESS = {"type": BROWNIAN_V1.operation, "parameters": {}}
_LENGTH = {"nm": "1e-9", "m": "1"}
_NUMBER = {"/cm^3": "1e6", "/m^3": "1"}
_TIME = {"s": "1", "min": "60", "hours": "3600"}


def list_processes() -> list[str]:
    """List the factory operations supported by this profile and target."""
    if BROWNIAN_V1.builder_key in CoagulationFactory().available():
        return [BROWNIAN_V1.operation]
    return []


def describe_process(operation: str) -> dict:
    """Show the accepted case entry and its underlying factory schema."""
    if operation not in list_processes():
        raise ValueError("unsupported process")
    return {
        "entry": {"type": operation, "parameters": {}},
        "profile_parameters": {"distribution_type": "discrete"},
        "factory_schema": CoagulationFactory().schema(BROWNIAN_V1.builder_key),
    }


def _quantity(value: object, units: dict, path: str, scale: int = 1) -> Decimal:
    """Scale a bounded decimal exactly, before binary64 conversion."""
    if isinstance(value, str) and len(value) <= 80:
        match = re.fullmatch(
            r"([0-9]+(?:\.[0-9]+)?|\.[0-9]+)([eE][+-]?[0-9]+)?"
            r"[ \t]+([^\s]+)",
            value,
        )
        if match and match[3] in units:
            try:
                with localcontext(Context(prec=100)):
                    magnitude = Decimal(value.split()[0])
                    result = magnitude * Decimal(units[match[3]]) / scale
                    if result > 0:
                        _number(result, path)
                        return result
            except DecimalException:
                pass
    raise ValueError(f"{path} requires a positive quantity in {tuple(units)}")


@dataclass(frozen=True, kw_only=True)
class Lognormal:
    """Dry number median (nm or m), dimensionless GSD and counts per air volume.

    Supply exactly one of median_radius and median_diameter. Number density
    takes /cm^3 or /m^3. Missing inputs can be inspected with validate().
    """

    median_diameter: str | None = None
    median_radius: str | None = None
    geometric_std: float | None = None
    number_density: str | None = None


@dataclass(frozen=True)
class BrownianCoagulation:
    """Request the profile's discrete, optimized CPU Brownian recipe."""


@dataclass(kw_only=True)
class Experiment:
    """Describe one local case without constructing a strategy or running it.

    Use profile "tutorial-v1" and a duration in s, min or hours. The fixed
    step is 0.1 s. Planning can describe longer runs than admission permits.
    """

    name: str
    profile: str
    aerosol: Lognormal
    duration: str
    _case: str | None = field(default=None, init=False)

    def add_case(self, name: str, processes: list[BrownianCoagulation]) -> None:
        """Attach exactly one named case with one Brownian process."""
        if self._case is not None or not (
            isinstance(processes, list)
            and len(processes) == 1
            and type(processes[0]) is BrownianCoagulation
        ):
            raise ValueError("expected one case with one BrownianCoagulation")
        _label(name, "case")
        self._case = name

    @classmethod
    def from_json(cls, document: str | bytes) -> "Experiment":
        """Parse strict experiment v1 JSON. Use validate for physical checks."""
        data = _document(document, "experiment")
        _keys(
            data,
            "experiment",
            (
                *_HEADER,
                "name",
                "profile",
                "aerosol",
                "processes",
                "cases",
                "integration",
            ),
        )
        if any(data[k] != v for k, v in _HEADER.items()):
            raise ValueError("expected experiment schema_version 1")
        _keys(data["integration"], "integration", ("duration",))
        cases = data["cases"]
        if (
            data["processes"] != {"coagulation": _PROCESS}
            or not isinstance(cases, dict)
            or list(cases.values()) != [["coagulation"]]
        ):
            raise ValueError("expected one case and one coagulation.brownian")
        aerosol = data["aerosol"]
        _keys(aerosol, "aerosol", ("type", "parameters"))
        if aerosol["type"] != "lognormal":
            raise ValueError("expected aerosol.type lognormal")
        params = aerosol["parameters"]
        _keys(params, "aerosol.parameters", (), Lognormal.__annotations__)
        if None in params.values():
            raise ValueError("aerosol.parameters cannot contain null")
        if "geometric_std" in params:
            params["geometric_std"] = _number(
                params["geometric_std"], "aerosol.parameters.geometric_std"
            )
        experiment = cls(
            name=data["name"],
            profile=data["profile"],
            aerosol=Lognormal(**params),
            duration=data["integration"]["duration"],
        )
        experiment.add_case(next(iter(cases)), [BrownianCoagulation()])
        return experiment

    def to_json(self) -> str:
        """Export the user choices in the original units as experiment v1."""
        if self._case is None or not isinstance(self.aerosol, Lognormal):
            raise ValueError("expected one lognormal aerosol and one case")
        return json.dumps(
            {
                **_HEADER,
                "name": self.name,
                "profile": self.profile,
                "aerosol": {
                    "type": "lognormal",
                    "parameters": {
                        k: v
                        for k, v in asdict(self.aerosol).items()
                        if v is not None
                    },
                },
                "processes": {"coagulation": _PROCESS},
                "cases": {self._case: ["coagulation"]},
                "integration": {"duration": self.duration},
            },
            allow_nan=False,
            indent=2,
        )

    def validate(self) -> list[str]:
        """Return input issues together without writing files or launching."""
        try:
            self._prepare()
        except ValueError as error:
            return str(error).split("; ")
        return []

    def _prepare(self) -> tuple[Aerosol, dict, dict]:
        _label(self.name, "name")
        _label(self._case, "case")
        if self.profile != "tutorial-v1" or type(self.aerosol) is not Lognormal:
            raise ValueError("expected tutorial-v1 with a Lognormal aerosol")
        parameters = _normalize(self.aerosol)
        seconds = _quantity(self.duration, _TIME, "integration.duration")
        with localcontext(Context(prec=100)):
            steps = seconds * 10
            if steps > 1_000_000 or steps != steps.to_integral_value():
                raise ValueError("duration requires 1 to 1000000 whole steps")
        parameters["duration_s"] = float(seconds)
        state = _initial(parameters)
        recipe: dict = {
            "kind": "simulation",
            "schema_version": "1",
            "initial_state": "aerosol",
            "execution_mode": "cpu_native",
            "processes": [
                {
                    "operation": BROWNIAN_V1.operation,
                    "version": BROWNIAN_V1.version,
                    "parameters": {"distribution_type": "discrete"},
                    "algorithm_mode": "optimized",
                    "sub_steps": 1,
                }
            ],
            "integration": {
                "time_step_s": 0.1,
                "steps": int(steps),
                "root_seed": None,
            },
            "observations": {
                "every_steps": 10,
                "fields": [
                    "number_density",
                    "particle_mass_density",
                    "volume",
                    "particle_population",
                    "particle_masses",
                ],
            },
        }
        observations = recipe["observations"]
        indices = _observations(observations, int(steps), BROWNIAN_V1.operation)
        _history_bytes(state, observations, indices)
        assumptions = {
            "name": self.name,
            "case": self._case,
            "user_si": parameters,
            "tutorial-v1": {**_PROFILE, "simulation": recipe},
        }
        return state, recipe, assumptions

    def plan(self) -> "ExperimentPlan":
        """Prepare a local case without submitting it.

        Writes the request, recipe, aerosol, job and review under
        `.artifacts/experiments/<handle>` in the working directory. Returns
        an ExperimentPlan with the handle and review digest. Invalid inputs
        raise ValueError. File operations can raise OSError.
        """
        from particula.experiments.local import prepare

        return prepare(self, *self._prepare())


def _label(value: object, path: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value
    ):
        raise ValueError(f"{path} requires a short alphanumeric label")


def _normalize(mode: Lognormal) -> dict:
    issues = []
    diameter = mode.median_diameter
    radius = mode.median_radius
    if (diameter is None) == (radius is None):
        issues.append(
            "choose exactly one number median_diameter or median_radius"
        )
    gsd = mode.geometric_std
    if (
        type(gsd) not in (int, float)
        or gsd is None
        or not 1 < gsd <= sys.float_info.max
    ):
        issues.append("geometric_std requires a finite GSD > 1")
    if mode.number_density is None:
        issues.append("number_density is required")
    if issues or gsd is None:
        raise ValueError("; ".join(issues))
    size = (
        _quantity(diameter, _LENGTH, "median_diameter", 2)
        if diameter is not None
        else _quantity(radius, _LENGTH, "median_radius")
    )
    return {
        "median_radius_m": float(size),
        "geometric_std": float(gsd),
        "number_density_m3": float(
            _quantity(mode.number_density, _NUMBER, "number_density")
        ),
    }


def _initial(parameters: dict) -> Aerosol:
    """Check coverage in log radius for both number and r³-weighted mass."""
    radius = parameters["median_radius_m"]
    number = parameters["number_density_m3"]
    gsd = parameters["geometric_std"]
    sigma = math.log(gsd)
    low, high = _PROFILE["radius_bounds_m"]
    grid = np.logspace(math.log10(low), math.log10(high), _PROFILE["bins"])
    center = math.log(radius)
    if sigma < 4 * math.log(grid[1] / grid[0]):
        raise ValueError(
            "geometric_std peak is under-resolved on tutorial grid"
        )
    mass_center = center + 3 * sigma**2
    lower = center - 5 * sigma
    upper = mass_center + 5 * sigma
    if lower < math.log(low) or upper > math.log(high):
        raise ValueError("tutorial grid clips number or mass tails")
    with np.errstate(over="raise", invalid="raise"):
        try:
            particles = create_lognormal_binned_particle_data(
                distribution_type="discrete",
                radius_bins=grid,
                mode=[radius],
                geometric_standard_deviation=[gsd],
                number_concentration=[number],
                density=_PROFILE["material_density_kg_m3"],
                volume=_PROFILE["volume_m3"],
                charge=_PROFILE["charge_e"],
            )
        except FloatingPointError as error:
            raise ValueError("number_density outside float64 range") from error
    mean_volume = 4 * math.pi / 3 * radius**3 * math.exp(4.5 * sigma**2)
    if number * mean_volume >= 1:
        raise ValueError("number_density fills the entire air volume")
    moment = _PROFILE["material_density_kg_m3"] * mean_volume * number
    mass = particles.species_mass_density[0, 0]
    if mass <= 0 or not math.isclose(mass, moment, rel_tol=1e-6):
        raise ValueError("initial mass disagrees with lognormal third moment")
    return Aerosol(
        particles=particles,
        gas=GasData(
            name=["carrier"],
            molar_mass=np.array([_PROFILE["molar_mass_kg_mol"]]),
            partitioning=np.array([False]),
            concentration=np.array(
                [[_PROFILE["concentration_kg_m3"]]], dtype=float
            ),
        ),
        environment=EnvironmentData(
            [_PROFILE["temperature_K"]],
            [_PROFILE["pressure_Pa"]],
            [[_PROFILE["saturation_ratio"]]],
        ),
    )
