"""Author local Brownian and dry chamber experiments in Python or JSON."""

import json
import math
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from decimal import Context, Decimal, DecimalException, localcontext
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from particula import Aerosol
from particula._json import _document, _keys, _number
from particula.dynamics import CoagulationFactory
from particula.dynamics.wall_loss.wall_loss_factories import SPHERICAL_V1
from particula.execution.archive import _json_bytes
from particula.gas import EnvironmentData, GasData
from particula.particles import create_lognormal_binned_particle_data
from particula.recipes.registry import BROWNIAN_V1
from particula.recipes.simulation import (
    _check_state,
    _history_bytes,
    _observations,
    _validate,
)

if TYPE_CHECKING:
    from particula.experiments.local import ExperimentPlan, ExperimentResults
    from particula.experiments.paired import PairedResults

_COMMON: dict = {
    "volume_m3": 0.25,
    "shape": "dry spheres",
    "charge_e": 0,
    "carrier": "inert",
    "molar_mass_kg_mol": 0.02897,
    "concentration_kg_m3": 0,
    "saturation_ratio": 0,
    "bins": 150,
    "forcing": None,
}
_PROFILE = {
    **_COMMON,
    "material_density_kg_m3": 1000,
    "temperature_K": 298.15,
    "pressure_Pa": 101325,
    "radius_bounds_m": [1e-8, 1e-5],
}
CHAMBER = "dry_chamber_v1"
_DRY = {
    **_COMMON,
    "material_density_kg_m3": 1770,
    "radius_bounds_m": [5e-9, 5e-6],
    "grid": "log-spaced radii",
    "phase": "dry solid",
    "carrier": "inert nonpartitioning air",
    "mixing": "well mixed",
    "sources": False,
    "dilution": False,
    "water_uptake": False,
}

_HEADER = {"schema_version": "1", "kind": "experiment"}
_PROCESS = {"type": BROWNIAN_V1.operation, "parameters": {}}
_LENGTH = {"nm": "1e-9", "m": "1"}
_NUMBER = {"/cm^3": "1e6", "/m^3": "1"}
_TIME = {"s": "1", "min": "60", "hours": "3600"}


def list_processes() -> list[str]:
    """List supported operations for the tutorial-v1 profile only."""
    if BROWNIAN_V1.builder_key in CoagulationFactory().available():
        return [BROWNIAN_V1.operation]
    return []


def describe_process(operation: str) -> dict:
    """Show the case entry and factory schema for tutorial-v1 only."""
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
    material: str | None = None


@dataclass(frozen=True)
class BrownianCoagulation:
    """Request the profile's discrete, optimized CPU Brownian recipe."""


@dataclass(frozen=True, kw_only=True)
class Environment:
    """Fixed temperature (K), pressure (Pa or atm) and explicit RH (%)."""

    temperature: str
    pressure: str
    relative_humidity: str


@dataclass(frozen=True, kw_only=True)
class SphericalWallLoss:
    """Neutral deposition with internal radius (m) and eddy rate (1/s)."""

    chamber_radius: str
    wall_eddy_diffusivity: str

    def _parameters(self) -> dict:
        return {"distribution_type": "discrete", **asdict(self)}

    def _key(self) -> bytes:
        for field_name, value in asdict(self).items():
            if isinstance(value, str) and len(value) > 80:
                raise ValueError(
                    f"parameters.{field_name} exceeds 80 characters"
                )
        return _json_bytes(
            {
                "type": SPHERICAL_V1.operation,
                "version": SPHERICAL_V1.version,
                "parameters": SPHERICAL_V1.bind(self._parameters()),
            }
        )


def _process(entry: dict) -> BrownianCoagulation | SphericalWallLoss:
    _keys(entry, "process", ("type", "parameters"))
    if entry == _PROCESS:
        return BrownianCoagulation()
    if entry["type"] != SPHERICAL_V1.operation:
        raise ValueError("expected coagulation.brownian or wall_loss.spherical")
    parameters = entry["parameters"]
    _keys(parameters, "wall_loss.spherical", SphericalWallLoss.__annotations__)
    return SphericalWallLoss(**parameters)


def _steps(value: Decimal, dt: Decimal, field: str) -> int:
    # Exact ratio, even if the quotient would round to an integer in Decimal.
    ratio = Fraction(value) / Fraction(dt)
    if ratio.denominator != 1 or not 1 <= ratio <= 1_000_000:
        raise ValueError(f"{field} requires 1 to 1000000 whole steps")
    return int(ratio)


def _recipe(
    steps: int, step: float, stride: int, wall: SphericalWallLoss | None
) -> dict:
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
            "time_step_s": step,
            "steps": int(steps),
            "root_seed": None,
        },
        "observations": {
            "every_steps": stride,
            "fields": [
                "number_density",
                "particle_mass_density",
                "volume",
                "particle_population",
                "particle_masses",
            ],
        },
    }
    if wall is not None:
        recipe["schema_version"] = "2"
        recipe["processes"].append(
            {
                "operation": SPHERICAL_V1.operation,
                "version": SPHERICAL_V1.version,
                "parameters": wall._parameters(),
                "sub_steps": 1,
            }
        )
    return recipe


@dataclass(kw_only=True)
class Experiment:
    """Describe a local tutorial or paired dry chamber calculation.

    Use s, min or hours for time fields. The tutorial fixes a 0.1 s step.
    The chamber requires explicit environment, step, recording interval,
    ammonium sulfate material and CPU backend. All cases share one mode.
    """

    name: str
    profile: str
    aerosol: Lognormal
    duration: str
    environment: Environment | None = None
    time_step: str | None = None
    record_every: str | None = None
    backend: str | None = None
    _cases: dict[str, SphericalWallLoss | None] = field(
        default_factory=dict, init=False
    )

    def add_case(
        self,
        name: str,
        processes: list[BrownianCoagulation | SphericalWallLoss],
    ) -> None:
        """Add Brownian alone or Brownian followed by spherical deposition."""
        _label(name, "case")
        if name.casefold() in {key.casefold() for key in self._cases}:
            raise ValueError("duplicate case name")
        chamber = self.profile == CHAMBER
        if chamber and re.fullmatch(
            r"(?i)con|prn|aux|nul|com[1-9]|lpt[1-9]", name
        ):
            raise ValueError("case needs a portable directory name")
        if (
            len(self._cases) >= (2 if chamber else 1)
            or not isinstance(processes, list)
            or not processes
            or type(processes[0]) is not BrownianCoagulation
        ):
            raise ValueError(
                "expected a named case starting with BrownianCoagulation"
            )
        if len(processes) == 1:
            self._cases[name] = None
        elif (
            chamber
            and len(processes) == 2
            and type(processes[1]) is SphericalWallLoss
        ):
            self._cases[name] = processes[1]
        else:
            raise ValueError(
                "only dry_chamber_v1 supports a second SphericalWallLoss"
            )

    @classmethod
    def from_json(cls, document: str | bytes) -> "Experiment":
        """Parse strict experiment v1 JSON. Use validate for physical checks."""
        data = _document(document, "experiment")
        if (
            isinstance(data, dict)
            and "profile" in data
            and data["profile"] not in ("tutorial-v1", CHAMBER)
        ):
            raise ValueError("profile must be tutorial-v1 or dry_chamber_v1")
        chamber = isinstance(data, dict) and data.get("profile") == CHAMBER
        extra = ("environment", "execution") if chamber else ()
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
                *extra,
            ),
        )
        if any(data[k] != v for k, v in _HEADER.items()):
            raise ValueError("expected experiment schema_version 1")
        times = (
            ("duration", "time_step", "record_every")
            if chamber
            else ("duration",)
        )
        _keys(data["integration"], "integration", times)
        aerosol = data["aerosol"]
        _keys(aerosol, "aerosol", ("type", "parameters"))
        if aerosol["type"] != "lognormal":
            raise ValueError("expected aerosol.type lognormal")
        params = aerosol["parameters"]
        fields = set(Lognormal.__annotations__)
        if not chamber:
            fields.remove("material")
        _keys(params, "aerosol.parameters", (), fields)
        if None in params.values():
            raise ValueError("aerosol.parameters cannot contain null")
        if "geometric_std" in params:
            params["geometric_std"] = _number(
                params["geometric_std"], "aerosol.parameters.geometric_std"
            )
        settings = {}
        if chamber:
            _keys(
                data["environment"], "environment", Environment.__annotations__
            )
            _keys(data["execution"], "execution", ("backend",))
            settings = {
                "environment": Environment(**data["environment"]),
                **data["execution"],
            }
        experiment = cls(
            name=data["name"],
            profile=data["profile"],
            aerosol=Lognormal(**params),
            **data["integration"],
            **settings,
        )
        experiment._read_cases(data, chamber)
        return experiment

    def _read_cases(self, data: dict, chamber: bool) -> None:
        entries, cases = data["processes"], data["cases"]
        if (
            not isinstance(entries, dict)
            or not isinstance(cases, dict)
            or len(cases) != (2 if chamber else 1)
            or (not chamber and entries != {"coagulation": _PROCESS})
        ):
            raise ValueError("invalid processes or case count")
        used = set()
        for name, refs in cases.items():
            if (
                not isinstance(refs, list)
                or len(refs) > 2
                or any(
                    not isinstance(ref, str) or ref not in entries
                    for ref in refs
                )
            ):
                raise ValueError("dangling or invalid case process reference")
            used.update(refs)
            self.add_case(name, [_process(entries[ref]) for ref in refs])
        if used != entries.keys():
            raise ValueError("unused process references")
        # Chamber aliases only link entries to cases. Binding wall quantities
        # and deriving canonical names belong to validation and export.
        for key in entries:
            _label(key, "process")

    def _descriptions(self) -> tuple[dict, dict]:
        """Bind each case before assigning names to distinct wall settings."""
        bound = {}
        issues = []
        for name, wall in sorted(self._cases.items()):
            if wall is not None:
                try:
                    bound[name] = (wall._key(), wall)
                except ValueError as error:
                    issues.append(f"cases.{name}.wall_loss.{error}")
        if issues:
            raise ValueError("; ".join(issues))

        walls: dict[bytes, SphericalWallLoss] = {}
        for key, wall in bound.values():
            # Equivalent SI spellings share one entry regardless of the
            # order of add_case calls. Keep an actual author spelling.
            if key not in walls or _json_bytes(asdict(wall)) < _json_bytes(
                asdict(walls[key])
            ):
                walls[key] = wall
        entries: dict = {"coagulation": _PROCESS}
        names = {}
        for i, key in enumerate(sorted(walls), 1):
            name = "wall_loss" if len(walls) == 1 else f"wall_loss_{i}"
            entries[name] = {
                "type": SPHERICAL_V1.operation,
                "parameters": asdict(walls[key]),
            }
            names[key] = name
        cases = {name: ["coagulation"] for name in sorted(self._cases)}
        for name, (key, _) in bound.items():
            cases[name].append(names[key])
        return entries, cases

    def to_json(self) -> str:
        """Export the user choices in the original units as experiment v1."""
        if not self._cases or type(self.aerosol) is not Lognormal:
            raise ValueError("expected a lognormal aerosol and named cases")
        entries, cases = self._descriptions()
        data: dict = {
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
            "processes": entries,
            "cases": cases,
            "integration": {"duration": self.duration},
        }
        if self.profile == CHAMBER:
            if type(self.environment) is not Environment:
                raise ValueError("environment is required")
            data["environment"] = asdict(self.environment)
            data["execution"] = {"backend": self.backend}
            data["integration"].update(
                time_step=self.time_step, record_every=self.record_every
            )
        else:
            self._tutorial()
        return json.dumps(data, allow_nan=False, indent=2)

    def _tutorial(self) -> None:
        if (
            self.profile != "tutorial-v1"
            or len(self._cases) != 1
            or any(
                x is not None
                for x in (
                    self.aerosol.material,
                    self.environment,
                    self.backend,
                    self.record_every,
                    self.time_step,
                    *self._cases.values(),
                )
            )
        ):
            raise ValueError(
                "expected tutorial-v1 with one Brownian case and no overrides"
            )

    def validate(self) -> list[str]:
        """Report independent input issues before staging or launching."""
        try:
            self._prepare()
        except ValueError as error:
            return str(error).split("; ")
        return []

    def _prepare(self) -> tuple[Aerosol, dict, dict]:
        if self.profile not in ("tutorial-v1", CHAMBER):
            raise ValueError("profile must be tutorial-v1 or dry_chamber_v1")
        if type(self.aerosol) is not Lognormal:
            raise ValueError("expected a Lognormal aerosol")
        if self.profile == CHAMBER:
            return self._chamber()
        _label(self.name, "name")
        parameters = _normalize(self.aerosol)
        seconds = _quantity(self.duration, _TIME, "integration.duration")
        parameters["duration_s"] = float(seconds)
        self._tutorial()
        steps = _steps(seconds, Decimal("0.1"), "duration")
        state = _initial(parameters, _PROFILE)
        recipe = _recipe(steps, 0.1, 10, None)
        observations = recipe["observations"]
        indices = _observations(observations, steps, BROWNIAN_V1.operation)
        _history_bytes(state, observations, indices)
        return (
            state,
            recipe,
            {
                "name": self.name,
                "case": next(iter(self._cases)),
                "user_si": parameters,
                "tutorial-v1": {**_PROFILE, "simulation": recipe},
            },
        )

    def _chamber(self) -> tuple[Aerosol, dict, dict]:
        """Check independent inputs before deriving the common state."""
        issues: list[str] = []

        _collect(issues, _label, self.name, "name")
        parameters = _collect(issues, _normalize, self.aerosol)
        if self.aerosol.material != "ammonium_sulfate":
            issues.append("material must be ammonium_sulfate")
        env = self.environment
        if type(env) is not Environment:
            issues.append(
                "environment requires temperature, pressure "
                "and relative_humidity"
            )
        else:
            temperature = _collect(
                issues,
                _quantity,
                env.temperature,
                {"K": "1"},
                "environment.temperature",
            )
            pressure = _collect(
                issues,
                _quantity,
                env.pressure,
                {"Pa": "1", "atm": "101325"},
                "environment.pressure",
            )
            rh = env.relative_humidity
            if (
                not isinstance(rh, str)
                or len(rh) > 80
                or not re.fullmatch(r"(?:0+(?:\.0+)?|\.0+)[ \t]*%", rh)
            ):
                issues.append(
                    "environment.relative_humidity requires explicit 0 % "
                    "for dry_chamber_v1"
                )
        if self.backend != "cpu":
            issues.append("execution.backend requires cpu")
        if len(self._cases) != 2 or not any(self._cases.values()):
            issues.append(
                "dry_chamber_v1 needs two cases including spherical wall loss"
            )
        descriptions = _collect(issues, self._descriptions)
        dt = _collect(
            issues, _quantity, self.time_step, _TIME, "integration.time_step"
        )

        def schedule(value: str | None, field: str):
            seconds = _collect(issues, _quantity, value, _TIME, field)
            if seconds is not None and dt is not None:
                return seconds, _collect(issues, _steps, seconds, dt, field)
            return seconds, None

        duration, steps = schedule(self.duration, "integration.duration")
        interval, stride = schedule(
            self.record_every, "integration.record_every"
        )
        if issues:
            raise ValueError("; ".join(issues))
        entries, cases = descriptions
        temperature, pressure = float(temperature), float(pressure)
        parameters.update(
            duration_s=float(duration),
            material=self.aerosol.material,
            temperature_K=temperature,
            pressure_Pa=pressure,
            relative_humidity_percent=0,
            median_diameter_m=2 * parameters["median_radius_m"],
            time_step_s=float(dt),
            record_every_s=float(interval),
        )
        state = _initial(
            parameters,
            {**_DRY, "temperature_K": temperature, "pressure_Pa": pressure},
        )
        recipes = {}
        for name, refs in cases.items():
            wall = (
                SphericalWallLoss(**entries[refs[1]]["parameters"])
                if len(refs) == 2
                else None
            )
            recipe = _recipe(steps, float(dt), stride, wall)
            config, indices = _validate(
                _document(_json_bytes(recipe), "simulation"), allow_ordered=True
            )
            _check_state(config, state)
            _history_bytes(state, config["observations"], indices)
            recipes[name] = recipe
        return (
            state,
            recipes,
            {"name": self.name, "user_si": parameters, CHAMBER: _DRY},
        )

    def plan(self) -> "ExperimentPlan":
        """Prepare reviewed local inputs under .artifacts/experiments."""
        from particula.experiments.local import prepare
        from particula.experiments.paired import prepare_pair

        stage = prepare_pair if self.profile == CHAMBER else prepare
        return stage(self, *self._prepare())

    def run(self) -> "ExperimentResults | PairedResults":
        """Plan the current definition and submit under its local limits."""
        return self.plan().run()


def _collect(issues: list[str], check: Callable, *args):
    """Record one independent input error and defer dependent checks."""
    try:
        return check(*args)
    except ValueError as error:
        issues.append(str(error))
        return None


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


def _initial(parameters: dict, profile: dict) -> Aerosol:
    """Check coverage in log radius for both number and r³-weighted mass."""
    radius = parameters["median_radius_m"]
    number = parameters["number_density_m3"]
    gsd = parameters["geometric_std"]
    sigma = math.log(gsd)
    low, high = profile["radius_bounds_m"]
    grid = np.logspace(math.log10(low), math.log10(high), profile["bins"])
    center = math.log(radius)
    if sigma < 4 * math.log(grid[1] / grid[0]):
        raise ValueError("geometric_std peak is under-resolved on profile grid")
    mass_center = center + 3 * sigma**2
    lower = center - 5 * sigma
    upper = mass_center + 5 * sigma
    if lower < math.log(low) or upper > math.log(high):
        raise ValueError("profile grid clips number or mass tails")
    with np.errstate(over="raise", invalid="raise"):
        try:
            particles = create_lognormal_binned_particle_data(
                distribution_type="discrete",
                radius_bins=grid,
                mode=[radius],
                geometric_standard_deviation=[gsd],
                number_concentration=[number],
                density=profile["material_density_kg_m3"],
                volume=profile["volume_m3"],
                charge=profile["charge_e"],
            )
        except FloatingPointError as error:
            raise ValueError("number_density outside float64 range") from error
    mean_volume = 4 * math.pi / 3 * radius**3 * math.exp(4.5 * sigma**2)
    if number * mean_volume >= 1:
        raise ValueError("number_density fills the entire air volume")
    moment = profile["material_density_kg_m3"] * mean_volume * number
    mass = particles.species_mass_density[0, 0]
    if mass <= 0 or not math.isclose(mass, moment, rel_tol=1e-6):
        raise ValueError("initial mass disagrees with lognormal third moment")
    return Aerosol(
        particles=particles,
        gas=GasData(
            name=["carrier"],
            molar_mass=np.array([profile["molar_mass_kg_mol"]]),
            partitioning=np.array([False]),
            concentration=np.array(
                [[profile["concentration_kg_m3"]]], dtype=float
            ),
        ),
        environment=EnvironmentData(
            [profile["temperature_K"]],
            [profile["pressure_Pa"]],
            [[profile["saturation_ratio"]]],
        ),
    )
