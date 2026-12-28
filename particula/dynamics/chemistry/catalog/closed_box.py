"""Bind one closed, prescribed-temperature gas box from a selection lock.

The catalog supplies molecular identities and reaction laws. The study owns
the initial state. Only mixing ratios use the ideal gas law, c = x P/(RT).
"""

import json
import math
from dataclasses import asdict, astuple, dataclass, replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from particula.dynamics.chemistry.binding import BoundMechanism
from particula.dynamics.chemistry.catalog.camx import NO2_PHOTOLYSIS_LOCK
from particula.dynamics.chemistry.catalog.e3sm import (
    HO2_SELF_LOCKS,
    HO2NO2_LOCK,
    _air_density,
    ho2_self_rates,
    ho2no2_rate,
)
from particula.dynamics.chemistry.catalog.native import (
    ALIASES,
    _falloff_mechanism,
    _ho2_self_mechanism,
    _photolysis_mechanism,
    locked_mechanism,
)
from particula.dynamics.chemistry.catalog.reservoir import (
    oxygen_uptake,
)
from particula.dynamics.chemistry.catalog.store import (
    ChemistryCatalog,
    _fingerprint,
    _json,
)
from particula.dynamics.chemistry.mechanism import _unique
from particula.gas import EnvironmentData, GasData
from particula.util.constants import AVOGADRO_NUMBER, GAS_CONSTANT

INPUT_FORMAT = "particula.closed-gas-inputs/1"
BOX_FORMAT = "particula.closed-gas-box/1"
_MIXING = {"mol/mol": 1.0, "ppm": 1e-6, "ppb": 1e-9}
# CIAAW Abridged Standard Atomic Weights 2024, used numerically in g/mol.
# https://ciaaw.org/abridged-atomic-weights.htm
_WEIGHTS = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "S": 32.06,
    "Cl": 35.45,
    "Br": 79.904,
}


class BoxInputError(ValueError):
    """A preflight failure with the offending field or selection stage."""

    def __init__(self, field: str, reason: str):
        """Identify the field and explain the corrective action."""
        self.field = field
        super().__init__(f"{field}: {reason}")


class MissingBoxInputError(BoxInputError):
    """The study must supply a value, even when the intended value is zero."""


class IncompatibleBoxInputError(BoxInputError):
    """The supplied selection or scenario cannot describe this closed box."""


@dataclass(frozen=True)
class ClosedGasBox:
    """New native state, immutable binding and a record of the initial inputs.

    Gas and environment arrays belong to the caller and may evolve. The
    saved record always describes preflight, even after a process runs.
    """

    gas: GasData
    environment: EnvironmentData
    bound: BoundMechanism
    duration_s: float
    _record: str

    def to_dict(self) -> dict:
        """Return a detached JSON record for replay with the same lock."""
        return json.loads(self._record)

    def aerosol(self, volume_m3: float):
        """Build a detached native gas-only state at the given air volume.

        An empty resolved slot represents zero particles. For a populated
        aerosol, supply your own ParticleData alongside gas and environment.
        """
        from particula.aerosol import Aerosol
        from particula.particles import ParticleData

        volume = _number(volume_m3, "volume_m3", positive=True)
        return Aerosol(
            particles=ParticleData(
                masses=np.zeros((1, 1, 1)),
                population=np.zeros((1, 1)),
                charge=np.zeros((1, 1)),
                density=np.array([1000.0]),
                volume=np.array([volume]),
                distribution_type="particle_resolved",
            ),
            gas=self.gas.copy(),
            environment=self.environment.copy(),
        )

    def save(self, path: str | Path) -> None:
        """Publish a complete new record on a filesystem with hard links."""
        dest = Path(path)
        # Close the staged file before publishing. Unlike replace(), linking
        # fails if another writer has already created the destination.
        with TemporaryDirectory(dir=dest.parent) as directory:
            staged = Path(directory) / "box.json"
            staged.write_text(self._record + "\n", encoding="utf-8")
            dest.hardlink_to(staged)


def _fields(data, location, required, *, optional=()):
    if not isinstance(data, dict):
        raise IncompatibleBoxInputError(location, "expected an object")
    for key in required:
        if key not in data:
            raise MissingBoxInputError(f"{location}.{key}", "supply explicitly")
    for key in data:
        if key not in required and key not in optional:
            raise IncompatibleBoxInputError(
                location, f"unexpected field {key!r}"
            )


def _number(value, field, *, positive=False):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        if value > 0 or not positive:
            return float(value)
    domain = "positive" if positive else "nonnegative"
    raise IncompatibleBoxInputError(field, f"expected a finite {domain} number")


def _conditions(data, *, falloff=False, excess_oxygen=False, ho2_self=False):
    if not isinstance(data, dict) or data.get("format") != INPUT_FORMAT:
        raise IncompatibleBoxInputError("format", f"expected {INPUT_FORMAT}")
    fields = [
        "format",
        "provenance",
        "temperature_K",
        "pressure_Pa",
        "duration_s",
        "units",
        "columns",
    ]
    units = data.get("units")
    if isinstance(units, str) and units in _MIXING:
        fields.append("air_basis")
        if data.get("air_basis") == "dry":
            fields.append("water_pressure_Pa")
    if ho2_self:
        fields.append("ho2_self")
    if falloff:
        fields.append("falloff")
    if excess_oxygen:
        fields.append("accept_excess_oxygen")
    _fields(
        data,
        "inputs",
        fields,
        optional=()
        if falloff or excess_oxygen or ho2_self
        else ("photolysis",),
    )
    if excess_oxygen and data["accept_excess_oxygen"] is not True:
        raise IncompatibleBoxInputError(
            "accept_excess_oxygen", "explicitly accept excess O2 throughout"
        )
    if (
        not isinstance(data["provenance"], str)
        or not data["provenance"].strip()
    ):
        raise IncompatibleBoxInputError(
            "provenance", "identify the study inputs"
        )
    if not isinstance(units, str) or units not in (
        "kg/m^3",
        "mol/m^3",
        "molecule/cm^3",
        *_MIXING,
    ):
        raise IncompatibleBoxInputError(
            "units", "use kg/m^3, mol/m^3, molecule/cm^3, mol/mol, ppm or ppb"
        )
    temperature = _number(data["temperature_K"], "temperature_K", positive=True)
    pressure = _number(data["pressure_Pa"], "pressure_Pa", positive=True)
    duration = _number(data["duration_s"], "duration_s", positive=True)
    return temperature, pressure, duration


def _molar_scale(data, temperature, pressure):
    units = data["units"]
    if units == "molecule/cm^3":
        return 1e6 / AVOGADRO_NUMBER
    if units not in _MIXING:
        return 1.0
    if data["air_basis"] == "dry":
        water = _number(data["water_pressure_Pa"], "water_pressure_Pa")
        if water >= pressure:
            raise IncompatibleBoxInputError(
                "water_pressure_Pa", "must be below total pressure_Pa"
            )
        pressure -= water
    elif data["air_basis"] != "wet":
        raise IncompatibleBoxInputError("air_basis", "choose dry or wet")
    return _MIXING[units] * pressure / (GAS_CONSTANT * temperature)


def _columns(data, scale):
    columns = data["columns"]
    if not isinstance(columns, list) or not columns:
        raise IncompatibleBoxInputError(
            "columns", "supply an ordered nonempty list"
        )
    names, masses, amounts, saturation = [], [], [], []
    for index, column in enumerate(columns):
        field = f"columns[{index}]"
        _fields(
            column,
            field,
            ("name", "molar_mass_kg_per_mol", "initial", "saturation_ratio"),
        )
        name = column["name"]
        if not isinstance(name, str) or not name or name != name.strip():
            raise IncompatibleBoxInputError(
                field, "use a nonblank exact gas name"
            )
        # Match JSON replay for string subclasses such as NumPy scalars.
        name = str.__str__(name)
        if name in names or name in ALIASES:
            raise IncompatibleBoxInputError(
                field, f"use one canonical column for {ALIASES.get(name, name)}"
            )
        mass = _number(
            column["molar_mass_kg_per_mol"],
            f"{name}.molar_mass_kg_per_mol",
            positive=True,
        )
        value = _number(column["initial"], f"{name}.initial")
        ratio = _number(column["saturation_ratio"], f"{name}.saturation_ratio")
        amount = value if data["units"] == "kg/m^3" else value * scale * mass
        molar = amount / mass
        if not math.isfinite(molar) or (value > 0 and molar == 0):
            raise IncompatibleBoxInputError(
                name, "concentration outside numeric range"
            )
        names.append(name)
        masses.append(mass)
        amounts.append(amount)
        saturation.append(ratio)
    return GasData(
        names, np.array(masses), np.array([amounts]), np.zeros(len(names), bool)
    ), saturation


def _check_fractions(data):
    units = data["units"]
    if units not in _MIXING:
        return
    fractions = {
        c["name"]: c["initial"] * _MIXING[units] for c in data["columns"]
    }
    if data["air_basis"] == "dry" and "H2O" in fractions:
        water = data["water_pressure_Pa"]
        if not math.isclose(
            fractions.pop("H2O"),
            water / (data["pressure_Pa"] - water),
            rel_tol=1e-12,
        ):
            raise IncompatibleBoxInputError(
                "H2O", "dry ratio disagrees with water_pressure_Pa"
            )
    # Scaling each column to mol/mol can put a complete inventory one
    # representable step above unity. Allow only that step, without rescaling.
    if math.fsum(fractions.values()) > math.nextafter(1.0, math.inf):
        raise IncompatibleBoxInputError(
            "initial", "total mole fraction exceeds one"
        )


def _network(lock, report):
    from particula.dynamics.chemistry.catalog.requirements import (
        assembly_error,
    )

    issue = assembly_error(report, binding=True)
    if issue:
        raise IncompatibleBoxInputError(*issue)
    return locked_mechanism(lock)


def _species_map(mechanism, report, gas):
    requirements = {
        item["species"]: item
        for item in report["inputs"]
        if item["quantity"] == "initial concentration"
    }
    declared = dict(mechanism.declared_masses)
    mapping = {}
    for species, elements in mechanism.species:
        name = species.removeprefix("gas:")
        if name not in gas.name:
            raise MissingBoxInputError(
                species, "provide a gas column with mass and initial amount"
            )
        index = gas.name.index(name)
        if species in declared:
            source = "mechanism"
            expected = declared[species]
        elif elements and all(atom in _WEIGHTS for atom, _ in elements):
            source = "CIAAW 2024 abridged"
            expected = (
                sum(_WEIGHTS[atom] * count for atom, count in elements) / 1000
            )
        else:
            raise IncompatibleBoxInputError(
                species, "no supported molecular mass reference"
            )
        if not math.isclose(gas.molar_mass[index], expected, rel_tol=1e-12):
            raise IncompatibleBoxInputError(
                species, f"expected molar mass {expected:.14g} kg/mol"
            )
        if name not in requirements:
            raise IncompatibleBoxInputError(
                species, "missing inventory requirement"
            )
        item = requirements[name]
        mapping[species] = dict(
            column=index,
            role=item["role"],
            channels=item["channels"],
            mass_reference=source,
        )
    return mapping


def _parse_float(token):
    """Prevent a nonzero JSON amount from silently becoming an explicit zero."""
    value = float(token)
    if value == 0 and Decimal(token):
        raise IncompatibleBoxInputError("inputs", f"number underflows: {token}")
    return value


def _read_inputs(inputs, selection_sha256):
    """Keep the original study data separate from any saved derivations."""
    if isinstance(inputs, (str, Path)):
        inputs = json.loads(
            Path(inputs).read_text(encoding="utf-8"),
            object_pairs_hook=_unique,
            parse_float=_parse_float,
        )
    if not isinstance(inputs, dict):
        raise IncompatibleBoxInputError("inputs", "expected an object")
    data, replay = inputs, None
    if inputs.get("format") == BOX_FORMAT:
        if inputs.get("selection_sha256") != selection_sha256:
            raise IncompatibleBoxInputError(
                "selection_sha256", "use the original lock"
            )
        data, replay = inputs.get("inputs"), inputs
    if (
        isinstance(data, dict)
        and "falloff" in data
        and selection_sha256 != HO2NO2_LOCK
    ):
        raise IncompatibleBoxInputError(
            "falloff", "requires isolated HO2NO2f lock"
        )
    return data, replay


def _box_gas(data, temperature, pressure):
    """Replay gas columns in their saved storage order."""
    scale = _molar_scale(data, temperature, pressure)
    _number(scale, "molar conversion factor", positive=True)
    gas, saturation = _columns(data, scale)
    _check_fractions(data)
    return gas, saturation


def _box_record(
    selection,
    oxygen,
    mechanism,
    data,
    mapping,
    gas,
    reservoir=None,
    oxygen_selection=None,
    correction=None,
    species_selection=None,
):
    """Seal study inputs together with the derived inventories and mapping."""
    record = dict(
        format=BOX_FORMAT,
        selection_sha256=selection,
        close_oxygen=oxygen,
        mechanism_sha256=_fingerprint(mechanism.to_dict()),
        inputs=data,
        species_map=mapping,
        initial_kg_m3=gas.concentration[0].tolist(),
        initial_mol_m3=(gas.concentration[0] / gas.molar_mass).tolist(),
    )
    if reservoir is not None:
        record["reservoir"] = reservoir
    if correction is not None:
        record["correction"] = correction
    if species_selection is not None:
        record["species_selection"] = species_selection
    if oxygen_selection is not None:
        record["oxygen_selection"] = oxygen_selection
    return _json(dict(**record, sha256=_fingerprint(record)))


def _check_air_inventory(gas, temperature, pressure, option, box=0):
    """Water and the three evolving species share the total air bath."""
    # Input mixing ratios use SI R. Allow the host kB rounding difference.
    air = max(
        _air_density(temperature, pressure),
        pressure / (GAS_CONSTANT * temperature) * AVOGADRO_NUMBER * 1e-6,
    )
    tracked = math.fsum(gas.concentration[box] / gas.molar_mass)
    total = tracked * AVOGADRO_NUMBER * 1e-6 + option["water_molecules_cm3"]
    if total > air * (1 + 1e-14):
        raise IncompatibleBoxInputError("columns", "gases and water exceed air")


def _validate_eam_bath(bound, gas, environment):
    """Check every current air bath before advancing any gas inventories."""
    option = None
    if not bound.requires_falloff:
        option = _binding_record(bound.catalog_record)["inputs"]["ho2_self"]
    baths = zip(environment.temperature, environment.pressure, strict=True)
    for box, (t, p) in enumerate(baths):
        conditions = dict(temperature_k=float(t), pressure_pa=float(p))
        try:
            if option is None:
                ho2no2_rate(**conditions)
            else:
                ho2_self_rates(
                    **conditions,
                    water_molecules_cm3=option["water_molecules_cm3"],
                )
                _check_air_inventory(gas, float(t), float(p), option, box)
        except ValueError as exc:
            field = "falloff" if option is None else "ho2_self"
            raise IncompatibleBoxInputError(field, str(exc)) from exc


def _ho2_self_box(selection, data, replay=None):
    """Rebuild only a pinned EAM single term or the exact two-term sum."""
    from particula.dynamics.chemistry.catalog.inputs import ho2_self_inputs

    temperature, pressure, duration = _conditions(data, ho2_self=True)
    option = data["ho2_self"]
    _fields(option, "inputs.ho2_self", ("oxygen", "water_molecules_cm3"))
    if option["oxygen"] != "evolving":
        raise IncompatibleBoxInputError("ho2_self.oxygen", "set evolving")
    if data.get("air_basis") == "dry":
        raise IncompatibleBoxInputError("air_basis", "use total-air ratios")
    ho2_self_rates(
        temperature_k=temperature,
        pressure_pa=pressure,
        water_molecules_cm3=option["water_molecules_cm3"],
    )
    mechanism = _ho2_self_mechanism(HO2_SELF_LOCKS[selection])
    channels = tuple(r.name for r in mechanism.reactions)
    gas, saturation = _box_gas(data, temperature, pressure)
    specs = [
        dict(**asdict(item), channels=list(channels))
        for item in ho2_self_inputs(mechanism.reactions[0])
    ]
    mapping = _species_map(mechanism, {"inputs": specs}, gas)
    if len(gas.name) != len(mapping):
        raise IncompatibleBoxInputError("columns", "use HO2, H2O2, O2 only")
    _check_air_inventory(gas, temperature, pressure, option)
    saved = _box_record(selection, False, mechanism, data, mapping, gas)
    if replay is not None and _json(replay) != saved:
        raise IncompatibleBoxInputError("record", "HO2 self replay differs")
    bound = replace(
        BoundMechanism._from_gas(mechanism, gas, None),
        catalog_record=saved,
        catalog_channels=channels,
        evolving_oxygen=True,
    )
    environment = EnvironmentData([temperature], [pressure], [saturation])
    return ClosedGasBox(gas, environment, bound, duration, saved)


def _check_ho2_self_binding(bound):
    """Verify the channel list, water prescription and compiled arrays."""
    record = _binding_record(bound.catalog_record)
    selection = record.get("selection_sha256")
    if not isinstance(selection, str) or selection not in HO2_SELF_LOCKS:
        raise ValueError("expected a pinned HO2 self-reaction lock")
    expected = _ho2_self_box(selection, record["inputs"], record).bound
    if (
        _compiled_fingerprint(bound) != _compiled_fingerprint(expected)
        or bound != expected
    ):
        raise ValueError("HO2 self binding differs from the locked box")


def _falloff_box(data, replay=None):
    """Rebuild this isolated box from the reviewed source interpretation."""
    from particula.dynamics.chemistry.catalog.inputs import falloff_inputs

    temperature, pressure, duration = _conditions(data, falloff=True)
    if data["falloff"] != "e3sm_ho2no2":
        raise IncompatibleBoxInputError("inputs.falloff", "set e3sm_ho2no2")
    ho2no2_rate(temperature_k=temperature, pressure_pa=pressure)
    mechanism = _falloff_mechanism()
    (reaction,) = mechanism.reactions
    gas, saturation = _box_gas(data, temperature, pressure)
    specs = [
        dict(**asdict(item), channels=[reaction.name])
        for item in falloff_inputs(reaction)
        if item.quantity == "initial concentration"
    ]
    mapping = _species_map(mechanism, {"inputs": specs}, gas)
    if len(gas.name) != len(mapping):
        raise IncompatibleBoxInputError("columns", "use NO2, HO2, HO2NO2 only")
    saved = _box_record(HO2NO2_LOCK, False, mechanism, data, mapping, gas)
    bound = replace(
        BoundMechanism.from_gas(mechanism, gas, None),
        catalog_record=saved,
        catalog_channels=(reaction.name,),
    )
    environment = EnvironmentData([temperature], [pressure], [saturation])
    if replay is not None and _json(replay) != saved:
        raise IncompatibleBoxInputError("record", "falloff replay differs")
    return ClosedGasBox(gas, environment, bound, duration, saved)


def _binding_record(record):
    """Require the saved box and its inputs to be JSON objects."""
    if not isinstance(record, str):
        raise ValueError("expected a bound catalog record in JSON")
    box = json.loads(
        record, object_pairs_hook=_unique, parse_float=_parse_float
    )
    if not isinstance(box, dict) or not isinstance(box.get("inputs"), dict):
        raise ValueError("catalog record requires an inputs object")
    return box


def _compiled_fingerprint(bound):
    """Check the immutable layout before JSON erases list/tuple differences."""
    from particula.execution.process_extensions import _immutable

    compiled = astuple(replace(bound, _catalog_fingerprint=None))
    if not _immutable(compiled):
        raise ValueError("mutable catalog binding differs from the saved box")
    return _fingerprint(compiled)


def _check_standard_binding(bound):
    """Reject a relabeled restricted channel or a stale closed-box record."""
    record = _binding_record(bound.catalog_record)
    correction = record.get("correction")
    if "species_selection" in record or (
        isinstance(correction, dict) and "species_change" in correction
    ):
        raise ValueError("species correction requires its locked reaction ID")
    if bound.requires_photolysis:
        # The photolysis owner rebuilds the full binding with its history.
        return
    inputs = record["inputs"]
    if "oxygen_selection" in record or "accept_excess_oxygen" in inputs:
        raise ValueError("excess O2 inputs require a reviewed O2 donor")
    if "falloff" in inputs:
        raise ValueError("falloff inputs require the E3SM mechanism")
    if "photolysis" in inputs:
        raise ValueError("supplied J requires the photolysis mechanism")
    # The saved box alone cannot check a copied binding's compiled arrays,
    # channel attribution or evolving oxygen policy. Compare the entire
    # binding with its original preflight, including the unchanged box.
    if (
        bound._catalog_fingerprint is None
        or bound._catalog_fingerprint != _compiled_fingerprint(bound)
    ):
        raise ValueError("catalog binding differs from the saved box")


def _check_falloff_binding(bound):
    """Reject detached or modified source bindings before evaluation."""
    data = _binding_record(bound.catalog_record)["inputs"]
    try:
        expected = _falloff_box(data).bound
    except (ArithmeticError, TypeError) as exc:
        raise ValueError("invalid falloff catalog inputs") from exc
    # Equality alone accepts booleans as column indices or reaction orders.
    if bound != expected or any(
        type(i) is not int
        for row in (bound.indices, *bound.orders, *bound.stoichiometry)
        for i in row
    ):
        raise ValueError("falloff binding differs from the locked box")


def _check_oxygen_supply(bound, molar, *, prescribed=False):
    """Check concentrations in mechanism order, on a common molar basis."""
    (net,) = bound.stoichiometry
    oxygen = bound.indices.index(bound.gas_names.index("O2"))
    supply = molar[..., oxygen]
    if not np.all(np.isfinite(molar) & (molar >= 0)):
        raise IncompatibleBoxInputError("O2", "invalid molar inventory")
    if prescribed:
        sufficient = supply > 0
    else:
        # For one irreversible channel the smallest net depletion limit
        # bounds the event extent. A returned catalyst sets no such limit.
        with np.errstate(over="raise"):
            extent = np.minimum.reduce(
                [
                    molar[..., i] / -change
                    for i, change in enumerate(net)
                    if change < 0 and i != oxygen
                ]
            )
            sufficient = supply > -net[oxygen] * extent
    if not np.all(sufficient):
        raise IncompatibleBoxInputError(
            "O2",
            "require positive targets and evolving O2 above maximum "
            "net stoichiometric demand in mol/m³",
        )


def _check_locked_binding(bound):
    """Rebuild the exact reviewed selection before accepting a CPU owner."""
    from particula.dynamics.chemistry.catalog.requirements import report

    record = _binding_record(bound.catalog_record)
    species = bound.requires_species_lock
    kind = "species correction" if species else "excess O2"
    try:
        lock = record["species_selection" if species else "oxygen_selection"]
        payload = {k: v for k, v in lock.items() if k != "sha256"}
        if lock["sha256"] != _fingerprint(payload):
            raise ValueError(f"{kind} selection checksum mismatch")
        if species:
            if "species_change" not in lock["correction"]:
                raise ValueError("expected an isolated species correction")
        elif not oxygen_uptake(lock):
            raise ValueError("expected an isolated oxygen uptake lock")
        expected = _bind_selection(lock, report(lock), record).bound
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ArithmeticError,
    ) as exc:
        raise ValueError(f"invalid {kind} binding") from exc
    # JSON distinguishes bool from int in copied column/operator tuples.
    if bound != expected or _json(asdict(bound)) != _json(asdict(expected)):
        raise ValueError(f"{kind} binding differs from the locked box")


def _resolve_selection(lock, report, inputs):
    """Check joint requirements before dispatching isolated input routes."""
    if lock["sha256"] in HO2_SELF_LOCKS:
        data, replay = _read_inputs(inputs, lock["sha256"])
        if replay is not None or "ho2_self" in data:
            return _ho2_self_box(lock["sha256"], data, replay)
        # Without the explicit policy, preserve the source diagnostics.
        return data, replay, _network(lock, report)
    mechanism = _network(lock, report) if len(lock["reactions"]) > 1 else None
    data, replay = _read_inputs(inputs, lock["sha256"])
    if lock["sha256"] == HO2NO2_LOCK:
        return _falloff_box(data, replay)
    supplied = isinstance(data, dict) and "photolysis" in data
    if (
        lock["sha256"] == NO2_PHOTOLYSIS_LOCK
        and replay is None
        and data.get("format") == INPUT_FORMAT
        and not supplied
    ):
        raise MissingBoxInputError(
            "inputs.photolysis",
            "supply the branch photolysis frequency in 1/s "
            "using particula.photolysis/1",
        )
    if supplied:
        mechanism = _photolysis_mechanism(lock)
    elif mechanism is None:
        mechanism = _network(lock, report)
    return data, replay, mechanism


def bind_closed_box(
    *, lock_path: str | Path, inputs: dict | str | Path
) -> ClosedGasBox:
    """Check a saved catalog selection and bind a single native gas box.

    Args:
        lock_path: Selection lock saved by ChemistryCatalog.export.
        inputs: JSON path or mapping of explicit initial inputs or a saved
            box record. Columns follow storage order. Use kg/mol for masses,
            K for temperature, Pa for pressure and seconds for duration.
            For species corrections supply the proposed column and mass
            in correction.species_change.proposed. Omit the source name.
            For the isolated catalog 1.0.0 CAMx CB6r5 /1 lock include a
            particula.photolysis/1 series in photolysis (branch J in 1/s).
            For the isolated E3SM v3.0.0 HO2NO2f selection in that release,
            set falloff to e3sm_ho2no2 and supply total pressure in Pa.
            For E3SM uci4, uci5 or both, provide ho2_self with oxygen
            set to evolving and water_molecules_cm3 in molecules/cm³.
            For isolated excess O2 channels set accept_excess_oxygen to True
            and supply more O2 than the maximum net demand in mol/m³.
            All other species must evolve freely.

    Returns:
        Detached GasData (kg/m³ air), EnvironmentData, binding and duration.
        No integration or scientific validation is performed.

    Raises:
        MissingBoxInputError: A required field or gas column is absent.
        IncompatibleBoxInputError: Invalid lock, unsupported chemistry,
            inconsistent replay, units, shape, identity or numerical domain.
        OSError: An input file cannot be read.
    """
    if not isinstance(lock_path, (str, Path)) or not lock_path:
        raise MissingBoxInputError("lock", "provide a saved selection path")
    try:
        catalog = ChemistryCatalog(read_only=True)
        lock, report = catalog._inspect((), lock_path, False)
    except ValueError as exc:
        raise IncompatibleBoxInputError("lock", str(exc)) from exc
    return _bind_selection(lock, report, inputs)


def _check_species_identity(change, gas):
    """Keep each hypothetical species separate from its York identity."""
    if change["source"]["name"] in gas.name:
        raise IncompatibleBoxInputError(
            "columns", "cannot mix source and proposed species"
        )
    isomer = change.get("geometry_specific_product")
    if isomer and isomer in gas.name:
        raise IncompatibleBoxInputError(
            "columns", f"cannot mix {isomer} with an unspecified peracid"
        )


def _check_initial_oxygen(data, bound, gas):
    molar = gas.concentration / gas.molar_mass
    _check_oxygen_supply(bound, molar[:, bound.indices])
    # A round trip via kg/m³ can turn equal input doses into
    # adjacent floats. Also check the original common molar basis.
    if data["units"] != "kg/m^3":
        start = np.array(
            [data["columns"][i]["initial"] for i in bound.indices],
            dtype=float,
        )
        _check_oxygen_supply(bound, start)


def _attach_catalog_record(bound, saved, report):
    """Keep compiled fields and channel ownership tied to this preflight."""
    bound = replace(
        bound,
        catalog_record=saved,
        catalog_channels=tuple(report["channels"]),
        evolving_oxygen=any(
            row["oxygen"] == "explicit evolving O2"
            for row in report["channels"].values()
        ),
    )
    if not (
        bound.requires_species_lock
        or bound.requires_excess_oxygen
        or bound.requires_photolysis
    ):
        # This consistency check belongs to the in-memory binding only.
        # Replaying a saved box recomputes it without changing the file.
        bound = replace(
            bound, _catalog_fingerprint=_compiled_fingerprint(bound)
        )
    return bound


def _bind_selection(lock, report, inputs):
    """Apply the same checks to a file selection and an embedded CPU lock."""
    try:
        resolved = _resolve_selection(lock, report, inputs)
        if isinstance(resolved, ClosedGasBox):
            return resolved
        data, replay, mechanism = resolved
        supplied = isinstance(data, dict) and "photolysis" in data
        excess = oxygen_uptake(lock)
        temperature, pressure, duration = _conditions(
            data, excess_oxygen=excess
        )
        if supplied:
            from particula.dynamics.chemistry.catalog.photolysis import (
                _read_photolysis,
            )

            history = _read_photolysis(
                data["photolysis"], mechanism.reactions[0].name, duration
            )
            data = dict(data, photolysis=history)
        gas, saturation = _box_gas(data, temperature, pressure)
        environment = EnvironmentData([temperature], [pressure], [saturation])
        mapping = _species_map(mechanism, report, gas)
        change = lock.get("correction", {}).get("species_change")
        if change or excess:
            if change:
                _check_species_identity(change, gas)
            bound = BoundMechanism._from_gas(mechanism, gas, None)
            if excess:
                _check_initial_oxygen(data, bound, gas)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                bound._kinetics(temperature)
        elif supplied:
            bound = BoundMechanism.from_gas(mechanism, gas, None)
        else:
            bound = mechanism.bind(gas)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                bound.kinetics(temperature)
        saved = _box_record(
            lock["sha256"],
            lock["close_oxygen"],
            mechanism,
            data,
            mapping,
            gas,
            lock.get("reservoir"),
            lock if excess and not change else None,
            lock.get("correction"),
            species_selection=lock if change else None,
        )
        if replay is not None and _json(replay) != saved:
            raise IncompatibleBoxInputError(
                "record", "saved box differs from recomputed inputs or binding"
            )
    except BoxInputError:
        raise
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise IncompatibleBoxInputError("box", str(exc)) from exc
    bound = _attach_catalog_record(bound, saved, report)
    return ClosedGasBox(gas, environment, bound, duration, saved)
