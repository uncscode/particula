"""Compile selected closed gas channels to Particula's native schema."""

import math
import re
from collections import Counter, defaultdict

from particula.dynamics.chemistry.catalog.camx import NO2_PHOTOLYSIS_LOCK
from particula.dynamics.chemistry.mechanism import ReactionMechanism, _units
from particula.util.constants import AVOGADRO_NUMBER, GAS_CONSTANT

# Reviewed gas identities. Never interpret a lumped source name as a formula.
FORMULAS = {
    name: name
    for name in (
        "O",
        "O1D",
        "O2",
        "O3",
        "H",
        "H2",
        "OH",
        "HO2",
        "H2O",
        "H2O2",
        "N",
        "N2",
        "NO",
        "NO2",
        "NO3",
        "N2O",
        "N2O5",
        "HONO",
        "HNO3",
        "CO",
        "CO2",
        "CH4",
        "SO",
        "SO2",
        "SO3",
        "H2SO4",
        "H2S",
        "CH3O2",
        "CH3OOH",
        "CH2O",
        "HCHO",
        "C2H6",
        "C2H4",
    )
}
FORMULAS.update(O1D="O", HO="OH", O3P="O", O1D_CB4="O")
ALIASES = {"HO": "OH", "O3P": "O", "O1D_CB4": "O1D", "HCHO": "CH2O"}


def _elements(name):
    counts: Counter[str] = Counter()
    for atom, n in re.findall(r"([A-Z][a-z]?)(\d*)", FORMULAS[name]):
        counts[atom] += int(n or "1")
    return dict(counts)


def _valid_elements(atoms):
    """A catalog declaration needs at least one positive integer atom count."""
    return (
        isinstance(atoms, dict)
        and bool(atoms)
        and all(
            isinstance(atom, str)
            and atom.isalpha()
            and type(count) is int
            and count > 0
            for atom, count in atoms.items()
        )
    )


def _normalize(side, declared):
    terms = {}
    for species, n in side.items():
        if (
            species in declared or species not in FORMULAS
        ) and not _valid_elements(declared.get(species)):
            raise ValueError(f"unmapped molecular identity {species}")
        if not float(n).is_integer() or n <= 0:
            raise ValueError("requires fractional or diagnostic stoichiometry")
        column = ALIASES.get(species, species)
        if species in declared and species in FORMULAS:
            if declared[species] != _elements(species):
                raise ValueError(
                    f"conflicting molecular identities for {column}"
                )
        terms[column] = int(n)
    return dict(sorted(terms.items()))


def _is_titration(lhs, rhs):
    return lhs == {"NO": 1, "O3": 1} and rhs in (
        {"NO2": 1},
        {"NO2": 1, "O2": 1},
    )


def _fixed_columns(record):
    """Resolve fixed declarations using the same aliases as gas columns."""
    return {
        ALIASES.get(name, name)
        for name in record["metadata"].get("fixed_species", [])
    }


def _reservoirs(record, lhs, rhs, close_oxygen):
    fixed = _fixed_columns(record)
    titration = _is_titration(lhs, rhs)
    if titration and ("O2" not in rhs or "O2" in fixed):
        if not close_oxygen:
            raise ValueError("requires explicit closed-box O2 (--close-oxygen)")
        rhs["O2"] = 1
        fixed.discard("O2")
    if fixed.intersection(lhs.keys() | rhs.keys()):
        raise ValueError("requires a prescribed reservoir")
    annotations = re.findall(r"\{([^{}]*)\}", record["equation"])
    if annotations and not (
        titration
        and [a.strip().replace(" ", "") for a in annotations] == ["+O2"]
    ):
        raise ValueError(
            "requires review of implicit species in KPP annotation"
        )


def compile_channel(record, *, close_oxygen=False):
    """Return a native reaction and reviewed atomic compositions."""
    if record["reason"]:
        raise ValueError(record["reason"])
    if record["kinetics"] is None:
        raise ValueError("requires a source rate implementation")
    reaction, species, order = _stoichiometry(record, close_oxygen)
    reaction["rate"] = _native_rate(record["kinetics"], order)
    return reaction, species


def _finite_number(value):
    """Accept finite source numbers without coercing booleans or strings."""
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        # JSON integers can exceed the finite range of a solver parameter.
        return False


def _valid_kinetics(kinetics):
    """Check the source tuple without changing precision or interpreting A."""
    return (
        isinstance(kinetics, (list, tuple))
        and len(kinetics) == 4
        and all(map(_finite_number, kinetics))
    )


def _native_rate(kinetics, order):
    """Convert the molecular source law to the native molar basis."""
    if not _valid_kinetics(kinetics):
        raise ValueError("source kinetics must contain four finite numbers")
    a, c, b, tref = kinetics
    if a <= 0 or tref <= 0:
        raise ValueError("invalid or inactive kinetic coefficient")
    return dict(
        type="arrhenius",
        A=a * (AVOGADRO_NUMBER * 1e-6) ** (order - 1),
        b=b,
        Ea_J_per_mol=-GAS_CONSTANT * c,
        T_ref_K=tref,
        units=_units(order),
    )


def _stoichiometry(record, close_oxygen):
    """Check the material budget independently of how the rate is supplied."""
    names = record["reactants"].keys() | record["products"].keys()
    for alias, column in ALIASES.items():
        if alias in names and column in names:
            raise ValueError(f"multiple aliases for {column} in one equation")
    declared = record["metadata"].get("elements", {})
    lhs = _normalize(record["reactants"], declared)
    rhs = _normalize(record["products"], declared)
    _reservoirs(record, lhs, rhs, close_oxygen)
    orders = record["metadata"].get("orders")
    if orders is not None and orders != record["reactants"]:
        raise ValueError("requires host kinetic orders or fixed reservoirs")
    order = sum(lhs.values())
    if (
        not lhs
        or not rhs
        or order not in (1, 2)
        or order != record["metadata"].get("kinetic_order", order)
    ):
        raise ValueError(
            "requires a different reaction order or an open budget"
        )
    delta: Counter[str] = Counter()
    species = {}
    for side, sign in ((lhs, -1), (rhs, 1)):
        for name, n in side.items():
            elements = _elements(name) if name in FORMULAS else declared[name]
            species["gas:" + name] = {"elements": elements}
            for elem, count in elements.items():
                delta[elem] += sign * n * count
    if any(delta.values()):
        raise ValueError("source equation requires an external material budget")
    reaction = dict(
        id=record["id"],
        reactants={"gas:" + k: v for k, v in lhs.items()},
        products={"gas:" + k: v for k, v in rhs.items()},
    )
    return reaction, species, order


def _falloff_mechanism():
    """Isolate reaction 54 using the generated tendencies and species masses.

    EAM chem_mech.in:217, mo_prod_loss.F90:164,194,211 and
    mo_sim_dat.F90:34-53. Only fixed M cancels. The preprocessor applies
    com_mass to unaliased species (mozpp.main.f:561-565).
    """
    from particula.dynamics.chemistry.catalog.evidence import E3SM_SNAPSHOT

    reaction, species, order = _stoichiometry(
        dict(
            id=E3SM_SNAPSHOT + "/HO2NO2f",
            equation="NO2 + HO2 -> HO2NO2",
            reactants={"NO2": 1, "HO2": 1},
            products={"HO2NO2": 1},
            metadata={"elements": {"HO2NO2": {"H": 1, "N": 1, "O": 4}}},
        ),
        False,
    )
    reaction["rate"] = dict(type="e3sm_ho2no2", units=_units(order))
    return ReactionMechanism.from_dict(
        dict(
            version=1,
            basis="mol/m^3-air",
            species=species,
            reactions=[reaction],
        )
    )


def _photolysis_mechanism(lock):
    """Resolve only the reviewed primary branch from an inspected lock."""
    if lock["sha256"] != NO2_PHOTOLYSIS_LOCK:
        raise ValueError("photolysis requires the isolated CAMx CB6r5 /1 lock")
    (record,) = lock["reactions"]
    reaction, species, order = _stoichiometry(record, False)
    reaction["rate"] = dict(type="photolysis", units=_units(order))
    return ReactionMechanism.from_dict(
        dict(
            version=1,
            basis="mol/m^3-air",
            species=species,
            reactions=[reaction],
        )
    )


def selected_channel(record, *, close_oxygen=False):
    """Read a released native reaction or convert a locally imported record."""
    if "mechanism" not in record:
        return compile_channel(record, close_oxygen=close_oxygen)
    if record["mechanism"] is None:
        raise ValueError(record["native_issue"])
    if record["requires_closed_oxygen"] and not close_oxygen:
        raise ValueError("requires explicit closed-box O2 (--close-oxygen)")
    mechanism = record["mechanism"]
    (reaction,) = mechanism["reactions"]
    rate = reaction.get("rate")
    if isinstance(rate, dict) and rate.get("type") == "e3sm_ho2no2":
        raise ValueError("falloff requires the original isolated HO2NO2f lock")
    # The released law must still describe the selected source equation.
    # A changed order can keep the same total order and hence the same units.
    expected, species, _ = _stoichiometry(record, close_oxygen)
    if any(reaction[key] != expected[key] for key in ("reactants", "products")):
        raise ValueError("native sides disagree with the source")
    orders = reaction["reactants"] | reaction.get("orders", {})
    if orders != expected["reactants"]:
        raise ValueError("native kinetic orders disagree with the source")
    if mechanism["species"] != species:
        raise ValueError("conflicting molecular identities with the source")
    return reaction, mechanism["species"]


def channel_diagnostic(record, *, close_oxygen=False):
    """Inspect the selected conversion, validating a local singleton."""
    try:
        reaction, _ = selected_channel(record, close_oxygen=close_oxygen)
        if "mechanism" not in record:
            # Conversion to SI can overflow even for a finite source tuple.
            native_mechanism([record], close_oxygen=close_oxygen)
    except ValueError as exc:
        return None, str(exc)
    return reaction, ""


def _local_identity_conflicts(rows):
    """Local declarations identify species within their snapshot only."""
    owners: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rid, row in rows:
        names = row["reactants"].keys() | row["products"].keys()
        declared = row["metadata"].get("elements", {})
        for name in (names - FORMULAS.keys()) & declared.keys():
            if _valid_elements(declared[name]):
                owners[name][row["snapshot"]].append(rid)
    for name, sources in sorted(owners.items()):
        if len(sources) > 1:
            yield dict(
                kind="identity",
                species=name,
                channels=sorted(rid for ids in sources.values() for rid in ids),
                alternatives=[
                    dict(value=sid, channels=ids)
                    for sid, ids in sorted(sources.items())
                ],
            )


def native_mechanism(records, *, close_oxygen=False):
    """Build one validated closed mechanism from a pinned selection."""
    reactions = []
    species: dict[str, dict] = {}
    pathways: dict[tuple, list[dict]] = defaultdict(list)
    owners: dict[str, list[str]] = defaultdict(list)
    conflicts = set()
    errors = []
    records = sorted(records, key=lambda row: row["id"])
    for record in records:
        try:
            reaction, catalog = selected_channel(
                record, close_oxygen=close_oxygen
            )
        except ValueError as error:
            errors.append(f"{record['id']}: {error}")
            continue
        key = (
            tuple(sorted(reaction["reactants"].items())),
            tuple(sorted(reaction["products"].items())),
        )
        pathways[key].append(record)
        reactions.append(reaction)
        for name, properties in catalog.items():
            owners[name].append(record["id"])
            if species.setdefault(name, properties) != properties:
                conflicts.add(name)
    for group in pathways.values():
        if len({row["snapshot"] for row in group}) > 1:
            ids = [row["id"] for row in group]
            errors.append(f"{ids}: overlapping channel, choose one snapshot")
    for name in sorted(conflicts):
        errors.append(
            f"{owners[name]}: conflicting molecular identities for {name}"
        )
    for conflict in _local_identity_conflicts((r["id"], r) for r in records):
        errors.append(
            f"{conflict['channels']}: unverified "
            f"identity {conflict['species']} "
            "across snapshots, verify in one source or rename distinct species"
        )
    if errors:
        raise ValueError("\n".join(errors))
    mechanism = ReactionMechanism.from_dict(
        dict(
            version=1, basis="mol/m^3-air", species=species, reactions=reactions
        )
    )
    mechanism._validate_balances(dict(mechanism.declared_masses))
    return mechanism
