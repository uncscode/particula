"""Describe quantities at the catalog, host and native box boundaries."""

import re
from dataclasses import dataclass

from particula.dynamics.chemistry.catalog.native import ALIASES
from particula.dynamics.chemistry.catalog.readers import (
    _PREFACTOR_UNITS,
    NUMBER,
    _corroborated_rate_model,
    _valid_rate_units,
    number,
)
from particula.dynamics.chemistry.catalog.reservoir import (
    oxygen_uptake,
)

NONNEGATIVE = "finite >= 0"
POSITIVE = "finite > 0"
HISTORY = "throughout interval"
INITIAL = "initial"
STATIC = "constant"
NATIVE = "native gas contract"
SOURCE = "source fields, verify host interpretation"
PROVISIONAL = "provisional, verify with host"


@dataclass(frozen=True)
class Input:
    """One specification. Only identical requirements share a channel list."""

    quantity: str
    units: str | None
    basis: str
    provider: str
    role: str
    dimensions: str = "box"
    range: str | None = NONNEGATIVE
    time_support: str = HISTORY
    status: str = "required"
    evidence: str = SOURCE
    species: str | None = None


def _inventory(row, consumed):
    """Separate actual native columns from provisional source candidates."""
    native = row["native_reaction"]
    if native:
        lhs, rhs = (
            {name.removeprefix("gas:") for name in native[side]}
            for side in ("reactants", "products")
        )
    else:
        lhs, rhs = row["reactants"], row["products"]
    excess = oxygen_uptake(row)
    if excess:
        yield Input(
            "accept_excess_oxygen",
            None,
            row["reservoir"]["applicability"],
            "user",
            "assumption",
            range="true",
            time_support=STATIC,
            evidence="reservoir.evidence",
        )
    for name in sorted(set(lhs) | set(rhs)):
        if name.lower() == "hv" or (
            not native and name in row["fixed"] and name not in row["unknown"]
        ):
            continue
        if not native and (name in row["unknown"] or name == "M"):
            yield Input(
                "source inventory",
                None,
                "resolve phase, identity or pool",
                "host",
                "external",
                species=name,
                range=None,
                time_support="unknown",
                status="unknown",
                evidence=PROVISIONAL,
            )
            continue
        column = ALIASES.get(name, name)
        role = (
            "evolving"
            if name in lhs or (native and name in consumed)
            else "product"
        )
        args = dict(
            species=column,
            status="required" if native else "conditional",
            evidence=NATIVE if native else "if modeled as an evolving gas",
        )
        yield Input(
            "initial concentration",
            "kg/m^3",
            "gas per air volume",
            "user",
            role,
            time_support=INITIAL,
            range="above maximum net stoichiometric demand in mol/m³"
            if excess and column == "O2"
            else NONNEGATIVE,
            **args,
        )
        yield Input(
            "molar mass",
            "kg/mol",
            "consistent with identities and mass balance",
            "user",
            role,
            dimensions="species",
            range=POSITIVE,
            time_support=STATIC,
            **args,
        )
        yield Input(
            "molar concentration",
            "mol/m^3",
            "gas mass density / molar mass",
            "derivation",
            "diagnostic",
            **args,
        )


def _prefactor(row):
    """Resolve the raw source convention only for a supported order."""
    model = row["raw_rate_model"]
    routine = row["host_routine"]
    if routine and routine["forward_rate"]:
        return None, "host divisor, verify units against the forward rate"
    order = model["order"]
    basis = f"raw_rate_model order {order:g}, verify host interpretation"
    reactants = row["reactants"]
    photons = [name for name in reactants if name.lower() == "hv"]
    if photons and "kinetic_order" not in row["metadata"]:
        # Entry.record sums all terms, including photons, in this case.
        if (
            len(photons) != 1
            or len(reactants) != 2
            or any(value != 1 for value in reactants.values())
        ):
            return None, "hv is a photon, verify material kinetic order"
        order = 1
        basis = "assuming first-order photolysis with hv as a photon, verify A"
    key = model["concentration_unit"], model["time_unit"]
    return _PREFACTOR_UNITS.get(key, {}).get(order), basis


def _source_parameters(row):
    """Keep the imported convention separate from any effective host law."""
    units, basis = _prefactor(row)
    for parameter, unit in (
        ("A", units),
        ("C", "K"),
        ("b", "1"),
        ("Tref", "K"),
    ):
        yield Input(
            "source " + parameter,
            unit,
            basis if parameter == "A" else "raw_rate_model only, verify sign",
            "host",
            "external",
            dimensions="channel",
            range=None,
            time_support=STATIC,
            status="conditional",
            evidence=SOURCE,
        )


def _rates(row):
    if row["raw_rate_model"]:
        yield from _source_parameters(row)
    native = row["native_reaction"]
    if native:
        rate = native["rate"]
        if rate["type"] == "constant":
            parameters = (("k", rate["units"], NONNEGATIVE),)
            basis = "native constant rate coefficient"
        else:
            parameters = (
                ("A", rate["units"], NONNEGATIVE),
                ("b", "1", "finite"),
                ("Ea_J_per_mol", "J/mol", "finite"),
                ("T_ref_K", "K", POSITIVE),
            )
            basis = "native Arrhenius parameter"
        for parameter, units, domain in parameters:
            yield Input(
                parameter,
                units,
                basis,
                "derivation",
                "prescribed",
                dimensions="channel",
                range=domain,
                time_support=STATIC,
                evidence="native_reaction.rate",
            )
        yield Input(
            "rate coefficient",
            rate["units"],
            "native molar mass action",
            "derivation",
            "diagnostic",
            dimensions="box, channel",
            evidence=NATIVE,
        )
    else:
        yield Input(
            "effective rate law",
            None,
            "verify order, parameters and units",
            "host",
            "external",
            dimensions="channel",
            range=None,
            status="conditional"
            if row["family"] == "oxygen_only"
            else "required",
            evidence=PROVISIONAL,
        )
    yield Input(
        "reaction flux",
        "mol/m^3/s" if native else None,
        "extent per air volume" if native else "verify host extent or pool",
        "derivation" if native else "host",
        "diagnostic",
        dimensions="box, channel",
        range=NONNEGATIVE if native else None,
        status="required" if native else "unknown",
        evidence=NATIVE if native else PROVISIONAL,
    )


def _reservoirs(row, tokens):
    meta = row["metadata"]
    orders = meta.get("orders", {})
    extra = orders.keys() - row["reactants"].keys()
    fixed = set(row["fixed"])
    # Brace annotations remain leads in provisional_fixed. Only active
    # concentration references, orders or terms can require a modifier.
    references = {
        reference[2:]
        for reference in row["concentration_references"]
        if reference != "C_H2O"
    }
    source_units = meta.get("source_rate_units")
    units = (
        source_units["concentration_unit"]
        if _valid_rate_units(source_units)
        else None
    )
    if row["oxygen"] == "explicit evolving O2":
        fixed.discard("O2")
        references.discard("O2")
    for name in sorted((fixed | references | extra) - {"M"}):
        yield Input(
            "reservoir concentration" if name in fixed else "kinetic modifier",
            units if name in extra else None,
            "source order only, verify host units"
            if name in extra
            else "verify host concentration basis and ownership",
            "host",
            "prescribed",
            species=name,
            status="required",
            evidence=SOURCE if name in fixed | extra else PROVISIONAL,
        )
        if name in fixed and row["reactants"].get(name, 0) != row[
            "products"
        ].get(name, 0):
            yield Input(
                "reservoir exchange",
                None,
                "signed make-up or removal in host basis",
                "host",
                "external",
                dimensions="box, channel",
                species=name,
                range="finite signed",
            )
    if (
        "M" in extra | tokens
        or "C_M" in tokens
        or "paired_fixed_M" in row["signals"]
        or ("M" in row["reactants"] and "M" in fixed and not row["annotations"])
    ):
        yield Input(
            "collider concentration",
            units if "M" in extra else None,
            "source order only, verify host units"
            if "M" in extra
            else "host number density and efficiencies",
            "host",
            "prescribed",
            species="M",
            evidence=SOURCE if "M" in extra else PROVISIONAL,
        )
    if pool := row["dependencies"].get("ro2_pool"):
        yield Input(
            "RO2 pool",
            "molecule/cm^3",
            f"sum all members of {pool['snapshot']}.RO2 once, including "
            "shared reactants, or prescribe the inclusive total",
            "derivation",
            "diagnostic",
            time_support="each stage",
            evidence="MCM v3.3.1 KPP lines " + pool["kpp_lines"],
        )
    elif "RO2" in row["signals"]:
        yield Input(
            "RO2 pool",
            None,
            "sum contemporaneous snapshot.RO2 members in host units",
            "derivation",
            "diagnostic",
            evidence=PROVISIONAL,
        )


def _temperature_evidence(row, tokens):
    """Identify a required temperature without treating a denial as a law."""
    if row["native_reaction"]:
        return NATIVE
    operator = row["dependencies"].get("operator")
    if operator:
        return operator["temperature"]
    if row["source"] == "cmaq" and "%" in row["equation"]:
        # An unverified special operator can repurpose @, e.g. pressure.
        return None
    routine = row["host_routine"]
    if routine and not routine["forward_rate"]:
        return "host_routine when active"
    model = row["raw_rate_model"]
    if model and (model["C"] or model["b"]):
        return "nonzero C or b in raw_rate_model"
    if row["source"] == "cmaq":
        # References can name a label such as TEMP without reading temperature.
        return _cmaq_temperature(row["raw_expression"])
    pool = row["dependencies"].get("ro2_pool")
    if pool and "KCH3O2" in pool["constants_mcm_lines"]:
        return "KCH3O2 in constants_mcm.f90 line 69"
    if tokens & {"T", "TEMP"}:
        return "explicit source temperature"
    return _operator_temperature(row)


def _cmaq_temperature(expr):
    """Check standard thermal terms, without assigning a host rate law."""
    # CHEMMECH GETCHAR skips inline comments. GETLABEL accepts up to
    # 81 nonblank characters, including punctuation such as @ and ^.
    text = re.sub(r"\{[^}]*\}|\([^)]*\)", " ", expr).strip()
    label = r"(?:\s*[^<>{}()\s]){1,81}\s*"
    # Only capture B and C in types 2–5 and 10. Neither a reference
    # label nor the optional falloff factors establish a thermal term.
    term = rf"{NUMBER}(?:\s*\^\s*({NUMBER}))?(?:\s*@\s*({NUMBER}))?"
    falloff = rf"{term}\s*&\s*{term}(?:\s*&\s*{NUMBER}){{0,2}}"
    reverse = rf"{NUMBER}\s*@\s*({NUMBER})\s*\*\s*E\s*<{label}>"
    match = (
        re.fullmatch(term, text)
        or re.fullmatch(falloff, text)
        or re.fullmatch(reverse, text, re.I)
    )
    if match and any(number(t) for t in match.groups() if t is not None):
        return "CMAQ temperature operator"
    return None


def _operator_temperature(row):
    """Recognize temperature terms in supported source dialects."""
    expr = row["raw_expression"]
    if row["family"] == "falloff" and "M" in row["reactants"]:
        parts = [p.strip() for p in expr.split(",")]
        if len(parts) == 5 and all(re.fullmatch(NUMBER, p) for p in parts):
            return "five-parameter falloff with reactant M"
    return None


def _operator_inputs(operator):
    """Trace conditional conversions separately from intrinsic rate terms."""
    direct = operator["direct_pressure"]
    yield Input(
        "pressure",
        operator["pressure_unit"],
        "active marine branch"
        if "condition" in operator
        else "additional ppmpres factor in PMCAMx type 6"
        if direct
        else "if deriving density or reproducing the host conversion",
        "host",
        "prescribed",
        range=POSITIVE,
        status="required" if direct else "conditional",
        evidence="dependencies.operator",
    )
    if operator["density"]:
        yield Input(
            "collider concentration",
            "molecule/cm^3",
            operator["density"] + ", verify P and T when deriving",
            "host",
            "prescribed",
            species="M",
            range=POSITIVE,
            evidence="dependencies.operator",
        )
    if operator["references"]:
        yield Input(
            "referenced rate",
            operator["reference_unit"],
            "host rate path " + " -> ".join(operator["references"]),
            "host",
            "external",
            dimensions="box, channel",
            range=None,
            evidence="dependencies.operator",
        )
    if "condition" in operator:
        yield Input(
            "daylight",
            "1",
            "LSUNLIGHT",
            "host",
            "prescribed",
            range="boolean",
            evidence=operator["condition"],
        )
        yield Input(
            "marine surface fraction",
            "1",
            "SEAWATER, open water plus surf",
            "host",
            "prescribed",
            range="finite 0 to 1",
            evidence=operator["condition"],
        )


def _environment(row, tokens):
    meta = row["metadata"]
    native = row["native_reaction"]
    aerosol = row["dependencies"].get("heterogeneous")
    soap = "yield_basis" in meta
    verified = soap and bool(meta.get("unit_evidence"))
    temperature = _temperature_evidence(row, tokens)
    operator = row["dependencies"].get("operator")
    yield Input(
        "temperature",
        "K",
        "absolute, fixed per native chemistry interval"
        if native
        else "absolute",
        "user",
        "prescribed",
        range=POSITIVE,
        status="required" if temperature else "conditional",
        evidence=temperature
        or (
            "if deriving density or reproducing the host table"
            if operator and operator["density"]
            else "verify surrounding box needs"
            if operator
            else "verify temperature dependence with host"
        ),
    )
    yield Input(
        "elapsed time",
        ("h" if verified else None) if soap else "s",
        "host exposure" if soap else "box interval",
        "user",
        "prescribed",
        dimensions="scalar",
        time_support="interval",
        evidence=SOURCE if soap else "box scenario",
    )
    if operator:
        yield from _operator_inputs(operator)
    else:
        yield Input(
            "pressure",
            "mb" if verified else "Pa",
            "SOAP conversion" if verified else "box or air density conversion",
            "measurement",
            "prescribed",
            range=POSITIVE,
            status="required"
            if verified and "yield_bins" in meta
            else "conditional",
            evidence=SOURCE
            if verified
            else "if required by container, conversion or host law",
        )
    if not native:
        yield Input(
            "humidity",
            None,
            "check RH scale or water concentration and air basis",
            "measurement",
            "prescribed",
            status="required" if "RH" in tokens else "conditional",
            evidence=PROVISIONAL,
        )
    yield Input(
        "particle state",
        None,
        "verify surface area, composition and uptake"
        if aerosol
        else "partitioning and density for particle mass"
        if soap
        else "no particle terms in native gas law"
        if native
        else "verify host coupling",
        "host",
        "external",
        dimensions="box, host-defined"
        if aerosol
        else "box, particle, material",
        range=None,
        status="optional" if native and not aerosol else "conditional",
        evidence=NATIVE if native and not aerosol else PROVISIONAL,
    )
    if aerosol:
        yield Input(
            "uptake or external host rate",
            None,
            "verify particle surface and material or supply rate provenance",
            "host",
            "external",
            dimensions="box, channel",
            range=None,
            status="conditional" if native else "required",
            evidence=aerosol,
        )


def _forcing(row, tokens):
    routine = row["host_routine"]
    adjustment = row["label"] if routine else None
    link = row["dependencies"].get("primary_photolysis")
    if link:
        parent = link["primary"]
        conflict = "photolysis_scale" in row["blockers"]
        yield Input(
            "primary photolysis frequency",
            "1/s",
            f"measured or modeled J for primary deck row {parent}",
            "measurement",
            "prescribed",
            dimensions="box, channel, branch",
            evidence="metadata.photolysis_link",
        )
        yield Input(
            "photolysis frequency",
            "1/s",
            f"primary J({parent}) times header scale {link['scale']!r}",
            "derivation",
            "diagnostic",
            dimensions="box, channel, branch",
            range=None if conflict else NONNEGATIVE,
            status="unknown" if conflict else "required",
            evidence="metadata.photolysis_link, verify scale and branch",
        )
    elif row["dependencies"]["photolysis"] in {
        "source diagnostic",
        "host adjustment",
    }:
        yield Input(
            "photolysis frequency",
            "1/s",
            "measured or radiation-model J, verify branch and time mapping",
            "measurement",
            "prescribed",
            dimensions="box, channel, branch",
            evidence="host_routine jo1dU when active"
            if routine
            else PROVISIONAL,
        )
    if adjustment in {"uci1", "uci2", "uci3", "uci4", "uci5"}:
        quenching = row["dependencies"]["photolysis"] == "host adjustment"
        for name in ("N2", "O2", "H2O") if quenching else ("H2O",):
            yield Input(
                "host adjustment concentration",
                "#/cm^3",
                "host invariant number density",
                "host",
                "prescribed",
                species=name,
                evidence="host_routine when active",
            )
    elif adjustment == "uci6":
        yield Input(
            "collider concentration",
            "#/cm^3",
            "air number density m",
            "host",
            "prescribed",
            species="M",
            evidence="host_routine when active",
        )
    elif routine and routine["forward_rate"]:
        yield Input(
            "forward rate",
            None,
            f"host rxt field {routine['forward_rate']}",
            "host",
            "external",
            dimensions="box, channel",
            range=None,
            evidence="host_routine when active",
        )
    if tokens & {"H2O", "C_H2O"} and "H2O" not in row["fixed"]:
        yield Input(
            "water concentration",
            None,
            "verify expression and air basis",
            "host",
            "prescribed",
            species="H2O",
            evidence=PROVISIONAL,
        )
    if (
        row["source_atom_delta"]
        and row["oxygen"] != "explicit evolving O2"
        and "reservoir" not in row
        and "correction" not in row
    ):
        yield Input(
            "material exchange",
            None,
            "resolve listed atom residual or correct equation",
            "host",
            "external",
            dimensions="box, channel",
            range="finite signed",
            status="conditional",
            evidence="source_atom_delta, atoms per listed extent",
        )


def _soap(row):
    meta = row["metadata"]
    # SOAP stores the precursor then the oxidant in its original equation.
    # Sorted JSON keys do not retain that order.
    aging = meta.get("kind") == "aging"
    oxidant = (
        meta["oxidant"]
        if aging
        else row["equation"].split(" ->")[0].split(" + ")[1]
    )
    ppm = "ppm" if meta.get("unit_evidence") else None
    yield Input(
        "oxidant",
        ppm,
        "host mixing ratio",
        "host",
        "prescribed",
        species=oxidant,
    )
    bins = set(meta.get("product_bins", row["products"]))
    for name in sorted((row["reactants"].keys() | bins) - {oxidant}):
        yield Input(
            "bin or precursor inventory",
            ppm,
            "host mixing ratio",
            "user",
            "product" if name in bins else "evolving",
            species=name,
            time_support=INITIAL,
        )
    yield Input(
        "yield",
        meta.get("yield_unit"),
        meta["yield_basis"],
        "host",
        "prescribed",
        dimensions="channel, bin",
        time_support=STATIC,
    )
    if aging:
        yield Input(
            "aging coefficient",
            meta.get("host_rate_unit"),
            meta["host_rate"],
            "host",
            "prescribed",
            dimensions="box, channel",
        )
    else:
        yield Input(
            "precursor prefactor",
            meta.get("prefactor_unit"),
            "source expression",
            "host",
            "prescribed",
            dimensions="channel",
            time_support=STATIC,
        )
        yield Input(
            "activation temperature",
            meta.get("activation_temperature_unit"),
            "source expression",
            "host",
            "prescribed",
            dimensions="channel",
            time_support=STATIC,
            range="finite",
        )
        if "nox_interpolation" in row["blockers"]:
            yield Input(
                "NOx regime",
                None,
                "host interpolation between low and high yields",
                "host",
                "prescribed",
                range=None,
            )
        if "density_scaling" in row["blockers"]:
            yield Input(
                "density scaling",
                None,
                "host production per bin",
                "host",
                "external",
                dimensions="bin",
                range=None,
            )


def photolysis_inputs(reaction):
    """Describe the isolated box with supplied J, apart from raw deck facts."""
    yield from _inventory({"native_reaction": reaction.to_dict()}, ())
    for quantity, units, basis in (
        ("temperature", "K", "absolute, fixed per native chemistry interval"),
        ("pressure", "Pa", "total air pressure for the box"),
        ("elapsed time", "s", "box interval"),
    ):
        yield Input(
            quantity,
            units,
            basis,
            "user",
            "prescribed",
            range=POSITIVE,
            dimensions="scalar" if quantity == "elapsed time" else "box",
            time_support="interval" if quantity == "elapsed time" else STATIC,
            evidence="chem bind with supplied J",
        )
    yield Input(
        "photolysis frequency",
        "1/s",
        "measured or modeled J including branching, replaces the host rate law",
        "user",
        "prescribed",
        dimensions="box, channel, branch",
        evidence="inputs.photolysis, branching_included=true, elapsed times_s",
    )
    yield Input(
        "reaction flux",
        "mol/m^3/s",
        "J times NO2 molar concentration per air volume",
        "derivation",
        "diagnostic",
        dimensions="box, channel",
        evidence=NATIVE,
    )


def _eam_conditions(evidence):
    """Share the domain of the two EAM box comparisons."""
    for quantity, units, basis, domain in (
        ("temperature", "K", "absolute", "220 to 320"),
        ("pressure", "Pa", "total air", "100 to 1e7"),
        ("elapsed time", "s", "box interval", POSITIVE),
    ):
        yield Input(
            quantity,
            units,
            basis,
            "user",
            "prescribed",
            range=domain,
            dimensions="scalar" if quantity == "elapsed time" else "box",
            time_support="interval",
            evidence=evidence,
        )


def ho2_self_inputs(reaction):
    """Describe the isolated water-enhanced channel, including O2."""
    yield from _inventory({"native_reaction": reaction.to_dict()}, ())
    yield from _eam_conditions("inputs.ho2_self")
    yield Input(
        "water_molecules_cm3",
        "molecule/cm^3",
        "water vapor",
        "user",
        "prescribed",
        species="H2O",
        time_support=STATIC,
        range="0 to total air number density",
        evidence="inputs.ho2_self",
    )
    yield Input(
        "oxygen",
        None,
        "explicit O2 production",
        "user",
        "assumption",
        range="evolving",
        time_support=STATIC,
        evidence="inputs.ho2_self",
    )


def falloff_inputs(reaction):
    """Describe the opt-in isolated EAM box separately from generic export."""
    yield from _inventory({"native_reaction": reaction.to_dict()}, ())
    yield from _eam_conditions("inputs.falloff=e3sm_ho2no2")
    for quantity, units, basis in (
        ("air number density", "molecule/cm^3", "P/(kB T), host kB"),
        ("effective coefficient", "m^3/mol/s", "includes collider once"),
        ("reaction flux", "mol/m^3/s", "coefficient times [NO2][HO2]"),
    ):
        yield Input(
            quantity,
            units,
            basis,
            "derivation",
            "diagnostic",
            evidence="E3SM v3.0.0 EAM reaction 54",
        )


def _ro2_inputs():
    """Separate diagnostic source quantities from native gas inputs."""
    for quantity, basis, provider, role, status in (
        (
            "C66O2",
            "once, also part of the pool",
            "user",
            "evolving",
            "required",
        ),
        (
            "RO2 members",
            "every other snapshot.RO2 member when dynamic",
            "user",
            "evolving",
            "conditional",
        ),
        (
            "prescribed RO2",
            "inclusive total instead of dynamic sum",
            "user",
            "prescribed",
            "conditional",
        ),
    ):
        yield Input(
            quantity,
            "molecule/cm^3",
            basis,
            provider,
            role,
            dimensions="box, member" if quantity == "RO2 members" else "box",
            time_support="each stage",
            status=status,
            evidence="diagnose_c66o2",
        )
    for name, units, basis in (
        ("rate coefficient", "1/s", "branch times pool"),
        ("reaction flux", "molecule/cm^3/s", "coefficient times C66O2"),
    ):
        yield Input(
            name,
            units,
            basis,
            "derivation",
            "diagnostic",
            time_support="each stage",
            evidence="diagnose_c66o2",
        )


def channel_inputs(row, consumed):
    """Yield input and derived quantity contracts without supplying values."""
    # Retain the original evidence in the report but use only safe fields
    # to infer parameter units and temperature dependencies.
    if not _corroborated_rate_model(
        row["raw_rate_model"],
        row["raw_kinetics"],
        row["reactants"],
        row["metadata"],
    ):
        row = dict(row, raw_rate_model=None)
    text = " ".join(
        [
            row["raw_expression"],
            *row["metadata"].get("rate_definitions", {}).values(),
        ]
    )
    tokens = set(re.findall(r"\b[A-Z_]\w*\b", text.upper()))
    if "ro2_diagnostic" in row["dependencies"]:
        yield from _ro2_inputs()
    else:
        yield from _environment(row, tokens)
        yield from _rates(row)
    if "yield_basis" in row["metadata"]:
        yield from _soap(row)
    else:
        yield from _inventory(row, consumed)
        yield from _reservoirs(row, tokens)
        yield from _forcing(row, tokens)
