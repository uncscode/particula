"""Describe quantities at the catalog, host and native box boundaries."""

import re
from dataclasses import dataclass

from particula.dynamics.chemistry.catalog.native import ALIASES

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
    fixed = row["fixed"]
    lhs, rhs = row["reactants"], row["products"]
    if native:
        lhs, rhs = (
            {name.removeprefix("gas:") for name in native[side]}
            for side in ("reactants", "products")
        )
    for name in sorted(set(lhs) | set(rhs)):
        if name.lower() == "hv" or (
            not native and name in fixed and name not in row["unknown"]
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


def _source_parameters(model):
    """Keep the imported convention separate from any effective host law."""
    concentration, time = model["concentration_unit"], model["time_unit"]
    units = (
        f"({concentration})^(1-order)/{time}"
        if concentration and time
        else None
    )
    for parameter, unit in (
        ("A", units),
        ("C", "K"),
        ("b", "1"),
        ("Tref", "K"),
    ):
        yield Input(
            "source " + parameter,
            unit,
            "raw_rate_model only, verify order and sign",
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
        yield from _source_parameters(row["raw_rate_model"])
    native = row["native_reaction"]
    if native:
        rate = native["rate"]
        for parameter, units, domain in (
            ("A", rate["units"], NONNEGATIVE),
            ("b", "1", "finite"),
            ("Ea_J_per_mol", "J/mol", "finite"),
            ("T_ref_K", "K", POSITIVE),
        ):
            yield Input(
                parameter,
                units,
                "native Arrhenius parameter",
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
        name
        for name in meta.get("fixed_species", ())
        if name != "H2O" and f"C_{name}" in tokens
    }
    units = meta.get("source_rate_units", {}).get("concentration_unit")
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
    if "RO2" in row["signals"]:
        yield Input(
            "RO2 pool",
            None,
            "sum contemporaneous snapshot.RO2 members in host units",
            "derivation",
            "diagnostic",
            evidence=PROVISIONAL,
        )


def _environment(row, tokens):
    meta = row["metadata"]
    native = row["native_reaction"]
    aerosol = row["label"].lower().endswith("_aer") or any(
        t.startswith("HETERO_") for t in tokens
    )
    soap = "yield_basis" in meta
    verified = soap and bool(meta.get("unit_evidence"))
    routine = row["host_routine"]
    adjusted = routine and not routine["forward_rate"]
    yield Input(
        "temperature",
        "K",
        "absolute, fixed per native chemistry interval",
        "user",
        "prescribed",
        range=POSITIVE,
        status="required"
        if native or verified or adjusted or tokens & {"T", "TEMP"}
        else "conditional",
        evidence="host_routine when active"
        if adjusted
        else NATIVE
        if native
        else SOURCE,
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
        dimensions="box, particle, material",
        range=None,
        status="optional" if native else "conditional",
        evidence=NATIVE if native else PROVISIONAL,
    )


def _forcing(row, tokens):
    routine = row["host_routine"]
    adjustment = row["label"] if routine else None
    if row["dependencies"]["photolysis"] in {
        "source diagnostic",
        "host adjustment",
    }:
        yield Input(
            "photolysis frequency",
            "1/s",
            "verify radiation, branch and time mapping",
            "measurement",
            "prescribed",
            dimensions="box, branch",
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
    if row["source_atom_delta"] and row["oxygen"] != "explicit evolving O2":
        yield Input(
            "material exchange",
            None,
            "resolve listed atom residual or correct equation",
            "host",
            "external",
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
        dimensions="bin",
        time_support=STATIC,
    )
    if aging:
        yield Input(
            "aging coefficient",
            meta.get("host_rate_unit"),
            meta["host_rate"],
            "host",
            "prescribed",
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
        yield Input(
            "NOx regime",
            None,
            "host interpolation between low and high yields",
            "host",
            "prescribed",
            range=None,
        )
        yield Input(
            "density scaling",
            None,
            "host production per bin",
            "host",
            "external",
            dimensions="bin",
            range=None,
        )


def channel_inputs(row, consumed):
    """Yield input and derived quantity contracts without supplying values."""
    text = " ".join(
        [
            row["raw_expression"],
            *row["metadata"].get("rate_definitions", {}).values(),
        ]
    )
    tokens = set(re.findall(r"\b[A-Z_]\w*\b", text.upper()))
    yield from _environment(row, tokens)
    yield from _rates(row)
    if "yield_basis" in row["metadata"]:
        yield from _soap(row)
    else:
        yield from _inventory(row, consumed)
        yield from _reservoirs(row, tokens)
        yield from _forcing(row, tokens)
