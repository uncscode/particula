"""Screen source evidence independently of the first export diagnostic.

These checks inspect listed terms and provisional dependencies only. The
offline catalog assessment shares the same screen and pinned source notes.
"""

import re
from collections import defaultdict
from fractions import Fraction
from math import inf

from particula.dynamics.chemistry.catalog.native import (
    ALIASES,
    FORMULAS,
    _elements,
    _fixed_columns,
    _valid_elements,
)
from particula.dynamics.chemistry.catalog.readers import (
    _corroborated_rate_model,
    _valid_kinetics,
    _valid_rate_metadata,
)

# The first diagnostic suggests an owner. Independent source
# screens below can identify simultaneous obstacles even on a different path.
ROUTES = {
    "source equation requires an external material budget": (
        "budget",
        "host scientist",
        "trace omitted pools and signed exchanges",
    ),
    "requires source rate expression or forcing": (
        "expression",
        "kineticist",
        "resolve operators, pools and forcing",
    ),
    "requires a source photolysis frequency": (
        "photolysis",
        "radiation scientist",
        "map branch J and verify budgets",
    ),
    "unmapped molecular identity": (
        "identity",
        "curator",
        "verify species or define lumped pool",
    ),
    "requires CAMx compound or host-defined rate": (
        "CAMx rate",
        "host developer",
        "match deck type to rate routine",
    ),
    "requires host kinetic orders or fixed reservoirs": (
        "orders",
        "host scientist",
        "reconcile orders and fixed inventory",
    ),
    "requires a different reaction order or an open budget": (
        "open",
        "host scientist",
        "recover missing side or document boundary",
    ),
    "requires CMAQ special rate operator": (
        "CMAQ rate",
        "host developer",
        "recover operator and dependencies",
    ),
    "requires a prescribed reservoir": (
        "reservoir",
        "box owner",
        "supply reservoir history and exchange",
    ),
    "requires fractional or diagnostic stoichiometry": (
        "yield",
        "host scientist",
        "establish yield basis and conservation",
    ),
    "requires source falloff or compound rate law": (
        "falloff",
        "kineticist",
        "recover host law and collider dependencies",
    ),
    "requires a host-defined rate routine": (
        "routine",
        "host developer",
        "trace source routine and input units",
    ),
    "requires matching CAMx stoichiometry listing": (
        "listing",
        "curator",
        "obtain matching numbered stoichiometry",
    ),
    "requires SOAP bin inventory and prescribed OH exposure": (
        "aging",
        "aerosol scientist",
        "resolve bins, host rate and OH history",
    ),
    "requires prescribed oxidants and NOx-dependent SOAP yields": (
        "SOAP",
        "aerosol scientist",
        "supply oxidants, yields and density map",
    ),
    "requires review of implicit species in KPP annotation": (
        "annotation",
        "curator",
        "resolve implicit species against host",
    ),
}
EXCHANGE = (
    "Convert signed molecular tendencies from verified host units to "
    "mol/m³/s using density and the dry or moist air basis as needed. "
    "Preserve explicit lumped bases. Native gas columns use kg/m³."
)
FAMILY_INPUTS = {
    "default": (
        "Box owner supplies gas kg/m³, masses kg/mol and measured or "
        "prescribed T (K)."
    ),
    "oxygen_only": (
        "Box owner justifies closure and supplies evolving O2 (kg/m³) "
        "with the other gas columns."
    ),
    "budget": "Host scientist traces source and boundary terms. " + EXCHANGE,
    "open": "Curator recovers missing sides from host equations. " + EXCHANGE,
    "expression": (
        "Kineticist checks companion definitions and pool concentrations "
        "in the source rate basis."
    ),
    "photolysis": (
        "Check for a diagnostic conflict first. For confirmed branches "
        "obtain J (1/s) from a measurement or radiation model."
    ),
    "identity": (
        "Curator checks species, kg/mol or host pool basis. For paired M "
        "verify collider concentration and kinetics with the host."
    ),
    "CAMx rate": (
        "Match deck type and concentration/time units to the host rate "
        "routine. Check each parameter there."
    ),
    "orders": (
        "Host scientist maps kinetic orders to the rate deck and supplies "
        "fixed concentrations in its units."
    ),
    "CMAQ rate": (
        "Recover operator, referenced rates and dimensions from the CMAQ "
        "mechanism and driver."
    ),
    "reservoir": (
        "Box owner supplies measured or modeled fixed concentrations in "
        "verified host units and tracks replenishment or removal. "
    )
    + EXCHANGE,
    "yield": (
        "Host scientist checks product coefficients against source "
        "molecular, carbon or mass yields."
    ),
    "falloff": (
        "Recover the host pressure law, efficiencies and collider number "
        "density [M] in source units. "
        "Derive density from measured T (K) and pressure (Pa) where "
        "justified."
    ),
    "routine": (
        "Host developer verifies arguments, output units and reference "
        "tendencies against the source routine."
    ),
    "listing": (
        "Curator matches numbered stoichiometry and switches to the deck. "
        "Deck units cannot identify species."
    ),
    "aging": (
        "Host supplies bin inventory, OH (ppm), exposure (h) and aging "
        "coefficient (1/ppm/h). Check yield basis."
    ),
    "SOAP": (
        "Host supplies precursor and oxidant profiles, NOx interpolation "
        "and density scaling for raw ppm/ppm yields."
    ),
    "annotation": (
        "Curator verifies KPP comments against active equations, fixed "
        "fields and host concentration units."
    ),
}

# Curated comments apply only to this catalog snapshot. The assessment
# neither downloads the mechanism nor evaluates the adjustments.
E3SM_SNAPSHOT = (
    "e3sm:chemUCI-Linoz-v3@"
    "79287857e06646c5359ef65103296085845bd1c1e44a291627508dbee24e2b23"
    ":catalog@22157d9d64456a6f279f4bcd39f4680724fa2a9436ffa3839d3bafd32f04e018"
)
E3SM_MECHANISM = {
    "url": (
        "https://raw.githubusercontent.com/E3SM-Project/E3SM/v3.0.0/"
        "components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/chem_mech.in"
    ),
    "sha256": (
        "88b6ede893374e17da718e56d1cc8f2a0b20e1dec1e6c0a611d184bab6e37514"
    ),
}
QUENCHING = "J(jo1d) scaling and quenching by N2, O2 and H2O"
DIVISION = "forward rate divided by the listed quantity"
E3SM_COMMENTS = {
    "uci1": ("174, 177-182", QUENCHING + " with conflicting temperature signs"),
    "uci2": ("177-182", QUENCHING),
    "uci3": ("177-182", QUENCHING),
    "uci4": ("199", "water enhancement"),
    "uci5": ("201", "water enhancement"),
    "uci6": ("213-215", "custom coefficients in llnl_O1D_to_2OH_adj.F90"),
    "uci7": ("221", DIVISION),
    "uci8": ("223", DIVISION),
    "uci9": ("225", DIVISION),
}


def _paired_collider(record):
    """Only cancel an identical bare fixed M in the listed atom ledger."""
    meta = record["metadata"]
    return (
        "M" in meta.get("fixed_species", [])
        and "M" not in meta.get("elements", {})
        and not meta.get("annotated_equation")
        and "{" not in record["equation"]
        and record["reactants"].get("M", 0) > 0
        and record["reactants"]["M"] == record["products"].get("M")
    )


def _residual(value):
    """Preserve overflow for the per-channel diagnostic."""
    try:
        return float(value)
    except OverflowError:
        return inf if value > 0 else -inf


def _material(record, paired):
    """Signed atoms per source extent, excluding photons, before closure."""
    meta = record["metadata"]
    declared = meta.get("elements", {})
    unknown = set()
    # Accumulate the parsed decimal strings exactly, even when large terms
    # cancel around a much smaller residual. The caller's decimal context
    # must not change the source ledger.
    delta: defaultdict[str, int | Fraction] = defaultdict(int)
    sides = record["reactants"], record["products"]
    for sign, side in zip((-1, 1), sides, strict=True):
        for name, n in side.items():
            if name.lower() == "hv" or (name == "M" and paired):
                continue
            atoms = declared.get(name)
            if name not in declared and name in FORMULAS:
                atoms = _elements(name)
            if not _valid_elements(atoms):
                unknown.add(name)
                continue
            # Most source terms have unit stoichiometry. Integer atom
            # counts stay exact and promote to Fraction on the first
            # fractional contribution, regardless of term order.
            if type(n) in (int, float) and n == 1:
                coefficient = sign
            else:
                coefficient = sign * Fraction(str(n))
            for atom, count in atoms.items():
                delta[atom] += coefficient * count
    # Bin yields do not describe a closed molecular product side.
    if unknown or not all(sides) or "yield_basis" in meta:
        return sorted(unknown), None
    return [], {k: _residual(v) for k, v in delta.items() if v}


def _input_evidence(record):
    """Retain deck and SOAP inputs even without a simple rate model."""
    meta = record["metadata"]
    sources = []
    valid_meta = _valid_rate_metadata(meta)
    if _corroborated_rate_model(
        record.get("rate_model"), record["kinetics"], record["reactants"], meta
    ):
        sources.append("raw_rate_model")
    inputs = {}
    if (valid_meta and "source_rate_units" in meta) or "yield_unit" in meta:
        inputs = meta
        sources.append("input_metadata")
    return dict(
        input_metadata=inputs,
        unit_evidence=sources or ["unknown, verify with host"],
    )


def _rate_review(record, text, digest=None):
    """Flag ambiguous source evidence without changing the pinned denial."""
    if (
        record["source"] == "e3sm"
        and (
            record.get("snapshot") == E3SM_SNAPSHOT
            or digest == E3SM_MECHANISM["sha256"]
        )
        and record["label"] in E3SM_COMMENTS
    ):
        lines, note = E3SM_COMMENTS[record["label"]]
        return {
            "host_adjustment": dict(
                **E3SM_MECHANISM, comment_lines=lines, comment=note
            )
        }
    kinetics = record["kinetics"]
    if not _valid_kinetics(kinetics):
        return {}
    designation = record["metadata"].get("deck_photolysis")
    photo = record[
        "native_issue"
    ] == "requires a source photolysis frequency" or designation in {
        "primary",
        "secondary",
    }
    if record["source"] in {"camx", "pmcamx"} and kinetics[0] == 0:
        return {
            "zero_deck_prefactor": (
                "photolysis placeholder" if photo else "unresolved host meaning"
            )
        }
    # The KPP reader also matches hv embedded in a species name (HVMK).
    equation = record["equation"]
    if (
        photo
        and record["source"] == "mcm"
        and "hv" in equation.lower()
        and not re.search(r"\bhv\b", equation, re.I)
        and not re.search(r"\bJ\s*\(", text, re.I)
        and kinetics[0] > 0
    ):
        return {
            "photolysis_conflict": "unresolved numeric rate without hv or J"
        }
    return {}


def _screen(record, *, digest=None):
    """Scan explicit dependencies without evaluating or repairing a rate."""
    meta = record["metadata"]
    lhs, rhs = record["reactants"], record["products"]
    orders = meta.get("orders")
    paired = _paired_collider(record)
    unknown, delta = _material(record, paired)
    definitions = meta.get("rate_definitions", {})
    text = " ".join([record["expression"], *definitions.values()])
    tokens = set(re.findall(r"\b[A-Za-z_]\w*\b", text))
    declared = set(meta.get("fixed_species", []))
    # Retain the term spelling for the source inventory and exchange ledger.
    columns = _fixed_columns(record)
    fixed = {
        name
        for name in lhs.keys() | rhs.keys() | tokens
        if ALIASES.get(name, name) in columns
    }
    annotations = re.findall(r"\{[^{}]*\}", record["equation"])
    candidates = declared & set(re.findall(r"\b\w+\b", " ".join(annotations)))
    references = {
        name
        for name in (t[2:] for t in tokens if t.startswith("C_"))
        if ALIASES.get(name, name) in columns
    }
    review = _rate_review(record, text, digest)
    flags = {
        "missing_side": not lhs or (not rhs and not meta.get("product_bins")),
        "unmapped": bool(unknown),
        "atom_residual": bool(delta),
        "fractional_or_signed": any(
            n <= 0 or not float(n).is_integer()
            for side in (lhs, rhs)
            for n in side.values()
        ),
        "annotation": bool(annotations),
        "host_orders": orders is not None and orders != lhs,
        "RO2": "RO2" in tokens
        or (
            record.get("source") == "mcm"
            and bool(re.search(r"\bRO2\b", text, re.I))
        ),
        "fixed": bool(fixed),
        "paired_fixed_M": paired,
        "bin_yield": "yield_basis" in meta,
        "rate_definitions": bool(definitions),
        "no_simple_rate": record["kinetics"] is None,
    }
    return dict(
        signals=sorted({k for k, v in flags.items() if v} | review.keys()),
        raw_rate_model=record.get("rate_model"),
        rate_review=review,
        raw_expression=record["expression"],
        annotations=annotations,
        provisional_fixed=sorted(candidates | references),
        concentration_references=sorted(f"C_{name}" for name in references),
        unknown=unknown,
        source_atom_delta=delta,
        fixed=sorted(fixed),
        orders=orders,
        rate_definitions=sorted(definitions),
        **_input_evidence(record),
    )
