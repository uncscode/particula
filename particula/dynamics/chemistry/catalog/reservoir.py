"""Bind reviewed omitted gas terms to immutable catalog source evidence.

A declaration specifies molecules per reaction event and kinetic order.
The study separately owns concentrations and external exchange.
"""

from dataclasses import dataclass

from particula.dynamics.chemistry.binding import CH4_OH_SOURCE

RESERVOIR_LOCK_FORMAT = "particula.gas-reservoir-selection/1"
MATERIAL_ISSUE = "source equation requires an external material budget"


@dataclass(frozen=True)
class GasTerm:
    """An omitted material term. Positive coefficients denote production."""

    species: str
    elements: tuple[tuple[str, int], ...]
    stoichiometry: int
    kinetic_order: int
    evidence: tuple[str, ...]
    applicability: str | None = None

    def declaration(self):
        """Return detached, JSON-compatible science for a selection lock."""
        result = dict(
            species=self.species,
            elements=dict(self.elements),
            stoichiometry=self.stoichiometry,
            kinetic_order=self.kinetic_order,
            evidence=list(self.evidence),
        )
        if self.applicability is not None:
            result["applicability"] = self.applicability
        return result


# Fingerprint each full catalog 1.0.0 row and snapshot manifest separately.
CH4_OH_ID = (
    CH4_OH_SOURCE.removesuffix("/CH4_OH") + ":catalog@"
    "c1b2d4dc00cb0cce22bda86b5be72a890f7afaffabcf08141c16ad2c5f519557/CH4_OH"
)
_REVIEWED = {
    CH4_OH_ID: (
        "c79ea457902c942164d68c885c49dbc9e9672fe525647d549f650555e76f0c06",
        "0647aea4d90b667c957d80061284a5d7d9849c4a1236ad08bd2e7c8e70f4572d",
        GasTerm(
            species="O2",
            elements=(("O", 2),),
            stoichiometry=-1,
            kinetic_order=0,
            evidence=(
                "WACCM CH4_OH https://github.com/ESCOMP/CAM/blob/"
                "405a3f21446439d8f952660f0300332d9b860279/src/chemistry/"
                "pp_waccm_tsmlt_mam4/chem_mech.in#L900",
                "Jacob, Introduction to Atmospheric Chemistry, "
                "11.3.3 R5 and R16 https://projects.iq.harvard.edu/files/"
                "acmg/files/intro_atmo_chem_bookchap11.pdf#page=11",
            ),
            applicability=(
                "Excess O2 throughout. Rapid CH3 + O2 addition to CH3O2 "
                "is lumped into CH4 + OH. No oxygen-limited kinetics."
            ),
        ),
    ),
    # MCM 3.3.1 complete KPP line 6259.
    "mcm:complete@"
    "84058353bc3a520f2b3ab1be8e6e3ea8a67218fffa20a2a7cff8f5f53c9ab278"
    ":catalog@"
    "49b25aa46ff7029740a29653afae77d84171bad6e9a48ef78784e8af5cad57ec/14": (
        "fcef69bad8e827608eb0f091165fbc2111dbbc16806f5e9347f72027c9ecc0a0",
        "3efb19dd668507c86f9879b14c3cff7a2693b45ec22cf2c0cfb8082d30a54ebb",
        GasTerm(
            species="O2",
            elements=(("O", 2),),
            stoichiometry=1,
            kinetic_order=0,
            evidence=(
                "https://iupac-aeris.ipsl.fr/datasheets/pdf/HOx13.pdf",
                "WACCM OH_O3 https://github.com/ESCOMP/CAM/blob/"
                "405a3f21446439d8f952660f0300332d9b860279/src/chemistry/"
                "pp_waccm_tsmlt_mam4/chem_mech.in#L761",
            ),
        ),
    ),
}


def reviewed_term(record, manifest):
    """Match exact released evidence, never a formula or an atom deficit."""
    from particula.dynamics.chemistry.catalog.store import _fingerprint

    match = _REVIEWED.get(record["id"])
    if match is None:
        return None
    row_hash, snapshot_hash, term = match
    if (
        _fingerprint(record) != row_hash
        or _fingerprint(manifest) != snapshot_hash
    ):
        raise ValueError(
            "reservoir source record or provenance differs from release"
        )
    # A reviewed material term cannot replace a missing source law or
    # override a different conversion policy, even with cached kinetics.
    if (
        record["reason"]
        or record["native_issue"] != MATERIAL_ISSUE
        or record["requires_closed_oxygen"]
        or record["kinetics"] is None
    ):
        return None
    # The first export diagnostic can hide other source dependencies.
    # Inspect the unmodified channel, then check the proposed conversion
    # before offering the term, including when loading an offline lock.
    from particula.dynamics.chemistry.catalog.native import _reservoir_mechanism
    from particula.dynamics.chemistry.catalog.requirements import (
        _material_only,
    )

    if not _material_only(record, manifest):
        return None
    try:
        _reservoir_mechanism(record, term)
    except (ValueError, OverflowError):
        return None
    return term


def discovery(record, manifest):
    """Describe opt-in and required inputs without choosing an owner."""
    term = reviewed_term(record, manifest)
    if term is None:
        return {}
    name = term.species
    extra = ""
    if record["id"] == CH4_OH_ID:
        extra = (
            " Export a lock and set inputs.accept_excess_oxygen=true in "
            "bind_closed_box. Start with O2 above min(CH4, OH) in mol/m³. "
            "Keep CH4 and OH evolving and all O2 targets positive."
        )
    return dict(
        reservoir_option=dict(
            declaration=term.declaration(),
            selection=f"select this channel alone with --reservoir {name}",
            inputs=f"provide {name} initial concentration, molar mass and "
            "saturation ratio. Evolve it or use GasChemistry prescribed "
            "or forcing.targets." + extra,
        )
    )


def select_term(lock, name):
    """Require one eligible channel and one unambiguous material policy."""
    if lock["close_oxygen"] is not False or len(lock["reactions"]) != 1:
        raise ValueError(
            "reservoir requires an isolated channel without --close-oxygen"
        )
    (record,) = lock["reactions"]
    term = reviewed_term(record, lock["snapshots"][record["snapshot"]])
    if term is None or not isinstance(name, str) or name != term.species:
        raise ValueError("no reviewed reservoir for this selection and gas")
    return term


def locked_term(lock):
    """Recompute the scientific declaration even for a rechecksummed lock."""
    from particula.dynamics.chemistry.catalog.store import _json

    if lock["format"] != RESERVOIR_LOCK_FORMAT:
        if "reservoir" in lock:
            raise ValueError("unexpected reservoir in ordinary selection")
        return None
    if (
        set(lock)
        != {
            "format",
            "snapshots",
            "reactions",
            "close_oxygen",
            "reservoir",
            "sha256",
        }
        or not isinstance(lock["reactions"], list)
        or not isinstance(lock["snapshots"], dict)
        or len(lock["snapshots"]) != 1
    ):
        raise ValueError("invalid reservoir selection")
    declaration = lock.get("reservoir")
    if not isinstance(declaration, dict):
        raise ValueError("missing reservoir declaration")
    try:
        term = select_term(lock, declaration.get("species"))
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid reservoir source record") from exc
    if _json(declaration) != _json(term.declaration()):
        raise ValueError("reservoir differs from reviewed declaration")
    return term
