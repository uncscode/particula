"""Inspect MCM v3.3.1 peroxy pools and diagnose one permutation branch.

York complete KPP export, lines 5893–6241 and 7245, also FACSIMILE
line 2284 and Fortran reaction 11215 in the same archive.
See https://mcm.york.ac.uk/MCM/about/archive and Saunders et al. (2003),
section 4.6.5, https://doi.org/10.5194/acp-3-161-2003.
"""

import re
from dataclasses import dataclass
from math import fsum, isfinite
from pathlib import Path
from sys import float_info

from particula.dynamics.chemistry.catalog.store import (
    ChemistryCatalog,
    _fingerprint,
)

# Catalog 1.0.0, complete KPP 1000 alone, default oxygen policy. Covers
# source bytes, importer, membership, row revision and preconversion denial.
C66O2_LOCK = "6063e55fa12531372bd8f7bd8320206ba05f13a628b5848b8d1e3dc325697887"
# Fingerprints of the two entire released snapshot descriptors including ID.
_SUBSET = "5c40c597edfd7be4b09b738205f1101f40bc1d60829c709cec136df30f4aeb93"
_COMPLETE = "eb061258424ad5c175586212e27c16df1fbde21be25389c181079450b50f2b44"
_POOL_LINES = {_SUBSET: "374–391", _COMPLETE: "5893–6241"}
# cm³ molecule⁻¹ s⁻¹, with the dimensionless branching fraction applied once.
_BRANCH = 8.40e-13 * 0.6


def describe_pools(lock, channels):
    """Link each pool input to its snapshot, including in mixed selections."""
    pools = {}
    for sid, manifest in lock["snapshots"].items():
        if manifest["source"] != "mcm" or "id" in manifest:
            continue
        lines = _POOL_LINES.get(_fingerprint(dict(manifest, id=sid)))
        if lines:
            pools[sid] = (lines, set(manifest["RO2"]))
    for row in channels.values():
        sid = row["snapshot"]
        if sid not in pools or "RO2" not in row["signals"]:
            continue
        lines, members = pools[sid]
        tokens = set(re.findall(r"\b\w+\b", row["raw_expression"]))
        row["dependencies"]["ro2_pool"] = dict(
            snapshot=sid,
            kpp_lines=lines,
            member_count=len(members),
            shared_reactants=sorted(members.intersection(row["reactants"])),
            # Compound expressions lack these links in importer version 5.
            constants_mcm_lines={
                key: line
                for key, line in (("K298CH3O2", 66), ("KCH3O2", 69))
                if key in tokens
            },
        )
        row["blockers"]["RO2"] = (
            "supply the contemporaneous total or all snapshot.RO2 members"
        )
        row["blockers"]["partner"] = (
            "resolve partner identities, products and signed transfers"
        )
    if lock["sha256"] == C66O2_LOCK:
        (row,) = channels.values()
        row["dependencies"]["ro2_diagnostic"] = dict(
            reactant="C66O2",
            branch_cm3_per_molecule_s=_BRANCH,
            coefficient="branch * RO2",
            progress="coefficient * C66O2",
        )
        row["unit_evidence"] = ["MCM v3.3.1 KPP 7245, Saunders 2003 §4.6.5"]
        row["dependencies"]["photolysis"] = "absent from isolated branch"
        row["blockers"]["rate_law"] = "diagnostic only, no native law"
        row["blockers"]["atom_residual"] = (
            "trace the missing oxygen atom and reservoir exchange"
        )


@dataclass(frozen=True)
class RO2Diagnostic:
    """Instantaneous source quantities for one box, without a state update.

    Pool in molecule/cm³, coefficient in s⁻¹ and progress in molecule/cm³/s.
    Derivatives are keyed by independent concentration input, in cm³/molecule/s
    and s⁻¹ respectively. In prescribed mode the RO2 column is sensitivity
    to the external total. Only C66O2 is a state variable in that mode.
    The atom residual counts products minus reactants per listed extent.
    """

    pool: float
    coefficient: float
    progress: float
    d_coefficient: dict[str, float]
    d_progress: dict[str, float]
    source_atom_delta: dict[str, float]
    material_blockers: dict[str, str]


def _density(value: int | float) -> int | float:
    if type(value) not in (int, float) or not 0 <= value <= float_info.max:
        raise ValueError("expected a finite nonnegative number density")
    return value


_Concentrations = (
    list[tuple[str, int]]
    | list[tuple[str, float]]
    | tuple[tuple[str, float], ...]
)


def _state(
    concentrations: _Concentrations, expected: set[str]
) -> dict[str, int | float]:
    if not isinstance(concentrations, (list, tuple)):
        raise ValueError("supply a list or tuple of (name, density) pairs")
    state = {}
    for entry in concentrations:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError("expected (name, density) pairs")
        name, value = entry
        if type(name) is not str or name not in expected or name in state:
            raise ValueError(f"unexpected or duplicate concentration: {name!r}")
        state[name] = _density(value)
    missing = expected.difference(state)
    if missing:
        raise ValueError(
            f"missing {len(missing)} densities including {min(missing)}"
        )
    return state


def _product(a: float, b: float) -> float:
    result = a * b
    if not isfinite(result) or (a and b and result < float_info.min):
        raise ValueError("rate or sensitivity outside normal float range")
    return result


def _branch(
    state: dict[str, int | float], prescribed: float | None
) -> tuple[float, float, float, dict[str, float], dict[str, float]]:
    """Apply the product rule at the current stage, including at zero."""
    x = state["C66O2"]
    if prescribed is None:
        try:
            pool = fsum(state.values())
        except OverflowError as exc:
            raise ValueError("RO2 sum overflow") from exc
        dk = dict.fromkeys(state, _BRANCH)
    else:
        # Rounding first can hide a one-molecule deficit above 2**53.
        total = _density(prescribed)
        if total < x:
            raise ValueError("prescribed total must include C66O2")
        pool = float(total)
        dk = {"C66O2": 0.0, "RO2": _BRANCH}
    x = float(x)
    k = _product(_BRANCH, pool)
    dr = {name: _product(slope, x) for name, slope in dk.items()}
    dr["C66O2"] += k
    return pool, k, _product(k, x), dk, dr


def diagnose_c66o2(
    lock_path: str | Path,
    *,
    concentrations: _Concentrations,
    units: str,
    prescribed_ro2: float | None = None,
) -> RO2Diagnostic:
    """Check complete MCM 1000 at a single stage without executing source text.

    Args:
        lock_path: Default singleton selection lock from catalog 1.0.0.
        concentrations: List or tuple of unique (source name, number density)
            pairs at this stage. Supply exactly the snapshot RO2 members for
            a dynamic sum, or just C66O2 with a prescribed total.
        units: "molecule/cm^3" for all densities per air volume.
        prescribed_ro2: Optional contemporaneous total including C66O2.
            All densities must be finite nonnegative Python ints or floats.

    Returns:
        Branch coefficient, progress, derivatives and unresolved material
        budget. No integration or validation of the physical mechanism.

    Raises:
        ValueError: Wrong selection, ownership, units, state or numeric range.
        FileNotFoundError: Missing lock.
    """
    report = ChemistryCatalog(read_only=True).requirements(lock_path=lock_path)
    if report["selection_sha256"] != C66O2_LOCK:
        raise ValueError(
            "expected isolated MCM complete 1000 from catalog 1.0.0"
        )
    if type(units) is not str or units != "molecule/cm^3":
        raise ValueError("supply densities in molecule/cm^3")
    (snapshot,) = report["snapshots"].values()
    expected = set(snapshot["RO2"]) if prescribed_ro2 is None else {"C66O2"}
    state = _state(concentrations, expected)
    rates = _branch(state, prescribed_ro2)
    (row,) = report["channels"].values()
    return RO2Diagnostic(
        *rates,
        source_atom_delta=row["source_atom_delta"],
        material_blockers={
            key: row["blockers"][key] for key in ("atom_residual", "partner")
        },
    )
