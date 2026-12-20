"""Constant gas inventories and signed external exchange in one CPU box.

For a maintained species i, the external supply is -sum_r S_ir xi_r,
where S is the intact products-minus-reactants matrix and xi the integrated
molar reaction extent per air volume. Only explicitly named gases exchange.
"""

from dataclasses import asdict
from fractions import Fraction
from math import fsum, isfinite
from pathlib import Path
from sys import float_info

import numpy as np

from particula.dynamics.chemistry.catalog.closed_box import (
    BoxInputError,
    IncompatibleBoxInputError,
    _bind_with_report,
    _number,
)
from particula.dynamics.chemistry.catalog.store import _fingerprint
from particula.dynamics.chemistry.process import (
    _DEFAULT_SOLVER,
    ChemistrySolver,
    _integrate_gas_extents,
)


def _ownership(names, prescribed, report):
    if not isinstance(prescribed, (list, tuple)):
        raise IncompatibleBoxInputError(
            "prescribed", "supply a sequence of exact gas names"
        )
    fixed = np.zeros(len(names), dtype=bool)
    for name in prescribed:
        if not isinstance(name, str) or name not in names:
            raise IncompatibleBoxInputError(
                "prescribed", f"expected a bound gas column, got {name!r}"
            )
        index = names.index(name)
        if fixed[index]:
            raise IncompatibleBoxInputError(name, "duplicate reservoir owner")
        if name == "O2" and any(
            row["oxygen"] == "explicit evolving O2"
            for row in report["channels"].values()
        ):
            raise IncompatibleBoxInputError(
                name, "the lock requires explicit evolving O2"
            )
        fixed[index] = True
    return fixed


def _scaled(value, factor):
    """Round derived outputs in binary64, including subnormals and zero."""
    result = float(value) * float(factor)
    if not isfinite(result):
        raise IncompatibleBoxInputError(
            "inventory", "amount outside numeric range"
        )
    return result


def _amount(molar, mass, volume, *, density=None):
    mol = _scaled(molar, volume)
    declared = density is not None
    if not declared:
        density = _scaled(molar, mass)
    # When kg/m³ is subnormal, either intermediate (kg/m³ or box mol)
    # can lose significant digits. Round the full product only once.
    if declared or not molar or abs(density) >= float_info.min:
        kg = _scaled(density, volume)
    else:
        kg = float(
            Fraction(float(molar)) * Fraction(float(mass)) * Fraction(volume)
        )
    return dict(
        mol_m3=float(molar),
        mol=mol,
        kg_m3=float(density),
        kg=kg,
    )


def _initial_inventory(box, initial, volume):
    """Require representable starting species and totals before any trial."""
    amounts = []
    totals: dict[tuple[str, str], list[float]] = {}
    for i, (name, composition) in enumerate(box.bound.mechanism.species):
        column = box.bound.indices[i]
        amount = _amount(
            initial[i],
            box.bound.molar_masses[i],
            volume,
            density=box.gas.concentration[0, column],
        )
        if initial[i] and (not amount["mol"] or not amount["kg"]):
            raise IncompatibleBoxInputError(
                name, "initial box inventory outside numeric range"
            )
        amounts.append(amount)
        for unit in ("mol_m3", "mol"):
            for atom, count in composition:
                terms = totals.setdefault((unit, atom), [])
                terms.append(_scaled(amount[unit], count))
    try:
        for unit in ("kg_m3", "kg"):
            fsum(row[unit] for row in amounts)
        for terms in totals.values():
            fsum(terms)
    except OverflowError as exc:
        raise IncompatibleBoxInputError(
            "inventory", "total outside numeric range"
        ) from exc
    return amounts


def _signed_sum(terms):
    """Allow cancellation across a partial sum beyond binary64 range."""
    try:
        return fsum(terms)
    except OverflowError:
        # Only the final total must fit. A real overflow still raises.
        return float(sum(map(Fraction, terms)))


def _totals(rows, unit, weights):
    """Use the published inventories, retaining the signed residual."""
    start, end, supplied = (
        [
            _scaled(row[field][unit], weight)
            for row, weight in zip(rows.values(), weights, strict=True)
        ]
        for field in ("initial", "final", "replacement")
    )
    residual = _signed_sum(end + [-v for v in start + supplied])
    return dict(
        initial=fsum(start),
        final=fsum(end),
        external=_signed_sum(supplied),
        residual=residual,
    )


def _budget(rows, unit, weights):
    """Sum each scale independently so rounded densities cannot hide flux."""
    return {
        "per_m3": _totals(rows, unit + "_m3", weights),
        "per_box": _totals(rows, unit, weights),
    }


def _role(coefficients, fixed):
    if not any(coefficients):
        return "kinetic modifier"
    if not fixed:
        return "evolving"
    if min(coefficients) >= 0:
        return "product sink"
    if max(coefficients) <= 0:
        return "buffered reactant"
    return "shared reservoir"


def _ledger(box, report, fixed, volume, initial, final, extents):
    bound = box.bound
    species = bound.mechanism.species
    channels = {}
    for rid, reaction, extent in zip(
        report["channels"], bound.mechanism.reactions, extents, strict=True
    ):
        channels[rid] = dict(
            reaction_id=reaction.name,
            extent_mol_m3=float(extent),
            extent_mol=_scaled(extent, volume),
            net=reaction.signed_coefficients(),
            orders=dict(reaction.orders),
        )
    rows = {}
    final_mass = box.gas.concentration[0].copy()
    for i, (name, _) in enumerate(species):
        mass = bound.molar_masses[i]
        column = bound.indices[i]
        coefficients = [row[i] for row in bound.stoichiometry]
        terms = [
            _scaled(x, coeff)
            for x, coeff in zip(extents, coefficients, strict=True)
        ]
        change = _signed_sum(terms)
        exchange = -change if fixed[i] else 0.0
        # Avoid round-tripping an unchanged kg/m³ input through molar units.
        end = (
            initial[i].copy()
            if final[i] == initial[i]["mol_m3"]
            else _amount(final[i], mass, volume)
        )
        final_mass[column] = end["kg_m3"]
        rows[name[4:]] = dict(
            prescribed=bool(fixed[i]),
            role=_role(coefficients, fixed[i]),
            initial=initial[i],
            final=end,
            chemistry=_amount(change, mass, volume),
            replacement=_amount(exchange, mass, volume),
            target_change=_amount(0, 0, volume),
        )
    elements = sorted({atom for _, atoms in species for atom, _ in atoms})
    return dict(
        box=box.to_dict(),
        volume_m3=volume,
        channels=channels,
        species=rows,
        final_kg_m3=final_mass.tolist(),
        mass_kg=_budget(rows, "kg", [1] * len(rows)),
        atoms_mol={
            atom: _budget(
                rows,
                "mol",
                [dict(atoms).get(atom, 0) for _, atoms in species],
            )
            for atom in elements
        },
    )


def run_gas_box(
    *,
    lock_path: str | Path,
    inputs: dict | str | Path,
    volume_m3: float,
    prescribed: tuple[str, ...] | list[str] = (),
    solver: ChemistrySolver = _DEFAULT_SOLVER,
    backend: str = "cpu",
) -> dict:
    """Run a gas-only interval, optionally holding named gases constant.

    Args:
        lock_path: Catalog selection lock with balanced native chemistry.
        inputs: Mapping or file accepted by bind_closed_box, including the
            initial concentrations, provenance and positive duration in s.
        volume_m3: Positive constant represented air volume in m³.
        prescribed: Exact gas column names held at their initial values.
            Other participating gases evolve. The default is closed.
        solver: RK23 with scalar absolute tolerance in mol/m³ for both
            species concentrations and accumulated reaction extents.
        backend: Only "cpu" is supported.

    Returns:
        Detached JSON-compatible report. Species amounts use mol and kg
        per m³ air and per box. Replacement is positive into the gas.
        Target change is zero. Mass and atom budgets cover bound gases
        only. The full final kg/m³ row retains unrelated columns. Derived
        amounts may round to zero at the binary64 underflow limit.

    Raises:
        BoxInputError: Invalid preflight, ownership, volume or controls.
        RuntimeError: Integration failed. No partial result is published.
    """
    if not isinstance(backend, str) or backend != "cpu":
        raise IncompatibleBoxInputError("backend", "requires cpu")
    if not isinstance(solver, ChemistrySolver):
        raise IncompatibleBoxInputError("solver", "expected ChemistrySolver")
    try:
        volume = _number(volume_m3, "volume_m3", positive=True)
        box, report = _bind_with_report(lock_path, inputs)
        bound = box.bound
        if any(not atoms for _, atoms in bound.mechanism.species):
            raise IncompatibleBoxInputError(
                "species", "complete elemental compositions required"
            )
        names = [box.gas.name[i] for i in bound.indices]
        fixed = _ownership(names, prescribed, report)
        initial = (
            box.gas.concentration[0, list(bound.indices)] / bound.molar_masses
        )
        inventory = _initial_inventory(box, initial, volume)
        final, extents, stats = _integrate_gas_extents(
            bound.kinetics(box.environment.temperature[0]),
            initial,
            fixed,
            box.duration_s,
            solver,
        )
        result = _ledger(box, report, fixed, volume, inventory, final, extents)
        result.update(
            format="particula.gas-box-run/1",
            backend=backend,
            solver=asdict(solver),
            statistics=asdict(stats),
        )
        result["sha256"] = _fingerprint(result)
        return result
    except BoxInputError:
        raise
    except (ArithmeticError, ValueError, TypeError) as exc:
        raise IncompatibleBoxInputError("gas box", str(exc)) from exc
