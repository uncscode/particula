"""Constant gas inventories and signed external exchange in one CPU box.

For a maintained species i, the external supply is -sum_r S_ir xi_r,
where S is the intact products-minus-reactants matrix and xi the integrated
molar reaction extent per air volume. Only explicitly named gases exchange.
"""

from dataclasses import asdict
from math import fsum, isfinite
from pathlib import Path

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
    result = float(value) * float(factor)
    if not isfinite(result) or (value != 0 and factor != 0 and result == 0):
        raise IncompatibleBoxInputError(
            "inventory", "amount outside numeric range"
        )
    return result


def _amount(molar, density, volume):
    return dict(
        mol_m3=float(molar),
        mol=_scaled(molar, volume),
        kg_m3=float(density),
        kg=_scaled(density, volume),
    )


def _budget(rows, unit, weights, volume):
    """Use the published inventories, retaining the signed residual."""
    start, end, supplied = (
        [
            _scaled(row[field][unit], weight)
            for row, weight in zip(rows.values(), weights, strict=True)
        ]
        for field in ("initial", "final", "replacement")
    )
    residual = fsum(end + [-v for v in start + supplied])
    totals = dict(
        initial=fsum(start),
        final=fsum(end),
        external=fsum(supplied),
        residual=residual,
    )
    return {
        "per_m3": totals,
        "per_box": {k: _scaled(v, volume) for k, v in totals.items()},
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
        change = fsum(
            _scaled(x, coeff)
            for x, coeff in zip(extents, coefficients, strict=True)
        )
        exchange = -change if fixed[i] else 0.0
        # Avoid round-tripping an unchanged kg/m³ input through molar units.
        if final[i] != initial[i]:
            final_mass[column] = _scaled(final[i], mass)
        rows[name[4:]] = dict(
            prescribed=bool(fixed[i]),
            role=_role(coefficients, fixed[i]),
            initial=_amount(
                initial[i], box.gas.concentration[0, column], volume
            ),
            final=_amount(final[i], final_mass[column], volume),
            chemistry=_amount(change, _scaled(change, mass), volume),
            replacement=_amount(exchange, _scaled(exchange, mass), volume),
            target_change=_amount(0, 0, volume),
        )
    elements = sorted({atom for _, atoms in species for atom, _ in atoms})
    return dict(
        box=box.to_dict(),
        volume_m3=volume,
        channels=channels,
        species=rows,
        final_kg_m3=final_mass.tolist(),
        mass_kg=_budget(rows, "kg_m3", [1] * len(rows), volume),
        atoms_mol={
            atom: _budget(
                rows,
                "mol_m3",
                [dict(atoms).get(atom, 0) for _, atoms in species],
                volume,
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
        only. The full final kg/m³ row retains unrelated columns.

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
        final, extents, stats = _integrate_gas_extents(
            bound.kinetics(box.environment.temperature[0]),
            initial,
            fixed,
            box.duration_s,
            solver,
        )
        result = _ledger(box, report, fixed, volume, initial, final, extents)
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
