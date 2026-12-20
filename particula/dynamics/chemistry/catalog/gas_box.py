"""Prescribed gas inventories and signed external exchange in one CPU box.

For a maintained species i, the chemical replacement is -sum_r S_ir xi_r,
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
    _fields,
    _number,
)
from particula.dynamics.chemistry.catalog.gas_forcing import _read_forcing
from particula.dynamics.chemistry.catalog.store import _fingerprint
from particula.dynamics.chemistry.process import (
    _DEFAULT_SOLVER,
    ChemistrySolver,
    _integrate_gas_extents,
)


def _ownership(names, prescribed, report, targets):
    if not isinstance(prescribed, (list, tuple)):
        raise IncompatibleBoxInputError(
            "prescribed", "supply a sequence of exact gas names"
        )
    fixed = np.zeros(len(names), dtype=bool)
    for name in (*prescribed, *targets):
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
    if isinstance(value, Fraction):
        # A target shift can be subnormal per m³ but normal per box.
        result = float(value * Fraction(float(factor)))
    else:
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
    start, end, supplied, baseline = (
        [
            _scaled(row[field][unit], weight)
            for row, weight in zip(rows.values(), weights, strict=True)
        ]
        for field in ("initial", "final", "replacement", "target_change")
    )
    supplied.extend(baseline)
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


def _ledger(box, report, fixed, volume, initial, final, extents, targets):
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
        if i in targets:
            density, (delta, shift) = targets[i]
            end = _amount(final[i], mass, volume, density=density)
            baseline = _amount(delta, mass, volume, density=shift)
        else:
            end = (
                initial[i].copy()
                if final[i] == initial[i]["mol_m3"]
                else _amount(final[i], mass, volume)
            )
            baseline = _amount(0, mass, volume)
        final_mass[column] = end["kg_m3"]
        rows[name[4:]] = dict(
            prescribed=bool(fixed[i]),
            role=_role(coefficients, fixed[i]),
            initial=initial[i],
            final=end,
            chemistry=_amount(change, mass, volume),
            replacement=_amount(exchange, mass, volume),
            target_change=baseline,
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


def _restore(checkpoint, identity, forcing, initial, fixed, count):
    """Check the complete continuation before creating any solver state."""
    if checkpoint is None:
        return 0.0, None
    _fields(
        checkpoint,
        "checkpoint",
        ("identity", "time_s", "state_mol_m3", "carry_mol_m3", "sha256"),
    )
    saved = checkpoint.copy()
    digest = saved.pop("sha256")
    if (
        not isinstance(digest, str)
        or digest != _fingerprint(saved)
        or saved["identity"] != identity
    ):
        raise IncompatibleBoxInputError(
            "checkpoint", "checksum or run mismatch"
        )
    start = _number(saved["time_s"], "time_s", positive=True)
    if start >= forcing.record["times_s"][-1]:
        raise IncompatibleBoxInputError("checkpoint", "no remaining interval")
    vectors = []
    for key in ("state_mol_m3", "carry_mol_m3"):
        values = saved[key]
        if (
            not isinstance(values, list)
            or len(values) != initial.size + count
            or not all(type(v) is float and isfinite(v) for v in values)
        ):
            raise IncompatibleBoxInputError("checkpoint", f"invalid {key}")
        vectors.append(np.array(values))
    state, carry = vectors
    expected = initial.copy()
    for index, (molar, _), _ in forcing.at(start):
        expected[index] = molar
    if (
        np.any(state < 0)
        or np.any(carry[: initial.size][fixed])
        or not np.array_equal(state[: initial.size][fixed], expected[fixed])
    ):
        raise IncompatibleBoxInputError("checkpoint", "invalid inventory")
    return start, (state, carry)


def _forced_interval(
    box, schedule, volume, fixed, solver, initial, until_s, checkpoint
):
    if isinstance(until_s, np.generic) and until_s.dtype.kind in "iuf":
        until_s = until_s.item()
    stop = box.duration_s if until_s is None else _number(until_s, "until_s")
    identity = _fingerprint(
        dict(
            format="particula.gas-box-checkpoint/1",
            box=box.to_dict()["sha256"],
            forcing=schedule.record,
            volume_m3=volume,
            prescribed=fixed.tolist(),
            solver=asdict(solver),
        )
    )
    start, restart = _restore(
        checkpoint,
        identity,
        schedule,
        initial,
        fixed,
        len(box.bound.mechanism.reactions),
    )
    if not start < stop <= box.duration_s:
        raise IncompatibleBoxInputError("until_s", "outside remaining interval")
    exposure = {
        name: target.exposure(stop) for name, target in schedule.targets.items()
    }
    if not all(map(isfinite, exposure.values())):
        raise IncompatibleBoxInputError(
            "forcing", "exposure outside numeric range"
        )
    final, extents, stats, carry = _integrate_gas_extents(
        box.bound.kinetics(box.environment.temperature[0]),
        initial,
        fixed,
        box.duration_s,
        solver,
        segments=schedule.segments(start, stop),
        restart=restart,
    )
    targets = {}
    for index, (molar, density), shift in schedule.at(stop):
        final[index] = molar
        targets[index] = density, shift
    saved = dict(
        identity=identity,
        time_s=stop,
        state_mol_m3=np.concatenate((final, extents)).tolist(),
        carry_mol_m3=carry.tolist(),
    )
    details = dict(
        format="particula.gas-box-run/2",
        checkpoint=dict(saved, sha256=_fingerprint(saved)),
        forcing=schedule.record,
        start_s=start,
        time_s=stop,
        exposure_mol_s_m3=exposure,
    )
    return final, extents, stats, details, targets


def run_gas_box(
    *,
    lock_path: str | Path,
    inputs: dict | str | Path,
    volume_m3: float,
    prescribed: tuple[str, ...] | list[str] = (),
    solver: ChemistrySolver = _DEFAULT_SOLVER,
    backend: str = "cpu",
    forcing: dict | str | Path | None = None,
    until_s: float | None = None,
    checkpoint: dict | None = None,
) -> dict:
    """Run a gas-only interval, optionally prescribing gas concentrations.

    Args:
        lock_path: Catalog selection lock with balanced native chemistry.
        inputs: Mapping or file accepted by bind_closed_box, including the
            initial concentrations, provenance and positive duration in s.
        volume_m3: Positive constant represented air volume in m³.
        prescribed: Exact gas column names held at their initial values.
            Unassigned gases evolve. The default is closed.
        solver: RK23 with scalar absolute tolerance in mol/m³ for both
            species concentrations and accumulated reaction extents.
        backend: Only "cpu" is supported.
        forcing: Optional particula.gas-targets/1 mapping or JSON path.
            Targets use the initial absolute units and cover the entire
            duration. Values are linear or held until the next sample.
        until_s: Forced run endpoint in seconds since the series origin.
            Defaults to the full duration. At knots return the new value.
        checkpoint: Previous forced report's checkpoint mapping. Resume
            the same scenario from its saved elapsed time in seconds.

    Returns:
        Detached JSON-compatible report. Species amounts use mol and kg
        per m³ air and per box. Replacement is positive into the gas.
        Target change is final minus original prescribed concentration.
        Forced reports include cumulative exposure (mol s/m³), extents,
        exchange and checkpoint, with work counts for this call only.
        Mass and atom budgets cover bound gases only. The full final kg/m³
        row retains unrelated columns. Derived amounts may round to zero
        at the binary64 underflow limit.

    Raises:
        BoxInputError: Invalid preflight, ownership, volume or controls.
        OSError: A lock, inputs or forcing file cannot be read.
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
        schedule = (
            _read_forcing(forcing, box, names, volume)
            if forcing is not None
            else None
        )
        fixed = _ownership(
            names, prescribed, report, schedule.targets if schedule else ()
        )
        initial = (
            box.gas.concentration[0, list(bound.indices)] / bound.molar_masses
        )
        inventory = _initial_inventory(box, initial, volume)
        if schedule:
            final, extents, stats, details, targets = _forced_interval(
                box,
                schedule,
                volume,
                fixed,
                solver,
                initial,
                until_s,
                checkpoint,
            )
        else:
            if until_s is not None or checkpoint is not None:
                raise IncompatibleBoxInputError(
                    "forcing", "required for continuation"
                )
            final, extents, stats, _ = _integrate_gas_extents(
                bound.kinetics(box.environment.temperature[0]),
                initial,
                fixed,
                box.duration_s,
                solver,
            )
            details = dict(format="particula.gas-box-run/1")
            targets = {}
        result = _ledger(
            box, report, fixed, volume, inventory, final, extents, targets
        )
        result.update(
            **details,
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
