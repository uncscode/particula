"""Detached gas inventories and signed exchange for native CPU chemistry.

For a maintained species i, the chemical replacement is -sum_r S_ir xi_r,
where S is the intact products-minus-reactants matrix and xi the integrated
molar reaction extent per air volume. Only explicitly named gases exchange.
"""

import json
from fractions import Fraction
from math import fsum, isfinite
from sys import float_info

from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
)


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


def _initial_inventory(bound, density, volume):
    """Require representable starting species and totals before any trial."""
    amounts = []
    totals: dict[tuple[str, str], list[float]] = {}
    for i, (name, composition) in enumerate(bound.mechanism.species):
        initial = float(density[i]) / bound.molar_masses[i]
        amount = _amount(
            initial,
            bound.molar_masses[i],
            volume,
            density=density[i],
        )
        if density[i] and (not amount["mol"] or not amount["kg"]):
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
    start, end, supplied, baseline, other = (
        [
            _scaled(row[field][unit], weight)
            for row, weight in zip(rows.values(), weights, strict=True)
        ]
        for field in (
            "initial",
            "final",
            "replacement",
            "target_change",
            "other_processes",
        )
    )
    supplied.extend(baseline)
    residual = _signed_sum(end + [-v for v in start + supplied + other])
    return dict(
        initial=fsum(start),
        final=fsum(end),
        external=_signed_sum(supplied),
        other_processes=_signed_sum(other),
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


def _ledger(bound, fixed, volume, initial, final, extents, targets, gas, other):
    """Sum intact stoichiometry, counting nonchemical changes separately."""
    species = bound.mechanism.species
    channels = {}
    for rid, reaction, extent in zip(
        bound.catalog_channels
        or tuple(r.name for r in bound.mechanism.reactions),
        bound.mechanism.reactions,
        extents,
        strict=True,
    ):
        channels[rid] = dict(
            reaction_id=reaction.name,
            extent_mol_m3=float(extent),
            extent_mol=_scaled(extent, volume),
            net=reaction.signed_coefficients(),
            orders=dict(reaction.orders),
        )
    rows = {}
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
        if end["kg_m3"] != gas[column]:
            # A neighbor may have supplied a density that doesn't round-trip.
            end = _amount(final[i], mass, volume, density=gas[column])
        rows[bound.gas_names[column]] = dict(
            mechanism_species=name,
            other_processes=_amount(
                float(other[i]) / mass, mass, volume, density=other[i]
            ),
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
        box=json.loads(bound.catalog_record) if bound.catalog_record else None,
        volume_m3=volume,
        channels=channels,
        species=rows,
        final_kg_m3=gas.tolist(),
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
