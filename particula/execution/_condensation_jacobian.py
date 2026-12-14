"""Sparse finite differences for local particles coupled through box gas.

A particle rate depends on that particle's composition and its box gas, not
another particle's composition. Gas derivatives follow from the same weighted
mass exchange. Coloring particle columns by material therefore needs only two
rate evaluations per material, independently of particle count. Gas columns
remain explicit finite differences. Coordinates and derivatives are scaled in
exactly the same way as CondensationODE's dense reference Jacobian.
"""

import numpy as np
from scipy.sparse import csc_matrix


def supports_local_rates(strategy):
    """Restrict coloring to known particle-local activity/surface formulas."""
    from particula.particles import activity_strategies as ac
    from particula.particles import surface_strategies as su

    return type(strategy.activity_strategy) in (
        ac.ActivityBAT,
        ac.ActivityIdealMass,
        ac.ActivityIdealMolar,
        ac.ActivityIdealVolume,
        ac.ActivityKappaParameter,
    ) and type(strategy.surface_strategy) in (
        su.SurfaceStrategyMass,
        su.SurfaceStrategyMolar,
        su.SurfaceStrategyVolume,
    )


def coordinate_steps(owner, values):
    """Scale particle differences by current total mass, including dry cores.

    Initial wet coordinates can exceed dry equilibrium mass by many orders of
    magnitude. A fixed perturbation in those coordinates then probes a different
    physical regime. Use the current slot mass as the composition scale, also
    for a currently empty material. Gas dependence is linear at fixed particles.
    """
    if getattr(owner, "algorithm_mode", "reference") == "optimized":
        masses = owner._base.particles.masses.copy()
        masses[owner._mass_b, owner._mass_n, owner._mass_t] = (
            values[: owner._mass_count] * owner._scale[: owner._mass_count]
        )
        totals = masses.sum(axis=2)
        characteristic = np.maximum(np.abs(values), 1.0)
        characteristic[: owner._mass_count] = (
            totals[owner._mass_b, owner._mass_n]
            / owner._scale[: owner._mass_count]
        )
        return np.sqrt(np.finfo(float).eps) * characteristic

    masses = owner._base.particles.masses.copy()
    for position, index in enumerate(owner._mass_indices):
        masses[index] = values[position] * owner._scale[position]
    totals = masses.sum(axis=2)
    characteristic = np.maximum(np.abs(values), 1.0)
    for position, (box, slot, _) in enumerate(owner._mass_indices):
        characteristic[position] = totals[box, slot] / owner._scale[position]
    return np.sqrt(np.finfo(float).eps) * characteristic


def _build_sparse_cache(owner):  # noqa: C901
    """Precompute vectorized index arrays for sparse Jacobian assembly."""
    mass_indices = owner._mass_indices
    mass_lookup = {index: column for column, index in enumerate(mass_indices)}
    gas_lookup = {
        index: owner._mass_count + column
        for column, index in enumerate(owner._gas_indices)
    }
    source_by_target = {
        (box, int(target)): int(source)
        for box, pairs in enumerate(owner._maps)
        for source, target in pairs
    }
    material_entries = []
    for material in sorted({index[2] for index in mass_indices}):
        selected = np.array(
            [
                column
                for column, index in enumerate(mass_indices)
                if index[2] == material
            ],
            dtype=np.intp,
        )
        m_rows = []
        m_cols = []
        g_rows = []
        g_cols = []
        g_row_src = []
        g_factors = []
        for row, (box, slot, target) in enumerate(mass_indices):
            column = mass_lookup.get((box, slot, material))
            if column is None:
                continue
            m_rows.append(row)
            m_cols.append(column)
            source = source_by_target[(box, target)]
            gas_row = gas_lookup.get((box, source))
            if gas_row is not None:
                g_rows.append(gas_row)
                g_cols.append(column)
                g_row_src.append(len(m_rows) - 1)
                g_factors.append(
                    -owner._weights[box][slot]
                    * owner._scale[row]
                    / owner._scale[gas_row]
                )
        material_entries.append(
            (
                selected,
                np.array(m_rows, dtype=np.intp),
                np.array(m_cols, dtype=np.intp),
                np.array(g_rows, dtype=np.intp),
                np.array(g_cols, dtype=np.intp),
                np.array(g_row_src, dtype=np.intp),
                np.array(g_factors, dtype=np.float64),
            )
        )
    # Group gas columns by gas species across independent boxes for coloring.
    gas_groups = []
    gas_by_species: dict[int, list[tuple[int, int]]] = {}
    for offset, (box, source) in enumerate(owner._gas_indices):
        col = owner._mass_count + offset
        gas_by_species.setdefault(int(source), []).append((int(box), col))
    for source in sorted(gas_by_species):
        pairs_bc = gas_by_species[source]
        cols = np.array([c for _, c in pairs_bc], dtype=np.intp)
        box_to_col = {b: c for b, c in pairs_bc}
        # Rows that belong to boxes present in this gas color group.
        row_to_col = np.full(
            len(mass_indices) + len(owner._gas_indices), -1, dtype=np.intp
        )
        for r, (b, _, _) in enumerate(mass_indices):
            if b in box_to_col:
                row_to_col[r] = box_to_col[b]
        for offset, (b, _) in enumerate(owner._gas_indices):
            if b in box_to_col:
                row_to_col[owner._mass_count + offset] = box_to_col[b]
        gas_groups.append((cols, row_to_col))
    return material_entries, gas_groups


def _sparse_jacobian_optimized(owner, time, values):
    """Vectorized sparse Jacobian with material and cross-box gas coloring."""
    base = owner._rate(time, values)
    delta = coordinate_steps(owner, values)
    cache = getattr(owner, "_jac_cache", None)
    if cache is None:
        cache = _build_sparse_cache(owner)
        owner._jac_cache = cache
    material_entries, gas_groups = cache

    row_parts = []
    col_parts = []
    data_parts = []

    for (
        selected,
        m_rows,
        m_cols,
        g_rows,
        g_cols,
        g_row_src,
        g_factors,
    ) in material_entries:
        plus = values.copy()
        minus = values.copy()
        plus[selected] += delta[selected]
        minus[selected] -= delta[selected]
        if owner._admissible(minus):
            difference = owner._rate(time, plus) - owner._rate(time, minus)
            divisor = 2.0 * delta
        else:
            difference = owner._rate(time, plus) - base
            divisor = delta
        derivs = difference[m_rows] / divisor[m_cols]
        row_parts.append(m_rows)
        col_parts.append(m_cols)
        data_parts.append(derivs)
        if g_rows.size:
            row_parts.append(g_rows)
            col_parts.append(g_cols)
            data_parts.append(g_factors * derivs[g_row_src])

    for cols, row_to_col in gas_groups:
        plus = values.copy()
        minus = values.copy()
        plus[cols] += delta[cols]
        minus[cols] -= delta[cols]
        if owner._admissible(minus):
            diff = owner._rate(time, plus) - owner._rate(time, minus)
            factor = 2.0
        else:
            diff = owner._rate(time, plus) - base
            factor = 1.0
        nonzero = np.flatnonzero(diff)
        if nonzero.size:
            mapped_cols = row_to_col[nonzero]
            valid = mapped_cols >= 0
            nz_rows = nonzero[valid]
            nz_cols = mapped_cols[valid]
            row_parts.append(nz_rows)
            col_parts.append(nz_cols)
            data_parts.append(diff[nz_rows] / (factor * delta[nz_cols]))

    if not row_parts:
        return csc_matrix((len(values), len(values)), dtype=np.float64)
    return csc_matrix(
        (
            np.concatenate(data_parts),
            (np.concatenate(row_parts), np.concatenate(col_parts)),
        ),
        shape=(len(values), len(values)),
    )


def sparse_jacobian(owner, time, values):
    """Differentiate mapped continuous rates without a dense particle matrix."""
    if getattr(owner, "algorithm_mode", "reference") == "optimized":
        return _sparse_jacobian_optimized(owner, time, values)

    base = owner._rate(time, values)
    delta = coordinate_steps(owner, values)
    mass_indices = owner._mass_indices
    mass_lookup = {index: column for column, index in enumerate(mass_indices)}
    gas_lookup = {
        index: owner._mass_count + column
        for column, index in enumerate(owner._gas_indices)
    }
    source_by_target = {
        (box, int(target)): int(source)
        for box, pairs in enumerate(owner._maps)
        for source, target in pairs
    }
    rows, columns, data = [], [], []
    for material in sorted({index[2] for index in mass_indices}):
        selected = [
            column
            for column, index in enumerate(mass_indices)
            if index[2] == material
        ]
        plus, minus = values.copy(), values.copy()
        plus[selected] += delta[selected]
        minus[selected] -= delta[selected]
        if owner._admissible(minus):
            difference = owner._rate(time, plus) - owner._rate(time, minus)
            divisor = 2 * delta
        else:
            difference = owner._rate(time, plus) - base
            divisor = delta
        for row, (box, slot, target) in enumerate(mass_indices):
            column = mass_lookup.get((box, slot, material))
            if column is None:
                continue
            derivative = difference[row] / divisor[column]
            rows.append(row)
            columns.append(column)
            data.append(derivative)
            source = source_by_target[(box, target)]
            gas_row = gas_lookup.get((box, source))
            if gas_row is not None:
                rows.append(gas_row)
                columns.append(column)
                data.append(
                    -owner._weights[box][slot]
                    * owner._scale[row]
                    / owner._scale[gas_row]
                    * derivative
                )
    for column in range(owner._mass_count, len(values)):
        plus, minus = values.copy(), values.copy()
        plus[column] += delta[column]
        minus[column] -= delta[column]
        if owner._admissible(minus):
            derivative = (
                owner._rate(time, plus) - owner._rate(time, minus)
            ) / (2 * delta[column])
        else:
            derivative = (owner._rate(time, plus) - base) / delta[column]
        nonzero = np.flatnonzero(derivative)
        rows.extend(nonzero)
        columns.extend([column] * len(nonzero))
        data.extend(derivative[nonzero])
    return csc_matrix((data, (rows, columns)), shape=(len(values), len(values)))
