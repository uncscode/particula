"""Calculate wetting and drying paths for prescribed sulfate phases."""

import csv
from math import ceil, exp, floor

import numpy as np
from scipy.optimize import brentq


def wilson_fraction(rh, constants):
    """Solve Oxford Eq. 3 for category water mass fraction at RH in percent."""
    wa, aw = constants

    def residual(water):
        dry = 1 - water
        denom = water + dry * wa
        activity = (
            water / denom * exp(dry * (wa / denom - aw / (water * aw + dry)))
        )
        return activity - rh / 100

    return brentq(residual, 0, 1, xtol=1e-14)


def switchable_water(filters, ratio, solve):
    """Partition sulfate between dry letovicite and liquid brine."""
    saturated_sulfate = 0.0
    water = 0.0
    for item in filters:
        amounts = item["ammonium_only_units_umol"]
        acidic, neutral = amounts["NH4HSO4"], amounts["(NH4)2SO4"]
        sulfate = acidic + neutral
        ammonium = acidic + 2 * neutral
        overall = ammonium / sulfate
        if overall >= 1.5:
            continue
        if overall <= ratio:
            # All filter sulfate dissolves before reaching solid saturation.
            water += solve(
                {"NH4HSO4": acidic * 115.11, "(NH4)2SO4": neutral * 132.14}
            )
        else:
            # 1.5 NH4/SO4 in letovicite, ratio NH4/SO4 in the liquid.
            dissolved = (1.5 * sulfate - ammonium) / (1.5 - ratio)
            saturated_sulfate += dissolved
    if saturated_sulfate:
        # Saturated liquids at a given RH/T have identical composition.
        neutral = saturated_sulfate * ratio / 2
        water += solve(
            {
                "H2SO4": (saturated_sulfate - neutral) * 98.079,
                "(NH4)2SO4": neutral * 132.14,
            }
        )
    return water


def branch_grid(conditions, curves, thresholds, step, rising):
    """Include measured RH, the solubility cutoff and imposed phase switches."""
    rhs, temperatures = np.asarray(conditions).T

    def temperature(rh):
        return float(np.interp(rh, rhs, temperatures))

    def edge_residual(rh):
        weight = (temperature(rh) - 293.15) / 5.0
        return rh - ((1 - weight) * curves[0][0, 0] + weight * curves[1][0, 0])

    edge = brentq(edge_residual, rhs[0], rhs[-1], xtol=1e-12)
    grid = {
        i * step for i in range(ceil(rhs[0] / step), floor(rhs[-1] / step) + 1)
    }
    grid.update((*rhs, *thresholds, edge))
    states = [(rh, temperature(rh)) for rh in sorted(grid, reverse=not rising)]
    return states, edge, rhs[1]


def switch_states(rh, switch, rising, base, switching):
    """Return one state, or both limiting water masses at a phase switch."""
    if rh != switch:
        return [("regular", base + (switching if rh > switch else 0.0))]
    before, after = (0.0, switching) if rising else (switching, 0.0)
    return [("before", base + before), ("after", base + after)]


def center_branch(raw_rows, branch, reference_rh):
    """Express each model relative to its own branch's measured 35% setpoint."""
    reference = {
        case: mass for rh, _, case, _, mass in raw_rows if rh == reference_rh
    }
    return [
        {
            "branch": branch,
            "rh_pct": rh,
            "temperature_K": temp,
            "case": case,
            "state": label,
            "offset_ug": mass - reference[case],
        }
        for rh, temp, case, label, mass in raw_rows
    ]


def calculate_cycle(inputs, liquid_domains, liquid_water, step=0.5):
    """Evaluate five assignments and return branch-referenced paths and counts.

    Each constituent liquid is solved at its own RH and T. Points with repeated
    humidity show the two phase states immediately before and after a switch.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("RH step must be finite and positive.")
    cycle = inputs["humidity_cycle"]
    filters = list(inputs["filters"].values())
    acid_domain = {
        "NH4HSO4": sum(item["ammonium_only_bisulfate_ug"] for item in filters)
    }
    domains = [d for item in filters for d in liquid_domains(item) if d]
    curves = [np.asarray(cycle["solubility_boundary"][t]) for t in ("20", "25")]
    thresholds = (42.0, 46.0, 50.0)
    other = inputs["other_material"]
    rows = []
    counts = {"rh_temperature_nodes": 0, "liquid_water_solves": 0}

    for branch, conditions in cycle["conditions"].items():
        rising = branch == "ascending"
        states, edge, reference_rh = branch_grid(
            conditions, curves, thresholds, step, rising
        )
        raw_rows = []
        for rh, temp in states:
            state = {"rh_pct": rh, "temperature_K": temp}
            counts["rh_temperature_nodes"] += 1

            def solve(domain, state=state):
                counts["liquid_water_solves"] += 1
                return liquid_water(domain, state)

            acid = solve(acid_domain)
            mobile_salts = sum(solve(domain) for domain in domains)
            background = other["fitted_multiplier"] * sum(
                other[k + "_ug"]
                * wilson_fraction(rh, cycle["wilson_constants"][k])
                for k in ("high", "medium")
            )
            by_case = {
                "acid_only": [("regular", acid)],
                "mineral_sodium_bisulfate": [
                    ("regular", mobile_salts + background)
                ],
            }

            # The wet end of both branches is above every imposed threshold.
            # On drying brine persists down to the liquidus endpoint.
            switching = 0.0
            if rh >= edge and (not rising or rh >= min(thresholds)):
                weight = (temp - 293.15) / 5.0
                ratio = (1 - weight) * np.interp(rh, *curves[0].T)
                ratio += weight * np.interp(rh, *curves[1].T)
                switching = cycle["switching_fraction"] * switchable_water(
                    filters, ratio, solve
                )
            base = cycle["reversible_acid_fraction"] * acid
            for onset in thresholds:
                switch = onset if rising else edge
                by_case[f"delayed_{onset:.0f}"] = switch_states(
                    rh, switch, rising, base, switching
                )
            for case, values in by_case.items():
                for label, mass in values:
                    raw_rows.append((rh, temp, case, label, mass))

        rows.extend(center_branch(raw_rows, branch, reference_rh))
    return rows, counts


def write_cycle(rows, path):
    """Write the model path in time order within each branch."""
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
