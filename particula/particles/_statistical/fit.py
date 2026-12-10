"""Fit species-aware mass windows and calibrate independent diagnostic draws."""

import numpy as np
from scipy.stats import rankdata

from particula.particles._statistical import composition, mass_triangle
from particula.particles._statistical.optimize import DirectFitObjective
from particula.particles._statistical.partition import (
    LEVELS,
    chemistry_slots,
    partition,
)
from particula.particles._statistical.redraw import draw, entropy
from particula.particles._statistical.subgroups import fit_layout

WINDOWS = (1.05**3, 1.10**3, 1.20**3)
FINE_LEVELS = np.r_[0, np.geomspace(1e-10, 1, 121)]


def spectrum(mass, levels):
    """Calculate dry-mass-weighted fraction CDFs in percentage points."""
    total = mass.sum(1)
    curves = []
    for species in mass.T:
        bins = np.searchsorted(levels, species / total)
        weights = np.bincount(bins, weights=total, minlength=len(levels) + 1)
        curves.append(100 * weights.cumsum()[:-1] / weights.sum())
    return np.asarray(curves)


def fit_groups(data, density, registry, groups, split, rank_delta=None):
    """Fit an ordered list of member groups and their chemistry subgroups."""
    mass, water, charge = data
    counts = np.asarray([len(group) for group in groups])
    order, ns, rows = chemistry_slots(
        mass_triangle.totals,
        mass,
        density,
        np.concatenate(groups),
        counts,
        split,
    )
    packet = fit_layout(
        mass, water, charge, density, registry, order, counts, ns, rows
    )
    composition.calibrate_layout(
        mass, water, registry, packet, order, rank_delta
    )
    packet["row_entropy"] = entropy(
        mass[order], np.r_[0, counts.cumsum()[:-1]]
    ).astype("f4")
    return packet


def adjust(
    data,
    density,
    registry,
    groups,
    split,
    packet,
    ranks,
    labels,
    ratio,
    attempts,
):
    """Accept direct split/merge proposals that reduce integrated
    distribution error.
    """
    score = DirectFitObjective(data, packet, ranks, labels, ratio)
    metrics, error, observed, _ = score.curves(packet, groups)
    nd = len(score.grid[0])
    sections = [
        slice(0, nd),
        slice(nd, 2 * nd),
        slice(2 * nd, (2 + len(density)) * nd),
    ]

    def gaps(curves):
        return np.array(
            [np.max(abs(curves.sum(0)[section])) for section in sections]
        )

    guard = gaps(error) + 0.5
    stalls = 0
    for _ in range(attempts):
        options = []
        for budget in (4, 16):
            proposed, moves = score.propose(
                groups, error, observed, budget, rank_offset=stalls
            )
            if moves:
                trial = fit_groups(
                    data,
                    density,
                    registry,
                    proposed,
                    split,
                    packet["rank_delta"],
                )
                trial_metrics, e, o, _ = score.curves(trial, proposed)
                loss = score.selection_score(trial_metrics, e)
                if loss < score.selection_score(
                    metrics, error
                ) - 1e-8 and np.all(gaps(e) <= guard):
                    options.append((loss, proposed, trial, trial_metrics, e, o))
        if options:
            _, groups, packet, metrics, error, observed = min(
                options, key=lambda x: x[0]
            )
            stalls = 0
        else:
            stalls += 1
    return packet


def calibration_loss(packet, truth, gain, seeds, select_window):
    errors = []
    for seed in seeds:
        delta = spectrum(draw(packet, seed, gain)[0], FINE_LEVELS) - truth
        errors.append(
            abs(delta).mean()
            if select_window
            else np.sqrt(np.mean(delta[:, 1:] ** 2)) + abs(delta).max()
        )
    return np.mean(errors)


def fit_box(data, density, registry, budget, windows, attempts):
    """Return the best feasible packet, hard window and diameter-balance
    gain.
    """
    mass, water, _ = data
    wet = np.cbrt(6 / np.pi * (mass @ (1 / density) + water / 1000))
    fraction = min(np.mean((wet >= 2e-6) & (water > 0)) / 0.08, 1.0)
    blend = fraction**2 * (3 - 2 * fraction)
    ranks = rankdata(mass, method="average", axis=0) / len(mass)
    coarse = spectrum(mass, LEVELS)
    truth = spectrum(mass, FINE_LEVELS)
    candidates = []
    for ratio in windows:
        try:
            order, counts, labels = partition(
                data, density, blend, ratio, ranks, budget
            )
        except ValueError as error:
            if "Infeasible mass windows" in str(error):
                continue
            raise
        groups = np.split(order, counts.cumsum()[:-1])
        variants = []
        for split in (False, True):
            candidate = fit_groups(data, density, registry, groups, split)
            errors = [
                np.abs(spectrum(draw(candidate, k)[0], LEVELS) - coarse).mean()
                for k in (27811, 58687)
            ]
            variants.append((np.mean(errors), split, candidate))
        _, split, packet = min(variants, key=lambda x: x[0])
        packet = adjust(
            data,
            density,
            registry,
            groups,
            split,
            packet,
            ranks,
            labels,
            ratio,
            attempts,
        )

        gain = (
            min(
                (calibration_loss(packet, truth, g, (29473, 37241), False), -g)
                for g in (0, 0.25, 0.5, 0.75, 1)
            )[1]
            * -1
        )
        candidates.append(
            (
                calibration_loss(
                    packet, truth, gain, (801011, 801017, 801019, 801029), True
                ),
                ratio,
                packet,
                gain,
            )
        )
    if not candidates:
        raise ValueError("No feasible mass window for the requested row budget")
    _, ratio, packet, gain = min(candidates, key=lambda x: x[:2])
    return packet, ratio, gain
