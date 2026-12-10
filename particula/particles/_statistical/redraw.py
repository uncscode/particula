"""Seeded, inventory-balanced diagnostic materialization."""

import numpy as np

from particula.particles._statistical import composition


def _get_member_rows(p):
    """Locate statistical row boundaries in the expanded member ordering.

    Args:
        p: Fitted box packet with row and subgroup arrays.

    Returns:
        Member-to-row indices and the index of the first member of each row.
    """
    row = np.repeat(p["row"].astype(int), p["count"])
    start = np.r_[0, 1 + np.flatnonzero(np.diff(row))]
    return row, start


def _get_row_mixing_entropy(m, start):
    """Average member mixing entropies within rows, weighted by dry mass.

    Args:
        m: Dry mass (kg) by member and species, with positive member totals.
        start: First expanded member index of each row.

    Returns:
        Dimensionless entropy per row using natural logarithms of dry species
        fractions.
    """
    mass = m.sum(1)
    f = m / mass[:, None]
    h = -(f * np.log(np.maximum(f, 1.0e-300))).sum(1)
    return np.add.reduceat(h * mass, start) / np.add.reduceat(mass, start)


def _select_draws_by_entropy(p, seed, draws):
    """Select a candidate draw per row using its fitted mixing entropy.

    Args:
        p: Fitted box packet with row and subgroup arrays.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.
        draws: Candidate (dry masses, water, charge) tuples sharing member
            order.

    Returns:
        Member dry masses (kg), water (kg) and signed charges assembled from
        the selected rows. Bracketed entropies are sampled by interpolation.
    """
    row, start = _get_member_rows(p)
    h = np.stack([_get_row_mixing_entropy(y[0], start) for y in draws])
    goal = p["row_entropy"].astype(float)
    residual = h - goal
    lower = np.where(residual <= 0, residual, -np.inf).argmax(axis=0)
    upper = np.where(residual >= 0, residual, np.inf).argmin(axis=0)
    j = np.arange(len(start))
    a, b = h[lower, j], h[upper, j]
    inside = (h.min(0) <= goal) & (goal <= h.max(0))
    prob = np.divide(
        goal - a, b - a, out=np.zeros_like(goal), where=(b > a) & inside
    )
    rng = np.random.default_rng([seed, 31845])
    u = rng.random(len(j))
    choice = np.where(
        inside, np.where(u < prob, upper, lower), np.abs(residual).argmin(0)
    )
    pick = choice[row]
    result = tuple(np.empty_like(x) for x in draws[0])
    for k, values in enumerate(draws):
        mask = pick == k
        for out, value in zip(result, values, strict=True):
            out[mask] = value[mask]
    return result


def _draw_statistical_members(p, seed, gain=1.0):
    """Blend diameter-corrected draws and select rows by mixing entropy.

    Args:
        p: Fitted box packet with row and subgroup arrays.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.
        gain: Interpolation weight in [0, 1] from the rank-corrected masses to
            the diameter-balanced masses.

    Returns:
        Dry species masses (members, species) in kg, water (kg) and signed
        elementary charges per member.
    """
    samples = []
    for clock in (
        seed,
        *np.random.SeedSequence([seed, 10247]).generate_state(3),
    ):
        observed = {}

        def _capture_rank_corrected_masses(
            stage, mass, water, observed=observed
        ):
            """Save the rank-corrected masses before diameter balancing.

            Args:
                stage: Reconstruction stage name supplied by the composition
                    draw.
                mass: Member-by-species dry masses (kg) at this stage.
                water: Member water masses (kg) passed by the callback
                    interface.
                observed: Dictionary for this candidate draw; receives a
                    detached mass copy.
            """
            if stage == "rank_corrected":
                observed[stage] = mass.copy()

        mass, water, charge = composition._draw_balanced_composition(
            p, int(clock), _capture_rank_corrected_masses
        )
        samples.append(
            (
                (1 - gain) * observed["rank_corrected"] + gain * mass,
                water,
                charge,
            )
        )
    return _select_draws_by_entropy(p, seed, samples)
