"""Seeded, inventory-balanced diagnostic materialization."""

import numpy as np

from particula.particles._statistical import composition


def _get_member_rows(packet):
    """Locate statistical row boundaries in the expanded member ordering.

    Args:
        packet: Fitted box packet with row and subgroup arrays.

    Returns:
        Member-to-row indices and the index of the first member of each row.
    """
    row = np.repeat(packet["row"].astype(int), packet["count"])
    start = np.r_[0, 1 + np.flatnonzero(np.diff(row))]
    return row, start


def _get_row_mixing_entropy(species_masses, start):
    """Average member mixing entropies within rows, weighted by dry mass.

    Args:
        species_masses: Dry mass (kg) by member and species, with positive
            member totals.
        start: First expanded member index of each row.

    Returns:
        Dimensionless entropy per row using natural logarithms of dry species
        fractions.
    """
    mass = species_masses.sum(1)
    mass_fractions = species_masses / mass[:, None]
    member_entropy = -(
        mass_fractions * np.log(np.maximum(mass_fractions, 1.0e-300))
    ).sum(1)
    return np.add.reduceat(member_entropy * mass, start) / np.add.reduceat(
        mass, start
    )


def _select_draws_by_entropy(packet, seed, draws):
    """Select a candidate draw per row using its fitted mixing entropy.

    Args:
        packet: Fitted box packet with row and subgroup arrays.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.
        draws: Candidate (dry masses, water, charge) tuples sharing member
            order.

    Returns:
        Member dry masses (kg), water (kg) and signed charges assembled from
        the selected rows. Bracketed entropies are sampled by interpolation.
    """
    row, start = _get_member_rows(packet)
    draw_entropies = np.stack(
        [_get_row_mixing_entropy(draw[0], start) for draw in draws]
    )
    goal = packet["row_entropy"].astype(float)
    residual = draw_entropies - goal
    lower = np.where(residual <= 0, residual, -np.inf).argmax(axis=0)
    upper = np.where(residual >= 0, residual, np.inf).argmin(axis=0)
    row_indices = np.arange(len(start))
    lower_entropy, upper_entropy = (
        draw_entropies[lower, row_indices],
        draw_entropies[upper, row_indices],
    )
    inside = (draw_entropies.min(0) <= goal) & (goal <= draw_entropies.max(0))
    upper_probability = np.divide(
        goal - lower_entropy,
        upper_entropy - lower_entropy,
        out=np.zeros_like(goal),
        where=(upper_entropy > lower_entropy) & inside,
    )
    rng = np.random.default_rng([seed, 31845])
    uniform_draw = rng.random(len(row_indices))
    choice = np.where(
        inside,
        np.where(uniform_draw < upper_probability, upper, lower),
        np.abs(residual).argmin(0),
    )
    pick = choice[row]
    result = tuple(np.empty_like(field) for field in draws[0])
    for draw_index, values in enumerate(draws):
        mask = pick == draw_index
        for output_field, value in zip(result, values, strict=True):
            output_field[mask] = value[mask]
    return result


def _draw_statistical_members(packet, seed, gain=1.0):
    """Blend diameter-corrected draws and select rows by mixing entropy.

    Args:
        packet: Fitted box packet with row and subgroup arrays.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.
        gain: Interpolation weight in [0, 1] from the rank-corrected masses to
            the diameter-balanced masses.

    Returns:
        Dry species masses (members, species) in kg, water (kg) and signed
        elementary charges per member.
    """
    samples = []
    for draw_seed in (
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
            packet, int(draw_seed), _capture_rank_corrected_masses
        )
        samples.append(
            (
                (1 - gain) * observed["rank_corrected"] + gain * mass,
                water,
                charge,
            )
        )
    return _select_draws_by_entropy(packet, seed, samples)
