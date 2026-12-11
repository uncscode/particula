"""Thin a bounded Brownian encounter proposal for statistical cohorts."""

from dataclasses import dataclass

import numpy as np

from particula.dynamics.coagulation.brownian_kernel import (
    _get_brownian_transport,
)

_SIZE_BINS = 32
_RATE_TILE = 256


def _get_properties(mass, density, temperature, pressure):
    """Return four per-cohort positive inputs to the monotone Fuchs pair law.

    Args:
        mass: Wet component masses (kg/member), water last.
        density: Densities (kg/m³) in wet component order.
        temperature: Box temperature (K).
        pressure: Box pressure (Pa).

    Returns:
        Radius (m), diffusivity (m²/s), absolute collection length (m) and
        thermal speed (m/s), in physical cohort order.
    """
    radius = np.cbrt((mass / density).sum(axis=1) * (3 / (4 * np.pi)))
    diffusion, distance, speed = _get_brownian_transport(
        radius, mass.sum(axis=1), temperature, pressure
    )
    properties = radius, diffusion, np.abs(distance), speed
    if not all(np.isfinite(value).all() for value in properties):
        raise ValueError("nonfinite statistical Brownian transport properties")
    return properties


def _get_pair_kernel(properties, first, second):
    """Calculate Fuchs rates for requested pairs by broadcasting their indices.

    Args:
        properties: Radius, diffusivity, collection length and thermal speed.
        first: Indices into the first cohort or bin.
        second: Indices into the second cohort or bin.

    Returns:
        Encounter kernel (m³/s). The reciprocal equals the sum of reciprocals
        of diffusion and ballistic limits, so maxima of all four properties
        give a rigorous upper bound within each pair of size bins.
    """
    radius, diffusion, distance, speed = properties
    summed_radius = radius[first] + radius[second]
    diffusion_limit = (
        4
        * np.pi
        * (diffusion[first] + diffusion[second])
        * (summed_radius + np.hypot(distance[first], distance[second]))
    )
    ballistic_limit = (
        np.pi * summed_radius**2 * np.hypot(speed[first], speed[second])
    )
    return 1 / (1 / diffusion_limit + 1 / ballistic_limit)


def _get_weighted_rates(kernel, first_weight, second_weight):
    """Multiply encounter rates by two nonnegative weights without squaring.

    Args:
        kernel: Pair encounter rates (m³/s), optionally finite-count corrected.
        first_weight: Scaled weights of the first cohorts or bins.
        second_weight: Scaled weights of the second cohorts or bins.

    Returns:
        Weighted pair rates. Multiplication starts with the factor that offsets
        the kernel's scale when weights differ greatly in magnitude.
    """
    smaller = np.minimum(first_weight, second_weight)
    larger = np.maximum(first_weight, second_weight)
    small_kernel = kernel <= 1
    return (
        kernel
        * np.where(small_kernel, larger, smaller)
        * np.where(small_kernel, smaller, larger)
    )


def _select_prefix(cumulative, ticket):
    """Index a positive cumulative endpoint with an open-unit-interval ticket.

    Args:
        cumulative: Nondecreasing inclusive cumulative weights.
        ticket: Uniform random variate between zero and one.

    Returns:
        Selected index, with rounding at the upper endpoint handled explicitly.
    """
    total = cumulative[-1]
    return np.searchsorted(
        cumulative, min(ticket * total, np.nextafter(total, 0)), side="right"
    )


@dataclass
class BrownianSizeProposal:
    """Ordered pair proposal for the population before its next collision."""

    properties: tuple
    counts: np.ndarray
    group: np.ndarray
    group_counts: np.ndarray
    bin_members: tuple
    bin_prefixes: tuple
    bin_kernels: np.ndarray
    pair_prefix: np.ndarray

    @classmethod
    def from_cohorts(
        cls, mass, count, group, density, temperature, pressure, volume
    ):
        """Build a linear-size cohort ledger and at most 32² bound entries.

        Args:
            mass: Wet member masses (kg) in stable slot order.
            count: Positive physical counts per cohort.
            group: Finite-member subgroup label per cohort.
            density: Wet material densities (kg/m³).
            temperature: Parcel temperature (K).
            pressure: Parcel pressure (Pa).
            volume: Parcel volume (m³).

        Returns:
            Independent proposal index for these cohort weights and properties.
        """
        properties = _get_properties(mass, density, temperature, pressure)
        log_radius = np.log(properties[0])
        span = np.ptp(log_radius)
        if span > 0:
            bins = np.minimum(
                _SIZE_BINS - 1,
                np.floor(_SIZE_BINS * (log_radius - log_radius.min()) / span),
            ).astype(int)
        else:
            bins = np.zeros(len(count), dtype=int)
        occupied = np.unique(bins)
        members = tuple(np.flatnonzero(bins == index) for index in occupied)
        weights = np.maximum(1, count)
        prefixes = tuple(np.cumsum(weights[indices]) for indices in members)
        totals = np.array([prefix[-1] for prefix in prefixes])
        maxima = tuple(
            np.array([np.max(value[indices]) for indices in members])
            for value in properties
        )
        indices = np.arange(len(members))
        kernels = _get_pair_kernel(maxima, indices[:, None], indices)
        # Each ordered proposal is K * W_i * W_j / V. Share the volume
        # scaling between the weights before multiplying either large count.
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = totals / np.sqrt(volume)
            prefix = np.cumsum(
                _get_weighted_rates(kernels, scaled[:, None], scaled)
            )
        if not np.isfinite(prefix[-1]) or prefix[-1] <= 0:
            raise ValueError(
                "unrepresentable Brownian size-first proposal rate"
            )
        _, labels = np.unique(group, return_inverse=True)
        return cls(
            properties,
            count,
            labels,
            np.bincount(labels, weights=count),
            members,
            prefixes,
            kernels,
            prefix,
        )

    def select(self, tickets):
        """Draw an ordered cohort pair and thin it to the physical event law.

        Args:
            tickets: Four independent uniforms for ordered bin pair, first
                member, second member and acceptance.

        Returns:
            First and second cohort and transferred multiplicity on acceptance,
            or None on rejection. The ordered proposal supplies both directions
            of an off-diagonal pair and one direction of a self-pair.
        """
        pair = _select_prefix(self.pair_prefix, tickets[0])
        first_bin, second_bin = divmod(pair, len(self.bin_members))
        first = self.bin_members[first_bin][
            _select_prefix(self.bin_prefixes[first_bin], tickets[1])
        ]
        second = self.bin_members[second_bin][
            _select_prefix(self.bin_prefixes[second_bin], tickets[2])
        ]
        first_count, second_count = self.counts[first], self.counts[second]
        transfer = (
            min(1, first_count / 2)
            if first == second
            else min(1, first_count, second_count)
        )
        finite = 1.0
        if self.group[first] == self.group[second]:
            represented = self.group_counts[self.group[first]]
            if represented <= 1:
                return None
            finite = (represented - 1) / represented
        rate = _get_pair_kernel(self.properties, first, second)
        # Divide the smaller count by the transfer first to avoid underflow
        # for two trace cohorts. For a diagonal this ratio can reach two.
        small, large = (
            min(first_count, second_count),
            max(first_count, second_count),
        )
        ratio = ((small / transfer) / max(1, small)) * (large / max(1, large))
        acceptance = (
            0.5
            * finite
            * ratio
            * (rate / self.bin_kernels[first_bin, second_bin])
        )
        if (
            not np.isfinite(acceptance)
            or acceptance > 1 + 8 * np.finfo(float).eps
        ):
            raise ValueError(
                "Brownian encounter exceeds its size-first envelope"
            )
        return (first, second, transfer) if tickets[3] < acceptance else None


def get_brownian_size_number_rate(
    state, density, temperature, pressure, volume, pair_budget
):
    """Sum signed physical number loss for a size-first box in bounded tiles.

    Args:
        state: Cohort masses (kg/member), counts, charges and group IDs.
        density: Wet material densities (kg/m³).
        temperature: Box temperature (K).
        pressure: Box pressure (Pa).
        volume: Box air volume (m³).
        pair_budget: Maximum unordered pairs admitted for an exact diagnostic.

    Returns:
        Deterministic expected net number change (m⁻³ s⁻¹).
    """
    mass, count, _, group = state
    if count.sum() <= 1:
        return 0.0
    size = len(count)
    if size * (size + 1) // 2 > pair_budget:
        raise OverflowError("exact statistical number rate exceeds pair budget")
    properties = _get_properties(mass, density, temperature, pressure)
    _, labels = np.unique(group, return_inverse=True)
    group_counts = np.bincount(labels, weights=count)
    correction = np.maximum(0, group_counts - 1) / group_counts
    # Net number loss has two factors of 1/V. Keep both concentrations
    # intensive throughout, even when the underlying parcel is very large.
    with np.errstate(over="ignore"):
        concentration = count / volume
    loss = 0.0
    for start in range(0, size, _RATE_TILE):
        first = np.arange(start, min(start + _RATE_TILE, size))[:, None]
        for offset in range(start, size, _RATE_TILE):
            second = np.arange(offset, min(offset + _RATE_TILE, size))
            kernel = _get_pair_kernel(properties, first, second)
            kernel *= np.where(
                labels[first] == labels[second], correction[labels[first]], 1
            )
            if start == offset:
                kernel *= np.where(
                    first < second, 1, np.where(first == second, 0.5, 0)
                )
            with np.errstate(over="ignore", invalid="ignore"):
                loss += np.sum(
                    _get_weighted_rates(
                        kernel, concentration[first], concentration[second]
                    )
                )
    if not np.isfinite(loss):
        raise ValueError("unrepresentable statistical Brownian number rate")
    return -loss
