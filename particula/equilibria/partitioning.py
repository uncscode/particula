"""Equilibrium calculations for the particula thermodynamic model.

This module provides utilities to solve liquid-vapor partitioning using
activity coefficients and water activity. The implementation follows
Google-style documentation, explicit type hints, and small helpers to
improve readability and testability.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from math import fsum
from typing import Callable, Literal, Sequence, cast, overload

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, brentq

from particula._citation_guard import unqualified
from particula.activity._capture import activity_query, observing, selected
from particula.activity.water_activity import get_bat_phases_at_water_activity
from particula.equilibria._capture import partitioning_query
from particula.util.validate_inputs import validate_inputs

PhaseOutput = tuple[NDArray[np.float64], NDArray[np.float64], float, float]
SystemOutput = tuple[float, float, NDArray[np.float64], float]


@contextmanager
def _balance_errors() -> Iterator[None]:
    """Report overflow consistently at both public entry points."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            yield
    except (FloatingPointError, OverflowError) as error:
        raise RuntimeError("Unrepresentable liquid-vapor balance.") from error


def _calculate_phase(
    c_j_liquid: NDArray[np.float64],
    q_phase: NDArray[np.float64],
    mass_fraction_water_phase: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
    NDArray[np.float64],
]:
    """Compute phase concentrations, aqueous content, and totals.

    Args:
        c_j_liquid: Liquid phase concentrations per species [µg/m³].
        q_phase: Phase fraction for the target phase (q_α or q_β) [-].
        mass_fraction_water_phase: Mass fraction of water per species in the
            target phase [-].

    Returns:
        Tuple containing:
        c_j_phase: Organic concentrations per species in the phase [µg/m³].
        c_j_aq_phase: Aqueous concentrations per species in the phase
            [µg/m³].
        c_phase_total: Total concentration (organic + water) in the phase
            [µg/m³].
        c_aq_total: Total aqueous concentration in the phase [µg/m³].
        denominator: Denominator ``(1 - mass_fraction_water)``
            inverse with zero-fill when the mass fraction is one.
    """
    q_phase = np.asarray(q_phase, dtype=float)
    mass_fraction_water_phase = np.asarray(
        mass_fraction_water_phase, dtype=float
    )

    denominator = np.divide(
        1.0,
        1.0 - mass_fraction_water_phase,
        out=np.zeros_like(mass_fraction_water_phase),
        where=mass_fraction_water_phase < 1.0,
    )
    c_j_phase = c_j_liquid * q_phase
    c_j_aq_phase = c_j_phase * mass_fraction_water_phase * denominator
    c_phase_total = float(np.sum(c_j_phase) + np.sum(c_j_aq_phase))
    c_aq_total = float(np.sum(c_j_aq_phase))
    return c_j_phase, c_j_aq_phase, c_phase_total, c_aq_total, denominator


def _calculate_alpha_phase(
    c_j_liquid: NDArray[np.float64],
    q_ab: NDArray[np.float64],
    mass_fraction_water_ab: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
    NDArray[np.float64],
]:
    """Wrapper to compute alpha-phase concentrations."""
    return _calculate_phase(
        c_j_liquid, q_ab[:, 0], mass_fraction_water_ab[:, 0]
    )


def _calculate_beta_phase(
    c_j_liquid: NDArray[np.float64],
    q_ab: NDArray[np.float64],
    mass_fraction_water_ab: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
    NDArray[np.float64],
]:
    """Wrapper to compute beta-phase concentrations."""
    return _calculate_phase(
        c_j_liquid, q_ab[:, 1], mass_fraction_water_ab[:, 1]
    )


def _molar_saturation(
    dry: NDArray[np.float64],
    gamma: NDArray[np.float64],
    molar_mass: NDArray[np.float64],
    allocation: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Convert activity-weighted saturation to µmol/m³ with optional split."""
    # Dividing first can turn exact saturation into supersaturation.
    # Separate binary exponents so the mass product need not fit in fp64.
    dry_part, dry_exp = np.frexp(dry)
    gamma_part, gamma_exp = np.frexp(gamma)
    mass_part, mass_exp = np.frexp(molar_mass)
    part = (dry_part * gamma_part) / mass_part
    exponent = dry_exp + gamma_exp - mass_exp
    if allocation is not None:
        share, share_exp = np.frexp(allocation)
        part = part * share**2
        exponent = exponent + 2 * share_exp
    with np.errstate(over="ignore"):
        return np.ldexp(part, exponent)


def _volatility_terms(
    c_star_j_dry: NDArray[np.float64],
    molar_mass: NDArray[np.float64],
    gamma_organic_ab: NDArray[np.float64],
    q_ab: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return phase contributions to the vapor/liquid ratio [µmol/m³].

    One allocation factor sets the solute mole fraction, the other
    weights the phase-specific vapor concentrations. The common total
    liquid mass cancels before division by each phase's molar amount.
    """
    return _molar_saturation(
        c_star_j_dry[:, None], gamma_organic_ab, molar_mass[:, None], q_ab
    )


def _partition_fractions(
    volatility: NDArray[np.float64], moles: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evaluate the allocation-weighted vapor/liquid ratio in each phase."""
    if not np.all(np.isfinite(volatility)):
        raise RuntimeError("Unrepresentable vapor balance terms.")
    # A positive term over an empty phase gives infinite vapor/liquid
    # ratio. Unallocated phases and involatile species contribute zero.
    try:
        with np.errstate(divide="ignore", over="raise"):
            ratios = np.divide(
                volatility,
                moles,
                out=np.zeros_like(volatility),
                where=volatility > 0,
            )
            return 1.0 / (1.0 + ratios.sum(axis=1))
    except FloatingPointError as error:
        raise RuntimeError("Unrepresentable vapor balance ratio.") from error


@overload
def liquid_vapor_obj_function(
    e_j_partition_guess: NDArray[np.float64],
    c_star_j_dry: NDArray[np.float64],
    concentration_organic_matter: NDArray[np.float64],
    gamma_organic_ab: NDArray[np.float64],
    mass_fraction_water_ab: NDArray[np.float64],
    q_ab: NDArray[np.float64],
    molar_mass: NDArray[np.float64],
    *,
    error_only: Literal[True] = True,
) -> float: ...


@overload
def liquid_vapor_obj_function(
    e_j_partition_guess: NDArray[np.float64],
    c_star_j_dry: NDArray[np.float64],
    concentration_organic_matter: NDArray[np.float64],
    gamma_organic_ab: NDArray[np.float64],
    mass_fraction_water_ab: NDArray[np.float64],
    q_ab: NDArray[np.float64],
    molar_mass: NDArray[np.float64],
    *,
    error_only: Literal[False],
) -> tuple[PhaseOutput, PhaseOutput, SystemOutput]: ...


@_balance_errors()
def liquid_vapor_obj_function(
    e_j_partition_guess: NDArray[np.float64],
    c_star_j_dry: NDArray[np.float64],
    concentration_organic_matter: NDArray[np.float64],
    gamma_organic_ab: NDArray[np.float64],
    mass_fraction_water_ab: NDArray[np.float64],
    q_ab: NDArray[np.float64],
    molar_mass: NDArray[np.float64],
    *,
    error_only: bool = True,
) -> float | tuple[PhaseOutput, PhaseOutput, SystemOutput]:
    """Objective function for liquid-vapor partitioning.

    Args:
        e_j_partition_guess: Partition coefficient guess per species [-].
        c_star_j_dry: Pure-liquid saturation concentrations [µg/m³]. The
            function applies activity coefficients and molar masses.
        concentration_organic_matter: Total organic mass concentration per
            species, gas plus condensed [µg/m³].
        gamma_organic_ab: Activity coefficients (shape: (n, 2)) [-].
        mass_fraction_water_ab: Water mass fractions (shape: (n, 2)) [-].
        q_ab: Phase fractions for alpha/beta (shape: (n, 2)) [-].
        molar_mass: Species molar masses [g/mol].
        error_only: Whether to return only the scalar error (True) or detailed
            phase/system outputs (False).

    Returns:
        If ``error_only`` is True, a scalar error. Otherwise, a tuple:
        ``(alpha_phase_output, beta_phase_output, system_output)`` where each
        phase output is ``(c_j_liquid, c_j_aq, c_liquid_total, c_aq_total)`` and
        ``system_output`` is ``(c_liquid_total, c_liquid_total_water,
        e_j_partition_new, error_out)``. The phase ``c_liquid_total`` includes
        water. The system ``c_liquid_total`` is condensed organic mass only.

    Raises:
        ValueError: If input shapes are incompatible.
        RuntimeError: If a balance term or the residual overflows.

    Examples:
        >>> import numpy as np
        >>> from particula.equilibria import partitioning
        >>> guess = np.full(3, 0.5)
        >>> c_star = np.array([1e-3, 1e-2, 1e-1])
        >>> c_om = np.array([1.0, 2.0, 3.0])
        >>> gamma = np.ones((3, 2))
        >>> mf_water = np.zeros((3, 2))
        >>> q = np.full((3, 2), 0.5)
        >>> molar_mass = np.full(3, 200.0)
        >>> partitioning.liquid_vapor_obj_function(
        ...     guess, c_star, c_om, gamma, mf_water, q, molar_mass
        ... ) > 0
        True
    """
    species_count = len(c_star_j_dry)
    if (
        q_ab.shape != (species_count, 2)
        or gamma_organic_ab.shape
        != (
            species_count,
            2,
        )
        or mass_fraction_water_ab.shape != (species_count, 2)
    ):
        raise ValueError(
            "q_ab, gamma_organic_ab, and mass_fraction_water_ab "
            "must have shape (n, 2)"
        )

    c_j_liquid = e_j_partition_guess * concentration_organic_matter
    c_liquid_guess = float(np.sum(c_j_liquid))

    organic, aqueous, *_ = _calculate_phase(
        c_j_liquid[:, None], q_ab, mass_fraction_water_ab
    )
    moles = (organic / molar_mass[:, None] + aqueous / 18.015).sum(axis=0)
    volatility = _volatility_terms(
        c_star_j_dry, molar_mass, gamma_organic_ab, q_ab
    )
    e_j_partition_new = _partition_fractions(volatility, moles)

    c_j_liquid_new = e_j_partition_new * concentration_organic_matter
    c_liquid_total_new = float(np.sum(c_j_liquid_new))

    error_out = float(
        np.sum((e_j_partition_guess - e_j_partition_new) ** 2)
        + (c_liquid_guess - c_liquid_total_new) ** 2
    )
    if error_only:
        return error_out

    (
        c_j_liquid_new_alpha,
        c_j_aq_new_alpha,
        c_liquid_new_alpha,
        c_aq_new_alpha,
        _,
    ) = _calculate_alpha_phase(c_j_liquid_new, q_ab, mass_fraction_water_ab)
    (
        c_j_liquid_new_beta,
        c_j_aq_new_beta,
        c_liquid_new_beta,
        c_aq_new_beta,
        _,
    ) = _calculate_beta_phase(c_j_liquid_new, q_ab, mass_fraction_water_ab)

    c_liquid_total_water_new = float(np.add(c_aq_new_alpha, c_aq_new_beta))

    alpha_phase_output = (
        c_j_liquid_new_alpha,
        c_j_aq_new_alpha,
        c_liquid_new_alpha,
        c_aq_new_alpha,
    )
    beta_phase_output = (
        c_j_liquid_new_beta,
        c_j_aq_new_beta,
        c_liquid_new_beta,
        c_aq_new_beta,
    )
    system_output = (
        c_liquid_total_new,
        c_liquid_total_water_new,
        e_j_partition_new,
        error_out,
    )
    return alpha_phase_output, beta_phase_output, system_output


def _positive_root(balance: Callable[[float], float], upper: float) -> float:
    """Solve a decreasing, divided mole balance, including extinction."""
    if upper == 0 or balance(0.0) <= 0:
        return 0.0
    if balance(upper) >= 0:  # Fully condensed, up to roundoff.
        return upper
    root = float(
        brentq(
            balance,
            0.0,
            upper,
            xtol=np.nextafter(0.0, 1.0),
            rtol=2e-15,
            maxiter=2100,  # Allow brackets spanning the float64 exponent range.
        )
    )
    if not 0 < root <= upper:
        raise RuntimeError("Could not resolve a positive liquid balance.")
    selected("equilibria.partitioning.brentq")
    return root


def _single_phase_moles(
    available: NDArray[np.float64], volatility: NDArray[np.float64]
) -> float:
    """Solve sum(available / (moles + volatility)) = 1 for one liquid."""
    active = available > 0
    if not np.any(active):
        return 0.0
    amount = available[active]
    cost = volatility[active]

    def balance(moles: float) -> float:
        # At onset subtract unity from the sum of the saturation limits
        # before adding the small seed and liquid corrections. For costs
        # below the liquid amount use the direct ratio to avoid cancellation.
        # A single term above two guarantees a positive balance. Cap
        # this end of the bracket before a nearly involatile term overflows.
        if np.any(amount * 0.5 > moles + cost):
            return 1.0
        if moles == 0 and np.any(cost == 0):
            return 1.0
        direct = cost < moles
        limit = amount[~direct] / cost[~direct]
        excess = fsum([*limit, -1.0])
        loss = limit * (moles / (moles + cost[~direct]))
        gain = amount[direct] / (moles + cost[direct])
        return min(1.0, float(excess - loss.sum() + gain.sum()))

    return _positive_root(balance, float(amount.sum()))


def _single_vapor_moles(
    seed: NDArray[np.float64],
    available: NDArray[np.float64],
    vapor_limit: NDArray[np.float64],
    inventory: float,
) -> NDArray[np.float64]:
    """Solve for one volatile fraction with any number of seed species.

    Each phase's vapor contribution [µg/m³] is its seed-free limit
    times the fraction of moles supplied by the volatile and its water.
    Subtract the limits first to preserve trace
    seed at exact saturation, where the two large terms cancel.
    """

    def balance(fraction: float) -> float:
        liquid = fraction * available
        total = seed + liquid
        # Subtract the smaller correction in each phase. At the empty
        # endpoint use the seed-free limit for an unseeded phase.
        dilute = liquid < seed
        rich = ~dilute
        excess = inventory - vapor_limit[rich].sum()
        correction = np.divide(
            seed, total, out=np.zeros_like(seed), where=total > 0
        )
        correction[dilute] = -liquid[dilute] / total[dilute]
        return float(excess - fraction * inventory + vapor_limit @ correction)

    return seed + available * _positive_root(balance, 1.0)


def _solve_phase_moles(
    available: NDArray[np.float64],
    volatility: NDArray[np.float64],
    inventory: NDArray[np.float64],
    dry: NDArray[np.float64],
    molar_mass: NDArray[np.float64],
    gamma: NDArray[np.float64],
    allocation: NDArray[np.float64],
    hydration: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Find the largest fixed point in liquid µmol/m³, including water.

    With a, b the fully condensed contributions and u, v the volatility
    terms, each fraction is 1 / (1 + u/A + v/B) for phase totals A, B.
    Divide each balance by its own total to remove the trivial zero root.
    For fixed A, solve sum(b / (v + (u + A) * B/A)) = 1. As A grows,
    B/A can only decrease, so sum(a / (A + u + v / (B/A))) decreases.
    The right limits at zero distinguish extinction from a positive root.
    """
    a, b = available.T
    u, v = volatility.T
    if not np.any((a > 0) & (b > 0)):
        return np.array([_single_phase_moles(a, u), _single_phase_moles(b, v)])

    # With identical allocations and water uptake the phase totals are
    # in a known ratio. Combining them avoids a noisy ratio near onset.
    present = inventory > 0
    split = allocation[np.argmax(present)]
    if np.all(allocation[present] == split) and np.all(
        hydration[present, 0] == hydration[present, 1]
    ):
        # Identical coefficients need no weighted average. Preserve the
        # exact effective saturation shared with the one-liquid case.
        weighted = np.where(
            gamma[:, 0] == gamma[:, 1], gamma[:, 0], gamma @ split
        )
        combined = _molar_saturation(dry, weighted, molar_mass)
        if np.all(np.isfinite(combined[present])):
            total = _single_phase_moles(
                inventory / molar_mass * hydration[:, 0], combined
            )
            return total * split

    volatile = np.any((volatility > 0) & (available > 0), axis=1)
    if np.count_nonzero(volatile) == 1:
        index = np.argmax(volatile)
        with np.errstate(over="ignore"):
            limit = dry[index] * (
                gamma[index] * allocation[index] / hydration[index]
            )
            total_limit = limit.sum()
        # The full phase balances need only the weighted molar terms.
        # Keep them when a reduced equation would overflow in mass units.
        if np.isfinite(total_limit):
            return _single_vapor_moles(
                available[~volatile].sum(axis=0),
                available[index],
                limit,
                inventory[index],
            )
    return _coupled_phase_moles(available, volatility)


def _coupled_phase_moles(
    available: NDArray[np.float64], volatility: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Bracket the beta-to-alpha ratio inside the alpha balance."""
    a, b = available.T
    u, v = volatility.T

    def beta_ratio(alpha: float) -> float:
        """Return B/A, allowing a self-sustaining beta phase at A=0."""
        slope = u + alpha
        fixed = (slope == 0) & (b > 0)
        with np.errstate(divide="ignore", over="ignore"):
            remaining = 1.0 - np.sum(b[fixed] / v[fixed])
        if remaining <= 0:
            return np.inf
        active = (slope > 0) & (b > 0)
        amount, offset, scale = b[active], v[active], slope[active]

        def balance(ratio: float) -> float:
            with np.errstate(divide="ignore", over="ignore"):
                return float(
                    np.sum(amount / (offset + scale * ratio)) - remaining
                )

        # At vanishing alpha a nearly involatile component can make
        # the ratio bound infinite. Brent needs finite bracket endpoints.
        with np.errstate(over="ignore"):
            upper = np.sum(amount / scale) / remaining
        return _positive_root(balance, min(float(upper), np.finfo(float).max))

    def alpha_balance(alpha: float) -> float:
        ratio = beta_ratio(alpha)
        # A species requiring an absent phase remains in the vapor.
        active = (a > 0) & ((v == 0) | (ratio > 0))
        denominator = alpha + u[active]
        with np.errstate(divide="ignore", over="ignore"):
            if ratio > 0:
                denominator += v[active] / ratio
            return float(np.sum(a[active] / denominator) - 1.0)

    alpha = _positive_root(alpha_balance, float(a.sum()))
    if alpha > 0:
        beta = alpha * beta_ratio(alpha)
    else:
        # Only species independent of alpha can sustain beta alone.
        active = (u == 0) & (b > 0)
        beta = _single_phase_moles(b[active], v[active])
    return np.array([alpha, beta])


@partitioning_query
@validate_inputs(
    {
        "c_star_j_dry": "nonnegative",
        "concentration_organic_matter": "nonnegative",
    }
)
@_balance_errors()
def liquid_vapor_partitioning(
    c_star_j_dry: NDArray[np.float64],
    concentration_organic_matter: NDArray[np.float64],
    molar_mass: NDArray[np.float64],
    gamma_organic_ab: NDArray[np.float64],
    mass_fraction_water_ab: NDArray[np.float64],
    q_ab: NDArray[np.float64],
    partition_coefficient_guess: NDArray[np.float64] | None = None,
) -> tuple[PhaseOutput, PhaseOutput, SystemOutput, OptimizeResult]:  # pylint: disable=too-many-arguments, too-many-locals
    """Thermodynamic equilibrium between liquid and vapor phases.

    Under explicit citation collection this solve records the organic
    balance and any Brent root searches. Supplying phase properties does
    not identify the model that produced them. Collect the property query
    separately or use the built-in BAT strategy to include that calculation.

    Args:
        c_star_j_dry: Pure-liquid saturation concentrations [µg/m³], shape
            (n,). The solver applies activity coefficients and molar masses.
        concentration_organic_matter: Total organic mass concentration per
            species, gas plus condensed [µg/m³], shape (n,).
        molar_mass: Species molar masses [g/mol], shape (n,).
        gamma_organic_ab: Activity coefficients, shape (n, 2) [-].
        mass_fraction_water_ab: Water mass fractions, shape (n, 2) [-].
        q_ab: Phase fractions for alpha/beta, shape (n, 2) [-].
        partition_coefficient_guess: Optional length-n array retained for
            compatibility. The bracketed solve needs no initial guess.

    Returns:
        Tuple ``(alpha, beta, system, fit_result)`` where ``alpha`` and ``beta``
        are phase outputs from :func:`liquid_vapor_obj_function`, ``system``
        contains aggregate system values, and ``fit_result`` is the SciPy
        OptimizeResult with the balanced coefficients and squared residual.

    Raises:
        ValueError: If array lengths are inconsistent or guess length mismatches
            the number of species, or phase properties are invalid.
        RuntimeError: If the liquid mole or organic mass balances fail.
    """
    c_star_j_dry = np.asarray(c_star_j_dry, dtype=float)
    concentration_organic_matter = np.asarray(
        concentration_organic_matter, dtype=float
    )
    molar_mass = np.asarray(molar_mass, dtype=float)
    gamma_organic_ab = np.asarray(gamma_organic_ab, dtype=float)
    mass_fraction_water_ab = np.asarray(mass_fraction_water_ab, dtype=float)
    q_ab = np.asarray(q_ab, dtype=float)

    species_count = len(c_star_j_dry)
    expected_length = {
        species_count,
        len(concentration_organic_matter),
        len(molar_mass),
        gamma_organic_ab.shape[0],
        mass_fraction_water_ab.shape[0],
        q_ab.shape[0],
    }
    if len(expected_length) != 1:
        raise ValueError(
            "All input arrays must share the same length for species dimension."
        )
    # Check that arrays are 2D before accessing shape[1]
    if (
        gamma_organic_ab.ndim != 2
        or mass_fraction_water_ab.ndim != 2
        or q_ab.ndim != 2
    ):
        raise ValueError(
            "gamma_organic_ab, mass_fraction_water_ab, and q_ab must be "
            "2D arrays."
        )
    if (
        gamma_organic_ab.shape[1] != 2
        or mass_fraction_water_ab.shape[1] != 2
        or q_ab.shape[1] != 2
    ):
        raise ValueError(
            "gamma_organic_ab, mass_fraction_water_ab, and q_ab must have two "
            "columns."
        )

    if partition_coefficient_guess is not None and np.shape(
        partition_coefficient_guess
    ) != (species_count,):
        raise ValueError(
            "partition_coefficient_guess length must match c_star_j_dry length."
        )
    # An unused branch can have undefined properties.
    gamma_organic_ab = np.where(q_ab == 0, 0.0, gamma_organic_ab)
    mass_fraction_water_ab = np.where(q_ab == 0, 0.0, mass_fraction_water_ab)
    if (
        c_star_j_dry.ndim != 1
        or concentration_organic_matter.ndim != 1
        or molar_mass.ndim != 1
        or not np.all(np.isfinite(molar_mass) & (molar_mass > 0))
        or not np.all((q_ab >= 0) & (q_ab <= 1 + 1e-12))
        or not np.allclose(q_ab.sum(axis=1), 1, rtol=1e-12, atol=0)
        or not np.all(np.isfinite(gamma_organic_ab))
        or not np.all(np.isfinite(mass_fraction_water_ab))
        or np.any(gamma_organic_ab < 0)
        or np.any((mass_fraction_water_ab < 0) | (mass_fraction_water_ab > 1))
    ):
        raise ValueError(
            "Invalid species or phase properties for partitioning."
        )

    volatility = _volatility_terms(
        c_star_j_dry, molar_mass, gamma_organic_ab, q_ab
    )
    organic, aqueous, _, _, inverse = _calculate_phase(
        concentration_organic_matter[:, None], q_ab, mass_fraction_water_ab
    )
    available = organic / molar_mass[:, None] + aqueous / 18.015
    if (
        not np.all(np.isfinite(available) & np.isfinite(volatility))
        or np.any(
            np.all(available == 0, axis=1) & (concentration_organic_matter > 0)
        )
        or np.any(
            (volatility == 0)
            & (q_ab > 0)
            & (gamma_organic_ab > 0)
            & (c_star_j_dry[:, None] > 0)
        )
    ):
        raise RuntimeError("Unrepresentable liquid-vapor balance terms.")
    hydration = (
        1 + molar_mass[:, None] * mass_fraction_water_ab * inverse / 18.015
    )
    moles = _solve_phase_moles(
        available,
        volatility,
        concentration_organic_matter,
        c_star_j_dry,
        molar_mass,
        gamma_organic_ab,
        q_ab,
        hydration,
    )
    fractions = _partition_fractions(volatility, moles)
    alpha, beta, system = liquid_vapor_obj_function(
        e_j_partition_guess=fractions,
        c_star_j_dry=c_star_j_dry,
        concentration_organic_matter=concentration_organic_matter,
        gamma_organic_ab=gamma_organic_ab,
        mass_fraction_water_ab=mass_fraction_water_ab,
        q_ab=q_ab,
        molar_mass=molar_mass,
        error_only=False,
    )
    realized = np.array(
        [
            np.sum(phase[0] / molar_mass) + phase[3] / 18.015
            for phase in (alpha, beta)
        ]
    )
    condensed = alpha[0] + beta[0]
    expected = concentration_organic_matter * _partition_fractions(
        volatility, realized
    )
    if (
        not np.isfinite(system[3])
        or not np.allclose(fractions, system[2], rtol=1e-10, atol=0)
        or not np.all(np.isfinite(realized))
        or not np.allclose(realized, moles, rtol=1e-10, atol=0)
        or not np.allclose(condensed, expected, rtol=1e-10, atol=0)
    ):
        raise RuntimeError("Liquid-vapor partitioning failed the mass balance.")
    fit_result = OptimizeResult(
        x=fractions,
        fun=system[3],
        success=True,
        status=0,
        message="Liquid-vapor mass balance satisfied.",
    )
    if observing():
        selected("equilibria.partitioning")
        selected("equilibria.partitioning.balance")
        if np.any(
            (mass_fraction_water_ab == 1)
            & (concentration_organic_matter[:, None] > 0)
        ):
            selected("equilibria.partitioning.water_limit")
    return alpha, beta, system, fit_result


def get_properties_for_liquid_vapor_partitioning(
    water_activity_desired: NDArray[np.float64] | float,
    molar_mass: NDArray[np.float64],
    oxygen2carbon: NDArray[np.float64],
    density: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Get activity and phase properties for liquid-vapor partitioning.

    Args:
        water_activity_desired: Target water activity in [0, 1], scalar or
            array of length n for species broadcast.
        molar_mass: Species molar masses [g/mol], shape (n,).
        oxygen2carbon: Oxygen-to-carbon ratios [-], shape (n,).
        density: Species densities [kg/m³], shape (n,).

    Returns:
        Tuple ``(gamma_organic_ab, mass_fraction_water_ab, q_ab)`` each shaped
        (n, 2). ``gamma_organic_ab[:, 1]`` and ``mass_fraction_water_ab[:, 1]``
        are zero-filled when the beta phase is absent. For a split curve,
        a branch outside its sampled range has zero allocation and its
        endpoint properties do not contribute to the liquid inventory.

    Raises:
        ValueError: If input lengths are inconsistent, water activity cannot
            be broadcast to the species dimension, or a target is outside
            [0, 1] or cannot be resolved between BAT interpolation ranges.
    """
    return _phase_properties(
        water_activity_desired, molar_mass, oxygen2carbon, density
    )


@activity_query()
def _phase_properties(
    water_activity_desired: NDArray[np.float64] | float,
    molar_mass: NDArray[np.float64],
    oxygen2carbon: NDArray[np.float64],
    density: NDArray[np.float64],
    *,
    inventory: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate every binary, crediting only species in the mass balance."""
    oxygen2carbon = np.asarray(oxygen2carbon, dtype=float)
    molar_mass = np.asarray(molar_mass, dtype=float)
    density = np.asarray(density, dtype=float)
    water_activity_desired_array = np.atleast_1d(
        np.asarray(water_activity_desired, dtype=float)
    )

    species_count = len(oxygen2carbon)
    if len(molar_mass) != species_count or len(density) != species_count:
        raise ValueError(
            "molar_mass, oxygen2carbon, and density must share length."
        )

    if water_activity_desired_array.size not in {1, species_count}:
        raise ValueError(
            "water_activity_desired must be scalar or match species length."
        )
    if water_activity_desired_array.size == 1:
        water_activity_desired_array = np.full(
            species_count, float(water_activity_desired_array.item())
        )

    gamma_organic_ab = np.empty([species_count, 2], dtype=float)
    mass_fraction_water_ab = np.empty([species_count, 2], dtype=float)
    q_ab = np.empty([species_count, 2], dtype=float)

    molar_mass_ratio = 18.015 / molar_mass

    # A standalone property request uses every row. During a solve, retain
    # the coefficients of absent species without crediting their BAT fits.
    present = None
    if observing() and inventory is not None:
        amounts = np.asarray(inventory, dtype=float)
        if amounts.shape == (species_count,):
            present = amounts > 0

    for i, oxy in enumerate(oxygen2carbon):
        water_activity_scalar = float(water_activity_desired_array[i])
        water_activity = np.atleast_1d(water_activity_scalar)
        query = get_bat_phases_at_water_activity
        if present is not None and not present[i]:
            query = unqualified(query)
        alpha_raw, beta_raw, q_alpha_raw = query(
            water_activity=water_activity,
            molar_mass_ratio=molar_mass_ratio[i],
            oxygen2carbon=oxy,
            density=density[i],
        )

        alpha_activity_raw = np.atleast_1d(
            np.asarray(cast(Sequence[float], alpha_raw)[-1], dtype=float)
        )
        alpha_water_fraction_raw = np.atleast_1d(
            np.asarray(cast(Sequence[float], alpha_raw)[2], dtype=float)
        )

        gamma_organic_ab[i, 0] = float(alpha_activity_raw.ravel()[0])
        mass_fraction_water_ab[i, 0] = float(
            alpha_water_fraction_raw.ravel()[0]
        )

        if beta_raw is None:
            gamma_organic_ab[i, 1] = 0.0
            mass_fraction_water_ab[i, 1] = 0.0
        else:
            beta_activity_raw = np.atleast_1d(
                np.asarray(cast(Sequence[float], beta_raw)[-1], dtype=float)
            )
            beta_water_fraction_raw = np.atleast_1d(
                np.asarray(cast(Sequence[float], beta_raw)[2], dtype=float)
            )
            gamma_organic_ab[i, 1] = float(beta_activity_raw.ravel()[0])
            mass_fraction_water_ab[i, 1] = float(
                beta_water_fraction_raw.ravel()[0]
            )

        q_alpha_array = np.atleast_1d(np.asarray(q_alpha_raw, dtype=float))
        q_value = float(q_alpha_array.ravel()[0])
        q_ab[i, 0] = q_value
        q_ab[i, 1] = 1 - q_value

    return gamma_organic_ab, mass_fraction_water_ab, q_ab
