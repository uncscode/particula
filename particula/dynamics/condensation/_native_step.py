"""Staged native condensation inventories and storage preflight.

Particle changes are per-particle kg. Weights are already representation-aware
number densities, including radius quadrature for PDFs. Gas stays in its full
ordered kg/m3 storage. No helper here mutates caller-owned arrays.
"""

from fractions import Fraction
from math import fsum
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from particula.dynamics.condensation import _citations
from particula.gas.gas_data import GasData
from particula.particles._population import radius_node_widths
from particula.particles.particle_data import ParticleData


def validate_native_time_step(time_step: float) -> None:
    """Require a finite scalar duration, excluding Boolean control values."""
    if (
        isinstance(time_step, (bool, np.bool_))
        or not isinstance(time_step, Real)
        or not np.isfinite(time_step)
        or time_step < 0
    ):
        raise ValueError("native time_step must be a finite nonnegative scalar")


def validate_native_step_storage(
    particle: ParticleData, gas: GasData, update_gases: bool
) -> None:
    """Check the storage touched by a native condensation step.

    Args:
        particle: CPU particle state whose mass array will be updated.
        gas: CPU gas state providing concentration and protected material
            fields.
        update_gases: Whether gas concentration is also a write destination.

    Raises:
        ValueError: A write destination is read-only or aliases another field.
        NotImplementedError: Condensation on statistical storage is
            unsupported.
    """
    from particula.particles.statistical_particle_data import (
        _reject_statistical_dynamics,
    )

    _reject_statistical_dynamics(particle, "condensation")
    fields = [
        particle.masses,
        particle.population,
        particle.charge,
        particle.density,
        particle.volume,
        gas.concentration,
        gas.molar_mass,
        gas.partitioning,
    ]
    if particle.radius_grid is not None:
        fields.append(particle.radius_grid)
    writers = [0, 5] if update_gases else [0]
    if particle.distribution_type == "particle_resolved":
        writers.extend([1, 2])
    for index in writers:
        destination = fields[index]
        if not destination.flags.writeable:
            raise ValueError(
                "native condensation destinations must be writable"
            )
        if any(
            np.shares_memory(destination, field)
            for other, field in enumerate(fields)
            if other != index
        ):
            raise ValueError(
                "native condensation fields must not alias writers"
            )


def validate_bin_mass(
    masses: NDArray[np.float64], population: NDArray[np.float64]
) -> None:
    """Require material in every occupied bin before evaluating or committing.

    Prescribed counts and PDF ordinates cannot retire with the last material.
    Check all materials together so even a small unmapped core survives.
    """
    if np.any((population > 0) & np.all(masses == 0, axis=-1)):
        raise ValueError(
            "condensation requires positive mass in every occupied bin, "
            "including after evaporation"
        )


def move_empty_pdf_pivots(
    particle: ParticleData, staged: NDArray[np.float64], box: int = 0
) -> None:
    """Extend the occupied volume map across gaps in one staged PDF box.

    For one material, mass (kg) is proportional to material volume. Preserve
    each interior empty node's fractional distance between occupied pivots.
    This affine map preserves order for ordered endpoints and assigns no
    inventory. Never extrapolate beyond them or repair invalid input.
    """
    if (
        particle.distribution_type != "continuous_pdf"
        or particle.n_species != 1
    ):
        return
    population = particle.population[box]
    occupied = np.flatnonzero(population > 0)
    if occupied.size < 2 or occupied.size == population.size:
        return
    old = particle.masses[box, :, 0]
    new = staged[:, 0]
    # A stationary tail can be overtaken on this or an earlier substep.
    # Only the span between occupied endpoints defines this interpolation.
    span = slice(occupied[0], occupied[-1] + 1)
    volume = old[span] / particle.density[0]
    if (
        volume[0] <= 0
        or np.any(np.diff(volume) <= 0)
        or new[occupied[0]] <= 0
        or np.any(np.diff(new[occupied]) <= 0)
    ):
        return

    empty = np.flatnonzero(population == 0)
    empty = empty[(empty > occupied[0]) & (empty < occupied[-1])]
    upper = np.searchsorted(occupied, empty)
    left, right = occupied[upper - 1], occupied[upper]
    moved = (new[left] != old[left]) | (new[right] != old[right])
    if not np.any(moved):
        return
    empty, left, right = empty[moved], left[moved], right[moved]
    fraction = (old[empty] - old[left]) / (old[right] - old[left])
    candidate = new.copy()
    candidate[empty] = new[left] + fraction * (new[right] - new[left])
    # Rounding can collapse nearly coincident pivots. Leave the original
    # destinations for coagulation to validate if the map is inadmissible.
    proposed_volume = candidate[span] / particle.density[0]
    if proposed_volume[0] <= 0 or np.any(np.diff(proposed_volume) <= 0):
        return
    new[empty] = candidate[empty]
    _citations.record_pdf_pivots()


def retire_evaporated_slots(particle: ParticleData) -> None:
    """Release fully evaporated resolved slots after inventory accounting.

    The particle no longer exists: clear its count and charge, preserving
    fixed storage and every surviving particle. No gas-phase charge model is
    implied. Density-grid populations retain their prescribed bin semantics.
    """
    if particle.distribution_type == "particle_resolved":
        empty = np.all(particle.masses == 0, axis=2) & (particle.population > 0)
        particle.population[empty] = 0
        particle.charge[empty] = 0


def _weighted_sum(
    values: NDArray[np.float64], weights: NDArray[np.float64]
) -> float:
    """Sum species inventory independently of cancellation/reduction order."""
    with np.errstate(over="raise", invalid="raise"):
        products = values * weights
    if not np.all(np.isfinite(products)):
        raise ValueError("native condensation inventory must remain finite")
    try:
        result = fsum(products)
    except (OverflowError, ValueError) as error:
        raise ValueError(
            "native condensation inventory must remain finite"
        ) from error
    if not np.isfinite(result):
        raise ValueError("native condensation inventory must remain finite")
    return result


def gas_limit(gas, residual, index):
    """Bound uptake by the available gas rounded toward zero (kg/m³).

    Rates use the nearest stored concentration. A negative residual means
    that concentration rounded up, so its predecessor is the largest
    representable debit the reservoir can supply.
    """
    if residual is None:
        return gas
    if isinstance(gas, float):
        return float(np.nextafter(gas, 0.0)) if residual[index] < 0 else gas
    return np.where(residual[index] < 0, np.nextafter(gas, 0.0), gas)


def debit_gas(gas, transferred, residual, index):
    """Apply realized uptake (kg/m³) and carry gas roundoff within one call.

    Debit the stored gas, not the conservative bound used for limiting.
    Recover its rounding error by reconstructing both operands (TwoSum),
    including when evaporation exceeds the initial gas. Fold in the prior
    residual and retain only what the corrected concentration cannot store.
    """
    remaining = gas - transferred
    if residual is None:
        return remaining
    debit = gas - remaining
    error = (gas - (remaining + debit)) + (debit - transferred)
    correction = residual[index] + error
    corrected = remaining + correction
    if not np.all(np.isfinite(corrected) & (corrected >= 0)):
        raise ValueError(
            "native condensation gas must be finite and nonnegative"
        )
    residual[index] = (remaining - corrected) + correction
    return corrected


class UnderflowTransfer:
    """Check staged transfers when a positive population has zero density.

    Keep exact kg totals only for affected boxes. Staggered batches share
    these totals so a later reversal cannot hide a missed gas update.
    Gas arrays and heat values follow the mapped target order.
    """

    def __init__(
        self,
        particle: ParticleData,
        box: int,
        weights: NDArray[np.float64],
        targets: NDArray[np.intp],
        gas: NDArray[np.float64] | None,
    ) -> None:
        """Capture pre-step counts, including members about to retire."""
        self.volume = Fraction(float(particle.volume[box]))
        self.limit = self.volume * Fraction(float(np.spacing(0.0))) / 2
        self.targets = targets
        self.gas = gas
        self.previous = particle.masses[box].copy()
        self.missing = weights == 0
        self.occupied = np.flatnonzero(particle.population[box] > 0)
        self.counts = [Fraction(float(n)) for n in particle.population[box]]
        if particle.radius_grid is not None:
            widths = radius_node_widths(particle.radius_grid)
            for i in self.occupied:
                self.counts[i] *= Fraction(float(widths[i]))
        self.gains = [Fraction()] * len(targets)
        self.losses = [Fraction()] * len(targets)
        self.ordinary = [Fraction()] * len(targets)

    def _check_gas(self, lane: int, staged: float) -> Fraction:
        """Reject resolvable omissions and return signed total uptake in kg."""
        gain, loss = self.gains[lane], self.losses[lane]
        ordinary = self.ordinary[lane]
        total = ordinary + gain - loss
        reject = gain > self.limit or loss > self.limit
        if not reject and self.gas is not None and gain != loss:
            # Even half a quantum can change an odd gas store. Include the
            # other nodes before rounding and leave ordinary roundoff alone.
            initial = Fraction(float(self.gas[lane]))
            try:
                full = float(initial - total / self.volume)
                baseline = float(initial - ordinary / self.volume)
            except OverflowError as error:
                raise ValueError("native gas must remain finite") from error
            reject = full != baseline and full != staged
        if reject:
            raise ValueError(
                "number density rounded to zero for a representable "
                "condensation transfer"
            )
        return total

    def check(
        self,
        staged: NDArray[np.float64],
        gas: NDArray[np.float64],
        heat: NDArray[np.float64] | None = None,
        *,
        batch: NDArray[np.intp] | None = None,
    ) -> float:
        """Check each staged batch and round only the final signed heat in J."""
        indices = self.occupied if batch is None else batch
        energy = Fraction()
        for lane, target in enumerate(self.targets):
            for i in indices:
                old = Fraction(float(self.previous[i, target]))
                new = Fraction(float(staged[i, target]))
                change = (new - old) * self.counts[i]
                if not self.missing[i]:
                    self.ordinary[lane] += change
                elif change > 0:
                    self.gains[lane] += change
                else:
                    self.losses[lane] -= change
            total = self._check_gas(lane, float(gas[lane]))
            if heat is not None:
                energy += total * Fraction(float(heat[lane]))
        if batch is not None:
            self.previous[batch] = staged[batch]
        try:
            return float(energy)
        except OverflowError as error:
            raise ValueError(
                "native latent heat energy must remain finite"
            ) from error


def _finalize_species(
    masses: NDArray[np.float64],
    weights: NDArray[np.float64],
    proposal: NDArray[np.float64],
    gas_concentration: float,
    occupied: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], float]:
    """Limit evaporation first, then uptake against gas plus actual release."""
    delta = np.where(occupied, np.maximum(proposal, -masses), 0.0)
    evaporating = delta < 0
    evaporated_mass = np.where(
        evaporating, np.maximum(masses + delta, 0), masses
    )
    release = -_weighted_sum(evaporated_mass - masses, weights)
    uptake = np.maximum(delta, 0)
    demand = _weighted_sum(uptake, weights)
    available = gas_concentration + release
    if not np.isfinite(available):
        raise ValueError(
            "native condensation available inventory must be finite"
        )
    if demand > available:
        scale = np.nextafter(available / demand, 0.0)
        uptake *= max(scale, 0.0)
    updated = evaporated_mass + uptake
    if not np.all(np.isfinite(updated)):
        raise ValueError("native condensation masses must remain finite")
    # Couple actual representable mass changes, not pre-addition proposals.
    # At a gas limit a rounded particle addition can overshoot by an ulp.
    # Move only positive additions toward their old masses before coupling.
    for _ in range(4):
        transferred = _weighted_sum(updated - masses, weights)
        if transferred <= gas_concentration:
            return updated, transferred
        gaining = updated > masses
        updated[gaining] = np.nextafter(updated[gaining], masses[gaining])
    raise ValueError(
        "native condensation transfer is not representable conservatively"
    )


def finalize_native_transfer(
    masses: NDArray[np.float64],
    weights: NDArray[np.float64],
    gas_concentration: NDArray[np.float64],
    proposal: NDArray[np.float64],
    sources: NDArray[np.intp],
    targets: NDArray[np.intp],
    *,
    occupied: NDArray[np.bool_] | None = None,
    residual: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return staged particle/gas states for a validated explicit lane map.

    Each proposal is per-particle mass change in kg, already multiplied by
    its local timestep. Unoccupied nodes, unmapped particle material, and all
    unmapped gas remain unchanged. Actual per-particle evaporation is clipped
    before its release is made available to uptake. This avoids crediting a
    request to evaporate more mass than a particle owns.

    Args:
        masses: Validated nonnegative particle masses, shape (nodes, species).
        weights: Validated inventory density per node, shape (nodes,).
        gas_concentration: Validated full ordered gas concentration, kg/m3.
        proposal: Finite per-particle changes with exactly the mass-array shape.
        sources: Participating full-gas indices from native state admission.
        targets: Matching unique particle indices from native state admission.
        occupied: Nodes with positive population before volume normalization.
            Defaults to positive weights for standalone inventory calculations.
        residual: Optional private gas roundoff scratch (kg/m³), updated
            in place in full gas order across batches and substeps.

    Returns:
        Fresh particle masses and full gas concentration. The caller decides
        whether to commit gas changes or retain its prescribed reservoir.

    Raises:
        ValueError: If proposals have invalid shape/values or a transfer cannot
            be represented conservatively with finite floating-point storage.
    """
    if proposal.shape != masses.shape or not np.all(np.isfinite(proposal)):
        raise ValueError("native mass proposal must have finite particle shape")
    if occupied is None:
        occupied = weights > 0
    new_masses = masses.copy()
    new_gas = gas_concentration.copy()
    for source, target in zip(sources, targets, strict=True):
        try:
            with np.errstate(over="raise", invalid="raise"):
                gas = float(gas_concentration[source])
                new_masses[:, target], transferred = _finalize_species(
                    masses[:, target],
                    weights,
                    proposal[:, target],
                    gas_limit(gas, residual, source),
                    occupied,
                )
                new_gas[source] = debit_gas(gas, transferred, residual, source)
        except FloatingPointError as error:
            raise ValueError(
                "native condensation inventory overflow"
            ) from error
    return new_masses, new_gas
