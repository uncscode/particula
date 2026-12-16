"""Private single-collection reference for one resolved mixing volume.

Shima et al. (2009), Eq. 20 and §5.1.3, https://doi.org/10.1002/qj.441.
A uniform matching includes each *distinct* pair with probability 1/F,
where F = n(n-1)/(2 floor(n/2)). For counts a >= b and kernel K [m³/s],
a selected pair loses b members with probability F K a h/V. The expected
loss K a b h/V excludes encounters within a slot and assumes continuous
uniform tickets. Rates are frozen for h.

NumPy float64 tickets have spacing q = 2**-53. With strict U < p the
acceptance probability is ceil(p/q) q. The absolute discretization error
relative to the computed p is less than q per decision, hence less than
b q members in expected loss per selected pair. Reject 0 < p < q because
even the smallest such probability would occupy a full ticket interval.
Near q, admission compares the exact probability of the represented
binary64 inputs with q before rounding the probability for U < p.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import fsum
from mmap import mmap

import numpy as np
from numpy.typing import NDArray

from particula._array_validation import validate_writable_arrays
from particula.dynamics.coagulation.coagulation_strategy import (
    _native_validation as native,
)
from particula.extension_fields import ExtensionFields
from particula.particles.particle_data import ParticleData
from particula.particles.slot_management import get_slot_diagnostics

_Indices = NDArray[np.intp]
_Values = NDArray[np.float64]
_PairKernel = Callable[[_Indices, _Indices], _Values]
_TINY = np.finfo(np.float64).tiny
_TICKET_QUANTUM = 2.0**-53


@dataclass(frozen=True)
class _Diagnostics:
    """One pass, with count statistics measured at entry and losses positive."""

    time_step: float
    active_before: int
    active_after: int
    members: int
    effective_sample_size: float
    largest_share: float
    candidates: int
    accepted: int
    represented_loss: int
    splits: int
    freed: int
    probability_bound: float
    max_probability: float
    species_residual: tuple[float, ...]  # kg per box
    volume_residual: float  # m³ of material per box
    charge_residual: float  # elementary charges per box
    deficit: int = 0  # No capping or multiple collections.


@dataclass(frozen=True)
class _Proposal:
    """Detached native arrays and the corresponding pass summary."""

    particle: ParticleData
    diagnostics: _Diagnostics


@dataclass(frozen=True)
class _Inventory:
    """Extensive quantities for one box, independent of slot occupancy."""

    members: int
    species: _Values
    volume: float
    charge: Fraction


def _inventory(particle: ParticleData) -> _Inventory:
    """Check native derived quantities and sum counts without fp64 debits."""
    native.validate_particle(particle, "particle_resolved")
    get_slot_diagnostics(particle)
    weights = particle.population[0]
    if np.any(weights >= 2**53) or np.any(weights != np.floor(weights)):
        raise ValueError("slot counts must be exact integers below 2**53")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        volumes = (particle.masses[0] / particle.density).sum(axis=1)
        radii = particle.radii[0]
        derived = (
            radii,
            particle.effective_density,
            particle.number_density,
            particle.species_mass_density,
            particle.species_mass_inventory,
            weights * particle.charge[0],
        )
        if any(not np.isfinite(x).all() for x in derived) or np.any(
            (weights > 0) & (radii <= 0)
        ):
            raise ValueError("unrepresentable resolved particle quantities")
        species = np.array(
            [fsum(weights * lane) for lane in particle.masses[0].T]
        )
        volume = fsum(weights * volumes)
    # Preserve cancellation even when individual integer products exceed
    # the consecutive-integer range of binary64.
    charge = sum(
        (
            int(weights[i]) * Fraction(float(particle.charge[0, i]))
            for i in np.flatnonzero(particle.charge[0])
        ),
        Fraction(),
    )
    if abs(charge) > np.finfo(float).max:
        raise ValueError("unrepresentable box charge")
    return _Inventory(sum(map(int, weights)), species, volume, charge)


def _mapped_file(array: _Values) -> tuple[int, int] | None:
    """Trace state to NumPy-owned storage or a named mapping."""
    owner: object = array
    while True:
        if isinstance(owner, np.memmap) and owner.filename is not None:
            try:
                info = os.stat(owner.filename)
            except OSError as exc:
                raise ValueError(
                    "cannot identify mapped particle file"
                ) from exc
            return info.st_dev, info.st_ino
        if isinstance(owner, mmap):
            raise ValueError("unnamed mapped particle storage is unsupported")
        if isinstance(owner, memoryview):
            owner = owner.obj
        elif isinstance(owner, np.ndarray):
            if owner.flags.owndata:
                return None
            owner = owner.base
        else:
            raise ValueError("opaque particle storage is unsupported")


def _preflight(
    particle: ParticleData,
    allow_passive_charge: bool,
    extension_fields: ExtensionFields | None,
) -> _Inventory:
    """Admit only independent destinations with supported transport laws."""
    if not isinstance(particle, ParticleData):
        raise TypeError("coagulation requires ParticleData")
    if extension_fields is not None and not isinstance(
        extension_fields, ExtensionFields
    ):
        raise TypeError("extension_fields must be ExtensionFields or None")
    arrays = {
        "masses": particle.masses,
        "population": particle.population,
        "charge": particle.charge,
        "density": particle.density,
        "volume": particle.volume,
    }
    # Masked reductions can hide invalid values that np.copy would expose.
    if any(np.ma.isMaskedArray(value) for value in arrays.values()):
        raise ValueError("masked particle arrays are unsupported")
    before = _inventory(particle)
    if extension_fields is not None:
        if extension_fields.particle_names():
            raise ValueError("particle extension fields are unsupported")
        arrays.update((f"field.{k}", v) for k, v in extension_fields.items())
    writers = ("masses", "population", "charge")
    validate_writable_arrays(arrays, writers)
    # Different mappings of one file need not overlap in virtual memory.
    # Reject the whole shared file without trying to prove byte ranges.
    stores = {name: _mapped_file(array) for name, array in arrays.items()}
    for name in writers:
        if stores[name] is not None and any(
            store == stores[name]
            for key, store in stores.items()
            if key != name
        ):
            raise ValueError("a mapped destination requires a separate file")
    if not isinstance(allow_passive_charge, bool):
        raise TypeError("allow_passive_charge must be a bool")
    if not allow_passive_charge and np.any(particle.charge):
        raise ValueError("charged slots require allow_passive_charge=True")
    return before


def _factor(n: int) -> int:
    """Return the inverse inclusion probability, or zero for no pairs."""
    return n * (n - 1) // (2 * (n // 2)) if n >= 2 else 0


def _matching(permutation: _Indices) -> _Indices:
    """Return read-only adjacent pairs, leaving the odd last slot idle."""
    pairs = permutation[: 2 * (permutation.size // 2)].reshape(-1, 2)
    # The lookup and collection share this matching through column views.
    pairs.flags.writeable = False
    return pairs


def _rates(
    kernel: _Values, counts: _Values, factor: int, volume: float
) -> _Values:
    """Compute vector rates [1/s], with subnormal results handled separately."""
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return factor * kernel * counts / volume
    except FloatingPointError as exc:
        raise FloatingPointError(
            "F * K * count / V requires finite float64 intermediates"
        ) from exc


def _exact_rate(
    kernel: float, count: int, factor: int, volume: float
) -> Fraction:
    """Evaluate the rate [1/s] for the represented binary64 inputs."""
    return Fraction(kernel) * count * factor / Fraction(volume)


def _admit(
    weights: _Values,
    factor: int,
    bound: float,
    h: float,
    volume: float,
    ceiling: float,
) -> float:
    """Bound every possible pairing before permuting any slots."""
    if not factor or not h or not bound:
        return 0.0
    maximum = weights.max()
    rate = _exact_rate(bound, int(maximum), factor, volume)
    exact_probability = rate * Fraction(h)
    # The vector expression is monotone but intermediate rounding can
    # exceed the exact rate. Bound both paths. Subnormal rates use the
    # exact expression through the final multiplication by h.
    rounded = float(
        _rates(np.array([bound]), np.array([maximum]), factor, volume)[0]
    )
    if rounded >= _TINY:
        rate = max(rate, Fraction(rounded))
    probability = rate * Fraction(h)
    if probability > Fraction(ceiling):
        safe = Fraction(ceiling) / rate
        limit = float(safe)
        if Fraction(limit) > safe:
            limit = float(np.nextafter(limit, 0.0))
        raise ValueError(f"probability exceeds ceiling, maximum h = {limit} s")
    upper = float(probability)
    if upper == 0:
        raise ValueError("positive probability bound underflowed")
    if exact_probability < _TICKET_QUANTUM:
        raise ValueError("positive bound below float64 ticket spacing 2**-53")
    if Fraction(upper) < probability:
        upper = float(np.nextafter(upper, np.inf))
    return upper


def _selected_probabilities(
    pairs: _Indices,
    weights: _Values,
    kernel: _PairKernel,
    bound: float,
    factor: int,
    h: float,
    volume: float,
) -> _Values:
    """Check selected kernels and return ticket-resolvable probabilities."""
    left, right = pairs.T
    values = kernel(left, right)
    if (
        not isinstance(values, np.ndarray)
        or np.ma.isMaskedArray(values)
        or values.dtype != np.float64
        or values.shape != left.shape
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > bound)
    ):
        raise ValueError("expected one bounded finite float64 kernel per pair")
    counts = np.maximum(weights[left], weights[right])
    rates = _rates(values, counts, factor, volume)
    with np.errstate(under="ignore"):
        probabilities = rates * h
    # A long step can amplify subnormal rate error. Near the first ticket
    # even a single rounding can reverse the admission decision.
    near_ticket = (probabilities >= _TICKET_QUANTUM / 2) & (
        probabilities <= 2 * _TICKET_QUANTUM
    )
    below_ticket = (values > 0) & (probabilities < _TICKET_QUANTUM)
    exceptional = (values > 0) & ((rates < _TINY) | near_ticket)
    for i in np.flatnonzero(exceptional):
        rate = _exact_rate(float(values[i]), int(counts[i]), factor, volume)
        exact = rate * Fraction(h)
        below_ticket[i] = exact < _TICKET_QUANTUM
        probabilities[i] = float(exact)
    if np.any((values > 0) & (probabilities == 0)):
        raise ValueError("positive collection probability underflowed")
    if np.any(below_ticket):
        raise ValueError(
            "positive probability below float64 ticket spacing 2**-53"
        )
    return probabilities


def _accepted(probabilities: _Values, tickets: _Values) -> NDArray[np.bool_]:
    """Use one independent uniform [0, 1) ticket per candidate."""
    return tickets < probabilities


def _collect(particle: ParticleData, pairs: _Indices) -> tuple[int, int]:
    """Apply accepted pairs to detached storage and return loss and splits."""
    weights, mass, charge = (
        particle.population[0],
        particle.masses[0],
        particle.charge[0],
    )
    left, right = pairs.T
    tie = weights[left] == weights[right]
    # On exhaustion the lower slot gets the smaller product share.
    first = (weights[left] > weights[right]) | (tie & (left < right))
    donor = np.where(first, left, right)
    collector = np.where(first, right, left)
    batch = weights[collector].astype(np.int64)
    with np.errstate(over="raise", invalid="raise"):
        product_mass = mass[donor] + mass[collector]
        x, y = charge[donor], charge[collector]
        product_charge = x + y
        # FastTwoSum recovers the exact rounding error for |large| >= |small|.
        larger = np.abs(x) >= np.abs(y)
        large, small = np.where(larger, x, y), np.where(larger, y, x)
        if np.any(product_charge - large != small):
            raise ValueError("product charge is not exactly representable")
    remaining = weights[donor].astype(np.int64) - batch
    remaining[tie] = batch[tie] // 2
    weights[donor] = remaining
    weights[collector[tie]] = batch[tie] - remaining[tie]
    mass[collector] = product_mass
    charge[collector] = product_charge
    mass[donor[tie]] = product_mass[tie]
    charge[donor[tie]] = product_charge[tie]
    freed = donor[remaining == 0]
    mass[freed] = 0
    charge[freed] = 0
    return sum(map(int, batch)), int(tie.sum())


def _check_conservation(
    before: _Inventory, after: _Inventory, loss: int
) -> None:
    """Require exact debits and charge, with one-pass fp64 mass roundoff."""
    if after.members != before.members - loss or after.charge != before.charge:
        raise ArithmeticError("inconsistent count or charge inventory")
    # Check each lane separately, so major components cannot mask a lost
    # trace species. The tolerance applies to this single, disjoint pass.
    if not np.allclose(
        after.species, before.species, rtol=2e-15, atol=0
    ) or not np.isclose(after.volume, before.volume, rtol=2e-15, atol=0):
        raise ArithmeticError("inconsistent species or material volume")


def _propose(
    particle: ParticleData,
    *,
    temperature: float,
    pressure: float,
    h: float,
    rng: np.random.Generator,
    kernel: _PairKernel,
    kernel_bound: float,
    ceiling: float = 1.0,
    allow_passive_charge: bool = False,
    extension_fields: ExtensionFields | None = None,
) -> _Proposal:
    """Propose a frozen pass without modifying the native box.

    Native state must trace to NumPy-owned arrays or named NumPy memory
    maps with stable paths. Views backed by opaque owners such as DLPack
    capsules and ctypes proxies are unsupported.
    Each mapped destination must use a separate file from all other state,
    even for disjoint offsets. Read-only kernel results are independent
    of this destination check. The intermediate products in F * K * a / V
    must fit float64 before division, even if the final p would be finite.
    A positive selected p below 2**-53 aborts the pass without resampling.

    Args:
        particle: One resolved box with integral counts and kg per member.
        temperature: Positive air temperature [K].
        pressure: Positive air pressure [Pa].
        h: Nonnegative duration [s].
        rng: Staged generator, advanced only on successful nonzero work.
        kernel: Pure symmetric lookup on two read-only slot index vectors,
            returning one prescribed float64 value [m³/s] per pair.
        kernel_bound: Certified upper bound [m³/s] over all active pairs.
            A zero certificate skips the lookup and all draws.
        ceiling: Maximum admitted probability in (0, 1].
        allow_passive_charge: Explicit consent to ignore electrostatics.
        extension_fields: Owning box ExtensionFields or None.

    Returns:
        Independent particle data and diagnostics. The owner controls commit.

    Raises:
        TypeError: Unsupported inputs or generator.
        ValueError: Invalid state, kernel, controls, bound or ticket resolution.
        ArithmeticError: Overflow or an inconsistent inventory.
    """
    native.positive_scalar(temperature, "temperature")
    native.positive_scalar(pressure, "pressure")
    native.positive_scalar(h, "h", zero_allowed=True)
    native.positive_scalar(kernel_bound, "kernel_bound", zero_allowed=True)
    native.positive_scalar(ceiling, "ceiling")
    if ceiling > 1:
        raise ValueError("ceiling must not exceed one")
    for value in (temperature, pressure, h, kernel_bound, ceiling):
        if value and not float(value):
            raise ValueError("pass control underflowed")
    if not isinstance(rng, np.random.Generator) or not callable(kernel):
        raise TypeError("expected a NumPy generator and pair kernel")
    before = _preflight(particle, allow_passive_charge, extension_fields)
    weights = particle.population[0]
    active = np.flatnonzero(weights)
    n = active.size
    factor = _factor(n)
    volume = float(particle.volume[0])
    h, kernel_bound = float(h), float(kernel_bound)
    bound = _admit(weights, factor, kernel_bound, h, volume, float(ceiling))
    candidate = particle.copy()
    probabilities = np.empty(0)
    accepted = loss = splits = 0
    after = before
    state = rng.bit_generator.state
    try:
        if bound:
            pairs = _matching(rng.permutation(active))
            probabilities = _selected_probabilities(
                pairs, weights, kernel, kernel_bound, factor, h, volume
            )
            chosen = pairs[_accepted(probabilities, rng.random(len(pairs)))]
            accepted = len(chosen)
            if accepted:
                loss, splits = _collect(candidate, chosen)
                after = _inventory(candidate)
                _check_conservation(before, after, loss)
        occupied = int(np.count_nonzero(candidate.population))
        total = before.members
        diagnostics = _Diagnostics(
            time_step=h,
            active_before=n,
            active_after=occupied,
            members=total,
            effective_sample_size=total**2 / sum(int(w) ** 2 for w in weights)
            if total
            else 0.0,
            largest_share=int(weights.max()) / total if total else 0.0,
            candidates=len(probabilities),
            accepted=accepted,
            represented_loss=loss,
            splits=splits,
            freed=n - occupied,
            probability_bound=bound,
            max_probability=float(probabilities.max(initial=0)),
            species_residual=tuple(after.species - before.species),
            volume_residual=after.volume - before.volume,
            charge_residual=float(after.charge - before.charge),
        )
        return _Proposal(candidate, diagnostics)
    except BaseException:
        rng.bit_generator.state = state
        raise
