"""Box-local production, attachment and recombination of atmospheric ions.

Free monomers and neutral recombination products occupy distinct pools outside
the aerosol. Only attached ion material participates in the fitted population.
"""

from dataclasses import dataclass, replace
from numbers import Real

import numpy as np

from particula import _cpu_batch
from particula._citation_guard import seen_marks, unqualified
from particula.aerosol_validation import validate_aerosol_structure
from particula.citations._collection import mark
from particula.dynamics.coagulation.statistical_coagulation import (
    StatisticalCoagulationLayout,
    get_statistical_ticket,
)
from particula.dynamics.ions.attachment import _evaluate as _attachment
from particula.dynamics.ions.coagulation import (
    NEGATIVE_ION_MASS,
    POSITIVE_ION_MASS,
)
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)

_ION_MASS = np.array([POSITIVE_ION_MASS, NEGATIVE_ION_MASS])
# A final count debit can leave a few rounding units after repeated
# subtraction (e.g. three thirds). Scale to the debit, never an absolute
# count floor, so small physical populations remain eligible for events.
DEPLETION_ROUNDOFF = 8.0 * float(np.finfo(np.float64).eps)
_COUNT_LIMIT = 2**52
_MAX_BYTES = 256 * 1024**2


@dataclass(frozen=True)
class StatisticalIonInventory:
    """Explicit ion counts and their reserved dry material columns.

    Attributes:
        columns: Positive and negative attached-ion dry species positions.
        counts: Physical counts per box in positive, negative, neutral order.
            Each neutral contains one monomer of each polarity.
        box_ids: Logical IDs of physical boxes in inventory order.
        registry: Dry material IDs in the bound simulation order.
        species: Dry material names in the bound simulation order.
    """

    columns: tuple[int, int]
    counts: np.ndarray
    box_ids: tuple[int, ...]
    registry: tuple[int, ...]
    species: tuple[str, ...]

    @classmethod
    def from_particles(
        cls, particles, positive_species, negative_species, *, counts=None
    ):
        """Bind explicit ion pools to a statistical aerosol.

        Args:
            particles: Statistical particles containing aerosol material.
            positive_species: Reserved nonvolatile positive-ion dry column.
            negative_species: Reserved nonvolatile negative-ion dry column.
            counts: Optional array of shape (boxes, 3) of physical counts.

        Returns:
            Detached inventory, initially empty when counts are omitted.
        """
        if not isinstance(particles, StatisticalParticleData):
            raise TypeError("expected statistical particles")
        particles.validate_representation()
        initial = (
            np.zeros((particles.n_boxes, 3))
            if counts is None
            else np.array(counts, dtype=float)
        )
        result = cls(
            (positive_species, negative_species),
            initial,
            tuple(particles.box_ids),
            tuple(particles.boxes[0].packet["registry"]),
            tuple(particles.species),
        )
        result.validate(particles)
        return result

    def validate(self, particles):
        """Check box identities, materials and physical counts."""
        if (
            self.box_ids != tuple(particles.box_ids)
            or self.species != tuple(particles.species)
            or self.registry != tuple(particles.boxes[0].packet["registry"])
        ):
            raise ValueError(
                "ion inventory requires its original boxes and materials"
            )
        if (
            len(self.columns) != 2
            or any(
                type(lane) is not int or not 0 <= lane < particles.n_species
                for lane in self.columns
            )
            or self.columns[0] == self.columns[1]
        ):
            raise ValueError("reserve two distinct ion species")
        if (
            self.counts.shape != (particles.n_boxes, 3)
            or self.counts.dtype != np.float64
            or not np.isfinite(self.counts).all()
            or np.any(self.counts < 0)
            or np.any(self.counts > _COUNT_LIMIT)
        ):
            raise ValueError(
                "expected finite nonnegative ion counts up to 2**52"
            )


@dataclass(frozen=True)
class StatisticalIonResult:
    """Accepted inventory and physical event totals by box for one interval.

    Attributes:
        inventory: Free ions and retained neutrals for the following step.
        pairs: Injected pairs.
        recombined: Pairs converted to neutral products.
        attached: Positive and negative monomers transferred to aerosols.
        exported: Neutral pairs removed by cleanup, including prior products.
    """

    inventory: StatisticalIonInventory
    pairs: np.ndarray
    recombined: np.ndarray
    attached: np.ndarray
    exported: np.ndarray


@dataclass
class _IonStage:
    """Private work arrays shared by the independent NumPy and Warp solvers."""

    mass: np.ndarray
    count: np.ndarray
    charge: np.ndarray
    origin: np.ndarray
    pools: np.ndarray
    ledger: np.ndarray
    keys: np.ndarray
    counters: np.ndarray
    density: np.ndarray
    volume: np.ndarray


def _get_stage(layout, inventory, max_events):
    """Pack detached wet cohorts with room for one new daughter per event."""
    particles = layout.template
    boxes = particles.n_boxes
    slots = (
        max(len(packet["edge_group"]) for packet in layout.packets) + max_events
    )
    materials = particles.n_species + 1
    if boxes * slots * (materials + 6) * 8 > _MAX_BYTES:
        raise ValueError("ion event workspace exceeds 256 MiB")
    stage = _IonStage(
        np.zeros((boxes, slots, materials)),
        np.zeros((boxes, slots)),
        np.zeros((boxes, slots), dtype=np.int64),
        np.full((boxes, slots), -1, dtype=np.int32),
        inventory.counts.copy(),
        np.zeros((boxes, 4)),
        np.zeros(boxes, dtype=np.uint64),
        np.zeros(boxes, dtype=np.uint64),
        np.r_[particles.density, 1000.0],
        particles.volume.copy(),
    )
    for index, box in enumerate(particles.boxes):
        mass, count, charge, _ = layout.box_arrays(index)
        size = len(count)
        if np.any(np.delete(mass, inventory.columns, axis=1).sum(axis=1) <= 0):
            raise ValueError(
                "ion-only particles must reside in the explicit pools"
            )
        if np.any(np.abs(charge.astype(float)) > 100):
            raise ValueError("LF2013 requires charges in [-100, 100]")
        stage.mass[index, :size] = mass
        stage.count[index, :size] = count
        stage.charge[index, :size] = charge
        stage.origin[index, :size] = np.arange(size)
        stage.keys[index] = np.random.SeedSequence(
            [int(box.rng[0]), particles.box_ids[index]]
        ).generate_state(1, dtype=np.uint64)[0]
        stage.counters[index] = box.rng[1]
    return stage


def _get_frequency(coefficient, left, right, volume):
    """Return events/s for a pair with transfer min(1, left, right)."""
    if left == 0:
        return np.zeros_like(right, dtype=float)
    # Divide the smaller count by the packet size before multiplication.
    return np.where(
        np.asarray(right) > 0,
        coefficient
        * np.maximum(left, right)
        * np.maximum(1, np.minimum(left, right))
        / volume,
        0,
    )


def _get_rates(stage, box, production, recombination, omitted, uses):
    """Return birth, recombination and attachment hazards in s⁻¹."""
    volume = stage.volume[box]
    positive, negative = stage.pools[box, :2]
    count = stage.count[box]
    active = count > 0
    rates = np.zeros((len(count), 2))
    fitted = np.zeros_like(rates, dtype=bool) if uses is not None else None
    radius = np.cbrt(
        (stage.mass[box, active] / stage.density).sum(1) * (3 / (4 * np.pi))
    )
    for polarity, available in enumerate((positive, negative)):
        if available > 0 and np.any(active):
            coefficient, below = _attachment(
                radius,
                stage.charge[box, active],
                1 - 2 * polarity,
                omitted=omitted,
            )
            rates[active, polarity] = _get_frequency(
                coefficient, available, count[active], volume
            )
            if uses is not None:
                fitted[active, polarity] = ~below
                if np.any(below):
                    uses.add("ion.attachment.bound")
    hazards = np.r_[
        production * volume,
        _get_frequency(recombination, positive, negative, volume),
        rates.ravel(),
    ]
    return hazards, fitted


def _change(values, index, amount):
    """Clear roundoff at count depletion and reject unrepresentable changes."""
    before = values[index]
    after = before + amount
    if 0.0 < after <= -amount * DEPLETION_ROUNDOFF:
        after = 0.0
    if (
        not np.isfinite(after)
        or after < 0
        or abs((after - before) - amount) > abs(amount) * 1e-10
    ):
        raise ValueError("unrepresentable ion event transfer")
    values[index] = after


def _apply_event(stage, box, event, columns):
    """Commit one selected event to scratch and record the physical transfer."""
    pools = stage.pools[box]
    ledger = stage.ledger[box]
    if event == 0:
        for polarity in (0, 1):
            _change(pools, polarity, 1.0)
        _change(ledger, 0, 1.0)
    elif event == 1:
        amount = min(1.0, pools[0], pools[1])
        for polarity in (0, 1):
            _change(pools, polarity, -amount)
        _change(pools, 2, amount)
        _change(ledger, 1, amount)
    else:
        parent, polarity = divmod(event - 2, 2)
        count = stage.count[box]
        amount = min(1.0, pools[polarity], count[parent])
        _change(pools, polarity, -amount)
        _change(count, parent, -amount)
        _change(ledger, 2 + polarity, amount)
        daughter = np.flatnonzero(count == 0)[0]
        stage.mass[box, daughter] = stage.mass[box, parent]
        _change(
            stage.mass[box, daughter], columns[polarity], _ION_MASS[polarity]
        )
        stage.charge[box, daughter] = (
            stage.charge[box, parent] + 1 - 2 * polarity
        )
        if abs(stage.charge[box, daughter]) > 100:
            raise ValueError("ion daughter outside LF2013 charge range")
        stage.origin[box, daughter] = -1
        count[daughter] = amount


def _changes_race(without, prefix, ticket):
    """Compare the total and any realized selection without new draws."""
    # Later additions can erase a positive increment by rounding. Use the
    # original summation order and, for equal totals, the same ticket.
    other = np.cumsum(without)
    return other[-1] != prefix[-1] or (
        ticket is not None
        and np.searchsorted(other, ticket, side="right")
        != np.searchsorted(prefix, ticket, side="right")
    )


def _record_race(uses, rates, prefix, fitted, ticket=None):
    """Remove each candidate process in turn to check its contribution."""
    if uses is None:
        return
    uses.add("ion.population.direct")
    for index, scope in enumerate(
        ("ion.population.production", "ion.population.recombination")
    ):
        if scope not in uses and rates[index] > 0:
            without = rates.copy()
            without[index] = 0
            if _changes_race(without, prefix, ticket):
                uses.add(scope)
    scope = "ion.attachment.lf2013.centered"
    if scope not in uses and np.any(fitted):
        without = rates.copy()
        without[2:][fitted.ravel()] = 0
        if _changes_race(without, prefix, ticket):
            uses.add(scope)


def _advance_numpy(
    stage,
    columns,
    duration,
    production,
    recombination,
    omitted,
    max_events,
    uses,
):
    """Run independent Gillespie races over each parcel on the CPU."""
    for box, key in enumerate(stage.keys):
        elapsed = 0.0
        counter = int(stage.counters[box])
        for event_count in range(max_events + 1):
            if elapsed >= duration:
                break
            rates, fitted = _get_rates(
                stage, box, production, recombination, omitted, uses
            )
            prefix = np.cumsum(rates)
            total = prefix[-1]
            if not np.isfinite(total):
                raise ValueError("invalid ion frequency")
            if total == 0:
                break
            wait = -np.log1p(-get_statistical_ticket(key, counter)) / total
            counter += 1
            if wait > duration - elapsed:
                _record_race(uses, rates, prefix, fitted)
                break
            if elapsed + wait <= elapsed:
                raise ValueError("ion event clock cannot advance")
            if event_count == max_events:
                raise RuntimeError("ion event budget exhausted")
            elapsed += wait
            draw = get_statistical_ticket(key, counter) * total
            counter += 1
            ticket = min(draw, np.nextafter(total, 0))
            event = np.searchsorted(prefix, ticket, side="right")
            _record_race(uses, rates, prefix, fitted, ticket)
            _apply_event(stage, box, event, columns)
        stage.counters[box] = counter


def _validate_inputs(
    aerosol,
    inventory,
    production_rate,
    recombination,
    cleanup,
    omitted,
    max_events,
):
    """Check the LF2013 forcing, ion binding, kinetic rates and work limit."""
    particles = aerosol.particles
    if not isinstance(particles, StatisticalParticleData):
        raise TypeError("expected statistical particles")
    validate_aerosol_structure(particles, aerosol.gas, aerosol.environment)
    particles.validate_representation()
    inventory.validate(particles)
    if aerosol.fields.specs:
        raise NotImplementedError(
            "statistical ions cannot map extension fields"
        )
    if np.any(aerosol.environment.temperature != 298.15) or np.any(
        aerosol.environment.pressure != 101325.0
    ):
        raise ValueError("LF2013 requires 298.15 K and 101325 Pa")
    if type(max_events) is not int or max_events <= 0:
        raise ValueError("max_events must be a positive integer")
    for rate in (production_rate, recombination):
        if (
            isinstance(rate, bool)
            or not isinstance(rate, Real)
            or not np.isfinite(rate)
            or rate < 0
        ):
            raise ValueError("ion rates must be finite and nonnegative")
    if type(cleanup) is not bool or omitted not in ("reject", "lower", "upper"):
        raise ValueError("invalid ion cleanup or omitted rate policy")
    return particles


def advance_statistical_ions(
    aerosol,
    inventory,
    time_step,
    *,
    production_rate=0.0,
    recombination=1.7e-12,
    cleanup=False,
    omitted="reject",
    max_events=1024,
    device="numpy",
    algorithm_mode="optimized",
):
    """Advance ion processes and commit all aerosol boxes together on success.

    Args:
        aerosol: Statistical aerosol at 298.15 K and 101325 Pa. Attached ions
            occupy reserved dry columns. Free ions are external to these rows.
        inventory: Bound positive, negative and neutral counts, left unchanged.
        time_step: Physical interval in seconds.
        production_rate: Ion pairs supplied per m³ of air per second.
        recombination: Opposite-polarity recombination coefficient in m³/s.
        cleanup: Export all neutral products after a positive interval.
        omitted: LF2013 repulsive-rate policy, reject, lower or upper.
        max_events: Per-box budget for the combined event race.
        device: "numpy", Warp "cpu" or explicit "cuda:N".
        algorithm_mode: Implementation mode: ``"optimized"`` (default) or
            ``"reference"``.

    Returns:
        StatisticalIonResult including the inventory for the next interval.
        Aerosol number is unchanged. The ion ledger closes number, charge
        and material transfers. Aerosol-aerosol collisions run separately.
    """
    uses = set() if seen_marks() is not None else None
    result = _advance(
        aerosol,
        inventory,
        time_step,
        production_rate,
        recombination,
        cleanup,
        omitted,
        max_events,
        device,
        algorithm_mode,
        uses,
    )
    if uses:
        for scope in uses:
            mark(scope)
    return result


@unqualified
def _advance(
    aerosol,
    inventory,
    time_step,
    production_rate,
    recombination,
    cleanup,
    omitted,
    max_events,
    device,
    algorithm_mode,
    uses,
):
    """Stage NumPy evidence until every box and inventory has succeeded."""
    if not isinstance(algorithm_mode, str) or algorithm_mode not in (
        "optimized",
        "reference",
    ):
        raise ValueError("algorithm_mode must be 'optimized' or 'reference'")
    duration = _cpu_batch.duration(time_step, 1)
    particles = _validate_inputs(
        aerosol,
        inventory,
        production_rate,
        recombination,
        cleanup,
        omitted,
        max_events,
    )
    layout = StatisticalCoagulationLayout.from_particles(
        particles,
        max_ranks=None,
        max_cohorts=_MAX_BYTES // 8,
    )
    stage = _get_stage(layout, inventory, max_events)
    controls = (
        stage,
        inventory.columns,
        duration,
        production_rate,
        recombination,
        omitted,
        max_events,
    )
    if device == "numpy":
        _advance_numpy(*controls, uses)
    else:
        from particula.gpu.statistical_ions import advance_ion_stage

        advance_ion_stage(
            *controls, device=device, algorithm_mode=algorithm_mode
        )
    exported = np.zeros(particles.n_boxes)
    if cleanup and duration:
        exported[:] = stage.pools[:, 2]
        stage.pools[:, 2] = 0
    if uses is not None and device == "numpy":
        if np.any(stage.ledger[:, 1:] > 0):
            uses.add("ion.population.transfer")
        if np.any(exported > 0):
            uses.add("ion.population.cleanup")
    updated = replace(inventory, counts=stage.pools)
    updated.validate(particles)
    boxes = []
    for index in range(particles.n_boxes):
        box = layout.restore_box(
            index,
            stage.mass[index],
            stage.count[index],
            stage.charge[index],
            stage.origin[index],
            elapsed=duration,
        )
        box.rng[1] = stage.counters[index]
        boxes.append(box)
    if duration:
        particles.boxes = tuple(boxes)
    return StatisticalIonResult(
        updated,
        stage.ledger[:, 0],
        stage.ledger[:, 1],
        stage.ledger[:, 2:],
        exported,
    )
